"""
Vera Bot — magicpin AI Challenge Entry
=======================================
Exposes both:
  1. `compose(category, merchant, trigger, customer=None)` (challenge-brief.md §7.1)
  2. FastAPI HTTP server with the challenge harness endpoints (challenge-testing-brief.md §2):
       POST /v1/context   — receive context pushes (200 / 409 / 400)
       POST /v1/tick      — periodic wake-up; concurrent bounded proactive sends
       POST /v1/reply     — receive merchant/customer replies
       GET  /v1/healthz   — liveness probe
       GET  /v1/metadata  — bot identity
       POST /v1/teardown  — optional end-of-test state wipe

Run from `bot/`:  uvicorn bot:app --host 0.0.0.0 --port 8080
Run from root:    uvicorn bot.bot:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

try:
    from .composer import compose_message, compose_message_async, compose_reply_async
    from .context_store import ContextStore
    from .conversation_tracker import ConversationTracker, parse_iso_timestamp
    from .grounding import ground_contexts
    from .intents import analyze_reply, resolve_fast_path_reply
    from .llm_client import get_llm_client, get_runtime_model_info
    from .schemas import ContextPushRequest, ReplyRequest, TickRequest
    from .validator import reply_grounded_fallback
except ImportError:
    from composer import compose_message, compose_message_async, compose_reply_async
    from context_store import ContextStore
    from conversation_tracker import ConversationTracker, parse_iso_timestamp
    from grounding import ground_contexts
    from intents import analyze_reply, resolve_fast_path_reply
    from llm_client import get_llm_client, get_runtime_model_info
    from schemas import ContextPushRequest, ReplyRequest, TickRequest
    from validator import reply_grounded_fallback

load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("vera-bot")

START_TIME = time.time()
MAX_ACTIONS_PER_TICK = 20
TICK_CONCURRENCY = 6
TICK_CALL_TIMEOUT_SECONDS = 22.0
REPLY_CALL_TIMEOUT_SECONDS = 22.0

store = ContextStore()
tracker = ConversationTracker()


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Challenge-brief §7.1 composition entry point.

    Takes the 4 context dicts loaded from dataset JSON and returns:
    `body`, `cta`, `send_as`, `suppression_key`, `rationale` (plus `template_name`, `template_params`).
    """
    return compose_message(category, merchant, trigger, customer)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    provider, model = get_runtime_model_info()
    logger.info(f"Vera bot starting up (provider={provider}, model={model})")
    yield
    await get_llm_client().aclose()


app = FastAPI(
    title="Vera Bot — magicpin AI Challenge",
    description="4-context WhatsApp Merchant AI Assistant",
    version="2.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return HTTP 400 for malformed payloads per testing brief §2.1."""
    return JSONResponse(
        status_code=400,
        content={
            "accepted": False,
            "reason": "malformed_request",
            "details": str(exc.errors()[:3]),
        },
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@app.get("/")
def read_root():
    return {
        "status": "online",
        "bot": "Vera AI Bot for magicpin Challenge",
        "endpoints": [
            "/v1/healthz",
            "/v1/metadata",
            "/v1/context",
            "/v1/tick",
            "/v1/reply",
            "/v1/teardown",
        ],
    }


@app.get("/v1/healthz")
async def healthz():
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": store.counts(),
    }


@app.get("/v1/metadata")
async def metadata():
    provider, model = get_runtime_model_info()
    members_raw = os.getenv("TEAM_MEMBERS", "Farhan")
    members = [m.strip() for m in members_raw.split(",") if m.strip()]
    return {
        "team_name": os.getenv("TEAM_NAME", "Nahraf"),
        "team_members": members,
        "model": f"{model} (via {provider})",
        "approach": (
            "4-context grounding engine with trigger-kind strategy dispatch, "
            "deterministic intent/verbatim-repeat analyzer, and post-LLM validator"
        ),
        "contact_email": os.getenv("CONTACT_EMAIL", "farhan.ug23@nsut.ac.in"),
        "version": "2.0.0",
        "submitted_at": _utc_now_iso(),
    }


@app.post("/v1/context")
async def push_context(body: ContextPushRequest):
    accepted, ack_id, reason, current_version = store.upsert(
        scope=body.scope,
        context_id=body.context_id,
        version=body.version,
        payload=body.payload,
    )

    if accepted:
        logger.info(f"Context accepted: {body.scope}/{body.context_id} v{body.version}")
        return {
            "accepted": True,
            "ack_id": ack_id,
            "stored_at": _utc_now_iso(),
        }

    if reason == "stale_version":
        logger.info(
            f"Context rejected (stale): {body.scope}/{body.context_id} "
            f"v{body.version} <= v{current_version}"
        )
        return JSONResponse(
            status_code=409,
            content={
                "accepted": False,
                "reason": "stale_version",
                "current_version": current_version,
            },
        )

    logger.warning(f"Context rejected ({reason}): {body.scope}/{body.context_id}")
    return JSONResponse(
        status_code=400,
        content={
            "accepted": False,
            "reason": reason,
            "details": f"Invalid scope or payload for {body.scope}/{body.context_id}",
        },
    )


@app.post("/v1/tick")
async def tick(body: TickRequest):
    now_dt = parse_iso_timestamp(body.now)
    seen_trigger_ids: set[str] = set()
    candidates: list[tuple[tuple[int, int, int], str, dict, dict, dict, Optional[dict], str]] = []

    for trigger_id in body.available_triggers:
        if trigger_id in seen_trigger_ids:
            continue
        seen_trigger_ids.add(trigger_id)

        trigger = store.get_trigger(trigger_id)
        if not trigger:
            continue

        merchant_id = trigger.get("merchant_id")
        if not merchant_id or tracker.is_merchant_suppressed(merchant_id):
            continue

        merchant = store.get_merchant(merchant_id)
        if not merchant:
            continue

        category = store.get_category(merchant.get("category_slug", ""))
        if not category:
            continue

        customer_id = trigger.get("customer_id")
        customer = store.get_customer(customer_id) if customer_id else None
        if customer_id and not customer:
            continue

        grounded = ground_contexts(category, merchant, trigger, customer)
        if not grounded.customer_eligible:
            logger.info(f"Skipping {trigger_id} for {merchant_id}: {grounded.skip_reason}")
            continue

        if tracker.is_suppression_key_blocked(
            merchant_id=merchant_id,
            customer_id=customer_id,
            suppression_key=grounded.suppression_key,
            now_iso=body.now,
        ):
            logger.info(f"Suppressed {grounded.suppression_key} for {merchant_id}, skipping {trigger_id}")
            continue

        exp_dt = parse_iso_timestamp(trigger.get("expires_at"))
        not_expired = 1 if (exp_dt is None or now_dt is None or exp_dt >= now_dt) else 0
        urgency = int(trigger.get("urgency") or 1)
        scope_rank = 1 if trigger.get("scope") == "customer" else 0

        candidates.append((
            (not_expired, urgency, scope_rank),
            trigger_id,
            category,
            merchant,
            trigger,
            customer,
            grounded.suppression_key,
        ))

    # Prioritize active, highest-urgency triggers and avoid multi-messaging one target in the same tick
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[str, dict, dict, dict, Optional[dict], str]] = []
    seen_targets: set[tuple[str, str]] = set()
    for _rank, tid, cat, merch, trig, cust, sup_key in candidates:
        target_key = (merch["merchant_id"], cust["customer_id"] if cust else "__merchant__")
        if target_key in seen_targets:
            continue
        seen_targets.add(target_key)
        selected.append((tid, cat, merch, trig, cust, sup_key))
        if len(selected) >= MAX_ACTIONS_PER_TICK:
            break

    if not selected:
        return {"actions": []}

    semaphore = asyncio.Semaphore(TICK_CONCURRENCY)

    async def _compose_one(item: tuple[str, dict, dict, dict, Optional[dict], str]) -> Optional[dict[str, Any]]:
        tid, cat, merch, trig, cust, sup_key = item
        async with semaphore:
            result = await compose_message_async(cat, merch, trig, cust)
        body_text = (result.get("body") or "").strip()
        if not body_text:
            return None

        merchant_id = merch["merchant_id"]
        customer_id = cust["customer_id"] if cust else None
        conv_id = tracker.next_conversation_id(merchant_id, tid, customer_id)
        send_as = result.get("send_as", "vera")

        tracker.create(
            conversation_id=conv_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            trigger_id=tid,
            send_as=send_as,
            initial_body=body_text,
            timestamp=body.now,
            suppression_key=sup_key,
        )

        return {
            "conversation_id": conv_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": send_as,
            "trigger_id": tid,
            "template_name": result.get("template_name", f"vera_{trig.get('kind', 'generic')}_v1"),
            "template_params": result.get("template_params", []),
            "body": body_text,
            "cta": result.get("cta", "open_ended"),
            "suppression_key": sup_key,
            "rationale": result.get("rationale", ""),
        }

    try:
        raw_results = await asyncio.wait_for(
            asyncio.gather(*(_compose_one(item) for item in selected), return_exceptions=True),
            timeout=TICK_CALL_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        logger.warning(f"Tick at {body.now} hit {TICK_CALL_TIMEOUT_SECONDS}s budget; returning empty actions safely.")
        raw_results = []

    actions: list[dict[str, Any]] = []
    for res in raw_results:
        if isinstance(res, dict):
            actions.append(res)
        elif isinstance(res, Exception):
            logger.error(f"Concurrent compose error in tick: {res}")

    logger.info(f"Tick at {body.now}: {len(actions)} action(s) from {len(body.available_triggers)} trigger(s)")
    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyRequest):
    if tracker.is_conversation_suppressed(body.conversation_id):
        return {
            "action": "end",
            "rationale": "Conversation was previously ended/opted out; honoring suppression.",
        }

    conv_state, prior_inbound, prior_auto_count = tracker.record_inbound_reply(
        conversation_id=body.conversation_id,
        body=body.message,
        timestamp=body.received_at,
        turn_number=body.turn_number,
        from_role=body.from_role,
        merchant_id=body.merchant_id,
        customer_id=body.customer_id,
    )

    intent = analyze_reply(body.message, prior_inbound, prior_auto_count)
    tracker.set_auto_reply_count(body.conversation_id, intent.auto_reply_count)

    merchant_id = body.merchant_id or conv_state.merchant_id
    fast_result = resolve_fast_path_reply(intent)
    if fast_result is not None:
        action = fast_result["action"]
        tracker.record_bot_reply(
            body.conversation_id,
            fast_result.get("body", ""),
            action,
            body.received_at,
            wait_seconds=fast_result.get("wait_seconds", 0),
        )
        if intent.is_hostile:
            tracker.suppress_conversation(body.conversation_id, reason="hostile_opt_out")
            if merchant_id:
                tracker.suppress_merchant(merchant_id)
        elif action == "end":
            tracker.suppress_conversation(body.conversation_id, reason="auto_reply_exhausted")
        return fast_result

    merchant = store.get_merchant(merchant_id) if merchant_id else None
    category = store.get_category(merchant.get("category_slug", "")) if merchant else None
    trigger = store.get_trigger(conv_state.trigger_id) if conv_state.trigger_id else None
    customer_id = body.customer_id or conv_state.customer_id
    customer = store.get_customer(customer_id) if customer_id else None

    conv_turns = [
        {
            "turn_number": t.turn_number,
            "from_role": t.from_role,
            "body": t.body,
        }
        for t in conv_state.turns
    ]
    prior_bot_bodies = conv_state.bot_bodies()

    try:
        result = await asyncio.wait_for(
            compose_reply_async(
                category=category,
                merchant=merchant,
                trigger=trigger,
                customer=customer,
                conversation_turns=conv_turns,
                merchant_message=body.message,
                intent=intent,
                prior_bot_bodies=prior_bot_bodies,
            ),
            timeout=REPLY_CALL_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.error(f"Reply compose timed out/failed for {body.conversation_id}: {exc}")
        ctx = ground_contexts(category, merchant, trigger, customer) if merchant else None
        result = reply_grounded_fallback(intent, ctx, body.message, prior_bot_bodies)

    action = result.get("action", "send")
    tracker.record_bot_reply(
        body.conversation_id,
        result.get("body", ""),
        action,
        body.received_at,
        wait_seconds=result.get("wait_seconds", 0),
    )
    return result


@app.post("/v1/teardown")
async def teardown():
    """Clear all in-memory contexts and conversation state at end of test."""
    store.clear()
    tracker.clear()
    logger.info("Teardown complete: cleared ContextStore and ConversationTracker")
    return {"torn_down": True, "cleared_at": _utc_now_iso()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("bot:app", host="0.0.0.0", port=8080, reload=False)
