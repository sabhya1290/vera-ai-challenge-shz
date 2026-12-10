"""
Multi-Turn Conversation Handlers (challenge-brief.md §7.4).

Implements `respond(state, merchant_message) -> dict` using the same intent
analyzer, fast-path policy, and reply composer as the HTTP server.
"""

from __future__ import annotations

from typing import Any, Optional

try:
    from .composer import compose_reply
    from .conversation_tracker import ConversationState
    from .intents import analyze_reply, resolve_fast_path_reply
except ImportError:
    from composer import compose_reply
    from conversation_tracker import ConversationState
    from intents import analyze_reply, resolve_fast_path_reply


def _extract_turns(state: Any) -> tuple[list[dict[str, Any]], list[str], list[str], int]:
    """Normalize turns from either a `ConversationState` object or a plain dict."""
    if isinstance(state, ConversationState):
        turns = [
            {"turn_number": t.turn_number, "from_role": t.from_role, "body": t.body}
            for t in state.turns
        ]
        return turns, state.inbound_messages(), state.bot_bodies(), state.auto_reply_count

    if isinstance(state, dict):
        raw_turns = state.get("turns") or state.get("history") or []
        turns = []
        inbound: list[str] = []
        bot_bodies: list[str] = []
        for idx, t in enumerate(raw_turns, start=1):
            role = t.get("from_role") or t.get("from") or "merchant"
            body = t.get("body") or t.get("message") or ""
            turns.append({
                "turn_number": t.get("turn_number", idx),
                "from_role": role,
                "body": body,
            })
            if role in ("merchant", "customer") and body.strip():
                inbound.append(body)
            elif role in ("vera", "merchant_on_behalf", "bot") and body.strip():
                bot_bodies.append(body)
        return turns, inbound, bot_bodies, int(state.get("auto_reply_count", 0))

    return [], [], [], 0


def respond(state: ConversationState | dict[str, Any], merchant_message: str) -> dict[str, Any]:
    """
    Given the conversation state so far and the latest merchant/customer message,
    produce the next action dict (`send` / `wait` / `end`).
    """
    turns, prior_inbound, prior_bot_bodies, prior_auto_count = _extract_turns(state)
    intent = analyze_reply(merchant_message, prior_inbound, prior_auto_count)

    fast = resolve_fast_path_reply(intent)
    if fast is not None:
        return fast

    category: Optional[dict] = state.get("category") if isinstance(state, dict) else None
    merchant: Optional[dict] = state.get("merchant") if isinstance(state, dict) else None
    trigger: Optional[dict] = state.get("trigger") if isinstance(state, dict) else None
    customer: Optional[dict] = state.get("customer") if isinstance(state, dict) else None

    turns_with_latest = turns + [{
        "turn_number": len(turns) + 1,
        "from_role": "merchant",
        "body": merchant_message,
    }]

    return compose_reply(
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
        conversation_turns=turns_with_latest,
        merchant_message=merchant_message,
        intent=intent,
        prior_bot_bodies=prior_bot_bodies,
    )
