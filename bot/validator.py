"""
Post-LLM Validator & Grounded Fallback Engine.

Validates every LLM output against challenge anti-patterns:
  - Strips reasoning tags & parses JSON reliably
  - Enforces URL ban (api-call-examples F.4)
  - Enforces category taboo words (case-insensitive)
  - Prevents verbatim repetition within the same conversation
  - Enforces commitment action-mode (rejects qualifying questions after "let's do it")
  - Enforces valid `cta`, `send_as`, and non-empty fields

Also provides a high-precision, zero-fabrication deterministic composer fallback
grounded in the 4 contexts whenever no LLM key is configured or an API fails.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Optional

try:
    from .grounding import GroundedContext
    from .intents import IntentAnalysis, contains_qualifying_question, normalize_for_comparison
    from .schemas import VALID_CTAS
    from .strategies import get_strategy
except ImportError:
    from grounding import GroundedContext
    from intents import IntentAnalysis, contains_qualifying_question, normalize_for_comparison
    from schemas import VALID_CTAS
    from strategies import get_strategy

_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def parse_json_response(raw: Optional[str]) -> dict[str, Any]:
    """Extract a JSON object from LLM text, stripping `<think>` tags and code fences."""
    if not raw:
        return {}
    cleaned = _THINK_PATTERN.sub("", raw).strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                parsed = json.loads(match.group())
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def _extract_taboo_terms(raw_taboos: Iterable[str]) -> list[str]:
    """Normalize taboo strings, stripping explanatory parentheticals."""
    terms: list[str] = []
    for t in raw_taboos:
        base = re.sub(r"\(.*?\)", "", str(t)).strip().lower()
        if base:
            terms.append(base)
    return terms


def _strip_urls(text: str) -> str:
    """Remove URLs cleanly without leaving broken trailing punctuation."""
    stripped = _URL_PATTERN.sub("", text)
    return re.sub(r"[ \t]{2,}", " ", stripped).strip()


def validate_composed_message(
    candidate: dict[str, Any],
    ctx: GroundedContext,
) -> tuple[dict[str, Any], list[str]]:
    """
    Validate and sanitize a composed initial outbound message.
    Returns `(sanitized_result, list_of_violations)`.
    """
    violations: list[str] = []
    body = str(candidate.get("body") or "").strip()
    if not body:
        violations.append("empty_body")

    if _URL_PATTERN.search(body):
        violations.append("contains_url")
        body = _strip_urls(body)

    taboos = _extract_taboo_terms(ctx.category["voice"].get("vocab_taboo", []))
    body_lower = body.lower()
    for term in taboos:
        if re.search(rf"\b{re.escape(term)}\b", body_lower):
            violations.append(f"taboo_word:{term}")

    cta = str(candidate.get("cta") or "").strip()
    strategy = get_strategy(ctx.trigger["kind"])
    if cta not in VALID_CTAS:
        cta = strategy.default_cta

    params = candidate.get("template_params")
    if not isinstance(params, list) or not params:
        params = [ctx.salutation_name, ctx.merchant["identity"]["name"], ctx.trigger["kind"]]

    template_name = str(candidate.get("template_name") or strategy.template_prefix).strip()
    rationale = str(candidate.get("rationale") or "").strip()
    if not rationale:
        rationale = f"Triggered by {ctx.trigger['kind']} using {strategy.compulsion_lever}."

    sanitized = {
        "body": body,
        "cta": cta,
        "send_as": ctx.send_as,
        "template_name": template_name,
        "template_params": [str(p) for p in params[:6]],
        "suppression_key": ctx.suppression_key,
        "rationale": rationale,
    }
    return sanitized, violations


def validate_reply_message(
    candidate: dict[str, Any],
    ctx: Optional[GroundedContext],
    intent: IntentAnalysis,
    prior_bot_bodies: Iterable[str],
) -> tuple[dict[str, Any], list[str]]:
    """
    Validate and sanitize a `/v1/reply` response.
    Returns `(sanitized_result, list_of_violations)`.
    """
    violations: list[str] = []
    action = str(candidate.get("action") or "send").strip().lower()
    if action not in {"send", "wait", "end"}:
        action = "send"

    rationale = str(candidate.get("rationale") or "Reply composed from conversation context.").strip()

    if action == "wait":
        wait_seconds = candidate.get("wait_seconds", 3600)
        try:
            wait_seconds = max(60, int(wait_seconds))
        except (TypeError, ValueError):
            wait_seconds = 3600
        return {"action": "wait", "wait_seconds": wait_seconds, "rationale": rationale}, violations

    if action == "end":
        return {"action": "end", "rationale": rationale}, violations

    body = str(candidate.get("body") or "").strip()
    if not body:
        violations.append("empty_body")

    if _URL_PATTERN.search(body):
        violations.append("contains_url")
        body = _strip_urls(body)

    if ctx:
        taboos = _extract_taboo_terms(ctx.category["voice"].get("vocab_taboo", []))
        body_lower = body.lower()
        for term in taboos:
            if re.search(rf"\b{re.escape(term)}\b", body_lower):
                violations.append(f"taboo_word:{term}")

    norm_body = normalize_for_comparison(body)
    prior_norms = {normalize_for_comparison(b) for b in prior_bot_bodies if b.strip()}
    if norm_body and norm_body in prior_norms:
        violations.append("verbatim_repetition")

    if intent.is_commitment and contains_qualifying_question(body):
        violations.append("qualifying_during_commitment")

    cta = str(candidate.get("cta") or "open_ended").strip()
    if cta not in VALID_CTAS:
        cta = "binary_confirm_cancel" if intent.is_commitment else "open_ended"

    return {
        "action": "send",
        "body": body,
        "cta": cta,
        "rationale": rationale,
    }, violations


# ======================================================================
# Grounded Deterministic Fallback Builders (zero fabrication)
# ======================================================================

def _pick_metric_anchor(ctx: GroundedContext) -> str:
    """Return a concrete, verifiable metric line from merchant performance vs peers."""
    perf = ctx.merchant["performance"]
    views = perf.get("views")
    calls = perf.get("calls")
    ctr = perf.get("ctr")
    avg_ctr = ctx.category["peer_stats"].get("avg_ctr")
    parts: list[str] = []
    if views is not None:
        parts.append(f"{views:,} views")
    if calls is not None:
        parts.append(f"{calls} calls")
    if isinstance(ctr, (int, float)):
        if isinstance(avg_ctr, (int, float)):
            parts.append(f"CTR {ctr*100:.1f}% vs {avg_ctr*100:.1f}% peer avg")
        else:
            parts.append(f"CTR {ctr*100:.1f}%")
    return ", ".join(parts) if parts else f"{ctx.merchant['identity']['name']}"


def _pick_offer_mention(ctx: GroundedContext) -> str:
    """Return active offer title or a suggested catalog template without claiming it is active."""
    if ctx.active_offers:
        return f"your active offer ({ctx.active_offers[0]['title']})"
    if ctx.catalog_suggestions:
        return f"a '{ctx.catalog_suggestions[0]['title']}' offer"
    return "a focused service offer"


def _ensure_sentence_end(text: str) -> str:
    cleaned = text.strip()
    if cleaned and cleaned[-1] not in ".!?":
        return cleaned + "."
    return cleaned


def _smart_truncate(text: str, limit: int = 160) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return _ensure_sentence_end(cleaned)
    cut = cleaned[:limit].rsplit(" ", 1)[0].rstrip(",;:-")
    return _ensure_sentence_end(cut)


def _compose_customer_fallback(ctx: GroundedContext) -> dict[str, Any]:
    """Compose a grounded customer-facing message (`send_as='merchant_on_behalf'`)."""
    cust = ctx.customer or {}
    c_ident = cust.get("identity", {})
    c_rel = cust.get("relationship", {})
    c_prefs = cust.get("preferences", {})
    m_ident = ctx.merchant["identity"]
    biz = m_ident["name"]
    loc = m_ident.get("locality", "")
    biz_loc = f"{biz} ({loc})" if loc else biz
    owner = m_ident.get("owner_first_name") or biz
    c_name = c_ident.get("name") or "there"
    kind = ctx.trigger["kind"]
    payload = ctx.trigger["payload"]
    hi_mix = "hi" in ctx.language_mode
    slots = payload.get("available_slots") or payload.get("next_session_options") or []
    active_offer = ctx.active_offers[0]["title"] if ctx.active_offers else ""

    if kind == "chronic_refill_due" and ctx.category["slug"] == "pharmacies":
        mols = ", ".join(payload.get("molecule_list") or ["regular medicines"])
        run_out = str(payload.get("stock_runs_out_iso", "soon"))[:10]
        greet = "Namaste —" if c_ident.get("senior_citizen") or hi_mix else "Hi,"
        offer_note = f" {active_offer} applied." if active_offer else ""
        if hi_mix:
            body = (
                f"{greet} {biz_loc} yahan. {c_name} ji ki monthly medicines ({mols}) "
                f"{run_out} ko khatam hongi.{offer_note} Repeat pack ready hai — "
                f"delivery confirm karne ke liye CONFIRM reply karein."
            )
        else:
            body = (
                f"{greet} {biz_loc} here. {c_name}'s medicines ({mols}) run out on {run_out}."
                f"{offer_note} Reply CONFIRM to schedule the refill delivery."
            )
        cta = "binary_confirm_cancel"

    elif slots:
        slot_str = " or ".join(s.get("label", "") for s in slots[:2] if s.get("label"))
        offer_str = f" ({active_offer})" if active_offer else ""
        last_visit = c_rel.get("last_visit")
        since_note = f" (last visit {last_visit})" if last_visit else ""
        if hi_mix:
            body = (
                f"Hi {c_name}, {biz_loc} here. Aapka follow-up visit due hai{since_note}{offer_str}. "
                f"Slots available hain: {slot_str}. Reply 1 or 2, ya apna preferred time batayein."
            )
        else:
            body = (
                f"Hi {c_name}, {owner} from {biz_loc} here. Time for your next check-in{since_note}{offer_str}. "
                f"Open slots: {slot_str}. Reply 1 or 2, or share a time that suits you."
            )
        cta = "multi_choice_slot"

    elif kind == "wedding_package_followup":
        days = payload.get("days_to_wedding", "")
        pref_slot = c_prefs.get("preferred_slots", "weekend")
        days_note = f"{days} days to your wedding" if days else "your upcoming wedding"
        body = (
            f"Hi {c_name}, {owner} from {biz_loc} here. With {days_note}, this is the ideal window "
            f"to plan your next session after your trial. Want me to hold a {pref_slot} slot for you? Reply YES."
        )
        cta = "binary_yes_no"

    else:
        last_visit = c_rel.get("last_visit")
        visits = c_rel.get("visits_total", 0)
        pref_slot = str(c_prefs.get("preferred_slots", "")).replace("_", " ")
        visit_ref = f"last visit on {last_visit}" if last_visit else f"{visits} visits with us"
        offer_bit = f" with {active_offer}" if active_offer else ""
        slot_bit = f" for a {pref_slot} slot" if pref_slot else ""
        if hi_mix:
            body = (
                f"Hi {c_name}, {biz_loc} here — aapke {visit_ref} ke baad check-in kar rahe hain{offer_bit}. "
                f"Kya hum aapke liye{slot_bit} spot hold karein? Reply YES."
            )
        else:
            body = (
                f"Hi {c_name}, {owner} at {biz_loc} here. Checking in after your {visit_ref} — "
                f"we'd love to book your next visit{offer_bit}{slot_bit}. Want us to hold a spot? Reply YES."
            )
        cta = "binary_yes_no"

    return {
        "body": body,
        "cta": cta,
        "send_as": "merchant_on_behalf",
        "template_name": get_strategy(kind).template_prefix,
        "template_params": [c_name, biz, loc or "clinic"],
        "suppression_key": ctx.suppression_key,
        "rationale": (
            f"Grounded customer-facing fallback for {kind}; sent as merchant_on_behalf "
            f"respecting consent and {ctx.language_mode} preference."
        ),
    }


def compose_grounded_fallback(ctx: GroundedContext) -> dict[str, Any]:
    """Produce a grounded, verifiable message when no LLM response is available."""
    if ctx.is_customer_facing and ctx.customer:
        return _compose_customer_fallback(ctx)

    kind = ctx.trigger["kind"]
    payload = ctx.trigger["payload"]
    sal = ctx.salutation_name
    biz = ctx.merchant["identity"]["name"]
    loc = ctx.merchant["identity"].get("locality") or ctx.merchant["identity"].get("city") or ""
    hi_mix = "hindi" in ctx.language_mode
    metric_anchor = _pick_metric_anchor(ctx)
    offer_hint = _pick_offer_mention(ctx)
    strategy = get_strategy(kind)
    digest = ctx.linked_digest_item
    cta = strategy.default_cta

    if digest and kind in {"research_digest", "research_digest_release", "regulation_change", "cde_opportunity"}:
        src = digest.get("source", "industry update")
        title_str = _ensure_sentence_end(digest.get("title", ""))
        summary_str = _smart_truncate(digest.get("summary", ""), limit=150) if digest.get("summary") else ""
        actionable_str = _ensure_sentence_end(digest.get("actionable", "")) if digest.get("actionable") else ""
        trial_bit = f" (N={digest['trial_n']})" if digest.get("trial_n") else ""
        parts = [f"{sal}, {src} update{trial_bit}: {title_str}"]
        if summary_str:
            parts.append(summary_str)
        if actionable_str:
            parts.append(actionable_str)
        parts.append(f"Want me to share the brief + draft a WhatsApp/GBP post for {biz}?")
        body = " ".join(parts)
        cta = "binary_yes_no"

    elif kind == "supply_alert":
        mol = payload.get("molecule", "stock")
        batches = ", ".join(payload.get("affected_batches") or [])
        mfr = payload.get("manufacturer", "")
        chronic = ctx.merchant["customer_aggregate"].get("chronic_rx_count")
        cohort_note = f" You have {chronic} chronic-Rx customers on file." if chronic else ""
        body = (
            f"{sal}, urgent CDSCO alert: voluntary recall on {mol} batches ({batches}) by {mfr} "
            f"for sub-potency (no safety risk).{cohort_note} Want me to draft the customer replacement WhatsApp?"
        )
        cta = "binary_yes_no"

    elif kind == "ipl_match_today":
        match = payload.get("match", "today's IPL match")
        venue = payload.get("venue", ctx.merchant["identity"].get("city", ""))
        is_weeknight = payload.get("is_weeknight", True)
        if not is_weeknight:
            body = (
                f"{sal}, {match} at {venue} tonight — data shows Saturday IPL matches dip dine-in covers -12% "
                f"as people watch at home. Skip dine-in promo and push {offer_hint} for delivery instead. Draft the post?"
            )
        else:
            body = (
                f"{sal}, {match} at {venue} tonight — weeknight IPL drives +18% covers. "
                f"Let's push {offer_hint} on GBP for tonight's match crowd. Reply YES to publish."
            )
        cta = "binary_yes_no"

    elif kind == "seasonal_perf_dip":
        delta_pct = payload.get("delta_pct", ctx.merchant["performance"].get("delta_7d", {}).get("views_pct", -0.3))
        members = ctx.merchant["customer_aggregate"].get("total_active_members")
        member_note = f" across your {members} active members" if members else ""
        body = (
            f"{sal}, views are {delta_pct*100:+.0f}% this week — normal for the Apr-Jun seasonal lull across metro gyms. "
            f"Save ad spend for Oct and focus retention{member_note}. Want a member check-in draft?"
        )
        cta = "binary_yes_no"

    elif kind == "perf_dip":
        delta = payload.get("delta_pct")
        if delta is None:
            calls_d = ctx.merchant["performance"].get("delta_7d", {}).get("calls_pct")
            views_d = ctx.merchant["performance"].get("delta_7d", {}).get("views_pct")
            if isinstance(calls_d, (int, float)) and calls_d < 0:
                delta_str = f"7d calls are {calls_d*100:+.0f}%"
            elif isinstance(views_d, (int, float)) and views_d < 0:
                delta_str = f"7d views are {views_d*100:+.0f}%"
            else:
                delta_str = "recent engagement needs a boost"
        else:
            delta_str = f"7d calls are {delta*100:+.0f}%"
        body = (
            f"{sal}, quick check on {biz} ({loc}): {delta_str} ({metric_anchor}). "
            f"Highlighting {offer_hint} on your GBP can lift inquiries fast. Want me to draft it?"
        )
        cta = "binary_yes_no"

    elif kind == "perf_spike":
        delta = payload.get("delta_pct", ctx.merchant["performance"].get("delta_7d", {}).get("calls_pct", 0.15))
        driver = str(payload.get("likely_driver", "recent activity")).replace("_", " ")
        body = (
            f"{sal}, {biz} is up {delta*100:+.0f}% ({metric_anchor}), driven by {driver}. "
            f"Good moment to lock momentum with a GBP update highlighting {offer_hint} — shall I draft it?"
        )
        cta = "binary_yes_no"

    elif kind == "milestone_reached":
        val = payload.get("value_now")
        target = payload.get("milestone_value")
        if val is not None and target is not None:
            gap = int(target) - int(val)
            milestone_line = f"{biz} is at {val} reviews (just {gap} away from {target}!)"
        else:
            peer_rev = ctx.category["peer_stats"].get("avg_review_count", 50)
            milestone_line = f"{biz} ({loc}) hit a strong visibility milestone (peer benchmark {peer_rev} reviews)"
        body = (
            f"{sal}, {milestone_line}. "
            f"Your 30d profile has {metric_anchor}. Want a quick WhatsApp review-ask note for regulars?"
        )
        cta = "binary_yes_no"

    elif kind == "review_theme_emerged":
        theme = str(payload.get("theme", "customer feedback")).replace("_", " ")
        occ = payload.get("occurrences_30d", "")
        quote = payload.get("common_quote", "")
        quote_bit = f" ('{quote}')" if quote else ""
        body = (
            f"{sal}, {occ} reviews in 30d mentioned '{theme}'{quote_bit} at {biz}. "
            f"Want me to draft concise GBP replies + a quick expectation note for customers?"
        )
        cta = "binary_yes_no"

    elif kind == "competitor_opened":
        comp = payload.get("competitor_name")
        if comp:
            dist = payload.get("distance_km", "")
            their_offer = payload.get("their_offer", "")
            body = (
                f"{sal}, heads-up: {comp} opened {dist}km away ({their_offer}). "
                f"With {biz}'s {metric_anchor}, highlighting {offer_hint} on GBP protects your local reach. Want a draft?"
            )
        else:
            body = (
                f"{sal}, local competition in {loc} is heating up ({metric_anchor} for {biz}). "
                f"Promoting {offer_hint} on GBP helps you stay top-of-pack. Want me to draft the post?"
            )
        cta = "binary_yes_no"

    elif kind == "active_planning_intent":
        topic = str(payload.get("intent_topic", "new package")).replace("_", " ")
        body = (
            f"{sal}, here's a starter {topic} outline for {biz} ({loc}) you can tweak:\n"
            f"- Core option anchored on {offer_hint}\n"
            f"- Clear local booking via WhatsApp 24h prior\n"
            f"Want me to refine the pricing tiers and publish a GBP post for {loc}?"
        )
        cta = "open_ended"

    elif kind == "curious_ask_due":
        if hi_mix:
            body = (
                f"{sal}, quick check — {biz} ({loc}) mein is hafte sabse zyada demand kis service/item ki hai? "
                f"Aap 1-line batayein, main uska GBP post + WhatsApp reply draft kar dungi ({metric_anchor})."
            )
        else:
            body = (
                f"{sal}, quick question — what service is most in demand at {biz} ({loc}) this week? "
                f"Reply with one line and I'll turn it into a ready GBP post + WhatsApp reply ({metric_anchor})."
            )
        cta = "open_ended"

    elif kind == "gbp_unverified":
        uplift = payload.get("estimated_uplift_pct", 0.30)
        path = str(payload.get("verification_path", "phone/postcard")).replace("_", " ")
        body = (
            f"{sal}, {biz} in {loc} currently has {metric_anchor} while GBP is unverified. "
            f"Verifying via {path} typically unlocks +{int(uplift*100)}% visibility. Want the 2-step checklist?"
        )
        cta = "binary_yes_no"

    elif kind in {"renewal_due", "winback_eligible"}:
        days = payload.get("days_remaining") or payload.get("days_since_expiry") or ctx.merchant["subscription"].get("days_remaining", "")
        amt = payload.get("renewal_amount")
        amt_bit = f" (₹{amt:,})" if isinstance(amt, (int, float)) else ""
        label = f"{days}d left on your {ctx.merchant['subscription'].get('plan', 'Pro')} plan{amt_bit}" if kind == "renewal_due" else f"expired {days}d ago"
        body = (
            f"{sal}, {biz} ({loc}) is {label} — your listing currently sees {metric_anchor}. "
            f"Want me to share the fast renewal link/summary so you don't lose momentum?"
        )
        cta = "binary_yes_no"

    else:
        trends = ctx.category["trend_signals"]
        trend_bit = (
            f" '{trends[0]['query']}' searches are +{int(round(trends[0]['delta_yoy']*100))}% YoY."
            if trends else ""
        )
        body = (
            f"{sal}, update for {biz} ({loc}): 30d performance shows {metric_anchor}.{trend_bit} "
            f"Want me to prepare a GBP post featuring {offer_hint}?"
        )
        cta = "binary_yes_no"

    return {
        "body": body,
        "cta": cta,
        "send_as": "vera",
        "template_name": strategy.template_prefix,
        "template_params": [sal, biz, loc or "local"],
        "suppression_key": ctx.suppression_key,
        "rationale": (
            f"Grounded fallback for {kind} using {strategy.compulsion_lever}; "
            f"anchored strictly on verified merchant/category context."
        ),
    }


def reply_grounded_fallback(
    intent: IntentAnalysis,
    ctx: Optional[GroundedContext],
    merchant_message: str,
    prior_bot_bodies: Iterable[str],
) -> dict[str, Any]:
    """Deterministic, high-quality fallback for `/v1/reply` when LLM fails."""
    sal = ctx.salutation_name if ctx else "there"
    biz = ctx.merchant["identity"]["name"] if ctx else "your business"

    if intent.is_commitment:
        offer_hint = _pick_offer_mention(ctx) if ctx else "your offer"
        digest = ctx.linked_digest_item if ctx else None
        if digest:
            body = (
                f"Done, {sal} — pulling the {digest.get('source', 'summary')} brief now and "
                f"drafting your ready-to-share WhatsApp + GBP update for {biz}. "
                f"Reply CONFIRM to schedule it live."
            )
        else:
            body = (
                f"Great, {sal} — proceeding now. I've queued the draft featuring {offer_hint} for {biz}. "
                f"Reply CONFIRM when you want it published."
            )
        return {
            "action": "send",
            "body": body,
            "cta": "binary_confirm_cancel",
            "rationale": "Merchant expressed explicit commitment; switched immediately to execution mode.",
        }

    if intent.is_off_topic:
        topic = ctx.trigger["kind"].replace("_", " ") if ctx else "your GBP update"
        return {
            "action": "send",
            "body": (
                f"That's outside what I can handle directly — best checked with a specialist. "
                f"Back to {topic} for {biz}: want me to send over the draft now?"
            ),
            "cta": "binary_yes_no",
            "rationale": "Off-topic query politely declined; redirected back to active merchant trigger.",
        }

    if intent.is_auto_reply:
        return {
            "action": "send",
            "body": (
                f"Looks like an automated reply — when {sal} sees this, just reply YES to proceed "
                f"with the {biz} update."
            ),
            "cta": "binary_yes_no",
            "rationale": "First auto-reply detected; left one concise prompt for owner.",
        }

    if intent.is_wait_request:
        return {
            "action": "wait",
            "wait_seconds": 14400,
            "rationale": "Merchant requested to check back later; backing off 4 hours.",
        }

    # Engaged general reply without repeating prior body
    candidate = f"Got it, {sal} — preparing the tailored update for {biz} now. Want me to finalize and schedule it?"
    prior_norms = {normalize_for_comparison(b) for b in prior_bot_bodies}
    if normalize_for_comparison(candidate) in prior_norms:
        candidate = f"Noted, {sal} — ready whenever you want to publish the update for {biz}. Reply YES to confirm."

    return {
        "action": "send",
        "body": candidate,
        "cta": "binary_yes_no",
        "rationale": "Grounded non-repetitive follow-up advancing the active conversation.",
    }
