"""
Composer — Orchestrates 4-context grounding, trigger-kind strategy dispatch,
LLM generation, post-LLM validation/repair, and grounded fallback.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

try:
    from .grounding import GroundedContext, ground_contexts
    from .intents import IntentAnalysis
    from .llm_client import get_llm_client
    from .strategies import build_strategy_directive, get_strategy
    from .validator import (
        compose_grounded_fallback,
        parse_json_response,
        reply_grounded_fallback,
        validate_composed_message,
        validate_reply_message,
    )
except ImportError:
    from grounding import GroundedContext, ground_contexts
    from intents import IntentAnalysis
    from llm_client import get_llm_client
    from strategies import build_strategy_directive, get_strategy
    from validator import (
        compose_grounded_fallback,
        parse_json_response,
        reply_grounded_fallback,
        validate_composed_message,
        validate_reply_message,
    )

logger = logging.getLogger(__name__)

_BASE_RULES = """
VOICE & GROUNDING RULES (strict):
- Match the category voice & register ({tone}, {register}).
- FORBIDDEN taboo words (never use): {taboos}
- Match language preference: {language_mode}. Use natural Hindi-English mix when requested.
- Address recipient by name ({salutation}) — never a generic "Hi" alone.
- NEVER fabricate numbers, citations, discounts, offers, or competitor names not in the context.
- Service+price ("Dental Cleaning @ ₹299") beats generic "% off" unless the merchant explicitly runs a % offer.
- NEVER include URLs (no http://, https://, or www. links).
- End with ONE clear primary CTA in the final sentence. Keep concise for WhatsApp.
"""


def _build_compose_prompts(ctx: GroundedContext) -> tuple[str, str]:
    """Build deterministic system + user prompts for initial composition."""
    voice = ctx.category["voice"]
    strategy = get_strategy(ctx.trigger["kind"])
    strategy_block = build_strategy_directive(ctx)

    recipient_rule = (
        f"You are writing ON BEHALF OF {ctx.merchant['identity']['name']} to their customer "
        f"{ctx.customer['identity'].get('name', 'there')} (send_as='merchant_on_behalf'). Never mention Vera."
        if ctx.is_customer_facing and ctx.customer
        else f"You are Vera, magicpin's merchant AI assistant, messaging {ctx.salutation_name} (send_as='vera')."
    )

    system_prompt = (
        f"{recipient_rule}\n"
        f"{_BASE_RULES.format(tone=voice['tone'], register=voice['register'], taboos=voice['vocab_taboo'] or 'none', language_mode=ctx.language_mode, salutation=ctx.salutation_name)}\n"
        f"{strategy_block}\n\n"
        "SCORING CHECKLIST:\n"
        "1. Specificity: weave exact numbers, dates, batch IDs, or journal/circular citations into natural sentences.\n"
        "2. Category & Merchant Fit: use domain vocab, local context, active offers, and prior conversation continuity.\n"
        "3. Restraint on Unverified Claims: only cite merchant offers marked ACTIVE; label catalog templates as suggestions.\n"
        "4. Output ONLY valid JSON with no markdown fences or commentary."
    )

    user_prompt = (
        f"Compose ONE WhatsApp message from this grounded 4-context bundle:\n\n"
        f"{ctx.render_prompt_block()}\n\n"
        f"Return ONLY a single JSON object with keys:\n"
        f'{{\n'
        f'  "body": "<concise WhatsApp message>",\n'
        f'  "cta": "{strategy.default_cta} (one of: binary_yes_no | binary_confirm_cancel | open_ended | multi_choice_slot | none)",\n'
        f'  "send_as": "{ctx.send_as}",\n'
        f'  "template_name": "{strategy.template_prefix}",\n'
        f'  "template_params": ["<param1>", "<param2>", "<param3>"],\n'
        f'  "suppression_key": "{ctx.suppression_key}",\n'
        f'  "rationale": "<2 sentences: exact compulsion lever + context facts used>"\n'
        f'}}'
    )
    return system_prompt, user_prompt


def _build_reply_prompts(
    ctx: Optional[GroundedContext],
    conversation_turns: list[dict[str, Any]],
    merchant_message: str,
    intent: IntentAnalysis,
) -> tuple[str, str]:
    """Build system + user prompts for multi-turn `/v1/reply` handling."""
    tone = ctx.category["voice"]["tone"] if ctx else "peer_colleague"
    register = ctx.category["voice"]["register"] if ctx else "helpful_peer"
    taboos = ctx.category["voice"]["vocab_taboo"] if ctx else []
    lang_mode = ctx.language_mode if ctx else "english"
    sal = ctx.salutation_name if ctx else "there"

    conv_lines = "\n".join(
        f"  Turn {t.get('turn_number', '?')} [{t.get('from_role', '?')}]: {t.get('body', '')[:220]}"
        for t in conversation_turns[-6:]
    ) or "  (first reply)"

    mode_directives: list[str] = []
    if intent.is_commitment:
        mode_directives.append(
            "CRITICAL — EXPLICIT COMMITMENT DETECTED: Switch IMMEDIATELY to ACTION MODE. "
            "Execute/confirm the next concrete step right now. DO NOT ask any qualifying questions "
            "(no 'would you', 'do you', 'can you tell', 'what if', 'how about')."
        )
    if intent.is_off_topic:
        mode_directives.append(
            "OFF-TOPIC QUERY DETECTED: Politely state in one short clause that this is outside what you can handle, "
            "and smoothly redirect back to the active business trigger."
        )
    if intent.is_auto_reply:
        mode_directives.append(
            f"AUTO-REPLY DETECTED (count={intent.auto_reply_count}): Flag gently once for the owner with a single YES CTA."
        )

    system_prompt = (
        f"You are Vera (or acting as merchant_on_behalf when customer-facing) in an ongoing WhatsApp conversation.\n"
        f"{_BASE_RULES.format(tone=tone, register=register, taboos=taboos or 'none', language_mode=lang_mode, salutation=sal)}\n"
        "CONVERSATION RULES:\n"
        "- NEVER repeat a previous message verbatim.\n"
        "- Do NOT re-introduce yourself.\n"
        + ("\n".join(mode_directives) + "\n" if mode_directives else "")
        + "\nReturn ONLY valid JSON: "
        '{"action": "send|wait|end", "body": "...", "cta": "binary_yes_no|binary_confirm_cancel|open_ended|none", "wait_seconds": 3600, "rationale": "..."}'
    )

    context_text = ctx.render_prompt_block() if ctx else "No extra context loaded."
    user_prompt = (
        f"CONTEXT:\n{context_text}\n\n"
        f"CONVERSATION SO FAR:\n{conv_lines}\n\n"
        f"LATEST INBOUND MESSAGE:\n\"{merchant_message}\"\n\n"
        "Respond with ONLY the JSON object."
    )
    return system_prompt, user_prompt


def _finalize_composition(
    raw_text: Optional[str],
    ctx: GroundedContext,
) -> tuple[dict[str, Any], list[str]]:
    parsed = parse_json_response(raw_text)
    if not parsed:
        return {}, ["invalid_json"]
    return validate_composed_message(parsed, ctx)


def _finalize_reply(
    raw_text: Optional[str],
    ctx: Optional[GroundedContext],
    intent: IntentAnalysis,
    prior_bot_bodies: Iterable[str],
) -> tuple[dict[str, Any], list[str]]:
    parsed = parse_json_response(raw_text)
    if not parsed:
        return {}, ["invalid_json"]
    return validate_reply_message(parsed, ctx, intent, prior_bot_bodies)


def _repair_prompt(user_prompt: str, violations: list[str]) -> str:
    return (
        f"{user_prompt}\n\n"
        f"CORRECTION REQUIRED — your previous output failed checks: {', '.join(violations)}. "
        "Fix all listed issues strictly and return ONLY valid JSON."
    )


def _is_acceptable_composition(violations: list[str]) -> bool:
    """URLs are already sanitized by validator; only retry on content-breaking errors."""
    hard = [v for v in violations if v != "contains_url"]
    return len(hard) == 0


async def compose_message_async(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compose a proactive message asynchronously using the 4-context framework."""
    ctx = ground_contexts(category, merchant, trigger, customer)
    client = get_llm_client()
    system_prompt, user_prompt = _build_compose_prompts(ctx)

    raw = await client.complete_async(system_prompt, user_prompt)
    if raw is not None:
        sanitized, violations = _finalize_composition(raw, ctx)
        if _is_acceptable_composition(violations):
            return sanitized
        logger.info(f"Composition validation retry ({ctx.trigger['id']}): {violations}")
        raw_retry = await client.complete_async(system_prompt, _repair_prompt(user_prompt, violations))
        sanitized_retry, retry_violations = _finalize_composition(raw_retry, ctx)
        if _is_acceptable_composition(retry_violations):
            return sanitized_retry

    return compose_grounded_fallback(ctx)


def compose_message(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Synchronous composition entry point (used by `bot.compose()` and batch scripts)."""
    ctx = ground_contexts(category, merchant, trigger, customer)
    client = get_llm_client()
    system_prompt, user_prompt = _build_compose_prompts(ctx)

    raw = client.complete_sync(system_prompt, user_prompt)
    if raw is not None:
        sanitized, violations = _finalize_composition(raw, ctx)
        if _is_acceptable_composition(violations):
            return sanitized
        logger.info(f"Sync composition validation retry ({ctx.trigger['id']}): {violations}")
        raw_retry = client.complete_sync(system_prompt, _repair_prompt(user_prompt, violations))
        sanitized_retry, retry_violations = _finalize_composition(raw_retry, ctx)
        if _is_acceptable_composition(retry_violations):
            return sanitized_retry

    return compose_grounded_fallback(ctx)


async def compose_reply_async(
    category: Optional[dict[str, Any]],
    merchant: Optional[dict[str, Any]],
    trigger: Optional[dict[str, Any]],
    customer: Optional[dict[str, Any]],
    conversation_turns: list[dict[str, Any]],
    merchant_message: str,
    intent: IntentAnalysis,
    prior_bot_bodies: Iterable[str],
) -> dict[str, Any]:
    """Compose a reply asynchronously with validation and single-pass repair."""
    ctx = ground_contexts(category, merchant, trigger, customer) if merchant else None
    client = get_llm_client()
    system_prompt, user_prompt = _build_reply_prompts(ctx, conversation_turns, merchant_message, intent)

    raw = await client.complete_async(system_prompt, user_prompt)
    if raw is not None:
        sanitized, violations = _finalize_reply(raw, ctx, intent, prior_bot_bodies)
        if _is_acceptable_composition(violations):
            return sanitized
        logger.info(f"Reply validation retry: {violations}")
        raw_retry = await client.complete_async(system_prompt, _repair_prompt(user_prompt, violations))
        sanitized_retry, retry_violations = _finalize_reply(raw_retry, ctx, intent, prior_bot_bodies)
        if _is_acceptable_composition(retry_violations):
            return sanitized_retry

    return reply_grounded_fallback(intent, ctx, merchant_message, prior_bot_bodies)


def compose_reply(
    category: Optional[dict[str, Any]],
    merchant: Optional[dict[str, Any]],
    trigger: Optional[dict[str, Any]],
    customer: Optional[dict[str, Any]],
    conversation_turns: list[dict[str, Any]],
    merchant_message: str,
    intent: IntentAnalysis,
    prior_bot_bodies: Iterable[str],
) -> dict[str, Any]:
    """Synchronous reply composer (used by `conversation_handlers.respond()`)."""
    ctx = ground_contexts(category, merchant, trigger, customer) if merchant else None
    client = get_llm_client()
    system_prompt, user_prompt = _build_reply_prompts(ctx, conversation_turns, merchant_message, intent)

    raw = client.complete_sync(system_prompt, user_prompt)
    if raw is not None:
        sanitized, violations = _finalize_reply(raw, ctx, intent, prior_bot_bodies)
        if _is_acceptable_composition(violations):
            return sanitized
        raw_retry = client.complete_sync(system_prompt, _repair_prompt(user_prompt, violations))
        sanitized_retry, retry_violations = _finalize_reply(raw_retry, ctx, intent, prior_bot_bodies)
        if _is_acceptable_composition(retry_violations):
            return sanitized_retry

    return reply_grounded_fallback(intent, ctx, merchant_message, prior_bot_bodies)
