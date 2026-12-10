"""
Intent & Signal Analyzer — Deterministic pre-LLM classifier for inbound replies.

Detects:
  1. Verbatim / near-verbatim repeated messages (universal auto-reply signal)
  2. Known WhatsApp Business auto-reply templates (English + Hinglish)
  3. Hostile / explicit opt-out requests
  4. Explicit commitment / action-handoff phrases ("let's do it", "go ahead")
  5. Explicit deferrals / busy ("call later", "tomorrow")
  6. Off-topic / out-of-scope requests (GST, tax, passport, cricket, etc.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


AUTO_REPLY_PATTERNS = [
    r"thank\s*you\s*for\s*contacting",
    r"thanks\s*for\s*(reaching\s*out|messaging|contacting)",
    r"our\s*team\s*will\s*(respond|get\s*back)",
    r"we\s*will\s*get\s*back\s*(to\s*you)?",
    r"automated\s*(response|reply|message|assistant)",
    r"auto[\s-]*reply",
    r"out\s*of\s*(the\s*)?office",
    r"please\s*leave\s*(your|a)\s*message",
    r"currently\s*(unavailable|away|busy|closed|out)",
    r"we\s*are\s*(not\s*available|closed|away)",
    r"(aapki|apki)\s*jaankari",
    r"hamari\s*team\s*tak",
    r"business\s*hours",
    r"shukri(ya|yaa).*team",
]

HOSTILE_PATTERNS = [
    r"\bstop\s*(messag|text|send|ping|spam|bother|contact)",
    r"\bnot\s*interested\b",
    r"\bdon.?t\s*(contact|message|bother|call|text|ping)",
    r"\bdo\s*not\s*(contact|message|bother|call|text)",
    r"\bunsubscribe\b",
    r"\bopt\s*out\b",
    r"\bspam(ming)?\b",
    r"\buseless\b",
    r"\bbakwas\b",
    r"\bband\s*karo\b",
    r"\bmat\s*bhejo\b",
    r"\bbleave\s*me\s*alone\b",
    r"\bblock\s*(kar|you|this)\b",
    r"\bplease\s*stop\b",
    r"\bno\s*more\s*messages\b",
]

COMMITMENT_PATTERNS = [
    r"\b(let.?s|lets)\s*(do\s*it|go|start|proceed)\b",
    r"\bok(ay)?\s*(,|\s)*(go\s*ahead|let.?s\s*do|do\s*it|proceed|start|send|done)\b",
    r"\b(yes|yeah|yep|ha|haan|ji)\s*(,|\s)*(please|go|do|send|proceed|confirm|sure|draft|schedule)\b",
    r"\bgo\s*ahead\b",
    r"\bproceed\b",
    r"\bconfirm\b",
    r"\bkar\s*do\b",
    r"\bbhej\s*do\b",
    r"\bshuru\s*kar",
    r"\bship\s*it\b",
    r"\bwhat.?s\s*next\b",
    r"\bmujhe\s*(magicpin\s*)?(judna|judrna|join)\b",
    r"\bi\s*want\s*to\s*(join|sign\s*up|start|activate)\b",
    r"\bsign\s*me\s*up\b",
    r"\bcount\s*me\s*in\b",
    r"^[12]$",
    r"\breply\s*[12]\b",
]

WAIT_PATTERNS = [
    r"\b(busy\s*right\s*now|in\s*a\s*(meeting|surgery|patient|consultation))\b",
    r"\b(later|tomorrow|kal\s*baat|baad\s*mein|abhi\s*busy)\b",
    r"\bgive\s*me\s*(some\s*)?time\b",
    r"\bcheck\s*later\b",
]

OFF_TOPIC_PATTERNS = [
    r"\bgst\b",
    r"\bincome\s*tax\b",
    r"\bitr\b",
    r"\bpassport\b",
    r"\baadhaar\b",
    r"\bpan\s*card\b",
    r"\bvoter\s*(id|card)\b",
    r"\bcricket\b",
    r"\bweather\b",
    r"\bflight\b",
    r"\btrain\s*ticket\b",
    r"\bpersonal\s*loan\b",
    r"\bbank\s*account\b",
]

QUALIFYING_PHRASES = (
    "would you",
    "do you",
    "can you tell",
    "what if",
    "how about",
    "could you share whether",
    "which of these",
)


@dataclass(frozen=True)
class IntentAnalysis:
    """Structured intent classification for an inbound message."""

    is_auto_reply: bool
    is_verbatim_repeat: bool
    auto_reply_count: int
    is_hostile: bool
    is_commitment: bool
    is_wait_request: bool
    is_off_topic: bool


def normalize_for_comparison(text: str) -> str:
    """Normalize text for case-insensitive, punctuation-insensitive duplicate detection."""
    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def analyze_reply(
    message: str,
    prior_inbound_messages: Iterable[str],
    prior_auto_reply_count: int = 0,
) -> IntentAnalysis:
    """
    Classify an incoming merchant/customer reply.

    Detects auto-replies both by known canned phrasing AND by verbatim repetition
    across prior turns (per challenge-brief §12: repeated verbatim message = auto-reply).
    """
    msg_lower = message.lower().strip()
    norm_msg = normalize_for_comparison(message)
    prior_norms = [normalize_for_comparison(m) for m in prior_inbound_messages if m.strip()]
    verbatim_hits = sum(1 for p in prior_norms if p and p == norm_msg)
    is_verbatim_repeat = verbatim_hits >= 1

    pattern_auto = any(re.search(p, msg_lower) for p in AUTO_REPLY_PATTERNS)
    is_hostile = any(re.search(p, msg_lower) for p in HOSTILE_PATTERNS)
    raw_commit = any(re.search(p, msg_lower) for p in COMMITMENT_PATTERNS)

    is_auto = pattern_auto or (is_verbatim_repeat and not raw_commit and not is_hostile)
    # Hostile opt-outs and canned auto-replies override commitment/wait signals
    is_commit = (not is_hostile) and (not is_auto) and raw_commit
    is_wait_req = (not is_hostile) and (not is_auto) and (not is_commit) and any(
        re.search(p, msg_lower) for p in WAIT_PATTERNS
    )
    is_off_topic = (not is_hostile) and any(
        re.search(p, msg_lower) for p in OFF_TOPIC_PATTERNS
    )

    if is_auto:
        # If first auto-reply was missed because wording was novel and caught only on repeat #2,
        # promote auto_reply_count to at least 2 so backoff triggers immediately.
        if is_verbatim_repeat and prior_auto_reply_count == 0:
            new_auto_count = verbatim_hits + 1
        else:
            new_auto_count = prior_auto_reply_count + 1
    else:
        new_auto_count = 0

    return IntentAnalysis(
        is_auto_reply=is_auto,
        is_verbatim_repeat=is_verbatim_repeat,
        auto_reply_count=new_auto_count,
        is_hostile=is_hostile,
        is_commitment=is_commit,
        is_wait_request=is_wait_req,
        is_off_topic=is_off_topic,
    )


def contains_qualifying_question(body: str) -> bool:
    """Return True if a body falls back into asking qualifying questions instead of acting."""
    lower = body.lower()
    return any(phrase in lower for phrase in QUALIFYING_PHRASES)


def resolve_fast_path_reply(intent: IntentAnalysis) -> dict | None:
    """
    Shared deterministic fast-path decisions for auto-replies and hostile opt-outs.
    Returns an action payload dict if handled immediately without an LLM call, else None.
    """
    if intent.auto_reply_count >= 3:
        return {
            "action": "end",
            "rationale": (
                f"Auto-reply detected {intent.auto_reply_count}x in a row. "
                "Zero human engagement signal; closing conversation."
            ),
        }

    if intent.auto_reply_count == 2:
        return {
            "action": "wait",
            "wait_seconds": 14400,
            "rationale": (
                "Repeated automated reply detected; owner unavailable. "
                "Backing off 4 hours before re-engaging."
            ),
        }

    if intent.is_hostile:
        return {
            "action": "send",
            "body": (
                "Apologies — I won't message again. If anything changes, "
                "you can always restart with 'Hi Vera'."
            ),
            "cta": "none",
            "rationale": (
                "Explicit merchant opt-out/frustration; sending one-line apology "
                "and suppressing future messages for this merchant."
            ),
        }

    return None
