"""
Schemas & Normalizers — Uniform models for the 4-context framework and HTTP API.

Normalizes slight schema differences between the challenge dataset JSON files
and the testing brief payload specifications (e.g. `vocab_taboo` vs `taboos`,
`avg_review_count` vs `avg_reviews`) at the boundary so downstream logic stays clean.
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field

VALID_SCOPES = frozenset({"category", "merchant", "customer", "trigger"})
VALID_CTAS = frozenset({
    "binary_yes_no",
    "binary_confirm_cancel",
    "open_ended",
    "multi_choice_slot",
    "none",
})


class ContextPushRequest(BaseModel):
    """Request schema for POST /v1/context."""

    scope: str
    context_id: str
    version: int = Field(..., ge=1)
    payload: dict[str, Any]
    delivered_at: str


class TickRequest(BaseModel):
    """Request schema for POST /v1/tick."""

    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    """Request schema for POST /v1/reply."""

    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str = "merchant"
    message: str
    received_at: str
    turn_number: int = Field(..., ge=1)


def normalize_category(raw: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Normalize CategoryContext across dataset and testing-brief schemas."""
    data = dict(raw or {})
    voice = dict(data.get("voice") or {})

    # Handle `vocab_taboo` (dataset) vs `taboos` (testing brief §3.1)
    taboos = voice.get("vocab_taboo")
    if taboos is None:
        taboos = voice.get("taboos")
    voice["vocab_taboo"] = list(taboos or [])
    voice["vocab_allowed"] = list(voice.get("vocab_allowed") or [])
    voice["tone"] = voice.get("tone") or "professional"
    voice["register"] = voice.get("register") or "peer_colleague"
    voice["code_mix"] = voice.get("code_mix") or "english"
    voice["salutation_examples"] = list(voice.get("salutation_examples") or [])
    voice["tone_examples"] = list(voice.get("tone_examples") or [])

    peer = dict(data.get("peer_stats") or {})
    if "avg_review_count" not in peer and "avg_reviews" in peer:
        peer["avg_review_count"] = peer["avg_reviews"]

    return {
        "slug": data.get("slug", "unknown"),
        "display_name": data.get("display_name", data.get("slug", "Business")),
        "voice": voice,
        "offer_catalog": list(data.get("offer_catalog") or []),
        "peer_stats": peer,
        "digest": list(data.get("digest") or []),
        "patient_content_library": list(data.get("patient_content_library") or []),
        "seasonal_beats": list(data.get("seasonal_beats") or []),
        "trend_signals": list(data.get("trend_signals") or []),
        "regulatory_authorities": list(data.get("regulatory_authorities") or []),
        "professional_journals": list(data.get("professional_journals") or []),
    }


def normalize_merchant(raw: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Normalize MerchantContext with safe nested defaults."""
    data = dict(raw or {})
    identity = dict(data.get("identity") or {})
    perf = dict(data.get("performance") or {})
    perf["delta_7d"] = dict(perf.get("delta_7d") or {})

    return {
        "merchant_id": data.get("merchant_id", ""),
        "category_slug": data.get("category_slug", ""),
        "identity": {
            "name": identity.get("name", "your business"),
            "owner_first_name": identity.get("owner_first_name", ""),
            "city": identity.get("city", ""),
            "locality": identity.get("locality", ""),
            "place_id": identity.get("place_id", ""),
            "verified": bool(identity.get("verified", True)),
            "languages": list(identity.get("languages") or ["en"]),
            "established_year": identity.get("established_year"),
        },
        "subscription": dict(data.get("subscription") or {}),
        "performance": perf,
        "offers": list(data.get("offers") or []),
        "conversation_history": list(data.get("conversation_history") or []),
        "customer_aggregate": dict(data.get("customer_aggregate") or {}),
        "signals": list(data.get("signals") or []),
        "review_themes": list(data.get("review_themes") or []),
    }


def normalize_trigger(raw: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Normalize TriggerContext with safe defaults."""
    data = dict(raw or {})
    payload = data.get("payload")
    return {
        "id": data.get("id", "trg_unknown"),
        "scope": data.get("scope", "merchant"),
        "kind": data.get("kind", "generic"),
        "source": data.get("source", "internal"),
        "merchant_id": data.get("merchant_id"),
        "customer_id": data.get("customer_id"),
        "payload": dict(payload) if isinstance(payload, dict) else {},
        "urgency": int(data.get("urgency") or 1),
        "suppression_key": data.get("suppression_key") or "",
        "expires_at": data.get("expires_at") or "",
    }


def normalize_customer(raw: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Normalize CustomerContext, or return None if absent."""
    if not raw:
        return None
    data = dict(raw)
    return {
        "customer_id": data.get("customer_id", ""),
        "merchant_id": data.get("merchant_id", ""),
        "identity": dict(data.get("identity") or {}),
        "relationship": dict(data.get("relationship") or {}),
        "state": data.get("state", "active"),
        "preferences": dict(data.get("preferences") or {}),
        "consent": dict(data.get("consent") or {}),
    }
