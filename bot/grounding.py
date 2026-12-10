"""
Context Grounding Engine — Resolves cross-context references, peer comparisons,
customer opt-in eligibility, and clean factual summaries without fabrication.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

try:
    from .schemas import (
        normalize_category,
        normalize_customer,
        normalize_merchant,
        normalize_trigger,
    )
except ImportError:
    from schemas import (
        normalize_category,
        normalize_customer,
        normalize_merchant,
        normalize_trigger,
    )

# Map trigger kinds to digest item kinds for automatic semantic matching
_TRIGGER_TO_DIGEST_KIND = {
    "research_digest": "research",
    "research_digest_release": "research",
    "regulation_change": "compliance",
    "cde_opportunity": "cde",
    "supply_alert": "alert",
    "category_seasonal": "seasonal",
    "seasonal_perf_dip": "seasonal",
    "ipl_match_today": "seasonal",
}


@dataclass
class GroundedContext:
    """Resolved, cross-referenced view of the 4 contexts for composition."""

    category: dict[str, Any]
    merchant: dict[str, Any]
    trigger: dict[str, Any]
    customer: Optional[dict[str, Any]]
    is_customer_facing: bool
    send_as: str
    customer_eligible: bool
    skip_reason: str
    linked_digest_item: Optional[dict[str, Any]]
    linked_patient_content: Optional[dict[str, Any]]
    active_offers: list[dict[str, Any]]
    expired_offers: list[dict[str, Any]]
    catalog_suggestions: list[dict[str, Any]]
    peer_comparisons: list[str] = field(default_factory=list)
    salutation_name: str = ""
    language_mode: str = "english"
    suppression_key: str = ""
    is_placeholder_trigger: bool = False

    def render_prompt_block(self) -> str:
        """Render a concise, information-dense structured context block for the LLM."""
        cat = self.category
        merch = self.merchant
        trig = self.trigger
        voice = cat["voice"]
        peer = cat["peer_stats"]
        ident = merch["identity"]
        perf = merch["performance"]
        delta = perf.get("delta_7d", {})
        sub = merch["subscription"]

        lines: list[str] = [
            f"CATEGORY: {cat['slug']} ({cat['display_name']})",
            f"  Voice: tone={voice['tone']}, register={voice['register']}, code_mix={voice['code_mix']}",
            f"  Allowed vocab: {', '.join(voice['vocab_allowed'][:12]) or 'domain standard'}",
            f"  Taboo words (FORBIDDEN): {', '.join(voice['vocab_taboo']) or 'none'}",
            (
                f"  Peer benchmarks ({peer.get('scope', 'peers')}): "
                f"avg_rating={peer.get('avg_rating', '?')}, "
                f"avg_reviews={peer.get('avg_review_count', '?')}, "
                f"avg_views_30d={peer.get('avg_views_30d', '?')}, "
                f"avg_calls_30d={peer.get('avg_calls_30d', '?')}, "
                f"avg_ctr={peer.get('avg_ctr', '?')}"
            ),
        ]

        if self.linked_digest_item:
            d = self.linked_digest_item
            lines.append("  PRIMARY LINKED DIGEST ITEM (USE THIS EXACT SOURCE/FACTS):")
            lines.append(
                f"    [{d.get('id', '')}] ({d.get('kind', '')}) {d.get('title', '')}"
            )
            lines.append(
                f"    Source: {d.get('source', 'unknown')}"
                + (f" | trial_n={d['trial_n']}" if d.get("trial_n") else "")
                + (f" | segment={d['patient_segment']}" if d.get("patient_segment") else "")
                + (f" | date={d['date']}" if d.get("date") else "")
                + (f" | credits={d['credits']}" if d.get("credits") else "")
            )
            if d.get("summary"):
                lines.append(f"    Summary: {d['summary']}")
            if d.get("actionable"):
                lines.append(f"    Actionable advice: {d['actionable']}")

        other_digest = [
            d for d in cat["digest"]
            if not self.linked_digest_item or d.get("id") != self.linked_digest_item.get("id")
        ]
        if other_digest:
            lines.append("  Other category digest items:")
            for d in other_digest[:4]:
                lines.append(
                    f"    - [{d.get('kind', '')}] {d.get('title', '')} "
                    f"(source: {d.get('source', '')}) — {d.get('summary', '')[:160]}"
                )

        if cat["seasonal_beats"]:
            beats = "; ".join(f"{b.get('month_range', '')}: {b.get('note', '')}" for b in cat["seasonal_beats"])
            lines.append(f"  Seasonal beats: {beats}")

        if cat["trend_signals"]:
            trends = "; ".join(
                f"'{t.get('query', '')}' +{int(round(t.get('delta_yoy', 0) * 100))}% YoY"
                for t in cat["trend_signals"][:4]
            )
            lines.append(f"  Trend signals: {trends}")

        if self.linked_patient_content:
            pc = self.linked_patient_content
            lines.append(
                f"  Patient-shareable content [{pc.get('id', '')}]: "
                f"{pc.get('title', '')} — {pc.get('body', '')[:240]}"
            )

        lines.extend([
            "",
            f"MERCHANT: {ident['name']} (id={merch['merchant_id']})",
            f"  Owner first name: {ident['owner_first_name'] or 'unknown'} | Salutation: {self.salutation_name}",
            f"  Location: {ident['locality']}, {ident['city']} | GBP verified: {ident['verified']}",
            f"  Languages: {ident['languages']} | Target language mode: {self.language_mode}",
            (
                f"  Subscription: status={sub.get('status', 'unknown')}, "
                f"plan={sub.get('plan', '?')}, "
                + (
                    f"days_since_expiry={sub.get('days_since_expiry')}"
                    if sub.get("days_since_expiry") is not None
                    else f"days_remaining={sub.get('days_remaining', '?')}"
                )
            ),
            (
                f"  Performance ({perf.get('window_days', 30)}d): "
                f"views={perf.get('views', '?')}, calls={perf.get('calls', '?')}, "
                f"directions={perf.get('directions', '?')}, ctr={perf.get('ctr', '?')}, "
                f"leads={perf.get('leads', '?')}"
            ),
            (
                f"  7d deltas: views={_fmt_pct(delta.get('views_pct'))}, "
                f"calls={_fmt_pct(delta.get('calls_pct'))}, "
                f"ctr={_fmt_pct(delta.get('ctr_pct'))}"
            ),
        ])

        if self.peer_comparisons:
            lines.append(f"  Verified peer comparisons: {' | '.join(self.peer_comparisons)}")

        if self.active_offers:
            lines.append(
                f"  Merchant ACTIVE offers (verified): {', '.join(o.get('title', '') for o in self.active_offers)}"
            )
        else:
            lines.append("  Merchant ACTIVE offers: NONE")

        if self.expired_offers:
            lines.append(
                f"  Merchant expired offers: {', '.join(o.get('title', '') for o in self.expired_offers)}"
            )

        if self.catalog_suggestions:
            lines.append(
                "  Category catalog offer templates (NOT active yet — suggest only as a draft): "
                + ", ".join(o.get("title", "") for o in self.catalog_suggestions[:4])
            )

        if merch["customer_aggregate"]:
            lines.append(f"  Customer aggregate: {json.dumps(merch['customer_aggregate'], ensure_ascii=False)}")
        if merch["signals"]:
            lines.append(f"  Derived signals: {', '.join(merch['signals'])}")
        if merch["review_themes"]:
            rt = "; ".join(
                f"{r.get('theme')} ({r.get('sentiment')}, {r.get('occurrences_30d', 0)}x)"
                + (f" quote='{r['common_quote']}'" if r.get("common_quote") else "")
                for r in merch["review_themes"]
            )
            lines.append(f"  Review themes: {rt}")
        if merch["conversation_history"]:
            lines.append("  Prior Vera conversation history:")
            for turn in merch["conversation_history"][-3:]:
                lines.append(
                    f"    [{turn.get('ts', '')}] {turn.get('from', '')} ({turn.get('engagement', '')}): "
                    f"{turn.get('body', '')[:160]}"
                )

        lines.extend([
            "",
            f"TRIGGER: id={trig['id']}, kind={trig['kind']}, scope={trig['scope']}, source={trig['source']}, urgency={trig['urgency']}/5",
            f"  Payload: {json.dumps(trig['payload'], ensure_ascii=False)}",
        ])
        if self.is_placeholder_trigger:
            lines.append(
                "  NOTE: Trigger payload is minimal/placeholder; anchor your message on REAL verified numbers "
                "from merchant performance, peer comparisons, category digest/trends, or customer relationship above."
            )

        if self.is_customer_facing and self.customer:
            c = self.customer
            ci = c["identity"]
            cr = c["relationship"]
            cp = c["preferences"]
            cc = c["consent"]
            lines.extend([
                "",
                f"CUSTOMER (send_as=merchant_on_behalf): name={ci.get('name', 'there')}, state={c['state']}",
                f"  Language pref: {ci.get('language_pref', 'english')} | Age band: {ci.get('age_band', 'unknown')}"
                + (" | SENIOR CITIZEN" if ci.get("senior_citizen") else ""),
                (
                    f"  Relationship: first_visit={cr.get('first_visit', '?')}, last_visit={cr.get('last_visit', '?')}, "
                    f"visits_total={cr.get('visits_total', 0)}, services={cr.get('services_received', [])}"
                ),
            ])
            extra_rel = {
                k: v for k, v in cr.items()
                if k not in {"first_visit", "last_visit", "visits_total", "services_received", "lifetime_value"}
                and v not in (None, "", [])
            }
            if extra_rel:
                lines.append(f"  Relationship details: {json.dumps(extra_rel, ensure_ascii=False)}")
            extra_prefs = {k: v for k, v in cp.items() if v not in (None, "", [])}
            if extra_prefs:
                lines.append(f"  Preferences & channel: {json.dumps(extra_prefs, ensure_ascii=False)}")
            lines.append(f"  Consent: {json.dumps(cc, ensure_ascii=False)}")

        return "\n".join(lines)


def _fmt_pct(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{val * 100:+.0f}%"
    return "?"


def _evaluate_customer_eligibility(
    trigger: dict[str, Any], customer: Optional[dict[str, Any]]
) -> tuple[bool, str]:
    """Verify opt-in, channel, and contactability before sending on behalf of merchant."""
    if trigger.get("scope") != "customer":
        return True, ""
    if not customer:
        return False, "missing_customer_context"

    identity = customer.get("identity", {})
    prefs = customer.get("preferences", {})
    consent = customer.get("consent", {})

    if prefs.get("reminder_opt_in") is False:
        return False, "customer_opted_out"
    if prefs.get("channel") == "none_recorded":
        return False, "no_contact_channel"
    if identity.get("phone_redacted") is None and "phone_redacted" in identity:
        return False, "no_phone_on_file"
    if not consent.get("opted_in_at") and not consent.get("scope"):
        return False, "missing_customer_consent"

    return True, ""


def _resolve_linked_digest(category: dict[str, Any], trigger: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Find the exact digest item referenced by the trigger payload or kind."""
    digest = category.get("digest") or []
    if not digest:
        return None

    payload = trigger.get("payload") or {}
    # Embedded top_item dict (challenge-brief §4.3 shape)
    if isinstance(payload.get("top_item"), dict):
        return payload["top_item"]

    target_id = (
        payload.get("top_item_id")
        or payload.get("digest_item_id")
        or payload.get("alert_id")
    )
    if target_id:
        for item in digest:
            if item.get("id") == target_id:
                return item

    kind = trigger.get("kind", "")
    digest_kind = _TRIGGER_TO_DIGEST_KIND.get(kind)
    if digest_kind:
        for item in digest:
            if item.get("kind") == digest_kind:
                return item

    return None


def _resolve_patient_content(category: dict[str, Any], trigger: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Select relevant patient-shareable content when appropriate."""
    lib = category.get("patient_content_library") or []
    if not lib:
        return None
    kind = trigger.get("kind", "")
    if kind in {"research_digest", "research_digest_release", "curious_ask_due", "customer_lapsed_soft"}:
        return lib[0]
    return None


def _compute_peer_comparisons(category: dict[str, Any], merchant: dict[str, Any]) -> list[str]:
    """Compute exact, verifiable comparisons between merchant performance and category peers."""
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    notes: list[str] = []

    ctr = perf.get("ctr")
    avg_ctr = peer.get("avg_ctr")
    if isinstance(ctr, (int, float)) and isinstance(avg_ctr, (int, float)) and avg_ctr > 0:
        if ctr < avg_ctr:
            notes.append(f"CTR {ctr*100:.1f}% is below peer avg {avg_ctr*100:.1f}%")
        else:
            notes.append(f"CTR {ctr*100:.1f}% beats peer avg {avg_ctr*100:.1f}%")

    views = perf.get("views")
    avg_views = peer.get("avg_views_30d")
    if isinstance(views, (int, float)) and isinstance(avg_views, (int, float)) and avg_views > 0:
        ratio = (views - avg_views) / avg_views * 100
        direction = "above" if ratio >= 0 else "below"
        notes.append(f"30d views {views:,} ({abs(ratio):.0f}% {direction} peer avg {avg_views:,})")

    calls = perf.get("calls")
    avg_calls = peer.get("avg_calls_30d")
    if isinstance(calls, (int, float)) and isinstance(avg_calls, (int, float)) and avg_calls > 0:
        direction = "above" if calls >= avg_calls else "below"
        notes.append(f"30d calls {calls} ({direction} peer avg {avg_calls})")

    return notes


def _determine_salutation(category_slug: str, merchant: dict[str, Any]) -> str:
    ident = merchant.get("identity") or {}
    owner = (ident.get("owner_first_name") or "").strip()
    if owner:
        if category_slug == "dentists" and not owner.lower().startswith("dr"):
            return f"Dr. {owner}"
        return owner
    return ident.get("name") or "there"


def _determine_language_mode(
    merchant: dict[str, Any],
    customer: Optional[dict[str, Any]],
    is_customer_facing: bool,
) -> str:
    if is_customer_facing and customer:
        pref = (customer.get("identity", {}).get("language_pref") or "english").lower()
        if "hi" in pref:
            return "hindi_english_mix"
        return pref

    langs = [str(x).lower() for x in (merchant.get("identity", {}).get("languages") or ["en"])]
    if "hi" in langs:
        return "english_with_natural_hindi_mix"
    return "english"


def ground_contexts(
    raw_category: Optional[dict[str, Any]],
    raw_merchant: Optional[dict[str, Any]],
    raw_trigger: Optional[dict[str, Any]],
    raw_customer: Optional[dict[str, Any]] = None,
) -> GroundedContext:
    """Normalize and cross-reference all 4 contexts into a GroundedContext."""
    category = normalize_category(raw_category)
    merchant = normalize_merchant(raw_merchant)
    trigger = normalize_trigger(raw_trigger)
    customer = normalize_customer(raw_customer)

    is_customer_facing = trigger["scope"] == "customer" and customer is not None
    send_as = "merchant_on_behalf" if is_customer_facing else "vera"
    customer_eligible, skip_reason = _evaluate_customer_eligibility(trigger, customer)

    linked_digest = _resolve_linked_digest(category, trigger)
    linked_pc = _resolve_patient_content(category, trigger)

    offers = merchant["offers"]
    active_offers = [o for o in offers if o.get("status") == "active"]
    expired_offers = [o for o in offers if o.get("status") != "active"]
    catalog_suggestions = [
        o for o in category["offer_catalog"]
        if o.get("type") in {"service_at_price", "free_trial", "free_service", "free_addon"}
    ] or category["offer_catalog"]

    peer_comparisons = _compute_peer_comparisons(category, merchant)
    salutation_name = _determine_salutation(category["slug"], merchant)
    language_mode = _determine_language_mode(merchant, customer, is_customer_facing)

    sup_key = trigger["suppression_key"].strip()
    if not sup_key:
        cid_part = customer["customer_id"] if customer else merchant["merchant_id"]
        sup_key = f"{trigger['kind']}:{cid_part}:{trigger['id']}"

    payload = trigger["payload"]
    is_placeholder = bool(payload.get("placeholder")) or not payload

    return GroundedContext(
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
        is_customer_facing=is_customer_facing,
        send_as=send_as,
        customer_eligible=customer_eligible,
        skip_reason=skip_reason,
        linked_digest_item=linked_digest,
        linked_patient_content=linked_pc,
        active_offers=active_offers,
        expired_offers=expired_offers,
        catalog_suggestions=catalog_suggestions,
        peer_comparisons=peer_comparisons,
        salutation_name=salutation_name,
        language_mode=language_mode,
        suppression_key=sup_key,
        is_placeholder_trigger=is_placeholder,
    )
