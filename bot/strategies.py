"""
Trigger-Kind Strategy Registry — Uniform dispatch mapping trigger kinds
to domain-aware composition goals, compulsion levers, and CTA defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    from .grounding import GroundedContext
except ImportError:
    from grounding import GroundedContext


@dataclass(frozen=True)
class TriggerStrategy:
    """Composition strategy for a trigger kind."""

    kind: str
    goal: str
    default_cta: str
    compulsion_lever: str
    guidance: str
    template_prefix: str


_STRATEGIES: dict[str, TriggerStrategy] = {
    "research_digest": TriggerStrategy(
        kind="research_digest",
        goal="Share the linked research/digest finding as a knowledgeable peer and offer the abstract + patient-shareable draft.",
        default_cta="open_ended",
        compulsion_lever="specificity + reciprocity",
        guidance=(
            "Lead with the exact source citation (journal/circular + page/date) and trial numbers (e.g. N, % lift). "
            "Connect it directly to the merchant's own patient/customer cohort or CTR gap. "
            "Offer to pull the short summary or draft a patient-shareable WhatsApp."
        ),
        template_prefix="vera_research_digest_v1",
    ),
    "research_digest_release": TriggerStrategy(
        kind="research_digest_release",
        goal="Share the weekly research digest finding anchored on merchant metrics.",
        default_cta="open_ended",
        compulsion_lever="specificity + reciprocity",
        guidance=(
            "Cite exact source, sample size, and percentage result from the linked digest item. "
            "Tie directly to the merchant's customer aggregate or performance."
        ),
        template_prefix="vera_research_digest_v1",
    ),
    "regulation_change": TriggerStrategy(
        kind="regulation_change",
        goal="Alert the merchant to an exact compliance/regulatory deadline and provide a concrete audit check.",
        default_cta="binary_yes_no",
        compulsion_lever="loss_aversion + specificity",
        guidance=(
            "State the exact authority/circular, effective deadline, and threshold/rule change from the linked digest/payload. "
            "Include the concrete compliance action (e.g. E-speed/RVG check or register audit) and offer a 1-step checklist."
        ),
        template_prefix="vera_compliance_alert_v1",
    ),
    "supply_alert": TriggerStrategy(
        kind="supply_alert",
        goal="Warn about specific affected supply/batches with calm precision and offer affected-customer outreach.",
        default_cta="binary_yes_no",
        compulsion_lever="urgency + effort_externalization",
        guidance=(
            "Cite exact molecule, manufacturer, and batch numbers from payload plus the exact risk scope from digest "
            "(e.g. sub-potency, no safety risk). Tie to merchant's chronic_rx_count if present without inventing counts; "
            "offer to draft the customer replacement WhatsApp."
        ),
        template_prefix="vera_supply_alert_v1",
    ),
    "cde_opportunity": TriggerStrategy(
        kind="cde_opportunity",
        goal="Flag relevant CDE/training event with exact date, credits, and fee.",
        default_cta="binary_yes_no",
        compulsion_lever="curiosity + reciprocity",
        guidance=(
            "Mention speaker, topic, exact date, credits, and fee (free for members / fee amount) from the linked digest item. "
            "Connect to any rising trend signal (e.g. clear aligners / digital impressions) and ask if they want the registration link/details."
        ),
        template_prefix="vera_cde_invite_v1",
    ),
    "ipl_match_today": TriggerStrategy(
        kind="ipl_match_today",
        goal="Give sharp, contrarian operator advice for today's IPL match based on day-of-week data.",
        default_cta="binary_yes_no",
        compulsion_lever="loss_aversion + effort_externalization",
        guidance=(
            "Name the exact match, venue, and start time. Check `is_weeknight` in payload against category digest: "
            "if Saturday/weekend (not weeknight), explicitly advise SKIPPING dine-in match promo because Saturday matches "
            "shift covers down (-12% vs average) to home viewing, and push their active offer as a delivery special instead. "
            "If weeknight, highlight +18% weeknight lift and suggest pushing match combo."
        ),
        template_prefix="vera_ipl_match_v1",
    ),
    "seasonal_perf_dip": TriggerStrategy(
        kind="seasonal_perf_dip",
        goal="Reframe an expected seasonal dip to prevent wasted ad spend and focus on member retention.",
        default_cta="binary_yes_no",
        compulsion_lever="anxiety_preemption + loss_aversion",
        guidance=(
            "Acknowledge their exact dip % and reassure them it matches the seasonal window in category digest/seasonal_beats. "
            "Advise holding acquisition spend until the rebound window and pivoting to retention of their current members/customers "
            "(citing exact active member count or churn %)."
        ),
        template_prefix="vera_seasonal_reframe_v1",
    ),
    "perf_dip": TriggerStrategy(
        kind="perf_dip",
        goal="Surface exact performance drop vs baseline/peers and propose one concrete recovery fix.",
        default_cta="binary_yes_no",
        compulsion_lever="loss_aversion + effort_externalization",
        guidance=(
            "Cite exact 7d/30d numbers (views, calls, CTR vs peer avg). Point to the concrete root cause visible in merchant signals "
            "(e.g., unverified GBP, no active offers, stale posts) and propose one low-friction fix using a category service+price template."
        ),
        template_prefix="vera_perf_dip_v1",
    ),
    "perf_spike": TriggerStrategy(
        kind="perf_spike",
        goal="Highlight a verified performance jump and convert momentum into a high-leverage GBP/offer move.",
        default_cta="binary_yes_no",
        compulsion_lever="curiosity + social_proof",
        guidance=(
            "Quote the exact spike metric and driver from payload/performance. Explain what peer/trend signal it aligns with, "
            "and suggest one immediate action to lock in the gain."
        ),
        template_prefix="vera_perf_spike_v1",
    ),
    "milestone_reached": TriggerStrategy(
        kind="milestone_reached",
        goal="Celebrate a verified review/performance milestone (or imminent milestone) and nudge next step.",
        default_cta="binary_yes_no",
        compulsion_lever="social_proof + curiosity",
        guidance=(
            "Cite the exact current count and milestone target (e.g. 145 reviews, 5 away from 150) plus peer benchmark "
            "or positive review theme, and offer a low-effort celebratory GBP post or review-card prompt."
        ),
        template_prefix="vera_milestone_v1",
    ),
    "competitor_opened": TriggerStrategy(
        kind="competitor_opened",
        goal="Alert merchant to nearby competitor activity with verifiable facts and suggest counter-positioning.",
        default_cta="binary_yes_no",
        compulsion_lever="loss_aversion + effort_externalization",
        guidance=(
            "Only cite competitor name, distance, and offer if present in payload; if placeholder payload, focus purely on "
            "local search/peer CTR gap without inventing any competitor name! Contrast with merchant's active offer or category offer."
        ),
        template_prefix="vera_competitor_alert_v1",
    ),
    "review_theme_emerged": TriggerStrategy(
        kind="review_theme_emerged",
        goal="Flag a recurring customer review theme with exact count/quote and offer a practical response/fix.",
        default_cta="binary_yes_no",
        compulsion_lever="reciprocity + effort_externalization",
        guidance=(
            "Cite exact theme, occurrence count, and quote (from payload or merchant review_themes) balanced with their positive theme "
            "if present. Offer to draft professional GBP review replies or set up a quick operational expectation post."
        ),
        template_prefix="vera_review_theme_v1",
    ),
    "active_planning_intent": TriggerStrategy(
        kind="active_planning_intent",
        goal="Honor explicit merchant planning interest immediately by delivering a ready-to-edit concrete draft.",
        default_cta="open_ended",
        compulsion_lever="effort_externalization",
        guidance=(
            "Do NOT ask basic qualifying questions — reference their last message directly and deliver a crisp, structured "
            "starter plan/package grounded in their locality, active offers, and category pricing patterns, then ask what to adjust or launch."
        ),
        template_prefix="vera_planning_draft_v1",
    ),
    "curious_ask_due": TriggerStrategy(
        kind="curious_ask_due",
        goal="Ask one focused question about live demand and promise to turn their reply into a GBP post/WA reply.",
        default_cta="open_ended",
        compulsion_lever="asking_the_merchant + effort_externalization",
        guidance=(
            "Reference their specific business/performance or active offer to guess/anchor the question, ask what's most in demand "
            "this week, and offer to convert their 1-line reply into a ready GBP post + WhatsApp auto-reply."
        ),
        template_prefix="vera_curious_ask_v1",
    ),
    "gbp_unverified": TriggerStrategy(
        kind="gbp_unverified",
        goal="Highlight the measurable visibility cost of an unverified GBP and guide them to verify in one step.",
        default_cta="binary_yes_no",
        compulsion_lever="loss_aversion + effort_externalization",
        guidance=(
            "Reference their exact views/calls vs category peer average and the verification uplift/path from payload "
            "(e.g. +30% uplift via postcard or phone verification). Ask a single YES/NO to walk them through verification."
        ),
        template_prefix="vera_gbp_verify_v1",
    ),
    "renewal_due": TriggerStrategy(
        kind="renewal_due",
        goal="Remind about subscription renewal anchored on concrete value/performance and retention gap.",
        default_cta="binary_yes_no",
        compulsion_lever="loss_aversion + specificity",
        guidance=(
            "State exact plan, days remaining, and renewal amount if in payload, anchored on their 30d views/calls/lapsed cohort "
            "so renewal feels tied to clear ROI rather than a generic billing nudge."
        ),
        template_prefix="vera_renewal_v1",
    ),
    "winback_eligible": TriggerStrategy(
        kind="winback_eligible",
        goal="Re-engage an expired merchant with concrete performance loss since expiry and a fast restart path.",
        default_cta="binary_yes_no",
        compulsion_lever="loss_aversion + effort_externalization",
        guidance=(
            "Cite exact days since expiry, performance drop, and lapsed customer count from payload/merchant context. "
            "Keep tone respectful and low-pressure with a single binary restart question."
        ),
        template_prefix="vera_winback_v1",
    ),
    "dormant_with_vera": TriggerStrategy(
        kind="dormant_with_vera",
        goal="Re-open conversation with a dormant merchant using a fresh verified insight or performance hook.",
        default_cta="binary_yes_no",
        compulsion_lever="reciprocity + curiosity",
        guidance=(
            "Acknowledge last topic or quiet period briefly without guilt-tripping. Lead with one concrete number from their "
            "30d/7d performance or category trend signal and offer a done-for-you draft."
        ),
        template_prefix="vera_dormant_reopen_v1",
    ),
    "festival_upcoming": TriggerStrategy(
        kind="festival_upcoming",
        goal="Prepare merchant for upcoming festival/seasonal demand with category-specific offer positioning.",
        default_cta="binary_yes_no",
        compulsion_lever="scarcity_urgency + effort_externalization",
        guidance=(
            "Tie the festival/date or seasonal beat to category trend_signals and either their active offer or a suggested "
            "service+price offer from the category catalog. Offer to schedule the GBP campaign post."
        ),
        template_prefix="vera_festival_prep_v1",
    ),
    "category_seasonal": TriggerStrategy(
        kind="category_seasonal",
        goal="Share seasonal demand shifts with specific percentages and actionable shelf/offer adjustments.",
        default_cta="binary_yes_no",
        compulsion_lever="specificity + effort_externalization",
        guidance=(
            "Quote the exact category seasonal demand shifts (% up/down) and actionable counter/menu/GBP move. "
            "Offer to publish a seasonal GBP update or customer WhatsApp broadcast."
        ),
        template_prefix="vera_seasonal_shift_v1",
    ),
    # Customer-facing strategies (send_as="merchant_on_behalf")
    "recall_due": TriggerStrategy(
        kind="recall_due",
        goal="Send a warm, personalized recall/check-in reminder on behalf of the merchant with clear booking options.",
        default_cta="multi_choice_slot",
        compulsion_lever="specificity + effort_externalization",
        guidance=(
            "Send as the merchant's business/clinic/studio (never as Vera). Honor customer's language_pref and preferred_slots. "
            "If payload has `available_slots`, present them clearly with Reply 1 / 2 or alternate time (`multi_choice_slot`). "
            "Use the merchant's real active offer if relevant. Adapt naturally to the merchant's ACTUAL category even if the trigger kind looks clinical."
        ),
        template_prefix="merchant_recall_v1",
    ),
    "chronic_refill_due": TriggerStrategy(
        kind="chronic_refill_due",
        goal="Send a respectful, accurate recurring refill/care check-in honoring channel (e.g. via family) and language.",
        default_cta="binary_confirm_cancel",
        compulsion_lever="effort_externalization + reciprocity",
        guidance=(
            "If category is pharmacies, list exact molecules, run-out date, saved delivery option, and active senior/delivery offer "
            "(use respectful 'Namaste' if senior citizen / Hindi pref). If merchant is NOT a pharmacy (e.g. dentist/salon/gym), "
            "re-frame smoothly as a recurring care/maintenance check-in tailored to the customer's actual service history and merchant's category!"
        ),
        template_prefix="merchant_refill_v1",
    ),
    "wedding_package_followup": TriggerStrategy(
        kind="wedding_package_followup",
        goal="Follow up warmly from the customer's prior trial anchored on days to wedding and preferred slot.",
        default_cta="binary_yes_no",
        compulsion_lever="urgency + personalization",
        guidance=(
            "Reference owner first name + business + locality, days to wedding / wedding date, prior trial date, and next step window. "
            "Only quote prices present in merchant offers or clearly label suggested package; ask to hold their preferred slot."
        ),
        template_prefix="merchant_bridal_followup_v1",
    ),
    "customer_lapsed_soft": TriggerStrategy(
        kind="customer_lapsed_soft",
        goal="Re-engage a mildly lapsed customer warmly using their visit history, preferred slot, and real merchant offer.",
        default_cta="binary_yes_no",
        compulsion_lever="personalization + reciprocity",
        guidance=(
            "Greet by name in their preferred language, reference last visit or past services naturally (no guilt), and offer "
            "an active merchant offer or convenient preferred slot."
        ),
        template_prefix="merchant_lapsed_soft_v1",
    ),
    "customer_lapsed_hard": TriggerStrategy(
        kind="customer_lapsed_hard",
        goal="Win back a long-lapsed customer with zero-judgment empathy, goal alignment, and low-risk trial/offer.",
        default_cta="binary_yes_no",
        compulsion_lever="no_shame_empathy + risk_reversal",
        guidance=(
            "Zero guilt-tripping. Acknowledge time away warmly, connect to their recorded focus/service (e.g. weight_loss, pediatric), "
            "mention real merchant offer or low-friction trial/checkup, and give a binary YES/reply option."
        ),
        template_prefix="merchant_winback_v1",
    ),
    "appointment_tomorrow": TriggerStrategy(
        kind="appointment_tomorrow",
        goal="Confirm tomorrow's appointment/visit with clear time/location and low-friction confirm CTA.",
        default_cta="binary_confirm_cancel",
        compulsion_lever="effort_externalization",
        guidance=(
            "Keep short, warm, and practical: confirm date/slot, merchant name + locality, and ask to reply CONFIRM or share a reschedule time."
        ),
        template_prefix="merchant_appt_reminder_v1",
    ),
    "trial_followup": TriggerStrategy(
        kind="trial_followup",
        goal="Follow up after a customer's trial session with concrete next session options and parent/channel awareness.",
        default_cta="binary_yes_no",
        compulsion_lever="personalization + momentum",
        guidance=(
            "Check in warmly on their recent trial date, respect channel (e.g. parent WhatsApp if child), and propose the exact next session option "
            "from payload or their preferred slot."
        ),
        template_prefix="merchant_trial_followup_v1",
    ),
}

_DEFAULT_STRATEGY = TriggerStrategy(
    kind="generic",
    goal="Deliver a concise, context-anchored insight with one clear low-friction CTA.",
    default_cta="open_ended",
    compulsion_lever="specificity + effort_externalization",
    guidance=(
        "Anchor on verifiable metrics from merchant performance, peer stats, or trigger payload, match category voice, "
        "and end with a single crisp question or binary CTA."
    ),
    template_prefix="vera_generic_v1",
)


def get_strategy(kind: str) -> TriggerStrategy:
    """Look up the strategy for a trigger kind, falling back to generic."""
    return _STRATEGIES.get(kind, _DEFAULT_STRATEGY)


def build_strategy_directive(ctx: GroundedContext) -> str:
    """Build dynamic strategy instructions adapted to the resolved context."""
    strategy = get_strategy(ctx.trigger["kind"])
    lines = [
        f"TRIGGER STRATEGY ({ctx.trigger['kind']}):",
        f"  Goal: {strategy.goal}",
        f"  Primary compulsion lever: {strategy.compulsion_lever}",
        f"  Preferred CTA type: {strategy.default_cta}",
        f"  Execution guidance: {strategy.guidance}",
    ]

    if ctx.is_customer_facing and ctx.customer:
        chan = ctx.customer.get("preferences", {}).get("channel", "")
        if "parent" in chan:
            lines.append("  CHANNEL NOTE: Message goes to the child's parent — address parent warmly regarding the child.")
        elif "son" in chan or ctx.customer.get("identity", {}).get("senior_citizen"):
            lines.append("  CHANNEL NOTE: Senior-citizen / family-managed WhatsApp — use respectful tone (e.g. 'Namaste').")
        if ctx.trigger["kind"] in {"chronic_refill_due", "recall_due"} and ctx.category["slug"] not in {"pharmacies", "dentists"}:
            lines.append(
                f"  VERTICAL ADAPTATION: Merchant category is '{ctx.category['slug']}'. "
                "Do NOT use pharmacy/dental terms unless appropriate for this category; frame the follow-up around "
                "the customer's actual visit/service history at this business."
            )

    return "\n".join(lines)
