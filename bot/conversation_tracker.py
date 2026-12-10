"""
Conversation Tracker — Single source of truth for per-conversation state,
turn history, wait cooldowns, suppression-key deduplication, and opt-outs.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional


def parse_iso_timestamp(ts: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into an aware UTC datetime, or None."""
    if not ts:
        return None
    try:
        cleaned = ts.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


@dataclass
class Turn:
    """A single turn in a conversation."""

    turn_number: int
    from_role: str        # "vera" | "merchant_on_behalf" | "merchant" | "customer"
    body: str
    timestamp: str
    action: str = "send"  # "send" | "wait" | "end"


@dataclass
class ConversationState:
    """Full state for one conversation."""

    conversation_id: str
    merchant_id: str
    customer_id: Optional[str]
    trigger_id: str
    send_as: str                  # "vera" | "merchant_on_behalf"
    suppression_key: str = ""
    turns: list[Turn] = field(default_factory=list)
    status: str = "active"        # "active" | "waiting" | "ended"
    wait_until: Optional[datetime] = None
    auto_reply_count: int = 0
    ended_reason: str = ""
    suppressed: bool = False

    @property
    def turn_count(self) -> int:
        return len(self.turns)

    @property
    def last_bot_body(self) -> str:
        """Return the last message the bot sent in this conversation."""
        for turn in reversed(self.turns):
            if turn.from_role in ("vera", "merchant_on_behalf", "bot"):
                return turn.body
        return ""

    def bot_bodies(self) -> list[str]:
        """Return all non-empty messages sent by the bot in this conversation."""
        return [
            t.body for t in self.turns
            if t.from_role in ("vera", "merchant_on_behalf", "bot") and t.body.strip()
        ]

    def inbound_messages(self) -> list[str]:
        """Return all messages sent by the merchant or customer."""
        return [
            t.body for t in self.turns
            if t.from_role in ("merchant", "customer") and t.body.strip()
        ]


class ConversationTracker:
    """
    Thread-safe conversation, cooldown, and suppression store.
    Coordinates conversation lifecycles across `/v1/tick` and `/v1/reply`.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._conversations: dict[str, ConversationState] = {}
        self._suppressed_conversations: set[str] = set()
        self._suppressed_merchants: set[str] = set()
        # (merchant_id, customer_id_or_empty, suppression_key) -> {"status": str, "wait_until": datetime | None}
        self._suppression_records: dict[tuple[str, str, str], dict] = {}

    def next_conversation_id(
        self, merchant_id: str, trigger_id: str, customer_id: Optional[str] = None
    ) -> str:
        """Generate a unique, human-decodable conversation_id that never collides."""
        with self._lock:
            base = f"conv_{merchant_id}_{trigger_id}"
            if customer_id:
                base = f"{base}_{customer_id}"
            if base not in self._conversations:
                return base
            idx = 2
            while f"{base}_r{idx}" in self._conversations:
                idx += 1
            return f"{base}_r{idx}"

    def create(
        self,
        conversation_id: str,
        merchant_id: str,
        customer_id: Optional[str],
        trigger_id: str,
        send_as: str,
        initial_body: str,
        timestamp: str,
        suppression_key: str = "",
    ) -> ConversationState:
        """Register a newly initiated proactive conversation."""
        with self._lock:
            state = ConversationState(
                conversation_id=conversation_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                trigger_id=trigger_id,
                send_as=send_as,
                suppression_key=suppression_key,
            )
            state.turns.append(Turn(
                turn_number=1,
                from_role="vera" if send_as == "vera" else "merchant_on_behalf",
                body=initial_body,
                timestamp=timestamp,
            ))
            self._conversations[conversation_id] = state
            if suppression_key:
                self._suppression_records[(merchant_id, customer_id or "", suppression_key)] = {
                    "status": "active",
                    "wait_until": None,
                }
            return state

    def get(self, conversation_id: str) -> Optional[ConversationState]:
        with self._lock:
            return self._conversations.get(conversation_id)

    def record_inbound_reply(
        self,
        conversation_id: str,
        body: str,
        timestamp: str,
        turn_number: int,
        from_role: str = "merchant",
        merchant_id: Optional[str] = None,
        customer_id: Optional[str] = None,
    ) -> tuple[ConversationState, list[str], int]:
        """
        Record an inbound merchant/customer turn.
        Returns `(state, strictly_prior_inbound_messages, prior_auto_reply_count)`.
        """
        with self._lock:
            state = self._conversations.get(conversation_id)
            if not state:
                state = ConversationState(
                    conversation_id=conversation_id,
                    merchant_id=merchant_id or "",
                    customer_id=customer_id,
                    trigger_id="",
                    send_as="merchant_on_behalf" if from_role == "customer" else "vera",
                )
                self._conversations[conversation_id] = state
            else:
                if merchant_id and not state.merchant_id:
                    state.merchant_id = merchant_id
                if customer_id and not state.customer_id:
                    state.customer_id = customer_id

            prior_inbound = state.inbound_messages()
            prior_auto_count = state.auto_reply_count

            role = from_role if from_role in ("merchant", "customer") else "merchant"
            state.turns.append(Turn(
                turn_number=turn_number,
                from_role=role,
                body=body,
                timestamp=timestamp,
            ))
            return state, prior_inbound, prior_auto_count

    def set_auto_reply_count(self, conversation_id: str, count: int) -> None:
        with self._lock:
            state = self._conversations.get(conversation_id)
            if state:
                state.auto_reply_count = count

    def record_bot_reply(
        self,
        conversation_id: str,
        body: str,
        action: str,
        timestamp: str,
        wait_seconds: int = 0,
    ) -> None:
        """Record the bot's reply turn and update status/wait/suppression state."""
        with self._lock:
            state = self._conversations.get(conversation_id)
            if not state:
                return

            bot_role = "vera" if state.send_as == "vera" else "merchant_on_behalf"
            state.turns.append(Turn(
                turn_number=state.turn_count + 1,
                from_role=bot_role,
                body=body,
                timestamp=timestamp,
                action=action,
            ))

            sup_tuple = (
                (state.merchant_id, state.customer_id or "", state.suppression_key)
                if state.suppression_key else None
            )

            if action == "end":
                state.status = "ended"
                state.ended_reason = "bot_ended"
                state.suppressed = True
                self._suppressed_conversations.add(conversation_id)
                if sup_tuple:
                    self._suppression_records[sup_tuple] = {"status": "ended", "wait_until": None}
            elif action == "wait":
                state.status = "waiting"
                now_dt = parse_iso_timestamp(timestamp) or datetime.now(timezone.utc)
                wait_until = now_dt + timedelta(seconds=max(0, wait_seconds))
                state.wait_until = wait_until
                if sup_tuple:
                    self._suppression_records[sup_tuple] = {"status": "waiting", "wait_until": wait_until}
            else:
                state.status = "active"
                state.wait_until = None
                if sup_tuple:
                    self._suppression_records[sup_tuple] = {"status": "active", "wait_until": None}

    def suppress_conversation(self, conversation_id: str, reason: str = "suppressed") -> None:
        with self._lock:
            self._suppressed_conversations.add(conversation_id)
            state = self._conversations.get(conversation_id)
            if state:
                state.suppressed = True
                state.status = "ended"
                state.ended_reason = reason
                if state.suppression_key:
                    self._suppression_records[(state.merchant_id, state.customer_id or "", state.suppression_key)] = {
                        "status": "ended",
                        "wait_until": None,
                    }

    def suppress_merchant(self, merchant_id: str) -> None:
        with self._lock:
            if merchant_id:
                self._suppressed_merchants.add(merchant_id)

    def is_conversation_suppressed(self, conversation_id: str) -> bool:
        with self._lock:
            return conversation_id in self._suppressed_conversations

    def is_merchant_suppressed(self, merchant_id: str) -> bool:
        with self._lock:
            return merchant_id in self._suppressed_merchants

    def is_suppression_key_blocked(
        self,
        merchant_id: str,
        customer_id: Optional[str],
        suppression_key: str,
        now_iso: Optional[str] = None,
    ) -> bool:
        """
        Check whether a `(merchant, customer, suppression_key)` tuple is blocked.
        Allows re-engagement if the previous conversation only returned `wait` and `now >= wait_until`.
        """
        if not suppression_key:
            return False
        with self._lock:
            rec = self._suppression_records.get((merchant_id, customer_id or "", suppression_key))
            if not rec:
                return False
            if rec["status"] in ("active", "ended"):
                return True
            if rec["status"] == "waiting":
                wait_until = rec.get("wait_until")
                now_dt = parse_iso_timestamp(now_iso) or datetime.now(timezone.utc)
                if wait_until and now_dt < wait_until:
                    return True
                return False
            return True

    def active_suppression_keys(self) -> set[str]:
        """Return all active or ended suppression keys currently tracked."""
        with self._lock:
            return {
                key[2] for key, rec in self._suppression_records.items()
                if rec.get("status") in ("active", "ended")
            }

    def clear(self) -> None:
        """Wipe all conversations and suppression state (used by POST /v1/teardown)."""
        with self._lock:
            self._conversations.clear()
            self._suppressed_conversations.clear()
            self._suppressed_merchants.clear()
            self._suppression_records.clear()
