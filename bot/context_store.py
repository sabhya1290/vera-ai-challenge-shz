"""
Context Store — Thread-safe in-memory store for all 4 context types.
Handles idempotent versioned upserts, cross-context lookups, and teardown resets.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Optional

try:
    from .schemas import VALID_SCOPES
except ImportError:
    from schemas import VALID_SCOPES


class ContextStore:
    """
    Thread-safe in-memory store keyed by `(scope, context_id)`.
    Each entry tracks `version + payload`. Higher versions replace atomically.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._store: dict[tuple[str, str], dict[str, Any]] = {}
        self._start_time = datetime.now(timezone.utc)

    def upsert(
        self, scope: str, context_id: str, version: int, payload: dict[str, Any]
    ) -> tuple[bool, Optional[str], Optional[str], Optional[int]]:
        """
        Idempotent versioned upsert.
        Returns `(accepted, ack_id, reason, current_version)`.
        """
        if scope not in VALID_SCOPES:
            return False, None, "invalid_scope", None
        if not context_id or not isinstance(payload, dict) or version < 1:
            return False, None, "malformed_payload", None

        key = (scope, context_id)
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        with self._lock:
            existing = self._store.get(key)
            if existing and existing["version"] >= version:
                return False, None, "stale_version", existing["version"]

            self._store[key] = {
                "version": version,
                "payload": dict(payload),
                "stored_at": now_iso,
            }
            return True, f"ack_{context_id}_v{version}", None, None

    def get(self, scope: str, context_id: str) -> Optional[dict[str, Any]]:
        """Return the payload for a given `(scope, context_id)`, or None."""
        with self._lock:
            entry = self._store.get((scope, context_id))
            return entry["payload"] if entry else None

    def get_merchant(self, merchant_id: str) -> Optional[dict[str, Any]]:
        return self.get("merchant", merchant_id)

    def get_category(self, slug: str) -> Optional[dict[str, Any]]:
        return self.get("category", slug)

    def get_trigger(self, trigger_id: str) -> Optional[dict[str, Any]]:
        return self.get("trigger", trigger_id)

    def get_customer(self, customer_id: str) -> Optional[dict[str, Any]]:
        return self.get("customer", customer_id)

    def get_category_for_merchant(self, merchant_id: str) -> Optional[dict[str, Any]]:
        """Resolve `merchant -> category_slug -> CategoryContext`."""
        merchant = self.get_merchant(merchant_id)
        if not merchant:
            return None
        return self.get_category(merchant.get("category_slug", ""))

    def counts(self) -> dict[str, int]:
        """Return context counts per scope for `/v1/healthz`."""
        with self._lock:
            result = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
            for scope, _ in self._store:
                result[scope] = result.get(scope, 0) + 1
            return result

    def uptime_seconds(self) -> int:
        delta = datetime.now(timezone.utc) - self._start_time
        return int(delta.total_seconds())

    def all_triggers(self) -> list[tuple[str, dict[str, Any]]]:
        """Return all stored triggers as `[(trigger_id, payload), ...]`."""
        with self._lock:
            return [
                (cid, entry["payload"])
                for (scope, cid), entry in self._store.items()
                if scope == "trigger"
            ]

    def clear(self) -> None:
        """Wipe all stored contexts (used by POST /v1/teardown)."""
        with self._lock:
            self._store.clear()
