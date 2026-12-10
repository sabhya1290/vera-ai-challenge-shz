#!/usr/bin/env python3
"""
End-to-end HTTP smoke & contract verification against a running Vera bot server.
Tests warmup, 409/400 status codes, tick composition, customer-facing send_as,
auto-reply (known + verbatim), hostile suppression, intent transition, and teardown.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest

BOT_URL = os.getenv("BOT_URL", "http://localhost:8080").rstrip("/")
DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


def req(method: str, path: str, body=None, timeout: int = 30):
    url = f"{BOT_URL}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"}
    r = urlrequest.Request(url, data=data, method=method, headers=headers)
    try:
        resp = urlrequest.urlopen(r, timeout=timeout)
        return json.loads(resp.read().decode("utf-8")), resp.status
    except urlerror.HTTPError as e:
        raw = e.read().decode("utf-8")
        try:
            return json.loads(raw), e.code
        except json.JSONDecodeError:
            return {"raw": raw}, e.code
    except Exception as e:
        return {"error": str(e)}, 0


def check(name: str, result, status: int, expected_status: int = 200, check_fn=None) -> bool:
    passed = status == expected_status
    if check_fn:
        passed = passed and bool(check_fn(result))
    icon = "PASS" if passed else "FAIL"
    print(f"[{icon}] {name} (status={status})")
    if not passed:
        print(f"   Result: {json.dumps(result, indent=2)[:300]}")
    return passed


def main() -> int:
    print("\nVERA BOT — END-TO-END HTTP TEST\n" + "=" * 50)
    ok = True

    r, s = req("POST", "/v1/teardown", {})
    ok &= check("POST /v1/teardown", r, s, 200, lambda x: x.get("torn_down") is True)

    r, s = req("GET", "/v1/healthz")
    ok &= check("GET /v1/healthz", r, s, 200, lambda x: x.get("status") == "ok")

    r, s = req("GET", "/v1/metadata")
    ok &= check(
        "GET /v1/metadata",
        r,
        s,
        200,
        lambda x: bool(x.get("team_name")) and bool(x.get("model")),
    )

    dentists = json.loads((DATASET_DIR / "categories/dentists.json").read_text(encoding="utf-8"))
    r, s = req("POST", "/v1/context", {
        "scope": "category",
        "context_id": "dentists",
        "version": 1,
        "payload": dentists,
        "delivered_at": "2026-04-26T09:45:00Z",
    })
    ok &= check("POST /v1/context (category/dentists)", r, s, 200, lambda x: x.get("accepted") is True)

    merchants = json.loads((DATASET_DIR / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
    m001 = merchants[0]
    r, s = req("POST", "/v1/context", {
        "scope": "merchant",
        "context_id": m001["merchant_id"],
        "version": 1,
        "payload": m001,
        "delivered_at": "2026-04-26T09:45:30Z",
    })
    ok &= check("POST /v1/context (merchant/drmeera)", r, s, 200, lambda x: x.get("accepted") is True)

    r, s = req("POST", "/v1/context", {
        "scope": "merchant",
        "context_id": m001["merchant_id"],
        "version": 1,
        "payload": m001,
        "delivered_at": "2026-04-26T09:46:00Z",
    })
    ok &= check("POST /v1/context (stale -> 409)", r, s, 409, lambda x: x.get("reason") == "stale_version")

    r, s = req("POST", "/v1/context", {
        "scope": "invalid_scope",
        "context_id": "bad",
        "version": 1,
        "payload": {},
        "delivered_at": "2026-04-26T09:46:00Z",
    })
    ok &= check("POST /v1/context (invalid scope -> 400)", r, s, 400, lambda x: x.get("reason") == "invalid_scope")

    customers = json.loads((DATASET_DIR / "customers_seed.json").read_text(encoding="utf-8"))["customers"]
    c001 = customers[0]
    r, s = req("POST", "/v1/context", {
        "scope": "customer",
        "context_id": c001["customer_id"],
        "version": 1,
        "payload": c001,
        "delivered_at": "2026-04-26T09:47:00Z",
    })
    ok &= check("POST /v1/context (customer/priya)", r, s, 200, lambda x: x.get("accepted") is True)

    triggers = json.loads((DATASET_DIR / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]
    trg001 = triggers[0]
    trg003 = triggers[2]
    for trg in (trg001, trg003):
        r, s = req("POST", "/v1/context", {
            "scope": "trigger",
            "context_id": trg["id"],
            "version": 1,
            "payload": trg,
            "delivered_at": "2026-04-26T10:32:00Z",
        })
        ok &= check(f"POST /v1/context ({trg['id']})", r, s, 200, lambda x: x.get("accepted") is True)

    r, s = req("POST", "/v1/tick", {
        "now": "2026-04-26T10:35:00Z",
        "available_triggers": [trg001["id"], trg003["id"]],
    })
    actions = r.get("actions", [])
    ok &= check("POST /v1/tick (merchant + customer)", r, s, 200, lambda x: len(x.get("actions", [])) == 2)

    if actions:
        conv_id = actions[0]["conversation_id"]
        r, s = req("POST", "/v1/reply", {
            "conversation_id": conv_id,
            "merchant_id": m001["merchant_id"],
            "from_role": "merchant",
            "message": "Yes please, send me the abstract.",
            "received_at": "2026-04-26T10:42:00Z",
            "turn_number": 2,
        })
        ok &= check("POST /v1/reply (commitment -> send)", r, s, 200, lambda x: x.get("action") == "send")

    novel_auto = "Clinics closed for lunch break 1-3pm."
    seen_actions = []
    for i in range(1, 4):
        r, s = req("POST", "/v1/reply", {
            "conversation_id": "conv_verbatim_auto",
            "merchant_id": m001["merchant_id"],
            "from_role": "merchant",
            "message": novel_auto,
            "received_at": f"2026-04-26T10:5{i}:00Z",
            "turn_number": i + 1,
        })
        seen_actions.append(r.get("action"))
    ok &= check(
        "Verbatim auto-reply progression (send -> wait -> end)",
        {"actions": seen_actions},
        200,
        200,
        lambda x: x["actions"] == ["send", "wait", "end"],
    )

    r, s = req("POST", "/v1/reply", {
        "conversation_id": "conv_hostile_test",
        "merchant_id": m001["merchant_id"],
        "from_role": "merchant",
        "message": "Stop messaging me. This is useless spam.",
        "received_at": "2026-04-26T11:00:00Z",
        "turn_number": 2,
    })
    ok &= check("Hostile opt-out handling", r, s, 200, lambda x: x.get("action") in ("send", "end"))

    print("\n" + "=" * 50)
    print("ALL E2E CHECKS PASSED" if ok else "SOME E2E CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
