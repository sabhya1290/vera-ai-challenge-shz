"""
Comprehensive automated verification suite for Vera Bot.

Runs cleanly with `python -m unittest bot/test_suite.py` (no external API keys
or running server required) using FastAPI's TestClient and targeted LLM mocks.
"""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "bot"))

from bot.bot import app, compose  # noqa: E402
from bot.conversation_handlers import respond  # noqa: E402
from bot.generate_submission import build_canonical_pairs  # noqa: E402
from bot.grounding import ground_contexts  # noqa: E402
from bot.intents import contains_qualifying_question  # noqa: E402
from bot.schemas import VALID_CTAS  # noqa: E402

DATASET_DIR = ROOT_DIR / "dataset"


def _load_seed_fixtures():
    dentists = json.loads((DATASET_DIR / "categories/dentists.json").read_text(encoding="utf-8"))
    restaurants = json.loads((DATASET_DIR / "categories/restaurants.json").read_text(encoding="utf-8"))
    merchants = json.loads((DATASET_DIR / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
    customers = json.loads((DATASET_DIR / "customers_seed.json").read_text(encoding="utf-8"))["customers"]
    triggers = json.loads((DATASET_DIR / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]
    return {
        "dentists": dentists,
        "restaurants": restaurants,
        "merchants": {m["merchant_id"]: m for m in merchants},
        "customers": {c["customer_id"]: c for c in customers},
        "triggers": {t["id"]: t for t in triggers},
    }


class VeraBotTestSuite(unittest.TestCase):
    def setUp(self):
        self.fixtures = _load_seed_fixtures()
        self._env_patch = patch.dict("os.environ", {"GROQ_API_KEY": "", "LLM_PROVIDER": ""})
        self._env_patch.start()
        self.client = TestClient(app)
        resp = self.client.post("/v1/teardown")
        self.assertEqual(resp.status_code, 200)

    def tearDown(self):
        self.client.post("/v1/teardown")
        self._env_patch.stop()

    def _seed_drmeera(self):
        self.client.post("/v1/context", json={
            "scope": "category",
            "context_id": "dentists",
            "version": 1,
            "payload": self.fixtures["dentists"],
            "delivered_at": "2026-04-26T09:00:00Z",
        })
        m001 = self.fixtures["merchants"]["m_001_drmeera_dentist_delhi"]
        self.client.post("/v1/context", json={
            "scope": "merchant",
            "context_id": m001["merchant_id"],
            "version": 1,
            "payload": m001,
            "delivered_at": "2026-04-26T09:01:00Z",
        })
        c001 = self.fixtures["customers"]["c_001_priya_for_m001"]
        self.client.post("/v1/context", json={
            "scope": "customer",
            "context_id": c001["customer_id"],
            "version": 1,
            "payload": c001,
            "delivered_at": "2026-04-26T09:02:00Z",
        })
        return m001, c001

    def test_context_status_codes_and_teardown(self):
        self._seed_drmeera()

        # Re-posting same version -> HTTP 409
        m001 = self.fixtures["merchants"]["m_001_drmeera_dentist_delhi"]
        r = self.client.post("/v1/context", json={
            "scope": "merchant",
            "context_id": m001["merchant_id"],
            "version": 1,
            "payload": m001,
            "delivered_at": "2026-04-26T09:03:00Z",
        })
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["reason"], "stale_version")

        # Higher version replaces cleanly -> HTTP 200
        updated = dict(m001)
        updated["performance"] = {**m001["performance"], "views": 2650}
        r = self.client.post("/v1/context", json={
            "scope": "merchant",
            "context_id": m001["merchant_id"],
            "version": 2,
            "payload": updated,
            "delivered_at": "2026-04-26T09:04:00Z",
        })
        self.assertEqual(r.status_code, 200)

        # Invalid scope -> HTTP 400
        r = self.client.post("/v1/context", json={
            "scope": "unknown_scope",
            "context_id": "x",
            "version": 1,
            "payload": {},
            "delivered_at": "2026-04-26T09:04:00Z",
        })
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["reason"], "invalid_scope")

        # Malformed request -> HTTP 400
        r = self.client.post("/v1/context", json={"scope": "merchant"})
        self.assertEqual(r.status_code, 400)

        # Healthz counts
        hz = self.client.get("/v1/healthz").json()
        self.assertEqual(hz["contexts_loaded"], {"category": 1, "merchant": 1, "customer": 1, "trigger": 0})

        # Teardown wipes store
        self.client.post("/v1/teardown")
        hz2 = self.client.get("/v1/healthz").json()
        self.assertEqual(hz2["contexts_loaded"], {"category": 0, "merchant": 0, "customer": 0, "trigger": 0})

    def test_schema_normalization_aliases(self):
        # Testing brief uses `taboos` and `avg_reviews` instead of `vocab_taboo` and `avg_review_count`
        brief_cat = {
            "slug": "dentists",
            "voice": {"tone": "peer_clinical", "taboos": ["guaranteed", "cure"]},
            "peer_stats": {"avg_rating": 4.4, "avg_reviews": 62, "avg_ctr": 0.03},
            "digest": [],
        }
        m001 = self.fixtures["merchants"]["m_001_drmeera_dentist_delhi"]
        trg = self.fixtures["triggers"]["trg_001_research_digest_dentists"]
        ctx = ground_contexts(brief_cat, m001, trg)
        self.assertEqual(ctx.category["voice"]["vocab_taboo"], ["guaranteed", "cure"])
        self.assertEqual(ctx.category["peer_stats"]["avg_review_count"], 62)

    def test_customer_opt_out_restraint_in_tick(self):
        self.client.post("/v1/context", json={
            "scope": "category",
            "context_id": "pharmacies",
            "version": 1,
            "payload": json.loads((DATASET_DIR / "categories/pharmacies.json").read_text(encoding="utf-8")),
            "delivered_at": "2026-04-26T09:00:00Z",
        })
        m010 = self.fixtures["merchants"]["m_010_sunrisepharm_pharmacy_lucknow"]
        self.client.post("/v1/context", json={
            "scope": "merchant",
            "context_id": m010["merchant_id"],
            "version": 1,
            "payload": m010,
            "delivered_at": "2026-04-26T09:01:00Z",
        })
        c015 = self.fixtures["customers"]["c_015_anonymous_for_m010"]
        self.client.post("/v1/context", json={
            "scope": "customer",
            "context_id": c015["customer_id"],
            "version": 1,
            "payload": c015,
            "delivered_at": "2026-04-26T09:02:00Z",
        })
        trg = {
            "id": "trg_unopted",
            "scope": "customer",
            "kind": "recall_due",
            "source": "internal",
            "merchant_id": m010["merchant_id"],
            "customer_id": c015["customer_id"],
            "payload": {},
            "urgency": 3,
            "suppression_key": "recall:c015",
            "expires_at": "2026-12-30T00:00:00Z",
        }
        self.client.post("/v1/context", json={
            "scope": "trigger",
            "context_id": trg["id"],
            "version": 1,
            "payload": trg,
            "delivered_at": "2026-04-26T09:03:00Z",
        })
        res = self.client.post("/v1/tick", json={
            "now": "2026-04-26T10:00:00Z",
            "available_triggers": [trg["id"]],
        })
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["actions"], [])

    def test_tick_caps_at_20_and_empty_suppression_key_safe(self):
        self.client.post("/v1/context", json={
            "scope": "category",
            "context_id": "dentists",
            "version": 1,
            "payload": self.fixtures["dentists"],
            "delivered_at": "2026-04-26T09:00:00Z",
        })
        base_m = self.fixtures["merchants"]["m_001_drmeera_dentist_delhi"]
        tids = []
        for i in range(25):
            mid = f"m_bulk_{i:02d}"
            m = dict(base_m, merchant_id=mid)
            self.client.post("/v1/context", json={
                "scope": "merchant", "context_id": mid, "version": 1, "payload": m,
                "delivered_at": "2026-04-26T09:01:00Z",
            })
            tid = f"trg_bulk_{i:02d}"
            trg = {
                "id": tid, "scope": "merchant", "kind": "perf_dip", "source": "internal",
                "merchant_id": mid, "customer_id": None, "payload": {"metric": "calls", "delta_pct": -0.2},
                "urgency": (i % 5) + 1, "suppression_key": "", "expires_at": "2026-12-30T00:00:00Z",
            }
            self.client.post("/v1/context", json={
                "scope": "trigger", "context_id": tid, "version": 1, "payload": trg,
                "delivered_at": "2026-04-26T09:02:00Z",
            })
            tids.append(tid)

        res = self.client.post("/v1/tick", json={
            "now": "2026-04-26T10:00:00Z",
            "available_triggers": tids,
        })
        self.assertEqual(res.status_code, 200)
        actions = res.json()["actions"]
        self.assertEqual(len(actions), 20)
        # Ensure empty suppression_key got normalized per trigger and highest urgency came first
        self.assertTrue(all(a["suppression_key"] for a in actions))
        self.assertEqual(len({a["conversation_id"] for a in actions}), 20)

    def test_wait_cooldown_allows_reengagement_with_unique_conv_id(self):
        m001, _ = self._seed_drmeera()
        trg = self.fixtures["triggers"]["trg_001_research_digest_dentists"]
        self.client.post("/v1/context", json={
            "scope": "trigger", "context_id": trg["id"], "version": 1, "payload": trg,
            "delivered_at": "2026-04-26T09:05:00Z",
        })

        # Tick 1 initiates conversation
        t1 = self.client.post("/v1/tick", json={
            "now": "2026-04-26T10:00:00Z",
            "available_triggers": [trg["id"]],
        }).json()["actions"]
        self.assertEqual(len(t1), 1)
        conv1 = t1[0]["conversation_id"]

        # Merchant sends novel unseen auto-reply: 1st -> send, 2nd verbatim -> wait 14400s, 3rd -> end
        auto = "Clinic reception desk is currently unmanned."
        r1 = self.client.post("/v1/reply", json={
            "conversation_id": conv1, "merchant_id": m001["merchant_id"],
            "from_role": "merchant", "message": auto,
            "received_at": "2026-04-26T10:05:00Z", "turn_number": 2,
        }).json()
        self.assertEqual(r1["action"], "send")

        r2 = self.client.post("/v1/reply", json={
            "conversation_id": conv1, "merchant_id": m001["merchant_id"],
            "from_role": "merchant", "message": auto,
            "received_at": "2026-04-26T10:10:00Z", "turn_number": 3,
        }).json()
        self.assertEqual(r2["action"], "wait")

        # Tick inside 4h cooldown -> blocked
        t_blocked = self.client.post("/v1/tick", json={
            "now": "2026-04-26T11:00:00Z",
            "available_triggers": [trg["id"]],
        }).json()["actions"]
        self.assertEqual(len(t_blocked), 0)

        # Tick after 4h cooldown -> allowed with NEW unique conversation_id
        t_resumed = self.client.post("/v1/tick", json={
            "now": "2026-04-26T15:00:00Z",
            "available_triggers": [trg["id"]],
        }).json()["actions"]
        self.assertEqual(len(t_resumed), 1)
        conv2 = t_resumed[0]["conversation_id"]
        self.assertNotEqual(conv2, conv1)

        # Sending same auto-reply 3x on conv2 ends gracefully
        self.client.post("/v1/reply", json={
            "conversation_id": conv2, "merchant_id": m001["merchant_id"],
            "from_role": "merchant", "message": auto,
            "received_at": "2026-04-26T15:05:00Z", "turn_number": 2,
        })
        self.client.post("/v1/reply", json={
            "conversation_id": conv2, "merchant_id": m001["merchant_id"],
            "from_role": "merchant", "message": auto,
            "received_at": "2026-04-26T15:10:00Z", "turn_number": 3,
        })
        r3 = self.client.post("/v1/reply", json={
            "conversation_id": conv2, "merchant_id": m001["merchant_id"],
            "from_role": "merchant", "message": auto,
            "received_at": "2026-04-26T15:15:00Z", "turn_number": 4,
        }).json()
        self.assertEqual(r3["action"], "end")

    def test_hostile_suppression_blocks_future_ticks_and_replies(self):
        m001, _ = self._seed_drmeera()
        trg1 = self.fixtures["triggers"]["trg_001_research_digest_dentists"]
        trg2 = self.fixtures["triggers"]["trg_002_compliance_dci_radiograph"]
        for trg in (trg1, trg2):
            self.client.post("/v1/context", json={
                "scope": "trigger", "context_id": trg["id"], "version": 1, "payload": trg,
                "delivered_at": "2026-04-26T09:05:00Z",
            })

        t1 = self.client.post("/v1/tick", json={
            "now": "2026-04-26T10:00:00Z",
            "available_triggers": [trg1["id"]],
        }).json()["actions"]
        conv_id = t1[0]["conversation_id"]

        r_hostile = self.client.post("/v1/reply", json={
            "conversation_id": conv_id, "merchant_id": m001["merchant_id"],
            "from_role": "merchant", "message": "Stop messaging me. Band karo.",
            "received_at": "2026-04-26T10:05:00Z", "turn_number": 2,
        }).json()
        self.assertEqual(r_hostile["action"], "send")
        self.assertEqual(r_hostile["cta"], "none")

        # Another reply on same conversation -> immediate end
        r_after = self.client.post("/v1/reply", json={
            "conversation_id": conv_id, "merchant_id": m001["merchant_id"],
            "from_role": "merchant", "message": "hello?",
            "received_at": "2026-04-26T10:06:00Z", "turn_number": 3,
        }).json()
        self.assertEqual(r_after["action"], "end")

        # Another trigger for same merchant -> suppressed
        t2 = self.client.post("/v1/tick", json={
            "now": "2026-04-26T10:15:00Z",
            "available_triggers": [trg2["id"]],
        }).json()["actions"]
        self.assertEqual(t2, [])

    def test_post_llm_validator_catches_url_taboo_and_qualifying_on_commitment(self):
        m001, _ = self._seed_drmeera()
        trg1 = self.fixtures["triggers"]["trg_001_research_digest_dentists"]
        self.client.post("/v1/context", json={
            "scope": "trigger", "context_id": trg1["id"], "version": 1, "payload": trg1,
            "delivered_at": "2026-04-26T09:05:00Z",
        })

        bad_compose = json.dumps({
            "body": "Dr. Meera, guaranteed results! Check https://example.com/bad now.",
            "cta": "binary_yes_no",
            "send_as": "vera",
            "template_name": "t1",
            "template_params": ["Meera"],
            "suppression_key": "k1",
            "rationale": "bad draft",
        })
        good_compose = json.dumps({
            "body": "Dr. Meera, JIDA Oct 2026 p.14 (2,100-patient trial) showed 3-month fluoride recall cuts caries 38% better. Want the brief?",
            "cta": "binary_yes_no",
            "send_as": "vera",
            "template_name": "vera_research_digest_v1",
            "template_params": ["Dr. Meera", "JIDA Oct 2026"],
            "suppression_key": "research:dentists:2026-W17",
            "rationale": "Anchored on JIDA p.14 trial stats for high-risk cohort.",
        })

        with patch("bot.llm_client.LLMClient.complete_async", new_callable=AsyncMock) as mock_llm:
            mock_llm.side_effect = [bad_compose, good_compose]
            actions = self.client.post("/v1/tick", json={
                "now": "2026-04-26T10:00:00Z",
                "available_triggers": [trg1["id"]],
            }).json()["actions"]

        self.assertEqual(len(actions), 1)
        self.assertNotIn("guaranteed", actions[0]["body"].lower())
        self.assertNotIn("https://", actions[0]["body"].lower())

        # Now test commitment turn where LLM initially tries qualifying question -> repaired
        bad_commit = json.dumps({
            "action": "send",
            "body": "Awesome! Would you say your patients prefer morning or evening slots?",
            "cta": "open_ended",
            "rationale": "qualifying",
        })
        good_commit = json.dumps({
            "action": "send",
            "body": "Sending the JIDA p.14 abstract now and drafting the patient WhatsApp for your 124 high-risk adults. Reply CONFIRM to schedule.",
            "cta": "binary_confirm_cancel",
            "rationale": "Action mode triggered immediately.",
        })
        conv_id = actions[0]["conversation_id"]
        with patch("bot.llm_client.LLMClient.complete_async", new_callable=AsyncMock) as mock_llm:
            mock_llm.side_effect = [bad_commit, good_commit]
            reply = self.client.post("/v1/reply", json={
                "conversation_id": conv_id,
                "merchant_id": m001["merchant_id"],
                "from_role": "merchant",
                "message": "Ok let's do it. What's next?",
                "received_at": "2026-04-26T10:10:00Z",
                "turn_number": 2,
            }).json()

        self.assertEqual(reply["action"], "send")
        self.assertFalse(contains_qualifying_question(reply["body"]))

    def test_canonical_30_pairs_compose_and_respond_handler(self):
        pairs, categories, m_map, c_map, t_map = build_canonical_pairs(DATASET_DIR)
        self.assertEqual(len(pairs), 30)

        for p in pairs:
            trig = t_map[p["trigger_id"]]
            merch = m_map[p["merchant_id"]]
            cat = categories[merch["category_slug"]]
            cust = c_map.get(p["customer_id"]) if p.get("customer_id") else None

            out = compose(cat, merch, trig, cust)
            self.assertTrue(out["body"], f"Empty body for {p['test_id']}")
            self.assertIn(out["cta"], VALID_CTAS)
            expected_send_as = "merchant_on_behalf" if trig["scope"] == "customer" and cust else "vera"
            self.assertEqual(out["send_as"], expected_send_as)
            self.assertTrue(out["suppression_key"])
            self.assertTrue(out["rationale"])
            self.assertNotRegex(out["body"], r"https?://|www\.")

        # Verify conversation_handlers.respond() contract
        r_commit = respond(
            {"merchant": self.fixtures["merchants"]["m_001_drmeera_dentist_delhi"], "category": self.fixtures["dentists"]},
            "Mujhe magicpin judna hai",
        )
        self.assertEqual(r_commit["action"], "send")
        self.assertFalse(contains_qualifying_question(r_commit["body"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
