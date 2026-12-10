#!/usr/bin/env python3
"""
Generate `submission.jsonl` for the 30 canonical test pairs defined by
`dataset/generate_dataset.py` (challenge-brief.md §7.2).

Usage:
    python bot/generate_submission.py
    python bot/generate_submission.py --out submission.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv(ROOT_DIR / ".env")
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "dataset"))

import generate_dataset as dataset_gen  # noqa: E402
from bot.bot import compose  # noqa: E402
from bot.llm_client import get_runtime_model_info  # noqa: E402


def build_canonical_pairs(seed_dir: Path):
    """Expand seed data deterministically using the challenge's fixed seed."""
    rnd = random.Random(dataset_gen.SEED)
    categories, m_seeds, c_seeds, t_seeds = dataset_gen.load_seeds(seed_dir)
    merchants = dataset_gen.expand_merchants(m_seeds, rnd)
    customers = dataset_gen.expand_customers(c_seeds, merchants, rnd)
    triggers = dataset_gen.expand_triggers(t_seeds, merchants, customers, rnd)

    m_map = {m["merchant_id"]: m for m in merchants}
    c_map = {c["customer_id"]: c for c in customers}
    t_map = {t["id"]: t for t in triggers}

    by_kind: dict[str, list[dict]] = {}
    for t in triggers:
        by_kind.setdefault(t["kind"], []).append(t)

    pairs = []
    test_id = 1
    for _kind, ts in sorted(by_kind.items()):
        for t in ts[:2]:
            pairs.append({
                "test_id": f"T{test_id:02d}",
                "trigger_id": t["id"],
                "merchant_id": t["merchant_id"],
                "customer_id": t.get("customer_id"),
            })
            test_id += 1
            if len(pairs) >= 30:
                break
        if len(pairs) >= 30:
            break

    return pairs[:30], categories, m_map, c_map, t_map


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate challenge submission.jsonl")
    parser.add_argument("--seed-dir", default=str(ROOT_DIR / "dataset"))
    parser.add_argument("--out", default=str(ROOT_DIR / "submission.jsonl"))
    parser.add_argument("--delay", type=float, default=2.2, help="Seconds between LLM calls to avoid rate limits")
    args = parser.parse_args()

    provider, model = get_runtime_model_info()
    print(f"Generating submission.jsonl (provider={provider}, model={model})")

    pairs, categories, m_map, c_map, t_map = build_canonical_pairs(Path(args.seed_dir))
    out_path = Path(args.out)

    lines: list[str] = []
    for idx, pair in enumerate(pairs):
        if idx > 0 and provider != "deterministic_fallback" and args.delay > 0:
            time.sleep(args.delay)
        trigger = t_map[pair["trigger_id"]]
        merchant = m_map[pair["merchant_id"]]
        category = categories[merchant["category_slug"]]
        customer = c_map.get(pair["customer_id"]) if pair.get("customer_id") else None

        composed = compose(category, merchant, trigger, customer)
        record = {
            "test_id": pair["test_id"],
            "body": composed["body"],
            "cta": composed["cta"],
            "send_as": composed["send_as"],
            "suppression_key": composed["suppression_key"],
            "rationale": composed["rationale"],
        }
        lines.append(json.dumps(record, ensure_ascii=False))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} lines to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
