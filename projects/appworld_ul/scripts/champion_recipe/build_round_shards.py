#!/usr/bin/env python3
"""STEP 0: Build 3 disjoint 60-task hard balanced round shards (180 tasks total) for prorl_v3_4.

Per round (seed=42, stratified across rounds for apples-to-apples Pass@1/Pass@8 tracking):
  12 normal, 14 underspecified, 14 confirmation, 12 compositional, 8 infeasible (wrong_user_assumption).
Strictly excludes dev_ul_45, test_ul_60, infeasible_refuse, and AppWorld base tasks.
Strongly prefers tasks NOT in sft_v3_3 train, maximizing v3.3_hard (2-hop/CSV/multi-condition/DHIA)
and tasks scoring 0/8 or 1-4/8 in earlier rollouts (avoiding easy 8/8 tasks).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_TASKS_V33_PATH = Path(os.environ.get("HALO_TASKS_V33", "/tmp/sft_v3_3/merged/tasks_all.jsonl"))
DEFAULT_TASKS_V32_PATH = Path(os.environ.get("HALO_TASKS_V32", "/tmp/grpo_v3_2/r1/all_290.jsonl"))

SFT_PATHS = (
    Path("/tmp/sft_v3_3/train_mix/final/train.jsonl"),
    Path("/tmp/sft_v3_3/train_mix/ul_platinum_all.jsonl"),
)
EVAL_MANIFESTS_PATH = REPO_ROOT / "projects/appworld_ul/configs/eval_manifests.json"
DEV_45_PATH = Path("/tmp/dev_ul_45.jsonl")
TEST_60_PATHS = (
    Path("/tmp/test_ul_60.jsonl"),
    REPO_ROOT / "projects/appworld_ul/datasets/test_ul_60.jsonl",
)

ROLLOUT_SOURCES = [
    (
        "grpo_v3_3",
        [
            Path("/tmp/grpo_v3_3/rollouts/s0/kept_tasks.rollouts.jsonl"),
            Path("/tmp/grpo_v3_3/rollouts/s1/kept_tasks.rollouts.jsonl"),
        ],
    ),
    (
        "opsd_v3_3",
        [
            Path("/tmp/opsd_v3_3/r1/rollouts/kept_tasks.rollouts.jsonl"),
        ],
    ),
    (
        "grpo_v3_2",
        [
            Path("/tmp/grpo_v3_2/r1/all_290.rollouts.jsonl"),
        ],
    ),
]

DEFAULT_OUT_DIR = Path(os.environ.get("HALO_PRORL_SHARDS_OUT", "/tmp/prorl_v3_4/tasks"))
SEED = 42
PER_ROUND_QUOTA = {
    "normal": 12,
    "underspecified": 14,
    "confirmation": 14,
    "compositional": 12,
    "infeasible": 8,
}
NUM_ROUNDS = 3
APPWORLD_ID_RE = re.compile(r"^[0-9a-f]{7}_\d+")


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def get_unified_type(task: dict[str, Any]) -> str:
    sp = json.loads(task["spec_json"])

    def _find(obj: Any) -> str | None:
        if isinstance(obj, dict):
            if obj.get("unified_type"):
                return str(obj["unified_type"])
            for v in obj.values():
                hit = _find(v)
                if hit is not None:
                    return hit
        return None

    return _find(sp) or "unknown"


def is_appworld_task(task: dict[str, Any]) -> bool:
    if APPWORLD_ID_RE.match(str(task.get("task_id", ""))):
        return True
    if task.get("split") != "train_synth":
        return True
    sp = json.loads(task["spec_json"])
    return sp.get("spec_version") != "v2_compiled"


def hard_feature_score(task: dict[str, Any]) -> int:
    sj = task.get("spec_json", "")
    score = 0
    if "discovered_high_impact_action" in sj:
        score += 4
    if "causal_two_round" in sj or "two_hop" in sj or "2_hop" in sj:
        score += 3
    if ".csv" in sj.lower() or "csv" in sj.lower():
        score += 2
    if 'strict_contract": true' in sj.lower():
        score += 1
    sp = json.loads(sj)
    ops = (sp.get("perturbation") or {}).get("ops") or []
    if len(ops) >= 2:
        score += 2
    sub_cats = sp.get("sub_categories") or []
    if len(sub_cats) >= 2:
        score += 1
    return score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build 3 disjoint 60-task balanced round shards for ProRL.")
    parser.add_argument("--tasks-v33", type=Path, default=DEFAULT_TASKS_V33_PATH)
    parser.add_argument("--tasks-v32", type=Path, default=DEFAULT_TASKS_V32_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load exclusion sets
    sft_ids: set[str] = set()
    for p in SFT_PATHS:
        for r in read_jsonl(p):
            if r.get("task_id"):
                sft_ids.add(str(r["task_id"]))

    eval_ids: set[str] = set()
    manifests = json.loads(EVAL_MANIFESTS_PATH.read_text(encoding="utf-8"))["manifests"]
    for split in ("dev_ul_45", "test_ul_60"):
        eval_ids.update(str(x) for x in manifests[split]["base_task_ids"])
        for v in manifests[split].values():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, str):
                        eval_ids.add(item)
                    elif isinstance(item, dict) and item.get("task_id"):
                        eval_ids.add(str(item["task_id"]))
    for p in (DEV_45_PATH, *TEST_60_PATHS):
        for r in read_jsonl(p):
            if r.get("task_id"):
                eval_ids.add(str(r["task_id"]))

    # 2. Load prior rollout pass rates (preferring newer rollouts)
    prior_rollouts: dict[str, tuple[str, int, int]] = {}
    for label, paths in ROLLOUT_SOURCES:
        by_t: dict[str, list[bool]] = defaultdict(list)
        for p in paths:
            for r in read_jsonl(p):
                tid = str(r["task_id"])
                passed = bool(r.get("full_pass")) and bool((r.get("grade") or {}).get("i_tgc")) and not bool(r.get("error"))
                by_t[tid].append(passed)
        for tid, ps in by_t.items():
            if tid not in prior_rollouts:
                prior_rollouts[tid] = (label, sum(ps), len(ps))

    # 3. Deduplicate candidate tasks (v3.3_hard preferred over all_290 on duplicate)
    candidates: dict[str, tuple[str, dict[str, Any]]] = {}
    for src_name, path in (("v3_3_hard", args.tasks_v33), ("v3_2_strict", args.tasks_v32)):
        for row in read_jsonl(path):
            tid = str(row["task_id"])
            if tid in candidates or tid in eval_ids:
                continue
            if is_appworld_task(row):
                continue
            ut = get_unified_type(row)
            if ut == "infeasible_refuse":
                continue
            cat = str(row.get("category") or "")
            if cat not in PER_ROUND_QUOTA:
                continue
            if cat == "infeasible" and ut != "wrong_user_assumption":
                continue
            candidates[tid] = (src_name, row)

    # 4. Rank candidates per category
    rng = random.Random(args.seed)
    tie_keys = {tid: rng.random() for tid in sorted(candidates)}

    by_cat: dict[str, list[tuple[Any, str, str, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for tid, (src_name, row) in sorted(candidates.items()):
        cat = str(row["category"])
        in_sft = tid in sft_ids
        is_v33 = src_name == "v3_3_hard"
        hf_score = hard_feature_score(row)
        pr = prior_rollouts.get(tid)
        if pr is not None:
            pr_lbl, p, n = pr
            rate = p / max(1, n)
            if p == 0:
                diff_tier = 1
                diff_tag = f"{pr_lbl}:0/{n}"
            elif rate <= 0.50:
                diff_tier = 0
                diff_tag = f"{pr_lbl}:{p}/{n}"
            elif p < n:
                diff_tier = 3
                diff_tag = f"{pr_lbl}:{p}/{n}"
            else:
                diff_tier = 4
                diff_tag = f"{pr_lbl}:{p}/{n}"
        else:
            diff_tier = 2 if is_v33 else 3
            diff_tag = "unseen_rollout"

        is_8of8 = diff_tier == 4
        sort_key = (
            in_sft,
            is_8of8,
            not is_v33 if diff_tier in (0, 1, 2) else True,
            diff_tier,
            -hf_score,
            tie_keys[tid],
        )
        meta = {
            "source": src_name,
            "in_sft": in_sft,
            "diff_tier": diff_tier,
            "diff_tag": diff_tag,
            "hard_feature_score": hf_score,
            "unified_type": get_unified_type(row),
        }
        by_cat[cat].append((sort_key, tid, src_name, row, meta))

    # 5. Select top 3 * quota per category, then deal round-robin (snake order) into rounds 1, 2, 3
    rounds: list[list[dict[str, Any]]] = [[], [], []]
    round_metas: list[list[dict[str, Any]]] = [[], [], []]

    for cat, per_r in PER_ROUND_QUOTA.items():
        pool = sorted(by_cat[cat], key=lambda x: x[0])
        needed = per_r * NUM_ROUNDS
        assert len(pool) >= needed, f"Category {cat} has only {len(pool)} < {needed}"
        chosen = pool[:needed]
        for idx, (_sk, tid, _src, row, meta) in enumerate(chosen):
            block = idx // NUM_ROUNDS
            pos = idx % NUM_ROUNDS
            r_idx = pos if (block % 2 == 0) else (NUM_ROUNDS - 1 - pos)
            rounds[r_idx].append(row)
            round_metas[r_idx].append({"task_id": tid, "category": cat, **meta})

    # Deterministic shuffle within each round
    all_seen: set[str] = set()
    summary: dict[str, Any] = {"seed": args.seed, "total_tasks": 0, "rounds": {}}
    for r_idx in range(NUM_ROUNDS):
        paired = list(zip(rounds[r_idx], round_metas[r_idx], strict=True))
        rng_r = random.Random(args.seed + r_idx + 1)
        rng_r.shuffle(paired)
        r_rows = [p[0] for p in paired]
        r_meta = [p[1] for p in paired]

        r_tids = [str(x["task_id"]) for x in r_rows]
        assert len(r_tids) == 60
        assert len(set(r_tids)) == 60
        assert not (set(r_tids) & all_seen), "Duplicate task across rounds!"
        assert not (set(r_tids) & eval_ids), "Eval leak!"
        assert all(get_unified_type(x) != "infeasible_refuse" for x in r_rows), "infeasible_refuse leak!"
        all_seen.update(r_tids)

        out_path = out_dir / f"round_{r_idx + 1}.jsonl"
        write_jsonl(out_path, r_rows)

        summary["total_tasks"] += len(r_rows)
        summary["rounds"][f"round_{r_idx + 1}"] = {
            "count": len(r_rows),
            "categories": dict(sorted(Counter(m["category"] for m in r_meta).items())),
            "sources": dict(sorted(Counter(m["source"] for m in r_meta).items())),
            "in_sft_v3_3": sum(1 for m in r_meta if m["in_sft"]),
            "diff_tiers": dict(sorted(Counter(m["diff_tier"] for m in r_meta).items())),
            "diff_tags_top": dict(
                Counter(
                    m["diff_tag"].split(":")[0]
                    + ":"
                    + ("0" if ":0/" in m["diff_tag"] else "partial" if ":" in m["diff_tag"] else "unseen")
                    for m in r_meta
                )
            ),
            "dhia_count": sum(1 for x in r_rows if "discovered_high_impact_action" in x["spec_json"]),
            "csv_count": sum(1 for x in r_rows if "csv" in x["spec_json"].lower()),
            "unified_types": dict(sorted(Counter(m["unified_type"] for m in r_meta).items())),
        }

    assert len(all_seen) == 180
    (out_dir / "shards_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
