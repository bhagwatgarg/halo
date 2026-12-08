#!/usr/bin/env python3
"""Rescore compiled GRPO rollouts with gated-decay rewards and apply category filtering."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.scaffold.protocol import (  # noqa: E402
    count_code_blocks,
    has_unbalanced_think_tags,
)

DEFAULT_ALLOWED_CATEGORIES: tuple[str, ...] = ("underspecified", "normal", "confirmation", "compositional")
DEFAULT_COMPOSITIONAL_CAP = 22
DEFAULT_SEED = 42
DEFAULT_STD_THRESHOLD = 1e-6
_EXCESS_TURN_THRESHOLD = 14
_MAX_TURN_CHARS = 14000
_REWARD_FLOOR = 0.50


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for gated-decay rollout rescoring and task filtering."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rollouts",
        type=Path,
        required=True,
        help="Input rollouts JSONL path (e.g. kept_tasks.rollouts.jsonl).",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        required=True,
        help="Input tasks JSONL path (e.g. tasks.jsonl).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for kept_tasks.jsonl and kept_tasks.rollouts.jsonl.",
    )
    parser.add_argument(
        "--compositional-cap",
        type=int,
        default=DEFAULT_COMPOSITIONAL_CAP,
        help="Maximum non-degenerate compositional tasks to keep via stratified sampling (default: 22).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic RNG seed for stratified capping (default: 42).",
    )
    parser.add_argument(
        "--allowed-categories",
        nargs="+",
        default=list(DEFAULT_ALLOWED_CATEGORIES),
        help="Task categories admitted to the filtered set (default excludes infeasible).",
    )
    parser.add_argument(
        "--expected-rollouts",
        type=int,
        default=None,
        help="Optional exact input rollout count assertion (e.g. 2256 for grpo_v3_1_compiled_gated).",
    )
    parser.add_argument(
        "--std-threshold",
        type=float,
        default=DEFAULT_STD_THRESHOLD,
        help="Minimum group reward pstdev to treat a task as non-degenerate (default: 1e-6).",
    )
    return parser.parse_args(argv)


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file, skipping blank lines."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write rows as UTF-8 JSONL."""
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def compute_gated_decay_reward(row: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Compute exact gated-decay reward and penalty diagnostics."""
    grade = row.get("grade") or {}
    is_pass = bool(row.get("full_pass")) and bool(grade.get("i_tgc")) and not bool(row.get("error"))
    if not is_pass:
        return 0.0, {
            "passed": False,
            "irrelevant_asks": 0,
            "excess_turns": 0,
            "hygiene_fault": False,
            "clamped": False,
        }

    ep_score = grade.get("episode_score") or {}
    num_irrelevant_asks = int(ep_score.get("num_irrelevant_asks", 0) or 0)
    assistant_msgs = [m for m in (row.get("messages") or []) if m.get("role") == "assistant"]
    num_assistant_turns = len(assistant_msgs)
    excess_turns = max(0, num_assistant_turns - _EXCESS_TURN_THRESHOLD)

    hygiene_fault = False
    for m in assistant_msgs:
        content = m.get("content") or ""
        if has_unbalanced_think_tags(content) or count_code_blocks(content) == 0 or len(content) >= _MAX_TURN_CHARS:
            hygiene_fault = True
            break

    raw_r = 1.0 - 0.10 * num_irrelevant_asks - 0.02 * excess_turns - (0.10 if hygiene_fault else 0.0)
    clamped_r = round(max(_REWARD_FLOOR, min(1.00, raw_r)), 6)
    return clamped_r, {
        "passed": True,
        "irrelevant_asks": num_irrelevant_asks,
        "excess_turns": excess_turns,
        "hygiene_fault": hygiene_fault,
        "clamped": raw_r < _REWARD_FLOOR,
    }


def stratified_cap(
    items: list[tuple[str, int]],
    cap: int,
    seed: int,
) -> tuple[set[str], dict[int, tuple[int, int]]]:
    """Deterministically cap (task_id, solve_count) items at ``cap``, stratified by solve_count."""
    if len(items) <= cap:
        by_sc: dict[int, list[str]] = defaultdict(list)
        for tid, sc in items:
            by_sc[sc].append(tid)
        return {tid for tid, _ in items}, {sc: (len(v), len(v)) for sc, v in sorted(by_sc.items())}

    by_sc = defaultdict(list)
    for tid, sc in items:
        by_sc[sc].append(tid)

    total = len(items)
    quotas: dict[int, int] = {}
    remainders: list[tuple[float, int]] = []
    for sc, tids in sorted(by_sc.items()):
        exact = cap * len(tids) / total
        q = int(math.floor(exact))
        quotas[sc] = q
        remainders.append((exact - q, sc))

    remaining = cap - sum(quotas.values())
    # Largest remainder; tie-break deterministically by solve_count ascending.
    remainders.sort(key=lambda x: (-x[0], x[1]))
    for _, sc in remainders[:remaining]:
        quotas[sc] += 1

    rng = random.Random(seed)
    chosen: set[str] = set()
    alloc_summary: dict[int, tuple[int, int]] = {}
    for sc, tids in sorted(by_sc.items()):
        tids_sorted = sorted(tids)
        k = quotas[sc]
        picked = rng.sample(tids_sorted, k)
        chosen.update(picked)
        alloc_summary[sc] = (len(tids_sorted), k)
    return chosen, alloc_summary


def _format_reward_stats(rewards: Sequence[float]) -> str:
    if not rewards:
        return "0 | mean=n/a min=n/a max=n/a"
    return f"{len(rewards)} | mean={statistics.mean(rewards):.4f} min={min(rewards):.4f} max={max(rewards):.4f}"


def rescore_and_filter(
    rollouts: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    *,
    compositional_cap: int = DEFAULT_COMPOSITIONAL_CAP,
    seed: int = DEFAULT_SEED,
    allowed_categories: Sequence[str] = DEFAULT_ALLOWED_CATEGORIES,
    expected_rollouts: int | None = None,
    std_threshold: float = DEFAULT_STD_THRESHOLD,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Rescore all rollouts with gated-decay rewards and return kept tasks, kept rollouts, and summary stats."""
    if expected_rollouts is not None and len(rollouts) != expected_rollouts:
        raise ValueError(f"Expected {expected_rollouts} rollouts, got {len(rollouts)}")

    tasks_by_id = {t["task_id"]: t for t in tasks}
    task_order = [t["task_id"] for t in tasks]

    seen_pairs: set[tuple[Any, Any]] = set()
    for r in rollouts:
        pair = (r["task_id"], r["attempt"])
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (task_id, attempt) pair: {pair}")
        seen_pairs.add(pair)

    pass_rewards_all: list[float] = []
    fail_rewards_all: list[float] = []
    penalty_counts: Counter[str] = Counter()
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in rollouts:
        new_reward, diag = compute_gated_decay_reward(r)
        r["reward"] = new_reward
        if isinstance(r.get("grade"), dict):
            r["grade"]["reward"] = new_reward
        if diag["passed"]:
            pass_rewards_all.append(new_reward)
            if diag["irrelevant_asks"] > 0:
                penalty_counts["pass_with_irrelevant_ask_penalty"] += 1
            if diag["excess_turns"] > 0:
                penalty_counts["pass_with_turn_penalty"] += 1
            if diag["hygiene_fault"]:
                penalty_counts["pass_with_hygiene_penalty"] += 1
            if diag["clamped"]:
                penalty_counts["pass_clamped_at_0.50"] += 1
            if new_reward == 1.0:
                penalty_counts["pass_perfect_1.00"] += 1
        else:
            fail_rewards_all.append(new_reward)
        by_task[r["task_id"]].append(r)

    allowed_cats = set(allowed_categories)
    cat_stats_before: dict[str, Counter[str]] = defaultdict(Counter)
    non_degen_by_cat: dict[str, list[tuple[str, int]]] = defaultdict(list)

    for tid in task_order:
        if tid not in by_task:
            continue
        grp = sorted(by_task[tid], key=lambda x: x["attempt"])
        cat = tasks_by_id[tid]["category"]
        rewards = [x["reward"] for x in grp]
        solve_cnt = sum(1 for x in grp if bool(x.get("full_pass")))
        std = statistics.pstdev(rewards)
        cat_stats_before[cat]["total_tasks"] += 1
        if solve_cnt == 0:
            cat_stats_before[cat]["all_fail_0_of_8"] += 1
        elif solve_cnt == len(grp):
            cat_stats_before[cat]["all_pass_8_of_8"] += 1
            if std > std_threshold:
                cat_stats_before[cat]["all_pass_8_of_8_non_degen"] += 1
        else:
            cat_stats_before[cat]["mixed_1_to_7"] += 1

        if std > std_threshold:
            cat_stats_before[cat]["non_degenerate"] += 1
            if cat in allowed_cats:
                non_degen_by_cat[cat].append((tid, solve_cnt))
        else:
            cat_stats_before[cat]["degenerate"] += 1

    comp_chosen: set[str] = set()
    comp_alloc: dict[int, tuple[int, int]] = {}
    if "compositional" in allowed_cats:
        comp_chosen, comp_alloc = stratified_cap(non_degen_by_cat["compositional"], compositional_cap, seed)

    kept_ids: set[str] = set()
    for cat in sorted(allowed_cats - {"compositional"}):
        kept_ids.update(tid for tid, _ in non_degen_by_cat[cat])
    kept_ids.update(comp_chosen)

    # Preserve original task_order.
    kept_task_rows = [tasks_by_id[tid] for tid in task_order if tid in kept_ids]
    kept_rollout_rows: list[dict[str, Any]] = []
    for t in kept_task_rows:
        grp = sorted(by_task[t["task_id"]], key=lambda x: x["attempt"])
        kept_rollout_rows.extend(grp)

    out_pairs = [(r["task_id"], r["attempt"]) for r in kept_rollout_rows]
    if len(out_pairs) != len(set(out_pairs)):
        raise ValueError("Duplicate (task_id, attempt) in output!")

    kept_cat_counts = Counter(t["category"] for t in kept_task_rows)
    kept_pass_r = [r["reward"] for r in kept_rollout_rows if bool(r.get("full_pass"))]
    kept_fail_r = [r["reward"] for r in kept_rollout_rows if not bool(r.get("full_pass"))]
    degen_check = 0
    t1_total = t1_think = t2_total = t2_think = bracket_leak = 0
    for t in kept_task_rows:
        grp = by_task[t["task_id"]]
        if statistics.pstdev([x["reward"] for x in grp]) <= std_threshold:
            degen_check += 1
        for r in grp:
            amsgs = [m for m in (r.get("messages") or []) if m.get("role") == "assistant"]
            for idx, m in enumerate(amsgs):
                c = m.get("content") or ""
                has_t = "<think>" in c and "</think>" in c
                if "[THINK]" in c or "[/THINK]" in c:
                    bracket_leak += 1
                if idx == 0:
                    t1_total += 1
                    if has_t:
                        t1_think += 1
                else:
                    t2_total += 1
                    if has_t:
                        t2_think += 1

    if degen_check != 0:
        raise ValueError(f"Found {degen_check} degenerate groups in output!")
    disallowed = set(kept_cat_counts) - allowed_cats
    if disallowed:
        raise ValueError(f"Disallowed categories leaked into output: {sorted(disallowed)}")

    summary = {
        "total_rollouts": len(rollouts),
        "pass_rewards_all": pass_rewards_all,
        "fail_rewards_all": fail_rewards_all,
        "penalty_counts": dict(penalty_counts),
        "cat_stats_before": {cat: dict(stats) for cat, stats in sorted(cat_stats_before.items())},
        "comp_before": len(non_degen_by_cat["compositional"]),
        "comp_after": len(comp_chosen),
        "comp_alloc": comp_alloc,
        "kept_cat_counts": dict(kept_cat_counts),
        "kept_all_pass_by_cat": {
            cat: sum(
                1
                for t in kept_task_rows
                if t["category"] == cat and all(bool(x.get("full_pass")) for x in by_task[t["task_id"]])
            )
            for cat in sorted(kept_cat_counts)
        },
        "kept_pass_r": kept_pass_r,
        "kept_fail_r": kept_fail_r,
        "degen_check": degen_check,
        "bracket_leak": bracket_leak,
        "t1_think": t1_think,
        "t1_total": t1_total,
        "t2_think": t2_think,
        "t2_total": t2_total,
    }
    return kept_task_rows, kept_rollout_rows, summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for rescoring and filtering GRPO rollouts."""
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rollouts = read_jsonl(args.rollouts)
    tasks = read_jsonl(args.tasks)

    kept_task_rows, kept_rollout_rows, summary = rescore_and_filter(
        rollouts,
        tasks,
        compositional_cap=args.compositional_cap,
        seed=args.seed,
        allowed_categories=args.allowed_categories,
        expected_rollouts=args.expected_rollouts,
        std_threshold=args.std_threshold,
    )

    _say(f"=== ALL {summary['total_rollouts']:,} RESCORED ROLLOUTS ===")
    _say(f"Passing rollouts: {_format_reward_stats(summary['pass_rewards_all'])}")
    _say(f"Failing rollouts: {_format_reward_stats(summary['fail_rewards_all'])}")
    _say(f"Pass penalty breakdown: {summary['penalty_counts']}")

    _say("\n=== PER-CATEGORY GROUP STATS (BEFORE CAP / EXCLUSION) ===")
    for cat, stats in summary["cat_stats_before"].items():
        _say(f"  {cat:15s}: {stats}")

    _say(
        f"\n=== COMPOSITIONAL STRATIFIED CAP "
        f"({summary['comp_before']} -> {summary['comp_after']}, seed={args.seed}) ==="
    )
    for sc, (before_n, after_n) in summary["comp_alloc"].items():
        _say(f"  solve_count={sc}/8: {before_n} -> {after_n}")

    _say("\n=== FINAL KEPT DATASET STATS ===")
    _say(f"Kept tasks: {len(kept_task_rows)} | Kept rollouts: {len(kept_rollout_rows)}")
    for cat, cnt in sorted(summary["kept_cat_counts"].items()):
        pct = 100.0 * cnt / len(kept_task_rows) if kept_task_rows else 0.0
        all8 = summary["kept_all_pass_by_cat"][cat]
        _say(f"  {cat:15s}: {cnt:3d} ({pct:5.1f}%)  [of which 8/8-pass-with-variance: {all8}]")
    _say(f"Kept passing rollouts: {_format_reward_stats(summary['kept_pass_r'])}")
    _say(f"Kept failing rollouts: {_format_reward_stats(summary['kept_fail_r'])}")
    _say(f"Duplicates: 0 | Degenerate groups: {summary['degen_check']} | [THINK] leakage: {summary['bracket_leak']}")
    t1_pct = (100.0 * summary["t1_think"] / summary["t1_total"]) if summary["t1_total"] else 0.0
    t2_pct = (100.0 * summary["t2_think"] / summary["t2_total"]) if summary["t2_total"] else 0.0
    _say(f"T1 <think>...</think>: {summary['t1_think']}/{summary['t1_total']} ({t1_pct:.2f}%)")
    _say(f"T2+ <think>...</think>: {summary['t2_think']}/{summary['t2_total']} ({t2_pct:.2f}%)")

    write_jsonl(args.out_dir / "kept_tasks.jsonl", kept_task_rows)
    write_jsonl(args.out_dir / "kept_tasks.rollouts.jsonl", kept_rollout_rows)
    _say(f"\nWrote {args.out_dir / 'kept_tasks.jsonl'} and {args.out_dir / 'kept_tasks.rollouts.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
