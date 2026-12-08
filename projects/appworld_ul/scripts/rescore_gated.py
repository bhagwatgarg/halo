#!/usr/bin/env python
"""Rescore offline GRPO rollouts with the gated-decay reward and filter to balanced non-degenerate tasks.

Reward rule:
  - Failing attempt (``not full_pass`` or ``error is not None``): ``0.0`` (strict zero; removes shaping exploits).
  - Passing attempt: ``clamp(1.0 - 0.10 * num_irrelevant_asks - 0.02 * max(0, assistant_turns - 14) - hygiene, 0.50, 1.0)``
    where ``hygiene`` is ``0.10`` if any assistant turn lacks a code block, has unbalanced think tags, or leaks
    ``[THINK]``/``[/THINK]``.

Filtering rule:
  - Drop ``infeasible`` tasks by default (``--exclude-categories infeasible``).
  - Keep tasks whose attempts have non-zero reward variance (``std > 1e-6``), including ``k/k`` passing tasks with
    efficiency/ask/hygiene variance.
  - Deterministically cap ``compositional`` tasks (default 22, seed 42, stratified by solve count via largest-remainder).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.scaffold.protocol import count_code_blocks, has_unbalanced_think_tags  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _has_hygiene_failure(messages: Sequence[Mapping[str, Any]]) -> bool:
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        content = str(msg.get("content") or "")
        if count_code_blocks(content) == 0 or has_unbalanced_think_tags(content):
            return True
        if "[THINK]" in content or "[/THINK]" in content:
            return True
    return False


def score_gated_decay(
    rollout: Mapping[str, Any],
    *,
    irrelevant_ask_penalty: float = 0.10,
    turn_threshold: int = 14,
    excess_turn_penalty: float = 0.02,
    hygiene_penalty: float = 0.10,
    pass_floor: float = 0.50,
) -> float:
    """Compute the strict-zero gated-decay reward for one rollout record."""
    if not rollout.get("full_pass") or rollout.get("error") is not None:
        return 0.0
    grade = rollout.get("grade") or {}
    episode_score = grade.get("episode_score") or {}
    messages = rollout.get("messages") or []
    asst_turns = sum(1 for m in messages if m.get("role") == "assistant")
    irrel_asks = int(episode_score.get("num_irrelevant_asks") or 0)
    excess_turns = max(0, asst_turns - int(turn_threshold))
    hygiene_fail = _has_hygiene_failure(messages)
    raw = (
        1.0
        - float(irrelevant_ask_penalty) * irrel_asks
        - float(excess_turn_penalty) * excess_turns
        - (float(hygiene_penalty) if hygiene_fail else 0.0)
    )
    return round(max(float(pass_floor), min(1.0, raw)), 4)


def _reward_std(rewards: Sequence[float]) -> float:
    if len(rewards) < 2:
        return 0.0
    mean = sum(rewards) / len(rewards)
    return math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))


def _stratified_cap_task_ids(
    task_ids_by_bucket: Mapping[int, list[str]],
    cap: int,
    *,
    seed: int = 42,
) -> list[str]:
    """Deterministically downsample tasks across solve-count buckets via proportional largest-remainder allocation."""
    total = sum(len(v) for v in task_ids_by_bucket.values())
    if cap <= 0 or total <= cap:
        return [tid for bucket in sorted(task_ids_by_bucket) for tid in sorted(task_ids_by_bucket[bucket])]

    buckets = sorted(task_ids_by_bucket)
    quotas: dict[int, int] = {}
    remainders: list[tuple[float, int]] = []
    for b in buckets:
        exact = cap * len(task_ids_by_bucket[b]) / total
        floor_q = min(len(task_ids_by_bucket[b]), int(math.floor(exact)))
        quotas[b] = floor_q
        remainders.append((exact - floor_q, b))
    remaining = cap - sum(quotas.values())
    for _, b in sorted(remainders, key=lambda x: (-x[0], x[1])):
        if remaining <= 0:
            break
        if quotas[b] < len(task_ids_by_bucket[b]):
            quotas[b] += 1
            remaining -= 1

    rng = random.Random(seed)
    picked: list[str] = []
    for b in buckets:
        pool = sorted(task_ids_by_bucket[b])
        rng.shuffle(pool)
        picked.extend(sorted(pool[: quotas[b]]))
    return picked


def rescore_and_filter(
    rollouts: Sequence[Mapping[str, Any]],
    tasks: Sequence[Mapping[str, Any]],
    *,
    exclude_categories: Sequence[str] = ("infeasible",),
    compositional_cap: int = 22,
    seed: int = 42,
    min_std: float = 1e-6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Rescore every rollout and filter tasks to balanced non-degenerate groups."""
    excluded = {c.strip() for c in exclude_categories if c.strip()}
    rescored: list[dict[str, Any]] = []
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rollouts:
        updated = dict(row)
        updated["reward"] = score_gated_decay(row)
        rescored.append(updated)
        by_task[str(updated["task_id"])].append(updated)

    task_by_id = {str(t["task_id"]): dict(t) for t in tasks}
    ordered_task_ids = [str(t["task_id"]) for t in tasks]

    kept_non_comp: list[str] = []
    comp_by_solves: dict[int, list[str]] = defaultdict(list)
    dropped_counts: Counter[str] = Counter()

    for tid in ordered_task_ids:
        attempts = by_task.get(tid, [])
        cat = str(task_by_id[tid].get("category") or (attempts[0].get("category") if attempts else ""))
        if cat in excluded:
            dropped_counts[f"excluded:{cat}"] += 1
            continue
        rewards = [float(a["reward"]) for a in attempts]
        if _reward_std(rewards) <= min_std:
            dropped_counts["degenerate"] += 1
            continue
        if cat == "compositional":
            solves = sum(1 for a in attempts if a.get("full_pass"))
            comp_by_solves[solves].append(tid)
        else:
            kept_non_comp.append(tid)

    comp_before = sum(len(v) for v in comp_by_solves.values())
    comp_kept = set(_stratified_cap_task_ids(comp_by_solves, compositional_cap, seed=seed))
    if comp_before > len(comp_kept):
        dropped_counts["compositional_cap"] += comp_before - len(comp_kept)

    kept_set = set(kept_non_comp) | comp_kept
    kept_tasks = [task_by_id[tid] for tid in ordered_task_ids if tid in kept_set]
    kept_rollouts = [r for r in rescored if str(r["task_id"]) in kept_set]

    passing = [r for r in rescored if r.get("full_pass") and r.get("error") is None]
    failing = [r for r in rescored if not r.get("full_pass") or r.get("error") is not None]
    summary = {
        "total_rollouts": len(rescored),
        "passing_rollouts": len(passing),
        "failing_rollouts": len(failing),
        "passing_reward_mean": round(sum(r["reward"] for r in passing) / max(1, len(passing)), 4),
        "passing_reward_min": min((r["reward"] for r in passing), default=0.0),
        "passing_reward_max": max((r["reward"] for r in passing), default=0.0),
        "kept_tasks": len(kept_tasks),
        "kept_rollouts": len(kept_rollouts),
        "kept_by_category": dict(Counter(str(t["category"]) for t in kept_tasks)),
        "dropped_tasks": dict(sorted(dropped_counts.items())),
        "compositional_buckets_before": {str(k): len(v) for k, v in sorted(comp_by_solves.items())},
        "compositional_buckets_after": {
            str(k): sum(1 for tid in v if tid in comp_kept) for k, v in sorted(comp_by_solves.items())
        },
        "seed": seed,
    }
    return kept_tasks, kept_rollouts, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rollouts", type=Path, required=True, help="Input rollouts JSONL (all attempts).")
    parser.add_argument("--tasks", type=Path, required=True, help="Input tasks JSONL.")
    parser.add_argument("--output-tasks", type=Path, required=True, help="Filtered kept_tasks.jsonl path.")
    parser.add_argument("--output-rollouts", type=Path, required=True, help="Filtered rescored rollouts JSONL path.")
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional JSON summary path.")
    parser.add_argument("--exclude-categories", default="infeasible", help="Comma-separated categories to drop.")
    parser.add_argument("--compositional-cap", type=int, default=22, help="Max compositional tasks to keep (0=uncapped).")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rollouts = _read_jsonl(args.rollouts)
    tasks = _read_jsonl(args.tasks)
    excluded = [c.strip() for c in args.exclude_categories.split(",") if c.strip()]
    kept_tasks, kept_rollouts, summary = rescore_and_filter(
        rollouts,
        tasks,
        exclude_categories=excluded,
        compositional_cap=args.compositional_cap,
        seed=args.seed,
    )
    args.output_tasks.parent.mkdir(parents=True, exist_ok=True)
    args.output_rollouts.parent.mkdir(parents=True, exist_ok=True)
    args.output_tasks.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_tasks), encoding="utf-8")
    args.output_rollouts.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_rollouts), encoding="utf-8"
    )
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
