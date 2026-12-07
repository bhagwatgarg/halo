#!/usr/bin/env python
"""Group sorted GRPO attempts into offline GRPO rows: one row per task, its prompt and every attempt's reply.

Reads ``sort_grpo_tasks.py``'s ``<output>.rollouts.jsonl`` (each attempt's conversation and tiered reward from the
deterministic database checker) and the kept tasks. A row's ``prompt`` is the conversation's system and first user
message, each completion the rest of an attempt trimmed to its last assistant turn (so trailing post-episode
observations never trigger a synthetic EOS), and ``rewards`` the attempts' rewards (optionally binarized at
``--binarize-at``). An attempt that errored or holds no assistant turn is left out; a task left with fewer than two
attempts is dropped.
Usage: build_offline_grpo_rows.py --rollouts R.rollouts.jsonl --tasks kept_tasks.jsonl --output rows.jsonl [--binarize-at 0.9]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# The leading messages every attempt of a task shares: the system prompt and the task's first user turn.
_PROMPT_MESSAGES = 2


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _trim_trailing_non_assistant(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop trailing non-assistant turns (e.g. terminal observations) so completions end on an assistant reply."""
    end = len(messages)
    while end > 0 and messages[end - 1]["role"] != "assistant":
        end -= 1
    return messages[:end]


def build_rows(
    rollouts: list[dict[str, Any]],
    task_ids: list[str],
    *,
    binarize_at: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Offline GRPO rows for ``task_ids`` in their order, and counts of what was left out; raises when two attempts
    of one task disagree on the prompt, which would make one row's completions answer different prompts."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for attempt in sorted(rollouts, key=lambda r: (r["task_id"], r["attempt"])):
        by_task[attempt["task_id"]].append(attempt)
    rows, dropped = [], {"errored_attempts": 0, "tasks_under_two_attempts": 0}
    for task_id in task_ids:
        kept_prompts: list[list[dict[str, Any]]] = []
        kept_completions: list[list[dict[str, Any]]] = []
        kept_rewards: list[float] = []
        for attempt in by_task[task_id]:
            raw_messages = attempt["messages"]
            if not raw_messages or len(raw_messages) <= _PROMPT_MESSAGES:
                dropped["errored_attempts"] += 1
                continue
            normalized = [{"role": m["role"], "content": m["content"]} for m in raw_messages]
            completion = _trim_trailing_non_assistant(normalized[_PROMPT_MESSAGES:])
            if not completion:
                dropped["errored_attempts"] += 1
                continue
            kept_prompts.append(normalized[:_PROMPT_MESSAGES])
            kept_completions.append(completion)
            reward = float(attempt["reward"])
            if binarize_at is not None:
                reward = 1.0 if reward >= binarize_at else 0.0
            kept_rewards.append(reward)
        if len(kept_completions) < 2:
            dropped["tasks_under_two_attempts"] += 1
            continue
        prompt = kept_prompts[0]
        if any(p != prompt for p in kept_prompts):
            raise SystemExit(f"{task_id}: its attempts start from different prompts; they cannot form one group.")
        rows.append(
            {
                "task_id": task_id,
                "prompt": prompt,
                "completions": kept_completions,
                "rewards": kept_rewards,
            }
        )
    return rows, dropped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True, help="The kept tasks; their order is the rows' order.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--binarize-at",
        type=float,
        default=None,
        help="Optional threshold: map rewards >= threshold to 1.0 and < threshold to 0.0.",
    )
    args = parser.parse_args(argv)
    task_ids = [row["task_id"] for row in _read_jsonl(args.tasks)]
    rows, dropped = build_rows(_read_jsonl(args.rollouts), task_ids, binarize_at=args.binarize_at)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    degenerate = sum(1 for r in rows if max(r["rewards"]) == min(r["rewards"]))
    summary: dict[str, Any] = {
        "tasks": len(task_ids),
        "rows": len(rows),
        "degenerate_groups": degenerate,
        "non_degenerate_rows": len(rows) - degenerate,
        "completions": sum(len(r["rewards"]) for r in rows),
        "non_degenerate_completions": sum(len(r["rewards"]) for r in rows if max(r["rewards"]) != min(r["rewards"])),
        **dropped,
    }
    if args.binarize_at is not None:
        summary["binarize_at"] = args.binarize_at
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
