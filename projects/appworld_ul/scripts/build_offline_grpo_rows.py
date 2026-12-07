#!/usr/bin/env python
"""Group sorted GRPO attempts into offline GRPO rows: one row per task, its prompt and every attempt's reply.

Reads ``sort_grpo_tasks.py``'s ``<output>.rollouts.jsonl`` (each attempt's conversation and tiered reward from the
deterministic database checker) and the kept tasks. A row's ``prompt`` is the conversation's system and first user
message, each completion the rest of an attempt, and ``rewards`` the attempts' tiered rewards. An attempt that errored
has no conversation and is left out; a task left with fewer than two attempts is dropped.
Usage: build_offline_grpo_rows.py --rollouts R.rollouts.jsonl --tasks kept_tasks.jsonl --output rows.jsonl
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


def build_rows(rollouts: list[dict[str, Any]], task_ids: list[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Offline GRPO rows for ``task_ids`` in their order, and counts of what was left out; raises when two attempts
    of one task disagree on the prompt, which would make one row's completions answer different prompts."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for attempt in sorted(rollouts, key=lambda r: (r["task_id"], r["attempt"])):
        by_task[attempt["task_id"]].append(attempt)
    rows, dropped = [], {"errored_attempts": 0, "tasks_under_two_attempts": 0}
    for task_id in task_ids:
        attempts = [a for a in by_task[task_id] if a["messages"]]
        dropped["errored_attempts"] += len(by_task[task_id]) - len(attempts)
        if len(attempts) < 2:
            dropped["tasks_under_two_attempts"] += 1
            continue
        messages = [[{"role": m["role"], "content": m["content"]} for m in a["messages"]] for a in attempts]
        prompt = messages[0][:_PROMPT_MESSAGES]
        if any(m[:_PROMPT_MESSAGES] != prompt for m in messages):
            raise SystemExit(f"{task_id}: its attempts start from different prompts; they cannot form one group.")
        rows.append(
            {
                "task_id": task_id,
                "prompt": prompt,
                "completions": [m[_PROMPT_MESSAGES:] for m in messages],
                "rewards": [a["reward"] for a in attempts],
            }
        )
    return rows, dropped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True, help="The kept tasks; their order is the rows' order.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    task_ids = [row["task_id"] for row in _read_jsonl(args.tasks)]
    rows, dropped = build_rows(_read_jsonl(args.rollouts), task_ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {
        "tasks": len(task_ids),
        "rows": len(rows),
        "completions": sum(len(r["rewards"]) for r in rows),
        **dropped,
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
