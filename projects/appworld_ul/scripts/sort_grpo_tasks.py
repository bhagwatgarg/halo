#!/usr/bin/env python3
"""Keep tasks whose policy solves at least one and fewer than all four attempts."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--policy-base-url", required=True)
    parser.add_argument("--policy-model", required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--secrets-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    if args.limit is not None:
        rows = rows[: args.limit]
    counts: Counter[str] = Counter()
    for row in rows:
        task_id = str(row["task_id"])
        for seed in range(4):
            out_dir = args.eval_root / task_id / f"seed_{seed}"
            command = [
                sys.executable,
                str(Path(__file__).with_name("run_eval.py")),
                "--suite",
                "compiled",
                "--dataset-jsonl",
                str(args.tasks),
                "--task-ids",
                task_id,
                "--policy-backend",
                "local_vllm",
                "--policy-base-url",
                args.policy_base_url,
                "--policy-model",
                args.policy_model,
                "--policy-temperature",
                "0.8",
                "--policy-top-p",
                "0.95",
                "--max-turns",
                "30",
                "--seed",
                str(seed),
                "--output-dir",
                str(out_dir),
            ]
            if args.data_root is not None:
                command.extend(["--data-root", str(args.data_root)])
            if args.secrets_dir is not None:
                command.extend(["--secrets-dir", str(args.secrets_dir)])
            subprocess.run(command, check=True)
            report = json.loads((out_dir / "eval_report.json").read_text())
            if report["episodes"] and report["episodes"][0].get("i_tgc"):
                counts[task_id] += 1
    kept = [row for row in rows if 0 < counts[row["task_id"]] < 4]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in kept))
    summary = {
        "input_tasks": len(rows),
        "kept_tasks": len(kept),
        "solve_count_histogram": dict(sorted(Counter(counts[row["task_id"]] for row in rows).items())),
        "by_category": {
            category: dict(sorted(Counter(counts[row["task_id"]] for row in rows if row.get("category") == category).items()))
            for category in sorted({row.get("category", "") for row in rows})
        },
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
