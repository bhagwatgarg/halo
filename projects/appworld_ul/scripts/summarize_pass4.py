#!/usr/bin/env python
"""Pass@1, pass@k and per-category solve histograms over the k seed reports of one model.

Reads ``<root>/seed_<n>/eval_v2_<model>/eval_report.json``, the layout ``run_modal_eval_sweep.sh --seeds`` writes.
Usage: summarize_pass4.py ROOT --model NAME.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def solve_counts(root: Path, model: str) -> tuple[dict[str, list[bool]], dict[str, str]]:
    """Each task's I-TGC verdict per seed report, and its category; raises when a report lacks a task another has."""
    reports = sorted(root.glob(f"seed_*/eval_v2_{model}/eval_report.json"))
    if not reports:
        raise SystemExit(f"no seed_*/eval_v2_{model}/eval_report.json under {root}")
    attempts: dict[str, list[bool]] = defaultdict(list)
    categories: dict[str, str] = {}
    for path in reports:
        for episode in json.loads(path.read_text(encoding="utf-8"))["episodes"]:
            attempts[episode["task_id"]].append(bool(episode["i_tgc"]))
            categories[episode["task_id"]] = episode["category"]
    partial = sorted(task for task, verdicts in attempts.items() if len(verdicts) != len(reports))
    if partial:
        raise SystemExit(f"{len(partial)} tasks miss a result in some of the {len(reports)} reports: {partial[:5]}")
    return dict(attempts), categories


def summarize(attempts: dict[str, list[bool]], categories: dict[str, str]) -> dict:
    k = len(next(iter(attempts.values())))
    by_category: dict[str, Counter[int]] = defaultdict(Counter)
    for task, verdicts in attempts.items():
        by_category[categories[task]][sum(verdicts)] += 1
    return {
        "tasks": len(attempts),
        "attempts": k,
        "pass_at_1": round(sum(sum(v) / k for v in attempts.values()) / len(attempts), 4),
        f"pass_at_{k}": round(sum(any(v) for v in attempts.values()) / len(attempts), 4),
        "solved_count_histogram": dict(sorted(Counter(sum(v) for v in attempts.values()).items())),
        "by_category": {c: dict(sorted(n.items())) for c, n in sorted(by_category.items())},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", required=True, help="The served model name the sweep evaluated.")
    args = parser.parse_args(argv)
    sys.stdout.write(json.dumps(summarize(*solve_counts(args.root, args.model)), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
