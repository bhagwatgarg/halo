#!/usr/bin/env python3
"""Aggregate four eval reports into pass@1, pass@4, and category histograms."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", default="ep2")
    args = parser.parse_args()
    attempts: dict[str, list[bool]] = defaultdict(list)
    categories: dict[str, str] = {}
    for report_path in sorted(args.root.glob(f"seed_*/eval_v2_{args.model}/eval_report.json")):
        report = json.loads(report_path.read_text())
        for episode in report["episodes"]:
            task_id = str(episode["task_id"])
            attempts[task_id].append(bool(episode.get("i_tgc")))
            categories[task_id] = str(episode.get("category", "unknown"))
    if len({len(values) for values in attempts.values()}) != 1 or not attempts:
        raise SystemExit("expected four reports containing one result per task")
    width = len(next(iter(attempts.values())))
    solved_counts = Counter(sum(values) for values in attempts.values())
    category_counts: dict[str, Counter[int]] = defaultdict(Counter)
    for task_id, values in attempts.items():
        category_counts[categories[task_id]][sum(values)] += 1
    result = {
        "tasks": len(attempts),
        "attempts": width,
        "pass_at_1": sum(sum(values) / width for values in attempts.values()) / len(attempts),
        "pass_at_4": sum(any(values) for values in attempts.values()) / len(attempts),
        "solved_count_histogram": dict(sorted(solved_counts.items())),
        "by_category": {category: dict(sorted(counts.items())) for category, counts in sorted(category_counts.items())},
    }
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
