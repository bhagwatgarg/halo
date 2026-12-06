#!/usr/bin/env python
"""Export generated AppWorld-UL tasks as GRPO environment rows, dropping every world listed in the exclusion files."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.scripts.format_sft import collect_excluded_world_ids  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-jsonl", type=Path, required=True, help="generate.py's train.jsonl.")
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument(
        "--exclude-worlds-from", nargs="*", type=Path, default=[], help="JSONL files (eval sets, SFT tasks)."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    excluded = collect_excluded_world_ids((), args.exclude_worlds_from)
    rows = [json.loads(line) for line in args.tasks_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = [r for r in rows if r["world_id"] not in excluded]
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    summary = {
        "rows": len(kept),
        "worlds": len({r["world_id"] for r in kept}),
        "dropped_for_excluded_worlds": len(rows) - len(kept),
        "by_category": dict(Counter(r["category"] for r in kept)),
    }
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
