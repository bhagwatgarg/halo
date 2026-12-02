#!/usr/bin/env python
"""Generate clean-room, deterministic offline synthetic training/validation datasets for Halo."""

import argparse
import json
import sys
from pathlib import Path

from projects.appworld_ul.appworld_ul.runtime import DEFAULT_APPWORLD_DATA_ROOT, load_held_out_task_ids
from projects.appworld_ul.synthetic.generator import (
    export_halo_grpo_jsonl,
    generate_synthetic_dataset,
    verify_zero_appworld_overlap,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate clean-room synthetic AppWorld-UL training JSONL for Halo Environmental GRPO."
    )
    parser.add_argument("--num-tasks", type=int, default=70, help="Number of synthetic tasks to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--split", default="train", help="Logical split tag written into task specs.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/appworld_ul_synthetic_train.jsonl"),
        help="Output JSONL path (defaults outside the git repository).",
    )
    parser.add_argument(
        "--check-appworld-dev-overlap",
        action="store_true",
        help="Compare generated instructions against AppWorld dev tasks to confirm zero overlap.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tasks = generate_synthetic_dataset(num_tasks=args.num_tasks, seed=args.seed, split=args.split)
    out_path = export_halo_grpo_jsonl(tasks, args.output)

    appworld_instrs: list[str] = []
    if args.check_appworld_dev_overlap and DEFAULT_APPWORLD_DATA_ROOT.exists():
        from appworld import update_root  # noqa: PLC0415
        from appworld.task import Task  # noqa: PLC0415

        update_root(str(DEFAULT_APPWORLD_DATA_ROOT))
        for tid in load_held_out_task_ids("dev", DEFAULT_APPWORLD_DATA_ROOT):
            appworld_instrs.append(str(Task.load(tid, load_ground_truth=False).instruction))

    overlap = verify_zero_appworld_overlap(tasks, appworld_instrs)
    summary = {
        "generated": len(tasks),
        "output": str(out_path),
        "overlap": overlap,
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    if not overlap["clean"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
