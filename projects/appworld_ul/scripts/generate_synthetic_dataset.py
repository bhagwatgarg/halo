#!/usr/bin/env python
"""Generate clean-room, deterministic offline synthetic training/validation datasets for Halo."""

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.appworld_ul.runtime import load_held_out_task_ids, resolve_appworld_data_root  # noqa: E402
from projects.appworld_ul.synthetic.generator import (  # noqa: E402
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
        "--appworld-data-root",
        type=Path,
        default=None,
        help="Optional AppWorld data root for overlap checking (defaults to APPWORLD_DATA_ROOT / APPWORLD_ROOT).",
    )
    parser.add_argument(
        "--check-appworld-dev-overlap",
        action="store_true",
        help="Compare generated instructions against AppWorld dev tasks; fail non-zero if data is missing or overlaps.",
    )
    parser.add_argument(
        "--use-nebius-paraphrase",
        action="store_true",
        help="Optional Nebius Token Factory prompt paraphrasing (requires NEBIUS_API_KEY; off by default).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tasks = generate_synthetic_dataset(
        num_tasks=args.num_tasks,
        seed=args.seed,
        split=args.split,
        use_nebius_paraphrase=args.use_nebius_paraphrase,
    )
    out_path = export_halo_grpo_jsonl(tasks, args.output)

    appworld_instrs: list[str] = []
    if args.check_appworld_dev_overlap:
        aw_root = resolve_appworld_data_root(args.appworld_data_root)
        if not (aw_root / "data" / "tasks").is_dir():
            sys.stderr.write(
                f"ERROR: Cannot verify AppWorld dev overlap because AppWorld data root is missing: {aw_root}\n"
            )
            raise SystemExit(2)

        from appworld import update_root  # noqa: PLC0415
        from appworld.task import Task  # noqa: PLC0415

        update_root(str(aw_root))
        dev_ids = load_held_out_task_ids("dev", aw_root)
        if not dev_ids:
            sys.stderr.write(f"ERROR: Loaded 0 AppWorld dev tasks from {aw_root}.\n")
            raise SystemExit(2)
        for tid in dev_ids:
            appworld_instrs.append(str(Task.load(tid, load_ground_truth=False).instruction))

    overlap = verify_zero_appworld_overlap(tasks, appworld_instrs)
    summary = {
        "generated": len(tasks),
        "output": str(out_path),
        "dev_tasks_checked": len(appworld_instrs),
        "overlap": overlap,
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    if not overlap["clean"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
