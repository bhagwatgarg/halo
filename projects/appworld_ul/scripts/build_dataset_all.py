#!/usr/bin/env python
"""Reproduce one named SFT mix: build the runs it holds, mix them, write the review page.

A run whose folder already holds a rollout is kept as it is, so a rerun spends nothing on finished runs. A run made
with ``from_tasks`` reruns the teacher on that run's tasks, which is built first.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

_SCRIPTS = Path(__file__).resolve().parent
_PROJECT = _SCRIPTS.parent
_REPO_ROOT = _PROJECT.parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=_PROJECT / "configs/sft_runs.yaml")
    parser.add_argument("--mix", default=None, help="A mix named in the config (its default_mix when unset).")
    parser.add_argument(
        "--out", type=Path, default=None, help="The mixed dataset folder (default .cache/mixes/<mix>)."
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and its cost estimate; run nothing.")
    return parser.parse_args(argv)


def _runs_needed(cfg: dict, mix: str) -> list[dict]:
    """The runs ``mix`` holds and the runs their ``from_tasks`` read, in config order."""
    by_name = {r["name"]: r for r in cfg["runs"]}
    needed: set[str] = set()
    pending = list(cfg["mixes"][mix]["runs"])
    while pending:
        name = pending.pop()
        if name not in needed:
            needed.add(name)
            pending.extend([by_name[name]["from_tasks"]] if by_name[name].get("from_tasks") else [])
    return [r for r in cfg["runs"] if r["name"] in needed]


def plan_steps(cfg: dict, config: Path, mix: str, out: Path) -> tuple[list[tuple[str, list[str]]], float, float]:
    """The commands to run in order, with the estimated and the capped USD for the runs still to build."""
    steps: list[tuple[str, list[str]]] = []
    estimate = cap = 0.0
    out_of = {r["name"]: r["out"] for r in cfg["runs"]}
    for run in _runs_needed(cfg, mix):
        if (_REPO_ROOT / run["out"] / "rollout/results.jsonl").is_file():
            steps.append((f"{run['name']}: already built, kept ($0)", []))
            continue
        estimate += min(run["max_cost_usd"], run["num_worlds"] * float(cfg["estimated_usd_per_world"]))
        cap += run["max_cost_usd"]
        steps.append(
            (
                f"{run['name']}: build {run['num_worlds']} worlds at seed {run['seed']} (cap ${run['max_cost_usd']:.2f})",
                [
                    "bash",
                    str(_SCRIPTS / "build_sft_data.sh"),
                    "--out",
                    run["out"],
                    "--num-worlds",
                    str(run["num_worlds"]),
                    "--seed",
                    str(run["seed"]),
                    "--tasks-per-world",
                    str(run["tasks_per_world"]),
                    "--max-cost-usd",
                    str(run["max_cost_usd"]),
                    *(["--from-tasks", out_of[run["from_tasks"]]] if run.get("from_tasks") else []),
                ],
            )
        )
    steps.append(
        (
            f"mix {mix}: the clean rows with its seeded replay ($0)",
            ["bash", str(_SCRIPTS / "build_train_mix.sh"), "--config", str(config), "--mix", mix, "--out", str(out)],
        )
    )
    steps.append(
        (
            "write the review page ($0)",
            [sys.executable, str(_SCRIPTS / "review_dataset.py"), "--mix", str(out)],
        )
    )
    return steps, estimate, cap


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    mix = args.mix or cfg["default_mix"]
    if mix not in cfg["mixes"]:
        raise SystemExit(f"mix {mix!r} is not in {args.config}; it lists {sorted(cfg['mixes'])}.")
    out = (args.out or _PROJECT / ".cache/mixes" / mix).resolve()
    steps, estimate, cap = plan_steps(cfg, args.config.resolve(), mix, out)
    for i, (what, cmd) in enumerate(steps, start=1):
        sys.stdout.write(f"{i}. {what}\n" + (f"   {' '.join(cmd)}\n" if cmd else ""))
    sys.stdout.write(f"API cost: about ${estimate:.2f}, at most ${cap:.2f}; no GPU.\n")
    if args.dry_run:
        return 0
    # The shell steps pick their interpreter from PYTHON; they get this one unless the caller chose.
    env = {**os.environ, "PYTHON": os.environ.get("PYTHON", sys.executable)}
    for what, cmd in steps:
        if cmd:
            sys.stdout.write(f"\n== {what}\n")
            sys.stdout.flush()
            subprocess.run(cmd, cwd=_REPO_ROOT, env=env, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
