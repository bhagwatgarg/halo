#!/usr/bin/env python
"""Keep the GRPO tasks a served policy solves on some but not all of k attempts, sampled as the GRPO recipe samples.

Each attempt is one ``run_eval.py`` pass over every task at its own seed, with the recipe's temperature, top-p, turn
cap and per-turn token cap, and the same user simulator a run would use. A task is solved when the GRPO
environment's grade (``CompiledGrade``) passes I-TGC; a task solved on every attempt or on none gives a group no
advantage. Writes the kept rows to ``--output``, the solve counts and reward histogram beside it, and every attempt
(conversation, grade, tiered reward) to ``<output>.rollouts.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.halo_env import GRPO_RECIPE, load_reward_tiers  # noqa: E402
from projects.appworld_ul.metrics.scoring import EpisodeScore  # noqa: E402
from projects.appworld_ul.scripts.summarize_pass4 import summarize  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", type=Path, required=True, help="GRPO tasks JSONL (build_grpo_tasks.sh output).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True, help="Holds seed_<n>/eval_v2_<model> per attempt.")
    parser.add_argument("--policy-base-url", required=True)
    parser.add_argument("--policy-model", required=True)
    parser.add_argument("--user-sim-provider", required=True)
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--recipe", type=Path, default=GRPO_RECIPE)
    parser.add_argument("--max-workers", type=int, default=32)
    parser.add_argument("--budget-cap-usd", type=float, required=True, help="API cap for each attempt's user sim.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--secrets-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    recipe = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines() if line.strip()]
    optional = [
        *(["--data-root", str(args.data_root)] if args.data_root else []),
        *(["--secrets-dir", str(args.secrets_dir)] if args.secrets_dir else []),
    ]
    for seed in range(args.attempts):
        out_dir = args.eval_root / f"seed_{seed}" / f"eval_v2_{args.policy_model}"
        episodes = out_dir / "episodes.jsonl"
        if episodes.is_file() and len(episodes.read_text(encoding="utf-8").splitlines()) >= len(rows):
            continue
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("run_eval.py")),
                "--suite",
                "compiled",
                "--dataset-jsonl",
                str(args.tasks),
                # run_eval takes two compiled tasks unless told how many.
                "--max-tasks",
                str(len(rows)),
                "--resume",
                "--policy-provider",
                "local_vllm",
                "--policy-base-url",
                args.policy_base_url,
                "--policy-model",
                args.policy_model,
                "--policy-temperature",
                str(recipe["rollout_temperature"]),
                "--policy-top-p",
                str(recipe["rollout_top_p"]),
                "--policy-max-tokens",
                str(recipe["rollout_max_tokens"]),
                "--max-turns",
                str(recipe["max_turns"]),
                "--user-sim-provider",
                args.user_sim_provider,
                "--max-workers",
                str(args.max_workers),
                "--budget-cap-usd",
                str(args.budget_cap_usd),
                "--seed",
                str(seed),
                "--output-dir",
                str(out_dir),
                *optional,
            ],
            check=True,
        )
    rollouts = read_rollouts(args.eval_root, args.policy_model, args.attempts, args.recipe)
    attempts: dict[str, list[bool]] = {}
    for r in rollouts:
        attempts.setdefault(r["task_id"], []).append(r["full_pass"])
    missing = [r["task_id"] for r in rows if len(attempts.get(r["task_id"], ())) != args.attempts]
    if missing:
        raise SystemExit(f"{len(missing)} tasks lack {args.attempts} graded attempts: {missing[:5]}")
    categories = {r["task_id"]: r["category"] for r in rows}
    kept = [r for r in rows if 0 < sum(attempts[r["task_id"]]) < args.attempts]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    args.output.with_suffix(".rollouts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rollouts), encoding="utf-8"
    )
    summary = {
        **summarize({t: attempts[t] for t in categories}, categories),
        "kept_tasks": len(kept),
        "kept_by_category": dict(Counter(r["category"] for r in kept)),
        "reward_histogram": dict(sorted(Counter(r["reward"] for r in rollouts).items())),
        "errored_attempts": sum(r["error"] is not None for r in rollouts),
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def read_rollouts(eval_root: Path, model: str, attempts: int, recipe: Path) -> list[dict]:
    """Every attempt's conversation, grade and tiered reward; an attempt that errored scores 0 with no grade."""
    tiers = load_reward_tiers(recipe)
    out = []
    for seed in range(attempts):
        path = eval_root / f"seed_{seed}" / f"eval_v2_{model}" / "episodes.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            grade = rec.get("grade")
            reward = 0.0
            if grade is not None:
                score = EpisodeScore.from_dict(grade["episode_score"])
                reward = round(tiers.objective(score, goal_verified=grade["goal_verified"]), 4)
            out.append(
                {
                    "task_id": rec["spec"]["task_id"],
                    "category": rec["score"]["category"],
                    "attempt": seed,
                    "full_pass": bool(grade and grade["i_tgc"]),
                    "reward": reward,
                    "messages": (rec.get("transcript") or {}).get("messages"),
                    "grade": grade,
                    "error": rec.get("error"),
                }
            )
    return out


if __name__ == "__main__":
    sys.exit(main())
