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
import multiprocessing
import re
import subprocess
import sys
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.appworld_ul.perturbations import load_overlay_jsonl  # noqa: E402
from projects.appworld_ul.appworld_ul.runtime import resolve_appworld_data_root  # noqa: E402
from projects.appworld_ul.compiler.providers import resolve_provider_config  # noqa: E402
from projects.appworld_ul.compiler.runtime import (  # noqa: E402
    compiled_spec_to_perturbed_task_spec,
    load_arrow_jsonl,
)
from projects.appworld_ul.compiler.schema import CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.eval.evaluator import (  # noqa: E402
    _load_resumed_episodes,
    make_error_episode_score,
    read_jsonl_checkpoint,
    write_jsonl_atomic,
)
from projects.appworld_ul.halo_env import GRPO_RECIPE, RewardTiers, load_reward_tiers  # noqa: E402
from projects.appworld_ul.metrics.scoring import EpisodeScore, aggregate_scores  # noqa: E402
from projects.appworld_ul.scripts import run_eval  # noqa: E402
from projects.appworld_ul.scripts._cli_common import (  # noqa: E402
    APPWORLD_WORKER_RSS_MB,
    COMPILED_WORKER_RSS_MB,
    cap_worker_concurrency,
    safe_max_workers,
)
from projects.appworld_ul.scripts.summarize_pass4 import summarize  # noqa: E402

_SAFE_EXP_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--suite",
        choices=("compiled", "appworld_ul"),
        default="compiled",
        help="Suite to sample: compiled synthetic worlds or real AppWorld overlays.",
    )
    parser.add_argument(
        "--tasks", type=Path, default=None, help="GRPO tasks JSONL (or overlay JSONL for appworld_ul)."
    )
    parser.add_argument("--overlay-jsonl", type=Path, default=None, help="Alias for --tasks when --suite appworld_ul.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True, help="Holds seed_<n>/eval_v2_<model> per attempt.")
    parser.add_argument("--policy-base-url", required=True)
    parser.add_argument("--policy-model", required=True)
    parser.add_argument("--user-sim-provider", required=True)
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--recipe", type=Path, default=GRPO_RECIPE)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--policy-max-tokens", type=int, default=None)
    parser.add_argument("--policy-keep-think-history", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--budget-cap-usd", type=float, required=True, help="API cap for each attempt's user sim.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--secrets-dir", type=Path, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.overlay_jsonl is None and args.tasks is None:
        parser.error("one of --tasks or --overlay-jsonl is required")
    return args


def _seed_is_complete(episodes_path: Path, expected_task_ids: set[str]) -> bool:
    records, had_truncated_tail = read_jsonl_checkpoint(episodes_path)
    if had_truncated_tail:
        return False
    present = {str((r.get("spec") or {}).get("task_id") or "") for r in records}
    return expected_task_ids.issubset(present)


def _run_flat_attempts(
    args: argparse.Namespace,
    *,
    tasks_path: Path,
    pending_seeds: list[int],
    recipe: dict[str, Any],
    eff_workers: int,
) -> None:
    """Run all pending (task, seed) episodes in one flat worker pool with unique per-(task, attempt) experiment dirs."""
    if args.suite == "compiled":
        compiled_tasks = [CompiledTaskSpec.model_validate_json(r.spec_json) for r in load_arrow_jsonl(tasks_path)]
        specs = [compiled_spec_to_perturbed_task_spec(t) for t in compiled_tasks]
        compiled_by_id = {t.task_id: t.model_dump_json() for t in compiled_tasks}
        data_root_str: str | None = None
    else:
        specs = [ov.to_perturbed_task_spec() for ov in load_overlay_jsonl(tasks_path)]
        compiled_by_id = {}
        data_root_str = str(resolve_appworld_data_root(args.data_root))

    secrets_str = str(args.secrets_dir) if args.secrets_dir else None
    policy_cfg = resolve_provider_config(
        "policy",
        provider="local_vllm",
        base_url=args.policy_base_url,
        model=args.policy_model,
        secrets_dir=secrets_str,
        require_api_key=False,
    )
    user_cfg = resolve_provider_config(
        "user_sim",
        provider=args.user_sim_provider,
        secrets_dir=secrets_str,
        require_api_key=False,
    )
    if policy_cfg.keyless:
        run_eval._preflight_openai_endpoint(args.policy_base_url or policy_cfg.base_url, "Policy")
    if user_cfg.keyless:
        run_eval._preflight_openai_endpoint(user_cfg.base_url, "User simulator")

    budget_cap = float(args.budget_cap_usd) if (not policy_cfg.keyless or not user_cfg.keyless) else None
    max_tokens = int(args.policy_max_tokens if args.policy_max_tokens is not None else recipe["rollout_max_tokens"])
    tag = uuid.uuid4().hex[:8]

    seed_dirs = {seed: args.eval_root / f"seed_{seed}" / f"eval_v2_{args.policy_model}" for seed in pending_seeds}
    for out_dir in seed_dirs.values():
        out_dir.mkdir(parents=True, exist_ok=True)
    resumed_by_seed = {
        seed: (_load_resumed_episodes(d / "episodes.jsonl") if args.resume else {}) for seed, d in seed_dirs.items()
    }
    seed_results = {seed: dict(resumed) for seed, resumed in resumed_by_seed.items()}

    # Order by (spec, seed) so concurrent attempts of the same task share vLLM Turn-1 KV prefixes.
    jobs: list[tuple[int, run_eval._EvalWorkerPayload]] = []
    for spec in specs:
        safe_tid = _SAFE_EXP_RE.sub("_", spec.task_id)
        for seed in pending_seeds:
            if spec.task_id in resumed_by_seed[seed]:
                continue
            jobs.append(
                (
                    seed,
                    run_eval._EvalWorkerPayload(
                        index=len(jobs),
                        suite=args.suite,
                        spec=spec,
                        compiled_task_json=compiled_by_id.get(spec.task_id),
                        data_root=data_root_str,
                        experiment_name=f"grpo_{tag}_a{seed}_{safe_tid}",
                        max_turns=int(recipe["max_turns"]),
                        output_dir=str(seed_dirs[seed]),
                        policy_provider=policy_cfg.provider,
                        policy_base_url=args.policy_base_url or policy_cfg.base_url,
                        policy_model=args.policy_model or policy_cfg.model,
                        policy_keyless=bool(policy_cfg.keyless),
                        policy_enable_thinking=None,
                        policy_keep_think_history=bool(args.policy_keep_think_history),
                        policy_temperature=float(recipe["rollout_temperature"]),
                        policy_top_p=float(recipe["rollout_top_p"]),
                        policy_max_tokens=max_tokens,
                        seed=seed,
                        user_provider=user_cfg.provider,
                        user_base_url=user_cfg.base_url,
                        user_model=user_cfg.model,
                        user_keyless=bool(user_cfg.keyless),
                        user_enable_thinking=None,
                        decision_gate_turns=True,
                        provider_config=None,
                        secrets_dir=secrets_str,
                        budget_cap_usd=budget_cap,
                    ),
                )
            )

    for seed in pending_seeds:
        if resumed_by_seed[seed]:
            write_jsonl_atomic(seed_dirs[seed] / "episodes.jsonl", [rec for _, rec in resumed_by_seed[seed].values()])
    ep_files = {
        seed: (seed_dirs[seed] / "episodes.jsonl").open("a" if resumed_by_seed[seed] else "w", encoding="utf-8")
        for seed in pending_seeds
    }
    budget_exceeded = False

    def _record(seed: int, payload: run_eval._EvalWorkerPayload, res: dict[str, Any]) -> None:
        rec = res.get("rec")
        score = res.get("score")
        if rec is not None:
            ep_files[seed].write(json.dumps(rec, ensure_ascii=False) + "\n")
            ep_files[seed].flush()
            if score is not None:
                seed_results[seed][payload.spec.task_id] = (score, rec)

    def _err(payload: run_eval._EvalWorkerPayload, exc: Exception) -> dict[str, Any]:
        err_score = make_error_episode_score(payload.spec)
        return {
            "index": payload.index,
            "score": err_score,
            "rec": {
                "spec": payload.spec.to_dict(),
                "score": err_score.to_dict(),
                "transcript": None,
                "error": str(exc),
            },
            "budget_exceeded": False,
        }

    try:
        if eff_workers <= 1:
            for seed, payload in jobs:
                try:
                    res = run_eval._run_eval_worker(payload.index, payload)
                except Exception as exc:
                    res = _err(payload, exc)
                _record(seed, payload, res)
                if res.get("budget_exceeded"):
                    budget_exceeded = True
                    break
        elif jobs:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=eff_workers, mp_context=ctx) as pool:
                futs = {pool.submit(run_eval._run_eval_worker, p.index, p): (seed, p) for seed, p in jobs}
                for fut in as_completed(futs):
                    seed, payload = futs[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:
                        res = _err(payload, exc)
                    _record(seed, payload, res)
                    if res.get("budget_exceeded") and not budget_exceeded:
                        budget_exceeded = True
                        for pending in futs:
                            pending.cancel()
    finally:
        for fh in ep_files.values():
            fh.close()

    for seed in pending_seeds:
        ordered = [seed_results[seed][s.task_id] for s in specs if s.task_id in seed_results[seed]]
        write_jsonl_atomic(seed_dirs[seed] / "episodes.jsonl", [rec for _, rec in ordered])
        report = {
            "metrics": aggregate_scores([sc for sc, _ in ordered]).to_dict(),
            "episodes": [rec["score"] for _, rec in ordered],
            "budget_exceeded": budget_exceeded,
        }
        (seed_dirs[seed] / "eval_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tasks_path = args.overlay_jsonl or args.tasks
    assert tasks_path is not None
    worker_rss_mb = APPWORLD_WORKER_RSS_MB if args.suite == "appworld_ul" else COMPILED_WORKER_RSS_MB
    eff_workers = (
        safe_max_workers(worker_rss_mb=worker_rss_mb)
        if args.max_workers is None
        else cap_worker_concurrency(args.max_workers, worker_rss_mb=worker_rss_mb, label=f"grpo_sort:{args.suite}")
    )
    recipe = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    optional = [
        *(["--data-root", str(args.data_root)] if args.data_root else []),
        *(["--secrets-dir", str(args.secrets_dir)] if args.secrets_dir else []),
    ]
    expected_task_ids = {str(r["task_id"]) for r in rows}
    pending_seeds = (
        [
            seed
            for seed in range(args.attempts)
            if not _seed_is_complete(
                args.eval_root / f"seed_{seed}" / f"eval_v2_{args.policy_model}" / "episodes.jsonl",
                expected_task_ids,
            )
        ]
        if args.resume
        else list(range(args.attempts))
    )
    if len(pending_seeds) > 1:
        _run_flat_attempts(
            args,
            tasks_path=tasks_path,
            pending_seeds=pending_seeds,
            recipe=recipe,
            eff_workers=eff_workers,
        )
    elif len(pending_seeds) == 1:
        seed = pending_seeds[0]
        out_dir = args.eval_root / f"seed_{seed}" / f"eval_v2_{args.policy_model}"
        input_flag = "--overlay-jsonl" if args.suite == "appworld_ul" else "--dataset-jsonl"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("run_eval.py")),
                "--suite",
                args.suite,
                input_flag,
                str(tasks_path),
                # run_eval takes two tasks unless told how many.
                "--max-tasks",
                str(len(rows)),
                *(["--resume"] if args.resume else []),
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
                str(args.policy_max_tokens if args.policy_max_tokens is not None else recipe["rollout_max_tokens"]),
                *(["--policy-keep-think-history"] if args.policy_keep_think_history else []),
                "--max-turns",
                str(recipe["max_turns"]),
                "--user-sim-provider",
                args.user_sim_provider,
                "--max-workers",
                str(eff_workers),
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


def _rollout_from_episode(rec: dict[str, Any], seed: int, tiers: RewardTiers) -> dict[str, Any]:
    grade = rec.get("grade")
    error = rec.get("error")
    score_dict = rec.get("score") or {}
    reward = 0.0
    full_pass = False
    if grade is not None:
        score = EpisodeScore.from_dict(grade["episode_score"])
        reward = round(tiers.objective(score, goal_verified=grade["goal_verified"]), 4)
        full_pass = bool(grade["i_tgc"])
    elif error is None and isinstance(score_dict, dict) and "i_tgc" in score_dict:
        full_pass = bool(score_dict["i_tgc"])
        reward = 1.0 if full_pass else 0.0
        grade = {
            "tgc": float(bool(score_dict.get("tgc", full_pass))),
            "i_tgc": float(full_pass),
            "goal_verified": bool(score_dict.get("db_goal_passed", full_pass)),
            "reward": reward,
            "episode_score": score_dict,
        }
    return {
        "task_id": rec["spec"]["task_id"],
        "category": score_dict["category"],
        "attempt": seed,
        "full_pass": full_pass,
        "reward": reward,
        "messages": (rec.get("transcript") or {}).get("messages"),
        "grade": grade,
        "error": error,
    }


def read_rollouts(eval_root: Path, model: str, attempts: int, recipe: Path) -> list[dict]:
    """Every attempt's conversation, grade and reward; an attempt that errored scores 0 with no grade."""
    tiers = load_reward_tiers(recipe)
    out = []
    for seed in range(attempts):
        path = eval_root / f"seed_{seed}" / f"eval_v2_{model}" / "episodes.jsonl"
        by_tid: dict[str, dict[str, Any]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            by_tid[rec["spec"]["task_id"]] = _rollout_from_episode(rec, seed, tiers)
        out.extend(by_tid.values())
    return out


if __name__ == "__main__":
    sys.exit(main())
