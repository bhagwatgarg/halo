"""Unified rollout and scoring evaluator for AppWorld-UL and synthetic benchmark suites."""

from __future__ import annotations

import json
import multiprocessing
import pickle
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.providers import BudgetExceededError
from projects.appworld_ul.metrics.scoring import EpisodeScore, aggregate_scores, score_episode
from projects.appworld_ul.scaffold.repl import CodeWorldBackend
from projects.appworld_ul.scaffold.runner import PolicyBackend, run_episode
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec


def _merge_budget_summaries(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Deterministically sum per-worker CallBudgetTracker summaries into one aggregate summary."""
    valid = [s for s in summaries if isinstance(s, Mapping)]
    if not valid:
        return None
    calls = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    estimated_cost_usd = 0.0
    by_stage: dict[str, dict[str, Any]] = {}
    by_model: dict[str, dict[str, Any]] = {}
    caps = dict(valid[0].get("caps") or {})

    for s in valid:
        calls += int(s.get("calls", 0))
        prompt_tokens += int(s.get("prompt_tokens", 0))
        cached_tokens += int(s.get("cached_tokens", 0))
        completion_tokens += int(s.get("completion_tokens", 0))
        reasoning_tokens += int(s.get("reasoning_tokens", 0))
        estimated_cost_usd += float(s.get("estimated_cost_usd", 0.0))

        for bucket_name, target in (("by_stage", by_stage), ("by_model", by_model)):
            src = s.get(bucket_name)
            if not isinstance(src, Mapping):
                continue
            for key, vals in src.items():
                if not isinstance(vals, Mapping):
                    continue
                dst = target.setdefault(
                    str(key),
                    {
                        "calls": 0,
                        "prompt_tokens": 0,
                        "cached_tokens": 0,
                        "uncached_prompt_tokens": 0,
                        "completion_tokens": 0,
                        "reasoning_tokens": 0,
                        "total_tokens": 0,
                        "estimated_cost_usd": 0.0,
                    },
                )
                dst["calls"] += int(vals.get("calls", 0))
                dst["prompt_tokens"] += int(vals.get("prompt_tokens", 0))
                dst["cached_tokens"] += int(vals.get("cached_tokens", 0))
                dst["uncached_prompt_tokens"] += int(vals.get("uncached_prompt_tokens", 0))
                dst["completion_tokens"] += int(vals.get("completion_tokens", 0))
                dst["reasoning_tokens"] += int(vals.get("reasoning_tokens", 0))
                dst["total_tokens"] += int(vals.get("total_tokens", 0))
                dst["estimated_cost_usd"] += float(vals.get("estimated_cost_usd", 0.0))

    uncached_total = max(0, prompt_tokens - cached_tokens)
    hit_rate = round(cached_tokens / prompt_tokens, 4) if prompt_tokens > 0 else 0.0
    return {
        "calls": calls,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "uncached_prompt_tokens": uncached_total,
        "cache_hit_rate": hit_rate,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "estimated_cost_usd": round(estimated_cost_usd, 6),
        "caps": caps,
        "by_stage": by_stage,
        "by_model": by_model,
    }


def _merge_usersim_gates(gates: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    valid = [g for g in gates if isinstance(g, Mapping)]
    if not valid:
        return None
    return {
        "enabled": any(bool(g.get("enabled", False)) for g in valid),
        "checked": sum(int(g.get("checked", 0)) for g in valid),
        "retries": sum(int(g.get("retries", 0)) for g in valid),
    }


def _run_single_episode_worker(
    idx: int,
    spec: PerturbedTaskSpec,
    world_factory: Callable[[], CodeWorldBackend],
    policy_factory: Callable[[PerturbedTaskSpec], PolicyBackend] | PolicyBackend,
    max_turns: int,
) -> dict[str, Any]:
    policy = policy_factory(spec) if callable(policy_factory) else policy_factory
    world = world_factory()
    try:
        transcript = run_episode(world, policy, max_turns=max_turns)
        ep_score = score_episode(spec, transcript.trace, transcript.env_eval)
        rec = {
            "spec": spec.to_dict(),
            "score": ep_score.to_dict(),
            "transcript": transcript.to_dict(),
        }
        return {
            "index": idx,
            "score": ep_score,
            "rec": rec,
            "budget_exceeded": False,
            "budget_error": None,
            "budget_summary": None,
            "usersim_stage2_gate": None,
        }
    except BudgetExceededError as exc:
        return {
            "index": idx,
            "score": None,
            "rec": None,
            "budget_exceeded": True,
            "budget_error": str(exc),
            "budget_summary": None,
            "usersim_stage2_gate": None,
        }
    finally:
        world.close()


def _can_pickle_items(
    items: Sequence[tuple[PerturbedTaskSpec, Callable[[], CodeWorldBackend]]],
    policy_factory: Callable[[PerturbedTaskSpec], PolicyBackend] | PolicyBackend,
) -> bool:
    if not items:
        return False
    try:
        pickle.dumps(policy_factory)
        for spec, world_factory in items:
            pickle.dumps(spec)
            pickle.dumps(world_factory)
    except Exception:
        return False
    return True


def evaluate_suite(
    items: Sequence[tuple[PerturbedTaskSpec, Callable[[], CodeWorldBackend]]],
    policy_factory: Callable[[PerturbedTaskSpec], PolicyBackend] | PolicyBackend,
    *,
    max_turns: int = 20,
    output_dir: Path | str | None = None,
    max_workers: int = 1,
    worker_fn: Callable[[int, Any], dict[str, Any]] | None = None,
    worker_payloads: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Run multi-turn episodes on all tasks, streaming episodes to disk and handling BudgetExceededError gracefully.

    When ``max_workers <= 1`` (and no explicit ``worker_fn``/``worker_payloads`` are supplied), executes sequentially
    with identical behavior to the single-process loop. When ``max_workers > 1``, executes episodes in parallel using
    ``ProcessPoolExecutor`` (with a ``ThreadPoolExecutor`` fallback only for non-picklable mock callables in unit tests)
    and aggregates ``episodes.jsonl``, ``eval_report.json``, and per-worker budget telemetry deterministically in
    original manifest order.
    """
    scores: list[EpisodeScore] = []
    episode_records: list[dict[str, Any]] = []
    budget_exceeded = False
    budget_error: str | None = None
    merged_budget: dict[str, Any] | None = None
    merged_gate: dict[str, Any] | None = None

    out_path = Path(output_dir) if output_dir is not None else None

    if max_workers <= 1 and worker_fn is None:
        ep_file = None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)
            ep_file = (out_path / "episodes.jsonl").open("w", encoding="utf-8")

        try:
            for spec, world_factory in items:
                policy = policy_factory(spec) if callable(policy_factory) else policy_factory
                world = world_factory()
                try:
                    transcript = run_episode(world, policy, max_turns=max_turns)
                    ep_score = score_episode(spec, transcript.trace, transcript.env_eval)
                    scores.append(ep_score)
                    rec = {
                        "spec": spec.to_dict(),
                        "score": ep_score.to_dict(),
                        "transcript": transcript.to_dict(),
                    }
                    episode_records.append(rec)
                    if ep_file is not None:
                        ep_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ep_file.flush()
                except BudgetExceededError as exc:
                    budget_exceeded = True
                    budget_error = str(exc)
                    break
                finally:
                    world.close()
        finally:
            if ep_file is not None:
                ep_file.close()
    else:
        results_by_idx: dict[int, dict[str, Any]] = {}
        eff_workers = max(1, int(max_workers))
        if worker_fn is not None and worker_payloads is not None:
            if eff_workers <= 1:
                for idx, payload in enumerate(worker_payloads):
                    res = worker_fn(idx, payload)
                    results_by_idx[idx] = res
                    if res.get("budget_exceeded"):
                        budget_exceeded = True
                        budget_error = res.get("budget_error")
                        break
            else:
                ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=eff_workers, mp_context=ctx) as pool:
                    futs = {pool.submit(worker_fn, idx, payload): idx for idx, payload in enumerate(worker_payloads)}
                    for fut in as_completed(futs):
                        res = fut.result()
                        results_by_idx[int(res["index"])] = res
                        if res.get("budget_exceeded") and not budget_exceeded:
                            budget_exceeded = True
                            budget_error = res.get("budget_error")
                            for pending in futs:
                                pending.cancel()
        elif _can_pickle_items(items, policy_factory):
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=eff_workers, mp_context=ctx) as pool:
                futs = {
                    pool.submit(_run_single_episode_worker, idx, spec, wf, policy_factory, max_turns): idx
                    for idx, (spec, wf) in enumerate(items)
                }
                for fut in as_completed(futs):
                    res = fut.result()
                    results_by_idx[int(res["index"])] = res
                    if res.get("budget_exceeded") and not budget_exceeded:
                        budget_exceeded = True
                        budget_error = res.get("budget_error")
                        for pending in futs:
                            pending.cancel()
        else:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                futs = {
                    pool.submit(_run_single_episode_worker, idx, spec, wf, policy_factory, max_turns): idx
                    for idx, (spec, wf) in enumerate(items)
                }
                for fut in as_completed(futs):
                    res = fut.result()
                    results_by_idx[int(res["index"])] = res
                    if res.get("budget_exceeded") and not budget_exceeded:
                        budget_exceeded = True
                        budget_error = res.get("budget_error")
                        for pending in futs:
                            pending.cancel()

        worker_budgets: list[Mapping[str, Any]] = []
        worker_gates: list[Mapping[str, Any]] = []
        for idx in sorted(results_by_idx):
            res = results_by_idx[idx]
            if res.get("budget_summary") is not None:
                worker_budgets.append(res["budget_summary"])
            if res.get("usersim_stage2_gate") is not None:
                worker_gates.append(res["usersim_stage2_gate"])
            if res.get("score") is not None and res.get("rec") is not None:
                scores.append(res["score"])
                episode_records.append(res["rec"])

        merged_budget = _merge_budget_summaries(worker_budgets)
        merged_gate = _merge_usersim_gates(worker_gates)

        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)
            with (out_path / "episodes.jsonl").open("w", encoding="utf-8") as ep_file:
                for rec in episode_records:
                    ep_file.write(json.dumps(rec, ensure_ascii=False) + "\n")

    metrics = aggregate_scores(scores)
    report: dict[str, Any] = {
        "metrics": metrics.to_dict(),
        "episodes": [r["score"] for r in episode_records],
        "budget_exceeded": budget_exceeded,
        **({"budget_error": budget_error} if budget_error else {}),
        **({"budget": merged_budget} if merged_budget is not None else {}),
        **({"usersim_stage2_gate": merged_gate} if merged_gate is not None else {}),
    }

    if out_path is not None:
        (out_path / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report
