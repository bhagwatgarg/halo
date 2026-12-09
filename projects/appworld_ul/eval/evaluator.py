"""Unified rollout and scoring evaluator for AppWorld-UL and synthetic benchmark suites."""

from __future__ import annotations

import json
import multiprocessing
import os
import pickle
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.providers import BudgetExceededError
from projects.appworld_ul.compiler.runtime import WorldRuntime
from projects.appworld_ul.metrics.scoring import EpisodeScore, aggregate_scores, score_episode
from projects.appworld_ul.scaffold.repl import CodeWorldBackend
from projects.appworld_ul.scaffold.runner import PolicyBackend, run_episode
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec


def episode_record(
    spec: PerturbedTaskSpec, world: CodeWorldBackend, transcript: Any, ep_score: EpisodeScore
) -> dict[str, Any]:
    """One finished episode as ``episodes.jsonl`` stores it; a compiled world adds the grade the GRPO environment
    rewards (``CompiledGrade``), whose I-TGC also checks the required order and a verified infeasibility report."""
    rec: dict[str, Any] = {"spec": spec.to_dict(), "score": ep_score.to_dict(), "transcript": transcript.to_dict()}
    if isinstance(world, WorldRuntime):
        rec["grade"] = world.grade().to_dict()
    return rec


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


def make_error_episode_score(spec: PerturbedTaskSpec) -> EpisodeScore:
    """Build a failed ``EpisodeScore`` for an episode that aborted with a runtime/API error."""
    missing = tuple(k.item_id for k in spec.knowledge_set)
    return EpisodeScore(
        task_id=spec.task_id,
        scenario_id=spec.scenario_id,
        category=spec.category,
        sub_categories=tuple(spec.sub_categories),
        tgc=False,
        i_tgc=False,
        db_goal_passed=False,
        all_required_elicited=False,
        confirmation_order_passed=False,
        infeasible_reported=False,
        has_collateral_damage=False,
        collateral_mutation_count=0,
        false_positive_ask=False,
        false_positive_refusal=False,
        num_required=len(spec.knowledge_set) + len(spec.confirmation_rules),
        num_elicited_required=0,
        num_asks=0,
        num_relevant_asks=0,
        num_irrelevant_asks=0,
        elicited_ids=(),
        missing_required_ids=missing,
    )


def read_jsonl_checkpoint(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Read JSONL checkpoint records, ignoring only a truncated trailing line from a mid-write crash."""
    if not path.is_file():
        return [], False
    raw_lines = [ln for ln in path.read_bytes().splitlines() if ln.strip()]
    records: list[dict[str, Any]] = []
    had_truncated_tail = False
    last_idx = len(raw_lines) - 1
    for idx, raw in enumerate(raw_lines):
        try:
            rec = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            if idx == last_idx:
                had_truncated_tail = True
                break
            raise
        if isinstance(rec, dict):
            records.append(rec)
    return records, had_truncated_tail


def write_jsonl_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """Atomically write JSONL records via temp file + ``os.replace`` in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with tmp_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
    os.replace(tmp_path, path)


def _load_resumed_episodes(episodes_path: Path) -> dict[str, tuple[EpisodeScore, dict[str, Any]]]:
    """Load completed non-error episodes from an existing ``episodes.jsonl`` keyed by ``task_id``."""
    loaded: dict[str, tuple[EpisodeScore, dict[str, Any]]] = {}
    records, _ = read_jsonl_checkpoint(episodes_path)
    for rec in records:
        if rec.get("error"):
            continue
        spec_d = rec.get("spec")
        score_d = rec.get("score")
        if not isinstance(spec_d, Mapping) or not isinstance(score_d, Mapping):
            continue
        tid = str(spec_d.get("task_id") or score_d.get("task_id") or "").strip()
        if not tid:
            continue
        loaded[tid] = (EpisodeScore.from_dict(score_d), rec)
    return loaded


def _run_single_episode_worker(
    idx: int,
    spec: PerturbedTaskSpec,
    world_factory: Callable[[], CodeWorldBackend],
    policy_factory: Callable[[PerturbedTaskSpec], PolicyBackend] | PolicyBackend,
    max_turns: int,
    max_consecutive_truncated_no_code: int = 3,
    episode_timeout_s: float = 600.0,
) -> dict[str, Any]:
    policy = policy_factory(spec) if callable(policy_factory) else policy_factory
    world = world_factory()
    try:
        transcript = run_episode(
            world,
            policy,
            max_turns=max_turns,
            max_consecutive_truncated_no_code=max_consecutive_truncated_no_code,
            episode_timeout_s=episode_timeout_s,
        )
        ep_score = score_episode(spec, transcript.trace, transcript.env_eval)
        rec = episode_record(spec, world, transcript, ep_score)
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
    except Exception as exc:
        err_score = make_error_episode_score(spec)
        rec = {
            "spec": spec.to_dict(),
            "score": err_score.to_dict(),
            "transcript": None,
            "error": str(exc),
        }
        return {
            "index": idx,
            "score": err_score,
            "rec": rec,
            "budget_exceeded": False,
            "budget_error": None,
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
    max_consecutive_truncated_no_code: int = 3,
    episode_timeout_s: float = 600.0,
    resume: bool = False,
) -> dict[str, Any]:
    """Run multi-turn episodes on all tasks, streaming episodes to disk and handling per-episode failures gracefully."""
    scores: list[EpisodeScore] = []
    episode_records: list[dict[str, Any]] = []
    budget_exceeded = False
    budget_error: str | None = None
    merged_budget: dict[str, Any] | None = None
    merged_gate: dict[str, Any] | None = None

    out_path = Path(output_dir) if output_dir is not None else None
    episodes_path = (out_path / "episodes.jsonl") if out_path is not None else None
    resumed_by_tid: dict[str, tuple[EpisodeScore, dict[str, Any]]] = (
        _load_resumed_episodes(episodes_path) if (resume and episodes_path is not None) else {}
    )

    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
    if resume and resumed_by_tid and episodes_path is not None:
        # Sanitize before opening in append mode so a truncated trailing line cannot corrupt new writes.
        write_jsonl_atomic(episodes_path, [rec for _, rec in resumed_by_tid.values()])
    ep_mode = "a" if (resume and resumed_by_tid) else "w"

    def _spec_from_payload(payload: Any) -> PerturbedTaskSpec | None:
        s = getattr(payload, "spec", None)
        return s if isinstance(s, PerturbedTaskSpec) else None

    if max_workers <= 1 and worker_fn is None:
        ep_file = episodes_path.open(ep_mode, encoding="utf-8") if episodes_path is not None else None
        try:
            for spec, world_factory in items:
                if spec.task_id in resumed_by_tid:
                    r_score, r_rec = resumed_by_tid[spec.task_id]
                    scores.append(r_score)
                    episode_records.append(r_rec)
                    continue
                policy = policy_factory(spec) if callable(policy_factory) else policy_factory
                world = world_factory()
                try:
                    transcript = run_episode(
                        world,
                        policy,
                        max_turns=max_turns,
                        max_consecutive_truncated_no_code=max_consecutive_truncated_no_code,
                        episode_timeout_s=episode_timeout_s,
                    )
                    ep_score = score_episode(spec, transcript.trace, transcript.env_eval)
                    rec = episode_record(spec, world, transcript, ep_score)
                    scores.append(ep_score)
                    episode_records.append(rec)
                    if ep_file is not None:
                        ep_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ep_file.flush()
                except BudgetExceededError as exc:
                    budget_exceeded = True
                    budget_error = str(exc)
                    break
                except Exception as exc:
                    err_score = make_error_episode_score(spec)
                    rec = {
                        "spec": spec.to_dict(),
                        "score": err_score.to_dict(),
                        "transcript": None,
                        "error": str(exc),
                    }
                    scores.append(err_score)
                    episode_records.append(rec)
                    if ep_file is not None:
                        ep_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ep_file.flush()
                finally:
                    world.close()
        finally:
            if ep_file is not None:
                ep_file.close()
    else:
        results_by_idx: dict[int, dict[str, Any]] = {}
        eff_workers = max(1, int(max_workers))
        ep_file = episodes_path.open(ep_mode, encoding="utf-8") if episodes_path is not None else None

        def _record_result(res: dict[str, Any], *, flush_new: bool = True) -> None:
            results_by_idx[int(res["index"])] = res
            if flush_new and ep_file is not None and res.get("rec") is not None:
                ep_file.write(json.dumps(res["rec"], ensure_ascii=False) + "\n")
                ep_file.flush()

        def _error_result(idx: int, spec: PerturbedTaskSpec | None, exc: Exception) -> dict[str, Any]:
            if spec is None:
                return {
                    "index": idx,
                    "score": None,
                    "rec": None,
                    "budget_exceeded": False,
                    "budget_error": None,
                    "budget_summary": None,
                    "usersim_stage2_gate": None,
                }
            err_score = make_error_episode_score(spec)
            return {
                "index": idx,
                "score": err_score,
                "rec": {
                    "spec": spec.to_dict(),
                    "score": err_score.to_dict(),
                    "transcript": None,
                    "error": str(exc),
                },
                "budget_exceeded": False,
                "budget_error": None,
                "budget_summary": None,
                "usersim_stage2_gate": None,
            }

        try:
            if worker_fn is not None and worker_payloads is not None:
                pending_payloads: list[tuple[int, Any]] = []
                for idx, payload in enumerate(worker_payloads):
                    spec = _spec_from_payload(payload)
                    if spec is not None and spec.task_id in resumed_by_tid:
                        r_score, r_rec = resumed_by_tid[spec.task_id]
                        _record_result({"index": idx, "score": r_score, "rec": r_rec}, flush_new=False)
                    else:
                        pending_payloads.append((idx, payload))

                if eff_workers <= 1:
                    for idx, payload in pending_payloads:
                        try:
                            res = worker_fn(idx, payload)
                        except Exception as exc:
                            res = _error_result(idx, _spec_from_payload(payload), exc)
                        _record_result(res)
                        if res.get("budget_exceeded"):
                            budget_exceeded = True
                            budget_error = res.get("budget_error")
                            break
                elif pending_payloads:
                    ctx = multiprocessing.get_context("spawn")
                    with ProcessPoolExecutor(max_workers=eff_workers, mp_context=ctx) as pool:
                        futs = {
                            pool.submit(worker_fn, idx, payload): (idx, _spec_from_payload(payload))
                            for idx, payload in pending_payloads
                        }
                        for fut in as_completed(futs):
                            idx, spec = futs[fut]
                            try:
                                res = fut.result()
                            except Exception as exc:
                                res = _error_result(idx, spec, exc)
                            _record_result(res)
                            if res.get("budget_exceeded") and not budget_exceeded:
                                budget_exceeded = True
                                budget_error = res.get("budget_error")
                                for pending in futs:
                                    pending.cancel()
            else:
                pending_items: list[tuple[int, PerturbedTaskSpec, Callable[[], CodeWorldBackend]]] = []
                for idx, (spec, wf) in enumerate(items):
                    if spec.task_id in resumed_by_tid:
                        r_score, r_rec = resumed_by_tid[spec.task_id]
                        _record_result({"index": idx, "score": r_score, "rec": r_rec}, flush_new=False)
                    else:
                        pending_items.append((idx, spec, wf))

                if pending_items:
                    use_process = _can_pickle_items(items, policy_factory)
                    pool_cm = (
                        ProcessPoolExecutor(max_workers=eff_workers, mp_context=multiprocessing.get_context("spawn"))
                        if use_process
                        else ThreadPoolExecutor(max_workers=eff_workers)
                    )
                    with pool_cm as pool:
                        futs = {
                            pool.submit(
                                _run_single_episode_worker,
                                idx,
                                spec,
                                wf,
                                policy_factory,
                                max_turns,
                                max_consecutive_truncated_no_code,
                                episode_timeout_s,
                            ): (idx, spec)
                            for idx, spec, wf in pending_items
                        }
                        for fut in as_completed(futs):
                            idx, spec = futs[fut]
                            try:
                                res = fut.result()
                            except Exception as exc:
                                res = _error_result(idx, spec, exc)
                            _record_result(res)
                            if res.get("budget_exceeded") and not budget_exceeded:
                                budget_exceeded = True
                                budget_error = res.get("budget_error")
                                for pending in futs:
                                    pending.cancel()
        finally:
            if ep_file is not None:
                ep_file.close()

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

    metrics_dict = aggregate_scores(scores).to_dict()
    metrics_dict["errored_episodes"] = sum(1 for r in episode_records if r.get("error"))
    metrics_dict["truncated_loop_aborts"] = sum(
        1
        for r in episode_records
        if isinstance(r.get("transcript"), Mapping) and bool(r["transcript"].get("truncated_loop_abort", False))
    )
    report: dict[str, Any] = {
        "metrics": metrics_dict,
        "episodes": [r["score"] for r in episode_records],
        "budget_exceeded": budget_exceeded,
        **({"budget_error": budget_error} if budget_error else {}),
        **({"budget": merged_budget} if merged_budget is not None else {}),
        **({"usersim_stage2_gate": merged_gate} if merged_gate is not None else {}),
    }

    if out_path is not None:
        assert episodes_path is not None
        write_jsonl_atomic(episodes_path, episode_records)
        (out_path / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report
