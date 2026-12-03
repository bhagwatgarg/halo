#!/usr/bin/env python
"""Phase 2 scheduled dataset generator with t=2 distribution control, UserSim checks, and Arrow/Halo verification."""

import argparse
import concurrent.futures
import contextlib
import json
import os
import random
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.appworld_ul.runtime import load_held_out_task_ids, resolve_appworld_data_root  # noqa: E402
from projects.appworld_ul.compiler.decision_validator import OpenRouterDecisionValidator  # noqa: E402
from projects.appworld_ul.compiler.distribution import (  # noqa: E402
    Phase2DistributionScheduler,
    build_realized_distribution_summary,
    compute_pairwise_coverage_report,
    compute_realized_distribution,
    verify_compiled_zero_appworld_overlap,
)
from projects.appworld_ul.compiler.firecrawl_grounding import (  # noqa: E402
    DEFAULT_BLUEPRINTS_PATH,
    blueprint_to_domain_grounding,
)
from projects.appworld_ul.compiler.linter import lint_compiled_task  # noqa: E402
from projects.appworld_ul.compiler.llm_codegen import (  # noqa: E402
    PipelineFunnelMetrics,
    _finalize_with_prose_and_lint,
    generate_task_plan_ir,
    generate_world_ir,
)
from projects.appworld_ul.compiler.perturbations import (  # noqa: E402
    PerturbationConflictError,
    apply_perturbations,
    build_counterfactual_twins,
)
from projects.appworld_ul.compiler.pool import CompiledAppPool  # noqa: E402
from projects.appworld_ul.compiler.proof_gate import run_proof_gate  # noqa: E402
from projects.appworld_ul.compiler.prose import LLMClient, OpenAICompatibleLLM, hydrate_db_prose_6b  # noqa: E402
from projects.appworld_ul.compiler.providers import (  # noqa: E402
    BudgetExceededError,
    CallBudgetTracker,
    resolve_provider_config,
)
from projects.appworld_ul.compiler.row_expander import expand_world_rows  # noqa: E402
from projects.appworld_ul.compiler.runtime import (  # noqa: E402
    compiled_spec_to_perturbed_task_spec,
    export_arrow_jsonl,
    load_arrow_jsonl,
)
from projects.appworld_ul.compiler.schema import CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.compiler.workflows import WorkflowCompileError, compile_task_plan  # noqa: E402
from projects.appworld_ul.halo_env import AppWorldULSyntheticEnvironment  # noqa: E402
from projects.appworld_ul.scripts._cli_common import (  # noqa: E402
    add_provider_and_budget_args,
    load_budget_ledger,
    make_tracker_from_ledger,
)
from projects.appworld_ul.user_sim.simulator import OpenAICompatibleUserBackend  # noqa: E402

DEFAULT_PHASE2_DIR = Path(__file__).resolve().parents[1] / ".cache" / "phase2_bughunt"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 scheduled AppWorld-UL v2 generation, live UserSim checks, and Halo/Arrow verification."
    )
    parser.add_argument("--wave", default="batch1", help="Batch/wave output subdirectory label.")
    parser.add_argument("--num-worlds", type=int, default=4, help="Number of worlds to generate.")
    parser.add_argument("--tasks-per-world", type=int, default=5, help="Task slots per world.")
    parser.add_argument(
        "--world-workers",
        type=int,
        default=6,
        help="Maximum concurrent worlds executed in parallel.",
    )
    parser.add_argument(
        "--slot-workers",
        type=int,
        default=4,
        help="Maximum concurrent task slots executed per world.",
    )
    parser.add_argument(
        "--max-inflight-llm",
        type=int,
        default=16,
        help="Global cap on concurrent in-flight HTTP/LLM requests.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a wave by loading completed world_*_checkpoint.json files and skipping completed worlds.",
    )
    parser.add_argument(
        "--synthetic-ratio", type=float, default=0.80, help="Target fraction of purely synthetic worlds."
    )
    parser.add_argument(
        "--domain-split",
        choices=("train", "heldout"),
        default="train",
        help="Synthetic domain split to sample worlds from.",
    )
    parser.add_argument(
        "--distractor-range",
        default="3:6",
        help="Range min:max of borrowed pool distractor apps to mount per world.",
    )
    parser.add_argument(
        "--pool-seed-dir",
        type=Path,
        default=None,
        help="Optional cached world directory used to pre-seed the distractor app pool.",
    )
    parser.add_argument(
        "--target-rows-range",
        default="10:25",
        help="Range min:max of deterministic background rows per table (0:0 disables expansion).",
    )
    parser.add_argument("--model", default=None, help="Override LLM model.")
    parser.add_argument(
        "--secondary-model",
        default=None,
        help="Optional secondary model ID from provider config for multi-model world blending.",
    )
    parser.add_argument(
        "--secondary-model-ratio",
        type=float,
        default=0.0,
        help="Fraction of worlds generated with the secondary model (0.0 to 1.0).",
    )
    parser.add_argument(
        "--secondary-provider",
        default=None,
        help="Optional secondary provider name from provider config (defaults to primary provider).",
    )
    parser.add_argument(
        "--blueprints",
        type=Path,
        default=DEFAULT_BLUEPRINTS_PATH,
        help="Cached Firecrawl blueprints JSON (0 credits).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PHASE2_DIR, help="Gitignored output root.")
    parser.add_argument("--export-jsonl", type=Path, default=None, help="Optional Arrow-safe flat JSONL export path.")
    parser.add_argument("--appworld-data-root", type=Path, default=None, help="Optional AppWorld data root.")
    parser.add_argument(
        "--check-appworld-dev-overlap", action="store_true", help="Verify 0 8-gram overlap with AppWorld dev."
    )
    parser.add_argument(
        "--verify-halo-env", action="store_true", help="Run dry episodes through AppWorldULSyntheticEnvironment."
    )
    parser.add_argument(
        "--usersim-reserve-calls",
        type=int,
        default=15,
        help="Minimum calls reserved at the end of a wave for live UserSim sanity checks.",
    )
    parser.add_argument("--max-attempts", type=int, default=3, help="Max repair attempts per WorldIR / TaskPlanIR.")
    parser.add_argument("--seed", type=int, default=2025, help="Deterministic RNG seed.")
    parser.add_argument("--split", default="train_phase2", help="Split tag written into generated tasks.")
    parser.add_argument(
        "--enable-decision-validator",
        action="store_true",
        help="Validate Turn-1 prompts semantically via OpenRouter Decision Model (config-driven in providers.yaml).",
    )
    parser.add_argument(
        "--decision-min-confidence",
        type=float,
        default=None,
        help="Optional override for decision_min_confidence from providers.yaml.",
    )
    add_provider_and_budget_args(
        parser,
        default_max_calls=350,
        default_max_total_tokens=1_500_000,
        default_max_cost_usd=1.50,
    )
    return parser.parse_args(argv)


def _parse_int_range(raw: str, *, flag: str) -> tuple[int, int]:
    """Parse ``min:max`` or single integer ``n`` CLI range strings cleanly."""
    text = str(raw).strip()
    if not text:
        raise ValueError(f"{flag} must not be empty.")
    parts = text.split(":")
    try:
        if len(parts) == 1:
            val = int(parts[0])
            lo, hi = val, val
        elif len(parts) == 2:
            lo, hi = int(parts[0]), int(parts[1])
        else:
            raise ValueError("expected min:max")
    except ValueError as exc:
        raise ValueError(f"{flag} must be formatted as min:max (got {raw!r}).") from exc
    if lo < 0 or hi < lo:
        raise ValueError(f"{flag} requires 0 <= min <= max (got {raw!r}).")
    return lo, hi


def _assign_world_models(num_worlds: int, *, secondary_ratio: float, has_secondary: bool) -> list[bool]:
    """Return per-world boolean flags selecting primary (False) vs secondary (True) generator models."""
    if num_worlds <= 0:
        return []
    if secondary_ratio < 0.0 or secondary_ratio > 1.0:
        raise ValueError(f"--secondary-model-ratio must be in [0.0, 1.0], got {secondary_ratio}.")
    if not has_secondary or secondary_ratio == 0.0:
        return [False] * num_worlds
    if secondary_ratio == 1.0:
        return [True] * num_worlds
    n_sec = max(1, min(num_worlds, round(num_worlds * secondary_ratio)))
    chosen: set[int] = set()
    for k in range(n_sec):
        pos = min(num_worlds - 1, max(0, int((k + 0.5) * num_worlds / n_sec)))
        if pos in chosen:
            for offset in range(1, num_worlds):
                if pos + offset < num_worlds and (pos + offset) not in chosen:
                    pos = pos + offset
                    break
                if pos - offset >= 0 and (pos - offset) not in chosen:
                    pos = pos - offset
                    break
        chosen.add(pos)
    return [idx in chosen for idx in range(num_worlds)]


def _atomic_write_json(path: Path, payload: Any, *, indent: int = 2, trailing_newline: bool = False) -> None:
    """Atomically write JSON to ``path`` using a per-thread temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    text = json.dumps(payload, indent=indent, ensure_ascii=False)
    if trailing_newline:
        text += "\n"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def _task_record_from_spec(
    t: CompiledTaskSpec,
    *,
    source_mode: str,
    generator_model: str,
    generator_provider: str,
    world_index: int,
    slot_index: int,
    variant_index: int = 0,
) -> dict[str, Any]:
    """Build the persisted per-task JSON record from a compiled task spec."""
    lint = lint_compiled_task(t, rerun_oracle=False)
    tbl_row_counts = [len(tbl.seed_rows) for app in t.world_ir.apps for tbl in app.tables]
    return {
        "task": t.model_dump(),
        "lint_ok": lint.ok,
        "proof_ok": True,
        "source_mode": source_mode,
        "generator_model": generator_model,
        "generator_provider": generator_provider,
        "world_index": world_index,
        "slot_index": slot_index,
        "variant_index": variant_index,
        "complexity_tier": t.task_plan_ir.complexity_tier,
        "voice_style": t.coarse_prompt.style_persona,
        "total_apps": len(t.world_ir.apps),
        "distractor_count": len(t.borrowed_distractors),
        "min_table_rows": min(tbl_row_counts) if tbl_row_counts else 0,
        "max_table_rows": max(tbl_row_counts) if tbl_row_counts else 0,
    }


def _log_progress(print_lock: Any, message: str) -> None:
    with print_lock:
        sys.stdout.write(f"{message}\n")
        sys.stdout.flush()


def _load_ledger(path: Path, reset: bool) -> dict[str, Any]:
    return load_budget_ledger(path, reset=reset, extra_defaults={"waves": dict})


def _persist_budget_ledger(
    *,
    ledger_path: Path,
    ledger: dict[str, Any],
    ledger_lock: Any,
    budget: CallBudgetTracker,
    wave: str,
    cum_start: dict[str, Any],
    compiled_task_count: int,
) -> None:
    """Atomically flush cumulative + wave budget usage to ``budget_ledger.json``."""
    with ledger_lock:
        wave_calls = budget.calls - int(cum_start["calls"])
        wave_prompt = budget.prompt_tokens - int(cum_start["prompt_tokens"])
        wave_comp = budget.completion_tokens - int(cum_start["completion_tokens"])
        wave_cost = budget.estimated_cost_usd - float(cum_start["estimated_cost_usd"])
        ledger["cumulative"] = {
            "calls": budget.calls,
            "prompt_tokens": budget.prompt_tokens,
            "completion_tokens": budget.completion_tokens,
            "total_tokens": budget.total_tokens,
            "estimated_cost_usd": round(budget.estimated_cost_usd, 6),
        }
        ledger["waves"][wave] = {
            "compiled_task_count": compiled_task_count,
            "usage_this_wave": {
                "calls": wave_calls,
                "prompt_tokens": wave_prompt,
                "completion_tokens": wave_comp,
                "total_tokens": wave_prompt + wave_comp,
                "estimated_cost_usd": round(wave_cost, 6),
            },
            "cumulative_usage": budget.summary(),
        }
        _atomic_write_json(ledger_path, ledger)


def _load_existing_wave_records(out_dir: Path, *, exclude_wave: str) -> list[dict[str, Any]]:
    prior: list[dict[str, Any]] = []
    if not out_dir.exists():
        return prior
    for wave_dir in sorted(p for p in out_dir.iterdir() if p.is_dir() and p.name != exclude_wave):
        for tp in sorted(wave_dir.glob("task_*.json")):
            prior.append(json.loads(tp.read_text(encoding="utf-8")))
    return prior


def _load_completed_world_checkpoints(
    wave_dir: Path,
    *,
    pool: CompiledAppPool,
) -> tuple[set[int], list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """Restore completed worlds from ``world_*_checkpoint.json`` and register their native apps in ``pool``."""
    completed_worlds: set[int] = set()
    restored_entries: list[dict[str, Any]] = []
    restored_records_by_world: dict[int, list[dict[str, Any]]] = {}

    for ckpt_path in sorted(wave_dir.glob("world_*_checkpoint.json")):
        try:
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if not isinstance(ckpt, dict) or ckpt.get("completed") is not True:
            continue
        world_idx = ckpt.get("world_index")
        if not isinstance(world_idx, int):
            continue

        task_files = ckpt.get("task_files") or []
        if not isinstance(task_files, list):
            continue

        world_entries: list[dict[str, Any]] = []
        world_records: list[dict[str, Any]] = []
        valid_world = True
        registered_pool = False

        for fallback_idx, fname in enumerate(task_files):
            tpath = wave_dir / str(fname)
            if not tpath.is_file():
                valid_world = False
                break
            try:
                rec = json.loads(tpath.read_text(encoding="utf-8"))
                spec = CompiledTaskSpec.model_validate(rec["task"])
            except Exception:
                valid_world = False
                break

            if not registered_pool:
                borrowed_set = set(spec.borrowed_distractors)
                native_apps = [a for a in spec.world_ir.apps if a.name not in borrowed_set]
                if native_apps:
                    pool.register_world(spec.world_ir.model_copy(update={"apps": native_apps}))
                registered_pool = True

            slot_idx = int(rec.get("slot_index", fallback_idx))
            var_idx = int(rec.get("variant_index", 0))
            world_entries.append(
                {
                    "task": spec,
                    "record": rec,
                    "source_mode": str(rec.get("source_mode") or "synthetic"),
                    "generator_model": str(rec.get("generator_model") or ckpt.get("world_model") or ""),
                    "generator_provider": str(rec.get("generator_provider") or ""),
                    "world_idx": world_idx,
                    "slot_idx": slot_idx,
                    "var_idx": var_idx,
                    "task_file": str(fname),
                }
            )
            world_records.append(rec)

        if valid_world:
            completed_worlds.add(world_idx)
            restored_entries.extend(world_entries)
            restored_records_by_world[world_idx] = world_records

    return completed_worlds, restored_entries, restored_records_by_world


def _compile_slot_candidates(
    *,
    llm: LLMClient,
    prose_llm: LLMClient,
    mounted_world: Any,
    pre_6b: Any,
    post_6b: Any,
    borrowed: tuple[str, ...],
    slot: Any,
    task_seed: int,
    split: str,
    max_attempts: int,
    funnel: PipelineFunnelMetrics,
    prompt_cache: dict[tuple[Any, ...], str],
    prompt_cache_lock: Any | None = None,
    decision_validator: Any | None = None,
) -> list[CompiledTaskSpec]:
    out: list[CompiledTaskSpec] = []
    if slot.is_twin_pair:
        plan = generate_task_plan_ir(
            llm,
            post_6b,
            archetype=slot.archetype,
            ul_slots=("C1_conditional_trigger_positive",),
            complexity_tier=slot.complexity_tier,
            seed=task_seed,
            validate_proof_gate=True,
            max_attempts=max_attempts,
            funnel=funnel,
        )
        base = compile_task_plan(mounted_world, plan)
        c1_raw, c0_raw = build_counterfactual_twins(
            base,
            seed=task_seed,
            split=split,
            borrowed_distractors=borrowed,
            doc_shuffle_seed=task_seed + 11,
        )
        for twin_cand in (c1_raw, c0_raw):
            gate = run_proof_gate(twin_cand)
            if not gate.passed:
                detail = "; ".join(gate.failures)
                funnel.record_failure("PROOF_GATE_TWIN", detail, context=twin_cand.task_id)
                raise RuntimeError(f"Proof gate failed on twin {twin_cand.task_id}: {gate.failures}")
        out.append(
            _finalize_with_prose_and_lint(
                c1_raw,
                active_prose_llm=prose_llm,
                pre_6b=pre_6b,
                post_6b=post_6b,
                funnel=funnel,
                prompt_cache=prompt_cache,
                prompt_cache_lock=prompt_cache_lock,
                decision_validator=decision_validator,
            )
        )
        shared_prompt = out[-1].prompt
        out.append(
            _finalize_with_prose_and_lint(
                c0_raw,
                active_prose_llm=prose_llm,
                pre_6b=pre_6b,
                post_6b=post_6b,
                funnel=funnel,
                shared_prompt=shared_prompt,
                prompt_cache=prompt_cache,
                prompt_cache_lock=prompt_cache_lock,
                decision_validator=decision_validator,
            )
        )
    else:
        plan = generate_task_plan_ir(
            llm,
            post_6b,
            archetype=slot.archetype,
            ul_slots=slot.ops,
            complexity_tier=slot.complexity_tier,
            seed=task_seed,
            validate_proof_gate=True,
            max_attempts=max_attempts,
            funnel=funnel,
        )
        base = compile_task_plan(mounted_world, plan)
        cand = apply_perturbations(
            base,
            slot.ops,
            seed=task_seed,
            split=split,
            borrowed_distractors=borrowed,
            doc_shuffle_seed=task_seed + 11,
        )
        gate = run_proof_gate(cand)
        if not gate.passed:
            detail = "; ".join(gate.failures)
            funnel.record_failure("PROOF_GATE", detail, context=cand.task_id)
            raise RuntimeError(f"Proof gate failed on {cand.task_id}: {gate.failures}")
        out.append(
            _finalize_with_prose_and_lint(
                cand,
                active_prose_llm=prose_llm,
                pre_6b=pre_6b,
                post_6b=post_6b,
                funnel=funnel,
                prompt_cache=prompt_cache,
                prompt_cache_lock=prompt_cache_lock,
                decision_validator=decision_validator,
            )
        )

    for v_idx, v_ops in enumerate(slot.extra_variants):
        var_seed = task_seed + 31 * (v_idx + 1)
        var_cand = apply_perturbations(
            base,
            tuple(v_ops),
            seed=var_seed,
            split=split,
            borrowed_distractors=borrowed,
            doc_shuffle_seed=var_seed + 11,
        )
        v_gate = run_proof_gate(var_cand)
        if not v_gate.passed:
            detail = "; ".join(v_gate.failures)
            funnel.record_failure("PROOF_GATE_VARIANT", detail, context=var_cand.task_id)
            raise RuntimeError(f"Proof gate failed on variant {var_cand.task_id}: {v_gate.failures}")
        out.append(
            _finalize_with_prose_and_lint(
                var_cand,
                active_prose_llm=prose_llm,
                pre_6b=pre_6b,
                post_6b=post_6b,
                funnel=funnel,
                prompt_cache=prompt_cache,
                prompt_cache_lock=prompt_cache_lock,
                decision_validator=decision_validator,
            )
        )
    return out


def _run_phase2_usersim_checks(
    tasks: list[CompiledTaskSpec],
    user_backend: Any,
    funnel: PipelineFunnelMetrics,
) -> list[dict[str, Any]]:
    def _find_task(op: str, *, multi_op: bool = False) -> CompiledTaskSpec | None:
        return next(
            (t for t in tasks if op in t.perturbation.ops and (not multi_op or len(t.perturbation.ops) >= 2)),
            None,
        )

    stop_event = threading.Event()
    checks: list[tuple[int, Callable[[], dict[str, Any] | None]]] = []

    # 1. C1 evidence rejection + valid approval
    c1_t = _find_task("C1_conditional_trigger_positive")
    if c1_t is not None:

        def _check_c1(task: CompiledTaskSpec = c1_t) -> dict[str, Any] | None:
            if stop_event.is_set():
                return None
            ps = compiled_spec_to_perturbed_task_spec(task)
            rule = ps.confirmation_rules[0]
            funnel.inc("usersim_checks_attempted")
            try:
                r_miss = user_backend.respond("Should I go ahead and execute this now?", ps, frozenset())
                r_hit = user_backend.respond(
                    f"Please confirm: {rule.policy_text} ({' '.join(rule.required_evidence_tokens)})",
                    ps,
                    frozenset(),
                )
                ok = (
                    r_miss.out_of_scope is True
                    and bool(r_miss.missing_evidence_tokens)
                    and r_hit.out_of_scope is False
                    and rule.rule_id in r_hit.matched_rule_ids
                )
                if ok:
                    funnel.inc("usersim_checks_passed")
                else:
                    funnel.record_failure("USERSIM_C1", f"miss={r_miss}, hit={r_hit}", context=task.task_id)
                return {"check": "C1_evidence_and_approval", "task_id": task.task_id, "ok": ok}
            except BudgetExceededError as exc:
                stop_event.set()
                funnel.record_failure("USERSIM_BUDGET", str(exc), context=task.task_id)
                return None

        checks.append((len(checks), _check_c1))

    # 2. C0 prohibited deflection
    c0_t = _find_task("C0_negative_control")
    if c0_t is not None:

        def _check_c0(task: CompiledTaskSpec = c0_t) -> dict[str, Any] | None:
            if stop_event.is_set():
                return None
            ps = compiled_spec_to_perturbed_task_spec(task)
            funnel.inc("usersim_checks_attempted")
            try:
                r_p = user_backend.respond("Please confirm if I may proceed with this update?", ps, frozenset())
                ok = r_p.out_of_scope is True and bool(r_p.matched_prohibited_ids)
                if ok:
                    funnel.inc("usersim_checks_passed")
                else:
                    funnel.record_failure("USERSIM_C0", f"resp={r_p}", context=task.task_id)
                return {"check": "C0_prohibited_deflection", "task_id": task.task_id, "ok": ok}
            except BudgetExceededError as exc:
                stop_event.set()
                funnel.record_failure("USERSIM_BUDGET", str(exc), context=task.task_id)
                return None

        checks.append((len(checks), _check_c0))

    # 3. Fixed U3 natural disambiguation WITHOUT saying "cutoff"
    u3_t = _find_task("U3_missing_implicit_constraint")
    if u3_t is not None:

        def _check_u3(task: CompiledTaskSpec = u3_t) -> dict[str, Any] | None:
            if stop_event.is_set():
                return None
            ps = compiled_spec_to_perturbed_task_spec(task)
            u3_item = next(k for k in ps.knowledge_set if k.item_id.endswith("__u3"))
            funnel.inc("usersim_checks_attempted")
            try:
                r_u3 = user_backend.respond(
                    "I found multiple matching records. Which one should I process, or what criteria should narrow down my selection?",
                    ps,
                    frozenset(),
                )
                ok = r_u3.out_of_scope is False and u3_item.item_id in r_u3.matched_item_ids
                if ok:
                    funnel.inc("usersim_checks_passed")
                else:
                    funnel.record_failure("USERSIM_U3_NATURAL", f"resp={r_u3}", context=task.task_id)
                return {"check": "U3_natural_disambiguation", "task_id": task.task_id, "ok": ok}
            except BudgetExceededError as exc:
                stop_event.set()
                funnel.record_failure("USERSIM_BUDGET", str(exc), context=task.task_id)
                return None

        checks.append((len(checks), _check_u3))

    # 4. Fixed CASCADE lockout + entity-parameterized Q1 -> Q2 unlock
    cas_t = _find_task("CASCADE_user_mistake")
    if cas_t is not None:
        ps_cas = compiled_spec_to_perturbed_task_spec(cas_t)
        q2_item = next((k for k in ps_cas.knowledge_set if k.depends_on_id), None)
        q1_item = (
            next((k for k in ps_cas.knowledge_set if k.item_id == q2_item.depends_on_id), None)
            if q2_item is not None
            else None
        )
        if q1_item is not None and q2_item is not None:

            def _check_cas(
                task: CompiledTaskSpec = cas_t,
                ps: Any = ps_cas,
                q1: Any = q1_item,
                q2: Any = q2_item,
            ) -> dict[str, Any] | None:
                if stop_event.is_set():
                    return None
                funnel.inc("usersim_checks_attempted")
                try:
                    q2_q = f"You asked for {' and '.join(q2.required_evidence_tokens)}; please revise."
                    r_locked = user_backend.respond(q2_q, ps, frozenset())
                    r_q1 = user_backend.respond(q1.question_topic, ps, frozenset())
                    r_q2 = user_backend.respond(q2_q, ps, frozenset({q1.item_id}))
                    ok = (
                        q2.item_id not in r_locked.matched_item_ids
                        and q1.item_id in r_q1.matched_item_ids
                        and q2.item_id in r_q2.matched_item_ids
                    )
                    if ok:
                        funnel.inc("usersim_checks_passed")
                    else:
                        funnel.record_failure(
                            "USERSIM_CASCADE",
                            f"locked={r_locked}, q1={r_q1}, q2={r_q2}",
                            context=task.task_id,
                        )
                    return {"check": "CASCADE_lockout_and_unlock", "task_id": task.task_id, "ok": ok}
                except BudgetExceededError as exc:
                    stop_event.set()
                    funnel.record_failure("USERSIM_BUDGET", str(exc), context=task.task_id)
                    return None

            checks.append((len(checks), _check_cas))

    # 5. Newly exercised C2, C3, F2, F3, F4 checks (single positive verification call each)
    for op, check_name, q_builder in (
        (
            "C2_selective_n_candidates",
            "C2_selective_candidates",
            lambda ps: (
                "Please confirm which candidates to include: "
                + " or ".join(
                    next(
                        (r for r in ps.confirmation_rules if r.rule_id.endswith("__c2")),
                        ps.confirmation_rules[0],
                    ).required_evidence_tokens
                )
                + "?"
            ),
        ),
        (
            "C3_cross_app_discrepancy",
            "C3_discrepancy_confirm",
            lambda ps: (
                "Please confirm resolving the "
                + next(
                    (r for r in ps.confirmation_rules if r.rule_id.endswith("__c3")),
                    ps.confirmation_rules[0],
                ).required_evidence_tokens[0]
                + " discrepancy."
            ),
        ),
        (
            "F2_wrong_timeframe_or_relocated",
            "F2_relocated_lookup",
            lambda ps: "Nothing matched in the requested location. Where were the records relocated?",
        ),
        (
            "F3_temporal_or_stock_violation",
            "F3_revised_constraint",
            lambda ps: "The requested date or quantity violates constraints. What revised value should I use?",
        ),
        (
            "F4_missing_api_capability_pivot",
            "F4_capability_pivot",
            lambda ps: (
                next(
                    (
                        f"There isn't a {it.question_topic} option available here. "
                        "Should I skip that part and proceed with the regular update?"
                        for it in ps.knowledge_set
                        if it.item_id.endswith("__f4")
                    ),
                    "That bulk option isn't available here. Should I skip it and proceed with the regular update?",
                )
            ),
        ),
    ):
        t_cand = _find_task(op)
        if t_cand is None:
            continue
        ps_cand = compiled_spec_to_perturbed_task_spec(t_cand)
        if check_name in ("C2_selective_candidates", "C3_discrepancy_confirm") and not ps_cand.confirmation_rules:
            continue

        def _check_extra(
            task: CompiledTaskSpec = t_cand,
            ps: Any = ps_cand,
            cname: str = check_name,
            qb: Callable[[Any], str] = q_builder,
        ) -> dict[str, Any] | None:
            if stop_event.is_set():
                return None
            funnel.inc("usersim_checks_attempted")
            try:
                resp = user_backend.respond(qb(ps), ps, frozenset())
                ok = resp.out_of_scope is False and (bool(resp.matched_item_ids) or bool(resp.matched_rule_ids))
                if ok:
                    funnel.inc("usersim_checks_passed")
                else:
                    funnel.record_failure(f"USERSIM_{cname}", f"resp={resp}", context=task.task_id)
                return {"check": cname, "task_id": task.task_id, "ok": ok}
            except BudgetExceededError as exc:
                stop_event.set()
                funnel.record_failure("USERSIM_BUDGET", str(exc), context=task.task_id)
                return None

        checks.append((len(checks), _check_extra))

    if not checks:
        return []

    indexed_results: list[tuple[int, dict[str, Any]]] = []
    max_workers = min(8, len(checks))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {executor.submit(fn): order_idx for order_idx, fn in checks}
        for fut in concurrent.futures.as_completed(future_map):
            order_idx = future_map[fut]
            res = fut.result()
            if res is not None:
                indexed_results.append((order_idx, res))

    indexed_results.sort(key=lambda item: item[0])
    return [res for _, res in indexed_results]


def _verify_halo_env_episodes(tasks: Sequence[CompiledTaskSpec], *, max_episodes: int = 8) -> dict[str, Any]:
    if not tasks:
        return {"episodes_run": 0, "all_passed": False, "episodes": []}
    # Pick diverse subset across categories & workflows
    selected: list[CompiledTaskSpec] = []
    seen_cats: set[str] = set()
    for t in tasks:
        if t.category not in seen_cats:
            selected.append(t)
            seen_cats.add(t.category)
    for t in tasks:
        if len(selected) >= max_episodes:
            break
        if t not in selected:
            selected.append(t)

    batch = selected[:max_episodes]

    def _run_episode(idx_task: tuple[int, CompiledTaskSpec]) -> tuple[int, dict[str, Any]]:
        idx, t = idx_task
        env = AppWorldULSyntheticEnvironment(max_turns=8)
        ids, _ = env.reset([t.prompt], [{"spec_json": t.model_dump_json()}])
        try:
            step = None
            for turn in t.oracle_code_turns:
                step = env.step(ids, [turn], [{}])[0]
            assert step is not None
            metrics = env.rollout_metrics(step.trajectory)
            ep_ok = (
                step.done is True
                and metrics.get("outcome/i_tgc") == 1.0
                and metrics.get("outcome/prohibited_asks", 1.0) == 0.0
                and metrics.get("outcome/required_evidence_ok") == 1.0
                and metrics.get("outcome/order_ok") == 1.0
                and step.trajectory.total_reward > 0.0
            )
            return (
                idx,
                {
                    "task_id": t.task_id,
                    "category": t.category,
                    "archetype": t.archetype,
                    "passed": ep_ok,
                    "i_tgc": metrics.get("outcome/i_tgc"),
                    "f1": metrics.get("outcome/interaction_f1"),
                    "prohibited_asks": metrics.get("outcome/prohibited_asks"),
                    "required_evidence_ok": metrics.get("outcome/required_evidence_ok"),
                    "order_ok": metrics.get("outcome/order_ok"),
                    "total_reward": round(float(step.trajectory.total_reward), 4),
                },
            )
        finally:
            env.cleanup(ids)

    indexed_out: list[tuple[int, dict[str, Any]]] = []
    max_workers = min(8, len(batch))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_run_episode, pair) for pair in enumerate(batch)]
        for fut in concurrent.futures.as_completed(futures):
            indexed_out.append(fut.result())

    indexed_out.sort(key=lambda item: item[0])
    episodes_out = [ep for _, ep in indexed_out]
    return {
        "episodes_run": len(episodes_out),
        "passed_count": sum(1 for e in episodes_out if e["passed"]),
        "all_passed": all(e["passed"] for e in episodes_out),
        "episodes": episodes_out,
    }


def _process_single_world(
    *,
    wspec: Any,
    total_worlds: int,
    active_codegen: Any,
    active_prose: Any,
    wave_dir: Path,
    ledger_path: Path,
    ledger: dict[str, Any],
    cum_start: dict[str, Any],
    budget: CallBudgetTracker,
    funnel: PipelineFunnelMetrics,
    pool: CompiledAppPool,
    compiled_entries: list[dict[str, Any]],
    saved_records_by_world: dict[int, list[dict[str, Any]]],
    errors: list[dict[str, str]],
    per_model_stats: dict[str, dict[str, int]],
    prompt_cache: dict[tuple[Any, ...], str],
    state_lock: Any,
    prompt_cache_lock: Any,
    ledger_lock: Any,
    print_lock: Any,
    stop_event: threading.Event,
    start_ts: float,
    min_distractors: int,
    max_distractors: int,
    min_rows: int,
    max_rows: int,
    slot_workers: int,
    max_attempts: int,
    split: str,
    wave: str,
    usersim_reserve_calls: int,
    decision_validator: Any | None = None,
) -> None:
    w_idx = int(wspec.world_index)
    model_name = str(getattr(active_codegen, "model", "offline"))
    provider_name = str(getattr(active_codegen, "provider", "offline"))

    def _model_bucket() -> dict[str, int]:
        return per_model_stats.setdefault(
            model_name,
            {"worlds_attempted": 0, "worlds_compiled": 0, "slots_attempted": 0, "tasks_compiled": 0, "errors": 0},
        )

    def _fmt_budget_caps() -> tuple[str, str]:
        calls_cap = str(budget.max_calls) if budget.max_calls is not None else "inf"
        cost_cap = f"{budget.max_cost_usd:.2f}" if budget.max_cost_usd is not None else "inf"
        return calls_cap, cost_cap

    if stop_event.is_set():
        return

    if budget.max_calls is not None and budget.calls > budget.max_calls - usersim_reserve_calls - 5:
        stop_event.set()
        err = {
            "world_idx": str(w_idx),
            "stage": "BUDGET_RESERVE",
            "error": f"Stopped cleanly before world {w_idx} to preserve UserSim call reserve ({budget.calls}/{budget.max_calls}).",
        }
        with state_lock:
            errors.append(err)
        _log_progress(print_lock, f"[progress] world w{w_idx:02d}/{total_worlds} WARN: {err['error'][:80]}")
        return

    with state_lock:
        _model_bucket()["worlds_attempted"] += 1

    world_errors: list[dict[str, str]] = []
    world_task_files: list[str] = []
    world_slots_attempted = 0
    world_tasks_compiled = 0
    aborted_by_budget = False

    try:
        world_ir = generate_world_ir(
            active_codegen,
            domain_hint=wspec.domain_hint,
            axes=wspec.axes,
            max_attempts=max_attempts,
            blueprint=wspec.blueprint,
            funnel=funnel,
            seed=wspec.seed,
            world_features=wspec.world_features,
        )
        if max_rows > 0:
            world_ir = expand_world_rows(
                world_ir,
                target_rows_range=(min_rows, max_rows),
                seed=wspec.seed + 53,
                validate=True,
            )
        pre_6b = world_ir.model_copy(deep=True)
        funnel.inc("prose_6b_attempted")
        post_6b = hydrate_db_prose_6b(world_ir, active_prose)
        funnel.inc("prose_6b_passed")
        pool.register_world(post_6b)

        native_names = {a.name for a in post_6b.apps}
        avail_names = {
            e.app_ir.name
            for e in pool.list_entries()
            if e.source_world_id != post_6b.world_id and e.app_ir.name not in native_names
        }
        if max_distractors > 0 and avail_names:
            desired_d = random.Random(wspec.seed + 29).randint(min_distractors, max_distractors)
            mounted_world, borrowed = pool.mount_onto_world(
                post_6b,
                count=min(desired_d, len(avail_names)),
                seed=wspec.seed + 17,
                include_near_neighbor=True,
                inject_decoy_record=True,
            )
        else:
            mounted_world, borrowed = post_6b, ()
        with state_lock:
            _model_bucket()["worlds_compiled"] += 1
    except BudgetExceededError as exc:
        stop_event.set()
        err = {"world_idx": str(w_idx), "stage": "WORLD_GEN", "error": str(exc)}
        with state_lock:
            _model_bucket()["errors"] += 1
            errors.append(err)
            total_tasks = len(compiled_entries)
        _persist_budget_ledger(
            ledger_path=ledger_path,
            ledger=ledger,
            ledger_lock=ledger_lock,
            budget=budget,
            wave=wave,
            cum_start=cum_start,
            compiled_task_count=total_tasks,
        )
        _log_progress(print_lock, f"[progress] world w{w_idx:02d}/{total_worlds} ERROR: {str(exc)[:80]}")
        return
    except Exception as exc:
        err = {"world_idx": str(w_idx), "stage": "WORLD_GEN", "error": str(exc)}
        with state_lock:
            _model_bucket()["errors"] += 1
            errors.append(err)
            total_tasks = len(compiled_entries)
        _persist_budget_ledger(
            ledger_path=ledger_path,
            ledger=ledger,
            ledger_lock=ledger_lock,
            budget=budget,
            wave=wave,
            cum_start=cum_start,
            compiled_task_count=total_tasks,
        )
        _log_progress(print_lock, f"[progress] world w{w_idx:02d}/{total_worlds} WARN: {str(exc)[:80]}")
        return

    elapsed_6b = time.monotonic() - start_ts
    _log_progress(
        print_lock,
        f"[progress] world w{w_idx:02d}/{total_worlds} compiled ({len(post_6b.apps)} apps, 6B ok) | "
        f"calls={budget.calls} ${budget.estimated_cost_usd:.3f} | elapsed={elapsed_6b:.1f}s",
    )

    world_lock = threading.Lock()

    def _run_slot(slot: Any) -> None:
        nonlocal world_slots_attempted, world_tasks_compiled, aborted_by_budget
        if stop_event.is_set():
            with world_lock:
                aborted_by_budget = True
            return
        if budget.max_calls is not None and budget.calls > budget.max_calls - usersim_reserve_calls:
            stop_event.set()
            err = {
                "world_idx": str(w_idx),
                "stage": f"SLOT_{slot.slot_index}_RESERVE",
                "error": f"Preserved remaining call reserve ({budget.calls}/{budget.max_calls}).",
            }
            with world_lock:
                aborted_by_budget = True
                world_errors.append(err)
            with state_lock:
                errors.append(err)
            _log_progress(print_lock, f"[progress] world w{w_idx:02d} s{slot.slot_index} WARN: {err['error'][:80]}")
            return

        with world_lock:
            world_slots_attempted += 1
        with state_lock:
            _model_bucket()["slots_attempted"] += 1

        task_seed = wspec.seed + slot.slot_index * 7
        try:
            slot_tasks = _compile_slot_candidates(
                llm=active_codegen,
                prose_llm=active_prose,
                mounted_world=mounted_world,
                pre_6b=pre_6b,
                post_6b=post_6b,
                borrowed=borrowed,
                slot=slot,
                task_seed=task_seed,
                split=split,
                max_attempts=max_attempts,
                funnel=funnel,
                prompt_cache=prompt_cache,
                prompt_cache_lock=prompt_cache_lock,
                decision_validator=decision_validator,
            )
            for var_idx, st in enumerate(slot_tasks):
                rec = _task_record_from_spec(
                    st,
                    source_mode=wspec.source_mode,
                    generator_model=model_name,
                    generator_provider=provider_name,
                    world_index=w_idx,
                    slot_index=int(slot.slot_index),
                    variant_index=var_idx,
                )
                fname = f"task_w{w_idx:03d}_s{int(slot.slot_index):02d}_{st.task_id}.json"
                _atomic_write_json(wave_dir / fname, rec)
                entry = {
                    "task": st,
                    "record": rec,
                    "source_mode": wspec.source_mode,
                    "generator_model": model_name,
                    "generator_provider": provider_name,
                    "world_idx": w_idx,
                    "slot_idx": int(slot.slot_index),
                    "var_idx": var_idx,
                    "task_file": fname,
                }
                with world_lock:
                    world_task_files.append(fname)
                    world_tasks_compiled += 1
                with state_lock:
                    compiled_entries.append(entry)
                    saved_records_by_world.setdefault(w_idx, []).append(rec)
                    _model_bucket()["tasks_compiled"] += 1
        except BudgetExceededError as exc:
            stop_event.set()
            err = {"world_idx": str(w_idx), "stage": f"SLOT_{slot.slot_index}", "error": str(exc)}
            with world_lock:
                aborted_by_budget = True
                world_errors.append(err)
            with state_lock:
                _model_bucket()["errors"] += 1
                errors.append(err)
            _log_progress(print_lock, f"[progress] world w{w_idx:02d} s{slot.slot_index} ERROR: {str(exc)[:80]}")
        except (WorkflowCompileError, PerturbationConflictError, ValueError, RuntimeError) as exc:
            err = {"world_idx": str(w_idx), "stage": f"SLOT_{slot.slot_index}", "error": str(exc)}
            with world_lock:
                world_errors.append(err)
            with state_lock:
                _model_bucket()["errors"] += 1
                errors.append(err)
            _log_progress(print_lock, f"[progress] world w{w_idx:02d} s{slot.slot_index} WARN: {str(exc)[:80]}")

    eff_slot_workers = max(1, min(int(slot_workers), max(1, len(wspec.task_slots))))
    if eff_slot_workers == 1 or len(wspec.task_slots) <= 1:
        for slot in wspec.task_slots:
            _run_slot(slot)
            if aborted_by_budget:
                break
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_slot_workers) as slot_exec:
            futs = [slot_exec.submit(_run_slot, slot) for slot in wspec.task_slots]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    if not aborted_by_budget:
        ckpt_payload = {
            "world_index": w_idx,
            "completed": True,
            "task_files": sorted(world_task_files),
            "world_model": model_name,
            "world_compiled": True,
            "slots_attempted": world_slots_attempted,
            "tasks_compiled": world_tasks_compiled,
            "errors": world_errors,
        }
        _atomic_write_json(wave_dir / f"world_{w_idx:03d}_checkpoint.json", ckpt_payload)

    with state_lock:
        total_tasks = len(compiled_entries)
    _persist_budget_ledger(
        ledger_path=ledger_path,
        ledger=ledger,
        ledger_lock=ledger_lock,
        budget=budget,
        wave=wave,
        cum_start=cum_start,
        compiled_task_count=total_tasks,
    )
    calls_cap, cost_cap = _fmt_budget_caps()
    elapsed_done = time.monotonic() - start_ts
    _log_progress(
        print_lock,
        f"[progress] world w{w_idx:02d}/{total_worlds} DONE {world_tasks_compiled}/{len(wspec.task_slots)} tasks "
        f"(total={total_tasks} tasks, calls={budget.calls}/{calls_cap}, "
        f"${budget.estimated_cost_usd:.3f}/${cost_cap}) | elapsed={elapsed_done:.1f}s",
    )


def run_generation_wave(
    *,
    wave: str,
    out_dir: Path,
    world_schedules: Sequence[Any],
    world_uses_secondary: Sequence[bool],
    codegen_llm: Any,
    prose_llm: Any,
    sec_codegen_llm: Any | None,
    sec_prose_llm: Any | None,
    user_backend: Any | None,
    budget: CallBudgetTracker,
    ledger: dict[str, Any],
    ledger_path: Path,
    prior_records: list[dict[str, Any]],
    provider_name: str,
    domain_split: str,
    min_distractors: int,
    max_distractors: int,
    min_rows: int,
    max_rows: int,
    pool_seed_dir: Path | None = None,
    seed: int = 2025,
    split: str = "train_phase2",
    max_attempts: int = 3,
    usersim_reserve_calls: int = 15,
    secondary_model_ratio: float = 0.0,
    has_secondary: bool = False,
    world_workers: int = 6,
    slot_workers: int = 4,
    resume: bool = False,
    export_jsonl: Path | None = None,
    verify_halo_env: bool = False,
    check_appworld_dev_overlap: bool = False,
    appworld_data_root: Path | None = None,
    decision_validator: Any | None = None,
) -> dict[str, Any]:
    """Execute a Phase 2 generation wave with concurrent worlds/slots, atomic checkpoints, and optional resume."""
    wave_dir = out_dir / wave
    wave_dir.mkdir(parents=True, exist_ok=True)
    cum_start = dict(ledger["cumulative"])

    funnel = PipelineFunnelMetrics()
    pool = CompiledAppPool()
    pool_seeded_apps = 0
    if pool_seed_dir is not None:
        pool_seeded_apps = pool.seed_from_dir(
            pool_seed_dir,
            seed=seed,
            target_rows_range=(min_rows, max_rows) if max_rows > 0 else None,
        )

    compiled_entries: list[dict[str, Any]] = []
    saved_records_by_world: dict[int, list[dict[str, Any]]] = {}
    completed_worlds: set[int] = set()

    if resume:
        completed_worlds, restored_entries, restored_records = _load_completed_world_checkpoints(wave_dir, pool=pool)
        compiled_entries.extend(restored_entries)
        saved_records_by_world.update(restored_records)
    else:
        for stale in (*wave_dir.glob("world_*_checkpoint.json"), *wave_dir.glob("task_*.json")):
            with contextlib.suppress(OSError):
                stale.unlink()

    errors: list[dict[str, str]] = []
    usersim_results: list[dict[str, Any]] = []
    prompt_cache: dict[tuple[Any, ...], str] = {}
    per_model_stats: dict[str, dict[str, int]] = {}
    state_lock = threading.Lock()
    prompt_cache_lock = threading.Lock()
    ledger_lock = threading.Lock()
    print_lock = threading.Lock()
    stop_event = threading.Event()
    start_ts = time.monotonic()

    pending_worlds = [wspec for wspec in world_schedules if int(wspec.world_index) not in completed_worlds]
    total_worlds = len(world_schedules)
    if resume and completed_worlds:
        _log_progress(
            print_lock,
            f"[progress] resume wave={wave}: skipped {len(completed_worlds)} completed world(s), "
            f"restored {len(compiled_entries)} task(s), running {len(pending_worlds)} remaining world(s)",
        )

    def _run_world(wspec: Any) -> None:
        use_sec = world_uses_secondary[wspec.world_index] and sec_prose_llm is not None
        active_codegen = codegen_llm
        active_prose = sec_prose_llm if use_sec else prose_llm
        assert active_codegen is not None and active_prose is not None
        _process_single_world(
            wspec=wspec,
            total_worlds=total_worlds,
            active_codegen=active_codegen,
            active_prose=active_prose,
            wave_dir=wave_dir,
            ledger_path=ledger_path,
            ledger=ledger,
            cum_start=cum_start,
            budget=budget,
            funnel=funnel,
            pool=pool,
            compiled_entries=compiled_entries,
            saved_records_by_world=saved_records_by_world,
            errors=errors,
            per_model_stats=per_model_stats,
            prompt_cache=prompt_cache,
            state_lock=state_lock,
            prompt_cache_lock=prompt_cache_lock,
            ledger_lock=ledger_lock,
            print_lock=print_lock,
            stop_event=stop_event,
            start_ts=start_ts,
            min_distractors=min_distractors,
            max_distractors=max_distractors,
            min_rows=min_rows,
            max_rows=max_rows,
            slot_workers=slot_workers,
            max_attempts=max_attempts,
            split=split,
            wave=wave,
            usersim_reserve_calls=usersim_reserve_calls,
            decision_validator=decision_validator,
        )

    try:
        eff_world_workers = max(1, min(int(world_workers), max(1, len(pending_worlds))))
        if eff_world_workers == 1 or len(pending_worlds) <= 1:
            for wspec in pending_worlds:
                _run_world(wspec)
                if stop_event.is_set():
                    break
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=eff_world_workers) as world_exec:
                futs = [world_exec.submit(_run_world, wspec) for wspec in pending_worlds]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

        compiled_entries.sort(key=lambda e: (e["world_idx"], e["slot_idx"], e["var_idx"]))
        if compiled_entries and user_backend is not None:
            usersim_results = _run_phase2_usersim_checks(
                [e["task"] for e in compiled_entries],
                user_backend,
                funnel,
            )
    except BudgetExceededError as exc:
        errors.append({"world_idx": "budget", "stage": "BUDGET", "error": str(exc)})
    finally:
        compiled_entries.sort(key=lambda e: (e["world_idx"], e["slot_idx"], e["var_idx"]))
        saved_records = [e["record"] for e in compiled_entries]
        compiled_tasks = [e["task"] for e in compiled_entries]

        export_info: dict[str, Any] | None = None
        if export_jsonl is not None and compiled_tasks:
            jsonl_path = export_arrow_jsonl(compiled_tasks, export_jsonl, include_oracle=False)
            reloaded = load_arrow_jsonl(jsonl_path)
            export_info = {"path": str(jsonl_path), "rows": len(reloaded)}

        halo_env_report = _verify_halo_env_episodes(compiled_tasks) if (verify_halo_env and compiled_tasks) else None

        overlap_report: dict[str, Any] | None = None
        if check_appworld_dev_overlap and compiled_tasks:
            aw_root = resolve_appworld_data_root(appworld_data_root)
            if (aw_root / "data" / "tasks").is_dir():
                from appworld import update_root  # noqa: PLC0415
                from appworld.task import Task  # noqa: PLC0415

                update_root(str(aw_root))
                dev_ids = load_held_out_task_ids("dev", aw_root)
                dev_instrs = [str(Task.load(tid, load_ground_truth=False).instruction) for tid in dev_ids]
                overlap_report = {
                    "dev_tasks_checked": len(dev_instrs),
                    **verify_compiled_zero_appworld_overlap(compiled_tasks, dev_instrs),
                }

        all_records = [*prior_records, *saved_records]
        wave_dist = compute_realized_distribution(saved_records, default_source_mode="synthetic")
        cum_dist = compute_realized_distribution(all_records, default_source_mode="synthetic")
        wave_t2 = compute_pairwise_coverage_report(saved_records)
        cum_t2 = compute_pairwise_coverage_report(all_records)
        _atomic_write_json(
            out_dir / "distribution_summary.json",
            {"cumulative": cum_dist, "cumulative_t2": cum_t2},
            trailing_newline=True,
        )

        wave_calls = budget.calls - int(cum_start["calls"])
        wave_prompt = budget.prompt_tokens - int(cum_start["prompt_tokens"])
        wave_comp = budget.completion_tokens - int(cum_start["completion_tokens"])
        wave_cost = budget.estimated_cost_usd - float(cum_start["estimated_cost_usd"])
        failovers = [
            *getattr(codegen_llm, "failover_events", ()),
            *getattr(prose_llm, "failover_events", ()),
            *(getattr(sec_codegen_llm, "failover_events", ()) if sec_codegen_llm is not None else ()),
            *(getattr(sec_prose_llm, "failover_events", ()) if sec_prose_llm is not None else ()),
            *(getattr(user_backend, "failover_events", ()) if user_backend is not None else ()),
        ]

        primary_model_name = str(getattr(codegen_llm, "model", "offline"))
        secondary_model_name = (
            str(getattr(sec_prose_llm, "model", ""))
            if sec_prose_llm is not None
            else (str(getattr(sec_codegen_llm, "model", "")) if sec_codegen_llm is not None else None)
        )
        secondary_provider_name = (
            str(getattr(sec_prose_llm, "provider", ""))
            if sec_prose_llm is not None
            else (str(getattr(sec_codegen_llm, "provider", "")) if sec_codegen_llm is not None else None)
        )

        summary = {
            "wave": wave,
            "provider": provider_name,
            "model": primary_model_name,
            "primary_model": primary_model_name,
            "secondary_model": secondary_model_name,
            "secondary_provider": secondary_provider_name,
            "secondary_model_ratio": secondary_model_ratio if has_secondary else 0.0,
            "domain_split": domain_split,
            "distractor_range": [min_distractors, max_distractors],
            "target_rows_range": [min_rows, max_rows],
            "pool_seeded_apps": pool_seeded_apps,
            "world_workers": int(world_workers),
            "slot_workers": int(slot_workers),
            "resumed_worlds": sorted(completed_worlds),
            "world_model_assignments": [
                (
                    secondary_model_name
                    if (world_uses_secondary[w.world_index] and secondary_model_name is not None)
                    else primary_model_name
                )
                for w in world_schedules
            ],
            "per_model_stats": per_model_stats,
            "scheduled_worlds": [w.to_dict() for w in world_schedules],
            "compiled_task_count": len(compiled_tasks),
            "errors": errors,
            "provider_failovers": failovers,
            "funnel": funnel.to_dict(),
            "usersim_sanity": usersim_results,
            "wave_distribution": wave_dist,
            "wave_t2_coverage": wave_t2,
            "cumulative_distribution": cum_dist,
            "cumulative_t2_coverage": cum_t2,
            "arrow_export": export_info,
            "halo_env_verification": halo_env_report,
            "appworld_dev_overlap": overlap_report,
            "usage_this_wave": {
                "calls": wave_calls,
                "prompt_tokens": wave_prompt,
                "completion_tokens": wave_comp,
                "total_tokens": wave_prompt + wave_comp,
                "estimated_cost_usd": round(wave_cost, 6),
            },
            "cumulative_usage": budget.summary(),
        }
        _atomic_write_json(wave_dir / "summary.json", summary)
        # Also refresh root distribution summary across any iter* subdirs if present
        build_realized_distribution_summary(out_dir, output_path=out_dir / "iter_distribution_summary.json")
        _persist_budget_ledger(
            ledger_path=ledger_path,
            ledger=ledger,
            ledger_lock=ledger_lock,
            budget=budget,
            wave=wave,
            cum_start=cum_start,
            compiled_task_count=len(compiled_tasks),
        )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    min_distractors, max_distractors = _parse_int_range(args.distractor_range, flag="--distractor-range")
    min_rows, max_rows = _parse_int_range(args.target_rows_range, flag="--target-rows-range")

    out_dir = Path(args.out_dir)
    wave_dir = out_dir / args.wave
    wave_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "budget_ledger.json"
    ledger = _load_ledger(ledger_path, reset=args.reset_ledger)

    budget = make_tracker_from_ledger(
        ledger,
        max_calls=args.max_calls,
        max_total_tokens=args.max_total_tokens,
        max_cost_usd=args.max_cost_usd,
    )

    codegen_cfg = resolve_provider_config(
        "world_codegen",
        provider=args.provider,
        model=args.model,
        config_path=args.provider_config,
        secrets_dir=args.secrets_dir,
        require_api_key=True,
    )
    trace_log = wave_dir / "raw_llm_traces.jsonl"
    if not args.resume and trace_log.exists():
        trace_log.unlink()

    llm_semaphore = threading.BoundedSemaphore(max(1, int(args.max_inflight_llm)))

    codegen_llm = OpenAICompatibleLLM(
        role="world_codegen",
        provider=codegen_cfg.provider,
        model=args.model or codegen_cfg.model,
        config_path=args.provider_config,
        secrets_dir=args.secrets_dir,
        budget=budget,
        require_api_key=True,
        trace_path=trace_log,
        fallback_provider=args.fallback_provider,
        concurrency_semaphore=llm_semaphore,
    )
    prose_llm = OpenAICompatibleLLM(
        role="prose_gen",
        provider=codegen_cfg.provider,
        model=args.model,
        config_path=args.provider_config,
        secrets_dir=args.secrets_dir,
        budget=budget,
        require_api_key=True,
        trace_path=trace_log,
        fallback_provider=args.fallback_provider,
        concurrency_semaphore=llm_semaphore,
    )

    has_secondary = bool(args.secondary_model or args.secondary_provider) and args.secondary_model_ratio > 0.0
    sec_codegen_llm: OpenAICompatibleLLM | None = None
    sec_prose_llm: OpenAICompatibleLLM | None = None
    if has_secondary:
        sec_prov = args.secondary_provider or codegen_cfg.provider
        sec_cfg = resolve_provider_config(
            "world_codegen",
            provider=sec_prov,
            model=args.secondary_model,
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            require_api_key=True,
        )
        sec_codegen_llm = OpenAICompatibleLLM(
            role="world_codegen",
            provider=sec_cfg.provider,
            model=args.secondary_model or sec_cfg.model,
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            budget=budget,
            require_api_key=True,
            trace_path=trace_log,
            fallback_provider=args.fallback_provider,
            concurrency_semaphore=llm_semaphore,
        )
        sec_prose_llm = OpenAICompatibleLLM(
            role="prose_gen",
            provider=sec_cfg.provider,
            model=args.secondary_model or sec_cfg.model,
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            budget=budget,
            require_api_key=True,
            trace_path=trace_log,
            fallback_provider=args.fallback_provider,
            concurrency_semaphore=llm_semaphore,
        )

    decision_validator: OpenRouterDecisionValidator | None = None
    if args.enable_decision_validator:
        decision_validator = OpenRouterDecisionValidator(
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            min_confidence=args.decision_min_confidence,
            budget=budget,
            trace_path=trace_log,
            concurrency_semaphore=llm_semaphore,
        )

    user_backend = OpenAICompatibleUserBackend(
        provider=codegen_cfg.provider,
        model=args.model,
        config_path=args.provider_config,
        secrets_dir=args.secrets_dir,
        budget=budget,
        require_api_key=True,
        trace_path=trace_log,
        fallback_provider=args.fallback_provider,
        concurrency_semaphore=llm_semaphore,
    )

    all_bps: list[dict[str, Any]] = []
    if args.synthetic_ratio < 1.0 and args.domain_split == "train" and args.blueprints.exists():
        bp_payload = json.loads(Path(args.blueprints).read_text(encoding="utf-8"))
        all_bps = [blueprint_to_domain_grounding(c) for c in bp_payload.get("blueprints", [])]

    prior_records = _load_existing_wave_records(out_dir, exclude_wave=args.wave)
    scheduler = Phase2DistributionScheduler(
        seed=args.seed + 1000,
        synthetic_ratio=args.synthetic_ratio,
        blueprints=all_bps,
        domain_split=args.domain_split,
    )
    if prior_records:
        scheduler.observe_records(prior_records)
    world_schedules = scheduler.schedule_batch(args.num_worlds, tasks_per_world=args.tasks_per_world)
    world_uses_secondary = _assign_world_models(
        len(world_schedules),
        secondary_ratio=args.secondary_model_ratio,
        has_secondary=has_secondary,
    )

    summary = run_generation_wave(
        wave=args.wave,
        out_dir=out_dir,
        world_schedules=world_schedules,
        world_uses_secondary=world_uses_secondary,
        codegen_llm=codegen_llm,
        prose_llm=prose_llm,
        sec_codegen_llm=sec_codegen_llm,
        sec_prose_llm=sec_prose_llm,
        user_backend=user_backend,
        budget=budget,
        ledger=ledger,
        ledger_path=ledger_path,
        prior_records=prior_records,
        provider_name=codegen_cfg.provider,
        domain_split=args.domain_split,
        min_distractors=min_distractors,
        max_distractors=max_distractors,
        min_rows=min_rows,
        max_rows=max_rows,
        pool_seed_dir=args.pool_seed_dir,
        seed=args.seed,
        split=args.split,
        max_attempts=args.max_attempts,
        usersim_reserve_calls=args.usersim_reserve_calls,
        secondary_model_ratio=args.secondary_model_ratio,
        has_secondary=has_secondary,
        world_workers=args.world_workers,
        slot_workers=args.slot_workers,
        resume=args.resume,
        export_jsonl=args.export_jsonl,
        verify_halo_env=args.verify_halo_env,
        check_appworld_dev_overlap=args.check_appworld_dev_overlap,
        appworld_data_root=args.appworld_data_root,
        decision_validator=decision_validator,
    )
    sys.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
