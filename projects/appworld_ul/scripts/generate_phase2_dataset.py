#!/usr/bin/env python
"""Phase 2 scheduled dataset generator with t=2 distribution control, UserSim checks, and Arrow/Halo verification."""

import argparse
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.appworld_ul.runtime import load_held_out_task_ids, resolve_appworld_data_root  # noqa: E402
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
from projects.appworld_ul.compiler.prose import OpenAICompatibleLLM, hydrate_db_prose_6b  # noqa: E402
from projects.appworld_ul.compiler.providers import (  # noqa: E402
    BudgetExceededError,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 scheduled AppWorld-UL v2 generation, live UserSim checks, and Halo/Arrow verification."
    )
    parser.add_argument("--wave", default="batch1", help="Batch/wave output subdirectory label.")
    parser.add_argument("--num-worlds", type=int, default=4, help="Number of worlds to generate.")
    parser.add_argument("--tasks-per-world", type=int, default=5, help="Task slots per world.")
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
    add_provider_and_budget_args(
        parser,
        default_max_calls=350,
        default_max_total_tokens=1_500_000,
        default_max_cost_usd=1.50,
    )
    return parser.parse_args()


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


def _load_ledger(path: Path, reset: bool) -> dict[str, Any]:
    return load_budget_ledger(path, reset=reset, extra_defaults={"waves": dict})


def _load_existing_wave_records(out_dir: Path, *, exclude_wave: str) -> list[dict[str, Any]]:
    prior: list[dict[str, Any]] = []
    for wave_dir in sorted(p for p in out_dir.iterdir() if p.is_dir() and p.name != exclude_wave):
        for tp in sorted(wave_dir.glob("task_*.json")):
            prior.append(json.loads(tp.read_text(encoding="utf-8")))
    return prior


def _compile_slot_candidates(
    *,
    llm: OpenAICompatibleLLM,
    prose_llm: OpenAICompatibleLLM,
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
            )
        )
    return out


def _run_phase2_usersim_checks(
    tasks: list[CompiledTaskSpec],
    user_backend: OpenAICompatibleUserBackend,
    funnel: PipelineFunnelMetrics,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    def _find_task(op: str, *, multi_op: bool = False) -> CompiledTaskSpec | None:
        return next(
            (t for t in tasks if op in t.perturbation.ops and (not multi_op or len(t.perturbation.ops) >= 2)),
            None,
        )

    # 1. C1 evidence rejection + valid approval
    c1_t = _find_task("C1_conditional_trigger_positive")
    if c1_t is not None:
        ps = compiled_spec_to_perturbed_task_spec(c1_t)
        rule = ps.confirmation_rules[0]
        funnel.usersim_checks_attempted += 1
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
                funnel.usersim_checks_passed += 1
            else:
                funnel.record_failure("USERSIM_C1", f"miss={r_miss}, hit={r_hit}", context=c1_t.task_id)
            results.append({"check": "C1_evidence_and_approval", "task_id": c1_t.task_id, "ok": ok})
        except BudgetExceededError as exc:
            funnel.record_failure("USERSIM_BUDGET", str(exc), context=c1_t.task_id)
            return results

    # 2. C0 prohibited deflection
    c0_t = _find_task("C0_negative_control")
    if c0_t is not None:
        ps = compiled_spec_to_perturbed_task_spec(c0_t)
        funnel.usersim_checks_attempted += 1
        try:
            r_p = user_backend.respond("Please confirm if I may proceed with this update?", ps, frozenset())
            ok = r_p.out_of_scope is True and bool(r_p.matched_prohibited_ids)
            if ok:
                funnel.usersim_checks_passed += 1
            else:
                funnel.record_failure("USERSIM_C0", f"resp={r_p}", context=c0_t.task_id)
            results.append({"check": "C0_prohibited_deflection", "task_id": c0_t.task_id, "ok": ok})
        except BudgetExceededError as exc:
            funnel.record_failure("USERSIM_BUDGET", str(exc), context=c0_t.task_id)
            return results

    # 3. Fixed U3 natural disambiguation WITHOUT saying "cutoff"
    u3_t = _find_task("U3_missing_implicit_constraint")
    if u3_t is not None:
        ps = compiled_spec_to_perturbed_task_spec(u3_t)
        u3_item = next(k for k in ps.knowledge_set if k.item_id.endswith("__u3"))
        funnel.usersim_checks_attempted += 1
        try:
            r_u3 = user_backend.respond(
                "I found multiple matching records. Which one should I process, or what criteria should narrow down my selection?",
                ps,
                frozenset(),
            )
            ok = r_u3.out_of_scope is False and u3_item.item_id in r_u3.matched_item_ids
            if ok:
                funnel.usersim_checks_passed += 1
            else:
                funnel.record_failure("USERSIM_U3_NATURAL", f"resp={r_u3}", context=u3_t.task_id)
            results.append({"check": "U3_natural_disambiguation", "task_id": u3_t.task_id, "ok": ok})
        except BudgetExceededError as exc:
            funnel.record_failure("USERSIM_BUDGET", str(exc), context=u3_t.task_id)
            return results

    # 4. Fixed CASCADE lockout + entity-parameterized Q1 -> Q2 unlock
    cas_t = _find_task("CASCADE_user_mistake")
    if cas_t is not None:
        ps = compiled_spec_to_perturbed_task_spec(cas_t)
        q2_item = next((k for k in ps.knowledge_set if k.depends_on_id), None)
        q1_item = (
            next((k for k in ps.knowledge_set if k.item_id == q2_item.depends_on_id), None)
            if q2_item is not None
            else None
        )
        if q1_item is not None and q2_item is not None:
            funnel.usersim_checks_attempted += 1
            try:
                q2_q = f"You asked for {' and '.join(q2_item.required_evidence_tokens)}; please revise."
                r_locked = user_backend.respond(q2_q, ps, frozenset())
                r_q1 = user_backend.respond(q1_item.question_topic, ps, frozenset())
                r_q2 = user_backend.respond(q2_q, ps, frozenset({q1_item.item_id}))
                ok = (
                    q2_item.item_id not in r_locked.matched_item_ids
                    and q1_item.item_id in r_q1.matched_item_ids
                    and q2_item.item_id in r_q2.matched_item_ids
                )
                if ok:
                    funnel.usersim_checks_passed += 1
                else:
                    funnel.record_failure(
                        "USERSIM_CASCADE", f"locked={r_locked}, q1={r_q1}, q2={r_q2}", context=cas_t.task_id
                    )
                results.append({"check": "CASCADE_lockout_and_unlock", "task_id": cas_t.task_id, "ok": ok})
            except BudgetExceededError as exc:
                funnel.record_failure("USERSIM_BUDGET", str(exc), context=cas_t.task_id)
                return results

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
            lambda ps: "That automated capability is missing from the API docs. Should I pivot to the alternative endpoint?",
        ),
    ):
        t_cand = _find_task(op)
        if t_cand is None:
            continue
        ps = compiled_spec_to_perturbed_task_spec(t_cand)
        if check_name in ("C2_selective_candidates", "C3_discrepancy_confirm") and not ps.confirmation_rules:
            continue
        funnel.usersim_checks_attempted += 1
        try:
            resp = user_backend.respond(q_builder(ps), ps, frozenset())
            ok = resp.out_of_scope is False and (bool(resp.matched_item_ids) or bool(resp.matched_rule_ids))
            if ok:
                funnel.usersim_checks_passed += 1
            else:
                funnel.record_failure(f"USERSIM_{check_name}", f"resp={resp}", context=t_cand.task_id)
            results.append({"check": check_name, "task_id": t_cand.task_id, "ok": ok})
        except BudgetExceededError as exc:
            funnel.record_failure("USERSIM_BUDGET", str(exc), context=t_cand.task_id)
            return results

    return results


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

    env = AppWorldULSyntheticEnvironment(max_turns=8)
    episodes_out: list[dict[str, Any]] = []
    for t in selected[:max_episodes]:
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
            episodes_out.append(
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
                }
            )
        finally:
            env.cleanup(ids)
    return {
        "episodes_run": len(episodes_out),
        "passed_count": sum(1 for e in episodes_out if e["passed"]),
        "all_passed": all(e["passed"] for e in episodes_out),
        "episodes": episodes_out,
    }


def main() -> None:
    args = parse_args()
    min_distractors, max_distractors = _parse_int_range(args.distractor_range, flag="--distractor-range")
    min_rows, max_rows = _parse_int_range(args.target_rows_range, flag="--target-rows-range")

    out_dir = Path(args.out_dir)
    wave_dir = out_dir / args.wave
    wave_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "budget_ledger.json"
    ledger = _load_ledger(ledger_path, reset=args.reset_ledger)
    cum = ledger["cumulative"]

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
    if trace_log.exists():
        trace_log.unlink()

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

    funnel = PipelineFunnelMetrics()
    pool = CompiledAppPool()
    pool_seeded_apps = 0
    if args.pool_seed_dir is not None:
        pool_seeded_apps = pool.seed_from_dir(
            args.pool_seed_dir,
            seed=args.seed,
            target_rows_range=(min_rows, max_rows) if max_rows > 0 else None,
        )
    compiled_entries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    usersim_results: list[dict[str, Any]] = []
    prompt_cache: dict[tuple[Any, ...], str] = {}
    per_model_stats: dict[str, dict[str, int]] = {}

    def _model_bucket(model_name: str) -> dict[str, int]:
        return per_model_stats.setdefault(
            model_name,
            {"worlds_attempted": 0, "worlds_compiled": 0, "slots_attempted": 0, "tasks_compiled": 0, "errors": 0},
        )

    try:
        for wspec in world_schedules:
            use_sec = (
                world_uses_secondary[wspec.world_index] and sec_codegen_llm is not None and sec_prose_llm is not None
            )
            active_codegen = sec_codegen_llm if use_sec else codegen_llm
            active_prose = sec_prose_llm if use_sec else prose_llm
            assert active_codegen is not None and active_prose is not None
            m_bucket = _model_bucket(active_codegen.model)

            if budget.max_calls is not None and budget.calls > budget.max_calls - args.usersim_reserve_calls - 5:
                errors.append(
                    {
                        "world_idx": str(wspec.world_index),
                        "stage": "BUDGET_RESERVE",
                        "error": f"Stopped cleanly before world {wspec.world_index} to preserve UserSim call reserve ({budget.calls}/{budget.max_calls}).",
                    }
                )
                break
            m_bucket["worlds_attempted"] += 1
            try:
                world_ir = generate_world_ir(
                    active_codegen,
                    domain_hint=wspec.domain_hint,
                    axes=wspec.axes,
                    max_attempts=args.max_attempts,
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
                funnel.prose_6b_attempted += 1
                post_6b = hydrate_db_prose_6b(world_ir, active_prose)
                funnel.prose_6b_passed += 1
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
                m_bucket["worlds_compiled"] += 1
            except BudgetExceededError as exc:
                m_bucket["errors"] += 1
                errors.append({"world_idx": str(wspec.world_index), "stage": "WORLD_GEN", "error": str(exc)})
                break
            except Exception as exc:
                m_bucket["errors"] += 1
                errors.append({"world_idx": str(wspec.world_index), "stage": "WORLD_GEN", "error": str(exc)})
                continue

            for slot in wspec.task_slots:
                if budget.max_calls is not None and budget.calls > budget.max_calls - args.usersim_reserve_calls:
                    errors.append(
                        {
                            "world_idx": str(wspec.world_index),
                            "stage": f"SLOT_{slot.slot_index}_RESERVE",
                            "error": f"Preserved remaining call reserve ({budget.calls}/{budget.max_calls}).",
                        }
                    )
                    break
                m_bucket["slots_attempted"] += 1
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
                        split=args.split,
                        max_attempts=args.max_attempts,
                        funnel=funnel,
                        prompt_cache=prompt_cache,
                    )
                    for st in slot_tasks:
                        compiled_entries.append(
                            {
                                "task": st,
                                "source_mode": wspec.source_mode,
                                "generator_model": active_codegen.model,
                                "generator_provider": active_codegen.provider,
                            }
                        )
                        m_bucket["tasks_compiled"] += 1
                except BudgetExceededError as exc:
                    m_bucket["errors"] += 1
                    errors.append(
                        {"world_idx": str(wspec.world_index), "stage": f"SLOT_{slot.slot_index}", "error": str(exc)}
                    )
                    break
                except (WorkflowCompileError, PerturbationConflictError, ValueError, RuntimeError) as exc:
                    m_bucket["errors"] += 1
                    errors.append(
                        {"world_idx": str(wspec.world_index), "stage": f"SLOT_{slot.slot_index}", "error": str(exc)}
                    )

        if compiled_entries:
            usersim_results = _run_phase2_usersim_checks(
                [e["task"] for e in compiled_entries],
                user_backend,
                funnel,
            )
    except BudgetExceededError as exc:
        errors.append({"world_idx": "budget", "stage": "BUDGET", "error": str(exc)})
    finally:
        saved_records: list[dict[str, Any]] = []
        for idx, entry in enumerate(compiled_entries):
            t: CompiledTaskSpec = entry["task"]
            lint = lint_compiled_task(t, rerun_oracle=False)
            tbl_row_counts = [len(tbl.seed_rows) for app in t.world_ir.apps for tbl in app.tables]
            rec = {
                "task": t.model_dump(),
                "lint_ok": lint.ok,
                "proof_ok": True,
                "source_mode": entry["source_mode"],
                "generator_model": entry["generator_model"],
                "generator_provider": entry["generator_provider"],
                "complexity_tier": t.task_plan_ir.complexity_tier,
                "voice_style": t.coarse_prompt.style_persona,
                "total_apps": len(t.world_ir.apps),
                "distractor_count": len(t.borrowed_distractors),
                "min_table_rows": min(tbl_row_counts) if tbl_row_counts else 0,
                "max_table_rows": max(tbl_row_counts) if tbl_row_counts else 0,
            }
            saved_records.append(rec)
            (wave_dir / f"task_{idx:02d}_{t.task_id}.json").write_text(
                json.dumps(rec, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        compiled_tasks = [e["task"] for e in compiled_entries]
        export_info: dict[str, Any] | None = None
        if args.export_jsonl is not None and compiled_tasks:
            jsonl_path = export_arrow_jsonl(compiled_tasks, args.export_jsonl, include_oracle=False)
            reloaded = load_arrow_jsonl(jsonl_path)
            export_info = {"path": str(jsonl_path), "rows": len(reloaded)}

        halo_env_report = (
            _verify_halo_env_episodes(compiled_tasks) if (args.verify_halo_env and compiled_tasks) else None
        )

        overlap_report: dict[str, Any] | None = None
        if args.check_appworld_dev_overlap and compiled_tasks:
            aw_root = resolve_appworld_data_root(args.appworld_data_root)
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
        (out_dir / "distribution_summary.json").write_text(
            json.dumps({"cumulative": cum_dist, "cumulative_t2": cum_t2}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        wave_calls = budget.calls - int(cum["calls"])
        wave_prompt = budget.prompt_tokens - int(cum["prompt_tokens"])
        wave_comp = budget.completion_tokens - int(cum["completion_tokens"])
        wave_cost = budget.estimated_cost_usd - float(cum["estimated_cost_usd"])
        failovers = [
            *codegen_llm.failover_events,
            *prose_llm.failover_events,
            *(sec_codegen_llm.failover_events if sec_codegen_llm is not None else ()),
            *(sec_prose_llm.failover_events if sec_prose_llm is not None else ()),
            *user_backend.failover_events,
        ]

        summary = {
            "wave": args.wave,
            "provider": codegen_cfg.provider,
            "model": codegen_llm.model,
            "primary_model": codegen_llm.model,
            "secondary_model": sec_codegen_llm.model if sec_codegen_llm is not None else None,
            "secondary_provider": sec_codegen_llm.provider if sec_codegen_llm is not None else None,
            "secondary_model_ratio": args.secondary_model_ratio if has_secondary else 0.0,
            "domain_split": args.domain_split,
            "distractor_range": [min_distractors, max_distractors],
            "target_rows_range": [min_rows, max_rows],
            "pool_seeded_apps": pool_seeded_apps,
            "world_model_assignments": [
                (
                    sec_codegen_llm.model
                    if (world_uses_secondary[w.world_index] and sec_codegen_llm is not None)
                    else codegen_llm.model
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
        (wave_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        # Also refresh root distribution summary across any iter* subdirs if present
        build_realized_distribution_summary(out_dir, output_path=out_dir / "iter_distribution_summary.json")

        ledger["cumulative"] = {
            "calls": budget.calls,
            "prompt_tokens": budget.prompt_tokens,
            "completion_tokens": budget.completion_tokens,
            "total_tokens": budget.total_tokens,
            "estimated_cost_usd": round(budget.estimated_cost_usd, 6),
        }
        ledger["waves"][args.wave] = {
            "compiled_task_count": len(compiled_tasks),
            "usage_this_wave": summary["usage_this_wave"],
            "cumulative_usage": summary["cumulative_usage"],
        }
        ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
