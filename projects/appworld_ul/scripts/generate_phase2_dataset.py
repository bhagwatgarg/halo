#!/usr/bin/env python
"""Phase 2 scheduled dataset generator with t=2 distribution control, UserSim checks, and Arrow/Halo verification."""

import argparse
import json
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
    build_wave1_stress_schedule,
    build_wave4_verify_schedule,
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
    CallBudgetTracker,
    resolve_provider_config,
)
from projects.appworld_ul.compiler.runtime import (  # noqa: E402
    compiled_spec_to_perturbed_task_spec,
    export_arrow_jsonl,
    load_arrow_jsonl,
)
from projects.appworld_ul.compiler.schema import CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.compiler.workflows import WorkflowCompileError, compile_task_plan  # noqa: E402
from projects.appworld_ul.halo_env import AppWorldULSyntheticEnvironment  # noqa: E402
from projects.appworld_ul.user_sim.simulator import OpenAICompatibleUserBackend  # noqa: E402

DEFAULT_PHASE2_DIR = Path(__file__).resolve().parents[1] / ".cache" / "phase2_bughunt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 scheduled AppWorld-UL v2 generation, live UserSim checks, and Halo/Arrow verification."
    )
    parser.add_argument(
        "--wave", default="wave1", help="Wave label (wave1 runs targeted stress schedule; others use t=2 scheduler)."
    )
    parser.add_argument("--num-worlds", type=int, default=4, help="Number of worlds to generate.")
    parser.add_argument("--tasks-per-world", type=int, default=5, help="Task slots per world.")
    parser.add_argument(
        "--synthetic-ratio", type=float, default=0.80, help="Target fraction of purely synthetic worlds."
    )
    parser.add_argument("--provider", default=None, help="Provider name from configs/providers.yaml.")
    parser.add_argument("--model", default=None, help="Override LLM model.")
    parser.add_argument("--fallback-provider", default=None, help="Optional fallback provider override.")
    parser.add_argument("--provider-config", type=Path, default=None, help="Optional providers.yaml override.")
    parser.add_argument("--secrets-dir", type=str, default=None, help="Colon/comma-separated secrets dir list.")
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
    parser.add_argument("--max-calls", type=int, default=350, help="Hard cumulative API call cap.")
    parser.add_argument(
        "--usersim-reserve-calls",
        type=int,
        default=15,
        help="Minimum calls reserved at the end of a wave for live UserSim sanity checks.",
    )
    parser.add_argument("--max-total-tokens", type=int, default=1_500_000, help="Hard cumulative token cap.")
    parser.add_argument("--max-cost-usd", type=float, default=1.50, help="Hard cumulative USD cap.")
    parser.add_argument("--max-attempts", type=int, default=3, help="Max repair attempts per WorldIR / TaskPlanIR.")
    parser.add_argument("--seed", type=int, default=2025, help="Deterministic RNG seed.")
    parser.add_argument("--split", default="train_phase2", help="Split tag written into generated tasks.")
    parser.add_argument("--reset-ledger", action="store_true", help="Reset cumulative budget ledger before running.")
    return parser.parse_args()


def _load_ledger(path: Path, reset: bool) -> dict[str, Any]:
    if not reset and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "cumulative": {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
        },
        "waves": {},
    }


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
        q1_item = next(k for k in ps.knowledge_set if not k.depends_on_id)
        q2_item = next(k for k in ps.knowledge_set if k.depends_on_id == q1_item.item_id)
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
            lambda ps: f"Please confirm which candidates to include: {' or '.join(ps.confirmation_rules[0].required_evidence_tokens)}?",
        ),
        (
            "C3_cross_app_discrepancy",
            "C3_discrepancy_confirm",
            lambda ps: f"Please confirm resolving the {ps.confirmation_rules[0].required_evidence_tokens[0]} discrepancy.",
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
    out_dir = Path(args.out_dir)
    wave_dir = out_dir / args.wave
    wave_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "budget_ledger.json"
    ledger = _load_ledger(ledger_path, reset=args.reset_ledger)
    cum = ledger["cumulative"]

    budget = CallBudgetTracker(
        max_calls=args.max_calls,
        max_total_tokens=args.max_total_tokens,
        max_cost_usd=args.max_cost_usd,
        initial_calls=int(cum["calls"]),
        initial_prompt_tokens=int(cum["prompt_tokens"]),
        initial_completion_tokens=int(cum["completion_tokens"]),
        initial_cost_usd=float(cum["estimated_cost_usd"]),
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

    bp_payload = json.loads(Path(args.blueprints).read_text(encoding="utf-8"))
    all_bps = [blueprint_to_domain_grounding(c) for c in bp_payload.get("blueprints", [])]

    prior_records = _load_existing_wave_records(out_dir, exclude_wave=args.wave)
    if args.wave == "wave1":
        world_schedules = build_wave1_stress_schedule(seed=args.seed)[: args.num_worlds]
    elif args.wave == "wave4_verify":
        world_schedules = build_wave4_verify_schedule(seed=args.seed)[: args.num_worlds]
    else:
        scheduler = Phase2DistributionScheduler(
            seed=args.seed + 1000,
            synthetic_ratio=args.synthetic_ratio,
            blueprints=all_bps,
        )
        if prior_records:
            scheduler.observe_records(prior_records)
        world_schedules = scheduler.schedule_batch(args.num_worlds, tasks_per_world=args.tasks_per_world)

    funnel = PipelineFunnelMetrics()
    pool = CompiledAppPool()
    compiled_entries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    usersim_results: list[dict[str, Any]] = []
    prompt_cache: dict[tuple[Any, ...], str] = {}

    try:
        for wspec in world_schedules:
            if budget.max_calls is not None and budget.calls > budget.max_calls - args.usersim_reserve_calls - 5:
                errors.append(
                    {
                        "world_idx": str(wspec.world_index),
                        "stage": "BUDGET_RESERVE",
                        "error": f"Stopped cleanly before world {wspec.world_index} to preserve UserSim call reserve ({budget.calls}/{budget.max_calls}).",
                    }
                )
                break
            try:
                world_ir = generate_world_ir(
                    codegen_llm,
                    domain_hint=wspec.domain_hint,
                    axes=wspec.axes,
                    max_attempts=args.max_attempts,
                    blueprint=wspec.blueprint,
                    funnel=funnel,
                    seed=wspec.seed,
                    world_features=wspec.world_features,
                )
                pre_6b = world_ir.model_copy(deep=True)
                funnel.prose_6b_attempted += 1
                post_6b = hydrate_db_prose_6b(world_ir, prose_llm)
                funnel.prose_6b_passed += 1
                pool.register_world(post_6b)

                if len(pool.list_entries()) > len(post_6b.apps):
                    mounted_world, borrowed = pool.mount_onto_world(
                        post_6b,
                        count=1,
                        seed=wspec.seed + 17,
                        include_near_neighbor=True,
                        inject_decoy_record=True,
                    )
                else:
                    mounted_world, borrowed = post_6b, ()
            except BudgetExceededError as exc:
                errors.append({"world_idx": str(wspec.world_index), "stage": "WORLD_GEN", "error": str(exc)})
                break
            except Exception as exc:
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
                task_seed = wspec.seed + slot.slot_index * 7
                try:
                    slot_tasks = _compile_slot_candidates(
                        llm=codegen_llm,
                        prose_llm=prose_llm,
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
                        compiled_entries.append({"task": st, "source_mode": wspec.source_mode})
                except BudgetExceededError as exc:
                    errors.append(
                        {"world_idx": str(wspec.world_index), "stage": f"SLOT_{slot.slot_index}", "error": str(exc)}
                    )
                    break
                except (WorkflowCompileError, PerturbationConflictError, ValueError, RuntimeError) as exc:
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
            rec = {
                "task": t.model_dump(),
                "lint_ok": lint.ok,
                "proof_ok": True,
                "source_mode": entry["source_mode"],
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
        failovers = [*codegen_llm.failover_events, *prose_llm.failover_events, *user_backend.failover_events]

        summary = {
            "wave": args.wave,
            "provider": codegen_cfg.provider,
            "model": codegen_llm.model,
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
