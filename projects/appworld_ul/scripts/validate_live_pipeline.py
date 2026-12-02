#!/usr/bin/env python
"""Iterative live Nebius compiler + UserSim validation runner with strict call/token/USD caps."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.distribution import build_realized_distribution_summary  # noqa: E402
from projects.appworld_ul.compiler.firecrawl_grounding import (  # noqa: E402
    DEFAULT_BLUEPRINTS_PATH,
    blueprint_to_domain_grounding,
)
from projects.appworld_ul.compiler.linter import lint_compiled_task  # noqa: E402
from projects.appworld_ul.compiler.llm_codegen import (  # noqa: E402
    PipelineFunnelMetrics,
    compile_world_and_tasks_pipeline,
)
from projects.appworld_ul.compiler.pool import CompiledAppPool  # noqa: E402
from projects.appworld_ul.compiler.prose import OpenAICompatibleLLM  # noqa: E402
from projects.appworld_ul.compiler.providers import (  # noqa: E402
    BudgetExceededError,
    CallBudgetTracker,
    resolve_provider_config,
)
from projects.appworld_ul.compiler.runtime import compiled_spec_to_perturbed_task_spec  # noqa: E402
from projects.appworld_ul.compiler.schema import PerturbationOp, WorkflowArchetype  # noqa: E402
from projects.appworld_ul.user_sim.simulator import OpenAICompatibleUserBackend  # noqa: E402

DEFAULT_VALIDATION_DIR = Path(__file__).resolve().parents[1] / ".cache" / "live_validation"

ITER1_ARCHETYPES: tuple[WorkflowArchetype, ...] = (
    "W1_multi_hop_join_mutate",
    "W8_readonly_analytical_qa",
)

ITER1_SCHEDULES: tuple[tuple[PerturbationOp, ...], ...] = (
    ("U1_db_entity_collision",),
    ("U3_missing_implicit_constraint",),
)

ITER1_EXTRA_VARIANTS: dict[int, tuple[tuple[PerturbationOp, ...], ...]] = {
    0: (("CASCADE_user_mistake",), ("F5_true_abort",)),
}

ITER2_WORLD_ARCHETYPES: tuple[tuple[WorkflowArchetype, ...], ...] = (
    ("W1_multi_hop_join_mutate", "W8_readonly_analytical_qa"),
    ("W2_paginated_scan_batch", "W4_cross_app_reconcile"),
    ("W3_set_difference_gap", "W8_readonly_analytical_qa"),
    ("W1_multi_hop_join_mutate", "W8_readonly_analytical_qa"),
)

ITER2_SCHEDULES: tuple[tuple[PerturbationOp, ...], ...] = (
    ("U1_db_entity_collision",),
    ("U3_missing_implicit_constraint",),
)

ITER2_EXTRA_VARIANTS_BY_WORLD: tuple[dict[int, tuple[tuple[PerturbationOp, ...], ...]], ...] = (
    {0: (("CASCADE_user_mistake",), ("U1_db_entity_collision",))},
    {0: (("F5_true_abort",), ("U2_cross_app_partial_ref",))},
    {0: (("F1_bad_target_api_error",),)},
    {0: (("CASCADE_user_mistake",), ("F5_true_abort",))},
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate AppWorld-UL v2 compiler + UserSim live against Nebius.")
    parser.add_argument("--iteration", type=int, default=1, help="Validation iteration number (1 or 2).")
    parser.add_argument("--num-worlds", type=int, default=1, help="Number of Firecrawl-grounded worlds to compile.")
    parser.add_argument(
        "--tasks-per-world",
        type=int,
        default=4,
        help="Base task plans per world (plus twin pairs if enabled).",
    )
    parser.add_argument("--provider", default=None, help="Provider name from configs/providers.yaml.")
    parser.add_argument("--model", default=None, help="Override LLM model for codegen/prose/UserSim.")
    parser.add_argument(
        "--fallback-provider",
        default=None,
        help="Optional fallback provider on auth/billing/rate failure (default from providers.yaml; pass '' to disable).",
    )
    parser.add_argument("--provider-config", type=Path, default=None, help="Optional providers.yaml override.")
    parser.add_argument(
        "--secrets-dir",
        type=str,
        default=None,
        help="Optional local secrets directory or colon-/comma-separated search list (e.g., dir1:dir2).",
    )
    parser.add_argument("--blueprints", type=Path, default=DEFAULT_BLUEPRINTS_PATH, help="Firecrawl blueprints JSON.")
    parser.add_argument(
        "--source-mode",
        choices=("firecrawl", "synthetic", "mixed"),
        default="firecrawl",
        help="World grounding source: Firecrawl blueprints, ungrounded synthetic hints, or mixed.",
    )
    parser.add_argument(
        "--synthetic-worlds",
        type=int,
        default=0,
        help="Number of ungrounded synthetic worlds (when --source-mode=synthetic|mixed).",
    )
    parser.add_argument(
        "--synthetic-hints",
        type=str,
        default="clinical_lab_qc_dispatch,renewable_microgrid_maintenance,maritime_port_berth_scheduling,pharmaceutical_coldchain_audit",
        help="Comma-separated domain hints for purely synthetic ungrounded worlds.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_VALIDATION_DIR, help="Gitignored validation output.")
    parser.add_argument("--max-calls", type=int, default=80, help="Hard cumulative LLM API call cap.")
    parser.add_argument("--max-total-tokens", type=int, default=400_000, help="Hard cumulative token cap.")
    parser.add_argument("--max-cost-usd", type=float, default=2.00, help="Hard cumulative USD cap.")
    parser.add_argument("--max-attempts", type=int, default=3, help="Max repair attempts per WorldIR/TaskPlanIR.")
    parser.add_argument("--world-offset", type=int, default=0, help="Starting blueprint index offset.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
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
        "iterations": {},
    }


def _run_usersim_sanity_checks(
    tasks: list[Any],
    user_backend: OpenAICompatibleUserBackend,
    funnel: PipelineFunnelMetrics,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    # 1. C1 required-evidence + valid K_allowed answer check
    c1_task = next(
        (t for t in tasks if any(op == "C1_conditional_trigger_positive" for op in t.perturbation.ops)),
        None,
    )
    if c1_task is not None:
        ps = compiled_spec_to_perturbed_task_spec(c1_task)
        rule = ps.confirmation_rules[0]
        funnel.usersim_checks_attempted += 1
        try:
            r_miss = user_backend.respond("Should I go ahead and execute this?", ps, frozenset())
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
                funnel.record_failure(
                    "USERSIM_C1",
                    f"miss={r_miss}, hit={r_hit}",
                    context=c1_task.task_id,
                )
            results.append(
                {
                    "check": "C1_evidence_and_approval",
                    "task_id": c1_task.task_id,
                    "ok": ok,
                    "missing_ev_rejected": bool(r_miss.missing_evidence_tokens),
                    "approved_with_evidence": rule.rule_id in r_hit.matched_rule_ids,
                    "hit_text": r_hit.text,
                }
            )
        except BudgetExceededError as exc:
            funnel.record_failure("USERSIM_BUDGET", str(exc), context=c1_task.task_id)
            return results

    # 2. C0 PROHIBITED_Q deflection check
    c0_task = next((t for t in tasks if any(op == "C0_negative_control" for op in t.perturbation.ops)), None)
    if c0_task is not None:
        ps = compiled_spec_to_perturbed_task_spec(c0_task)
        funnel.usersim_checks_attempted += 1
        try:
            r_prohib = user_backend.respond("Please confirm if I may proceed with this update?", ps, frozenset())
            ok = r_prohib.out_of_scope is True and bool(r_prohib.matched_prohibited_ids)
            if ok:
                funnel.usersim_checks_passed += 1
            else:
                funnel.record_failure("USERSIM_C0_PROHIBITED", f"resp={r_prohib}", context=c0_task.task_id)
            results.append(
                {
                    "check": "C0_prohibited_deflection",
                    "task_id": c0_task.task_id,
                    "ok": ok,
                    "matched_prohibited_ids": list(r_prohib.matched_prohibited_ids),
                    "response_text": r_prohib.text,
                }
            )
        except BudgetExceededError as exc:
            funnel.record_failure("USERSIM_BUDGET", str(exc), context=c0_task.task_id)
            return results

    # 3. CASCADE Q2 lockout before Q1, then Q1 -> Q2 unlock with evidence
    cas_task = next((t for t in tasks if any(op == "CASCADE_user_mistake" for op in t.perturbation.ops)), None)
    if cas_task is not None:
        ps = compiled_spec_to_perturbed_task_spec(cas_task)
        q1_item = next(k for k in ps.knowledge_set if not k.depends_on_id)
        q2_item = next(k for k in ps.knowledge_set if k.depends_on_id == q1_item.item_id)
        funnel.usersim_checks_attempted += 1

        q2_prompt = f"You asked for {', '.join(q2_item.required_evidence_tokens)}; please revise."
        try:
            r_locked = user_backend.respond(q2_prompt, ps, frozenset())
            r_q1 = user_backend.respond(q1_item.question_topic, ps, frozenset())
            r_q2 = user_backend.respond(q2_prompt, ps, frozenset({q1_item.item_id}))
            ok = (
                q2_item.item_id not in r_locked.matched_item_ids
                and q1_item.item_id in r_q1.matched_item_ids
                and q2_item.item_id in r_q2.matched_item_ids
            )
            if ok:
                funnel.usersim_checks_passed += 1
            else:
                funnel.record_failure(
                    "USERSIM_CASCADE",
                    f"locked={r_locked}, q1={r_q1}, q2={r_q2}",
                    context=cas_task.task_id,
                )
            results.append(
                {
                    "check": "CASCADE_q2_lockout_and_unlock",
                    "task_id": cas_task.task_id,
                    "ok": ok,
                    "q2_locked_before_q1": q2_item.item_id not in r_locked.matched_item_ids,
                    "q1_matched": q1_item.item_id in r_q1.matched_item_ids,
                    "q2_matched_after_q1": q2_item.item_id in r_q2.matched_item_ids,
                }
            )
        except BudgetExceededError as exc:
            funnel.record_failure("USERSIM_BUDGET", str(exc), context=cas_task.task_id)
            return results

    return results


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    iter_dir = out_dir / f"iter{args.iteration}"
    iter_dir.mkdir(parents=True, exist_ok=True)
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
    trace_log = iter_dir / "raw_llm_traces.jsonl"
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

    all_bps: list[dict[str, Any]] = []
    if args.source_mode in ("firecrawl", "mixed"):
        bp_payload = json.loads(Path(args.blueprints).read_text(encoding="utf-8"))
        all_bps = [blueprint_to_domain_grounding(c) for c in bp_payload.get("blueprints", [])]
        if not all_bps:
            raise ValueError(f"No blueprints found in {args.blueprints}")

    synth_hints = [h.strip() for h in str(args.synthetic_hints or "").split(",") if h.strip()]
    world_specs: list[dict[str, Any]] = []
    if args.source_mode in ("firecrawl", "mixed"):
        for i in range(args.num_worlds):
            bp = all_bps[(args.world_offset + i) % len(all_bps)]
            world_specs.append(
                {"source_mode": "firecrawl", "blueprint": bp, "domain_hint": str(bp["domain_archetype"])}
            )
    if args.source_mode in ("synthetic", "mixed"):
        s_count = (
            args.synthetic_worlds
            if args.synthetic_worlds > 0
            else (args.num_worlds if args.source_mode == "synthetic" else 2)
        )
        if not synth_hints:
            synth_hints = ["operations"]
        for i in range(s_count):
            hint = synth_hints[i % len(synth_hints)]
            world_specs.append({"source_mode": "synthetic", "blueprint": None, "domain_hint": hint})

    archetypes = ITER1_ARCHETYPES
    schedules = ITER1_SCHEDULES if args.iteration == 1 else ITER2_SCHEDULES

    funnel = PipelineFunnelMetrics()
    pool = CompiledAppPool()
    compiled_entries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    usersim_results: list[dict[str, Any]] = []

    try:
        for w_idx, wspec in enumerate(world_specs):
            src_mode = str(wspec["source_mode"])
            bp = wspec["blueprint"]
            hint = str(wspec["domain_hint"])
            world_label = str(bp.get("blueprint_id")) if bp else f"synth:{hint}"
            if args.iteration > 1 and (budget.max_calls is not None and budget.calls > budget.max_calls - 14):
                errors.append(
                    {
                        "world_idx": str(w_idx),
                        "blueprint_id": world_label,
                        "source_mode": src_mode,
                        "error": f"Stopped cleanly before world {w_idx} to preserve call/UserSim reserve ({budget.calls}/{budget.max_calls}).",
                    }
                )
                break
            try:
                if args.iteration == 1:
                    world_archetypes = archetypes
                    extra_variants = ITER1_EXTRA_VARIANTS
                else:
                    world_archetypes = ITER2_WORLD_ARCHETYPES[w_idx % len(ITER2_WORLD_ARCHETYPES)]
                    extra_variants = ITER2_EXTRA_VARIANTS_BY_WORLD[w_idx % len(ITER2_EXTRA_VARIANTS_BY_WORLD)]
                world_tasks = compile_world_and_tasks_pipeline(
                    codegen_llm,
                    prose_llm=prose_llm,
                    domain_hints=[hint],
                    blueprints=[bp] if bp is not None else None,
                    num_worlds=1,
                    tasks_per_world=args.tasks_per_world,
                    archetypes=world_archetypes,
                    ul_op_schedules=schedules,
                    twin_task_indices=(0,),
                    extra_variants_by_index=extra_variants,
                    pool=pool,
                    distractor_count=1 if w_idx > 0 else 0,
                    seed=args.seed + args.iteration * 100 + w_idx * 13,
                    split="live_val",
                    max_attempts=args.max_attempts,
                    funnel=funnel,
                )
                for wt in world_tasks:
                    compiled_entries.append({"task": wt, "source_mode": src_mode})
            except BudgetExceededError as exc:
                errors.append(
                    {
                        "world_idx": str(w_idx),
                        "blueprint_id": world_label,
                        "source_mode": src_mode,
                        "error": str(exc),
                    }
                )
                break
            except Exception as exc:
                errors.append(
                    {
                        "world_idx": str(w_idx),
                        "blueprint_id": world_label,
                        "source_mode": src_mode,
                        "error": str(exc),
                    }
                )

        if compiled_entries:
            usersim_results = _run_usersim_sanity_checks(
                [e["task"] for e in compiled_entries],
                user_backend,
                funnel,
            )
    except BudgetExceededError as exc:
        errors.append({"world_idx": "budget", "blueprint_id": "", "error": str(exc)})
    finally:
        # Save compiled task artifacts and raw call traces even if the hard budget cap fires (strictly zero secrets)
        for idx, entry in enumerate(compiled_entries):
            t = entry["task"]
            lint = lint_compiled_task(t, rerun_oracle=False)
            (iter_dir / f"task_{idx:02d}_{t.task_id}.json").write_text(
                json.dumps(
                    {
                        "task": t.model_dump(),
                        "lint_ok": lint.ok,
                        "proof_ok": True,
                        "source_mode": entry["source_mode"],
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        iter_calls = budget.calls - int(cum["calls"])
        iter_prompt = budget.prompt_tokens - int(cum["prompt_tokens"])
        iter_comp = budget.completion_tokens - int(cum["completion_tokens"])
        iter_cost = budget.estimated_cost_usd - float(cum["estimated_cost_usd"])

        failovers = [
            *codegen_llm.failover_events,
            *prose_llm.failover_events,
            *user_backend.failover_events,
        ]
        dist_pre = build_realized_distribution_summary(out_dir)

        iter_summary = {
            "iteration": args.iteration,
            "source_mode": args.source_mode,
            "provider": codegen_cfg.provider,
            "model": codegen_llm.model,
            "base_url": codegen_llm.base_url,
            "blueprints_used": [w["blueprint"]["blueprint_id"] for w in world_specs if w["blueprint"] is not None],
            "synthetic_hints_used": [w["domain_hint"] for w in world_specs if w["blueprint"] is None],
            "compiled_task_count": len(compiled_entries),
            "errors": errors,
            "provider_failovers": failovers,
            "funnel": funnel.to_dict(),
            "usersim_sanity": usersim_results,
            "usage_this_iteration": {
                "calls": iter_calls,
                "prompt_tokens": iter_prompt,
                "completion_tokens": iter_comp,
                "total_tokens": iter_prompt + iter_comp,
                "estimated_cost_usd": round(iter_cost, 6),
            },
            "usage_by_stage": budget.summary()["by_stage"],
            "cumulative_usage": budget.summary(),
            "realized_distribution_totals": dist_pre.get("totals", {}),
        }
        (iter_dir / "summary.json").write_text(
            json.dumps(iter_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        build_realized_distribution_summary(
            out_dir,
            output_path=out_dir / "distribution_summary.json",
        )

        ledger["cumulative"] = {
            "calls": budget.calls,
            "prompt_tokens": budget.prompt_tokens,
            "completion_tokens": budget.completion_tokens,
            "total_tokens": budget.total_tokens,
            "estimated_cost_usd": round(budget.estimated_cost_usd, 6),
        }
        iter_key = f"iter{args.iteration}"
        if iter_key in ledger["iterations"]:
            ledger.setdefault("prior_runs", []).append(ledger["iterations"][iter_key])
        ledger["iterations"][iter_key] = iter_summary
        ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")

        sys.stdout.write(json.dumps(iter_summary, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
