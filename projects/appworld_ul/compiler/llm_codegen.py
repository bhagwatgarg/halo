"""Live-LLM WorldIR / TaskPlanIR generation orchestrator with iterative compiler repair loops."""

import json
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST, validate_world_ir
from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.perturbations import PerturbationConflictError, apply_perturbations
from projects.appworld_ul.compiler.pool import CompiledAppPool
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import (
    LLMClient,
    extract_json_dict,
    hydrate_db_prose_6b,
    phrase_knowledge_6c,
    write_prompt_6a,
)
from projects.appworld_ul.compiler.schema import (
    ALL_API_MESSINESS,
    ALL_ERROR_DIALECTS,
    ALL_PAGE_SIZES,
    ALL_RESPONSE_DIALECTS,
    CompiledTaskSpec,
    PerturbationOp,
    TaskPlanIR,
    WorkflowArchetype,
    WorldIR,
)
from projects.appworld_ul.compiler.workflows import WorkflowCompileError, compile_task_plan


def _summarize_world_for_planner(world_ir: WorldIR) -> dict[str, Any]:
    """Build a compact grounded view of ``world_ir`` for TaskPlanIR generation (Call #2)."""
    apps_summary: list[dict[str, Any]] = []
    for app in world_ir.apps:
        tables_info = []
        for tbl in app.tables:
            tables_info.append(
                {
                    "name": tbl.name,
                    "primary_key": tbl.primary_key,
                    "owner_column": tbl.owner_column,
                    "columns": [
                        {"name": c.name, "col_type": c.col_type, "foreign_key": c.foreign_key} for c in tbl.columns
                    ],
                    "prose_columns": list(tbl.prose_columns),
                    "prose_embedded_fields": list(tbl.prose_embedded_fields),
                    "sample_pks": [r.get(tbl.primary_key) for r in tbl.seed_rows[:3]],
                    "row_count": len(tbl.seed_rows),
                }
            )
        sms_info = [
            {
                "name": sm.name,
                "table": sm.table,
                "status_column": sm.status_column,
                "initial_states": list(sm.initial_states),
                "terminal_states": list(sm.terminal_states),
                "transitions": [
                    {"action": tr.action_name, "from": tr.from_state, "to": tr.to_state} for tr in sm.transitions
                ],
            }
            for sm in app.state_machines
        ]
        eps_info = [
            {
                "name": ep.name,
                "kind": ep.kind,
                "table": ep.table,
                "action_name": ep.action_name,
                "filterable_columns": list(ep.filterable_columns),
                "required_fields": list(ep.required_fields),
            }
            for ep in app.endpoints
        ]
        apps_summary.append(
            {
                "name": app.name,
                "description": app.description,
                "tables": tables_info,
                "state_machines": sms_info,
                "endpoints": eps_info,
            }
        )
    return {
        "world_id": world_ir.world_id,
        "domain": world_ir.domain,
        "world_now": world_ir.world_now,
        "naming_style": world_ir.naming_style,
        "apps": apps_summary,
    }


def _default_axes(seed: int) -> dict[str, Any]:
    return {
        "response_dialect": ALL_RESPONSE_DIALECTS[seed % len(ALL_RESPONSE_DIALECTS)],
        "error_dialect": ALL_ERROR_DIALECTS[(seed // 4) % len(ALL_ERROR_DIALECTS)],
        "api_messiness": ALL_API_MESSINESS[(seed // 16) % len(ALL_API_MESSINESS)],
        "page_size": ALL_PAGE_SIZES[(seed // 64) % len(ALL_PAGE_SIZES)],
        "naming_style": "camelCase" if (seed % 2 == 1) else "snake_case",
        "id_style": ("prefixed", "numeric", "slug")[seed % 3],
    }


def generate_world_ir(
    llm: LLMClient,
    *,
    domain_hint: str = "operations",
    axes: dict[str, Any] | None = None,
    avoid_names: Sequence[str] = (),
    avoid_endpoints: Sequence[str] = (),
    enforce_app_count: bool = True,
    min_apps: int = 3,
    max_apps: int = 5,
    run_runtime_smoke: bool = True,
    max_attempts: int = 3,
) -> WorldIR:
    """Prompt an ``LLMClient`` for a ``WorldIR`` JSON and iteratively repair against ``validate_world_ir``."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1.")
    target_axes = dict(axes) if axes is not None else _default_axes(0)
    sys_msg = (
        "You are Call #1 of the AppWorld-UL v2 World Compiler. Synthesize a complete, self-consistent "
        "WorldIR JSON object (schema_version='v2') with realistic apps, typed SQLite tables, seed rows, "
        "StateMachineIR lifecycles, and Tier-1 endpoints. NEVER use banned AppWorld app names, NEVER allow "
        "generic create/update endpoints to bypass StateMachineIR.status_column, and wire every transition "
        "through state_transition endpoints. Output one valid JSON object matching WorldIR."
    )
    previous_errors: list[dict[str, Any]] = []
    for attempt in range(1, max_attempts + 1):
        req_payload: dict[str, Any] = {
            "stage": "1_WORLD_IR_GEN",
            "attempt": attempt,
            "max_attempts": max_attempts,
            "domain_hint": domain_hint,
            "axes": target_axes,
            "app_count_range": [min_apps, max_apps] if enforce_app_count else None,
            "banned_names": sorted(set(APPWORLD_BANLIST) | set(avoid_names)),
            "avoid_endpoints": list(avoid_endpoints),
            "previous_errors": previous_errors,
        }
        raw_text = llm.complete(
            system=sys_msg,
            user=json.dumps(req_payload, ensure_ascii=False, sort_keys=True),
            json_mode=True,
        )
        try:
            raw_dict = extract_json_dict(raw_text)
            world_ir = WorldIR.model_validate(raw_dict)
        except (ValueError, ValidationError) as exc:
            previous_errors = [{"code": "SCHEMA_OR_JSON_ERROR", "path": "world", "message": str(exc)}]
            continue

        report = validate_world_ir(
            world_ir,
            avoid_names=tuple(avoid_names),
            avoid_endpoints=tuple(avoid_endpoints),
            enforce_app_count=enforce_app_count,
            min_apps=min_apps,
            max_apps=max_apps,
            run_runtime_smoke=run_runtime_smoke,
        )
        if report.ok:
            return world_ir
        previous_errors = [{"code": i.code, "path": i.path, "message": i.message} for i in report.issues]

    raise RuntimeError(
        f"generate_world_ir failed after {max_attempts} attempts for domain_hint={domain_hint!r}: {previous_errors}"
    )


def generate_task_plan_ir(
    llm: LLMClient,
    world_ir: WorldIR,
    *,
    archetype: WorkflowArchetype = "W1_multi_hop_join_mutate",
    ul_slots: Sequence[PerturbationOp] = (),
    seed: int = 0,
    op_params: dict[str, Any] | None = None,
    validate_proof_gate: bool = True,
    max_attempts: int = 3,
) -> TaskPlanIR:
    """Prompt an ``LLMClient`` for a ``TaskPlanIR`` grounded in ``world_ir`` and repair via Proof Gate."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1.")
    world_summary = _summarize_world_for_planner(world_ir)
    sys_msg = (
        "You are Call #2 of the AppWorld-UL v2 World Compiler. Given the compiled WorldIR schema and "
        "live endpoints below, synthesize a grounded TaskPlanIR JSON using only real apps, tables, columns, "
        "and endpoints from world_summary. Output one valid JSON object matching TaskPlanIR."
    )
    previous_errors: list[dict[str, Any]] = []
    for attempt in range(1, max_attempts + 1):
        req_payload: dict[str, Any] = {
            "stage": "2_TASK_PLAN_IR_GEN",
            "attempt": attempt,
            "max_attempts": max_attempts,
            "archetype": archetype,
            "ul_slots": list(ul_slots),
            "world_summary": world_summary,
            "previous_errors": previous_errors,
        }
        raw_text = llm.complete(
            system=sys_msg,
            user=json.dumps(req_payload, ensure_ascii=False, sort_keys=True),
            json_mode=True,
        )
        try:
            raw_dict = extract_json_dict(raw_text)
            plan = TaskPlanIR.model_validate(raw_dict)
            base = compile_task_plan(world_ir, plan)
            cand = apply_perturbations(base, ul_slots, seed=seed, op_params=op_params)
            if validate_proof_gate:
                gate = run_proof_gate(cand)
                if not gate.passed:
                    previous_errors = [
                        {"code": "PROOF_GATE_FAILED", "path": "proof_gate", "message": "; ".join(gate.failures)}
                    ]
                    continue
            return plan
        except (ValueError, ValidationError, WorkflowCompileError, PerturbationConflictError) as exc:
            previous_errors = [{"code": "PLAN_COMPILE_ERROR", "path": "task_plan", "message": str(exc)}]

    raise RuntimeError(
        f"generate_task_plan_ir failed after {max_attempts} attempts for world={world_ir.world_id!r}: "
        f"{previous_errors}"
    )


def compile_world_and_tasks_pipeline(
    llm: LLMClient,
    *,
    domain_hints: Sequence[str] = ("operations",),
    num_worlds: int | None = None,
    tasks_per_world: int = 1,
    archetypes: Sequence[WorkflowArchetype] = ("W1_multi_hop_join_mutate",),
    ul_op_schedules: Sequence[Sequence[PerturbationOp]] = ((),),
    pool: CompiledAppPool | None = None,
    distractor_count: int = 0,
    seed: int = 42,
    split: str = "train_synth",
    axes_list: Sequence[dict[str, Any]] | None = None,
    avoid_names: Sequence[str] = (),
    avoid_endpoints: Sequence[str] = (),
    enforce_app_count: bool = True,
    max_attempts: int = 3,
    prose_llm: LLMClient | None = None,
) -> list[CompiledTaskSpec]:
    """Run the end-to-end v2 LLM compiler pipeline from domain hints through Proof Gate, 6A/6B/6C, and Linter."""
    active_prose_llm = prose_llm if prose_llm is not None else llm
    world_count = num_worlds if num_worlds is not None else len(domain_hints)
    active_pool = pool if pool is not None else CompiledAppPool()
    compiled_tasks: list[CompiledTaskSpec] = []

    for w_idx in range(world_count):
        domain_hint = domain_hints[w_idx % len(domain_hints)]
        axes = dict(axes_list[w_idx % len(axes_list)]) if axes_list else _default_axes(seed + w_idx)
        world_ir = generate_world_ir(
            llm,
            domain_hint=domain_hint,
            axes=axes,
            avoid_names=avoid_names,
            avoid_endpoints=avoid_endpoints,
            enforce_app_count=enforce_app_count,
            max_attempts=max_attempts,
        )
        pre_6b = world_ir.model_copy(deep=True)
        post_6b = hydrate_db_prose_6b(world_ir, active_prose_llm)
        active_pool.register_world(post_6b)

        if distractor_count > 0:
            mounted_world, borrowed = active_pool.mount_onto_world(
                post_6b,
                count=distractor_count,
                seed=seed + w_idx * 17,
                include_near_neighbor=True,
                inject_decoy_record=True,
            )
        else:
            mounted_world, borrowed = post_6b, ()

        for t_idx in range(tasks_per_world):
            arch = archetypes[t_idx % len(archetypes)]
            ops = tuple(ul_op_schedules[t_idx % len(ul_op_schedules)])
            task_seed = seed + w_idx * 100 + t_idx * 7
            plan = generate_task_plan_ir(
                llm,
                mounted_world,
                archetype=arch,
                ul_slots=ops,
                seed=task_seed,
                validate_proof_gate=True,
                max_attempts=max_attempts,
            )
            base = compile_task_plan(mounted_world, plan)
            cand = apply_perturbations(
                base,
                ops,
                seed=task_seed,
                split=split,
                borrowed_distractors=borrowed,
                doc_shuffle_seed=task_seed + 11,
            )
            gate = run_proof_gate(cand)
            if not gate.passed:
                raise RuntimeError(f"Proof gate failed on {cand.task_id}: {gate.failures}")
            prompt_text = write_prompt_6a(cand.coarse_prompt, active_prose_llm)
            verifier_summary = {
                "expect_zero_mutations": cand.verifier.expect_zero_mutations,
                "expect_infeasible_report": cand.verifier.expect_infeasible_report,
            }
            k_allowed_phrased = phrase_knowledge_6c(prompt_text, verifier_summary, cand.k_allowed, active_prose_llm)
            k_prohib_phrased = phrase_knowledge_6c(prompt_text, verifier_summary, cand.k_prohibited, active_prose_llm)
            final_task = cand.model_copy(
                update={
                    "prompt": prompt_text,
                    "k_allowed": k_allowed_phrased,
                    "k_prohibited": k_prohib_phrased,
                }
            )
            lint = lint_compiled_task(
                final_task,
                pre_6b_world_ir=pre_6b,
                post_6b_world_ir=post_6b,
                rerun_oracle=True,
            )
            if not lint.ok:
                raise RuntimeError(
                    f"Linter rejected {final_task.task_id}: {[f'{i.code}: {i.message}' for i in lint.issues]}"
                )
            compiled_tasks.append(final_task)

    return compiled_tasks
