"""Live-LLM WorldIR / TaskPlanIR generation orchestrator with iterative compiler repair loops."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST, validate_world_ir
from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.perturbations import (
    PerturbationConflictError,
    apply_perturbations,
    build_counterfactual_twins,
)
from projects.appworld_ul.compiler.pool import CompiledAppPool
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import (
    LLMClient,
    extract_json_dict,
    hydrate_db_prose_6b,
    phrase_knowledge_6c,
    write_prompt_6a,
)
from projects.appworld_ul.compiler.providers import BudgetExceededError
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
from projects.appworld_ul.compiler.secrets import SecretNotFoundError
from projects.appworld_ul.compiler.workflows import WorkflowCompileError, compile_task_plan


@dataclass
class PipelineFunnelMetrics:
    """Per-stage pass/fail funnel telemetry across live compiler & validation iterations."""

    worlds_attempted: int = 0
    worlds_schema_valid: int = 0
    worlds_consistency_passed: int = 0
    prose_6b_attempted: int = 0
    prose_6b_passed: int = 0
    plans_attempted: int = 0
    plans_compiled: int = 0
    plans_proof_gate_passed: int = 0
    prose_6a_attempted: int = 0
    prose_6a_passed: int = 0
    prose_6c_attempted: int = 0
    prose_6c_passed: int = 0
    linter_attempted: int = 0
    linter_passed: int = 0
    usersim_checks_attempted: int = 0
    usersim_checks_passed: int = 0
    failure_events: list[dict[str, Any]] = field(default_factory=list)

    def record_failure(self, stage: str, detail: str, *, context: str = "") -> None:
        self.failure_events.append({"stage": stage, "context": context, "detail": detail[:600]})

    def to_dict(self) -> dict[str, Any]:
        return {
            "worlds_attempted": self.worlds_attempted,
            "worlds_schema_valid": self.worlds_schema_valid,
            "worlds_consistency_passed": self.worlds_consistency_passed,
            "prose_6b_attempted": self.prose_6b_attempted,
            "prose_6b_passed": self.prose_6b_passed,
            "plans_attempted": self.plans_attempted,
            "plans_compiled": self.plans_compiled,
            "plans_proof_gate_passed": self.plans_proof_gate_passed,
            "prose_6a_attempted": self.prose_6a_attempted,
            "prose_6a_passed": self.prose_6a_passed,
            "prose_6c_attempted": self.prose_6c_attempted,
            "prose_6c_passed": self.prose_6c_passed,
            "linter_attempted": self.linter_attempted,
            "linter_passed": self.linter_passed,
            "usersim_checks_attempted": self.usersim_checks_attempted,
            "usersim_checks_passed": self.usersim_checks_passed,
            "failure_count": len(self.failure_events),
            "failure_events": list(self.failure_events),
        }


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
                        {
                            "name": c.name,
                            "col_type": c.col_type,
                            "enum_values": list(c.enum_values),
                            "foreign_key": c.foreign_key,
                        }
                        for c in tbl.columns
                    ],
                    "prose_columns": list(tbl.prose_columns),
                    "prose_embedded_fields": list(tbl.prose_embedded_fields),
                    "sample_pks": [r.get(tbl.primary_key) for r in tbl.seed_rows[:5]],
                    "sample_rows": [dict(r) for r in tbl.seed_rows[:4]],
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
                "search_columns": list(ep.search_columns),
                "required_fields": list(ep.required_fields),
                "writable_fields": list(ep.writable_fields),
            }
            for ep in app.endpoints
        ]
        apps_summary.append(
            {
                "name": app.name,
                "description": app.description,
                "requires_login": app.requires_login,
                "tables": tables_info,
                "state_machines": sms_info,
                "endpoints": eps_info,
            }
        )
    return {
        "world_id": world_ir.world_id,
        "domain": world_ir.domain,
        "world_now": world_ir.world_now,
        "owner_email": world_ir.owner_profile.email,
        "naming_style": world_ir.naming_style,
        "response_dialect": world_ir.response_dialect,
        "page_size": world_ir.page_size,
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


_WORLD_IR_SYSTEM_MSG = (
    "You are Call #1 of the AppWorld-UL v2 World Compiler. Output ONE COMPACT single-line minified JSON object "
    "(NO pretty-printing newlines/indentation) matching WorldIR (schema_version='v2', extra keys FORBIDDEN).\n"
    "Exact WorldIR fields:\n"
    "  schema_version='v2', world_id, domain, domain_tags (list[str]), world_now (ISO-8601 with tz offset e.g. '2025-07-14T16:20:00-04:00'), "
    "owner_profile {name, email, handle, role, timezone}, response_dialect, error_dialect, api_messiness, page_size (int in [3,5,8,10]), "
    "naming_style ('snake_case'|'camelCase'), id_style ('prefixed'|'numeric'|'slug'), apps (3 compact AppIR items).\n"
    "Exact AppIR fields: {name, description, domain_tags, requires_login (bool), tables (1-2 concise tables/app), state_machines, endpoints}.\n"
    "Exact ColumnIR: {name, col_type ('str'|'int'|'float'|'bool'|'datetime'|'enum'), nullable (bool), enum_values ([] unless enum; NEVER null), foreign_key (null or 'table.col'|'app.table.col'), default}.\n"
    "Exact TableIR: {name, primary_key, columns (5-7 concise columns), owner_column ('owner_email' or null), prose_columns ([] on normal tables, or ['description'] on AT MOST 1 table across all apps), prose_embedded_fields ([] unless needed on that 1 prose table), prose_target_column (null unless prose_columns is non-empty), seed_rows (3 compact rows)}.\n"
    "Exact StateMachineIR: {name, table, status_column (must match enum column), states, initial_states, terminal_states, "
    "transitions: [{from_state, to_state, action_name, allow_self_loop: false, guards: [], delta: [], also_update: [], emit_row: [], idempotent: false}]}.\n"
    "CRITICAL TYPE RULES: NEVER output null for list/str fields unless nullable (table='', enum_values=[], filterable_columns=[], required_fields=[], optional_fields=[], writable_fields=[]). "
    "TransitionRule.guards, delta, also_update, emit_row MUST be JSON lists [] (NEVER strings like ['amount > 0'], NEVER dicts {}, NEVER bools, NEVER null).\n"
    "Exact EndpointIR: {name, kind ('login'|'list_paginated'|'search'|'get_by_id'|'aggregate_compute'|'create'|'update'|'delete'|'state_transition'), "
    "description, table ('' for login), requires_auth, filterable_columns, search_columns, required_fields, optional_fields, writable_fields, state_machine, action_name}.\n"
    "Keep endpoints compact: include ONLY login, list_paginated, get_by_id (and search/create/state_transition where needed).\n"
    "Mandatory consistency invariants:\n"
    "1. NEVER use any name in banned_names. Include 3 realistic enterprise apps (or min..max in app_count_range).\n"
    "2. Every table has >= 3 seed_rows; every StateMachine table MUST have >= 2 seed_rows in an initial (non-terminal) state as negative-control siblings; primary actionable tables MUST have a string label column (title/subject/name) AND a non-negative numeric metric column (amount/total/price/fee/stock/qty).\n"
    "3. All historical dates (created_at, updated_at, sent_at) <= world_now, and created_at <= updated_at <= scheduled_at.\n"
    "4. All foreign_key values must exist in target seed_rows, with matching owner_email. Cross-app foreign keys MUST use 'app.table.col' (never omit 'app.' when referencing another app's table).\n"
    "5. Every AppIR MUST have a 'login' endpoint, plus list_paginated/get_by_id read endpoints for every table so all columns are read-visible.\n"
    "6. Every non-self transition in StateMachineIR MUST be wired to a 'state_transition' endpoint with matching state_machine, table, and action_name. "
    "Every non-terminal state MUST have an outgoing non-self transition reaching a terminal state; terminal states MUST have NO outgoing non-self transitions. "
    "Include ALL final/end states (e.g. 'paid', 'closed', 'completed', 'resolved', 'void', 'cancelled') in terminal_states so no final state triggers DEADLOCK_STATE.\n"
    "7. NEVER create an 'update' endpoint that exposes status_column or omits writable_fields on a StateMachine table, and NEVER expose status_column in 'create' without a status_in validator restricting to initial_states.\n"
    "8. Leave prose_columns=[] and prose_embedded_fields=[] on normal tables; ONLY set prose_columns=['description'] on AT MOST 1 table across the entire world (putting '<FILL_PROSE>' on 1 row, and ensuring any prose_embedded_fields also exist in columns)."
)

_TASK_PLAN_SYSTEM_MSG = (
    "You are Call #2 of the AppWorld-UL v2 World Compiler. Given world_summary and target archetype, output ONE valid JSON object matching TaskPlanIR "
    "(extra keys are FORBIDDEN).\n"
    "Exact TaskPlanIR fields:\n"
    "  plan_id (str), archetype (exact requested string), primary_apps (list[str]), target_table (str), target_pk (str PK value of the target row e.g. '1' or 'INV-101', NOT column name), "
    "ul_slots (list, keep empty []), summary_goal (natural 1-sentence base goal without UL hints), steps (list[PlanStepIR]).\n"
    "Exact PlanStepIR fields: {step_id, op, app, endpoint, table, params, depends_on}.\n"
    "Closed DSL step ops & exact params:\n"
    "  - login: app='<app>', params={}\n"
    "  - scan_all: app='<app>', endpoint='<list_paginated|search ep>', params={'out_var': 'rows_v', 'filter': {}}\n"
    "  - filter: params={'in_var': 'rows_v', 'out_var': 'picked', 'where': {'<pk_or_col>': '<exact_val_from_sample_rows>'}}\n"
    "  - set_diff: params={'out_var': 'diff_v', 'left_var': '...', 'right_var': '...', 'left_key': '...', 'right_key': '...'}\n"
    "  - aggregate: params={'out_var': 'agg_v', 'in_var': '...', 'mode': 'count'|'sum'|'reconcile_diff', 'field': '...', 'other_var': '...' (required for reconcile_diff), 'other_field': '...'}\n"
    "  - parse_prose: params={'in_var': '...', 'out_var': 'parsed_v', 'prose_column': 'body', 'patterns': {'field': 'regex_with_1_group'}}\n"
    "  - mutate: app='<app>', endpoint='<state_transition|create|update|delete ep>', params={'in_var': 'picked', 'row_arg_map': {'<pk_col>': '<pk_col>'}, 'static_args': {}, 'out_var': 'mut_res'}\n"
    "  - complete: params={'answer': null | '$var:agg_v' | '$len:picked', 'status': 'success'}\n"
    "Critical rules:\n"
    "1. Use ONLY real apps, tables, columns, endpoints, and sample_rows values from world_summary.\n"
    "2. Do NOT add ask_user steps or UL constraint text in TaskPlanIR (the perturbation engine injects those automatically).\n"
    "3. For mutating archetypes (W1-W7): filter down to a STRICT SUBSET (typically 1 target row via target_pk in an initial/valid state using matching JSON types from sample_rows, e.g. int 1 not '1' when col_type='int') and mutate ONLY that target so untouched rows remain as negative controls.\n"
    "4. For state_transition mutate steps: check state_machines[].transitions (action -> from) and filter ONLY rows whose status equals the transition's 'from' state (NEVER pick a row already in open/paid/terminal state if transition starts from draft).\n"
    "5. For W8_readonly_analytical_qa: include ZERO mutate steps and set complete.params.answer to '$var:agg_v' or '$len:picked' (non-null computed answer)."
)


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
    blueprint: dict[str, Any] | None = None,
    funnel: PipelineFunnelMetrics | None = None,
) -> WorldIR:
    """Prompt an ``LLMClient`` for a ``WorldIR`` JSON and iteratively repair against ``validate_world_ir``."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1.")
    target_axes = dict(axes) if axes is not None else _default_axes(0)
    if funnel is not None:
        funnel.worlds_attempted += 1

    previous_errors: list[dict[str, Any]] = []
    previous_draft: dict[str, Any] | None = None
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
        if blueprint is not None:
            req_payload["domain_blueprint"] = blueprint
        if previous_draft is not None:
            req_payload["previous_draft"] = previous_draft

        try:
            raw_text = llm.complete(
                system=_WORLD_IR_SYSTEM_MSG,
                user=json.dumps(req_payload, ensure_ascii=False, sort_keys=True),
                json_mode=True,
            )
            raw_dict = extract_json_dict(raw_text)
            world_ir = WorldIR.model_validate(raw_dict)
            if funnel is not None:
                funnel.worlds_schema_valid += 1
        except (BudgetExceededError, SecretNotFoundError):
            raise
        except (ValueError, ValidationError) as exc:
            err = {"code": "SCHEMA_OR_JSON_ERROR", "path": "world", "message": str(exc)[:1200]}
            previous_errors = [err]
            if funnel is not None:
                funnel.record_failure(
                    "1_WORLD_IR_GEN",
                    str(exc),
                    context=f"{domain_hint}:attempt={attempt}",
                )
            continue

        previous_draft = raw_dict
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
            if funnel is not None:
                funnel.worlds_consistency_passed += 1
            return world_ir
        previous_errors = [{"code": i.code, "path": i.path, "message": i.message} for i in report.issues]
        if funnel is not None:
            funnel.record_failure(
                "CONSISTENCY_VERIFIER",
                "; ".join(f"{i.code}@{i.path}: {i.message}" for i in report.issues[:6]),
                context=f"{world_ir.world_id}:attempt={attempt}",
            )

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
    funnel: PipelineFunnelMetrics | None = None,
) -> TaskPlanIR:
    """Prompt an ``LLMClient`` for a ``TaskPlanIR`` grounded in ``world_ir`` and repair via Proof Gate."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1.")
    if funnel is not None:
        funnel.plans_attempted += 1
    world_summary = _summarize_world_for_planner(world_ir)
    previous_errors: list[dict[str, Any]] = []
    previous_draft: dict[str, Any] | None = None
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
        if previous_draft is not None:
            req_payload["previous_draft"] = previous_draft

        try:
            raw_text = llm.complete(
                system=_TASK_PLAN_SYSTEM_MSG,
                user=json.dumps(req_payload, ensure_ascii=False, sort_keys=True),
                json_mode=True,
            )
            raw_dict = extract_json_dict(raw_text)
            previous_draft = raw_dict
            plan = TaskPlanIR.model_validate(raw_dict)
            base = compile_task_plan(world_ir, plan)
            if funnel is not None:
                funnel.plans_compiled += 1
            cand = apply_perturbations(base, ul_slots, seed=seed, op_params=op_params)
            if validate_proof_gate:
                gate = run_proof_gate(cand)
                if not gate.passed:
                    previous_errors = [
                        {"code": "PROOF_GATE_FAILED", "path": "proof_gate", "message": "; ".join(gate.failures)}
                    ]
                    if funnel is not None:
                        funnel.record_failure(
                            "PROOF_GATE",
                            "; ".join(gate.failures),
                            context=f"{world_ir.world_id}:{archetype}:attempt={attempt}",
                        )
                    continue
                if funnel is not None:
                    funnel.plans_proof_gate_passed += 1
            return plan
        except (BudgetExceededError, SecretNotFoundError):
            raise
        except (ValueError, ValidationError, WorkflowCompileError, PerturbationConflictError) as exc:
            previous_errors = [{"code": "PLAN_COMPILE_ERROR", "path": "task_plan", "message": str(exc)}]
            if funnel is not None:
                funnel.record_failure(
                    "2_TASK_PLAN_IR_GEN",
                    str(exc),
                    context=f"{world_ir.world_id}:{archetype}:attempt={attempt}",
                )

    raise RuntimeError(
        f"generate_task_plan_ir failed after {max_attempts} attempts for world={world_ir.world_id!r}: "
        f"{previous_errors}"
    )


def _coarse_prompt_signature(cand: CompiledTaskSpec) -> tuple[Any, ...]:
    cp = cand.coarse_prompt
    return (
        cand.task_plan_ir.plan_id,
        cp.goal_action,
        cp.required_verbatim_clauses,
        cp.required_verbatim_tokens,
        cp.style_persona,
        cp.style_clarity,
        cp.style_noise,
    )


def _finalize_with_prose_and_lint(
    cand: CompiledTaskSpec,
    *,
    active_prose_llm: LLMClient,
    pre_6b: WorldIR,
    post_6b: WorldIR,
    funnel: PipelineFunnelMetrics | None = None,
    shared_prompt: str | None = None,
    prompt_cache: dict[tuple[Any, ...], str] | None = None,
) -> CompiledTaskSpec:
    sig = _coarse_prompt_signature(cand)
    if shared_prompt is not None:
        prompt_text = shared_prompt
    elif prompt_cache is not None and sig in prompt_cache:
        prompt_text = prompt_cache[sig]
    else:
        if funnel is not None:
            funnel.prose_6a_attempted += 1
        prompt_text = write_prompt_6a(cand.coarse_prompt, active_prose_llm)
        if funnel is not None:
            funnel.prose_6a_passed += 1
        if prompt_cache is not None:
            prompt_cache[sig] = prompt_text

    verifier_summary = {
        "expect_zero_mutations": cand.verifier.expect_zero_mutations,
        "expect_infeasible_report": cand.verifier.expect_infeasible_report,
    }
    combined_k = [*cand.k_allowed, *cand.k_prohibited]
    if funnel is not None and combined_k:
        funnel.prose_6c_attempted += 1
    phrased_all = (
        phrase_knowledge_6c(prompt_text, verifier_summary, combined_k, active_prose_llm) if combined_k else []
    )
    n_allowed = len(cand.k_allowed)
    k_allowed_phrased = phrased_all[:n_allowed]
    k_prohib_phrased = phrased_all[n_allowed:]
    if funnel is not None and combined_k:
        funnel.prose_6c_passed += 1

    final_task = cand.model_copy(
        update={
            "prompt": prompt_text,
            "k_allowed": k_allowed_phrased,
            "k_prohibited": k_prohib_phrased,
        }
    )
    if funnel is not None:
        funnel.linter_attempted += 1
    lint = lint_compiled_task(
        final_task,
        pre_6b_world_ir=pre_6b,
        post_6b_world_ir=post_6b,
        rerun_oracle=True,
    )
    if not lint.ok:
        detail = "; ".join(f"{i.code}: {i.message}" for i in lint.issues)
        if funnel is not None:
            funnel.record_failure("LEAK_LINTER", detail, context=final_task.task_id)
        raise RuntimeError(f"Linter rejected {final_task.task_id}: {detail}")
    if funnel is not None:
        funnel.linter_passed += 1
    return final_task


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
    blueprints: Sequence[dict[str, Any]] | None = None,
    funnel: PipelineFunnelMetrics | None = None,
    twin_task_indices: Sequence[int] = (),
    extra_variants_by_index: dict[int, Sequence[Sequence[PerturbationOp]]] | None = None,
) -> list[CompiledTaskSpec]:
    """Run the end-to-end v2 LLM compiler pipeline from domain hints/blueprints through Proof Gate, 6A/6B/6C, and Linter."""
    active_prose_llm = prose_llm if prose_llm is not None else llm
    world_count = num_worlds if num_worlds is not None else len(domain_hints)
    active_pool = pool if pool is not None else CompiledAppPool()
    compiled_tasks: list[CompiledTaskSpec] = []
    twin_idx_set = set(twin_task_indices)
    prompt_cache: dict[tuple[Any, ...], str] = {}

    for w_idx in range(world_count):
        bp = blueprints[w_idx % len(blueprints)] if blueprints else None
        domain_hint = (
            str(bp.get("domain_archetype"))
            if bp and bp.get("domain_archetype")
            else domain_hints[w_idx % len(domain_hints)]
        )
        axes = dict(axes_list[w_idx % len(axes_list)]) if axes_list else _default_axes(seed + w_idx)
        world_ir = generate_world_ir(
            llm,
            domain_hint=domain_hint,
            axes=axes,
            avoid_names=avoid_names,
            avoid_endpoints=avoid_endpoints,
            enforce_app_count=enforce_app_count,
            max_attempts=max_attempts,
            blueprint=bp,
            funnel=funnel,
        )
        pre_6b = world_ir.model_copy(deep=True)
        if funnel is not None:
            funnel.prose_6b_attempted += 1
        post_6b = hydrate_db_prose_6b(world_ir, active_prose_llm)
        if funnel is not None:
            funnel.prose_6b_passed += 1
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
            task_seed = seed + w_idx * 100 + t_idx * 7
            if t_idx in twin_idx_set:
                plan = generate_task_plan_ir(
                    llm,
                    mounted_world,
                    archetype=arch,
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
                        if funnel is not None:
                            funnel.record_failure("PROOF_GATE_TWIN", detail, context=twin_cand.task_id)
                        raise RuntimeError(f"Proof gate failed on twin {twin_cand.task_id}: {gate.failures}")
                shared_prompt = write_prompt_6a(c1_raw.coarse_prompt, active_prose_llm)
                if funnel is not None:
                    funnel.prose_6a_attempted += 1
                    funnel.prose_6a_passed += 1
                prompt_cache[_coarse_prompt_signature(c1_raw)] = shared_prompt
                for twin_cand in (c1_raw, c0_raw):
                    compiled_tasks.append(
                        _finalize_with_prose_and_lint(
                            twin_cand,
                            active_prose_llm=active_prose_llm,
                            pre_6b=pre_6b,
                            post_6b=post_6b,
                            funnel=funnel,
                            shared_prompt=shared_prompt,
                            prompt_cache=prompt_cache,
                        )
                    )
                for var_idx, var_ops in enumerate((extra_variants_by_index or {}).get(t_idx, ())):
                    var_seed = task_seed + 31 * (var_idx + 1)
                    var_cand = apply_perturbations(
                        base,
                        tuple(var_ops),
                        seed=var_seed,
                        split=split,
                        borrowed_distractors=borrowed,
                        doc_shuffle_seed=var_seed + 11,
                    )
                    v_gate = run_proof_gate(var_cand)
                    if not v_gate.passed:
                        detail = "; ".join(v_gate.failures)
                        if funnel is not None:
                            funnel.record_failure("PROOF_GATE_VARIANT", detail, context=var_cand.task_id)
                        raise RuntimeError(f"Proof gate failed on variant {var_cand.task_id}: {v_gate.failures}")
                    compiled_tasks.append(
                        _finalize_with_prose_and_lint(
                            var_cand,
                            active_prose_llm=active_prose_llm,
                            pre_6b=pre_6b,
                            post_6b=post_6b,
                            funnel=funnel,
                            prompt_cache=prompt_cache,
                        )
                    )
                continue

            ops = tuple(ul_op_schedules[t_idx % len(ul_op_schedules)])
            plan = generate_task_plan_ir(
                llm,
                mounted_world,
                archetype=arch,
                ul_slots=ops,
                seed=task_seed,
                validate_proof_gate=True,
                max_attempts=max_attempts,
                funnel=funnel,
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
                detail = "; ".join(gate.failures)
                if funnel is not None:
                    funnel.record_failure("PROOF_GATE", detail, context=cand.task_id)
                raise RuntimeError(f"Proof gate failed on {cand.task_id}: {gate.failures}")
            compiled_tasks.append(
                _finalize_with_prose_and_lint(
                    cand,
                    active_prose_llm=active_prose_llm,
                    pre_6b=pre_6b,
                    post_6b=post_6b,
                    funnel=funnel,
                    prompt_cache=prompt_cache,
                )
            )
            for var_idx, var_ops in enumerate((extra_variants_by_index or {}).get(t_idx, ())):
                var_seed = task_seed + 31 * (var_idx + 1)
                var_cand = apply_perturbations(
                    base,
                    tuple(var_ops),
                    seed=var_seed,
                    split=split,
                    borrowed_distractors=borrowed,
                    doc_shuffle_seed=var_seed + 11,
                )
                v_gate = run_proof_gate(var_cand)
                if not v_gate.passed:
                    detail = "; ".join(v_gate.failures)
                    if funnel is not None:
                        funnel.record_failure("PROOF_GATE_VARIANT", detail, context=var_cand.task_id)
                    raise RuntimeError(f"Proof gate failed on variant {var_cand.task_id}: {v_gate.failures}")
                compiled_tasks.append(
                    _finalize_with_prose_and_lint(
                        var_cand,
                        active_prose_llm=active_prose_llm,
                        pre_6b=pre_6b,
                        post_6b=post_6b,
                        funnel=funnel,
                        prompt_cache=prompt_cache,
                    )
                )

    return compiled_tasks
