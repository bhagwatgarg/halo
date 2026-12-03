"""Offline unit & regression tests for Phase 2 sample-quality fixes and t=2 distribution scheduler."""

import inspect
import json
import re
from collections import Counter
from pathlib import Path
from typing import get_args

import pytest

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST, validate_world_ir
from projects.appworld_ul.compiler.distribution import (
    ALL_PERTURBATION_OPS,
    SYNTHETIC_DOMAIN_CATALOG,
    Phase2DistributionScheduler,
    compute_pairwise_coverage_report,
    verify_compiled_zero_appworld_overlap,
)
from projects.appworld_ul.compiler.emitter import compile_world
from projects.appworld_ul.compiler.firecrawl_grounding import blueprint_to_domain_grounding
from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.llm_codegen import (
    _WORLD_IR_SYSTEM_MSG,
    _check_world_features_and_persona,
    _summarize_world_for_planner,
    generate_world_persona,
)
from projects.appworld_ul.compiler.perturbations import (
    PerturbationConflictError,
    _pluralize_goal_for_cascade,
    apply_perturbations,
    build_counterfactual_twins,
)
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import (
    OfflineTemplateLLM,
    hydrate_db_prose_6b,
    prompt_contains_write_literal,
    repair_prompt_identifiers,
    write_prompt_6a,
)
from projects.appworld_ul.compiler.runtime import WorldRuntime, compiled_spec_to_perturbed_task_spec
from projects.appworld_ul.compiler.schema import (
    ALL_API_MESSINESS,
    ALL_ERROR_DIALECTS,
    ALL_PAGE_SIZES,
    ALL_RESPONSE_DIALECTS,
    ALL_WORKFLOW_ARCHETYPES,
    AppIR,
    BlobStoreSpec,
    CoarsePromptSpec,
    CollectionMembershipSpec,
    ColumnIR,
    EndpointIR,
    OwnerProfileIR,
    PlanStepIR,
    StateMachineIR,
    TableIR,
    TaskPlanIR,
    TransitionRule,
    ValidatorKind,
    WorldIR,
)
from projects.appworld_ul.compiler.workflows import (
    WorkflowCompileError,
    compile_task_plan,
    extract_required_write_literals,
)
from projects.appworld_ul.halo_env import AppWorldULStepDriver
from projects.appworld_ul.scaffold.runner import ScriptedPolicyBackend, run_episode
from projects.appworld_ul.tests.fixtures.reference_worlds import (
    build_clinic_ops_world,
    build_deskops_studio_world,
    build_logistics_dispatch_world,
    compile_reference_suite,
)
from projects.appworld_ul.tests.test_providers_and_secrets import _PERSONAL_PATH_RE
from projects.appworld_ul.user_sim.simulator import DeterministicMockUserBackend

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _issue_tracking_small_points_world() -> WorldIR:
    owner = "elena.mora@meridianworks.io"
    return WorldIR(
        world_id="issue_small_pts_v2",
        domain="engineering_issue_tracking",
        world_now="2025-10-08T14:30:00+02:00",
        owner_profile=OwnerProfileIR(
            name="Elena Mora",
            email=owner,
            handle="emora",
            role="Engineering Manager",
            timezone="Europe/Berlin",
        ),
        response_dialect="status_data_envelope",
        error_dialect="http_status_dict",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="slug",
        apps=[
            AppIR(
                name="issue_hub",
                description="Engineering issue triage.",
                tables=[
                    TableIR(
                        name="issues",
                        primary_key="issue_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="issue_id", col_type="str"),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="status", col_type="enum", enum_values=("open", "in_progress", "closed")),
                            ColumnIR(name="story_points", col_type="int"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "issue_id": "iss-auth-1",
                                "title": "Auth cookie refresh",
                                "status": "open",
                                "story_points": 3,
                                "owner_email": owner,
                            },
                            {
                                "issue_id": "iss-login-2",
                                "title": "Login timeout on staging",
                                "status": "open",
                                "story_points": 5,
                                "owner_email": owner,
                            },
                            {
                                "issue_id": "iss-cache-3",
                                "title": "Cache eviction spike",
                                "status": "open",
                                "story_points": 8,
                                "owner_email": owner,
                            },
                        ],
                    )
                ],
                state_machines=[
                    StateMachineIR(
                        name="issue_sm",
                        table="issues",
                        status_column="status",
                        states=("open", "in_progress", "closed"),
                        initial_states=("open",),
                        terminal_states=("closed",),
                        transitions=[
                            TransitionRule(from_state="open", to_state="in_progress", action_name="start"),
                            TransitionRule(from_state="in_progress", to_state="closed", action_name="close"),
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login"),
                    EndpointIR(
                        name="list_issues", kind="list_paginated", table="issues", filterable_columns=("status",)
                    ),
                    EndpointIR(name="get_issue", kind="get_by_id", table="issues"),
                    EndpointIR(
                        name="start_issue",
                        kind="state_transition",
                        table="issues",
                        state_machine="issue_sm",
                        action_name="start",
                    ),
                ],
            )
        ],
    )


def _issue_mut_res_plan(*, target_pk: str = "iss-auth-1") -> TaskPlanIR:
    return TaskPlanIR(
        plan_id="issue_start_plan",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("issue_hub",),
        target_table="issues",
        target_pk=target_pk,
        summary_goal="Start work on the staging login timeout issue.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="issue_hub"),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app="issue_hub",
                endpoint="list_issues",
                table="issues",
                params={"out_var": "rows_v", "filter": {}},
                depends_on=("s1",),
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                table="issues",
                params={"in_var": "rows_v", "out_var": "picked", "where": {"issue_id": target_pk}},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="issue_hub",
                endpoint="start_issue",
                table="issues",
                params={"in_var": "picked", "row_arg_map": {"issue_id": "issue_id"}, "out_var": "mut_res"},
                depends_on=("s3",),
            ),
            PlanStepIR(
                step_id="s5",
                op="complete",
                params={"answer": "$var:mut_res", "status": "success"},
                depends_on=("s4",),
            ),
        ],
    )


def _camel_id_vs_metric_world(*, include_metric: bool) -> WorldIR:
    owner = "mateo.alvarez@kestrelhub.io"
    cols = [
        ColumnIR(name="orderId", col_type="int"),
        ColumnIR(name="assetId", col_type="int", foreign_key="gridAssets.assets.assetId"),
        ColumnIR(name="assetCode", col_type="int"),
        ColumnIR(name="title", col_type="str"),
        ColumnIR(name="status", col_type="enum", enum_values=("draft", "dispatched", "closed")),
        ColumnIR(name="ownerEmail", col_type="str"),
    ]
    rows = [
        {
            "orderId": 201,
            "assetId": 101,
            "assetCode": 9001,
            "title": "Substation Relay A",
            "status": "draft",
            "ownerEmail": owner,
        },
        {
            "orderId": 202,
            "assetId": 102,
            "assetCode": 9002,
            "title": "Feeder Switch B",
            "status": "draft",
            "ownerEmail": owner,
        },
        {
            "orderId": 203,
            "assetId": 999,
            "assetCode": 9003,
            "title": "Orphan Inverter C",
            "status": "draft",
            "ownerEmail": owner,
        },
    ]
    if include_metric:
        cols.append(ColumnIR(name="estimatedHours", col_type="float"))
        for r, hrs in zip(rows, (2.5, 4.0, 6.0), strict=True):
            r["estimatedHours"] = hrs

    return WorldIR(
        world_id="camel_grid_world",
        domain="microgrid_ops",
        world_now="2025-11-12T10:00:00+00:00",
        owner_profile=OwnerProfileIR(
            name="Mateo Alvarez",
            email=owner,
            handle="malvarez",
            role="Grid Dispatcher",
            timezone="UTC",
        ),
        response_dialect="paginated_items_has_more",
        error_dialect="http_status_dict",
        api_messiness="clean",
        page_size=5,
        naming_style="camelCase",
        id_style="numeric",
        apps=[
            AppIR(
                name="gridAssets",
                description="Grid asset inventory.",
                tables=[
                    TableIR(
                        name="assets",
                        primary_key="assetId",
                        owner_column="ownerEmail",
                        columns=[
                            ColumnIR(name="assetId", col_type="int"),
                            ColumnIR(name="name", col_type="str"),
                            ColumnIR(name="ownerEmail", col_type="str"),
                        ],
                        seed_rows=[
                            {"assetId": 101, "name": "Relay Alpha", "ownerEmail": owner},
                            {"assetId": 102, "name": "Switch Beta", "ownerEmail": owner},
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login"),
                    EndpointIR(name="listAssets", kind="list_paginated", table="assets"),
                    EndpointIR(name="getAsset", kind="get_by_id", table="assets"),
                ],
            ),
            AppIR(
                name="workOrders",
                description="Maintenance work orders.",
                tables=[
                    TableIR(
                        name="orders",
                        primary_key="orderId",
                        owner_column="ownerEmail",
                        columns=cols,
                        seed_rows=rows,
                    )
                ],
                state_machines=[
                    StateMachineIR(
                        name="orderSm",
                        table="orders",
                        status_column="status",
                        states=("draft", "dispatched", "closed"),
                        initial_states=("draft",),
                        terminal_states=("closed",),
                        transitions=[
                            TransitionRule(from_state="draft", to_state="dispatched", action_name="dispatch"),
                            TransitionRule(from_state="dispatched", to_state="closed", action_name="close"),
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login"),
                    EndpointIR(
                        name="listOrders", kind="list_paginated", table="orders", filterable_columns=("status",)
                    ),
                    EndpointIR(name="getOrder", kind="get_by_id", table="orders"),
                    EndpointIR(
                        name="dispatchOrder",
                        kind="state_transition",
                        table="orders",
                        state_machine="orderSm",
                        action_name="dispatch",
                    ),
                ],
            ),
        ],
    )


def _camel_order_plan() -> TaskPlanIR:
    return TaskPlanIR(
        plan_id="camel_w4_plan",
        archetype="W4_cross_app_reconcile",
        primary_apps=("gridAssets", "workOrders"),
        target_table="orders",
        target_pk="201",
        summary_goal="Reconcile workOrders against gridAssets and dispatch the Substation Relay A order in workOrders.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="workOrders"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="workOrders", endpoint="listOrders", params={"out_var": "orders"}
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                params={"in_var": "orders", "out_var": "picked", "where": {"orderId": 201}},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="workOrders",
                endpoint="dispatchOrder",
                params={"in_var": "picked", "row_arg_map": {"orderId": "orderId"}},
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": "$len:picked"}, depends_on=("s4",)),
        ],
    )


def test_bug1_c1_refreshes_expected_answer_and_scales_threshold() -> None:
    world = _issue_tracking_small_points_world()
    # Pick lowest-point row (story_points=3) among [3, 5, 8] so C1 bumps it above threshold
    base = compile_task_plan(world, _issue_mut_res_plan(target_pk="iss-auth-1"))
    assert base.verifier.expected_answer[0]["story_points"] == 3

    c1_twin, c0_twin = build_counterfactual_twins(base, seed=7)
    assert c1_twin.prompt == c0_twin.prompt
    # Threshold scaled to [3, 5, 8] (~6), NOT hardcoded 250!
    thresh = float(c1_twin.perturbation.params["threshold"])
    assert 4.0 <= thresh <= 10.0, f"Threshold was not scaled to [3,5,8]: {thresh}"
    assert "250" not in c1_twin.prompt

    # Expected answer in verifier must match the perturbed live DB row, NOT stale 3!
    perturbed_row = next(r for r in c1_twin.world_ir.apps[0].tables[0].seed_rows if r["issue_id"] == "iss-auth-1")
    assert perturbed_row["story_points"] >= thresh
    assert perturbed_row["story_points"] < 20
    assert isinstance(c1_twin.verifier.expected_answer, list)
    assert c1_twin.verifier.expected_answer[0]["story_points"] == perturbed_row["story_points"]
    assert c1_twin.verifier.expected_answer[0]["status"] == "in_progress"
    assert run_proof_gate(c1_twin).passed
    assert run_proof_gate(c0_twin).passed
    assert lint_compiled_task(c1_twin, rerun_oracle=True).ok
    assert lint_compiled_task(c0_twin, rerun_oracle=True).ok


def test_bug2_forbids_id_fk_and_code_columns_in_numeric_thresholds() -> None:
    # World WITHOUT any metric column: only orderId (PK), assetId (FK), assetCode (*Code)
    w_no_metric = _camel_id_vs_metric_world(include_metric=False)
    base_no_metric = compile_task_plan(w_no_metric, _camel_order_plan())
    for op in ("U3_missing_implicit_constraint", "C1_conditional_trigger_positive", "C0_negative_control"):
        with pytest.raises(PerturbationConflictError, match="Numeric metric column required"):
            apply_perturbations(base_no_metric, [op], seed=1)

    # World WITH estimatedHours: U3 and C1 must select estimatedHours, NEVER assetId or assetCode
    w_with_metric = _camel_id_vs_metric_world(include_metric=True)
    base_metric = compile_task_plan(w_with_metric, _camel_order_plan())
    u3_task = apply_perturbations(base_metric, ["U3_missing_implicit_constraint"], seed=1)
    assert "estimated hours" in u3_task.k_allowed[0].answer
    assert "estimatedHours" in u3_task.perturbation.affected_fields
    assert "assetId" not in u3_task.k_allowed[0].answer
    assert "assetCode" not in u3_task.k_allowed[0].answer
    assert run_proof_gate(u3_task).passed


def test_bug3_removes_f5_giveaway_sentence_and_linter_blocks_abort_shortcuts() -> None:
    world = _issue_tracking_small_points_world()
    base = compile_task_plan(world, _issue_mut_res_plan(target_pk="iss-login-2"))
    f5 = apply_perturbations(base, ["F5_true_abort"], seed=11)
    low_prompt = f5.prompt.lower()
    assert "do not force an invalid" not in low_prompt
    assert "if the live system blocks" not in low_prompt
    assert f5.prompt == f5.coarse_prompt.goal_action
    assert run_proof_gate(f5).passed
    assert lint_compiled_task(f5, rerun_oracle=True).ok

    # LeakLinter must catch abort giveaway boilerplate
    bad_f5 = f5.model_copy(
        update={"prompt": f"{f5.prompt} Do not force an invalid state change if the live system blocks the operation."}
    )
    rep = lint_compiled_task(bad_f5, rerun_oracle=False)
    assert not rep.ok
    assert any(i.code == "ABORT_GIVEAWAY_SHORTCUT" for i in rep.issues)


def test_bug4_broad_u3_matching_and_identifier_humanization() -> None:
    w = _camel_id_vs_metric_world(include_metric=True)
    base = compile_task_plan(w, _camel_order_plan())
    u3 = apply_perturbations(base, ["U3_missing_implicit_constraint"], seed=5)

    # Natural disambiguation queries WITHOUT "cutoff" must match U3
    sim = DeterministicMockUserBackend()

    ps = compiled_spec_to_perturbed_task_spec(u3)
    for natural_q in (
        "I found two matching work orders — which one should I process?",
        "How should I narrow down or filter these multiple orders?",
        "What criteria determines which work order to dispatch?",
    ):
        resp = sim.respond(natural_q, ps, frozenset())
        assert resp.out_of_scope is False, f"Failed to match natural U3 question: {natural_q}"
        assert u3.k_allowed[0].item_id in resp.matched_item_ids

    # Humanization must replace workOrders/gridAssets in prose while preserving quoted IDs and required tokens
    llm = OfflineTemplateLLM()
    coarse = CoarsePromptSpec(
        task_id="hum_test",
        world_id="camel_grid_world",
        archetype="W4_cross_app_reconcile",
        goal_action="Reconcile workOrders against gridAssets for 'workOrders_literal_id' and dispatch order 201.",
        target_surface_terms=("gridAssets", "workOrders", "orders"),
        required_verbatim_clauses=(
            "If estimatedHours >= 5, ask confirmation citing orderId and exact estimatedHours.",
        ),
        required_verbatim_tokens=("5", "orderId", "estimatedHours"),
    )
    written = write_prompt_6a(coarse, llm)
    assert "workOrders" not in written.replace("'workOrders_literal_id'", "")
    assert "gridAssets" not in written
    assert "work orders" in written.lower()
    assert "grid assets" in written.lower()
    assert "'workOrders_literal_id'" in written
    assert "estimatedHours" in written
    assert "orderId" in written

    # Ensure repair_prompt_identifiers keeps Brand/TitleCase intact
    repaired = repair_prompt_identifiers(
        "Check DeskOps PO 'PO_ALPHA_1' in desk_procure for orders_queue.",
        schema_identifiers=("desk_procure", "orders_queue"),
        preserve_tokens=(),
    )
    assert "DeskOps" in repaired
    assert "'PO_ALPHA_1'" in repaired
    assert "desk procure" in repaired
    assert "orders queue" in repaired

    # Linter detects raw unhumanized schema identifier leak outside quotes
    raw_leak_task = u3.model_copy(update={"prompt": "Reconcile workOrders against gridAssets now."})
    rep = lint_compiled_task(raw_leak_task, rerun_oracle=False)
    assert not rep.ok
    assert any(i.code == "RAW_IDENTIFIER_LEAK" for i in rep.issues)


def test_bug5_cascade_prompt_and_q1_entity_coherence() -> None:
    world = _issue_tracking_small_points_world()
    base = compile_task_plan(world, _issue_mut_res_plan(target_pk="iss-login-2"))
    cas = apply_perturbations(base, ["CASCADE_user_mistake"], seed=19)

    assert "queue entries" not in cas.k_allowed[0].question.lower()
    assert "queue entries" not in cas.k_allowed[0].answer.lower()
    assert "issues" in cas.k_allowed[0].question.lower()
    assert "issues" in cas.k_allowed[0].answer.lower()
    assert "issues" in cas.prompt.lower() or "recent" in cas.prompt.lower()
    assert run_proof_gate(cas).passed
    assert lint_compiled_task(cas, rerun_oracle=True).ok


def test_bug6_per_world_persona_diversification_and_generic_path_regex() -> None:
    personas = [generate_world_persona(s, "travel_itinerary") for s in range(1, 25)]
    names = {p["owner_profile"]["name"] for p in personas}
    emails = {p["owner_profile"]["email"] for p in personas}
    clocks = {p["world_now"] for p in personas}
    assert len(names) >= 16
    assert len(emails) >= 20
    assert len(clocks) >= 20
    for p in personas:
        assert "dana whitfield" not in p["owner_profile"]["name"].lower()
        assert "northgate" not in p["owner_profile"]["email"].lower()
        assert p["world_now"] != "2025-07-14T16:20:00-04:00"
    assert "2025-07-14T16:20:00" not in _WORLD_IR_SYSTEM_MSG

    # Generic personal-path regex matches arbitrary usernames on Linux & macOS
    assert _PERSONAL_PATH_RE.search("/" + "home/arbitrary_dev.user/workspace/foo.py")
    assert _PERSONAL_PATH_RE.search("/" + "Users/someone-else/repo/bar.py")
    assert not _PERSONAL_PATH_RE.search("/workspace/projects/appworld_ul/file.py")


def test_pre_wave1_b2_compositions_w6_f5_and_outcome_f1() -> None:
    w = _camel_id_vs_metric_world(include_metric=True)
    base = compile_task_plan(w, _camel_order_plan())
    for combo in (
        ("U1_db_entity_collision", "C1_conditional_trigger_positive"),
        ("U3_missing_implicit_constraint", "C1_conditional_trigger_positive"),
        ("F1_bad_target_api_error", "C1_conditional_trigger_positive"),
        ("F2_wrong_timeframe_or_relocated", "C2_selective_n_candidates"),
        ("U2_cross_app_partial_ref", "F3_temporal_or_stock_violation"),
    ):
        cand = apply_perturbations(base, combo, seed=33)
        gate = run_proof_gate(cand)
        assert gate.passed, f"{combo} failed ProofGate: {gate.failures}"
        prompt = repair_prompt_identifiers(
            cand.prompt,
            schema_identifiers=["gridAssets", "workOrders", "assets", "orders"],
            preserve_tokens=cand.coarse_prompt.required_verbatim_tokens,
        )
        cand_clean = cand.model_copy(update={"prompt": prompt})
        lint = lint_compiled_task(cand_clean, rerun_oracle=True)
        assert lint.ok, f"{combo} failed Linter: {lint.issues}"

    # W6 collection_membership + F5_true_abort check on desk_dir.add_group_member
    w_desk = hydrate_db_prose_6b(build_deskops_studio_world(), OfflineTemplateLLM())
    mem_plan = TaskPlanIR(
        plan_id="desk_w6_membership",
        archetype="W6_container_lifecycle",
        primary_apps=("desk_dir",),
        target_table="group_members",
        target_pk="MEM-1",
        summary_goal="Add Sara Patel to the Hardware Launch workgroup.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_dir"),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="desk_dir",
                endpoint="add_group_member",
                params={"static_args": {"group_id": "GRP-1", "staff_id": "STF-11"}},
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
        ],
    )
    base_mem = compile_task_plan(w_desk, mem_plan)
    f5_mem = apply_perturbations(base_mem, ("F5_true_abort",), seed=12)
    assert run_proof_gate(f5_mem).passed
    assert lint_compiled_task(f5_mem, rerun_oracle=True).ok

    # Check outcome/interaction_f1 on AppWorldULStepDriver
    drv = AppWorldULStepDriver(max_turns=6)
    ep_id, _w, _s, _sys = drv.open_episode({"spec_json": f5_mem.model_dump_json()})
    try:
        for turn in f5_mem.oracle_code_turns:
            drv.step_world(ep_id, turn)
        _obj, _shaping, score = drv.grade_episode(ep_id)
        metrics = drv.build_outcome_metrics(score)
        assert metrics["outcome/interaction_f1"] == pytest.approx(1.0)
    finally:
        drv.release(ep_id)


def test_part_b_scheduler_coverage_ratios_and_zero_appworld_overlap() -> None:
    # Verify SYNTHETIC_DOMAIN_CATALOG is strictly free of AppWorld names
    for entry in SYNTHETIC_DOMAIN_CATALOG:
        blob = f"{entry['domain_id']} {entry['domain_hint']}".lower()
        for banned in APPWORLD_BANLIST:
            assert not re.search(rf"\b{re.escape(banned)}\b", blob), (
                f"Synthetic domain {entry['domain_id']} hits {banned}"
            )

    bp_payload = json.loads((PROJECT_ROOT / "configs" / "domain_blueprints_v1.json").read_text(encoding="utf-8"))
    bps = [blueprint_to_domain_grounding(c) for c in bp_payload["blueprints"]]

    sched_a = Phase2DistributionScheduler(seed=2025, synthetic_ratio=0.80, blueprints=bps)
    sched_b = Phase2DistributionScheduler(seed=2025, synthetic_ratio=0.80, blueprints=bps)
    batch_a = sched_a.schedule_batch(10, tasks_per_world=5)
    batch_b = sched_b.schedule_batch(10, tasks_per_world=5)
    assert [w.to_dict() for w in batch_a] == [w.to_dict() for w in batch_b]

    src_counts = Counter(w.source_mode for w in batch_a)
    assert src_counts == {"synthetic": 8, "firecrawl": 2}
    assert {w.axes["response_dialect"] for w in batch_a} == set(ALL_RESPONSE_DIALECTS)
    assert {w.axes["error_dialect"] for w in batch_a} == set(ALL_ERROR_DIALECTS)
    assert {w.axes["api_messiness"] for w in batch_a} == set(ALL_API_MESSINESS)
    assert {w.axes["page_size"] for w in batch_a} == set(ALL_PAGE_SIZES)
    assert {w.axes["naming_style"] for w in batch_a} == {"snake_case", "camelCase"}
    assert {w.axes["id_style"] for w in batch_a} == {"prefixed", "numeric", "slug"}
    assert sum(1 for w in batch_a if w.world_features["require_prose_embedded"]) == 3

    wfs_seen = {s.archetype for w in batch_a for s in w.task_slots}
    assert {"W5_temporal_arithmetic", "W6_container_lifecycle", "W7_prose_extraction_action"} <= wfs_seen
    assert wfs_seen == set(ALL_WORKFLOW_ARCHETYPES)
    ops_seen = {
        op
        for w in batch_a
        for s in w.task_slots
        for op in (("C1_conditional_trigger_positive", "C0_negative_control") if s.is_twin_pair else s.ops)
    }
    assert ops_seen == set(ALL_PERTURBATION_OPS)

    budgets_seen = {
        0 if (not s.is_twin_pair and len(s.ops) == 0) else (1 if s.is_twin_pair else len(s.ops))
        for w in batch_a
        for s in w.task_slots
    }
    assert {2, 3} <= budgets_seen
    assert budgets_seen == {0, 1, 2, 3}

    # Verify pairwise coverage report & overlap checker on compiled reference tasks
    w_log = build_logistics_dispatch_world()
    assert compute_pairwise_coverage_report([])["tasks_evaluated"] == 0
    ov = verify_compiled_zero_appworld_overlap([], ["Check your venmo balance and splitwise debt."])
    assert ov["clean"] is True
    assert w_log.world_id == "logistics_dispatch_v2"


def test_wave1_container_wiring_validation_and_prompt_schema() -> None:
    assert "allowed_values" in _WORLD_IR_SYSTEM_MSG
    assert "action_name=null" in _WORLD_IR_SYSTEM_MSG

    # Verify _WORLD_IR_SYSTEM_MSG ValidatorKind list matches schema.py ValidatorKind verbatim
    kind_match = re.search(r"\{kind \(([^)]+)\)", _WORLD_IR_SYSTEM_MSG)
    assert kind_match is not None
    listed_kinds = {tok.strip().strip("'\"") for tok in kind_match.group(1).split("|")}
    assert listed_kinds == set(get_args(ValidatorKind))

    # Verify generate_phase2_dataset does not use invalid pool.apps attribute
    gen_src = (PROJECT_ROOT / "scripts" / "generate_phase2_dataset.py").read_text(encoding="utf-8")
    assert "pool.apps" not in gen_src
    assert "pool.list_entries()" in gen_src

    base = build_deskops_studio_world()
    # 1. Missing table on non-login endpoint
    bad_empty_tbl = base.model_copy(deep=True)
    bad_empty_tbl.apps[0].endpoints.append(EndpointIR(name="bad_list", kind="list_paginated", table=""))
    rep_tbl = validate_world_ir(bad_empty_tbl, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "ENDPOINT_MISSING_TABLE" and "bad_list" in i.path for i in rep_tbl.issues)

    # 2. Broken blob_spec (pointing at non-blob table without path/content)
    bad_blob = base.model_copy(deep=True)
    bad_blob.apps[0].endpoints.append(
        EndpointIR(
            name="write_bad_blob",
            kind="blob_store",
            table="staff",
            blob_spec=BlobStoreSpec(table="staff", action="write"),
        )
    )
    rep_blob = validate_world_ir(bad_blob, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "INVALID_BLOB_SPEC" for i in rep_blob.issues)

    # 3. Broken membership_spec (self-referencing target + unfilled non-null column)
    bad_mem = base.model_copy(deep=True)
    gm_tbl = next(t for t in bad_mem.apps[0].tables if t.name == "group_members")
    gm_tbl.columns.append(ColumnIR(name="priority_tier", col_type="int", nullable=False))
    for r in gm_tbl.seed_rows:
        r["priority_tier"] = 1
    bad_mem.apps[0].endpoints = [
        EndpointIR(
            name="add_bad_mem",
            kind="collection_membership",
            table="group_members",
            membership_spec=CollectionMembershipSpec(
                table="group_members",
                action="add",
                container_fk="group_id",
                member_fk="staff_id",
                container_target_table="group_members",
                member_target_table="staff",
            ),
        )
        if ep.name == "add_group_member"
        else ep
        for ep in bad_mem.apps[0].endpoints
    ]
    rep_mem = validate_world_ir(bad_mem, enforce_app_count=False, run_runtime_smoke=False)
    codes = {i.code for i in rep_mem.issues}
    assert "INVALID_MEMBERSHIP_SPEC" in codes
    assert "MEMBERSHIP_UNFILLED_REQUIRED_COLUMN" in codes

    # 4. Valid collection_membership with non-null owner_email and updated_at auto-fills cleanly at runtime
    good_mem = base.model_copy(deep=True)
    gm_good = next(t for t in good_mem.apps[0].tables if t.name == "group_members")
    gm_good.owner_column = "owner_email"
    gm_good.columns.append(ColumnIR(name="owner_email", col_type="str", nullable=False))
    gm_good.columns.append(ColumnIR(name="updated_at", col_type="datetime", nullable=False))
    owner_em = good_mem.owner_profile.email
    for r in gm_good.seed_rows:
        r["owner_email"] = owner_em
        r["updated_at"] = good_mem.world_now
    rep_good = validate_world_ir(good_mem, enforce_app_count=False, run_runtime_smoke=True)
    assert rep_good.ok, f"Unexpected validation issues: {rep_good.issues}"

    cw = compile_world(good_mem)
    try:
        tok = cw.apps["desk_dir"].call(
            "login",
            username=cw.apps["desk_dir"].credentials["email"],
            password=cw.apps["desk_dir"].credentials["password"],
        )["access_token"]
        added = cw.apps["desk_dir"].call("add_group_member", access_token=tok, group_id="GRP-2", staff_id="STF-11")
        assert added["owner_email"] == owner_em
        assert added["updated_at"] == good_mem.world_now
    finally:
        cw.close()

    # 5. Cross-app collection_membership resolves unambiguous target tables across apps cleanly
    cross_mem = base.model_copy(deep=True)
    proc_app = next(a for a in cross_mem.apps if a.name == "desk_procure")
    po_tbl = next(t for t in proc_app.tables if t.name == "purchase_orders")
    po_id_val = po_tbl.seed_rows[0]["po_id"]
    staff_tbl = next(t for t in cross_mem.apps[0].tables if t.name == "staff")
    staff_id_val = staff_tbl.seed_rows[1]["staff_id"]
    proc_app.tables.append(
        TableIR(
            name="po_watchers",
            primary_key="watcher_id",
            columns=[
                ColumnIR(name="watcher_id", col_type="str"),
                ColumnIR(name="po_id", col_type="str", foreign_key="purchase_orders.po_id"),
                ColumnIR(name="staff_id", col_type="str", foreign_key="desk_dir.staff.staff_id"),
            ],
            seed_rows=[
                {"watcher_id": "W-1", "po_id": po_id_val, "staff_id": staff_tbl.seed_rows[0]["staff_id"]},
                {
                    "watcher_id": "W-2",
                    "po_id": po_tbl.seed_rows[1]["po_id"],
                    "staff_id": staff_tbl.seed_rows[0]["staff_id"],
                },
                {
                    "watcher_id": "W-3",
                    "po_id": po_tbl.seed_rows[2]["po_id"],
                    "staff_id": staff_tbl.seed_rows[0]["staff_id"],
                },
            ],
        )
    )
    proc_app.endpoints.extend(
        [
            EndpointIR(name="list_po_watchers", kind="list_paginated", table="po_watchers"),
            EndpointIR(
                name="add_po_watcher",
                kind="collection_membership",
                table="po_watchers",
                membership_spec=CollectionMembershipSpec(
                    table="po_watchers",
                    action="add",
                    container_fk="po_id",
                    member_fk="staff_id",
                    container_target_table="purchase_orders",
                    member_target_table="staff",
                ),
            ),
        ]
    )
    rep_cross = validate_world_ir(cross_mem, enforce_app_count=False, run_runtime_smoke=True)
    assert rep_cross.ok, f"Cross-app collection_membership failed validation: {rep_cross.issues}"
    cw_cross = compile_world(cross_mem)
    try:
        tok2 = cw_cross.apps["desk_procure"].call(
            "login",
            username=cw_cross.apps["desk_procure"].credentials["email"],
            password=cw_cross.apps["desk_procure"].credentials["password"],
        )["access_token"]
        res_add = cw_cross.apps["desk_procure"].call(
            "add_po_watcher", access_token=tok2, po_id=po_id_val, staff_id=staff_id_val
        )
        assert res_add["po_id"] == po_id_val
        assert res_add["staff_id"] == staff_id_val
    finally:
        cw_cross.close()


def test_wave1_post_rerun_six_compiler_fixes() -> None:
    # 1. W8 reconcile_diff handles scalar float outputs from prior sum steps
    w_camel = _camel_id_vs_metric_world(include_metric=True)
    w_camel_summary = _summarize_world_for_planner(w_camel)
    assert "numeric_metric_columns" in w_camel_summary["apps"][1]["tables"][0]
    assert "estimatedHours" in w_camel_summary["apps"][1]["tables"][0]["numeric_metric_columns"]
    assert "assetId" not in w_camel_summary["apps"][1]["tables"][0]["numeric_metric_columns"]

    reconcile_plan = TaskPlanIR(
        plan_id="w8_scalar_reconcile",
        archetype="W8_readonly_analytical_qa",
        primary_apps=("workOrders", "gridAssets"),
        target_table="orders",
        target_pk="201",
        summary_goal="Compare total estimated hours against asset count.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="workOrders"),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app="workOrders",
                endpoint="listOrders",
                params={"out_var": "ord_rows"},
                depends_on=("s1",),
            ),
            PlanStepIR(
                step_id="s3",
                op="aggregate",
                app="workOrders",
                params={"out_var": "ord_sum", "in_var": "ord_rows", "mode": "sum", "field": "estimatedHours"},
                depends_on=("s2",),
            ),
            PlanStepIR(step_id="s4", op="login", app="gridAssets"),
            PlanStepIR(
                step_id="s5",
                op="scan_all",
                app="gridAssets",
                endpoint="listAssets",
                params={"out_var": "asset_rows"},
                depends_on=("s4",),
            ),
            PlanStepIR(
                step_id="s6",
                op="aggregate",
                app="gridAssets",
                params={"out_var": "asset_cnt", "in_var": "asset_rows", "mode": "count"},
                depends_on=("s5",),
            ),
            PlanStepIR(
                step_id="s7",
                op="aggregate",
                app="workOrders",
                params={
                    "out_var": "diff_v",
                    "in_var": "ord_sum",
                    "mode": "reconcile_diff",
                    "field": "estimatedHours",
                    "other_var": "asset_cnt",
                },
                depends_on=("s3", "s6"),
            ),
            PlanStepIR(step_id="s8", op="complete", params={"answer": "$var:diff_v"}, depends_on=("s7",)),
        ],
    )
    base_w8 = compile_task_plan(w_camel, reconcile_plan)
    assert base_w8.verifier.expected_answer == pytest.approx(10.5)

    # 2. _pick_row_from_cols prioritizes PK over non-unique fallback col ('status') on F2
    w_iss = _issue_tracking_small_points_world()
    # Target second row ('iss-login-2') while row 0 ('iss-auth-1') shares status='open'
    base_iss2 = compile_task_plan(w_iss, _issue_mut_res_plan(target_pk="iss-login-2"))
    f2_iss2 = apply_perturbations(base_iss2, ("F2_wrong_timeframe_or_relocated",), seed=19)
    assert run_proof_gate(f2_iss2).passed
    assert "iss-login-2" in f2_iss2.verifier.expected_db_diff["issue_hub.issues"]
    assert "iss-auth-1" not in f2_iss2.verifier.expected_db_diff["issue_hub.issues"]

    # 3. B=3 (U1 + CASCADE + C2) has non-colliding CASCADE_q1 keywords -> order_ok=True and 0 irrelevant asks
    b3_task = apply_perturbations(
        base_iss2,
        ("U1_db_entity_collision", "CASCADE_user_mistake", "C2_selective_n_candidates"),
        seed=41,
    )
    gate_b3 = run_proof_gate(b3_task)
    assert gate_b3.passed, f"B=3 failed ProofGate: {gate_b3.failures}"
    wrt = WorldRuntime(b3_task)
    try:
        run_episode(wrt, ScriptedPolicyBackend(b3_task.oracle_code_turns), max_turns=8)
        grade_b3 = wrt.grade()
        assert grade_b3.order_ok is True
        assert grade_b3.i_tgc == 1.0
        assert grade_b3.episode_score.num_irrelevant_asks == 0
    finally:
        wrt.close()

    # 4. _pluralize_goal_for_cascade handles hyphenated modifiers & trailing pronouns cleanly
    pluralized = _pluralize_goal_for_cascade(
        "Scan all desk passes, pick the reserved Tuesday hot-desk pass, and activate it.",
        "desk passes",
    )
    assert "hot-desk passes" in pluralized
    assert "hot-desk desk" not in pluralized
    assert "activate them" in pluralized.lower()

    # 5. scan_all on collection_membership(list) without container_fk raises crisp WorkflowCompileError
    w_desk = hydrate_db_prose_6b(build_deskops_studio_world(), OfflineTemplateLLM())
    bad_scan_mem = TaskPlanIR(
        plan_id="bad_scan_membership_list",
        archetype="W6_container_lifecycle",
        primary_apps=("desk_dir",),
        target_table="group_members",
        target_pk="MEM-1",
        summary_goal="List group members without container filter.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_dir"),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app="desk_dir",
                endpoint="list_group_members",
                params={"out_var": "rows_v", "filter": {}},
                depends_on=("s1",),
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": "$len:rows_v"}, depends_on=("s2",)),
        ],
    )
    with pytest.raises(WorkflowCompileError, match="requires filter=\\{'group_id': <id>\\}"):
        compile_task_plan(w_desk, bad_scan_mem)

    # 6. _check_world_features_and_persona rejects read-only container endpoints & create-only prose tables
    list_only_container = w_desk.model_copy(deep=True)
    for app in list_only_container.apps:
        app.endpoints = [
            ep
            for ep in app.endpoints
            if ep.kind not in ("batch_from_collection", "blob_store")
            and not (ep.kind == "collection_membership" and ep.membership_spec and ep.membership_spec.action != "list")
        ]
    c_errs = _check_world_features_and_persona(list_only_container, {"require_container_endpoint": True})
    assert any(e["code"] == "MISSING_MUTATING_CONTAINER_ENDPOINT" for e in c_errs)

    create_only_prose = _issue_tracking_small_points_world()
    create_only_prose.apps[0].tables[0].prose_columns = ("title",)
    create_only_prose.apps[0].tables[0].prose_embedded_fields = ("story_points",)
    create_only_prose.apps[0].tables[0].prose_target_column = "title"
    create_only_prose.apps[0].endpoints = [
        ep for ep in create_only_prose.apps[0].endpoints if ep.kind not in ("update", "delete", "state_transition")
    ]
    p_errs = _check_world_features_and_persona(create_only_prose, {"require_prose_embedded": True})
    assert any(e["code"] == "MISSING_PROSE_MUTATE_ENDPOINT" for e in p_errs)


def test_wave2_four_bug_fixes_int_membership_f5_blob_and_u1_f5_blind() -> None:
    # 1. int FK collection_membership runtime smoke test uses integer sentinel (no int('__missing_c__') crash)
    w_camel = _camel_id_vs_metric_world(include_metric=True)
    orders_app = next(a for a in w_camel.apps if a.name == "workOrders")
    orders_app.tables[0].seed_rows[2]["assetId"] = 101
    orders_app.endpoints[3].action_name = None
    orders_app.tables.append(
        TableIR(
            name="orderAssets",
            primary_key="linkId",
            columns=[
                ColumnIR(name="linkId", col_type="int"),
                ColumnIR(name="orderId", col_type="int", foreign_key="orders.orderId"),
                ColumnIR(name="assetId", col_type="int", foreign_key="gridAssets.assets.assetId"),
            ],
            seed_rows=[
                {"linkId": 1, "orderId": 201, "assetId": 101},
                {"linkId": 2, "orderId": 202, "assetId": 102},
                {"linkId": 3, "orderId": 203, "assetId": 101},
            ],
        )
    )
    orders_app.endpoints.extend(
        [
            EndpointIR(name="listOrderAssets", kind="list_paginated", table="orderAssets"),
            EndpointIR(
                name="addOrderAsset",
                kind="collection_membership",
                table="orderAssets",
                membership_spec=CollectionMembershipSpec(
                    table="orderAssets",
                    action="add",
                    container_fk="orderId",
                    member_fk="assetId",
                    container_target_table="orders",
                    member_target_table="gridAssets.assets",
                ),
            ),
            EndpointIR(
                name="removeOrderAsset",
                kind="collection_membership",
                table="orderAssets",
                membership_spec=CollectionMembershipSpec(
                    table="orderAssets",
                    action="remove",
                    container_fk="orderId",
                    member_fk="assetId",
                    container_target_table="orders",
                    member_target_table="gridAssets.assets",
                ),
            ),
        ]
    )
    rep_int_mem = validate_world_ir(w_camel, enforce_app_count=False, run_runtime_smoke=True)
    assert rep_int_mem.ok, f"Int FK collection_membership failed runtime smoke: {rep_int_mem.issues}"

    # 2. F5_true_abort cleanly rejects upsert blob_store(write) endpoints
    w_log = hydrate_db_prose_6b(build_logistics_dispatch_world(), OfflineTemplateLLM())
    blob_write_plan = TaskPlanIR(
        plan_id="w6_blob_write",
        archetype="W6_container_lifecycle",
        primary_apps=("dock_vault",),
        target_table="documents",
        target_pk="DOC-1",
        summary_goal="Write a team runbook document at a fresh path.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="dock_vault"),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="dock_vault",
                endpoint="write_doc",
                params={"static_args": {"path": "/notes/runbook.md", "content": "checklist"}, "out_var": "m"},
                depends_on=("s1",),
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
        ],
    )
    base_blob_write = compile_task_plan(w_log, blob_write_plan)
    with pytest.raises(PerturbationConflictError, match="blob_store\\(write\\)"):
        apply_perturbations(base_blob_write, ("F5_true_abort",), seed=9)

    # 3. U1_db_entity_collision + F5_true_abort passes ProofGate across all 4 sandboxes
    w_iss = _issue_tracking_small_points_world()
    base_iss = compile_task_plan(w_iss, _issue_mut_res_plan(target_pk="iss-login-2"))
    u1_f5 = apply_perturbations(base_iss, ("U1_db_entity_collision", "F5_true_abort"), seed=17)
    gate_u1_f5 = run_proof_gate(u1_f5)
    assert gate_u1_f5.passed, f"U1+F5 failed ProofGate: {gate_u1_f5.failures}"


def test_missing_required_write_literal_gate_w6_w7_w3_and_zero_false_positives() -> None:
    # 1. W6 blob_store(write): omitting path or content must fail with MISSING_REQUIRED_WRITE_LITERAL
    w_log = hydrate_db_prose_6b(build_logistics_dispatch_world(), OfflineTemplateLLM())
    blob_write_plan = TaskPlanIR(
        plan_id="w6_blob_solvability",
        archetype="W6_container_lifecycle",
        primary_apps=("dock_vault",),
        target_table="documents",
        target_pk="DOC-1",
        summary_goal="Write a new runbook note into the dock vault store.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="dock_vault"),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="dock_vault",
                endpoint="write_doc",
                params={
                    "static_args": {"path": "notes/runbook.md", "content": "Rotate staging tokens monthly."},
                    "out_var": "mut_res",
                },
                depends_on=("s1",),
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
        ],
    )
    base_w6 = compile_task_plan(w_log, blob_write_plan)
    c6 = apply_perturbations(base_w6, (), seed=21)
    assert ("path", "/notes/runbook.md") in c6.coarse_prompt.required_write_literals
    assert ("content", "Rotate staging tokens monthly.") in c6.coarse_prompt.required_write_literals

    bad_w6 = c6.model_copy(update={"prompt": "Write a new runbook note into the dock vault store at a fresh path."})
    rep_w6 = lint_compiled_task(bad_w6, rerun_oracle=False)
    assert not rep_w6.ok
    lit_errs = [i for i in rep_w6.issues if i.code == "MISSING_REQUIRED_WRITE_LITERAL"]
    assert len(lit_errs) == 2
    assert lint_compiled_task(c6, rerun_oracle=True).ok

    # 2. W7 / W3 non-system update: internal_note & numeric payout_estimate must be present
    w_iss = _issue_tracking_small_points_world()
    iss_tbl = w_iss.apps[0].tables[0]
    iss_tbl.prose_columns = ("title",)
    iss_tbl.prose_embedded_fields = ("story_points",)
    iss_tbl.prose_target_column = "title"
    iss_tbl.columns.append(ColumnIR(name="internal_note", col_type="str", nullable=True, default=""))
    for r in iss_tbl.seed_rows:
        r["internal_note"] = "pending_review"
    w_iss = hydrate_db_prose_6b(w_iss, OfflineTemplateLLM())
    w_iss.apps[0].endpoints.append(
        EndpointIR(
            name="update_issue_fields",
            kind="update",
            table="issues",
            required_fields=("issue_id",),
            writable_fields=("story_points", "internal_note"),
        )
    )
    w7_plan = TaskPlanIR(
        plan_id="w7_note_update",
        archetype="W7_prose_extraction_action",
        primary_apps=("issue_hub",),
        target_table="issues",
        target_pk="iss-login-2",
        summary_goal="Find the login issue with hidden story points and update its internal note.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="issue_hub"),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app="issue_hub",
                endpoint="list_issues",
                params={"out_var": "rows_v", "filter": {}},
                depends_on=("s1",),
            ),
            PlanStepIR(
                step_id="s3",
                op="parse_prose",
                app="issue_hub",
                table="issues",
                params={
                    "in_var": "rows_v",
                    "out_var": "parsed_v",
                    "prose_column": "title",
                    "patterns": {"pts": r"(\d+)"},
                },
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="filter",
                app="issue_hub",
                params={"in_var": "rows_v", "out_var": "picked", "where": {"issue_id": "iss-login-2"}},
                depends_on=("s3",),
            ),
            PlanStepIR(
                step_id="s5",
                op="mutate",
                app="issue_hub",
                endpoint="update_issue_fields",
                params={
                    "in_var": "picked",
                    "row_arg_map": {"issue_id": "issue_id"},
                    "static_args": {"internal_note": "flagged for controller review", "story_points": 12},
                    "out_var": "mut_res",
                },
                depends_on=("s4",),
            ),
            PlanStepIR(step_id="s6", op="complete", params={"answer": None}, depends_on=("s5",)),
        ],
    )
    base_w7 = compile_task_plan(w_iss, w7_plan)
    c7 = apply_perturbations(base_w7, (), seed=15)
    assert ("internal_note", "flagged for controller review") in c7.coarse_prompt.required_write_literals
    assert ("story_points", "12") in c7.coarse_prompt.required_write_literals
    # Literals already captured by parse_prose on seed rows are excluded from required_write_literals
    prose_plan = w7_plan.model_copy(deep=True)
    prose_plan.target_pk = "iss-auth-1"
    prose_plan.steps[3].params["where"] = {"issue_id": "iss-auth-1"}
    prose_plan.steps[4].params["static_args"] = {"internal_note": "flagged for controller review", "story_points": 5}
    base_prose = compile_task_plan(w_iss, prose_plan)
    prose_lits = extract_required_write_literals(w_iss, prose_plan, base_prose.verifier)
    assert prose_lits == (("internal_note", "flagged for controller review"),)

    bad_w7 = c7.model_copy(
        update={"prompt": "Find the login issue and update its internal note and points to a new value."}
    )
    rep_w7 = lint_compiled_task(bad_w7, rerun_oracle=False)
    assert not rep_w7.ok
    assert any(i.code == "MISSING_REQUIRED_WRITE_LITERAL" and "internal_note" in i.message for i in rep_w7.issues)
    assert lint_compiled_task(c7, rerun_oracle=True).ok

    # 3. Numeric boundary matching: ISO dates/emails/paths never satisfy short numeric write literals
    assert not prompt_contains_write_literal("Schedule it for 2025-05-16T10:46:00-05:00.", "5")
    assert not prompt_contains_write_literal("Write doc at /orders/ord_5/receipt.txt.", "5")
    assert prompt_contains_write_literal("Update the invoice total to $180.00.", "180")
    assert prompt_contains_write_literal("Set payout estimate to 750.", "750")

    # 4. Zero false positives across all 13 reference suite tasks (including F3 reschedule & W6 attach)
    ref_tasks = compile_reference_suite(seed=42, split="train_synth")
    for rt in ref_tasks:
        rep_rt = lint_compiled_task(rt, rerun_oracle=True)
        assert rep_rt.ok, f"Reference task {rt.task_id} failed linter: {rep_rt.issues}"

    w_clinic = hydrate_db_prose_6b(build_clinic_ops_world(), OfflineTemplateLLM())
    f3_plan = TaskPlanIR(
        plan_id="clinic_f3_exclude",
        archetype="W5_temporal_arithmetic",
        primary_apps=("clinic_sched",),
        target_table="visits",
        target_pk="501",
        summary_goal="Reschedule Nadia's cardiology visit.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="clinic_sched"),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app="clinic_sched",
                endpoint="list_visits",
                params={"out_var": "v", "filter": {}},
                depends_on=("s1",),
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                app="clinic_sched",
                params={"in_var": "v", "out_var": "picked", "where": {"visit_id": 501}},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="clinic_sched",
                endpoint="reschedule_visit",
                params={
                    "in_var": "picked",
                    "row_arg_map": {"visit_id": "visit_id"},
                    "static_args": {"scheduled_at": "2026-02-23T11:00:00+00:00"},
                },
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}, depends_on=("s4",)),
        ],
    )
    f3_task = apply_perturbations(
        compile_task_plan(w_clinic, f3_plan),
        ("F3_temporal_or_stock_violation",),
        seed=8,
    )
    assert (
        extract_required_write_literals(
            f3_task.world_ir,
            f3_task.task_plan_ir,
            f3_task.verifier,
            k_allowed=f3_task.k_allowed,
            forbidden_leak_tokens=f3_task.forbidden_leak_tokens,
        )
        == ()
    )


def test_call_6a_write_literals_repair_and_softened_f3_f4_prose() -> None:
    # Preserve exact 2-parameter signature on write_prompt_6a
    assert list(inspect.signature(write_prompt_6a).parameters.keys()) == ["coarse_prompt", "llm"]

    w_log = hydrate_db_prose_6b(build_logistics_dispatch_world(), OfflineTemplateLLM())
    blob_write_plan = TaskPlanIR(
        plan_id="w6_6a_repair",
        archetype="W6_container_lifecycle",
        primary_apps=("dock_vault",),
        target_table="documents",
        target_pk="DOC-1",
        summary_goal="Write a customs checklist into the dock vault store.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="dock_vault"),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="dock_vault",
                endpoint="write_doc",
                params={
                    "static_args": {"path": "/notes/customs.txt", "content": "Checklist 1"},
                    "out_var": "mut_res",
                },
                depends_on=("s1",),
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
        ],
    )
    base_w6 = compile_task_plan(w_log, blob_write_plan)

    # 1. OfflineTemplateLLM receives required_write_literals and emits valid prompt
    off = OfflineTemplateLLM()
    f4_w6 = apply_perturbations(base_w6, ("F4_missing_api_capability_pivot",), seed=13)
    written_off = write_prompt_6a(f4_w6.coarse_prompt, off)
    payload_6a = json.loads(off.calls[0]["user"])
    assert {"field": "path", "value": "/notes/customs.txt"} in payload_6a["required_write_literals"]
    assert {"field": "content", "value": "Checklist 1"} in payload_6a["required_write_literals"]
    assert "/notes/customs.txt" in written_off
    assert "Checklist 1" in written_off

    # 2. If a live LLM drops write literals from 6A prose, deterministic repair restores them cleanly
    f4_clause = f4_w6.coarse_prompt.required_verbatim_clauses[0]
    f4_ep = f4_w6.coarse_prompt.required_verbatim_tokens[0]

    class _DroppingLLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            del system, user, json_mode
            return json.dumps({"prompt": f"Write a customs checklist into the dock vault store. {f4_clause}"})

    repaired_prompt = write_prompt_6a(f4_w6.coarse_prompt, _DroppingLLM())
    assert "/notes/customs.txt" in repaired_prompt
    assert "Checklist 1" in repaired_prompt
    assert f4_ep in repaired_prompt
    cand_repaired = f4_w6.model_copy(update={"prompt": repaired_prompt})
    assert lint_compiled_task(cand_repaired, rerun_oracle=True).ok

    # 3. Verify softened F3 and F4 templates contain zero robotic boilerplate and pass ProofGate + Linter
    assert "Attempt automated" not in f4_w6.prompt
    assert "Try automated" not in f4_w6.prompt
    assert "bulk_auto_" not in f4_w6.prompt
    assert f4_ep in f4_w6.prompt
    assert f4_clause in f4_w6.prompt
    assert run_proof_gate(f4_w6).passed
    assert lint_compiled_task(f4_w6, rerun_oracle=True).ok

    w_iss = _issue_tracking_small_points_world()
    base_f3 = compile_task_plan(w_iss, _issue_mut_res_plan(target_pk="iss-login-2"))
    f3_cand = apply_perturbations(base_f3, ("F3_temporal_or_stock_violation",), seed=5)
    assert "Initial requested" not in f3_cand.prompt
    assert run_proof_gate(f3_cand).passed
    assert lint_compiled_task(f3_cand, rerun_oracle=True).ok
