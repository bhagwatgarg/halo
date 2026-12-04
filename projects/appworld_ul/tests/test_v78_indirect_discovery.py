"""Deterministic schema-driven tests for AppWorld-UL v7.8 indirect cross-app discovery."""

from __future__ import annotations

import json
import math
import re
from types import SimpleNamespace
from typing import Any

import pytest

from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.runtime import compiled_spec_to_perturbed_task_spec
from projects.appworld_ul.compiler.schema import (
    ALL_DISCOVERY_MODES,
    AppIR,
    ColumnIR,
    EndpointIR,
    KnowledgePairSpec,
    OwnerProfileIR,
    PlanStepIR,
    StateMachineIR,
    TableIR,
    TaskPlanIR,
    TransitionRule,
    WorldIR,
    WorldPersonaCard,
)
from projects.appworld_ul.datagen.authoring import (
    author_and_gate_task,
    check_discoverable_withholding,
    run_prompt_gate,
)
from projects.appworld_ul.datagen.balancer import (
    DiversityBalancer,
    extract_discovery_mode,
    load_prompt_discovery_weights,
    normalize_discovery_weights,
)
from projects.appworld_ul.datagen.diversity import audit_dataset_diversity, format_diversity_markdown
from projects.appworld_ul.datagen.personas import load_persona_config
from projects.appworld_ul.datagen.perturb import (
    PerturbationConflictError,
    apply_perturbations,
    sample_op_combos_for_rounds,
)
from projects.appworld_ul.datagen.task_plan import (
    WorkflowCompileError,
    compile_task_plan,
    discover_hub_prose_links,
    has_hub_prose_capability,
)
from projects.appworld_ul.datagen.world_gen import expand_world_rows
from projects.appworld_ul.llm.decision import _STAGE1_QUESTIONS, _STAGE2_QUESTIONS, DecisionGate
from projects.appworld_ul.user_sim.simulator import OpenAICompatibleUserBackend


def _make_world(*, int_target_pk: bool = False, include_hub_prose: bool = True) -> WorldIR:
    """Build a synthetic multi-app world for schema-driven indirect discovery tests."""
    app_hub = AppIR(
        name="field_notes",
        description="Operational field notes and handoff messages.",
        requires_login=True,
        tables=[
            TableIR(
                name="memos",
                primary_key="memo_id",
                prose_columns=("body",),
                prose_target_column="body",
                columns=[
                    ColumnIR(name="memo_id", col_type="str"),
                    ColumnIR(name="subject", col_type="str"),
                    ColumnIR(name="topic", col_type="str"),
                    ColumnIR(name="body", col_type="str"),
                    ColumnIR(name="created_at", col_type="datetime"),
                ],
                seed_rows=[
                    {
                        "memo_id": "MEM-1",
                        "subject": "Evening dock handoff",
                        "topic": "dock",
                        "body": "Cold chain inspected; follow-up regarding shipment 102."
                        if int_target_pk
                        else "Cold chain inspected; follow-up regarding shipment SHP-102.",
                        "created_at": "2026-05-01T07:30:00+00:00",
                    },
                    {
                        "memo_id": "MEM-2",
                        "subject": "Morning safety check",
                        "topic": "safety",
                        "body": "Routine inspection completed with zero anomalies.",
                        "created_at": "2026-05-01T08:00:00+00:00",
                    },
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(name="list_memos", kind="list_paginated", table="memos", filterable_columns=("subject", "topic")),
        ],
    )

    pk_type = "int" if int_target_pk else "str"
    s_pks: list[Any] = [101, 102, 103, 104] if int_target_pk else ["SHP-101", "SHP-102", "SHP-103", "SHP-104"]

    app_ops = AppIR(
        name="fleet_ops",
        description="Fleet shipment tracking and approvals.",
        requires_login=True,
        tables=[
            TableIR(
                name="shipments",
                primary_key="shipment_id",
                columns=[
                    ColumnIR(name="shipment_id", col_type=pk_type),
                    ColumnIR(name="route_code", col_type="str"),
                    ColumnIR(name="cargo_label", col_type="str"),
                    ColumnIR(name="carrier_tier", col_type="enum", enum_values=("standard", "priority", "frozen")),
                    ColumnIR(name="state", col_type="enum", enum_values=("queued", "dispatched", "closed")),
                    ColumnIR(name="weight_kg", col_type="int"),
                    ColumnIR(name="notes", col_type="str"),
                    ColumnIR(name="due_at", col_type="datetime"),
                ],
                seed_rows=[
                    {
                        "shipment_id": s_pks[0],
                        "route_code": "RT-NORTH",
                        "cargo_label": "Glacier Assay Batch",
                        "carrier_tier": "priority",
                        "state": "queued",
                        "weight_kg": 45,
                        "notes": "pending_review",
                        "due_at": "2026-06-15T10:00:00+00:00",
                    },
                    {
                        "shipment_id": s_pks[1],
                        "route_code": "RT-NORTH",
                        "cargo_label": "Cryo Reagent Crate",
                        "carrier_tier": "priority",
                        "state": "queued",
                        "weight_kg": 22,
                        "notes": "pending_review",
                        "due_at": "2026-06-18T10:00:00+00:00",
                    },
                    {
                        "shipment_id": s_pks[2],
                        "route_code": "RT-SOUTH",
                        "cargo_label": "Solar Cell Pallet",
                        "carrier_tier": "standard",
                        "state": "queued",
                        "weight_kg": 18,
                        "notes": "pending_review",
                        "due_at": "2026-06-12T10:00:00+00:00",
                    },
                    {
                        "shipment_id": s_pks[3],
                        "route_code": "RT-SOUTH",
                        "cargo_label": "Archive Sensor Box",
                        "carrier_tier": "frozen",
                        "state": "closed",
                        "weight_kg": 60,
                        "notes": "done",
                        "due_at": "2026-06-09T10:00:00+00:00",
                    },
                ],
            ),
            TableIR(
                name="route_alerts",
                primary_key="alert_id",
                columns=[
                    ColumnIR(name="alert_id", col_type="str"),
                    ColumnIR(name="shipment_id", col_type=pk_type),
                    ColumnIR(name="route_code", col_type="str"),
                    ColumnIR(name="severity", col_type="enum", enum_values=("low", "high")),
                ],
                seed_rows=[
                    {"alert_id": "AL-1", "shipment_id": s_pks[0], "route_code": "RT-NORTH", "severity": "high"},
                    {"alert_id": "AL-2", "shipment_id": s_pks[2], "route_code": "RT-SOUTH", "severity": "low"},
                ],
            ),
        ],
        state_machines=[
            StateMachineIR(
                name="shipment_sm",
                table="shipments",
                status_column="state",
                states=("queued", "dispatched", "closed"),
                initial_states=("queued",),
                terminal_states=("closed",),
                transitions=[
                    TransitionRule(from_state="queued", to_state="dispatched", action_name="dispatch"),
                    TransitionRule(from_state="dispatched", to_state="closed", action_name="close"),
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(name="list_shipments", kind="list_paginated", table="shipments", filterable_columns=("state", "route_code")),
            EndpointIR(name="list_alerts", kind="list_paginated", table="route_alerts", filterable_columns=("severity", "route_code")),
            EndpointIR(
                name="update_shipment",
                kind="update",
                table="shipments",
                required_fields=("shipment_id",),
                writable_fields=("notes", "weight_kg", "due_at"),
            ),
            EndpointIR(
                name="transition_shipment",
                kind="state_transition",
                table="shipments",
                required_fields=("shipment_id", "action_name"),
                state_machine="shipment_sm",
            ),
        ],
    )

    app_audit = AppIR(
        name="audit_ledger",
        description="Carrier verification ledger.",
        requires_login=True,
        tables=[
            TableIR(
                name="route_reviews",
                primary_key="review_id",
                columns=[
                    ColumnIR(name="review_id", col_type="str"),
                    ColumnIR(name="route_code", col_type="str"),
                    ColumnIR(name="clearance", col_type="enum", enum_values=("approved", "hold")),
                    ColumnIR(name="fee_limit", col_type="int"),
                ],
                seed_rows=[
                    {"review_id": "RV-1", "route_code": "RT-NORTH", "clearance": "hold", "fee_limit": 80},
                    {"review_id": "RV-2", "route_code": "RT-SOUTH", "clearance": "approved", "fee_limit": 20},
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(name="list_reviews", kind="list_paginated", table="route_reviews", filterable_columns=("clearance",)),
        ],
    )

    apps = [app_hub, app_ops, app_audit] if include_hub_prose else [app_ops, app_audit]
    return WorldIR(
        world_id=f"w_v78_{'int' if int_target_pk else 'str'}_{'hub' if include_hub_prose else 'nohub'}",
        domain="logistics_dispatch",
        domain_tags=("ops_logistics",),
        world_now="2026-05-01T09:00:00+00:00",
        owner_profile=OwnerProfileIR(
            name="Devon Brooks",
            email="devon@example.test",
            handle="dbrooks",
            role="operations coordinator",
            timezone="America/New_York",
        ),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="numeric" if int_target_pk else "prefixed",
        apps=apps,
        persona_card=WorldPersonaCard(setting_kind="work", occupation="operations coordinator", region="us", city="Austin"),
    )


def _make_hub_plan(world: WorldIR, *, target_pk: Any = "SHP-102", link: dict[str, Any] | None = None) -> TaskPlanIR:
    pat = link["extract_pattern"] if link else r"(?i)regarding\s+shipment\s*[:#-]?\s*([A-Za-z]+[-_][A-Za-z0-9_-]+)"
    cue_val = link["hub_cue_value"] if link else "Evening dock handoff"
    cue_col = link["hub_cue_col"] if link else "subject"
    return TaskPlanIR(
        plan_id="p_hub_note",
        archetype="W7_prose_extraction_action",
        primary_apps=("field_notes", "fleet_ops"),
        target_table="shipments",
        target_pk=str(target_pk),
        complexity_tier="single_write",
        app_topology="cross_app_read_act",
        discovery_mode="hub_note_message",
        discovery_entry_cue=f"Check the {cue_val} field note to find which shipment needs notes set to cleared.",
        summary_goal=f"Read the {cue_val} field note and update the referenced shipment notes to cleared.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="field_notes", endpoint="list_memos", params={"out_var": "memos"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "memos", "where": {cue_col: cue_val}, "out_var": "hub_row"}),
            PlanStepIR(
                step_id="s3",
                op="parse_prose",
                params={"in_var": "hub_row", "prose_column": "body", "patterns": {"shipment_ref": pat}, "out_var": "parsed_hub"},
            ),
            PlanStepIR(step_id="s4", op="scan_all", app="fleet_ops", endpoint="list_shipments", params={"out_var": "ships"}),
            PlanStepIR(
                step_id="s5",
                op="filter",
                params={"in_var": "ships", "join_var": "parsed_hub", "left_key": "shipment_id", "right_key": "shipment_ref", "out_var": "picked"},
            ),
            PlanStepIR(
                step_id="s6",
                op="mutate",
                app="fleet_ops",
                endpoint="update_shipment",
                params={
                    "in_var": "picked",
                    "row_arg_map": {"shipment_id": "shipment_id"},
                    "static_args": {"notes": "cleared"},
                    "out_var": "res",
                },
            ),
            PlanStepIR(step_id="s7", op="complete", params={"answer": None, "status": "success"}),
        ],
    )


def _make_ranked_plan() -> TaskPlanIR:
    return TaskPlanIR(
        plan_id="p_rel_ranked",
        archetype="W5_temporal_arithmetic",
        primary_apps=("fleet_ops",),
        target_table="shipments",
        target_pk="SHP-101",
        complexity_tier="single_write",
        app_topology="single_app_deep",
        discovery_mode="relational_ranked",
        discovery_entry_cue="highest-weight queued shipment",
        summary_goal="Update the heaviest queued shipment to set notes to priority_checked and due date to 2026-07-02T11:00:00+00:00.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="fleet_ops", endpoint="list_shipments", params={"out_var": "ships"}),
            PlanStepIR(
                step_id="s2",
                op="filter",
                params={"in_var": "ships", "where": {"state": "queued"}, "sort_by": "weight_kg", "descending": True, "limit": 1, "out_var": "heaviest"},
            ),
            PlanStepIR(
                step_id="s3",
                op="mutate",
                app="fleet_ops",
                endpoint="update_shipment",
                params={
                    "in_var": "heaviest",
                    "row_arg_map": {"shipment_id": "shipment_id"},
                    "static_args": {"notes": "priority_checked", "due_at": "2026-07-02T11:00:00+00:00"},
                    "out_var": "res",
                },
            ),
            PlanStepIR(step_id="s4", op="complete", params={"answer": None, "status": "success"}),
        ],
    )


def test_yaml_config_and_weight_normalization() -> None:
    """Verify prompt_discovery_weights loading, unit normalization, and strict validation."""
    cfg = load_persona_config()
    raw_weights = cfg["datagen"]["prompt_discovery_weights"]
    assert set(raw_weights) == set(ALL_DISCOVERY_MODES)
    assert math.isclose(sum(raw_weights.values()), 1.0, rel_tol=1e-6)

    loaded = load_prompt_discovery_weights()
    assert loaded == pytest.approx({"hub_note_message": 0.35, "relational_ranked": 0.35, "direct_named": 0.30})

    norm = normalize_discovery_weights({"hub_note_message": 7.0, "relational_ranked": 7.0, "direct_named": 6.0})
    assert norm == pytest.approx({"hub_note_message": 0.35, "relational_ranked": 0.35, "direct_named": 0.30})
    assert math.isclose(sum(norm.values()), 1.0, rel_tol=1e-9)

    with pytest.raises(ValueError, match="Unknown"):
        normalize_discovery_weights({"bogus_mode": 1.0})
    with pytest.raises(ValueError, match="non-negative"):
        normalize_discovery_weights({"hub_note_message": -0.5, "relational_ranked": 1.0, "direct_named": 1.0})
    with pytest.raises(ValueError, match="positive sum"):
        normalize_discovery_weights({"hub_note_message": 0.0, "relational_ranked": 0.0, "direct_named": 0.0})


def test_balancer_deficit_lifting_and_diversity_audit() -> None:
    """Verify deficit-lifting across all 3 modes, single_app_deep fallback, and diversity audit reporting."""
    bal = DiversityBalancer()
    picks_multi = [
        bal.pick_discovery_mode(
            native_app_count=3,
            has_hub_prose_links=True,
            app_topology="cross_app_read_act",
            archetype="W1_multi_hop_join_mutate",
            seed=s,
        )
        for s in range(40)
    ]
    assert set(picks_multi) == {"hub_note_message", "relational_ranked", "direct_named"}
    assert abs(picks_multi.count("hub_note_message") / 40 - 0.35) <= 0.10
    assert abs(picks_multi.count("relational_ranked") / 40 - 0.35) <= 0.10
    assert abs(picks_multi.count("direct_named") / 40 - 0.30) <= 0.10

    # single_app_deep or worlds without hub prose links must fall back cleanly to relational_ranked / direct_named
    bal_single = DiversityBalancer()
    single_picks = [
        bal_single.pick_discovery_mode(
            native_app_count=1,
            has_hub_prose_links=True,
            app_topology="single_app_deep",
            seed=s,
        )
        for s in range(20)
    ]
    assert "hub_note_message" not in single_picks
    assert set(single_picks) == {"relational_ranked", "direct_named"}

    no_hub_picks = [
        bal_single.pick_discovery_mode(
            native_app_count=3,
            has_hub_prose_links=False,
            app_topology="cross_app_read_act",
            seed=s,
        )
        for s in range(20)
    ]
    assert "hub_note_message" not in no_hub_picks

    # Audit reporting on compiled tasks + SimpleNamespace resilience
    world = _make_world()
    hub_task = apply_perturbations(compile_task_plan(world, _make_hub_plan(world)), (), seed=1)
    rel_task = apply_perturbations(compile_task_plan(world, _make_ranked_plan()), (), seed=2)
    direct_plan = TaskPlanIR(
        plan_id="p_dir",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("fleet_ops",),
        target_table="shipments",
        target_pk="SHP-103",
        discovery_mode="direct_named",
        summary_goal="Update shipment SHP-103 notes to checked.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="fleet_ops", endpoint="list_shipments", params={"out_var": "s"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "s", "where": {"shipment_id": "SHP-103"}, "out_var": "p"}),
            PlanStepIR(step_id="s3", op="mutate", app="fleet_ops", endpoint="update_shipment", params={"in_var": "p", "row_arg_map": {"shipment_id": "shipment_id"}, "static_args": {"notes": "checked"}}),
            PlanStepIR(step_id="s4", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    dir_task = apply_perturbations(compile_task_plan(world, direct_plan), (), seed=3)

    assert extract_discovery_mode(SimpleNamespace(task_id="mock_1")) == "direct_named"
    audit = audit_dataset_diversity([hub_task, rel_task, dir_task])
    assert audit["discovery_mode_counts"] == {"hub_note_message": 1, "relational_ranked": 1, "direct_named": 1}
    assert audit["discovery_mode_shares"] == {
        "hub_note_message": 0.3333,
        "relational_ranked": 0.3333,
        "direct_named": 0.3333,
    }
    assert set(audit["distribution_coverage"]["discovery_mode"]) == set(ALL_DISCOVERY_MODES)
    md = format_diversity_markdown(audit)
    assert "Discovery Modes" in md


def test_hub_note_message_grounding_and_proof_gate() -> None:
    """Verify world hydration, discover_hub_prose_links (str & int PKs), ProofGate pass, and leak guards."""
    # 1. World with no pre-existing cross-app prose clues gets hydrated cleanly by expand_world_rows
    world_raw = _make_world(int_target_pk=True, include_hub_prose=True)
    for row in world_raw.apps[0].tables[0].seed_rows:
        row["body"] = "Daily handover memo checked."
    expanded = expand_world_rows(world_raw, seed=19, min_rows=10, max_rows=12)
    assert has_hub_prose_capability(expanded) is True
    links = discover_hub_prose_links(expanded)
    assert links, "Expected schema-driven hub prose link after expand_world_rows"
    top_link = links[0]
    assert top_link["hub_app"] == "field_notes"
    assert top_link["target_app"] == "fleet_ops"
    assert top_link["sample_extracted"]

    # Compile + ProofGate for integer-PK hub_note_message
    plan_int = _make_hub_plan(expanded, target_pk=top_link["sample_extracted"], link=top_link)
    base_int = compile_task_plan(expanded, plan_int)
    task_int = apply_perturbations(base_int, ("C1_conditional_trigger_positive",), seed=4)
    assert str(top_link["sample_extracted"]) in task_int.coarse_prompt.discoverable_from_db
    assert run_proof_gate(task_int).passed

    # 2. String-PK hub_note_message ProofGate pass (clean & U4)
    world_str = _make_world(int_target_pk=False, include_hub_prose=True)
    base_str = compile_task_plan(world_str, _make_hub_plan(world_str))
    for ops in ((), ("U4_missing_write_param",)):
        t_str = apply_perturbations(base_str, ops, seed=9)
        pg = run_proof_gate(t_str)
        assert pg.passed, f"hub_note_message ProofGate failed for {ops}: {pg.failures}"
        assert "SHP-102" in t_str.coarse_prompt.discoverable_from_db
        assert "Cryo Reagent Crate" in t_str.coarse_prompt.discoverable_from_db

    # 3. Reject hub_note_message if it is unconsumed OR hardcodes target PK OR leaks discoverable target in summary_goal
    bad_pk_plan = _make_hub_plan(world_str)
    bad_pk_plan.steps[4] = PlanStepIR(
        step_id="s5",
        op="filter",
        params={"in_var": "ships", "where": {"shipment_id": "SHP-102"}, "out_var": "picked"},
    )
    with pytest.raises(WorkflowCompileError, match="never consumed"):
        compile_task_plan(world_str, bad_pk_plan)

    bad_pk_consumed = _make_hub_plan(world_str)
    bad_pk_consumed.steps[4] = PlanStepIR(
        step_id="s5",
        op="filter",
        params={"in_var": "ships", "join_var": "parsed_hub", "left_key": "shipment_id", "right_key": "shipment_ref", "where": {"shipment_id": "SHP-102"}, "out_var": "picked"},
    )
    with pytest.raises(WorkflowCompileError, match="must NOT filter downstream"):
        compile_task_plan(world_str, bad_pk_consumed)

    bad_goal_plan = _make_hub_plan(world_str).model_copy(
        update={"summary_goal": "Read the Evening dock handoff note and update shipment SHP-102 notes to cleared."}
    )
    with pytest.raises(WorkflowCompileError, match="leaks discoverable_from_db"):
        compile_task_plan(world_str, bad_goal_plan)


def test_relational_ranked_primitives_and_tie_guard() -> None:
    """Verify relational_ranked ProofGate execution across sort+limit, group_argmax, set_diff, join_var, and W8."""
    world = _make_world(int_target_pk=False, include_hub_prose=True)

    # 1. filter(sort_by, descending, limit=1) -> mutate
    base_rank = compile_task_plan(world, _make_ranked_plan())
    task_rank = apply_perturbations(base_rank, ("U4_missing_write_param",), seed=12)
    assert "SHP-101" in task_rank.coarse_prompt.discoverable_from_db
    assert "Glacier Assay Batch" in task_rank.coarse_prompt.discoverable_from_db
    assert run_proof_gate(task_rank).passed

    # Reject ambiguous tie at cutoff!
    world_tie = world.model_copy(deep=True)
    world_tie.apps[1].tables[0].seed_rows[1]["weight_kg"] = 45  # tie with SHP-101
    with pytest.raises(WorkflowCompileError, match="ambiguous tie"):
        compile_task_plan(world_tie, _make_ranked_plan())

    # 2. aggregate(mode='group_argmax', return_rows=True) on datetime column -> batch mutate
    plan_grp = TaskPlanIR(
        plan_id="p_grp_argmax",
        archetype="W5_temporal_arithmetic",
        primary_apps=("fleet_ops",),
        target_table="shipments",
        target_pk="SHP-102",
        complexity_tier="batch_multi_row",
        app_topology="single_app_deep",
        discovery_mode="relational_ranked",
        discovery_entry_cue="latest queued shipment per route",
        summary_goal="Update all queued shipments with the latest due date per route to set notes to latest_route.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="fleet_ops", endpoint="list_shipments", params={"out_var": "ships"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "ships", "where": {"state": "queued"}, "out_var": "q"}),
            PlanStepIR(
                step_id="s3",
                op="aggregate",
                params={"in_var": "q", "mode": "group_argmax", "group_by": "route_code", "metric_field": "due_at", "return_rows": True, "out_var": "winners"},
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="fleet_ops",
                endpoint="update_shipment",
                params={"in_var": "winners", "row_arg_map": {"shipment_id": "shipment_id"}, "static_args": {"notes": "latest_route"}, "out_var": "res"},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    t_grp = apply_perturbations(compile_task_plan(world, plan_grp), (), seed=5)
    assert {"SHP-102", "SHP-103"}.issubset(set(t_grp.coarse_prompt.discoverable_from_db))
    assert run_proof_gate(t_grp).passed

    # 3. set_diff (queued shipments without any route alert) -> mutate
    plan_diff = TaskPlanIR(
        plan_id="p_set_diff",
        archetype="W3_set_difference_gap",
        primary_apps=("fleet_ops",),
        target_table="shipments",
        target_pk="SHP-102",
        complexity_tier="single_write",
        app_topology="single_app_deep",
        discovery_mode="relational_ranked",
        discovery_entry_cue="queued shipment missing a route alert",
        summary_goal="Update the queued shipment that has no route alert to set notes to alert_free.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="fleet_ops", endpoint="list_shipments", params={"out_var": "ships"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "ships", "where": {"state": "queued"}, "out_var": "q"}),
            PlanStepIR(step_id="s3", op="scan_all", app="fleet_ops", endpoint="list_alerts", params={"out_var": "alerts"}),
            PlanStepIR(step_id="s4", op="set_diff", params={"left_var": "q", "right_var": "alerts", "left_key": "shipment_id", "right_key": "shipment_id", "out_var": "missing_alerts"}),
            PlanStepIR(step_id="s5", op="mutate", app="fleet_ops", endpoint="update_shipment", params={"in_var": "missing_alerts", "row_arg_map": {"shipment_id": "shipment_id"}, "static_args": {"notes": "alert_free"}}),
            PlanStepIR(step_id="s6", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    t_diff = apply_perturbations(compile_task_plan(world, plan_diff), (), seed=6)
    assert "SHP-102" in t_diff.coarse_prompt.discoverable_from_db
    assert run_proof_gate(t_diff).passed

    # 4. Cross-app join_var + W8 top_k_list
    plan_join = TaskPlanIR(
        plan_id="p_join_w8",
        archetype="W8_readonly_analytical_qa",
        primary_apps=("audit_ledger", "fleet_ops"),
        target_table="shipments",
        complexity_tier="single_write",
        app_topology="cross_app_read_act",
        discovery_mode="relational_ranked",
        discovery_entry_cue="top 2 queued shipments on hold routes by weight",
        summary_goal="List the cargo labels of the top 2 queued shipments by weight on routes placed on hold.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="audit_ledger", endpoint="list_reviews", params={"out_var": "revs"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "revs", "where": {"clearance": "hold"}, "out_var": "held_routes"}),
            PlanStepIR(step_id="s3", op="scan_all", app="fleet_ops", endpoint="list_shipments", params={"out_var": "ships"}),
            PlanStepIR(step_id="s4", op="filter", params={"in_var": "ships", "join_var": "held_routes", "left_key": "route_code", "right_key": "route_code", "where": {"state": "queued"}, "out_var": "held_ships"}),
            PlanStepIR(step_id="s5", op="aggregate", params={"in_var": "held_ships", "mode": "top_k_list", "sort_by": "weight_kg", "field": "cargo_label", "limit": 2, "descending": True, "out_var": "top_labels"}),
            PlanStepIR(step_id="s6", op="complete", params={"answer": "$var:top_labels", "status": "success"}),
        ],
    )
    t_w8 = apply_perturbations(compile_task_plan(world, plan_join), (), seed=7)
    assert t_w8.verifier.expected_answer == "Glacier Assay Batch, Cryo Reagent Crate"
    assert "Glacier Assay Batch" in t_w8.coarse_prompt.discoverable_from_db
    assert run_proof_gate(t_w8).passed


def test_dual_exclusion_withholding_and_usersim_guards() -> None:
    """Enforce discoverable_from_db withholding across Turn 1, k_allowed, retry recovery, and UserSim."""
    world = _make_world(int_target_pk=False, include_hub_prose=True)
    base_hub = compile_task_plan(world, _make_hub_plan(world))
    base_rank = compile_task_plan(world, _make_ranked_plan())

    # Incompatible ops rejected on indirect plans
    with pytest.raises(PerturbationConflictError, match="incompatible"):
        apply_perturbations(base_hub, ("U1_db_entity_collision",), seed=1)
    assert all("U1_db_entity_collision" not in b for b in sample_op_combos_for_rounds(base_rank, 1, seed=2))

    # Compatible ops keep k_allowed answers free of discoverable_from_db AND preserve required_evidence_tokens
    compat_bundles = [
        ("C0_negative_control",),
        ("U4_missing_write_param",),
        ("C1_conditional_trigger_positive",),
        ("C4_denied_confirmation",),
        ("F4_missing_api_capability_pivot",),
        ("F6_wrong_user_fact",),
        ("CASCADE_invalid_param",),
    ]
    for idx, ops in enumerate(compat_bundles):
        spec = apply_perturbations(base_rank, ops, seed=20 + idx)
        assert not check_discoverable_withholding(spec), f"Withholding failed for {ops}"
        assert spec.coarse_prompt.target_surface_terms == ()
        assert "SHP-101" not in spec.coarse_prompt.required_verbatim_tokens
        assert run_proof_gate(spec).passed

    # Turn-1 spoon-feeding triggers deterministic gate failure + author_and_gate_task [RETRY CORRECTION]
    spec_u4 = apply_perturbations(base_rank, ("U4_missing_write_param",), seed=31)
    spoon_fed = spec_u4.model_copy(update={"prompt": "Update shipment SHP-101 (Glacier Assay Batch) notes and due date."})
    errs = run_prompt_gate(spoon_fed)
    assert any("spoon-feeds" in e for e in errs)

    # k_allowed containing a discoverable target violates dual-exclusion
    leaked_k = spec_u4.model_copy(
        update={
            "prompt": "Update the heaviest queued shipment notes and due date.",
            "k_allowed": [
                KnowledgePairSpec(
                    item_id="bad_k",
                    kind="allowed",
                    question="What due date?",
                    answer="Use July 2, 2026 for SHP-101.",
                )
            ],
        }
    )
    assert any("Dual-exclusion violation" in e for e in check_discoverable_withholding(leaked_k))

    # author_and_gate_task retries with [RETRY CORRECTION] when Call A draft leaks discoverable target
    seen_sys_prompts: list[str] = []

    class _FakeAuthorClient:
        def complete_json(self, msgs: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            if kwargs.get("stage") == "CALL_B_KNOWLEDGE":
                return {"items": [{"item_id": k.item_id, "question": k.question, "answer": k.answer} for k in spec_u4.k_allowed]}, {}
            seen_sys_prompts.append(str(msgs[0]["content"]))
            if len(seen_sys_prompts) == 1:
                return {"prompt": "Update SHP-101 notes and due date."}, {}
            return {"prompt": "Please update the heaviest queued shipment's notes and due date."}, {}

    stats: dict[str, int] = {}
    authored, auth_errs = author_and_gate_task(spec_u4, llm_client=_FakeAuthorClient(), stats=stats)  # type: ignore[arg-type]
    assert not auth_errs and authored is not None
    assert stats.get("call_a_recovered_on_retry") == 1
    assert "[RETRY CORRECTION]" in seen_sys_prompts[1]
    assert "SHP-101" not in authored.prompt

    # UserSim prompt includes rule (5) and guardrails block unasked DB-discoverable target leaks
    pspec = compiled_spec_to_perturbed_task_spec(spec_u4)
    backend = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:1/v1", model="dummy", api_key="EMPTY")
    msgs = backend._build_messages("Which shipment should I update?", pspec, frozenset(), ())
    assert "Indirect DB discovery" in msgs[0]["content"]
    assert "SHP-101" not in msgs[0]["content"]

    oos_leak = json.dumps({
        "matched_item_ids": [],
        "matched_rule_ids": [],
        "matched_prohibited_ids": [],
        "out_of_scope": True,
        "response": "Look at SHP-101 (Glacier Assay Batch) in fleet ops.",
    })
    guarded = backend._apply_guardrails(
        oos_leak,
        question="Which shipment?",
        spec=pspec,
        already_elicited=frozenset(),
        history=(),
    )
    assert "SHP-101" not in guarded.text
    assert "Glacier Assay Batch" not in guarded.text


def test_decision_gate_indirect_stage1_and_stage2() -> None:
    """Verify DecisionGate activates no_spoonfed_targets on indirect tasks and enforces Stage 2 DB withholding."""
    assert "no_spoonfed_targets" in _STAGE1_QUESTIONS
    assert "discoverable_from_db" in _STAGE2_QUESTIONS["no_unasked_leak_or_premature_approval"]["instructions"]
    assert "unapproved candidate record ID" in _STAGE2_QUESTIONS["no_unasked_leak_or_premature_approval"]["instructions"]

    world = _make_world(int_target_pk=False, include_hub_prose=True)
    indirect_spec = apply_perturbations(compile_task_plan(world, _make_ranked_plan()), (), seed=1)
    direct_plan = TaskPlanIR(
        plan_id="p_dir_dg",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("fleet_ops",),
        target_table="shipments",
        target_pk="SHP-103",
        discovery_mode="direct_named",
        summary_goal="Update shipment SHP-103 notes to checked.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="fleet_ops", endpoint="list_shipments", params={"out_var": "s"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "s", "where": {"shipment_id": "SHP-103"}, "out_var": "p"}),
            PlanStepIR(step_id="s3", op="mutate", app="fleet_ops", endpoint="update_shipment", params={"in_var": "p", "row_arg_map": {"shipment_id": "shipment_id"}, "static_args": {"notes": "checked"}}),
            PlanStepIR(step_id="s4", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    direct_spec = apply_perturbations(compile_task_plan(world, direct_plan), (), seed=2)

    captured: list[dict[str, Any]] = []
    dg = DecisionGate.__new__(DecisionGate)
    dg._api_key = "dummy-key"
    dg.decisions_url = "https://openrouter.ai/api/alpha/decisions"
    dg.model = "dummy-judge"
    dg.min_confidence = 0.85
    dg.timeout_s = 30.0
    dg.max_cost_usd_per_1m_in = 0.042
    dg.budget = None
    dg.trace_path = None
    dg.concurrency_semaphore = None

    def _fake_post(payload: dict[str, Any]) -> dict[str, Any]:
        captured.append(payload)
        state = payload["state"]
        ans = {q: {"noul": 0.96} for q in payload["questions"]}
        if "no_spoonfed_targets" in payload["questions"]:
            cust = state["customer_prompt"].lower()
            leaked = any(t.lower() in cust for t in state.get("discoverable_from_db") or ())
            ans["no_spoonfed_targets"] = {"noul": 0.15 if leaked else 0.95}
        return {"answers": ans, "usage": {"input_tokens": 25}}

    dg._post_decisions = _fake_post  # type: ignore[method-assign]

    # Direct task does NOT include no_spoonfed_targets
    rep_dir = dg.validate_turn1(direct_spec.prompt, direct_spec.coarse_prompt)
    assert rep_dir.passed is True
    assert "no_spoonfed_targets" not in captured[-1]["questions"]

    # Indirect spoon-fed draft FAILS no_spoonfed_targets
    rep_bad = dg.validate_turn1(
        "Update shipment SHP-101 (Glacier Assay Batch) notes and due date.",
        indirect_spec.coarse_prompt,
    )
    assert rep_bad.passed is False
    assert rep_bad.failed_checks == ("no_spoonfed_targets",)
    assert captured[-1]["state"]["discovery_mode"] == "relational_ranked"
    assert "SHP-101" in captured[-1]["state"]["discoverable_from_db"]

    # Clean indirect draft PASSES
    rep_ok = dg.validate_turn1(
        "Update the heaviest queued shipment to set notes to priority checked and due date to July 2.",
        indirect_spec.coarse_prompt,
    )
    assert rep_ok.passed is True
    assert "no_spoonfed_targets" in captured[-1]["questions"]

    # Stage 2 forwards discovery_mode & discoverable_from_db
    pspec_ind = compiled_spec_to_perturbed_task_spec(indirect_spec)
    dg.validate_usersim_turn(question="Which shipment?", reply="Check fleet ops yourself.", spec=pspec_ind)
    assert captured[-1]["state"]["discovery_mode"] == "relational_ranked"
    assert "SHP-101" in captured[-1]["state"]["discoverable_from_db"]


def test_bare_integer_self_pk_filler_rejected_and_hydrated() -> None:
    """Bare integers inside generic self-PK prose ('Note for 1 in entries.') must not masquerade as cross-app links."""
    app_hub = AppIR(
        name="records_hub",
        description="Operational records log.",
        requires_login=True,
        tables=[
            TableIR(
                name="entries",
                primary_key="entry_id",
                prose_columns=("notes",),
                prose_target_column="notes",
                columns=[
                    ColumnIR(name="entry_id", col_type="int"),
                    ColumnIR(name="title", col_type="str"),
                    ColumnIR(name="notes", col_type="str"),
                ],
                seed_rows=[
                    {"entry_id": i, "title": f"Entry Title {i}", "notes": f"Note for {i} in entries."}
                    for i in range(1, 6)
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(name="list_entries", kind="list_paginated", table="entries", filterable_columns=("title",)),
        ],
    )
    app_target = AppIR(
        name="ledger_app",
        description="Allocation buckets ledger.",
        requires_login=True,
        tables=[
            TableIR(
                name="buckets",
                primary_key="bucket_id",
                columns=[
                    ColumnIR(name="bucket_id", col_type="int"),
                    ColumnIR(name="bucket_code", col_type="str"),
                    ColumnIR(name="cap_amount", col_type="int"),
                ],
                seed_rows=[
                    {"bucket_id": i, "bucket_code": f"BKT-{100 + i}", "cap_amount": 100 * i}
                    for i in range(1, 6)
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(name="list_buckets", kind="list_paginated", table="buckets"),
        ],
    )
    world = WorldIR(
        world_id="w_v78_int_filler",
        domain="finance_ledger",
        domain_tags=("personal_finance_hobbies",),
        world_now="2026-05-01T09:00:00+00:00",
        owner_profile=OwnerProfileIR(
            name="Avery Cole",
            email="avery@example.test",
            handle="acole",
            role="analyst",
            timezone="UTC",
        ),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="numeric",
        apps=[app_hub, app_target],
        persona_card=WorldPersonaCard(setting_kind="personal", occupation="analyst", region="us", city="Austin"),
    )

    # Before cross-app hydration, generic self-PK filler ("Note for <n> in entries.") produces zero bogus links.
    assert discover_hub_prose_links(world) == []

    expanded = expand_world_rows(world, seed=11, min_rows=8, max_rows=10)
    entries_tbl = expanded.apps[0].tables[0]
    hydrated_rows = [r for r in entries_tbl.seed_rows if "regarding bucket #" in str(r.get("notes") or "").lower()]
    assert len(hydrated_rows) >= 2

    links = discover_hub_prose_links(expanded)
    assert len(links) >= 1
    for lk in links:
        pat = lk["extract_pattern"]
        assert "bucket" in pat.lower()
        assert "note\\s+for" not in pat.lower()
        matching_rows = [
            r for r in entries_tbl.seed_rows if r.get(lk["hub_cue_col"]) == lk["hub_cue_value"]
        ]
        assert matching_rows
        assert any(
            (m := re.search(pat, str(r.get("notes") or ""))) is not None
            and m.group(1) == str(lk["sample_extracted"])
            for r in matching_rows
        )
