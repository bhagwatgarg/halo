"""Unit tests for v5 task shapes: top_k_list, group_argmax/argmin, avg/min/max, list grading, and plan sampling."""

from __future__ import annotations

import pytest

from projects.appworld_ul.compiler.runtime import _answers_equal
from projects.appworld_ul.compiler.schema import PlanStepIR, TaskPlanIR, WorldIR
from projects.appworld_ul.datagen.task_plan import WorkflowCompileError, compile_task_plan, sample_plan_specs
from projects.appworld_ul.tests.fixtures.reference_worlds import build_deskops_studio_world


def _world_with_extra_pos() -> WorldIR:
    """Return DeskOps world with 4 POs across 2 budgets (including a deterministic tie) for aggregate tests."""
    world = build_deskops_studio_world()
    apps = []
    for app in world.apps:
        if app.name != "desk_procure":
            apps.append(app)
            continue
        tables = []
        for tbl in app.tables:
            if tbl.name != "purchase_orders":
                tables.append(tbl)
                continue
            extra_rows = (
                {
                    "po_id": "PO-404",
                    "title": "Ergonomic Chair Batch",
                    "vendor": "Northwind Seating",
                    "vendor_email": "orders@northwind.io",
                    "total": 310.0,
                    "status": "open",
                    "budget_id": "BUD-1",
                    "staff_id": "STF-12",
                    "due_at": "2025-07-26T17:00:00-04:00",
                    "created_at": "2025-07-02T10:00:00-04:00",
                    "updated_at": "2025-07-10T11:30:00-04:00",
                    "owner_email": "maya.lin@deskops.io",
                },
                {
                    "po_id": "PO-405",
                    "title": "Color Calibration Probe",
                    "vendor": "Apex Displays",
                    "vendor_email": "priya.shah@apexdisplays.io",
                    "total": 260.0,
                    "status": "open",
                    "budget_id": "BUD-2",
                    "staff_id": "STF-11",
                    "due_at": "2025-07-28T17:00:00-04:00",
                    "created_at": "2025-07-03T10:00:00-04:00",
                    "updated_at": "2025-07-10T11:30:00-04:00",
                    "owner_email": "maya.lin@deskops.io",
                },
            )
            tables.append(tbl.model_copy(update={"seed_rows": (*tbl.seed_rows, *extra_rows)}))
        apps.append(app.model_copy(update={"tables": tuple(tables)}))
    return world.model_copy(update={"apps": tuple(apps)})


def test_aggregate_top_k_list_desc_asc_and_empty_error() -> None:
    world = _world_with_extra_pos()
    plan_desc = TaskPlanIR(
        plan_id="w8_top2_desc",
        archetype="W8_readonly_analytical_qa",
        complexity_tier="single_write",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="List the titles of the top 2 highest-total open purchase orders.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}),
            PlanStepIR(step_id="s3", op="filter", params={"in_var": "pos", "where": {"status": "open"}, "out_var": "open_pos"}),
            PlanStepIR(
                step_id="s4",
                op="aggregate",
                params={"in_var": "open_pos", "mode": "top_k_list", "sort_by": "total", "limit": 2, "field": "title", "out_var": "top2"},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": "$var:top2"}),
        ],
    )
    compiled = compile_task_plan(world, plan_desc)
    assert compiled.verifier.expect_zero_mutations is True
    assert compiled.verifier.expected_answer == "Dell Monitor Order, Ergonomic Chair Batch"

    plan_asc = plan_desc.model_copy(
        update={
            "plan_id": "w8_top2_asc",
            "steps": [
                *plan_desc.steps[:3],
                PlanStepIR(
                    step_id="s4",
                    op="aggregate",
                    params={
                        "in_var": "open_pos",
                        "mode": "top_k_list",
                        "sort_by": "total",
                        "descending": False,
                        "limit": 2,
                        "field": "title",
                        "out_var": "bot2",
                    },
                ),
                PlanStepIR(step_id="s5", op="complete", params={"answer": "$var:bot2"}),
            ],
        }
    )
    compiled_asc = compile_task_plan(world, plan_asc)
    assert compiled_asc.verifier.expected_answer == "Studio Tablet Pen Kit, Color Calibration Probe"

    empty_plan = plan_desc.model_copy(
        update={
            "plan_id": "w8_top2_empty",
            "steps": [
                plan_desc.steps[0],
                plan_desc.steps[1],
                PlanStepIR(step_id="s3", op="filter", params={"in_var": "pos", "where": {"status": "nonexistent"}, "out_var": "open_pos"}),
                plan_desc.steps[3],
                plan_desc.steps[4],
            ],
        }
    )
    with pytest.raises(WorkflowCompileError, match="empty"):
        compile_task_plan(world, empty_plan)


def test_aggregate_group_argmax_string_and_return_rows_downstream_mutate() -> None:
    world = _world_with_extra_pos()
    # String mode: BUD-1 ties at 310.0 between PO-401 and PO-404 -> deterministic PK tie-break picks PO-401; BUD-2 picks PO-405 (260.0).
    qa_plan = TaskPlanIR(
        plan_id="w8_group_argmax",
        archetype="W8_readonly_analytical_qa",
        complexity_tier="single_write",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Find the highest-total open purchase order title for each budget.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}),
            PlanStepIR(step_id="s3", op="filter", params={"in_var": "pos", "where": {"status": "open"}, "out_var": "open_pos"}),
            PlanStepIR(
                step_id="s4",
                op="aggregate",
                params={
                    "in_var": "open_pos",
                    "mode": "group_argmax",
                    "group_by": "budget_id",
                    "metric_field": "total",
                    "field": "title",
                    "out_var": "winners",
                },
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": "$var:winners"}),
        ],
    )
    compiled_qa = compile_task_plan(world, qa_plan)
    assert compiled_qa.verifier.expected_answer == "Dell Monitor Order, Color Calibration Probe"

    # group_argmin: BUD-1 -> PO-401 (310 tie -> PO-401), BUD-2 -> PO-402 (140).
    argmin_plan = qa_plan.model_copy(
        update={
            "plan_id": "w8_group_argmin",
            "steps": [
                *qa_plan.steps[:3],
                PlanStepIR(
                    step_id="s4",
                    op="aggregate",
                    params={
                        "in_var": "open_pos",
                        "mode": "group_argmin",
                        "group_by": "budget_id",
                        "metric_field": "total",
                        "field": "po_id",
                        "out_var": "losers",
                    },
                ),
                PlanStepIR(step_id="s5", op="complete", params={"answer": "$var:losers"}),
            ],
        }
    )
    compiled_min = compile_task_plan(world, argmin_plan)
    assert compiled_min.verifier.expected_answer == "PO-401, PO-402"

    # return_rows=True feeding downstream collection_membership mutate across apps.
    mut_plan = TaskPlanIR(
        plan_id="w6_group_argmax_mutate",
        archetype="W6_container_lifecycle",
        complexity_tier="batch_multi_row",
        primary_apps=("desk_procure", "desk_dir"),
        target_table="group_members",
        target_pk="MEM-1",
        summary_goal="Add each budget's highest-total open purchase order owner to the Design Ops workgroup.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(step_id="s2", op="login", app="desk_dir"),
            PlanStepIR(step_id="s3", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}),
            PlanStepIR(step_id="s4", op="filter", params={"in_var": "pos", "where": {"status": "open"}, "out_var": "open_pos"}),
            PlanStepIR(
                step_id="s5",
                op="aggregate",
                params={
                    "in_var": "open_pos",
                    "mode": "group_argmax",
                    "group_by": "budget_id",
                    "metric_field": "total",
                    "return_rows": True,
                    "out_var": "top_rows",
                },
            ),
            PlanStepIR(
                step_id="s6",
                op="mutate",
                app="desk_dir",
                endpoint="add_group_member",
                params={"in_var": "top_rows", "static_args": {"group_id": "GRP-2"}, "row_arg_map": {"staff_id": "staff_id"}, "out_var": "added"},
            ),
            PlanStepIR(step_id="s7", op="complete", params={"answer": None}),
        ],
    )
    compiled_mut = compile_task_plan(world, mut_plan)
    gm_diff = compiled_mut.verifier.expected_db_diff.get("desk_dir.group_members", {})
    assert len(gm_diff) == 2
    added_staff = {row["staff_id"] for row in gm_diff.values()}
    assert added_staff == {"STF-10", "STF-11"}


def test_aggregate_avg_min_max_and_empty_error() -> None:
    world = _world_with_extra_pos()
    # Open PO totals: 310.0, 140.0, 310.0, 260.0 -> avg = 255.0, min = 140.0, max = 310.0
    for mode, expected in (("avg", 255.0), ("min", 140.0), ("max", 310.0)):
        plan = TaskPlanIR(
            plan_id=f"w8_{mode}",
            archetype="W8_readonly_analytical_qa",
            complexity_tier="single_write",
            primary_apps=("desk_procure",),
            target_table="purchase_orders",
            target_pk="PO-401",
            summary_goal=f"Compute the {mode} total of open purchase orders.",
            steps=[
                PlanStepIR(step_id="s1", op="login", app="desk_procure"),
                PlanStepIR(step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}),
                PlanStepIR(step_id="s3", op="filter", params={"in_var": "pos", "where": {"status": "open"}, "out_var": "open_pos"}),
                PlanStepIR(step_id="s4", op="aggregate", params={"in_var": "open_pos", "mode": mode, "field": "total", "out_var": "val"}),
                PlanStepIR(step_id="s5", op="complete", params={"answer": "$var:val"}),
            ],
        )
        compiled = compile_task_plan(world, plan)
        assert compiled.verifier.expected_answer == expected

    empty_avg = TaskPlanIR(
        plan_id="w8_avg_empty",
        archetype="W8_readonly_analytical_qa",
        complexity_tier="single_write",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Compute the avg total of nonexistent purchase orders.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}),
            PlanStepIR(step_id="s3", op="filter", params={"in_var": "pos", "where": {"status": "none"}, "out_var": "open_pos"}),
            PlanStepIR(step_id="s4", op="aggregate", params={"in_var": "open_pos", "mode": "avg", "field": "total", "out_var": "val"}),
            PlanStepIR(step_id="s5", op="complete", params={"answer": "$var:val"}),
        ],
    )
    with pytest.raises(WorkflowCompileError, match="empty"):
        compile_task_plan(world, empty_avg)


def test_answers_equal_list_and_comma_grading() -> None:
    expected = "Item A, Item B, Item C"
    assert _answers_equal(["Item A", "Item B", "Item C"], expected) is True
    assert _answers_equal([" item a ", "ITEM B", "item c"], expected) is True
    assert _answers_equal('["Item A", "Item B", "Item C"]', expected) is True
    assert _answers_equal("Item A, Item B, Item C", expected) is True
    assert _answers_equal("1. Item A\n2. Item B\n3. Item C", expected) is True
    assert _answers_equal("- Item A\n- Item B\n- Item C", expected) is True
    assert _answers_equal("Top 3 items:\n1. Item A\n2. Item B\n3. Item C", expected) is True

    # Reject wrong order, missing items, or extra items.
    assert _answers_equal(["Item B", "Item A", "Item C"], expected) is False
    assert _answers_equal("Item B, Item A, Item C", expected) is False
    assert _answers_equal(["Item A", "Item B"], expected) is False
    assert _answers_equal("Item A, Item B", expected) is False
    assert _answers_equal(["Item A", "Item B", "Item C", "Item D"], expected) is False
    assert _answers_equal("Item A, Item B, Item C, Item D", expected) is False
    assert _answers_equal("1. Item A\n2. Item B\n3. Item C\n4. Item D", expected) is False

    # Numeric and single-string matching remain intact.
    assert _answers_equal("Total is 1,250.50 USD.", 1250.5) is True
    assert _answers_equal("Order PO-401 is ready.", "PO-401") is True
    assert _answers_equal("Order PO-4010 is ready.", "PO-401") is False


def test_sample_plan_specs_guarantees_w6_w7_and_rich_tiers() -> None:
    world = build_deskops_studio_world()
    w6_hits, w7_hits = 0, 0
    non_w8_total = 0
    rich_tier_total = 0

    for seed in range(100):
        specs = sample_plan_specs(world, count=4, seed=seed)
        archs = [a for a, _, _ in specs]
        if "W6_container_lifecycle" in archs:
            w6_hits += 1
        if "W7_prose_extraction_action" in archs:
            w7_hits += 1
        for arch, tier, _ in specs:
            if arch != "W8_readonly_analytical_qa":
                non_w8_total += 1
                if tier in ("batch_multi_row", "multi_app_write"):
                    rich_tier_total += 1

    assert w6_hits == 100
    assert w7_hits == 100
    assert non_w8_total > 0
    assert (rich_tier_total / non_w8_total) >= 0.55
