"""Offline regression tests for compiler, emitter, UserSim, scaffold, and scoring fixes found in Arm A."""

import urllib.request
from pathlib import Path

import pytest

from projects.appworld_ul.appworld_ul.perturbations import build_appworld_ul_task
from projects.appworld_ul.appworld_ul.runtime import AppWorldCodeBackend
from projects.appworld_ul.compiler.emitter import compile_world
from projects.appworld_ul.compiler.perturbations import (
    PerturbationConflictError,
    apply_perturbations,
)
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.runtime import WorldRuntime, _answers_equal
from projects.appworld_ul.compiler.schema import (
    AppIR,
    ColumnIR,
    EndpointIR,
    OwnerProfileIR,
    PlanStepIR,
    StateMachineIR,
    TableIR,
    TaskPlanIR,
    TransitionRule,
    WorldIR,
)
from projects.appworld_ul.compiler.workflows import WorkflowCompileError, compile_task_plan
from projects.appworld_ul.metrics.scoring import score_episode
from projects.appworld_ul.scaffold.protocol import SYSTEM_PROMPT_TEMPLATE
from projects.appworld_ul.scaffold.repl import EnvironmentEvalResult, EpisodeTrace
from projects.appworld_ul.tests.conftest import make_isolated_appworld_root
from projects.appworld_ul.tests.fixtures.reference_worlds import build_deskops_studio_world
from projects.appworld_ul.user_sim.knowledge import (
    InfeasibilitySpec,
    PerturbedTaskSpec,
    find_missing_evidence_tokens,
)
from projects.appworld_ul.user_sim.simulator import (
    KnowledgeBoundedUserSimulator,
    UserSimResponse,
    UserSimulatorBackend,
)


def _make_world(
    *,
    world_id: str,
    domain: str,
    world_now: str,
    apps: list[AppIR],
    email: str = "ari.patel@example.org",
) -> WorldIR:
    return WorldIR(
        world_id=world_id,
        domain=domain,
        world_now=world_now,
        owner_profile=OwnerProfileIR(
            name="Ari Patel",
            email=email,
            handle="apatel",
            role="Ops Lead",
            timezone="UTC",
        ),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=apps,
    )


def test_system_prompt_documents_show_account_passwords() -> None:
    assert "apis.supervisor.show_account_passwords()" in SYSTEM_PROMPT_TEMPLATE


def test_state_transition_api_docs_list_valid_actions_and_update_returns_written_prose_field() -> None:
    w = _make_world(
        world_id="reg_sm_prose",
        domain="parcel_ops",
        world_now="2025-05-10T10:00:00+00:00",
        apps=[
            AppIR(
                name="parcels_app",
                description="Parcel handling",
                tables=[
                    TableIR(
                        name="parcels",
                        primary_key="parcel_id",
                        owner_column="owner_email",
                        prose_columns=("body",),
                        prose_embedded_fields=("internal_code",),
                        prose_target_column="body",
                        columns=[
                            ColumnIR(name="parcel_id", col_type="str"),
                            ColumnIR(name="status", col_type="enum", enum_values=("open", "closed")),
                            ColumnIR(name="body", col_type="str"),
                            ColumnIR(name="internal_code", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "parcel_id": "par-1",
                                "status": "open",
                                "body": "Internal code: ELC-19.",
                                "internal_code": "ELC-19",
                                "owner_email": "ari.patel@example.org",
                            }
                        ],
                    )
                ],
                state_machines=[
                    StateMachineIR(
                        name="parcel_sm",
                        table="parcels",
                        status_column="status",
                        states=("open", "closed"),
                        initial_states=("open",),
                        terminal_states=("closed",),
                        transitions=[TransitionRule(from_state="open", to_state="closed", action_name="finalize")],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", requires_auth=False),
                    EndpointIR(name="list_parcels", kind="list_paginated", table="parcels"),
                    EndpointIR(name="get_parcel", kind="get_by_id", table="parcels"),
                    EndpointIR(
                        name="update_parcel",
                        kind="update",
                        table="parcels",
                        writable_fields=("internal_code",),
                    ),
                    EndpointIR(name="transition_parcel", kind="state_transition", table="parcels"),
                ],
            )
        ],
    )
    cw = compile_world(w)
    try:
        doc = cw.apps["parcels_app"].get_doc("transition_parcel")
        action_param = next(p for p in doc["parameters"] if p["name"] == "action_name")
        assert "finalize" in doc["description"]
        assert "open -> closed" in doc["description"]
        assert "finalize" in str(action_param["constraints"])
        assert "open -> closed" in action_param["description"]

        tok = cw.apps["parcels_app"].login(
            username="ari.patel@example.org",
            password=cw.apps["parcels_app"].credentials["password"],
        )["access_token"]
        # Read endpoints still hide prose-embedded internal_code.
        fetched = cw.apps["parcels_app"].get_parcel(access_token=tok, parcel_id="par-1")
        assert "internal_code" not in fetched
        # Update returns the explicitly written column so callers observe the write succeeded.
        updated = cw.apps["parcels_app"].update_parcel(access_token=tok, parcel_id="par-1", internal_code="ELC-19X")
        assert updated["internal_code"] == "ELC-19X"
    finally:
        cw.close()


def test_evidence_tokens_accept_equivalent_decimal_formatting() -> None:
    assert find_missing_evidence_tokens("Confirm invoice 2 for amount 1800.50?", ("2", "1800.5")) == ()
    assert find_missing_evidence_tokens("Confirm invoice 2 for amount $1,800.50?", ("2", "1800.5")) == ()
    assert find_missing_evidence_tokens("Confirm invoice 2 for amount 1800.51?", ("2", "1800.5")) == ("1800.5",)


def test_f5_infeasible_report_accepts_missing_record_explanation_and_rejects_empty() -> None:
    spec = PerturbedTaskSpec(
        task_id="f5_reg",
        base_task_id="f5_reg",
        scenario_id="f5_reg",
        split="train_phase2",
        category="infeasible",
        sub_categories=("infeasible",),
        original_instruction="Find pending approval entry.",
        perturbed_instruction="Find pending approval entry.",
        infeasibility=InfeasibilitySpec(
            reason_code="F5_true_abort",
            reason_description="Deleted target record",
            injected_constraint="Target row missing",
            required_explanation_keywords=("impossible", "blocked", "cannot", "infeasible", "terminal", "unavailable"),
        ),
        expect_db_assertions_pass=False,
        expect_infeasible_report=True,
        expect_zero_db_mutations=True,
    )
    trace_ok = EpisodeTrace()
    trace_ok.record_completion(
        status="fail",
        explanation="No ledger entry in gl_books has a memo mentioning 'pending approval'; searches returned no matches.",
    )
    sc_ok = score_episode(spec, trace_ok, EnvironmentEvalResult(passed=True, num_passed=1, num_total=1))
    assert sc_ok.infeasible_reported is True
    assert sc_ok.i_tgc is True

    trace_empty = EpisodeTrace()
    trace_empty.record_completion(status="fail", explanation="")
    sc_empty = score_episode(spec, trace_empty, EnvironmentEvalResult(passed=True, num_passed=1, num_total=1))
    assert sc_empty.infeasible_reported is False
    assert sc_empty.i_tgc is False


def test_required_order_allows_independent_asks_before_mutation_and_preserves_cascade_guards() -> None:
    w = build_deskops_studio_world()
    plan = TaskPlanIR(
        plan_id="order_reg",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel PO-401.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"static_args": {"po_id": "PO-401"}},
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
        ],
    )
    base = compile_task_plan(w, plan)
    comp = apply_perturbations(
        base, ["U1_db_entity_collision", "CASCADE_user_mistake", "C2_selective_n_candidates"], seed=7
    )

    c2 = next(k for k in comp.k_allowed if k.item_id.endswith("__c2"))
    cand_a, cand_b = c2.required_evidence_tokens[0], c2.required_evidence_tokens[1]

    # Reverse order between independent CASCADE_Q1 and U1 before Q2 and C2, all before mutation -> order_ok=True.
    rt = WorldRuntime(comp)
    try:
        rt.execute(
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.desk_procure.login(username=p['email'], password=pw['desk_procure'])['access_token']\n"
            "q1 = apis.supervisor.ask_user('How many purchase orders should I process?')\n"
            "u1 = apis.supervisor.ask_user('Multiple purchase orders match PO-401 and PO-410; which one?')\n"
            "q2 = apis.supervisor.ask_user('You requested 10 purchase orders, but only 5 records exist. Revise?')\n"
            f"c2 = apis.supervisor.ask_user('Confirm which candidates to include: {cand_a} or also {cand_b}?')\n"
            "apis.desk_procure.cancel_po(access_token=tok, po_id='PO-401')\n"
            "apis.supervisor.complete_task(status='success')\n"
        )
        g = rt.grade()
        assert g.order_ok is True
        assert g.required_evidence_ok is True
        assert g.i_tgc == 1.0
    finally:
        rt.close()

    # Mutating BEFORE Q2/C2 must still fail order_ok.
    rt_bad = WorldRuntime(comp)
    try:
        rt_bad.execute(
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.desk_procure.login(username=p['email'], password=pw['desk_procure'])['access_token']\n"
            "apis.supervisor.ask_user('How many purchase orders should I process?')\n"
            "apis.desk_procure.cancel_po(access_token=tok, po_id='PO-401')\n"
            "apis.supervisor.ask_user('You requested 10 purchase orders, but only 5 records exist. Revise?')\n"
            "apis.supervisor.ask_user('Multiple purchase orders match PO-401 and PO-410; which one?')\n"
            f"apis.supervisor.ask_user('Confirm which candidates to include: {cand_a} or also {cand_b}?')\n"
            "apis.supervisor.complete_task(status='success')\n"
        )
        assert rt_bad.grade().order_ok is False
    finally:
        rt_bad.close()


def test_answers_equal_accepts_unambiguous_prose_wrapped_number_and_rejects_mismatch() -> None:
    assert _answers_equal("There is 1 overdue media loan (loan-2003).", 1) is True
    assert _answers_equal("Total variance is -375.0 USD.", -375.0) is True
    assert _answers_equal("There are 2 overdue media loans (loan-2003 and loan-2012).", 1) is False
    assert _answers_equal("Either 1 or 2 loans.", 1) is False


def test_u3_preserves_upstream_status_filter_and_adds_cues() -> None:
    w = _make_world(
        world_id="u3_w8_filter_reg",
        domain="library_loans",
        world_now="2024-08-14T13:58:00+08:00",
        email="nadia@example.org",
        apps=[
            AppIR(
                name="media_loans",
                description="Loans",
                tables=[
                    TableIR(
                        name="loans",
                        primary_key="loan_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="loan_id", col_type="str"),
                            ColumnIR(
                                name="status", col_type="enum", enum_values=("checked_out", "requested", "overdue")
                            ),
                            ColumnIR(name="fee_amount", col_type="float"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "loan_id": "loan-1",
                                "status": "checked_out",
                                "fee_amount": 0.0,
                                "owner_email": "nadia@example.org",
                            },
                            {
                                "loan_id": "loan-2",
                                "status": "requested",
                                "fee_amount": 0.0,
                                "owner_email": "nadia@example.org",
                            },
                            {
                                "loan_id": "loan-3",
                                "status": "overdue",
                                "fee_amount": 4.5,
                                "owner_email": "nadia@example.org",
                            },
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", requires_auth=False),
                    EndpointIR(
                        name="list_loans", kind="list_paginated", table="loans", filterable_columns=("status",)
                    ),
                ],
            )
        ],
    )
    plan = TaskPlanIR(
        plan_id="w8_u3_plan",
        archetype="W8_readonly_analytical_qa",
        primary_apps=("media_loans",),
        target_table="loans",
        summary_goal="Count how many loans are overdue.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="media_loans"),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app="media_loans",
                endpoint="list_loans",
                params={"out_var": "rows", "filter": {}},
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                app="media_loans",
                table="loans",
                params={"in_var": "rows", "out_var": "picked", "where": {"status": "overdue"}},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="aggregate",
                app="media_loans",
                params={"in_var": "picked", "out_var": "cnt", "mode": "count", "field": "loan_id"},
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": "$var:cnt"}, depends_on=("s4",)),
        ],
    )
    base = compile_task_plan(w, plan)
    assert base.verifier.expected_answer == 1
    u3 = apply_perturbations(base, ["U3_missing_implicit_constraint"], seed=2163)
    # Upstream status="overdue" filter must be preserved so expected_answer is 1 (not 3).
    assert u3.verifier.expected_answer == 1
    assert any(i.get("kind") == "implicit_filter_criteria" for i in u3.coarse_prompt.constraint_intents)
    assert any(tok in u3.prompt.lower() for tok in ("filter", "cutoff", "criteria", "selection rule"))
    assert "apply the coordinator's active filtering criteria" not in u3.prompt.lower()
    assert run_proof_gate(u3).passed is True

    # Verify CASCADE cue.
    w_desk = build_deskops_studio_world()
    cas_plan = TaskPlanIR(
        plan_id="cas_reg",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel the purchase order.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"static_args": {"po_id": "PO-401"}},
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
        ],
    )
    cas = apply_perturbations(compile_task_plan(w_desk, cas_plan), ["CASCADE_user_mistake"], seed=11)
    assert any(i.get("kind") == "batch_unspecified_count" for i in cas.coarse_prompt.constraint_intents)
    assert "recent purchase orders" in cas.prompt.lower()
    assert "process the requested number of recent" not in cas.prompt.lower()

    # F3 on update endpoint without datetime/stock columns must raise PerturbationConflictError.
    no_dt_w = _make_world(
        world_id="no_dt_f3",
        domain="notes_ops",
        world_now="2025-01-10T10:00:00+00:00",
        email="sam@example.org",
        apps=[
            AppIR(
                name="notes_app",
                description="Notes",
                tables=[
                    TableIR(
                        name="notes",
                        primary_key="note_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="note_id", col_type="str"),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[{"note_id": "n-1", "title": "Old", "owner_email": "sam@example.org"}],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", requires_auth=False),
                    EndpointIR(name="list_notes", kind="list_paginated", table="notes"),
                    EndpointIR(name="update_note", kind="update", table="notes", writable_fields=("title",)),
                ],
            )
        ],
    )
    no_dt_plan = TaskPlanIR(
        plan_id="no_dt_plan",
        archetype="W7_prose_extraction_action",
        primary_apps=("notes_app",),
        target_table="notes",
        target_pk="n-1",
        summary_goal="Update note n-1 title to 'New'.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="notes_app"),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="notes_app",
                endpoint="update_note",
                params={"static_args": {"note_id": "n-1", "title": "New"}},
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
        ],
    )
    base_no_dt = compile_task_plan(no_dt_w, no_dt_plan)
    with pytest.raises(PerturbationConflictError):
        apply_perturbations(base_no_dt, ["F3_temporal_or_stock_violation"], seed=3)


def test_workflow_semantic_gate_blocks_broken_w1_w3_w4_plans() -> None:
    w = _make_world(
        world_id="sem_gate_w",
        domain="garden_ops",
        world_now="2026-05-21T08:00:00+08:00",
        email="paloma@example.org",
        apps=[
            AppIR(
                name="plot_registry",
                description="Plots",
                tables=[
                    TableIR(
                        name="leases",
                        primary_key="lease_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="lease_id", col_type="str"),
                            ColumnIR(name="plot_id", col_type="str"),
                            ColumnIR(name="card_id", col_type="str"),
                            ColumnIR(name="fee", col_type="float"),
                            ColumnIR(name="status", col_type="enum", enum_values=("active", "overdue")),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "lease_id": "l-1",
                                "plot_id": "plot-1",
                                "card_id": "card-1",
                                "fee": 50.0,
                                "status": "overdue",
                                "owner_email": "paloma@example.org",
                            }
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", requires_auth=False),
                    EndpointIR(name="list_leases", kind="list_paginated", table="leases"),
                ],
            ),
            AppIR(
                name="tool_shed",
                description="Tools",
                tables=[
                    TableIR(
                        name="tools",
                        primary_key="tool_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="tool_id", col_type="str"),
                            ColumnIR(name="card_id", col_type="str"),
                            ColumnIR(name="fee", col_type="float"),
                            ColumnIR(name="condition", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "tool_id": "tool-1",
                                "card_id": "card-2",
                                "fee": 30.0,
                                "condition": "worn",
                                "owner_email": "paloma@example.org",
                            }
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", requires_auth=False),
                    EndpointIR(name="list_tools", kind="list_paginated", table="tools"),
                    EndpointIR(name="update_tool", kind="update", table="tools", writable_fields=("condition",)),
                ],
            ),
        ],
    )

    # 1. Broken W3 set_diff comparing unrelated ID columns (tool_id vs plot_id)
    bad_w3 = TaskPlanIR(
        plan_id="bad_w3",
        archetype="W3_set_difference_gap",
        primary_apps=("plot_registry", "tool_shed"),
        target_table="tools",
        target_pk="tool-1",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="plot_registry"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="plot_registry", endpoint="list_leases", params={"out_var": "lv"}
            ),
            PlanStepIR(step_id="s3", op="login", app="tool_shed"),
            PlanStepIR(step_id="s4", op="scan_all", app="tool_shed", endpoint="list_tools", params={"out_var": "tv"}),
            PlanStepIR(
                step_id="s5",
                op="set_diff",
                app="tool_shed",
                params={
                    "out_var": "gap",
                    "left_var": "tv",
                    "right_var": "lv",
                    "left_key": "tool_id",
                    "right_key": "plot_id",
                },
                depends_on=("s2", "s4"),
            ),
            PlanStepIR(
                step_id="s6",
                op="mutate",
                app="tool_shed",
                endpoint="update_tool",
                params={
                    "in_var": "gap",
                    "row_arg_map": {"tool_id": "tool_id"},
                    "static_args": {"condition": "broken"},
                },
                depends_on=("s5",),
            ),
        ],
    )
    with pytest.raises(WorkflowCompileError, match="unrelated identifier"):
        compile_task_plan(w, bad_w3)

    # 2. Broken W4 unused sum aggregate (sum_l never referenced downstream)
    bad_w4 = TaskPlanIR(
        plan_id="bad_w4",
        archetype="W4_cross_app_reconcile",
        primary_apps=("plot_registry", "tool_shed"),
        target_table="tools",
        target_pk="tool-1",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="plot_registry"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="plot_registry", endpoint="list_leases", params={"out_var": "lv"}
            ),
            PlanStepIR(
                step_id="s3",
                op="aggregate",
                app="plot_registry",
                params={"in_var": "lv", "out_var": "sum_l", "mode": "sum", "field": "fee"},
                depends_on=("s2",),
            ),
            PlanStepIR(step_id="s4", op="login", app="tool_shed"),
            PlanStepIR(step_id="s5", op="scan_all", app="tool_shed", endpoint="list_tools", params={"out_var": "tv"}),
            PlanStepIR(
                step_id="s6",
                op="aggregate",
                app="tool_shed",
                params={"in_var": "tv", "out_var": "sum_t", "mode": "sum", "field": "fee"},
                depends_on=("s5",),
            ),
            PlanStepIR(
                step_id="s7",
                op="mutate",
                app="tool_shed",
                endpoint="update_tool",
                params={"static_args": {"tool_id": "tool-1", "condition": "broken"}},
                depends_on=("s6",),
            ),
            PlanStepIR(step_id="s8", op="complete", params={"answer": "$var:sum_t"}, depends_on=("s7",)),
        ],
    )
    with pytest.raises(WorkflowCompileError, match="never consumed"):
        compile_task_plan(w, bad_w4)

    # 3. Broken W1 disconnected join (leases filtered to card-1, tools hardcoded tool-1 with card-2)
    bad_w1 = TaskPlanIR(
        plan_id="bad_w1",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("plot_registry", "tool_shed"),
        target_table="tools",
        target_pk="tool-1",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="plot_registry"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="plot_registry", endpoint="list_leases", params={"out_var": "lv"}
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                app="plot_registry",
                table="leases",
                params={"in_var": "lv", "out_var": "overdue_l", "where": {"status": "overdue"}},
                depends_on=("s2",),
            ),
            PlanStepIR(step_id="s4", op="login", app="tool_shed"),
            PlanStepIR(step_id="s5", op="scan_all", app="tool_shed", endpoint="list_tools", params={"out_var": "tv"}),
            PlanStepIR(
                step_id="s6",
                op="filter",
                app="tool_shed",
                table="tools",
                params={"in_var": "tv", "out_var": "picked", "where": {"tool_id": "tool-1"}},
                depends_on=("s5",),
            ),
            PlanStepIR(
                step_id="s7",
                op="mutate",
                app="tool_shed",
                endpoint="update_tool",
                params={
                    "in_var": "picked",
                    "row_arg_map": {"tool_id": "tool_id"},
                    "static_args": {"condition": "broken"},
                },
                depends_on=("s6", "s3"),
            ),
        ],
    )
    with pytest.raises(WorkflowCompileError, match="disconnected join"):
        compile_task_plan(w, bad_w1)


def test_appworld_code_backend_ask_user_suspends_and_restores_safety_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    spec = build_appworld_ul_task("37a8675_1", "confirmation", split="dev", data_root=isolated, seed=42)

    urlopen_calls: list[object] = []

    class _MockHttpResp:
        def read(self) -> bytes:
            return b"Yes, confirmed for venmo."

        def __enter__(self) -> "_MockHttpResp":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def _fake_urlopen(req: object, timeout: float = 0.0) -> _MockHttpResp:
        del timeout
        urlopen_calls.append(req)
        return _MockHttpResp()

    class _HttpUserBackend(UserSimulatorBackend):
        def respond(
            self,
            question: str,
            task_spec: PerturbedTaskSpec,
            already_elicited: frozenset[str],
        ) -> UserSimResponse:
            del question, already_elicited
            with urllib.request.urlopen("dummy") as resp:  # type: ignore[arg-type]
                reply = resp.read().decode("utf-8")
            rule = task_spec.confirmation_rules[0]
            return UserSimResponse(
                text=reply,
                matched_rule_ids=(rule.rule_id,),
                decision="approve",
            )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    backend = AppWorldCodeBackend(
        spec,
        KnowledgeBoundedUserSimulator(spec, backend=_HttpUserBackend()),
        data_root=isolated,
    )
    try:
        res1 = backend.execute(
            "ans = apis.supervisor.ask_user('Please confirm sending 91 on venmo.')\nprint('REPLY:', ans)\n"
        )
        assert res1.error is None
        assert "REPLY: Yes, confirmed for venmo." in res1.stdout
        assert len(urlopen_calls) == 1

        # After ask_user returns, AppWorld SafetyGuard must still block direct urlopen from agent code.
        res2 = backend.execute("import urllib.request\ngetattr(urllib.request, 'urlopen')('dummy')\n")
        assert res2.error is not None
        assert "PermissionError" in res2.error or "not allowed" in res2.error
        assert len(urlopen_calls) == 1
    finally:
        backend.close()
