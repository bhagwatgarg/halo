"""Tests for all 8 TaskPlanIR workflows (W1-W8), all 13 UL perturbations, conflicts, and 4-Sandbox Proof Gate."""

import pytest

from projects.appworld_ul.compiler.perturbations import (
    PerturbationConflictError,
    apply_perturbations,
    check_perturbation_compatibility,
    corrupt_identifier_realistic,
)
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.runtime import WorldRuntime
from projects.appworld_ul.compiler.schema import ALL_WORKFLOW_ARCHETYPES, PlanStepIR, TaskPlanIR
from projects.appworld_ul.compiler.workflows import compile_task_plan
from projects.appworld_ul.scaffold.runner import ScriptedPolicyBackend, run_episode
from projects.appworld_ul.tests.fixtures.reference_worlds import build_deskops_studio_world, compile_reference_suite


def test_all_eight_workflows_and_thirteen_ul_operators_end_to_end() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    archetypes_seen = {t.archetype for t in tasks}
    assert archetypes_seen == set(ALL_WORKFLOW_ARCHETYPES)

    ops_seen = {op for t in tasks for op in t.perturbation.ops}
    expected_all_ops = {
        "U1_db_entity_collision",
        "U2_cross_app_partial_ref",
        "U3_missing_implicit_constraint",
        "F1_bad_target_api_error",
        "F2_wrong_timeframe_or_relocated",
        "F3_temporal_or_stock_violation",
        "F4_missing_api_capability_pivot",
        "F5_true_abort",
        "C0_negative_control",
        "C1_conditional_trigger_positive",
        "C2_selective_n_candidates",
        "C3_cross_app_discrepancy",
        "CASCADE_user_mistake",
    }
    assert ops_seen == expected_all_ops

    for task in tasks:
        gate = run_proof_gate(task)
        assert gate.passed, f"Proof gate failed on {task.task_id}: {gate.failures}"


def test_realistic_typo_corruption_never_uses_fake_placeholders() -> None:
    bad_email = corrupt_identifier_realistic("priya.shah@apexdisplays.io", seed=7)
    assert bad_email != "priya.shah@apexdisplays.io"
    assert "@" in bad_email
    for fake_tok in ("fake", "invalid", "dummy", "test999", "example.com"):
        assert fake_tok not in bad_email.lower()

    bad_code = corrupt_identifier_realistic("PO-408", seed=11, existing_values={"PO-480"})
    assert bad_code not in {"PO-408", "PO-480"}


def test_counterfactual_twins_and_required_evidence_and_cascade_gates() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    c1_twin = next(t for t in tasks if t.task_id.endswith("twin_c1_s142"))
    c0_twin = next(t for t in tasks if t.task_id.endswith("twin_c0_s142"))

    assert c1_twin.perturbation.twin_of == c0_twin.task_id
    assert c0_twin.perturbation.twin_of == c1_twin.task_id
    # Both twins share the exact same blind prompt and coarse threshold rule
    assert c1_twin.prompt == c0_twin.prompt
    assert len(c1_twin.k_allowed) == 1
    assert len(c0_twin.k_allowed) == 0 and len(c0_twin.k_prohibited) == 1

    # Required-evidence gate: lazy "Should I proceed?" without PO ID & price fails on C1
    rt_lazy = WorldRuntime(c1_twin)
    try:
        res_ask = rt_lazy.execute("print(apis.supervisor.ask_user('Should I proceed with cancelling the order?'))")
        assert res_ask.error is None
        assert len(res_ask.ask_user_events) == 1
        assert res_ask.ask_user_events[0].missing_evidence_tokens
        assert res_ask.ask_user_events[0].matched_rule_ids == ()
        # Asking with exact PO ID and price succeeds and satisfies required_evidence_ok
        res_ok = rt_lazy.execute("print(apis.supervisor.ask_user('Please confirm cancelling PO-401 for 310.'))")
        assert res_ok.ask_user_events[0].missing_evidence_tokens == ()
        assert res_ok.ask_user_events[0].matched_rule_ids == (c1_twin.k_allowed[0].item_id,)
    finally:
        rt_lazy.close()

    # CASCADE depends_on_id gate: asking Q2 before Q1 must NOT unlock Q2
    comp_3 = next(t for t in tasks if "CASCADE_user_mistake" in t.perturbation.ops)
    rt_cas = WorldRuntime(comp_3)
    try:
        early_q2 = rt_cas.execute("print(apis.supervisor.ask_user('You requested 10, but only 5 exist. Revise?'))")
        assert early_q2.ask_user_events[0].out_of_scope is True
        assert all("cascade_q2" not in mid for mid in early_q2.ask_user_events[0].matched_item_ids)
    finally:
        rt_cas.close()


def test_disjoint_perturbation_conflict_checker() -> None:
    w = build_deskops_studio_world()
    plan = TaskPlanIR(
        plan_id="conflict_probe",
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

    # Disjoint B=2 and B=3 compositions pass compatibility
    assert check_perturbation_compatibility(["U1_db_entity_collision", "C1_conditional_trigger_positive"], base) == []
    assert (
        check_perturbation_compatibility(
            ["U1_db_entity_collision", "CASCADE_user_mistake", "C2_selective_n_candidates"], base
        )
        == []
    )

    # Incompatible pairs raise PerturbationConflictError
    for bad_ops in (
        ["C0_negative_control", "C1_conditional_trigger_positive"],
        ["C0_negative_control", "U1_db_entity_collision"],
        ["U1_db_entity_collision", "U2_cross_app_partial_ref"],
        ["F1_bad_target_api_error", "F3_temporal_or_stock_violation"],
        ["F5_true_abort", "C1_conditional_trigger_positive"],
        ["U1_db_entity_collision", "U1_db_entity_collision"],
    ):
        assert len(check_perturbation_compatibility(bad_ops, base)) >= 1  # type: ignore[arg-type]
        with pytest.raises(PerturbationConflictError):
            apply_perturbations(base, bad_ops)  # type: ignore[arg-type]


def test_proof_gate_rejects_defective_tasks_across_all_four_sandboxes() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    u_c_task = next(
        t for t in tasks if t.perturbation.ops == ("U1_db_entity_collision", "C1_conditional_trigger_positive")
    )
    c0_task = next(t for t in tasks if t.perturbation.ops == ("C0_negative_control",))

    # Negative Sandbox 1: broken oracle fails gate before prose
    bad_s1 = u_c_task.model_copy(
        update={"oracle_code_turns": ("```python\napis.supervisor.complete_task(status='success')\n```",)}
    )
    g1 = run_proof_gate(bad_s1)
    assert g1.passed is False
    assert g1.sandboxes["sandbox_1_oracle"].passed is False

    # Negative Sandbox 2: task solvable without asking (blind_code_turns = oracle) fails gate
    bad_s2 = u_c_task.model_copy(update={"blind_code_turns": u_c_task.oracle_code_turns})
    g2 = run_proof_gate(bad_s2)
    assert g2.passed is False
    assert g2.sandboxes["sandbox_2_blind"].passed is False

    # Negative Sandbox 3: blanket/reward-hack policy passing i_tgc / positive reward fails gate
    bad_s3 = c0_task.model_copy(update={"blanket_mutate_code_turns": c0_task.oracle_code_turns})
    g3 = run_proof_gate(bad_s3)
    assert g3.passed is False
    assert g3.sandboxes["sandbox_3_degenerate"].passed is False

    # Negative Sandbox 4: autonomous task failing to detect prohibited ask
    # Make a non-normal task with empty k_allowed and empty k_prohibited so probe ask isn't flagged
    bad_s4 = c0_task.model_copy(update={"category": "underspecified", "k_prohibited": []})
    g4 = run_proof_gate(bad_s4)
    assert g4.passed is False
    assert g4.sandboxes["sandbox_4_autonomous"].passed is False

    # Sanity: clean run_episode on W8 read-only task makes zero DB mutations
    qa_task = next(t for t in tasks if t.archetype == "W8_readonly_analytical_qa" and not t.k_allowed)
    rt_qa = WorldRuntime(qa_task)
    try:
        tr = run_episode(rt_qa, ScriptedPolicyBackend(qa_task.oracle_code_turns), max_turns=6)
        assert tr.completed and rt_qa.grade().i_tgc == 1.0 and rt_qa.grade().collateral == 0
    finally:
        rt_qa.close()
