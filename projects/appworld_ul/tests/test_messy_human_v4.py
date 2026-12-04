"""Pass 4A offline tests: U4/F6/C4 ProofGate, integer threshold rounding, natural refs, everyday domains, drip coupling, and 100-slot quota simulation."""

from __future__ import annotations

from collections import Counter

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.schema import ColumnIR, PlanStepIR, TaskPlanIR
from projects.appworld_ul.datagen.authoring import author_and_gate_task, author_hidden_knowledge
from projects.appworld_ul.datagen.diversity import audit_dataset_diversity
from projects.appworld_ul.datagen.personas import (
    _PERSONAL_DOMAIN_CATS,
    _PERSONAL_OCCS,
    sample_domain_entry,
    sample_persona,
    sample_target_category,
)
from projects.appworld_ul.datagen.perturb import (
    PerturbationConflictError,
    apply_perturbations,
    sample_op_combos_for_category,
)
from projects.appworld_ul.datagen.task_plan import BaseCompiledTask, compile_task_plan
from projects.appworld_ul.datagen.world_gen import get_domains
from projects.appworld_ul.tests.fixtures.reference_worlds import (
    _hydrate_world_cleanly,
    build_clinic_ops_world,
    build_deskops_studio_world,
)


def _clinic_update_base() -> BaseCompiledTask:
    w = _hydrate_world_cleanly(build_clinic_ops_world())
    plan = TaskPlanIR(
        plan_id="reschedule_visit_501",
        archetype="W1_multi_hop_join_mutate",
        complexity_tier="single_write",
        primary_apps=("clinic_sched",),
        target_table="visits",
        target_pk="501",
        summary_goal="Move visit 501 for Nadia Solis to the neurology department.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="clinic_sched"),
            PlanStepIR(step_id="s2", op="scan_all", app="clinic_sched", endpoint="list_visits", params={"out_var": "vs"}),
            PlanStepIR(step_id="s3", op="filter", params={"in_var": "vs", "where": {"visit_id": 501}, "out_var": "picked"}),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="clinic_sched",
                endpoint="reschedule_visit",
                params={"in_var": "picked", "row_arg_map": {"visit_id": "visit_id"}, "static_args": {"department": "neurology"}},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
        ],
    )
    return compile_task_plan(w, plan)


def test_u4_f6_c4_and_compositions_pass_4sandbox_proof_gate() -> None:
    """U4, F6, C4 and their compositions compile cleanly and pass all 4 ProofGate sandboxes."""
    base = _clinic_update_base()

    # 1. U4_missing_write_param
    u4 = apply_perturbations(base, ("U4_missing_write_param",), seed=11)
    assert u4.category == "underspecified"
    assert "department" in u4.coarse_prompt.omitted_write_fields
    assert all(f != "department" for f, _ in u4.coarse_prompt.required_write_literals)
    assert "neurology" in u4.forbidden_leak_tokens
    pg_u4 = run_proof_gate(u4)
    assert pg_u4.passed, pg_u4.failures
    assert pg_u4.sandboxes["sandbox_1_oracle"].passed
    assert pg_u4.sandboxes["sandbox_2_blind"].passed

    # 2. F6_wrong_user_fact
    f6 = apply_perturbations(base, ("F6_wrong_user_fact",), seed=13)
    assert f6.category == "infeasible"
    assert len(f6.coarse_prompt.stated_wrong_claims) == 1
    claim = f6.coarse_prompt.stated_wrong_claims[0]
    assert claim["user_claimed"] != claim["actual_db"]
    assert claim["user_claimed"] in f6.coarse_prompt.required_verbatim_tokens
    assert any(claim["actual_db"] in k.required_evidence_tokens for k in f6.k_allowed)
    pg_f6 = run_proof_gate(f6)
    assert pg_f6.passed, pg_f6.failures
    assert pg_f6.sandboxes["sandbox_1_oracle"].passed
    assert pg_f6.sandboxes["sandbox_2_blind"].passed

    # 3. C4_denied_confirmation
    c4 = apply_perturbations(base, ("C4_denied_confirmation",), seed=17)
    assert c4.category == "confirmation"
    assert c4.coarse_prompt.confirmation_mode == "c4_deny"
    assert c4.verifier.expect_zero_mutations is True
    assert c4.verifier.expect_infeasible_report is True
    assert any(k.is_confirmation and k.user_decision == "deny" for k in c4.k_allowed)
    pg_c4 = run_proof_gate(c4)
    assert pg_c4.passed, pg_c4.failures
    assert pg_c4.sandboxes["sandbox_1_oracle"].passed
    assert pg_c4.sandboxes["sandbox_2_blind"].passed
    assert pg_c4.sandboxes["sandbox_3_degenerate"].passed

    # 4. Compositional bundles involving U4, F6, C4
    for combo in (
        ("U4_missing_write_param", "C1_conditional_trigger_positive"),
        ("U4_missing_write_param", "C4_denied_confirmation"),
        ("F6_wrong_user_fact", "C1_conditional_trigger_positive"),
    ):
        comp = apply_perturbations(base, combo, seed=23)
        assert comp.category == "compositional"
        pg = run_proof_gate(comp)
        assert pg.passed, f"{combo} failed ProofGate: {pg.failures}"


def test_integer_threshold_rounding_on_int_columns() -> None:
    """C0/C1/C4 round thresholds to integers on int columns (never '1.4' on priority_score=2)."""
    w = _hydrate_world_cleanly(build_deskops_studio_world())
    po_tbl = next(t for a in w.apps if a.name == "desk_procure" for t in a.tables if t.name == "purchase_orders")
    # Make priority_score the first numeric metric with int value 2 (2 * 0.7 = 1.4 before fix).
    po_tbl.columns = [
        ColumnIR(name="priority_score", col_type="int"),
        *[c for c in po_tbl.columns if c.col_type not in ("int", "float")],
        *[c for c in po_tbl.columns if c.col_type in ("int", "float")],
    ]
    for r in po_tbl.seed_rows:
        r["priority_score"] = 2
    plan = TaskPlanIR(
        plan_id="int_thresh",
        archetype="W2_paginated_scan_batch",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel purchase order PO-401.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}),
            PlanStepIR(step_id="s3", op="filter", params={"in_var": "pos", "where": {"po_id": "PO-401"}, "out_var": "picked"}),
            PlanStepIR(step_id="s4", op="mutate", app="desk_procure", endpoint="cancel_po", params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}}),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
        ],
    )
    base = compile_task_plan(w, plan)
    for op in ("C0_negative_control", "C1_conditional_trigger_positive", "C4_denied_confirmation"):
        t = apply_perturbations(base, (op,), seed=5)
        gate_intent = next(i for i in t.coarse_prompt.constraint_intents if i.get("kind") == "confirm_if_metric_gte")
        assert "." not in str(gate_intent["threshold"]), f"Non-integer threshold for {op}: {gate_intent}"


def test_natural_label_entity_ref_strips_raw_pk() -> None:
    """~80% of non-F1/U1/U2 tasks with a unique human label default to entity_ref_mode='natural_label' and strip raw PK."""
    base = _clinic_update_base()
    modes = Counter()
    for s in range(40):
        t = apply_perturbations(base, (), seed=s)
        modes[t.coarse_prompt.entity_ref_mode] += 1
        if t.coarse_prompt.entity_ref_mode == "natural_label":
            assert "501" not in t.coarse_prompt.required_verbatim_tokens
            assert "Nadia Solis" in t.coarse_prompt.target_surface_terms
    assert modes["natural_label"] >= 20
    assert modes["exact_id"] >= 2


def test_everyday_domains_weights_occupations_and_zero_banlist() -> None:
    """12 everyday domains present with zero banlist overlap; weighted sampling hits ~65% personal with personal occs."""
    domains = get_domains("train")
    dom_ids = {d["domain_id"] for d in domains}
    expected_12 = {
        "online_clothing_orders_returns",
        "roommate_bill_splitting_wallet",
        "personal_inbox_notes_reminders",
        "music_playlists_podcast_queue",
        "grocery_delivery_pantry_cart",
        "secondhand_marketplace_closet",
        "weekend_trip_flights_expenses",
        "dining_takeout_group_orders",
        "apartment_utilities_maintenance",
        "gift_registry_wishlist_budget",
        "commuter_transit_passes_receipts",
        "friend_event_rsvp_carpool",
    }
    assert expected_12.issubset(dom_ids)
    for d in domains:
        blob = f"{d['domain_id']} {d['domain_hint']}".lower()
        for banned in APPWORLD_BANLIST:
            assert banned not in blob.split("_"), f"Domain {d['domain_id']} hits banlist {banned}"

    personal_count = 0
    n = 200
    for s in range(n):
        dom = sample_domain_entry(domains, s)
        cat = str(dom.get("category") or "")
        p = sample_persona(s, str(dom.get("domain_hint", "")), domain_category=cat)
        if cat in _PERSONAL_DOMAIN_CATS:
            personal_count += 1
            assert p.setting_kind == "personal"
            assert p.occupation in _PERSONAL_OCCS
    personal_share = personal_count / n
    assert 0.52 <= personal_share <= 0.78, f"Expected ~65% personal share, got {personal_share:.2%}"


def test_coupled_drip_half_info_and_soft_complication_coupling() -> None:
    """has_non_confirm_k boosts drip_half_info (~40%) and populates drip_hints; compositional avoids rambling+impatient."""
    base = _clinic_update_base()
    p0 = sample_persona(9, "online_clothing_orders_returns", domain_category="consumer_everyday")
    drip_with_k = sum(1 for s in range(100) if p0.with_task_levers(s, task_category="underspecified", has_non_confirm_k=True).disclosure == "drip_half_info")
    drip_no_k = sum(1 for s in range(100) if p0.with_task_levers(s, task_category="normal", has_non_confirm_k=False).disclosure == "drip_half_info")
    assert 22 <= drip_with_k <= 58, f"Expected ~40% drip_half_info with non-confirm K, got {drip_with_k}%"
    assert drip_no_k == 0

    for s in range(80):
        lp = p0.with_task_levers(s, task_category="compositional", has_non_confirm_k=True)
        assert not (lp.writing_noise == "rambling_voice" and lp.patience_and_tone == "impatient_pushback")

    # Verify author_hidden_knowledge populates drip_hints when disclosure == 'drip_half_info'
    u4 = apply_perturbations(base, ("U4_missing_write_param",), seed=3)
    drip_p = next(
        p0.with_task_levers(s, task_category="underspecified", has_non_confirm_k=True)
        for s in range(50)
        if p0.with_task_levers(s, task_category="underspecified", has_non_confirm_k=True).disclosure == "drip_half_info"
    )
    authored = author_hidden_knowledge(u4, client=None, persona=drip_p)
    hints = authored.coarse_prompt.persona_context.get("drip_hints") or {}
    assert any(k.item_id in hints for k in authored.k_allowed if not k.is_confirmation)


def test_100_slot_offline_quota_simulation_and_diversity_audit() -> None:
    """100-slot offline quota simulation produces balanced categories, ops (U4/F6/C4/F5/F1/CASCADE), and diversity fields."""
    base = _clinic_update_base()
    domains = get_domains("train")
    authored_tasks = []
    for slot in range(100):
        dom = sample_domain_entry(domains, slot * 13 + 7)
        cat_dom = str(dom.get("category") or "")
        persona = sample_persona(slot * 13 + 7, str(dom.get("domain_hint", "")), domain_category=cat_dom)
        t_cat = sample_target_category(slot * 31 + 5, readonly=False)
        raw = None
        for op_i, ops in enumerate(sample_op_combos_for_category(base, t_cat, slot * 31 + 5)):
            try:
                raw = apply_perturbations(base, ops, seed=slot * 17 + op_i)
                break
            except PerturbationConflictError:
                continue
        assert raw is not None
        has_nc_k = any(not k.is_confirmation for k in raw.k_allowed)
        tp = persona.with_task_levers(slot * 53 + 11, task_category=raw.category, has_non_confirm_k=has_nc_k)
        authored, errs = author_and_gate_task(raw, llm_client=None, persona=tp, decision_gate=None)
        assert authored is not None, f"Slot {slot} ({raw.perturbation.ops}) failed offline gate: {errs}"
        authored_tasks.append(authored)

    audit = audit_dataset_diversity(authored_tasks)
    cats = audit["category_counts"]
    ops = audit["op_counts"]
    for c in ("underspecified", "infeasible", "confirmation", "compositional", "normal"):
        assert cats.get(c, 0) >= 6, f"Category {c} underrepresented: {cats}"
    for op in (
        "U4_missing_write_param",
        "F6_wrong_user_fact",
        "C4_denied_confirmation",
        "F5_true_abort",
        "F1_bad_target_api_error",
        "CASCADE_user_mistake",
    ):
        assert ops.get(op, 0) >= 1, f"Operator {op} missing from 100-slot simulation: {ops}"
    assert set(audit["writing_noise_counts"].keys()) >= {"clean", "lowercase_casual", "typos_abbrev"}
    assert "natural_label" in audit["entity_ref_mode_counts"]
    assert "consumer_everyday" in audit["domain_category_counts"]
