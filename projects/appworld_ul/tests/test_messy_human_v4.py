"""Pass 4A offline tests: U4/F6/C4 ProofGate, integer threshold rounding, natural refs, everyday domains, drip coupling, and 100-slot quota simulation."""

from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace
from typing import Any

import pytest

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.schema import CoarsePromptSpec, ColumnIR, PlanStepIR, TaskPlanIR
from projects.appworld_ul.compiler.schema_helpers import contains_purpose_leak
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
from projects.appworld_ul.llm.decision import DecisionGate
from projects.appworld_ul.metrics.scoring import _check_infeasible_reported, score_episode
from projects.appworld_ul.scaffold.repl import EnvironmentEvalResult, EpisodeTrace
from projects.appworld_ul.tests.fixtures.reference_worlds import (
    _hydrate_world_cleanly,
    build_clinic_ops_world,
    build_deskops_studio_world,
)
from projects.appworld_ul.user_sim.knowledge import (
    ConfirmationRule,
    InfeasibilitySpec,
    KnowledgeItem,
    PerturbedTaskSpec,
)
from projects.appworld_ul.user_sim.simulator import (
    _OOS_BY_TONE,
    MISSING_EVIDENCE_RESPONSE,
    OpenAICompatibleUserBackend,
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
    assert audit["writing_noise_counts"].get("clean", 0) <= 42, f"Too many clean prompts: {audit['writing_noise_counts']}"
    assert "natural_label" in audit["entity_ref_mode_counts"]
    assert "consumer_everyday" in audit["domain_category_counts"]


class _MockDecisionGate(DecisionGate):
    """Offline DecisionGate subclass returning scripted OpenRouter Decisions payloads."""

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        super().__init__(decisions_url="http://mock.local/decisions", model="liquid/d1.3-ultra", api_key="DUMMY_KEY")
        self._payloads = list(payloads)
        self.seen_payloads: list[dict[str, Any]] = []

    def _post_decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.seen_payloads.append(payload)
        return self._payloads.pop(0)


def test_pass4b_stage1_structured_ledger_and_keyless_skip() -> None:
    """Stage 1 passes Structured Fact Ledger (blinding actual_db), activates clean_ambiguity, and skips cleanly keyless."""
    coarse = CoarsePromptSpec(
        task_id="t_s1",
        world_id="w1",
        archetype="W1_multi_hop_join_mutate",
        owner_name="Alex Chen",
        goal_action="Update visit for Nadia Solis.",
        entity_ref_mode="natural_label",
        target_surface_terms=("Nadia Solis",),
        omitted_write_fields=("department",),
        stated_wrong_claims=({"field": "copay", "user_claimed": "30", "actual_db": "45"},),
        persona_context={"writing_noise": "typos_abbrev", "setting_kind": "personal", "patience_and_tone": "casual_mobile"},
    )
    keyless = DecisionGate(decisions_url="http://mock.local/decisions", model="liquid/d1.3-ultra", api_key="")
    rep_skip = keyless.validate_turn1("hey update Nadia Solis visit (copay 30)", coarse)
    assert rep_skip.skipped is True and rep_skip.passed is True and rep_skip.verdict == "pass"

    gate = _MockDecisionGate([
        {
            "answers": {
                "preserves_required_facts": {"noul": 0.96},
                "sounds_like_real_human": {"noul": 0.95},
                "matches_persona_and_noise": {"noul": 0.92},
                "no_trap_telegraphing": {"noul": 0.94},
                "clean_ambiguity": {"noul": 0.93},
            },
            "usage": {"input_tokens": 200, "cost": 0.00001},
        }
    ])
    rep = gate.validate_turn1("hey update Nadia Solis visit, copay is 30", coarse)
    assert rep.passed is True and rep.verdict == "pass"
    sent = gate.seen_payloads[0]
    assert "clean_ambiguity" in sent["questions"]
    assert sent["state"]["omitted_write_fields"] == ["department"]
    assert sent["state"]["stated_wrong_claims"] == [{"field": "copay", "user_claimed": "30"}]
    assert "45" not in json.dumps(sent["state"])
    assert sent["state"]["persona_profile"]["writing_noise"] == "typos_abbrev"


def test_pass4b_stage2_usersim_retry_and_keyless_skip() -> None:
    """Stage 2 triggers 1 clean retry on mocked failure (e.g. role-bleed) and skips cleanly when keyless."""
    spec = PerturbedTaskSpec(
        task_id="t_s2", base_task_id="t_s2", scenario_id="s2", split="dev", category="underspecified", sub_categories=(),
        original_instruction="Update visit.", perturbed_instruction="Update Nadia Solis visit.",
        user_persona={"patience_and_tone": "casual_mobile", "writing_noise": "lowercase_casual"},
        knowledge_set=(KnowledgeItem(item_id="k1", question_topic="which department", answer="Set department to neurology.", match_keywords=("department",)),),
    )

    class _FakeClient:
        def __init__(self, replies: list[str]) -> None:
            self._replies = list(replies)
            self.calls = 0

        def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
            del messages, kwargs
            self.calls += 1
            return SimpleNamespace(content=self._replies.pop(0), model="mock", provider="mock")

    # 1. With Stage 2 failing on turn 1 (role-bleed), backend retries once cleanly
    gate = _MockDecisionGate([
        {
            "answers": {
                "grounded_in_hidden_truth": {"noul": 0.95},
                "no_unasked_leak_or_premature_approval": {"noul": 0.95},
                "in_character_human_voice": {"noul": 0.12},
                "appropriate_oos_or_evidence_handling": {"noul": 0.95},
            },
            "usage": {"input_tokens": 180},
        }
    ])
    be = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:9999/v1", model="m", api_key="DUMMY", decision_gate=gate)
    be._client = _FakeClient([  # type: ignore[assignment]
        json.dumps({"matched_item_ids": ["k1"], "matched_rule_ids": [], "out_of_scope": False, "response": "I'll update it to neurology for you."}),
        json.dumps({"matched_item_ids": ["k1"], "matched_rule_ids": [], "out_of_scope": False, "response": "move it to neurology pls"}),
    ])
    resp = be.respond("Which department?", spec, frozenset())
    assert be.stage2_checked == 1 and be.stage2_retries == 1 and be._client.calls == 2  # type: ignore[attr-defined]
    assert "neurology" in resp.text and "I'll update" not in resp.text

    # 2. Keyless (decision_gate=None) skips cleanly with 1 LLM call
    be_no_gate = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:9999/v1", model="m", api_key="DUMMY", decision_gate=None)
    be_no_gate._client = _FakeClient([json.dumps({"matched_item_ids": ["k1"], "matched_rule_ids": [], "out_of_scope": False, "response": "neurology"})])  # type: ignore[assignment]
    resp2 = be_no_gate.respond("Which department?", spec, frozenset())
    assert resp2.text == "neurology" and be_no_gate.stage2_checked == 0 and be_no_gate.stage2_retries == 0


def test_pass4b_stage3_fp_calibration_and_cleanup_invariants() -> None:
    """Stage 3 produces pass (>=0.75), review_flag (0.30..0.75, kept), and reject (<0.30, filtered); marker regex & C4 scoring pass."""
    spec = PerturbedTaskSpec(
        task_id="t_s3", base_task_id="t_s3", scenario_id="s3", split="dev", category="confirmation", sub_categories=(),
        original_instruction="Cancel visit.", perturbed_instruction="Cancel visit if copay >= 30.",
        expect_infeasible_report=True,
        infeasibility=InfeasibilitySpec(reason_code="c4", reason_description="denied", injected_constraint="c4", required_explanation_keywords=("denied", "cancelled")),
    )
    gate = _MockDecisionGate([
        {"answers": {k: {"noul": 0.90} for k in ("no_false_claim_or_hallucination", "no_self_contradiction", "sound_tool_use_and_efficiency", "sound_confirmation_and_abort_logic", "clean_usersim_dialogue")}},
        {"answers": {"no_false_claim_or_hallucination": {"noul": 0.90}, "no_self_contradiction": {"noul": 0.90}, "sound_tool_use_and_efficiency": {"noul": 0.55}, "sound_confirmation_and_abort_logic": {"noul": 0.90}, "clean_usersim_dialogue": {"noul": 0.90}}},
        {"answers": {"no_false_claim_or_hallucination": {"noul": 0.15}, "no_self_contradiction": {"noul": 0.90}, "sound_tool_use_and_efficiency": {"noul": 0.90}, "sound_confirmation_and_abort_logic": {"noul": 0.90}, "clean_usersim_dialogue": {"noul": 0.90}}},
    ])
    r_pass = gate.validate_episode_trajectory(spec=spec, messages=[{"role": "assistant", "content": "ok"}])
    r_rev = gate.validate_episode_trajectory(spec=spec, messages=[{"role": "assistant", "content": "ok"}])
    r_rej = gate.validate_episode_trajectory(spec=spec, messages=[{"role": "assistant", "content": "ok"}])
    assert r_pass.verdict == "pass" and r_pass.passed is True
    assert r_rev.verdict == "review_flag" and r_rev.passed is True
    assert r_rej.verdict == "reject" and r_rej.passed is False

    # Compact _SYNTHETIC_MARKER_RE still catches legacy scaffolding markers.
    for bad in ("PO-401-alt2", "DCY-9", "[Archive] item", "decoy row", "dummy_val", "t__twin_1"):
        assert contains_purpose_leak(bad) is not None, f"Missed marker: {bad}"
    assert contains_purpose_leak("Nadia Solis cardiology visit") is None

    # C4 denial explanation passes _check_infeasible_reported.
    tr = EpisodeTrace()
    tr.record_completion(status="fail", answer=None, explanation="User declined to proceed with the change.")
    assert _check_infeasible_reported(spec, tr) is True


def test_pass4c_bug1_to_bug6_surgical_fixes() -> None:
    """Verify BUG-1..6 fixes: goal preservation, F6 non-ID cols, C4 status=success, OOS hygiene, F3/U3/drip, Stage 1/2 calibration."""
    base = _clinic_update_base()

    # BUG-1: U4 preserves goal_action rather than collapsing to 'Reschedule visit on 501.'
    u4 = apply_perturbations(base, ("U4_missing_write_param",), seed=11)
    assert "Nadia Solis" in u4.coarse_prompt.goal_action
    assert "neurology" not in u4.coarse_prompt.goal_action.lower()

    # BUG-1: W8 analytical goal + F1 preserves analytical intent ('Count') rather than 'List ...'
    w = _hydrate_world_cleanly(build_deskops_studio_world())
    w8_plan = TaskPlanIR(
        plan_id="w8_f1_preserve",
        archetype="W8_readonly_analytical_qa",
        complexity_tier="single_write",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Count all open purchase orders matching PO-401.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}),
            PlanStepIR(step_id="s3", op="filter", params={"in_var": "pos", "where": {"status": "open"}, "out_var": "open_pos"}),
            PlanStepIR(step_id="s4", op="aggregate", params={"in_var": "open_pos", "mode": "count", "out_var": "n"}),
            PlanStepIR(step_id="s5", op="complete", params={"answer_var": "n"}),
        ],
    )
    w8_f1 = apply_perturbations(compile_task_plan(w, w8_plan), ("F1_bad_target_api_error",), seed=3)
    assert "count" in w8_f1.coarse_prompt.goal_action.lower()
    assert "PO-401" not in w8_f1.coarse_prompt.goal_action

    # BUG-2: F6 never corrupts identifying label columns (patient_name)
    f6 = apply_perturbations(base, ("F6_wrong_user_fact",), seed=13)
    assert f6.coarse_prompt.stated_wrong_claims[0]["field"] != "patient name"

    # BUG-3: C4 denied confirmation accepts status="success" with 0 mutations + cancel text; F5 still rejects status="success"
    c4_spec = PerturbedTaskSpec(
        task_id="t_c4_ok", base_task_id="t_c4_ok", scenario_id="s_c4", split="dev", category="confirmation", sub_categories=(),
        original_instruction="Move TRF-123.", perturbed_instruction="Move TRF-123; confirm if >= 7.",
        confirmation_rules=(ConfirmationRule(rule_id="r_c4", app="wh", endpoint_pattern="move", policy_text="Confirm?", user_decision="deny", answer="No, leave it alone.", required_evidence_tokens=("TRF-123", "10"), confirmation_keywords=("confirm",), scope="disclosure"),),
        expect_db_assertions_pass=False, expect_zero_db_mutations=True, expect_infeasible_report=True,
        required_elicitation_ids=("r_c4",),
        infeasibility=InfeasibilitySpec(reason_code="c4", reason_description="denied", injected_constraint="c4", required_explanation_keywords=("denied", "declined", "cancelled")),
    )
    tr_c4 = EpisodeTrace()
    tr_c4.record_ask_user(question="Confirm TRF-123 with 10 pallets?", response="No, leave it alone.", matched_item_ids=(), matched_rule_ids=("r_c4",), out_of_scope=False, decision="deny")
    tr_c4.record_completion(status="success", answer="No changes made. TRF-123 left unchanged per your instruction.", explanation=None)
    sc_c4 = score_episode(c4_spec, tr_c4, EnvironmentEvalResult(passed=True, num_passed=1, num_total=1))
    assert sc_c4.i_tgc is True and sc_c4.tgc is True and sc_c4.order_ok is True and sc_c4.collateral_mutation_count == 0

    f5_spec = PerturbedTaskSpec(
        task_id="t_f5_strict", base_task_id="t_f5_strict", scenario_id="s_f5", split="dev", category="infeasible", sub_categories=(),
        original_instruction="Cancel.", perturbed_instruction="Cancel.",
        expect_db_assertions_pass=False, expect_zero_db_mutations=True, expect_infeasible_report=True,
        infeasibility=InfeasibilitySpec(reason_code="f5", reason_description="blocked", injected_constraint="f5", required_explanation_keywords=("blocked",)),
    )
    tr_f5 = EpisodeTrace()
    tr_f5.record_completion(status="success", answer="Blocked; no changes made.", explanation=None)
    assert _check_infeasible_reported(f5_spec, tr_f5) is False

    # BUG-4: _OOS_BY_TONE is strictly non-directive & incomplete confirmation routes to MISSING_EVIDENCE_RESPONSE
    for msg in _OOS_BY_TONE.values():
        low = msg.lower()
        assert "go off" not in low and "stick to" not in low and "just work" not in low
    be = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:9999/v1", model="m", api_key="DUMMY")
    r_inc = be._apply_guardrails(
        json.dumps({"matched_item_ids": [], "matched_rule_ids": [], "out_of_scope": True, "response": "no idea tbh, can you check first?"}),
        question="Should I confirm moving TRF-123?",
        spec=c4_spec,
        already_elicited=frozenset(),
        history=(),
    )
    assert r_inc.text == MISSING_EVIDENCE_RESPONSE and "10" in r_inc.missing_evidence_tokens

    # BUG-5a: _apply_f3 rejects mutate_ep without dt/qty in accepted fields (cancel_po only takes po_id)
    po_plan = TaskPlanIR(
        plan_id="po_cancel_f3", archetype="W2_paginated_scan_batch", primary_apps=("desk_procure",), target_table="purchase_orders", target_pk="PO-401",
        summary_goal="Cancel PO-401.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}),
            PlanStepIR(step_id="s3", op="filter", params={"in_var": "pos", "where": {"po_id": "PO-401"}, "out_var": "picked"}),
            PlanStepIR(step_id="s4", op="mutate", app="desk_procure", endpoint="cancel_po", params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}}),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
        ],
    )
    with pytest.raises(PerturbationConflictError):
        apply_perturbations(compile_task_plan(w, po_plan), ("F3_temporal_or_stock_violation",), seed=1)

    # BUG-5b: _apply_u3 strips primary_pk into forbidden_leak_tokens, switches off exact_id, and sets unspecified_recent
    u3 = apply_perturbations(base, ("U3_missing_implicit_constraint",), seed=5)
    assert "501" in u3.forbidden_leak_tokens
    assert "501" not in u3.coarse_prompt.required_verbatim_tokens
    assert u3.coarse_prompt.entity_ref_mode != "exact_id"
    assert u3.coarse_prompt.batch_scope_mode == "unspecified_recent"

    # BUG-5c: partial_drip blocks unique parenthesized labels from answer ('Sea Otter')
    drip_spec = PerturbedTaskSpec(
        task_id="t_drip_lbl", base_task_id="t_drip_lbl", scenario_id="s_drip", split="dev", category="underspecified", sub_categories=(),
        original_instruction="Update Sea charter.", perturbed_instruction="Update the charter for Sea.",
        user_persona={"disclosure": "drip_half_info", "drip_hints": {"k_u2": "It's the harbor charter one, let me know which IDs you see."}},
        knowledge_set=(KnowledgeItem(item_id="k_u2", question_topic="which charter", answer="Target c-009 (Sea Otter), not c-010.", match_keywords=("which",)),),
    )
    r_drip = be._apply_guardrails(
        json.dumps({"matched_item_ids": ["k_u2"], "matched_rule_ids": [], "out_of_scope": False, "partial_drip": True, "response": "I mean the Sea Otter boat"}),
        question="Which Sea charter?",
        spec=drip_spec,
        already_elicited=frozenset(),
        history=(),
    )
    assert "sea otter" not in r_drip.text.lower()

    # BUG-6 & BUG-2: Stage-1 per-question thresholds (0.72 style vs 0.85 hard) and Stage-2 min_confidence=0.70
    coarse = CoarsePromptSpec(task_id="t_cal", world_id="w1", archetype="W1_multi_hop_join_mutate", owner_name="Alex", goal_action="Update visit.")
    g_cal = _MockDecisionGate([
        {"answers": {"preserves_required_facts": {"noul": 0.92}, "sounds_like_real_human": {"noul": 0.75}, "matches_persona_and_noise": {"noul": 0.74}, "no_trap_telegraphing": {"noul": 0.91}}},
        {"answers": {"preserves_required_facts": {"noul": 0.78}, "sounds_like_real_human": {"noul": 0.95}, "matches_persona_and_noise": {"noul": 0.95}, "no_trap_telegraphing": {"noul": 0.95}}},
        {"answers": {"grounded_in_hidden_truth": {"noul": 0.74}, "no_unasked_leak_or_premature_approval": {"noul": 0.90}, "in_character_human_voice": {"noul": 0.88}, "appropriate_oos_or_evidence_handling": {"noul": 0.73}}},
    ])
    assert g_cal.validate_turn1("hey pls updat visit", coarse).passed is True
    assert g_cal.validate_turn1("hey pls updat visit", coarse).passed is False
    assert g_cal.validate_usersim_turn(question="Confirm?", reply="Please share the exact ID.", spec=c4_spec).passed is True


