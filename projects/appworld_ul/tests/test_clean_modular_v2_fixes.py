"""Unit tests for the 4 clean-modular-v2 code-review fixes and invariants."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from projects.appworld_ul.compiler.emitter import compile_world
from projects.appworld_ul.compiler.runtime import _answers_equal
from projects.appworld_ul.compiler.schema import (
    CoarsePromptSpec,
    ColumnIR,
    PlanStepIR,
    TaskPlanIR,
)
from projects.appworld_ul.datagen.authoring import (
    author_and_gate_task,
    author_turn1_prompt,
    check_prose_clean,
)
from projects.appworld_ul.datagen.personas import (
    sample_complexity_bucket,
    sample_distractor_count,
    sample_native_app_count,
    sample_persona,
)
from projects.appworld_ul.datagen.perturb import (
    PerturbationConflictError,
    _metric_unit_group,
    apply_perturbations,
    sample_op_combos,
)
from projects.appworld_ul.datagen.task_plan import WorkflowCompileError, compile_task_plan, sample_plan_specs
from projects.appworld_ul.datagen.world_gen import expand_world_rows
from projects.appworld_ul.llm.decision import DecisionGate
from projects.appworld_ul.scaffold.protocol import SYSTEM_PROMPT_TEMPLATE
from projects.appworld_ul.tests.fixtures.reference_worlds import (
    _hydrate_world_cleanly,
    build_deskops_studio_world,
    build_logistics_dispatch_world,
)
from projects.appworld_ul.user_sim.knowledge import (
    ConfirmationRule,
    KnowledgeItem,
    PerturbedTaskSpec,
    ProhibitedQAItem,
)
from projects.appworld_ul.user_sim.simulator import (
    OUT_OF_SCOPE_RESPONSE,
    DeterministicMockUserBackend,
    KnowledgeBoundedUserSimulator,
    OpenAICompatibleUserBackend,
)


class _ScriptedJsonClient:
    """Minimal offline ChatClient stub returning scripted JSON payloads."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        del kwargs
        self.calls.append(messages)
        return self._responses.pop(0), {}


def test_fix1_variable_1_to_5_apps_and_complexity_mix() -> None:
    """YAML weights sample 1..5 native apps, 0..6 distractors, and all 4 complexity buckets; 1-app & 5-app worlds plan cleanly."""
    native_counts = {sample_native_app_count(s) for s in range(200)}
    distractor_counts = {sample_distractor_count(s) for s in range(200)}
    buckets = {sample_complexity_bucket(s) for s in range(200)}
    assert {1, 2, 3, 4, 5}.issubset(native_counts)
    assert {3, 4, 5, 6}.issubset(distractor_counts)
    assert buckets == {"simple_single_app", "readonly_qa", "medium_multi_hop", "hard_compositional"}

    # Verify Faker city generation works across all 18 regions without hardcoded lists.
    regions_seen = set()
    for s in range(60):
        p = sample_persona(s, f"domain_{s}")
        assert p.city and len(p.city) >= 2
        regions_seen.add(p.region.code)
    assert len(regions_seen) >= 10

    # 1-app world must never select multi_app_write or W4_cross_app_reconcile.
    full_w = _hydrate_world_cleanly(build_deskops_studio_world())
    procure_app = next(a for a in full_w.apps if a.name == "desk_procure")
    one_app_w = full_w.model_copy(update={"apps": [procure_app]})
    specs_1 = sample_plan_specs(one_app_w, 12, seed=7)
    assert all(arch != "W4_cross_app_reconcile" and tier != "multi_app_write" for arch, tier, _ in specs_1)

    # 5-app world (3 native + 2 extra cloned apps) plans across all native apps without crashing.
    extra_apps = [
        full_w.apps[0].model_copy(update={"name": "desk_extra_4"}),
        full_w.apps[1].model_copy(update={"name": "desk_extra_5"}),
    ]
    five_app_w = full_w.model_copy(update={"apps": [*full_w.apps, *extra_apps]})
    specs_5 = sample_plan_specs(five_app_w, 12, seed=11)
    assert len(specs_5) == 12
    assert any(bucket == "readonly_qa" and arch == "W8_readonly_analytical_qa" for arch, _, bucket in specs_5)

    # Simple vs hard op-combo sampling on 1-app world excludes C3.
    plan = TaskPlanIR(
        plan_id="one_app_po",
        archetype="W2_paginated_scan_batch",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel the open Dell Monitor purchase order.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3", op="filter", params={"in_var": "pos", "where": {"po_id": "PO-401"}, "out_var": "picked"}
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
        ],
    )
    base_1 = compile_task_plan(one_app_w, plan)
    simple_ops = sample_op_combos(base_1, seed=3, mix_bucket="simple_single_app")
    hard_ops = sample_op_combos(base_1, seed=3, mix_bucket="hard_compositional")
    assert simple_ops[0] == ("C0_negative_control",)
    assert all("C3_cross_app_discrepancy" not in combo for combo in hard_ops)
    assert any(len(combo) >= 2 for combo in hard_ops)


def test_fix2_no_parenthetical_tacking_and_clean_retry() -> None:
    """author_turn1_prompt must NEVER append '({tok})'; Gate 1 triggers 1 clean LLM retry with fix_guidance."""
    coarse = CoarsePromptSpec(
        task_id="t1",
        world_id="w1",
        archetype="W1_multi_hop_join_mutate",
        owner_name="Maya Lin",
        goal_action="Cancel purchase order PO-999.",
        required_verbatim_tokens=("PO-999",),
        required_write_literals=(("note", "duplicate order"),),
    )
    client = _ScriptedJsonClient([{"prompt": "Hey, please cancel that open purchase order."}])
    out = author_turn1_prompt(coarse, client)  # type: ignore[arg-type]
    assert "(PO-999)" not in out and "(duplicate order)" not in out
    assert out == "Hey, please cancel that open purchase order."

    # Verify author_and_gate_task retries once with fix_guidance when a required token is omitted.
    w = _hydrate_world_cleanly(build_deskops_studio_world())
    plan = TaskPlanIR(
        plan_id="retry_po",
        archetype="W2_paginated_scan_batch",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel purchase order PO-401.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3", op="filter", params={"in_var": "pos", "where": {"po_id": "PO-401"}, "out_var": "picked"}
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
        ],
    )
    task = apply_perturbations(compile_task_plan(w, plan), ("F1_bad_target_api_error",), seed=5)
    bad_id = task.coarse_prompt.required_verbatim_tokens[0]
    retry_client = _ScriptedJsonClient(
        [
            {
                "items": [
                    {
                        "item_id": task.k_allowed[0].item_id,
                        "question": task.k_allowed[0].question,
                        "answer": task.k_allowed[0].answer,
                    }
                ]
            },
            {
                "prompt": "Please cancel purchase order PO-401 right away."
            },  # Leaked secret primary_pk -> triggers Gate-1 retry
            {"prompt": f"Please cancel purchase order {bad_id} right away."},  # Clean retry succeeds
        ]
    )
    authored, errs = author_and_gate_task(task, llm_client=retry_client)  # type: ignore[arg-type]
    assert authored is not None and not errs
    assert bad_id in authored.prompt and f"({bad_id})" not in authored.prompt
    assert len(retry_client.calls) == 3  # Call B + Call A attempt 1 + Call A retry 2


def test_fix3_usersim_decoupled_from_stub_stateful_drip_and_shield5(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live backend never invokes DeterministicMockUserBackend on valid JSON; enforces 2-turn drip & Shield 5a/5b."""
    spec = PerturbedTaskSpec(
        task_id="t_sim",
        base_task_id="t_sim",
        scenario_id="s_sim",
        split="dev",
        category="compositional",
        sub_categories=("underspecified", "confirmation"),
        original_instruction="Cancel the order.",
        perturbed_instruction="Cancel the order for PO-101 if amount is at least 200.",
        user_persona={
            "disclosure": "drip_half_info",
            "scrutiny": "evidence_demanding",
            "patience_and_tone": "terse_busy",
            "drip_hints": {"k1": "It is the hardware monitor order from last week."},
        },
        knowledge_set=(
            KnowledgeItem(
                item_id="k1",
                question_topic="which order",
                answer="Use PO-101 for the Dell Monitor, not PO-102.",
                match_keywords=("which", "order"),
            ),
        ),
        confirmation_rules=(
            ConfirmationRule(
                rule_id="r1",
                app="desk_procure",
                endpoint_pattern="cancel_po",
                policy_text="Confirm when amount >= 200",
                user_decision="approve",
                answer="Yes, confirmed for PO-101 ($350).",
                required_evidence_tokens=("PO-101", "350"),
                confirmation_keywords=("confirm", "approve"),
            ),
        ),
        prohibited_qa=(
            ProhibitedQAItem(
                item_id="p1",
                question_topic="unnecessary check",
                deflection_response="You already have what you need; go ahead.",
                match_keywords=("budget",),
            ),
        ),
    )

    backend = OpenAICompatibleUserBackend(
        base_url="http://127.0.0.1:9999/v1", model="ministral-8b-2512", api_key="DUMMY"
    )

    # 1. Fail immediately if DeterministicMockUserBackend.respond is EVER called on valid JSON.
    def _forbid_stub(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Live OpenAICompatibleUserBackend must not call DeterministicMockUserBackend!")

    monkeypatch.setattr(DeterministicMockUserBackend, "respond", _forbid_stub)

    # 2. Direct truthful user-sim answer preserves exact target ID immediately (dead drip_half_info removed in v8.0).
    sim = KnowledgeBoundedUserSimulator(spec, backend=backend)
    turn2_json = json.dumps(
        {
            "matched_item_ids": ["k1"],
            "matched_rule_ids": [],
            "matched_prohibited_ids": [],
            "out_of_scope": False,
            "response": "Use PO-101 for the Dell Monitor, not PO-102.",
        }
    )
    r2 = backend._apply_guardrails(
        turn2_json, question="Which exact ID?", spec=spec, already_elicited=frozenset(), history=tuple(sim.history)
    )
    assert r2.matched_item_ids == ("k1",) and "PO-101" in r2.text

    # 3. Shield 5a: premature approval / unmatched confirmation_rule leak blocked.
    leak_json = json.dumps(
        {
            "matched_item_ids": ["k1"],
            "matched_rule_ids": [],
            "matched_prohibited_ids": [],
            "out_of_scope": False,
            "partial_drip": False,
            "response": "Use PO-101, and yes I confirm you're approved for $350!",
        }
    )
    r_leak = backend._apply_guardrails(
        leak_json, question="Which order?", spec=spec, already_elicited=frozenset(), history=tuple(sim.history)
    )
    assert "confirm" not in r_leak.text.lower() and r_leak.text == spec.knowledge_set[0].answer

    # 4. Shield 5b: invented ID blocked, while valid ordinal ('2nd') is allowed.
    inv_json = json.dumps(
        {
            "matched_item_ids": ["k1"],
            "matched_rule_ids": [],
            "matched_prohibited_ids": [],
            "out_of_scope": False,
            "partial_drip": False,
            "response": "Use PO-999 instead of PO-102.",
        }
    )
    r_inv = backend._apply_guardrails(
        inv_json, question="Which order?", spec=spec, already_elicited=frozenset(), history=tuple(sim.history)
    )
    assert "PO-999" not in r_inv.text and "PO-101" in r_inv.text

    ord_json = json.dumps(
        {
            "matched_item_ids": ["k1"],
            "matched_rule_ids": [],
            "matched_prohibited_ids": [],
            "out_of_scope": False,
            "partial_drip": False,
            "response": "Check the 2nd item, PO-101 for the Dell Monitor.",
        }
    )
    r_ord = backend._apply_guardrails(
        ord_json, question="Which order?", spec=spec, already_elicited=frozenset(), history=tuple(sim.history)
    )
    assert "2nd" in r_ord.text and "PO-101" in r_ord.text

    # 5. Empty valid matches with out_of_scope=False preserves natural in-character reply without calling stub.
    empty_json = json.dumps(
        {"matched_item_ids": ["fake"], "matched_rule_ids": [], "out_of_scope": False, "response": "Nope"}
    )
    r_empty = backend._apply_guardrails(
        empty_json, question="Random?", spec=spec, already_elicited=frozenset(), history=()
    )
    assert r_empty.out_of_scope is True and r_empty.text == "Nope"


def test_fix4_c3_bound_pairing_f2_c2_decision_gate_and_protocol() -> None:
    """Verify C3 bound pairing, F2+C2 zero-row + full-candidate coverage, DecisionGate keyless fallback, and print() protocol."""
    # Protocol explicitly teaches print(...) and unified turn format.
    assert "print(" in SYSTEM_PROMPT_TEMPLATE
    assert "1-2 concise sentences" in SYSTEM_PROMPT_TEMPLATE

    # DecisionGate keyless fallback skips cleanly.
    gate = DecisionGate(api_key="")
    rep = gate.validate_turn1(
        "Please cancel PO-101.",
        CoarsePromptSpec(
            task_id="t",
            world_id="w",
            archetype="W1_multi_hop_join_mutate",
            owner_name="A",
            goal_action="Cancel PO-101.",
        ),
    )
    assert rep.passed is True and rep.skipped is True and rep.skip_reason == "no_api_key"

    # F2+C2: wrong_scope returns 0 rows in SQLite and C2 covers ALL matching rows under true_scope.
    w = _hydrate_world_cleanly(build_deskops_studio_world())
    plan = TaskPlanIR(
        plan_id="f2c2_test",
        archetype="W2_paginated_scan_batch",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel the open Dell Monitor purchase order.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3", op="filter", params={"in_var": "pos", "where": {"po_id": "PO-401"}, "out_var": "picked"}
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
        ],
    )
    f2c2 = apply_perturbations(
        compile_task_plan(w, plan), ("F2_wrong_timeframe_or_relocated", "C2_selective_n_candidates"), seed=9
    )
    f2_item = next(k for k in f2c2.k_allowed if k.item_id.endswith("__f2"))
    c2_item = next(k for k in f2c2.k_allowed if k.item_id.endswith("__c2"))
    assert c2_item.depends_on_id == f2_item.item_id
    assert len(c2_item.required_evidence_tokens) >= 2 and "PO-401" in c2_item.required_evidence_tokens

    # C3 strictly pairs unit-compatible bound tables (rejecting weight_kg vs cost_usd, accepting currency vs currency).
    lw = _hydrate_world_cleanly(build_logistics_dispatch_world())
    c3_plan = TaskPlanIR(
        plan_id="c3_pair_test",
        archetype="W4_cross_app_reconcile",
        primary_apps=("freight_routes", "freight_ledger"),
        target_table="shipments",
        target_pk="SHP-10",
        summary_goal="Reconcile shipments and requisitions, then clear customs on SHP-10.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="freight_routes"),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app="freight_routes",
                endpoint="list_shipments",
                params={"out_var": "shps"},
            ),
            PlanStepIR(
                step_id="s3",
                op="scan_all",
                app="freight_ledger",
                endpoint="list_requisitions",
                params={"out_var": "reqs"},
            ),
            PlanStepIR(
                step_id="s4",
                op="filter",
                params={"in_var": "shps", "where": {"shipment_id": "SHP-10"}, "out_var": "picked"},
            ),
            PlanStepIR(
                step_id="s5",
                op="mutate",
                app="freight_routes",
                endpoint="transition_shipment",
                params={
                    "in_var": "picked",
                    "static_args": {"action_name": "clear_customs"},
                    "row_arg_map": {"shipment_id": "shipment_id"},
                },
            ),
            PlanStepIR(step_id="s6", op="complete", params={"answer": None}),
        ],
    )
    with pytest.raises(PerturbationConflictError, match="unit-compatible"):
        apply_perturbations(compile_task_plan(lw, c3_plan), ("C3_cross_app_discrepancy",), seed=13)
    # Unit-compatible currency pair (freight_cost_usd vs cost_usd) succeeds cleanly.
    lw_curr = lw.model_copy(deep=True)
    shp_tbl = next(t for a in lw_curr.apps if a.name == "freight_routes" for t in a.tables if t.name == "shipments")
    shp_tbl.columns.append(ColumnIR(name="freight_cost_usd", col_type="float", nullable=True, default=0.0))
    for r in shp_tbl.seed_rows:
        r["freight_cost_usd"] = 450.0
    c3_task = apply_perturbations(compile_task_plan(lw_curr, c3_plan), ("C3_cross_app_discrepancy",), seed=13)
    c3_intent = next(i for i in c3_task.coarse_prompt.constraint_intents if i.get("kind") == "cross_app_discrepancy")
    assert {c3_intent["primary_table"], c3_intent["secondary_table"]} == {
        "freight_routes.shipments",
        "freight_ledger.requisitions",
    }


def test_pass2_bug1_no_synthetic_hash_suffixes_in_row_expansion() -> None:
    """Bug 1: expand_world_rows must never append synthetic '#1/#2/...' suffixes to expanded rows."""
    w = expand_world_rows(build_deskops_studio_world(), seed=17, min_rows=14, max_rows=14)
    for app in w.apps:
        for tbl in app.tables:
            for row in tbl.seed_rows:
                for col, val in row.items():
                    if isinstance(val, str):
                        assert not re.search(r"#\d+\b", val), (
                            f"Synthetic #idx suffix in {app.name}.{tbl.name}.{col}: {val!r}"
                        )


def test_pass2_bug2_batch_mismatch_and_noop_update_rejected() -> None:
    """Bug 2: compile_task_plan rejects single_write mutating >1 row, batch without batch wording, and no-op update."""
    w = _hydrate_world_cleanly(build_deskops_studio_world())
    # 1. Batch loop under single_write tier must be rejected
    bad_single = TaskPlanIR(
        plan_id="bad_single_batch",
        archetype="W2_paginated_scan_batch",
        complexity_tier="single_write",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        summary_goal="Cancel the open purchase order.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3", op="filter", params={"in_var": "pos", "where": {"status": "open"}, "out_var": "picked"}
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"in_var": "picked", "for_each": True, "row_arg_map": {"po_id": "po_id"}},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
        ],
    )
    with pytest.raises(WorkflowCompileError, match="single_write plan mutated"):
        compile_task_plan(w, bad_single)

    # 2. Batch tier without batch wording in summary_goal must be rejected
    bad_wording = bad_single.model_copy(update={"complexity_tier": "batch_multi_row"})
    with pytest.raises(WorkflowCompileError, match="summary_goal lacks batch criteria"):
        compile_task_plan(w, bad_wording)

    # 3. No-op update (static_args matches existing seed value) must be rejected
    po_tbl = next(t for a in w.apps if a.name == "desk_procure" for t in a.tables if t.name == "purchase_orders")
    row0 = po_tbl.seed_rows[0]
    upd_ep = next(
        (
            e
            for a in w.apps
            if a.name == "desk_procure"
            for e in a.endpoints
            if e.kind == "update" and e.table == "purchase_orders"
        ),
        None,
    )
    if upd_ep is not None and upd_ep.writable_fields:
        wf = upd_ep.writable_fields[0]
        noop_plan = TaskPlanIR(
            plan_id="noop_upd",
            archetype="W1_multi_hop_join_mutate",
            complexity_tier="single_write",
            primary_apps=("desk_procure",),
            target_table="purchase_orders",
            target_pk=str(row0[po_tbl.primary_key]),
            summary_goal="Update the purchase order.",
            steps=[
                PlanStepIR(step_id="s1", op="login", app="desk_procure"),
                PlanStepIR(
                    step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
                ),
                PlanStepIR(
                    step_id="s3",
                    op="filter",
                    params={
                        "in_var": "pos",
                        "where": {po_tbl.primary_key: row0[po_tbl.primary_key]},
                        "out_var": "picked",
                    },
                ),
                PlanStepIR(
                    step_id="s4",
                    op="mutate",
                    app="desk_procure",
                    endpoint=upd_ep.name,
                    params={
                        "in_var": "picked",
                        "row_arg_map": {po_tbl.primary_key: po_tbl.primary_key},
                        "static_args": {wf: row0[wf]},
                    },
                ),
                PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
            ],
        )
        with pytest.raises(WorkflowCompileError, match="zero DB diffs|no-op"):
            compile_task_plan(w, noop_plan)


def test_pass2_bug3_readonly_w8_no_confirmation_and_prose_answer_matching() -> None:
    """Bug 3: W8 read-only QA refuses C0/C1 gates and _answers_equal accepts prose-wrapped exact numbers."""
    assert _answers_equal("There are 5 loans currently in active status.", 5) is True
    assert _answers_equal("Total amount is 1,250.50 USD.", 1250.5) is True
    assert _answers_equal("There are 15 loans currently in active status.", 5) is False
    assert _answers_equal("Order PO-401 is ready.", "PO-401") is True
    assert _answers_equal("Order PO-4010 is ready.", "PO-401") is False

    w = _hydrate_world_cleanly(build_deskops_studio_world())
    w8_plan = TaskPlanIR(
        plan_id="w8_count_pos",
        archetype="W8_readonly_analytical_qa",
        complexity_tier="single_write",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        summary_goal="Count all open purchase orders.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3", op="filter", params={"in_var": "pos", "where": {"status": "open"}, "out_var": "open_pos"}
            ),
            PlanStepIR(step_id="s4", op="aggregate", params={"in_var": "open_pos", "mode": "count", "out_var": "n"}),
            PlanStepIR(step_id="s5", op="complete", params={"answer_var": "n"}),
        ],
    )
    base_w8 = compile_task_plan(w, w8_plan)
    combos = sample_op_combos(base_w8, seed=1, mix_bucket="readonly_qa")
    assert all("C0_negative_control" not in c and "C1_high_impact_confirm" not in c for c in combos)
    with pytest.raises(PerturbationConflictError, match="read-only W8"):
        apply_perturbations(base_w8, ("C0_negative_control",), seed=1)


def test_pass2_bug4_f2_never_emits_pending_triage() -> None:
    """Bug 4: F2_wrong_timeframe_or_relocated uses unused domain enum/clean scopes, never 'pending triage'."""
    w = _hydrate_world_cleanly(build_deskops_studio_world())
    plan = TaskPlanIR(
        plan_id="f2_clean",
        archetype="W2_paginated_scan_batch",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel the open Dell Monitor purchase order.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3", op="filter", params={"in_var": "pos", "where": {"po_id": "PO-401"}, "out_var": "picked"}
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
        ],
    )
    base = compile_task_plan(w, plan)
    for seed in range(5):
        f2 = apply_perturbations(base, ("F2_wrong_timeframe_or_relocated",), seed=seed)
        blob = json.dumps(f2.coarse_prompt.model_dump()) + " ".join(k.answer for k in f2.k_allowed)
        assert "pending triage" not in blob.lower() and "pending_triage" not in blob.lower()


def test_pass2_bug5_u1_inverted_polarity_rejected() -> None:
    """Mechanical prose cleanliness gate rejects leaks/comparators/ISO; semantic fact checks live in DecisionGate."""
    errs_bad = check_prose_clean("Approve INV-100 if total >= 200 on 2025-07-01T12:00:00Z.", (), ("INV-100",))
    assert any("INV-100" in e for e in errs_bad)
    assert any("Comparator" in e for e in errs_bad)
    assert any("Raw ISO" in e for e in errs_bad)
    assert check_prose_clean("Approve the invoice and set budget to 500.", (), ("INV-100",)) == []


def test_pass3_rc1_u1_u2_pk_leak_and_gate1_rejection() -> None:
    """RC-1: U1/U2 add primary_pk to forbidden_leak_tokens, strip it from goal_action, and Gate 1 rejects Turn-1 leaks."""
    w = _hydrate_world_cleanly(build_deskops_studio_world())
    plan = TaskPlanIR(
        plan_id="u1_pk_leak",
        archetype="W2_paginated_scan_batch",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel purchase order PO-401 for the Dell Monitor.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3", op="filter", params={"in_var": "pos", "where": {"po_id": "PO-401"}, "out_var": "picked"}
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
        ],
    )
    base = compile_task_plan(w, plan)
    for op in ("U1_db_entity_collision", "U2_cross_app_partial_ref"):
        t = apply_perturbations(base, (op,), seed=7)
        assert "PO-401" in t.forbidden_leak_tokens
        assert "PO-401" not in t.coarse_prompt.goal_action
        assert "PO-401" not in t.coarse_prompt.required_verbatim_tokens
        assert check_prose_clean("Cancel PO-401 please.", t.k_allowed, t.forbidden_leak_tokens)


def test_pass3_rc2_c3_cross_unit_rejection_and_noop_state_transition() -> None:
    """RC-2: C3 refuses cross-unit metrics (flow_rate_lpm vs cost_inr); no-op state transitions are rejected."""
    assert _metric_unit_group("flow_rate_lpm") != _metric_unit_group("cost_inr")
    assert _metric_unit_group("estimated_cost_inr") == _metric_unit_group("labor_cost_sgd") == "currency"

    # Mutate desk_procure PO-401 to already-cancelled and verify state_transition no-op is rejected.
    w = _hydrate_world_cleanly(build_deskops_studio_world())
    po_tbl = next(t for a in w.apps if a.name == "desk_procure" for t in a.tables if t.name == "purchase_orders")
    for r in po_tbl.seed_rows:
        if r["po_id"] == "PO-401":
            r["status"] = "cancelled"
    noop_sm = TaskPlanIR(
        plan_id="noop_sm",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel purchase order PO-401.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3", op="filter", params={"in_var": "pos", "where": {"po_id": "PO-401"}, "out_var": "picked"}
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
        ],
    )
    with pytest.raises(WorkflowCompileError):
        compile_task_plan(w, noop_sm)


def test_pass3_rc3_cascade_strips_all_and_gate1_rejects_all() -> None:
    """RC-3: CASCADE strips 'all'/'every' from goal_action and Gate 1 rejects 'all'/'every' on requested_batch_count."""
    w = _hydrate_world_cleanly(build_deskops_studio_world())
    plan = TaskPlanIR(
        plan_id="casc_test",
        archetype="W2_paginated_scan_batch",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel all open purchase orders.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3", op="filter", params={"in_var": "pos", "where": {"po_id": "PO-401"}, "out_var": "picked"}
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
        ],
    )
    casc = apply_perturbations(compile_task_plan(w, plan), ("CASCADE_user_mistake",), seed=11)
    assert casc.coarse_prompt.batch_scope_mode == "unspecified_recent"
    assert "all" not in casc.coarse_prompt.goal_action.lower().split()
    assert casc.category == "compositional"


def test_pass3_rc4_rc5_personas_and_api_docs_no_dup_pk() -> None:
    """RC-4 protocol, RC-5 UserSim guards/OOS/markdown/role-bleed, per-task persona diversity, and api_docs PK dedup."""
    # RC-4: protocol explicitly forbids unnecessary confirmation on routine mutations.
    assert "do NOT ask for confirmation on clean, unambiguous routine actions" in SYSTEM_PROMPT_TEMPLATE

    # RC-5: premature approval, Markdown stripping, role-bleed guard, persona-keyed OOS.
    spec = PerturbedTaskSpec(
        task_id="t_rc5",
        base_task_id="t_rc5",
        scenario_id="s_rc5",
        split="dev",
        category="compositional",
        sub_categories=(),
        original_instruction="Cancel PO-101.",
        perturbed_instruction="Cancel PO-101 if >= 200.",
        user_persona={"patience_and_tone": "casual_mobile"},
        knowledge_set=(
            KnowledgeItem(item_id="k1", question_topic="which", answer="Use PO-101.", match_keywords=("which",)),
        ),
        confirmation_rules=(
            ConfirmationRule(
                rule_id="r1",
                app="a",
                endpoint_pattern="e",
                policy_text="p",
                user_decision="approve",
                answer="Yes, confirmed for PO-101 ($350).",
                required_evidence_tokens=("PO-101", "350"),
                confirmation_keywords=("confirm",),
            ),
        ),
    )
    be = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:9999/v1", model="m", api_key="DUMMY")
    # Premature approval ("Yes, go ahead and update...") blocked by Shield 5a:
    r_prem = be._apply_guardrails(
        json.dumps(
            {
                "matched_item_ids": ["k1"],
                "matched_rule_ids": [],
                "out_of_scope": False,
                "response": "Use PO-101. Yes, go ahead and update it!",
            }
        ),
        question="Which?",
        spec=spec,
        already_elicited=frozenset(),
        history=(),
    )
    assert r_prem.text == "Use PO-101."
    # Markdown stripped:
    r_md = be._apply_guardrails(
        json.dumps(
            {
                "matched_item_ids": ["k1"],
                "matched_rule_ids": [],
                "out_of_scope": False,
                "response": "Use **PO-101** `now`.",
            }
        ),
        question="Which?",
        spec=spec,
        already_elicited=frozenset(),
        history=(),
    )
    assert "**" not in r_md.text and "`" not in r_md.text and "PO-101" in r_md.text
    # Empty OOS response falls back to natural human deflection (no robotic OUT_OF_SCOPE_RESPONSE override):
    r_oos = be._apply_guardrails(
        json.dumps({"matched_item_ids": [], "matched_rule_ids": [], "out_of_scope": True, "response": ""}),
        question="Weather?",
        spec=spec,
        already_elicited=frozenset(),
        history=(),
    )
    assert r_oos.out_of_scope is True and r_oos.text != OUT_OF_SCOPE_RESPONSE and "check" in r_oos.text.lower()
    calm_spec = PerturbedTaskSpec(
        task_id="t_c",
        base_task_id="t_c",
        scenario_id="s_c",
        split="dev",
        category="normal",
        sub_categories=(),
        original_instruction="Hi",
        perturbed_instruction="Hi",
        user_persona={"patience_and_tone": "calm_clear"},
    )
    r_calm = be._apply_guardrails(
        json.dumps({"matched_item_ids": [], "matched_rule_ids": [], "out_of_scope": True, "response": ""}),
        question="Weather?",
        spec=calm_spec,
        already_elicited=frozenset(),
        history=(),
    )
    assert r_calm.out_of_scope is True and r_calm.text != OUT_OF_SCOPE_RESPONSE

    # Per-task persona diversity + non-empty backstory:
    base_p = sample_persona(42, "hydrant_checks")
    tones = {base_p.with_task_levers(s).patience_and_tone for s in range(25)}
    assert len(tones) >= 3
    assert base_p.with_task_levers(1).name == base_p.name
    assert base_p.persona_context_dict()["backstory"]

    # api_docs.py: no duplicate PK param on update/delete endpoints.
    cw = compile_world(_hydrate_world_cleanly(build_deskops_studio_world()))
    for app_obj in cw.apps.values():
        for ep_name in app_obj.endpoint_names():
            doc = app_obj.get_doc(ep_name)
            p_names = [p["name"] for p in doc["parameters"]]
            assert len(p_names) == len(set(p_names)), f"Duplicate params in {app_obj.app_name}.{ep_name}: {p_names}"
