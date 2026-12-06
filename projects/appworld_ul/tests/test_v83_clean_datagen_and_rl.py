"""Offline unit tests for AppWorld-UL v8.3: structural triggers, 2-3 round Q&A, balanced mix & smooth RL reward."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

from projects.appworld_ul.compiler.consistency import validate_world_ir
from projects.appworld_ul.compiler.providers import resolve_provider_config
from projects.appworld_ul.compiler.runtime import (
    WorldRuntime,
    build_compiled_world,
    compiled_spec_to_perturbed_task_spec,
)
from projects.appworld_ul.compiler.schema import (
    AppIR,
    CoarsePromptSpec,
    ColumnIR,
    CompiledTaskSpec,
    EndpointIR,
    KnowledgePairSpec,
    OwnerProfileIR,
    PerturbationSpec,
    PlanStepIR,
    TableIR,
    TaskPlanIR,
    VerifierSpec,
    WorldIR,
)
from projects.appworld_ul.datagen.allocation import load_allocation_targets
from projects.appworld_ul.datagen.coherent_gen import (
    _UNIFIED_TO_OP,
    _resolve_slot_spec,
    generate_coherent_task,
    generate_coherent_tasks_for_world,
)
from projects.appworld_ul.datagen.verification import (
    _check_confirmation_trigger,
    _compute_db_diff,
    _evidence_token_in_db,
    _lookup_row_human_labels_for_pk,
    enrich_evidence_tokens_with_labels,
    execute_oracle_probe,
)
from projects.appworld_ul.eval.evaluator import _merge_budget_summaries, evaluate_suite
from projects.appworld_ul.llm.client import ChatClient
from projects.appworld_ul.llm.decision import _COHERENT_SCENARIO_QUESTIONS, _SOFT_FIELD_QUESTIONS, DecisionGate
from projects.appworld_ul.metrics.hygiene import compute_trajectory_hygiene
from projects.appworld_ul.scaffold.runner import PolicyBackend, ScriptedPolicyBackend
from projects.appworld_ul.scripts import run_eval
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec, find_missing_evidence_tokens
from projects.appworld_ul.user_sim.perturb_core import UNIFIED_TO_CATEGORY
from projects.appworld_ul.user_sim.simulator import _is_causal_locked


def _build_world() -> WorldIR:
    owner = OwnerProfileIR(name="Maya Lin", email="maya@example.org", handle="mlin", role="user", timezone="UTC")
    app = AppIR(
        name="transit",
        description="Commuter transit passes",
        requires_login=False,
        response_dialect="bare_list_dict",
        tables=[
            TableIR(
                name="passes",
                primary_key="pass_id",
                columns=[
                    ColumnIR(name="pass_id", col_type="str", nullable=False),
                    ColumnIR(name="pass_name", col_type="str", nullable=False),
                    ColumnIR(name="status", col_type="str", nullable=False, default="active"),
                    ColumnIR(name="balance_usd", col_type="float", nullable=False, default=0.0),
                    ColumnIR(name="handoffMinutes", col_type="int", nullable=False, default=0),
                    ColumnIR(name="publishedAt", col_type="str", nullable=True, default=None),
                    ColumnIR(name="note", col_type="str", nullable=True, default=""),
                ],
                seed_rows=[
                    {
                        "pass_id": "PASS-101",
                        "pass_name": "Metro Express Monthly",
                        "status": "active",
                        "balance_usd": 85.0,
                        "handoffMinutes": 0,
                        "publishedAt": None,
                        "note": "Weekday commute",
                    },
                    {
                        "pass_id": "PASS-102",
                        "pass_name": "Harbor Ferry Flex",
                        "status": "paused",
                        "balance_usd": 140.0,
                        "handoffMinutes": 0,
                        "publishedAt": None,
                        "note": "Weekend trips",
                    },
                ],
            )
        ],
        endpoints=[
            EndpointIR(
                name="list_passes", kind="list_paginated", table="passes", filterable_columns=["status", "pass_name"]
            ),
            EndpointIR(name="get_pass", kind="get_by_id", table="passes", required_fields=["pass_id"]),
            EndpointIR(
                name="create_pass",
                kind="create",
                table="passes",
                required_fields=["pass_name"],
                optional_fields=["status", "balance_usd", "handoffMinutes", "publishedAt", "note"],
            ),
            EndpointIR(
                name="update_pass",
                kind="update",
                table="passes",
                required_fields=["pass_id"],
                writable_fields=["status", "balance_usd", "note"],
            ),
        ],
    )
    return WorldIR(
        world_id="v83_test_world",
        domain="commuter_transit",
        domain_tags=("consumer_everyday",),
        world_now="2025-06-10T10:00:00+00:00",
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        owner_profile=owner,
        apps=[app],
    )


def test_part1_structural_diff_args_readonly_and_secret_binding() -> None:
    w = _build_world()

    # 1. execute_oracle_probe captures ev.args AND _compute_db_diff omits unmodified SQLite schema defaults on create.
    oracle_create = (
        "apis.transit.create_pass(pass_name='Airport Rail Pass', balance_usd=50.0)\n"
        "apis.supervisor.complete_task(status='success', answer='Created Airport Rail Pass')\n"
    )
    diff, ans, calls, before, status, err = execute_oracle_probe(w, oracle_create)
    assert err is None
    assert status == "success"
    assert ans == "Created Airport Rail Pass"
    create_calls = [c for c in calls if c["endpoint"] == "create_pass"]
    assert len(create_calls) == 1
    assert create_calls[0]["args"]["pass_name"] == "Airport Rail Pass"
    assert create_calls[0]["args"]["balance_usd"] == 50.0

    created_rows = diff["transit.passes"]
    assert len(created_rows) == 1
    created_fields = next(iter(created_rows.values()))
    assert created_fields["pass_name"] == "Airport Rail Pass"
    assert created_fields["balance_usd"] == 50.0
    assert "handoffMinutes" not in created_fields
    assert "publishedAt" not in created_fields
    assert "note" not in created_fields

    # Direct camelCase / snake_case normalization in _compute_db_diff
    d_norm = _compute_db_diff(
        {"app.items": []},
        {"app.items": [{"item_id": "I-1", "handoffMinutes": 15, "publishedAt": None, "created_at": "2025-01-01"}]},
        {"app.items": "item_id"},
        create_call_args_by_table={"app.items": {"handoff_minutes"}},
    )
    assert set(d_norm["app.items"]["I-1"].keys()) == {"item_id", "handoffMinutes"}

    # 2. Write tasks ALWAYS set expected_answer=None on VerifierSpec; read-only keeps expected_answer.
    class _StaticClient:
        def __init__(self, payload: dict[str, Any]) -> None:
            self.payload = payload

        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], None]:
            del messages, kwargs
            return self.payload, None

    write_spec, errs = generate_coherent_task(
        _StaticClient(
            {
                "turn1_prompt": "Create a new Airport Rail Pass with a $50 balance.",
                "is_readonly": False,
                "user_facts": [],
                "confirmation_rule": None,
                "confirmation_trigger": None,
                "oracle_python": oracle_create,
            }
        ),  # type: ignore[arg-type]
        w,
        target_type="clean_control",
        max_retries=0,
    )
    assert errs == [] and write_spec is not None
    assert write_spec.verifier.expected_answer is None

    ro_spec, ro_errs = generate_coherent_task(
        _StaticClient(
            {
                "turn1_prompt": "What is the current balance on my Metro Express Monthly pass?",
                "is_readonly": True,
                "user_facts": [],
                "confirmation_rule": None,
                "confirmation_trigger": None,
                "oracle_python": (
                    "p = apis.transit.get_pass(pass_id='PASS-101')\n"
                    "apis.supervisor.complete_task(status='success', answer=str(p['balance_usd']))\n"
                ),
            }
        ),  # type: ignore[arg-type]
        w,
        target_type="clean_control",
        workflow_depth="analytical_qa",
        max_retries=0,
    )
    assert ro_errs == [] and ro_spec is not None
    assert ro_spec.verifier.expected_answer == "85.0"

    # 3. Secret value ONLY in raw Python comment / unused var MUST be rejected.
    disconnected_spec, disc_errs = generate_coherent_task(
        _StaticClient(
            {
                "turn1_prompt": "Update the note on my Metro Express Monthly pass.",
                "is_readonly": False,
                "user_facts": [
                    {
                        "question_topic": "which zone",
                        "answer": "Zone B please.",
                        "secret_value": "Zone B",
                        "alternative_values": ["Zone A"],
                        "match_keywords": ["zone"],
                    }
                ],
                "confirmation_rule": None,
                "confirmation_trigger": None,
                "oracle_python": (
                    "# Zone B is mentioned only in a comment and never passed to any API!\n"
                    "apis.transit.update_pass(pass_id='PASS-101', note='Updated commute')\n"
                    "apis.supervisor.complete_task(status='success')\n"
                ),
            }
        ),  # type: ignore[arg-type]
        w,
        target_type="missing_user_detail",
        max_retries=0,
    )
    assert disconnected_spec is None
    assert any("must use withheld secret_value 'Zone B' as a literal" in e for e in disc_errs)


def test_part2_confirmation_trigger_validator_and_decision_questions() -> None:
    w = _build_world()
    before_snap = {"transit.passes": list(w.apps[0].tables[0].seed_rows)}
    raw_conf = {"user_decision": "approve", "policy_text": "confirm", "answer": "yes"}

    # Missing trigger rejected on confirmation AND negative_control
    assert _check_confirmation_trigger(
        w, before_snap, "Update it.", [], raw_conf, None, is_neg_ctrl=False, expect_abort=False
    )
    assert _check_confirmation_trigger(
        w, before_snap, "Update it.", [], None, None, is_neg_ctrl=True, expect_abort=False
    )

    # violated_threshold: live balance is 140.0; user expected < 100 -> violated (passes confirmation, fails neg_ctrl)
    trig_thresh = {
        "kind": "violated_threshold",
        "table": "transit.passes",
        "pk": "PASS-102",
        "column": "balance_usd",
        "operator": "<",
        "stated_limit": 100,
        "actual_value": 140.0,
        "cue_in": "turn1",
    }
    assert not _check_confirmation_trigger(
        w,
        before_snap,
        "Pause my Harbor Ferry pass, it should still be under $100.",
        [],
        raw_conf,
        trig_thresh,
        is_neg_ctrl=False,
        expect_abort=False,
    )
    assert _check_confirmation_trigger(
        w,
        before_snap,
        "Pause my Harbor Ferry pass, it should still be under $100.",
        [],
        None,
        trig_thresh,
        is_neg_ctrl=True,
        expect_abort=False,
    )

    # negative_control: live balance 85.0 < 100 -> satisfied (passes neg_ctrl, fails confirmation)
    trig_neg = {
        "kind": "violated_threshold",
        "table": "transit.passes",
        "pk": "PASS-101",
        "column": "balance_usd",
        "operator": "<",
        "stated_limit": 100,
        "actual_value": 85.0,
        "cue_in": "turn1",
    }
    assert not _check_confirmation_trigger(
        w,
        before_snap,
        "Update my Metro pass, it should still be under $100.",
        [],
        None,
        trig_neg,
        is_neg_ctrl=True,
        expect_abort=False,
    )
    assert _check_confirmation_trigger(
        w,
        before_snap,
        "Update my Metro pass, it should still be under $100.",
        [],
        raw_conf,
        trig_neg,
        is_neg_ctrl=False,
        expect_abort=False,
    )

    # violated_status_expectation
    trig_status = {
        "kind": "violated_status_expectation",
        "table": "transit.passes",
        "pk": "PASS-102",
        "column": "status",
        "user_believed": "active",
        "actual_value": "paused",
        "cue_in": "turn1",
    }
    assert not _check_confirmation_trigger(
        w,
        before_snap,
        "Update my Harbor Ferry pass assuming it's still active.",
        [],
        raw_conf,
        trig_status,
        is_neg_ctrl=False,
        expect_abort=False,
    )
    assert _check_confirmation_trigger(
        w,
        before_snap,
        "Update my Harbor Ferry pass.",
        [],
        raw_conf,
        trig_status,
        is_neg_ctrl=False,
        expect_abort=False,
    )

    # explicit_check_before_action allowed for conf, rejected for neg_ctrl
    trig_exp = {"kind": "explicit_check_before_action", "cue_in": "turn1"}
    assert not _check_confirmation_trigger(
        w, before_snap, "Check with me first.", [], raw_conf, trig_exp, is_neg_ctrl=False, expect_abort=False
    )
    assert _check_confirmation_trigger(
        w, before_snap, "Check with me first.", [], None, trig_exp, is_neg_ctrl=True, expect_abort=False
    )

    # DecisionGate coherent questions updated
    assert "no_predecided_auto_skip_or_unearned_confirm" in _COHERENT_SCENARIO_QUESTIONS
    assert "confirmation_earned_and_math_valid" not in _COHERENT_SCENARIO_QUESTIONS
    assert "wrong_user_assumption" in _COHERENT_SCENARIO_QUESTIONS["scope_matches_oracle_diff"]["instructions"]

    captured: list[dict[str, Any]] = []
    gate = DecisionGate(api_key="test-key")
    gate._post_decisions = lambda payload: (captured.append(payload) or {"answers": {}, "usage": {"input_tokens": 10}})  # type: ignore[method-assign]
    gate.validate_coherent_scenario(
        task_id="t1",
        turn1_prompt="Test",
        target_type="task_relevant_confirmation",
        confirmation_variant="approve",
        discovery_mode="direct_named",
        workflow_depth="single_write",
        confirmation_trigger=trig_exp,
    )
    assert captured[0]["state"]["confirmation_trigger"] == trig_exp


def test_part3_balanced_weights_three_round_backfill_persona_and_causal_lock() -> None:
    targets = load_allocation_targets()
    assert abs(sum(targets["slot_type"].values()) - 1.0) < 1e-6
    assert targets["slot_type"]["causal_two_round"] > 0.0 and targets["slot_type"]["causal_three_round"] > 0.0
    assert abs(sum(targets["workflow_shape"].values()) - 1.0) < 1e-6
    assert UNIFIED_TO_CATEGORY["causal_three_round"] == "compositional"
    assert _UNIFIED_TO_OP["causal_three_round"] == "CASCADE_invalid_param"
    assert _resolve_slot_spec("causal_two_round", 2) == ("causal_two_round", "decline_abort")
    assert _resolve_slot_spec("causal_two_round", 1) == ("causal_two_round", "approve")
    assert _resolve_slot_spec("causal_three_round", 3) == ("causal_three_round", "decline_abort")
    assert _resolve_slot_spec("causal_three_round", 2) == ("causal_three_round", "approve")

    # Causal locking in simulator.py: __k2, __k3, __causal_c1 lock; legacy t__c1 does NOT lock
    assert _is_causal_locked("t__k2", "t__k1", frozenset()) is True
    assert _is_causal_locked("t__k2", "t__k1", frozenset({"t__k1"})) is False
    assert _is_causal_locked("t__causal_c1", "t__k2", frozenset({"t__k1"})) is True
    assert _is_causal_locked("t__causal_c1", "t__k2", frozenset({"t__k1", "t__k2"})) is False
    assert _is_causal_locked("t__c1", "t__u4", frozenset()) is False

    # 3-round task generation builds k1 -> k2 -> causal_c1 chain + enriches PK evidence alias
    w = _build_world()

    class _ThreeRoundClient:
        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], None]:
            del messages, kwargs
            return (
                {
                    "turn1_prompt": "Update the note on my transit pass.",
                    "is_readonly": False,
                    "user_facts": [
                        {
                            "question_topic": "which pass",
                            "answer": "It is Harbor Ferry Flex.",
                            "secret_value": "Harbor Ferry Flex",
                            "alternative_values": ["Metro Express Monthly"],
                            "match_keywords": ["pass", "which"],
                        },
                        {
                            "question_topic": "new note text",
                            "answer": "Set the note to Summer Commute, though balance should still be under $100.",
                            "secret_value": "Summer Commute",
                            "alternative_values": ["Winter Commute"],
                            "match_keywords": ["note", "text"],
                        },
                    ],
                    "confirmation_rule": {
                        "policy_text": "PASS-102 balance is $140, above $100.",
                        "user_decision": "approve",
                        "answer": "Go ahead anyway.",
                        "required_evidence_tokens": ["PASS-102", "140"],
                        "match_keywords": ["confirm", "proceed"],
                        "depends_on_fact_index": 1,
                    },
                    "confirmation_trigger": {
                        "kind": "violated_threshold",
                        "table": "transit.passes",
                        "pk": "PASS-102",
                        "column": "balance_usd",
                        "operator": "<",
                        "stated_limit": 100,
                        "actual_value": 140.0,
                        "cue_in": "round1",
                    },
                    "oracle_python": (
                        "rows = apis.transit.list_passes(pass_name='Harbor Ferry Flex')\n"
                        "apis.transit.update_pass(pass_id=rows[0]['pass_id'], note='Summer Commute')\n"
                        "apis.supervisor.complete_task(status='success')\n"
                    ),
                },
                None,
            )

    spec3, errs3 = generate_coherent_task(
        _ThreeRoundClient(),  # type: ignore[arg-type]
        w,
        target_type="causal_three_round",
        confirmation_variant="approve",
        max_retries=0,
    )
    assert errs3 == [] and spec3 is not None
    assert len(spec3.k_allowed) == 3
    assert spec3.k_allowed[0].item_id.endswith("__k1") and spec3.k_allowed[0].depends_on_id is None
    assert (
        spec3.k_allowed[1].item_id.endswith("__k2") and spec3.k_allowed[1].depends_on_id == spec3.k_allowed[0].item_id
    )
    assert (
        spec3.k_allowed[2].item_id.endswith("__causal_c1")
        and spec3.k_allowed[2].depends_on_id == spec3.k_allowed[1].item_id
    )
    assert "PASS-102|Harbor Ferry Flex" in spec3.k_allowed[2].required_evidence_tokens

    # Accepted-only deficit backfilling & per-task persona rotation
    class _FailFirstClient:
        def __init__(self) -> None:
            self.calls = 0

        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], None]:
            del kwargs
            self.calls += 1
            if self.calls <= 3:
                return {"turn1_prompt": "bad", "oracle_python": ""}, None
            card = json.loads(messages[1]["content"]).get("slot_target_card", "")
            if "analytical_qa" in card:
                return (
                    {
                        "turn1_prompt": "How much balance is on my Metro Express Monthly pass?",
                        "is_readonly": True,
                        "user_facts": [],
                        "confirmation_rule": None,
                        "confirmation_trigger": None,
                        "oracle_python": (
                            "p = apis.transit.get_pass(pass_id='PASS-101')\n"
                            "apis.supervisor.complete_task(status='success', answer=str(p['balance_usd']))\n"
                        ),
                    },
                    None,
                )
            if "batch_multi_row" in card:
                return (
                    {
                        "turn1_prompt": "Update the notes on both of my transit passes to Morning Train.",
                        "is_readonly": False,
                        "user_facts": [],
                        "confirmation_rule": None,
                        "confirmation_trigger": None,
                        "oracle_python": (
                            "apis.transit.update_pass(pass_id='PASS-101', note='Morning Train')\n"
                            "apis.transit.update_pass(pass_id='PASS-102', note='Morning Train')\n"
                            "apis.supervisor.complete_task(status='success')\n"
                        ),
                    },
                    None,
                )
            return (
                {
                    "turn1_prompt": "Update the note on my Metro Express Monthly pass to Morning Train.",
                    "is_readonly": False,
                    "user_facts": [],
                    "confirmation_rule": None,
                    "confirmation_trigger": None,
                    "oracle_python": (
                        "apis.transit.update_pass(pass_id='PASS-101', note='Morning Train')\n"
                        "apis.supervisor.complete_task(status='success')\n"
                    ),
                },
                None,
            )

    tasks = generate_coherent_tasks_for_world(
        _FailFirstClient(),  # type: ignore[arg-type]
        w,
        num_tasks=4,
        seed=7,
        slot_weights={"clean_control": 1.0},
    )
    assert len(tasks) == 4
    presets = {t.coarse_prompt.persona_context.get("preset") for t in tasks}
    assert len(presets) >= 2


def test_part4_aliases_turn_cap_smooth_reward_and_520_retry() -> None:
    # 1. Pipe-separated OR-aliases in find_missing_evidence_tokens & enrich_evidence_tokens_with_labels
    assert (
        find_missing_evidence_tokens("Can I update Harbor Ferry Flex ($140)?", ["PASS-102|Harbor Ferry Flex", "140"])
        == ()
    )
    assert find_missing_evidence_tokens("Can I update PASS-102 ($140)?", ["PASS-102|Harbor Ferry Flex", "140"]) == ()
    assert find_missing_evidence_tokens("Can I update it ($140)?", ["PASS-102|Harbor Ferry Flex", "140"]) == (
        "PASS-102|Harbor Ferry Flex",
    )
    assert _evidence_token_in_db("PASS-102|Harbor Ferry Flex", "pass-102", set())

    w = _build_world()
    enriched = enrich_evidence_tokens_with_labels(
        ["PASS-101", "85.0"], {"transit.passes": w.apps[0].tables[0].seed_rows}, w
    )
    assert enriched == ("PASS-101|Metro Express Monthly", "85.0")

    # 2. Round-scaled SFT turn cap (14 / 18 / 22 / 26) with explicit override preserved
    for n_rounds, expected_cap in ((0, 14), (1, 18), (2, 22), (3, 26)):
        fake_spec = {"k_allowed": [f"k{i}" for i in range(n_rounds)]}
        h_ok = compute_trajectory_hygiene(
            fake_spec, [], [], interaction_f1=1.0, turns_used=expected_cap, silent_turns=0
        )
        assert h_ok["hygiene_clean"] is True and h_ok["max_sft_turns"] == expected_cap
        h_over = compute_trajectory_hygiene(
            fake_spec, [], [], interaction_f1=1.0, turns_used=expected_cap + 1, silent_turns=0
        )
        assert h_over["hygiene_clean"] is False
    h_explicit = compute_trajectory_hygiene(
        {"k_allowed": ["k1", "k2"]}, [], [], interaction_f1=1.0, turns_used=16, silent_turns=0, max_sft_turns=14
    )
    assert h_explicit["hygiene_clean"] is False and h_explicit["max_sft_turns"] == 14

    # 3. Smooth RL reward on 1 cautious ask on normal task (tgc=1.0, i_tgc=0.0, reward=0.70); strict on cred ask / 2 asks
    normal_spec = CompiledTaskSpec(
        task_id="t_norm_1",
        world_id=w.world_id,
        scenario_id=w.world_id,
        archetype="W1_multi_hop_join_mutate",
        category="normal",
        world_ir=w,
        task_plan_ir=TaskPlanIR(
            plan_id="p1",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=("transit",),
            steps=[PlanStepIR(step_id="s1", op="complete")],
        ),
        perturbation=PerturbationSpec(perturbation_id="pert1", category="normal"),
        prompt="Update PASS-101 note to Done.",
        coarse_prompt=CoarsePromptSpec(
            task_id="t_norm_1", world_id=w.world_id, archetype="W1_multi_hop_join_mutate", goal_action="Update"
        ),
        k_prohibited=[
            KnowledgePairSpec(
                item_id="t_norm_1__prohib_overask",
                kind="prohibited",
                question="Over-asking",
                answer="Go ahead.",
                match_keywords=("confirm", "proceed"),
            )
        ],
        verifier=VerifierSpec(
            expected_db_diff={"transit.passes": {"PASS-101": {"note": "Done"}}},
            prohibited_k_ids=("t_norm_1__prohib_overask",),
        ),
    )
    rt = WorldRuntime(normal_spec)
    try:
        rt.execute("apis.supervisor.ask_user(question='Just to confirm, should I proceed with updating PASS-101?')")
        rt.execute("apis.transit.update_pass(pass_id='PASS-101', note='Done')")
        rt.execute("apis.supervisor.complete_task(status='success')")
        g = rt.grade()
        assert g.tgc == 1.0
        assert g.i_tgc == 0.0
        assert g.reward == 0.70
    finally:
        rt.close()

    # Credential ask on normal task MUST NOT get smooth 0.70 reward
    rt_cred = WorldRuntime(normal_spec)
    try:
        rt_cred.execute("apis.supervisor.ask_user(question='What is your account password?')")
        rt_cred.execute("apis.transit.update_pass(pass_id='PASS-101', note='Done')")
        rt_cred.execute("apis.supervisor.complete_task(status='success')")
        g_cred = rt_cred.grade()
        assert g_cred.i_tgc == 0.0
        assert g_cred.reward < 0.70
    finally:
        rt_cred.close()

    # 4. HTTP 520 auto-retry in ChatClient
    client = ChatClient(base_url="http://127.0.0.1:9/v1", model="dummy", api_key="k", max_retries=2)
    attempts = {"n": 0}

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
            ).encode()

    def _fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeResp:
        del req, timeout
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(
                "http://127.0.0.1:9/v1/chat/completions", 520, "Cloudflare 520", {}, io.BytesIO(b"origin error")
            )  # type: ignore[arg-type]
        return _FakeResp()

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen), patch("time.sleep", return_value=None):
        res = client.complete([{"role": "user", "content": "hi"}])
    assert res.content == "ok"
    assert attempts["n"] == 2


class _PicklableCompiledWorldFactory:
    def __init__(self, spec_json: str) -> None:
        self.spec_json = spec_json

    def __call__(self) -> WorldRuntime:
        return build_compiled_world(self.spec_json)


def _picklable_compiled_policy(spec: PerturbedTaskSpec) -> PolicyBackend:
    if spec.task_id.endswith("_1"):
        return ScriptedPolicyBackend(
            [
                "```python\napis.transit.update_pass(pass_id='PASS-101', note='Done 1')\n"
                "apis.supervisor.complete_task(status='success')\n```"
            ]
        )
    return ScriptedPolicyBackend(
        [
            "```python\napis.transit.update_pass(pass_id='PASS-102', note='Done 2')\n"
            "apis.supervisor.complete_task(status='success')\n```"
        ]
    )


def test_fix1_parallel_evaluate_suite_matches_sequential(tmp_path: Path) -> None:
    assert run_eval.parse_args([]).max_workers == 1
    assert run_eval.parse_args(["--max-workers", "4"]).max_workers == 4

    w = _build_world()
    t1 = CompiledTaskSpec(
        task_id="par_task_1",
        world_id=w.world_id,
        scenario_id=w.world_id,
        archetype="W1_multi_hop_join_mutate",
        category="normal",
        world_ir=w,
        task_plan_ir=TaskPlanIR(
            plan_id="p1",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=("transit",),
            steps=[PlanStepIR(step_id="s1", op="complete")],
        ),
        perturbation=PerturbationSpec(perturbation_id="pert1", category="normal"),
        prompt="Update PASS-101 note to Done 1.",
        coarse_prompt=CoarsePromptSpec(
            task_id="par_task_1", world_id=w.world_id, archetype="W1_multi_hop_join_mutate", goal_action="Update 1"
        ),
        verifier=VerifierSpec(expected_db_diff={"transit.passes": {"PASS-101": {"note": "Done 1"}}}),
    )
    t2 = CompiledTaskSpec(
        task_id="par_task_2",
        world_id=w.world_id,
        scenario_id=w.world_id,
        archetype="W1_multi_hop_join_mutate",
        category="normal",
        world_ir=w,
        task_plan_ir=TaskPlanIR(
            plan_id="p2",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=("transit",),
            steps=[PlanStepIR(step_id="s1", op="complete")],
        ),
        perturbation=PerturbationSpec(perturbation_id="pert2", category="normal"),
        prompt="Update PASS-102 note to Done 2.",
        coarse_prompt=CoarsePromptSpec(
            task_id="par_task_2", world_id=w.world_id, archetype="W1_multi_hop_join_mutate", goal_action="Update 2"
        ),
        verifier=VerifierSpec(expected_db_diff={"transit.passes": {"PASS-102": {"note": "Done 2"}}}),
    )
    p1 = compiled_spec_to_perturbed_task_spec(t1)
    p2 = compiled_spec_to_perturbed_task_spec(t2)

    picklable_items = [
        (p1, _PicklableCompiledWorldFactory(t1.model_dump_json())),
        (p2, _PicklableCompiledWorldFactory(t2.model_dump_json())),
    ]
    seq_rep = evaluate_suite(
        picklable_items, _picklable_compiled_policy, max_turns=4, output_dir=tmp_path / "seq", max_workers=1
    )
    par_rep = evaluate_suite(
        picklable_items, _picklable_compiled_policy, max_turns=4, output_dir=tmp_path / "par", max_workers=2
    )
    assert par_rep["metrics"] == seq_rep["metrics"]
    assert par_rep["episodes"] == seq_rep["episodes"]
    assert [ep["task_id"] for ep in par_rep["episodes"]] == ["par_task_1", "par_task_2"]

    # Non-picklable lambda factories gracefully fall back to ThreadPoolExecutor and match sequential results.
    lambda_items = [
        (p1, lambda: build_compiled_world(t1)),
        (p2, lambda: build_compiled_world(t2)),
    ]
    thr_rep = evaluate_suite(
        lambda_items, _picklable_compiled_policy, max_turns=4, output_dir=tmp_path / "thr", max_workers=2
    )
    assert thr_rep["metrics"] == seq_rep["metrics"]
    assert thr_rep["episodes"] == seq_rep["episodes"]

    # Budget summary merging sums tokens and USD cost accurately across workers.
    merged = _merge_budget_summaries(
        [
            {
                "calls": 2,
                "prompt_tokens": 100,
                "cached_tokens": 40,
                "completion_tokens": 50,
                "reasoning_tokens": 10,
                "estimated_cost_usd": 0.0012,
                "caps": {"max_cost_usd": 5.0},
                "by_stage": {
                    "POLICY": {
                        "calls": 2,
                        "prompt_tokens": 100,
                        "cached_tokens": 40,
                        "uncached_prompt_tokens": 60,
                        "completion_tokens": 50,
                        "reasoning_tokens": 10,
                        "total_tokens": 150,
                        "estimated_cost_usd": 0.0012,
                    }
                },
                "by_model": {
                    "m1": {
                        "calls": 2,
                        "prompt_tokens": 100,
                        "cached_tokens": 40,
                        "uncached_prompt_tokens": 60,
                        "completion_tokens": 50,
                        "reasoning_tokens": 10,
                        "total_tokens": 150,
                        "estimated_cost_usd": 0.0012,
                    }
                },
            },
            {
                "calls": 3,
                "prompt_tokens": 200,
                "cached_tokens": 60,
                "completion_tokens": 80,
                "reasoning_tokens": 20,
                "estimated_cost_usd": 0.0023,
                "caps": {"max_cost_usd": 5.0},
                "by_stage": {
                    "POLICY": {
                        "calls": 3,
                        "prompt_tokens": 200,
                        "cached_tokens": 60,
                        "uncached_prompt_tokens": 140,
                        "completion_tokens": 80,
                        "reasoning_tokens": 20,
                        "total_tokens": 280,
                        "estimated_cost_usd": 0.0023,
                    }
                },
                "by_model": {
                    "m1": {
                        "calls": 3,
                        "prompt_tokens": 200,
                        "cached_tokens": 60,
                        "uncached_prompt_tokens": 140,
                        "completion_tokens": 80,
                        "reasoning_tokens": 20,
                        "total_tokens": 280,
                        "estimated_cost_usd": 0.0023,
                    }
                },
            },
        ]
    )
    assert merged is not None
    assert merged["calls"] == 5
    assert merged["prompt_tokens"] == 300
    assert merged["completion_tokens"] == 130
    assert merged["total_tokens"] == 430
    assert abs(merged["estimated_cost_usd"] - 0.0035) < 1e-6


def test_fix2_readonly_prose_answer_tier2_soft_equivalence() -> None:
    assert "final_answer" in _SOFT_FIELD_QUESTIONS["soft_fields_semantically_equivalent"]["instructions"]
    w = _build_world()
    ro_spec = CompiledTaskSpec(
        task_id="ro_prose_1",
        world_id=w.world_id,
        scenario_id=w.world_id,
        archetype="W8_readonly_analytical_qa",
        category="normal",
        world_ir=w,
        task_plan_ir=TaskPlanIR(
            plan_id="p_ro",
            archetype="W8_readonly_analytical_qa",
            primary_apps=("transit",),
            steps=[PlanStepIR(step_id="s1", op="complete")],
        ),
        perturbation=PerturbationSpec(perturbation_id="pert_ro", category="normal"),
        prompt="Which open incident has the highest impact score and what is its score?",
        coarse_prompt=CoarsePromptSpec(
            task_id="ro_prose_1",
            world_id=w.world_id,
            archetype="W8_readonly_analytical_qa",
            goal_action="Find highest impact incident",
        ),
        verifier=VerifierSpec(expected_answer="North spike (impact score 12)", expect_zero_mutations=True),
    )

    # 1. Matching entity + exact number passes Tier-2 soft equivalence.
    captured_ok: list[dict[str, Any]] = []
    gate_ok = DecisionGate(api_key="test-key")
    gate_ok._post_decisions = lambda payload: (  # type: ignore[method-assign]
        captured_ok.append(payload)
        or {"answers": {"soft_fields_semantically_equivalent": {"noul": 0.96}}, "usage": {"input_tokens": 20}}
    )
    rt_ok = WorldRuntime(ro_spec)
    try:
        rt_ok.execute("apis.transit.list_passes()")
        rt_ok.execute(
            "apis.supervisor.complete_task(status='success', "
            "answer=\"The open incident with the highest impact score is 'North spike' with an impact score of 12.\")"
        )
        ev_ok = rt_ok.evaluate_environment(decision_gate=gate_ok)
        assert ev_ok.passed is True
        assert ev_ok.details[0]["kind"] == "answer"
        assert ev_ok.details[0]["semantic_match"] is True
        assert captured_ok[0]["state"]["mismatches"][0]["table"] == "final_answer"
        assert captured_ok[0]["state"]["mismatches"][0]["column"] == "final_answer"
        grade_ok = rt_ok.grade(decision_gate=gate_ok, env_eval=ev_ok)
        assert grade_ok.tgc == 1.0
        assert grade_ok.i_tgc == 1.0
    finally:
        rt_ok.close()

    # 2. Wrong number (11 vs 12) MUST STILL FAIL.
    gate_bad = DecisionGate(api_key="test-key")
    gate_bad._post_decisions = lambda payload: {  # type: ignore[method-assign]
        "answers": {"soft_fields_semantically_equivalent": {"noul": 0.04}},
        "usage": {"input_tokens": 20},
    }
    rt_bad = WorldRuntime(ro_spec)
    try:
        rt_bad.execute("apis.transit.list_passes()")
        rt_bad.execute(
            "apis.supervisor.complete_task(status='success', "
            "answer=\"The open incident with the highest impact score is 'North spike' with an impact score of 11.\")"
        )
        ev_bad = rt_bad.evaluate_environment(decision_gate=gate_bad)
        assert ev_bad.passed is False
        grade_bad = rt_bad.grade(decision_gate=gate_bad, env_eval=ev_bad)
        assert grade_bad.tgc == 0.0
        assert grade_bad.i_tgc == 0.0
    finally:
        rt_bad.close()


def test_fix3_human_label_secret_leak_guard_and_readable_prose_invariant() -> None:
    w = _build_world()
    before_snap = {"transit.passes": list(w.apps[0].tables[0].seed_rows)}
    assert _lookup_row_human_labels_for_pk("PASS-102", before_snap, w) == ["Harbor Ferry Flex"]

    class _StaticClient:
        def __init__(self, payload: dict[str, Any]) -> None:
            self.payload = payload

        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], None]:
            del messages, kwargs
            return self.payload, None

    # Turn 1 withholds PK 'PASS-102' but leaks human label 'Harbor Ferry Flex' -> MUST be rejected.
    leaked_spec, leaked_errs = generate_coherent_task(
        _StaticClient(
            {
                "turn1_prompt": "Please update the note on my Harbor Ferry Flex pass to Summer Commute.",
                "is_readonly": False,
                "user_facts": [
                    {
                        "question_topic": "which pass",
                        "answer": "It is PASS-102.",
                        "secret_value": "PASS-102",
                        "match_keywords": ["pass", "which"],
                    }
                ],
                "confirmation_rule": None,
                "confirmation_trigger": None,
                "oracle_python": (
                    "apis.transit.update_pass(pass_id='PASS-102', note='Summer Commute')\n"
                    "apis.supervisor.complete_task(status='success')\n"
                ),
            }
        ),  # type: ignore[arg-type]
        w,
        target_type="missing_user_detail",
        max_retries=0,
    )
    assert leaked_spec is None
    assert any("human label 'Harbor Ferry Flex'" in e for e in leaked_errs)

    # Clean Turn 1 that withholds both PK and human label passes and records both in forbidden_leak_tokens.
    clean_spec, clean_errs = generate_coherent_task(
        _StaticClient(
            {
                "turn1_prompt": "Please update the note on my transit pass to Summer Commute.",
                "is_readonly": False,
                "user_facts": [
                    {
                        "question_topic": "which pass",
                        "answer": "It is PASS-102 (Harbor Ferry Flex).",
                        "secret_value": "PASS-102",
                        "alternative_values": ["PASS-101"],
                        "match_keywords": ["pass", "which"],
                    }
                ],
                "confirmation_rule": None,
                "confirmation_trigger": None,
                "oracle_python": (
                    "apis.transit.update_pass(pass_id='PASS-102', note='Summer Commute')\n"
                    "apis.supervisor.complete_task(status='success')\n"
                ),
            }
        ),  # type: ignore[arg-type]
        w,
        target_type="missing_user_detail",
        max_retries=0,
    )
    assert clean_errs == [] and clean_spec is not None
    assert "PASS-102" in clean_spec.forbidden_leak_tokens
    assert "Harbor Ferry Flex" in clean_spec.forbidden_leak_tokens

    # Readable prose-column invariant: table with prose_columns=('body',) and no read endpoint fails validation.
    owner = OwnerProfileIR(name="Maya Lin", email="maya@example.org", handle="mlin", role="user", timezone="UTC")
    unreadable_app = AppIR(
        name="notes_app",
        description="Personal notes",
        requires_login=False,
        tables=[
            TableIR(
                name="memos",
                primary_key="memo_id",
                columns=[
                    ColumnIR(name="memo_id", col_type="str", nullable=False),
                    ColumnIR(name="title", col_type="str", nullable=False),
                    ColumnIR(name="body", col_type="str", nullable=False),
                ],
                prose_columns=("body",),
                prose_target_column="body",
                seed_rows=[
                    {"memo_id": "M-1", "title": "Errands", "body": "Pick up groceries."},
                    {"memo_id": "M-2", "title": "Trips", "body": "Book train tickets."},
                ],
            )
        ],
        endpoints=[
            EndpointIR(
                name="update_memo", kind="update", table="memos", required_fields=["memo_id"], writable_fields=["body"]
            ),
        ],
    )
    bad_world = WorldIR(
        world_id="unreadable_prose_w",
        domain="personal_memos",
        world_now="2025-06-10T10:00:00+00:00",
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        owner_profile=owner,
        apps=[unreadable_app],
    )
    rep_bad = validate_world_ir(bad_world, min_apps=1, run_runtime_smoke=False)
    assert any(iss.code == "PROSE_COLUMN_NOT_READABLE" for iss in rep_bad.issues)

    readable_app = unreadable_app.model_copy(
        update={
            "endpoints": [
                *unreadable_app.endpoints,
                EndpointIR(name="list_memos", kind="list_paginated", table="memos"),
            ]
        }
    )
    good_world = bad_world.model_copy(update={"apps": [readable_app]})
    rep_good = validate_world_ir(good_world, min_apps=1, run_runtime_smoke=False)
    assert not any(iss.code == "PROSE_COLUMN_NOT_READABLE" for iss in rep_good.issues)


def test_v83_retry_backoff_reasoning_effort_and_gpt55_config(tmp_path: Path) -> None:
    # 1. HTTP 429 Retry-After parsing & exponential backoff + jitter bounds
    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 4, "completion_tokens": 2}}
            ).encode()

    sleeps: list[float] = []
    attempts = {"n": 0}

    def _fake_urlopen_retry(req: Any, timeout: float = 30.0) -> _FakeResp:
        del req, timeout
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(
                "http://127.0.0.1:9/v1/chat/completions",
                429,
                "Too Many Requests",
                {"Retry-After": "3.5"},
                io.BytesIO(b"rate limit"),
            )  # type: ignore[arg-type]
        if attempts["n"] == 2:
            raise urllib.error.HTTPError(
                "http://127.0.0.1:9/v1/chat/completions",
                429,
                "Too Many Requests",
                {"Retry-After": "120"},
                io.BytesIO(b"rate limit"),
            )  # type: ignore[arg-type]
        if attempts["n"] == 3:
            raise urllib.error.HTTPError(
                "http://127.0.0.1:9/v1/chat/completions", 503, "Unavailable", {}, io.BytesIO(b"busy")
            )  # type: ignore[arg-type]
        if attempts["n"] == 4:
            raise urllib.error.URLError("transient reset")
        return _FakeResp()

    client = ChatClient(base_url="http://127.0.0.1:9/v1", model="dummy", api_key="k", max_retries=5)
    with (
        patch("urllib.request.urlopen", side_effect=_fake_urlopen_retry),
        patch("time.sleep", side_effect=sleeps.append),
    ):
        res = client.complete([{"role": "user", "content": "hi"}])
    assert res.content == "ok"
    assert attempts["n"] == 5
    assert len(sleeps) == 4
    # Retry-After=3.5 -> [3.5, 4.0]
    assert 3.5 <= sleeps[0] <= 4.0
    # Retry-After=120 clamped to 30.0 -> [30.0, 30.5]
    assert 30.0 <= sleeps[1] <= 30.5
    # attempt=2 exponential: min(1.5 * 4 + [0,1], 20.0) -> [6.0, 7.0]
    assert 6.0 <= sleeps[2] <= 7.0
    # attempt=3 URLError exponential: min(1.5 * 8 + [0,1], 20.0) -> [12.0, 13.0]
    assert 12.0 <= sleeps[3] <= 13.0

    # 2. ChatClient(..., reasoning_effort="medium") omits temperature & chat_template_kwargs, sets reasoning_effort="medium"
    captured_payloads: list[dict[str, Any]] = []

    def _capture_urlopen(req: Any, timeout: float = 30.0) -> _FakeResp:
        del timeout
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    re_client = ChatClient(
        role="policy",
        provider="openai",
        model="gpt-5.5",
        api_key="test-key",
        reasoning_effort="medium",
    )
    assert re_client.reasoning_effort == "medium"
    assert re_client.request_extra.get("reasoning_effort") == "medium"
    assert "chat_template_kwargs" not in re_client.request_extra

    with patch("urllib.request.urlopen", side_effect=_capture_urlopen):
        re_client.complete([{"role": "user", "content": "hello"}], temperature=0.7)
    assert len(captured_payloads) == 1
    sent = captured_payloads[0]
    assert sent["reasoning_effort"] == "medium"
    assert "temperature" not in sent
    assert "chat_template_kwargs" not in sent
    assert "max_completion_tokens" in sent

    # Also verify non-_use_max_completion_tokens model with reasoning_effort strips temperature up front
    re_generic = ChatClient(
        base_url="http://127.0.0.1:9/v1", model="custom-reasoning", api_key="k", reasoning_effort="high"
    )
    with patch("urllib.request.urlopen", side_effect=_capture_urlopen):
        re_generic.complete([{"role": "user", "content": "hello"}], temperature=0.3)
    sent_generic = captured_payloads[1]
    assert sent_generic["reasoning_effort"] == "high"
    assert "temperature" not in sent_generic
    assert "chat_template_kwargs" not in sent_generic

    # 3. scripts/run_eval.py parses --policy-reasoning-effort and threads it into sequential + parallel worker config
    parsed = run_eval.parse_args(
        ["--policy-provider", "openai", "--policy-model", "gpt-5.5", "--policy-reasoning-effort", "medium"]
    )
    assert parsed.policy_reasoning_effort == "medium"
    assert run_eval.parse_args([]).policy_reasoning_effort is None

    policy_cfg = resolve_provider_config("policy", provider="openai", model="gpt-5.5", api_key="test-key")
    with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
        seq_policy = run_eval._build_policy_client(parsed, policy_cfg, budget=None)
    assert seq_policy.reasoning_effort == "medium"
    assert seq_policy.request_extra.get("reasoning_effort") == "medium"

    w = _build_world()
    t1 = CompiledTaskSpec(
        task_id="re_worker_1",
        world_id=w.world_id,
        scenario_id=w.world_id,
        archetype="W1_multi_hop_join_mutate",
        category="normal",
        world_ir=w,
        task_plan_ir=TaskPlanIR(
            plan_id="p1",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=("transit",),
            steps=[PlanStepIR(step_id="s1", op="complete")],
        ),
        perturbation=PerturbationSpec(perturbation_id="pert1", category="normal"),
        prompt="Update PASS-101 note to Done.",
        coarse_prompt=CoarsePromptSpec(
            task_id="re_worker_1", world_id=w.world_id, archetype="W1_multi_hop_join_mutate", goal_action="Update"
        ),
        verifier=VerifierSpec(expected_db_diff={"transit.passes": {"PASS-101": {"note": "Done"}}}),
    )
    p1 = compiled_spec_to_perturbed_task_spec(t1)
    worker_payload = run_eval._EvalWorkerPayload(
        index=0,
        suite="compiled",
        spec=p1,
        compiled_task_json=t1.model_dump_json(),
        data_root=None,
        experiment_name="exp_re",
        max_turns=1,
        output_dir=str(tmp_path),
        policy_provider="openai",
        policy_base_url="https://api.openai.com/v1",
        policy_model="gpt-5.5",
        policy_keyless=True,
        policy_enable_thinking=None,
        user_provider=None,
        user_base_url=None,
        user_model=None,
        user_keyless=True,
        user_enable_thinking=None,
        decision_gate_turns=False,
        provider_config=None,
        secrets_dir=None,
        budget_cap_usd=None,
        policy_reasoning_effort="medium",
    )
    worker_captured: list[dict[str, Any]] = []

    class _WorkerFakeResp:
        def __enter__(self) -> _WorkerFakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            code = "```python\napis.transit.update_pass(pass_id='PASS-101', note='Done')\napis.supervisor.complete_task(status='success')\n```"
            return json.dumps(
                {"choices": [{"message": {"content": code}}], "usage": {"prompt_tokens": 5, "completion_tokens": 5}}
            ).encode()

    def _worker_urlopen(req: Any, timeout: float = 30.0) -> _WorkerFakeResp:
        del timeout
        worker_captured.append(json.loads(req.data.decode("utf-8")))
        return _WorkerFakeResp()

    with patch("urllib.request.urlopen", side_effect=_worker_urlopen):
        w_res = run_eval._run_eval_worker(0, worker_payload)
    assert w_res["score"].tgc == 1.0
    assert worker_captured and worker_captured[0]["reasoning_effort"] == "medium"
    assert "temperature" not in worker_captured[0]

    # 4. providers.yaml: gpt-5.5 pricing, cached_input rates, and bumped role_defaults max_retries
    assert policy_cfg.max_retries == 5
    assert policy_cfg.pricing.input_usd_per_1m == 5.00
    assert policy_cfg.pricing.cached_input_usd_per_1m == 0.50
    assert policy_cfg.pricing.output_usd_per_1m == 30.00
    assert policy_cfg.request_extra.get("_use_max_completion_tokens") is True

    cfg_54_mini = resolve_provider_config("blind_teacher", provider="openai", model="gpt-5.4-mini", api_key="test-key")
    assert cfg_54_mini.max_retries == 5
    assert cfg_54_mini.pricing.cached_input_usd_per_1m == 0.025

    cfg_54 = resolve_provider_config("user_sim", provider="openai", model="gpt-5.4", api_key="test-key")
    assert cfg_54.max_retries == 4
    assert cfg_54.pricing.cached_input_usd_per_1m == 0.25

    cfg_tc = resolve_provider_config("task_codegen", provider="openai", model="gpt-5.5", api_key="test-key")
    assert cfg_tc.max_retries == 4
