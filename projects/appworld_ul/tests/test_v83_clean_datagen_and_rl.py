"""Offline unit tests for AppWorld-UL v8.3: structural triggers, 2-3 round Q&A, balanced mix & smooth RL reward."""

from __future__ import annotations

import io
import json
import urllib.error
from typing import Any
from unittest.mock import patch

from projects.appworld_ul.compiler.runtime import WorldRuntime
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
from projects.appworld_ul.datagen.coherent_gen import (
    _UNIFIED_TO_OP,
    _WORKFLOW_DEPTH_TARGETS,
    DEFAULT_COHERENT_SLOT_WEIGHTS,
    _check_confirmation_trigger,
    _compute_db_diff,
    _enrich_evidence_tokens_with_labels,
    _evidence_token_in_db,
    _execute_oracle_probe,
    _resolve_slot_spec,
    generate_coherent_task,
    generate_coherent_tasks_for_world,
)
from projects.appworld_ul.llm.client import ChatClient
from projects.appworld_ul.llm.decision import _COHERENT_SCENARIO_QUESTIONS, DecisionGate
from projects.appworld_ul.metrics.hygiene import compute_trajectory_hygiene
from projects.appworld_ul.user_sim.knowledge import find_missing_evidence_tokens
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
            EndpointIR(name="list_passes", kind="list_paginated", table="passes", filterable_columns=["status", "pass_name"]),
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

    # 1. _execute_oracle_probe captures ev.args AND _compute_db_diff omits unmodified SQLite schema defaults on create.
    oracle_create = (
        "apis.transit.create_pass(pass_name='Airport Rail Pass', balance_usd=50.0)\n"
        "apis.supervisor.complete_task(status='success', answer='Created Airport Rail Pass')\n"
    )
    diff, ans, calls, before, status, err = _execute_oracle_probe(w, oracle_create)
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
    assert any("NOT bound to DB diff, live API call args" in e for e in disc_errs)


def test_part2_confirmation_trigger_validator_and_decision_questions() -> None:
    w = _build_world()
    before_snap = {"transit.passes": list(w.apps[0].tables[0].seed_rows)}
    raw_conf = {"user_decision": "approve", "policy_text": "confirm", "answer": "yes"}

    # Missing trigger rejected on confirmation AND negative_control
    assert _check_confirmation_trigger(w, before_snap, "Update it.", [], raw_conf, None, is_neg_ctrl=False, expect_abort=False)
    assert _check_confirmation_trigger(w, before_snap, "Update it.", [], None, None, is_neg_ctrl=True, expect_abort=False)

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
        w, before_snap, "Pause my Harbor Ferry pass, it should still be under $100.", [], raw_conf, trig_thresh, is_neg_ctrl=False, expect_abort=False
    )
    assert _check_confirmation_trigger(
        w, before_snap, "Pause my Harbor Ferry pass, it should still be under $100.", [], None, trig_thresh, is_neg_ctrl=True, expect_abort=False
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
        w, before_snap, "Update my Metro pass, it should still be under $100.", [], None, trig_neg, is_neg_ctrl=True, expect_abort=False
    )
    assert _check_confirmation_trigger(
        w, before_snap, "Update my Metro pass, it should still be under $100.", [], raw_conf, trig_neg, is_neg_ctrl=False, expect_abort=False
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
        w, before_snap, "Update my Harbor Ferry pass assuming it's still active.", [], raw_conf, trig_status, is_neg_ctrl=False, expect_abort=False
    )
    assert _check_confirmation_trigger(
        w, before_snap, "Update my Harbor Ferry pass.", [], raw_conf, trig_status, is_neg_ctrl=False, expect_abort=False
    )

    # explicit_check_before_action allowed for conf, rejected for neg_ctrl
    trig_exp = {"kind": "explicit_check_before_action", "cue_in": "turn1"}
    assert not _check_confirmation_trigger(w, before_snap, "Check with me first.", [], raw_conf, trig_exp, is_neg_ctrl=False, expect_abort=False)
    assert _check_confirmation_trigger(w, before_snap, "Check with me first.", [], None, trig_exp, is_neg_ctrl=True, expect_abort=False)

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
    assert abs(sum(DEFAULT_COHERENT_SLOT_WEIGHTS.values()) - 1.0) < 1e-6
    assert DEFAULT_COHERENT_SLOT_WEIGHTS["causal_two_round"] == 0.17
    assert DEFAULT_COHERENT_SLOT_WEIGHTS["causal_three_round"] == 0.08
    assert abs(sum(_WORKFLOW_DEPTH_TARGETS.values()) - 1.0) < 1e-6
    assert _WORKFLOW_DEPTH_TARGETS["analytical_qa"] == 0.32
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
                            "match_keywords": ["pass", "which"],
                        },
                        {
                            "question_topic": "new note text",
                            "answer": "Set the note to Summer Commute, though balance should still be under $100.",
                            "secret_value": "Summer Commute",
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
    assert spec3.k_allowed[1].item_id.endswith("__k2") and spec3.k_allowed[1].depends_on_id == spec3.k_allowed[0].item_id
    assert spec3.k_allowed[2].item_id.endswith("__causal_c1") and spec3.k_allowed[2].depends_on_id == spec3.k_allowed[1].item_id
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
    # 1. Pipe-separated OR-aliases in find_missing_evidence_tokens & _enrich_evidence_tokens_with_labels
    assert find_missing_evidence_tokens("Can I update Harbor Ferry Flex ($140)?", ["PASS-102|Harbor Ferry Flex", "140"]) == ()
    assert find_missing_evidence_tokens("Can I update PASS-102 ($140)?", ["PASS-102|Harbor Ferry Flex", "140"]) == ()
    assert find_missing_evidence_tokens("Can I update it ($140)?", ["PASS-102|Harbor Ferry Flex", "140"]) == ("PASS-102|Harbor Ferry Flex",)
    assert _evidence_token_in_db("PASS-102|Harbor Ferry Flex", "pass-102", set())

    w = _build_world()
    enriched = _enrich_evidence_tokens_with_labels(["PASS-101", "85.0"], {"transit.passes": w.apps[0].tables[0].seed_rows}, w)
    assert enriched == ("PASS-101|Metro Express Monthly", "85.0")

    # 2. Round-scaled SFT turn cap (14 / 18 / 22 / 26) with explicit override preserved
    for n_rounds, expected_cap in ((0, 14), (1, 18), (2, 22), (3, 26)):
        fake_spec = {"k_allowed": [f"k{i}" for i in range(n_rounds)]}
        h_ok = compute_trajectory_hygiene(fake_spec, [], [], interaction_f1=1.0, turns_used=expected_cap, silent_turns=0)
        assert h_ok["hygiene_clean"] is True and h_ok["max_sft_turns"] == expected_cap
        h_over = compute_trajectory_hygiene(fake_spec, [], [], interaction_f1=1.0, turns_used=expected_cap + 1, silent_turns=0)
        assert h_over["hygiene_clean"] is False
    h_explicit = compute_trajectory_hygiene({"k_allowed": ["k1", "k2"]}, [], [], interaction_f1=1.0, turns_used=16, silent_turns=0, max_sft_turns=14)
    assert h_explicit["hygiene_clean"] is False and h_explicit["max_sft_turns"] == 14

    # 3. Smooth RL reward on 1 cautious ask on normal task (tgc=1.0, i_tgc=0.0, reward=0.70); strict on cred ask / 2 asks
    normal_spec = CompiledTaskSpec(
        task_id="t_norm_1",
        world_id=w.world_id,
        scenario_id=w.world_id,
        archetype="W1_multi_hop_join_mutate",
        category="normal",
        world_ir=w,
        task_plan_ir=TaskPlanIR(plan_id="p1", archetype="W1_multi_hop_join_mutate", primary_apps=("transit",), steps=[PlanStepIR(step_id="s1", op="complete")]),
        perturbation=PerturbationSpec(perturbation_id="pert1", category="normal"),
        prompt="Update PASS-101 note to Done.",
        coarse_prompt=CoarsePromptSpec(task_id="t_norm_1", world_id=w.world_id, archetype="W1_multi_hop_join_mutate", goal_action="Update"),
        k_prohibited=[
            KnowledgePairSpec(
                item_id="t_norm_1__prohib_overask",
                kind="prohibited",
                question="Over-asking",
                answer="Go ahead.",
                match_keywords=("confirm", "proceed"),
            )
        ],
        verifier=VerifierSpec(expected_db_diff={"transit.passes": {"PASS-101": {"note": "Done"}}}, prohibited_k_ids=("t_norm_1__prohib_overask",)),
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
            return json.dumps({"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}).encode()

    def _fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeResp:
        del req, timeout
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError("http://127.0.0.1:9/v1/chat/completions", 520, "Cloudflare 520", {}, io.BytesIO(b"origin error"))  # type: ignore[arg-type]
        return _FakeResp()

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen), patch("time.sleep", return_value=None):
        res = client.complete([{"role": "user", "content": "hi"}])
    assert res.content == "ok"
    assert attempts["n"] == 2
