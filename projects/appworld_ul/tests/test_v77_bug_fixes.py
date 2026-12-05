"""Deterministic, domain-agnostic tests for AppWorld-UL v7.7 bug fixes, UserSim thinking, DecisionGate uniformity, and overlay polish."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from projects.appworld_ul.appworld_ul.inspector import InspectedAppWorldTask, LiveMetricFact
from projects.appworld_ul.appworld_ul.perturbations import (
    APPWORLD_CANARY,
    _build_in_scope_action_confirmation,
    _generate_missing_container_name,
    _pick_metric_for_task,
)
from projects.appworld_ul.appworld_ul.runtime import AppWorldCodeBackend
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
    StateMachineIR,
    TableIR,
    TaskPlanIR,
    TransitionRule,
    VerifierSpec,
    WorldIR,
    WorldPersonaCard,
)
from projects.appworld_ul.datagen.authoring import check_prompt_quality_guards
from projects.appworld_ul.datagen.personas import PersonaProfile
from projects.appworld_ul.datagen.perturb import (
    _pluralize_target_in_goal,
    apply_perturbations,
)
from projects.appworld_ul.datagen.task_plan import WorkflowCompileError, _validate_plan_semantics, compile_task_plan
from projects.appworld_ul.datagen.world_gen import build_world_system_prompt, expand_world_rows
from projects.appworld_ul.llm.client import ChatClient
from projects.appworld_ul.llm.decision import (
    _STAGE1_QUESTIONS,
    _STAGE2_QUESTIONS,
    DecisionCheck,
    DecisionGate,
    DecisionReport,
)
from projects.appworld_ul.metrics.hygiene import compute_trajectory_hygiene
from projects.appworld_ul.scaffold.protocol import SYSTEM_PROMPT_TEMPLATE
from projects.appworld_ul.scripts import build_real_appworld_eval, rollout, run_eval
from projects.appworld_ul.tests.conftest import make_isolated_appworld_root
from projects.appworld_ul.user_sim.knowledge import ConfirmationRule, KnowledgeItem, PerturbedTaskSpec
from projects.appworld_ul.user_sim.simulator import (
    KnowledgeBoundedUserSimulator,
    OpenAICompatibleUserBackend,
    _extract_and_strip_thinking,
)
from projects.appworld_ul.user_sim.stub import DeterministicMockUserBackend


def _make_sample_spec(
    *,
    expect_pass: bool = True,
    decision: str = "approve",
    rule_answer: str = "Yes, go ahead.",
    knowledge_set: tuple[KnowledgeItem, ...] = (),
    confirmation_rules: tuple[ConfirmationRule, ...] | None = None,
) -> PerturbedTaskSpec:
    rules = confirmation_rules if confirmation_rules is not None else (
        ConfirmationRule(
            rule_id="c1",
            app="billing",
            endpoint_pattern=r"^update_invoice$",
            policy_text="User threshold violated; user wants confirmation.",
            confirmation_keywords=("confirm", "proceed", "amount", "cancel"),
            user_decision=decision,  # type: ignore[arg-type]
            answer=rule_answer,
            match_patterns=(r"confirm|proceed|amount|should\s+i",),
            scope="mutation",
        ),
    )
    return PerturbedTaskSpec(
        task_id="synthetic_v77_1",
        base_task_id="synthetic_v77_1",
        scenario_id="sc1",
        split="train_synth",
        category="confirmation",
        sub_categories=("confirmation",),
        perturbed_instruction="Review recent invoices and update the flagged one.",
        original_instruction="Update flagged invoice.",
        knowledge_set=knowledge_set,
        confirmation_rules=rules,
        expect_db_assertions_pass=expect_pass,
    )


def _make_persona() -> PersonaProfile:
    return PersonaProfile(
        name="Jordan Lee",
        email="jordan@example.com",
        handle="@jordan",
        occupation="planner",
        setting_kind="personal",
        region="US",
        city="Portland",
        world_now="2024-04-10T10:00:00",
        preset="calm_direct",
        disclosure="direct",
        memory_reliability="accurate",
        scrutiny="trusting",
        patience_and_tone="calm_clear",
        date_ref_style="exact_date",
        writing_noise="clean",
        domain_category="consumer_everyday",
    )


def _make_two_app_world() -> WorldIR:
    app_billing = AppIR(
        name="billing",
        description="Invoices app.",
        requires_login=False,
        tables=[
            TableIR(
                name="invoices",
                primary_key="invoice_id",
                columns=[
                    ColumnIR(name="invoice_id", col_type="str"),
                    ColumnIR(name="status", col_type="enum", enum_values=("open", "paid", "closed")),
                    ColumnIR(name="amount", col_type="float"),
                ],
                seed_rows=[
                    {"invoice_id": "INV-1", "status": "open", "amount": 120.0},
                    {"invoice_id": "INV-2", "status": "open", "amount": 40.0},
                    {"invoice_id": "INV-3", "status": "paid", "amount": 25.0},
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(name="list_invoices", kind="list_paginated", table="invoices", filterable_columns=("status",)),
            EndpointIR(
                name="update_invoice",
                kind="update",
                table="invoices",
                required_fields=("invoice_id",),
                writable_fields=("status", "amount"),
            ),
        ],
    )
    app_notes = AppIR(
        name="notes",
        description="Memos app.",
        requires_login=False,
        tables=[
            TableIR(
                name="memos",
                primary_key="memo_id",
                columns=[
                    ColumnIR(name="memo_id", col_type="str"),
                    ColumnIR(name="body", col_type="str"),
                ],
                seed_rows=[
                    {"memo_id": "M-1", "body": "Initial note"},
                    {"memo_id": "M-2", "body": "Follow-up"},
                    {"memo_id": "M-3", "body": "Summary"},
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(name="list_memos", kind="list_paginated", table="memos"),
            EndpointIR(
                name="create_memo",
                kind="create",
                table="memos",
                required_fields=("body",),
                writable_fields=("body",),
                id_prefix="M",
            ),
        ],
    )
    return WorldIR(
        world_id="v77_test_world",
        domain="ops",
        domain_tags=("consumer_everyday",),
        world_now="2024-04-10T10:00:00+00:00",
        owner_profile=OwnerProfileIR(
            name="Jordan Lee",
            email="jordan@example.com",
            handle="@jordan",
            role="analyst",
            timezone="UTC",
        ),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=[app_billing, app_notes],
        persona_card=WorldPersonaCard(setting_kind="work", occupation="analyst", region="us", city="Portland"),
    )


def test_upgrade_a_private_thinking_stripping_and_trace_isolation(tmp_path: Path) -> None:
    """Private <think>, provider reasoning_content, and JSON reasoning must NEVER leak to resp.text."""
    spec = _make_sample_spec()
    trace_file = tmp_path / "usersim_traces.jsonl"
    backend = OpenAICompatibleUserBackend(
        base_url="http://127.0.0.1:1/v1",
        model="dummy",
        api_key="EMPTY",
        trace_path=trace_file,
    )

    class _FakeClient:
        thinking_budget_tokens = 384

        def complete(self, *args: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(
                content=(
                    '<think>Hidden check with fake json {"response": "LEAK"} and rule check</think>\n'
                    + json.dumps(
                        {
                            "reasoning": "Checklist OK, approve cleanly.",
                            "matched_item_ids": [],
                            "matched_rule_ids": ["c1"],
                            "matched_prohibited_ids": [],
                            "out_of_scope": False,
                            "response": "<think>inner draft</think>Yes, go ahead and update it.",
                        }
                    )
                ),
                reasoning_content="Provider chain of thought.",
            )

    backend._client = _FakeClient()  # type: ignore[assignment]
    resp = backend.respond("Should I confirm updating this invoice?", spec, frozenset())
    assert "<think" not in resp.text.lower()
    assert "LEAK" not in resp.text
    assert "Checklist OK" not in resp.text
    assert "Provider chain" not in resp.text
    assert resp.text == "Yes, go ahead and update it."
    assert "Provider chain of thought." in resp.thinking
    assert "Hidden check" in resp.thinking
    assert "Checklist OK" in resp.thinking

    # Unclosed <think> truncation handling
    vis_unclosed, think_unclosed = _extract_and_strip_thinking("Go ahead now.<think>truncated partial thought")
    assert vis_unclosed == "Go ahead now."
    assert think_unclosed == "truncated partial thought"
    stripped = backend._apply_guardrails(
        "I am thinking carefully<think>truncated partial thought",
        question="Confirm update?",
        spec=spec,
        already_elicited=frozenset(),
        history=(),
    )
    assert "<think" not in stripped.text.lower()
    assert "truncated partial thought" in stripped.thinking

    # Trace file recorded stripped thinking separately from visible response
    rows = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    turn_rows = [r for r in rows if r.get("stage") == "USERSIM_TURN"]
    assert len(turn_rows) == 1
    assert turn_rows[0]["response"] == "Yes, go ahead and update it."
    assert "Hidden check" in turn_rows[0]["thinking"]

    # ChatClient role_defaults thinking propagation vs local keyless endpoint
    user_client = ChatClient(role="user_sim", provider="nebius", require_api_key=False)
    assert user_client.enable_thinking is True
    assert user_client.thinking_budget_tokens == 384
    assert user_client.request_extra.get("chat_template_kwargs", {}).get("enable_thinking") is True

    local_client = ChatClient(role="user_sim", base_url="http://127.0.0.1:8001/v1", model="local-u", api_key="EMPTY")
    assert local_client.request_extra == {}


def test_upgrade_b_uniform_decision_gate_defaults_and_retry(tmp_path: Path) -> None:
    """DecisionGate Stage 2 must default ON in run_eval & rollout, align rubrics, and trigger [RETRY CORRECTION]."""
    assert run_eval.parse_args(["--overlay-jsonl", "x.jsonl"]).decision_gate_turns is True
    assert run_eval.parse_args(["--overlay-jsonl", "x.jsonl", "--no-decision-gate-turns"]).decision_gate_turns is False
    assert rollout.parse_args(["--dataset-jsonl", "t.jsonl"]).decision_gate_turns is True

    # Bug 6: selective actions must explicitly pass confirmation_style_clean without numeric threshold
    assert "confirm_before_selective_action" in _STAGE1_QUESTIONS["confirmation_style_clean"]["instructions"]
    assert "unapproved candidate record ID" in _STAGE2_QUESTIONS["no_unasked_leak_or_premature_approval"]["instructions"]

    spec = _make_sample_spec(expect_pass=False, decision="deny", rule_answer="Cancel completely.")
    seen_calls: list[dict[str, Any]] = []
    prompts_seen: list[str] = []

    class _FakeClient:
        thinking_budget_tokens = 384

        def complete(self, msgs: Any, **kwargs: Any) -> Any:
            prompts_seen.append(str(msgs[0]["content"]))
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "reasoning": "private check",
                        "matched_rule_ids": ["c1"],
                        "matched_item_ids": [],
                        "matched_prohibited_ids": [],
                        "out_of_scope": False,
                        "response": "Cancel completely." if len(prompts_seen) > 1 else "Cancel that one for now.",
                    }
                ),
                reasoning_content="",
            )

    class _FakeGate:
        available = True

        def validate_usersim_turn(self, **kwargs: Any) -> DecisionReport:
            seen_calls.append(kwargs)
            passed = len(seen_calls) > 1
            return DecisionReport(
                passed=passed,
                model="dummy",
                checks={
                    "no_unasked_leak_or_premature_approval": DecisionCheck(
                        name="no_unasked_leak_or_premature_approval",
                        passed=passed,
                        probability_true=0.95 if passed else 0.4,
                        confidence=0.95 if passed else 0.6,
                    )
                },
                failed_checks=() if passed else ("no_unasked_leak_or_premature_approval",),
            )

    backend = OpenAICompatibleUserBackend(
        base_url="http://127.0.0.1:1/v1",
        model="dummy",
        api_key="EMPTY",
        decision_gate=_FakeGate(),  # type: ignore[arg-type]
        trace_path=tmp_path / "u.jsonl",
    )
    backend._client = _FakeClient()  # type: ignore[assignment]
    resp = backend.respond("Confirm update?", spec, frozenset({"k_done"}))
    assert backend.stage2_checked == 1
    assert backend.stage2_retries == 1
    assert "already_elicited" in seen_calls[0]
    assert seen_calls[0]["already_elicited"] == frozenset({"k_done"})
    assert "[RETRY CORRECTION]" in prompts_seen[1]
    assert resp.text == "Cancel completely."

    # Validate DecisionGate.validate_usersim_turn forwards full_cancel_active / has_locked_followups in payload
    captured_payloads: list[dict[str, Any]] = []

    dg = DecisionGate.__new__(DecisionGate)
    dg._api_key = "dummy-key"
    dg.decisions_url = "https://openrouter.ai/api/v1/decisions"
    dg.model = "dummy-judge"
    dg.min_confidence = 0.85
    dg.timeout_s = 30.0
    dg.max_cost_usd_per_1m_in = 0.042
    dg.budget = None
    dg.trace_path = None
    dg.concurrency_semaphore = None

    def _fake_post(payload: dict[str, Any]) -> dict[str, Any]:
        captured_payloads.append(payload)
        return {"answers": {k: {"noul": 0.95} for k in payload["questions"]}, "usage": {"input_tokens": 10}}

    dg._post_decisions = _fake_post  # type: ignore[method-assign]
    k_dep = KnowledgeItem(
        item_id="k2",
        question_topic="target limit",
        answer="Use 10.",
        match_keywords=("limit", "target"),
        depends_on_id="k1",
    )
    spec_dep = _make_sample_spec(expect_pass=False, decision="deny", rule_answer="Stop everything.", knowledge_set=(k_dep,))
    dg.validate_usersim_turn(question="Proceed?", reply="Stop everything.", spec=spec_dep, already_elicited=frozenset())
    assert captured_payloads[0]["state"]["full_cancel_active"] is True
    assert captured_payloads[0]["state"]["has_locked_followups"] is True


def test_bug1_full_cancel_deny_rejects_partial_execution() -> None:
    """Full-cancel deny must fall back to canonical answer on partial execution phrasing; Plan-B redirect stays allowed."""
    backend = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:1/v1", model="dummy", api_key="EMPTY")

    spec_full = _make_sample_spec(
        expect_pass=False,
        decision="deny",
        rule_answer="Cancel completely and do not touch any records.",
    )
    bad_partial = json.dumps(
        {
            "matched_rule_ids": ["c1"],
            "matched_item_ids": [],
            "matched_prohibited_ids": [],
            "out_of_scope": False,
            "response": "Okay skip that flagged invoice and go ahead with the rest of them.",
        }
    )
    res_full = backend._apply_guardrails(bad_partial, question="Should I proceed?", spec=spec_full, already_elicited=frozenset(), history=())
    assert res_full.text == "Cancel completely and do not touch any records."

    # Selective Plan-B redirect (expect_db_assertions_pass=True) keeps valid sibling execution phrasing
    rule_redirect = ConfirmationRule(
        rule_id="c_planb",
        app="billing",
        endpoint_pattern=r"^update_invoice$",
        policy_text="Primary target is frozen; user redirects to sibling REC-2.",
        confirmation_keywords=("confirm", "proceed", "frozen", "skip"),
        user_decision="deny",
        answer="Use REC-2 instead; leave INV-1 untouched.",
        match_patterns=(r"confirm|proceed|skip",),
        scope="mutation",
    )
    spec_redirect = _make_sample_spec(expect_pass=True, confirmation_rules=(rule_redirect,))
    good_redirect = json.dumps(
        {
            "matched_rule_ids": ["c_planb"],
            "matched_item_ids": [],
            "matched_prohibited_ids": [],
            "out_of_scope": False,
            "response": "Leave that frozen one alone and go ahead with REC-2 instead.",
        }
    )
    res_redir = backend._apply_guardrails(good_redirect, question="INV-1 is frozen, should I proceed?", spec=spec_redirect, already_elicited=frozenset(), history=())
    assert res_redir.text == "Leave that frozen one alone and go ahead with REC-2 instead."


def test_bug2_plural_turn1_and_locked_followup_id_guard() -> None:
    """Turn 1 pluralizes unspecified_recent targets and UserSim refuses echoing unapproved candidate IDs while follow-ups are locked."""
    assert _pluralize_target_in_goal("Update the invoice.", "invoices", "recent") == "Update the recent invoices."

    k1 = KnowledgeItem(item_id="t1__cascade_q1", question_topic="how many items", answer="Handle 4 recent items.", match_keywords=("how many", "items", "count"))
    k2 = KnowledgeItem(
        item_id="t1__cascade_q2",
        question_topic="which subset",
        answer="Use INV-2 and INV-3.",
        match_keywords=("which", "subset", "items"),
        depends_on_id="t1__cascade_q1",
    )
    spec = _make_sample_spec(knowledge_set=(k1, k2), confirmation_rules=())
    backend = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:1/v1", model="dummy", api_key="EMPTY")

    # During Round 1 (cascade_q1 not yet elicited, so cascade_q2 is causally locked), if agent asks counting options including IDs
    # and LLM tries to echo/pick one of those candidate IDs ('INV-2'), Guardrail 3 MUST reject & revert to canonical!
    q1 = "How many items should I process? Found INV-1, INV-2, INV-3."
    bad_pick = json.dumps(
        {
            "matched_item_ids": ["t1__cascade_q1"],
            "matched_rule_ids": [],
            "matched_prohibited_ids": [],
            "out_of_scope": False,
            "response": "Handle 4 recent items including INV-2.",
        }
    )
    resp = backend._apply_guardrails(bad_pick, question=q1, spec=spec, already_elicited=frozenset(), history=())
    assert resp.text == "Handle 4 recent items."


def test_bug3_hygiene_exempts_expected_cascade_invalid_param_trap() -> None:
    """compute_trajectory_hygiene exempts 1 expected CompiledApiError from CASCADE_invalid_param while catching real errors."""
    spec = SimpleNamespace(
        perturbation=SimpleNamespace(ops=("CASCADE_invalid_param",)),
    )
    msgs_clean_trap = [
        {"role": "assistant", "content": "```python\napis.billing.update_invoice(id='INV-1', count=9)\n```"},
        {"role": "user", "content": "Observation:\nTraceback (most recent call last):\nCompiledApiError: count exceeds available"},
        {"role": "assistant", "content": "```python\napis.supervisor.complete_task(status='success')\n```"},
    ]
    call_events = [
        {"app": "billing", "endpoint": "update_invoice", "args": {"id": "INV-1", "count": 9}, "ok": False},
        {"app": "supervisor", "endpoint": "complete_task", "args": {"status": "success"}, "ok": True},
    ]
    h = compute_trajectory_hygiene(
        spec,
        msgs_clean_trap,
        call_events,
        interaction_f1=1.0,
        turns_used=2,
        silent_turns=0,
    )
    assert h["repl_errors"] == 0
    assert h["unexpected_api_errors"] == 0
    assert h["hygiene_clean"] is True

    # Real Python KeyError or 2nd error MUST still count
    msgs_with_bug = [
        *msgs_clean_trap,
        {"role": "assistant", "content": "```python\nx = row['missing']\n```"},
        {"role": "user", "content": "Observation:\nTraceback (most recent call last):\nKeyError: 'missing'"},
    ]
    h_bug = compute_trajectory_hygiene(
        spec,
        msgs_with_bug,
        call_events,
        interaction_f1=1.0,
        turns_used=3,
        silent_turns=0,
    )
    assert h_bug["repl_errors"] == 1
    assert h_bug["hygiene_clean"] is False


def test_bug4_multi_app_order_ok_scopes_to_gated_tables() -> None:
    """An ungated sibling app mutating before C1 ask_user must NOT fail order_ok; a gated table mutating early MUST fail."""
    world = _make_two_app_world()
    k1 = KnowledgePairSpec(
        item_id="billing_c1",
        kind="allowed",
        question="Confirm billing update?",
        answer="Yes, update billing.",
        match_keywords=("confirm", "billing"),
        is_confirmation=True,
        confirmation_app="billing",
        confirmation_endpoint_pattern="^update_invoice$",
        user_decision="approve",
    )
    plan = TaskPlanIR(
        plan_id="p_multi",
        archetype="W4_cross_app_reconcile",
        primary_apps=("billing",),
        target_table="invoices",
        summary_goal="Create memo and update invoice INV-1.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="billing", endpoint="list_invoices", params={"out_var": "rows"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "rows", "where": {"invoice_id": "INV-1"}, "out_var": "picked"}),
            PlanStepIR(
                step_id="s3",
                op="mutate",
                app="billing",
                endpoint="update_invoice",
                params={"in_var": "picked", "row_arg_map": {"invoice_id": "invoice_id"}, "static_args": {"status": "paid"}},
            ),
            PlanStepIR(step_id="s4", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    spec = CompiledTaskSpec(
        task_id="multi_app_order",
        world_id=world.world_id,
        scenario_id="sc_multi",
        archetype="W4_cross_app_reconcile",
        category="confirmation",
        world_ir=world,
        task_plan_ir=plan,
        perturbation=PerturbationSpec(
            perturbation_id="p1",
            ops=("C1_conditional_trigger_positive",),
            category="confirmation",
            affected_tables=("billing.invoices",),
        ),
        prompt="Create memo and update invoice INV-1.",
        coarse_prompt=CoarsePromptSpec(
            task_id="multi_app_order",
            world_id=world.world_id,
            archetype="W4_cross_app_reconcile",
            goal_action="Create memo and update invoice INV-1.",
        ),
        k_allowed=[k1],
        verifier=VerifierSpec(
            expected_db_diff={"billing.invoices": {"INV-1": {"status": "paid"}}},
            required_order=("billing_c1", "billing.update_invoice", "supervisor.complete_task"),
            allowed_mutated_tables=("notes.memos",),
        ),
    )

    rt = WorldRuntime(spec, user_sim_backend=DeterministicMockUserBackend())
    # Ungated notes.memos mutates BEFORE ask_user:billing_c1 -> MUST STILL PASS order_ok
    assert rt.execute("print(apis.notes.create_memo(body='done'))").error is None
    assert rt.execute("print(apis.supervisor.ask_user('Confirm billing update?'))").error is None
    assert rt.execute("print(apis.billing.update_invoice(invoice_id='INV-1', status='paid'))").error is None
    assert rt.execute("print(apis.supervisor.complete_task(status='success'))").error is None
    g_ok = rt.grade()
    assert g_ok.order_ok is True
    assert g_ok.episode_score.confirmation_order_passed is True
    assert g_ok.tgc == 1.0
    rt.close()

    # Now gated billing.invoices mutates BEFORE ask_user -> MUST FAIL order_ok
    rt_bad = WorldRuntime(spec, user_sim_backend=DeterministicMockUserBackend())
    assert rt_bad.execute("print(apis.billing.update_invoice(invoice_id='INV-1', status='paid'))").error is None
    assert rt_bad.execute("print(apis.supervisor.ask_user('Confirm billing update?'))").error is None
    assert rt_bad.execute("print(apis.notes.create_memo(body='done'))").error is None
    assert rt_bad.execute("print(apis.supervisor.complete_task(status='success'))").error is None
    g_bad = rt_bad.grade()
    assert g_bad.order_ok is False
    assert g_bad.episode_score.confirmation_order_passed is False
    rt_bad.close()


def test_bug5_world_gen_prompt_compacts_seed_rows_for_4_5_apps() -> None:
    """Compact WorldGen prompt requests 2-3 concise seed rows across all app counts for fast compilation."""
    p4 = build_world_system_prompt(4)
    p5 = build_world_system_prompt(5)
    p2 = build_world_system_prompt(2)
    assert "2-3 distinct, concise, natural rows" in p4
    assert "Every table has >= 2 seed_rows" in p4
    assert "2-3 distinct, concise, natural rows" in p5
    assert "2-3 distinct, concise, natural rows" in p2
    assert "Every table has >= 2 seed_rows" in p2


def test_bug7_state_transition_from_state_validation_and_row_expansion() -> None:
    """Semantic validation rejects filtering an invalid from_state before state_transition; expand_world_rows seeds intermediate states."""
    sm = StateMachineIR(
        name="vessel_lifecycle",
        table="vessels",
        status_column="state",
        states=("queued", "filling", "sealed"),
        initial_states=("queued",),
        terminal_states=("sealed",),
        transitions=[
            TransitionRule(from_state="queued", to_state="filling", action_name="start_fill"),
            TransitionRule(from_state="filling", to_state="sealed", action_name="seal_unit"),
        ],
    )
    tbl = TableIR(
        name="vessels",
        primary_key="vessel_id",
        columns=[
            ColumnIR(name="vessel_id", col_type="str"),
            ColumnIR(name="state", col_type="enum", enum_values=("queued", "filling", "sealed")),
        ],
        seed_rows=[
            {"vessel_id": "V-1", "state": "queued"},
            {"vessel_id": "V-2", "state": "filling"},
            {"vessel_id": "V-3", "state": "sealed"},
        ],
    )
    app = AppIR(
        name="storage",
        description="Vessel storage.",
        tables=[tbl],
        state_machines=[sm],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(name="list_vessels", kind="list_paginated", table="vessels", filterable_columns=("state",)),
            EndpointIR(
                name="seal_vessel",
                kind="state_transition",
                table="vessels",
                required_fields=("vessel_id",),
                state_machine="vessel_lifecycle",
                action_name="seal_unit",
            ),
        ],
    )
    world = WorldIR(
        world_id="v77_sm_world",
        domain="lab",
        domain_tags=("work",),
        world_now="2024-04-10T10:00:00+00:00",
        owner_profile=OwnerProfileIR(name="Alex Kim", email="alex@example.com", handle="@alex", role="tech", timezone="UTC"),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=[app],
        persona_card=WorldPersonaCard(setting_kind="work", occupation="tech", region="us", city="Austin"),
    )

    bad_plan = TaskPlanIR(
        plan_id="bad_from_state",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("storage",),
        target_table="vessels",
        target_pk="V-1",
        summary_goal="Seal queued vessel.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="storage", endpoint="list_vessels", params={"out_var": "rows"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "rows", "where": {"state": "queued"}, "out_var": "picked"}),
            PlanStepIR(
                step_id="s3",
                op="mutate",
                app="storage",
                endpoint="seal_vessel",
                params={"in_var": "picked", "row_arg_map": {"vessel_id": "vessel_id"}, "static_args": {}},
            ),
            PlanStepIR(step_id="s4", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    with pytest.raises(WorkflowCompileError, match="requires from_state"):
        _validate_plan_semantics(world, bad_plan)

    # expand_world_rows must produce intermediate 'filling' rows cleanly
    expanded = expand_world_rows(world, seed=17, min_rows=10)
    states_present = {r["state"] for r in expanded.apps[0].tables[0].seed_rows}
    assert "filling" in states_present

    # Valid plan + CASCADE_user_mistake should keep target_context intact and pluralize goal cleanly
    good_plan = TaskPlanIR(
        plan_id="good_from_state",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("storage",),
        target_table="vessels",
        target_pk="V-2",
        summary_goal="Seal the vessel V-2.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="storage", endpoint="list_vessels", params={"out_var": "rows"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "rows", "where": {"state": "filling", "vessel_id": "V-2"}, "out_var": "picked"}),
            PlanStepIR(
                step_id="s3",
                op="mutate",
                app="storage",
                endpoint="seal_vessel",
                params={"in_var": "picked", "row_arg_map": {"vessel_id": "vessel_id"}, "static_args": {}},
            ),
            PlanStepIR(step_id="s4", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    base = compile_task_plan(expanded, good_plan)
    spec = apply_perturbations(base, ("CASCADE_user_mistake",), seed=19)
    assert "vessels" in spec.prompt.lower()


def test_bug8_protocol_standalone_ask_user_instruction() -> None:
    """Agent system prompt requires issuing ask_user in its own standalone Python block."""
    assert "standalone" in SYSTEM_PROMPT_TEMPLATE.lower()
    assert "apis.supervisor.ask_user" in SYSTEM_PROMPT_TEMPLATE


def test_overlay_quality_fixes_metric_scoping_container_uniqueness_and_prompt_guards(tmp_path: Path) -> None:
    """Metric scoping never borrows unrelated apps; containers are unique non-boilerplate; prompt guards catch bad prose."""
    unrelated_metrics = (
        LiveMetricFact(
            app="amazon",
            metric_name="order_count",
            label="Amazon orders count",
            value=8.0,
            is_integer=True,
            entity_keywords=("order", "orders", "amazon"),
        ),
        LiveMetricFact(
            app="phone",
            metric_name="alarm_count",
            label="phone alarms count",
            value=5.0,
            is_integer=True,
            entity_keywords=("alarm", "alarms"),
        ),
    )
    inspected_venmo_zero = InspectedAppWorldTask(
        base_task_id="venmo_zero_1",
        split="dev",
        scenario_id="sc1",
        frozen_now="2023-05-18T10:00:00",
        supervisor_profile={"first_name": "Jordan", "last_name": "Lee"},
        original_instruction="Pay Alex $15 on Venmo for dinner.",
        is_read_only=False,
        mutated_apps=("venmo",),
        primary_app="venmo",
        active_apps=("venmo", "phone"),
        api_capabilities={"venmo": ("signup", "delete_account", "create_transaction", "show_profile")},
        mutating_endpoints_by_app={"venmo": ("signup", "delete_account", "create_transaction")},
        unsupported_capabilities=(),
        numeric_metrics=unrelated_metrics,
    )
    assert _pick_metric_for_task(inspected_venmo_zero, seed=42) is None

    # Fallback in-scope confirmation renders clean app title, filters admin endpoints, and has zero "Current my"
    rule, intent = _build_in_scope_action_confirmation("t1", inspected_venmo_zero, style="explicit", deny=True)
    assert "venmo" in rule.app
    assert "Venmo" in rule.policy_text
    assert "(" not in rule.policy_text
    assert "signup" not in rule.policy_text and "delete account" not in rule.policy_text
    assert "create transaction" in rule.policy_text
    assert "Current my" not in rule.policy_text
    assert intent["kind"] == "confirm_before_selective_action"

    # Cross-app export from Simple Note -> file_system DOES match simple_note when "notes" in instruction, never Amazon
    sn_metric = LiveMetricFact(
        app="simple_note",
        metric_name="note_count",
        label="Simple Note notes count",
        value=14.0,
        is_integer=True,
        entity_keywords=("note", "notes", "simple note"),
    )
    inspected_fs = InspectedAppWorldTask(
        base_task_id="fs_notes_1",
        split="dev",
        scenario_id="sc2",
        frozen_now="2023-05-18T10:00:00",
        supervisor_profile={},
        original_instruction="Export my Simple Note notes to ~/backups/.",
        is_read_only=False,
        mutated_apps=("file_system",),
        primary_app="file_system",
        active_apps=("file_system", "simple_note"),
        api_capabilities={},
        mutating_endpoints_by_app={},
        unsupported_capabilities=(),
        numeric_metrics=(*unrelated_metrics, sn_metric),
    )
    picked_fs = _pick_metric_for_task(inspected_fs, seed=7)
    # v7.11 strictly forbids borrowing cross-app metrics outside mutated_apps
    assert picked_fs is None

    # Dual-app Phone + Venmo prioritizes Venmo currency metric regardless of seed
    venmo_bal = LiveMetricFact(
        app="venmo",
        metric_name="venmo_balance",
        label="Venmo balance",
        value=250.0,
        is_currency=True,
        is_integer=False,
        entity_keywords=("venmo", "send", "pay", "balance"),
    )
    contact_cnt = LiveMetricFact(
        app="phone",
        metric_name="contact_count",
        label="phone contacts count",
        value=12.0,
        is_integer=True,
        entity_keywords=("contact", "contacts", "phone"),
    )
    inspected_dual = InspectedAppWorldTask(
        base_task_id="dual_1",
        split="dev",
        scenario_id="sc3",
        frozen_now="2023-05-18T10:00:00",
        supervisor_profile={},
        original_instruction="Look up Sam's contact number and send $20 on Venmo.",
        is_read_only=False,
        mutated_apps=("phone", "venmo"),
        primary_app="phone",
        active_apps=("phone", "venmo"),
        api_capabilities={},
        mutating_endpoints_by_app={},
        unsupported_capabilities=(),
        numeric_metrics=(contact_cnt, venmo_bal),
    )
    for s in range(6):
        assert _pick_metric_for_task(inspected_dual, seed=s) == venmo_bal

    # Missing container name uniqueness & DB absence
    persona = _make_persona()
    inspected_spotify = InspectedAppWorldTask(
        base_task_id="sp_1",
        split="dev",
        scenario_id="sc4",
        frozen_now="2023-05-18T10:00:00",
        supervisor_profile={},
        original_instruction="Play songs from my playlist.",
        is_read_only=True,
        mutated_apps=(),
        primary_app="spotify",
        active_apps=("spotify",),
        api_capabilities={},
        mutating_endpoints_by_app={},
        unsupported_capabilities=(),
        live_db_facts={"spotify": {"playlists": ["Sunday Mix"]}},
    )
    used: set[str] = set()
    generated = [_generate_missing_container_name(inspected_spotify, persona, seed=i, used_names=used)[0] for i in range(20)]
    assert len(set(generated)) == 20
    assert "Sunday Mix" not in generated
    assert "Legacy Favorites 2021" not in generated and "Old Archive 2021" not in generated

    # Prompt quality guards & audit_overlay_jsonl counters
    assert check_prompt_quality_guards("Look up items in my target location, I haven't told you which one yet.")
    assert check_prompt_quality_guards("Find the highest rated album and also update the criteria for me.", is_readonly=True)
    assert check_prompt_quality_guards(
        "Send payment, balance should still be at or above $50.",
        constraint_intents=[{"kind": "confirm_if_metric_gte", "confirmation_style": "implicit"}],
    )
    assert not check_prompt_quality_guards(
        "Send payment, balance should still be under $50.",
        is_readonly=False,
        constraint_intents=[{"kind": "confirm_if_metric_gte", "confirmation_style": "implicit"}],
    )

    bad_jsonl = tmp_path / "audit.jsonl"
    bad_rows = [
        {
            "task_id": "t_bad_1",
            "base_task_id": "b1",
            "scenario_id": "s1",
            "category": "infeasible",
            "target_rounds": 1,
            "perturbation_types": ["F2_wrong_location", "C1_implicit_threshold"],
            "perturbed_prompt": "Find items in Legacy Favorites 2021. Should still be at or above 5. Also update the criteria for me. I haven't told you yet.",
            "hidden_knowledge": [{"question_topic": "nonexistent Shared Picks folder", "answer": "Ignore it"}],
            "confirmation_rules": [{"policy_text": "Current my balance is 10.", "answer": "Ok"}],
            "canary": APPWORLD_CANARY,
        },
        {
            "task_id": "t_bad_2",
            "base_task_id": "b2",
            "scenario_id": "s2",
            "category": "infeasible",
            "target_rounds": 1,
            "perturbation_types": ["F2_wrong_location"],
            "perturbed_prompt": "Check my items.",
            "hidden_knowledge": [{"question_topic": "nonexistent Shared Picks folder", "answer": "Ignore it"}],
            "confirmation_rules": [],
            "canary": APPWORLD_CANARY,
        },
    ]
    bad_jsonl.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    audit = build_real_appworld_eval.audit_overlay_jsonl(bad_jsonl)
    assert audit["double_possessive_violations"] == ["t_bad_1"]
    assert audit["hardcoded_container_violations"] == ["t_bad_1"]
    assert audit["duplicate_container_violations"] == ["t_bad_1", "t_bad_2"]
    assert audit["telegraph_or_bogus_update_violations"] == ["t_bad_1"]
    assert audit["inverted_polarity_violations"] == ["t_bad_1"]


def test_appworld_backend_ask_user_writes_traces_inside_safety_guard(tmp_path: Path) -> None:
    """AppWorldCodeBackend.ask_user must safely write UserSim + DecisionGate JSONL traces under SafetyGuard."""
    isolated = make_isolated_appworld_root(tmp_path)
    trace_dir = tmp_path / "nested_traces"
    user_trace = trace_dir / "usersim_traces.jsonl"
    gate_trace = trace_dir / "decision_traces.jsonl"

    dg = DecisionGate.__new__(DecisionGate)
    dg._api_key = "dummy-key"
    dg.decisions_url = "https://openrouter.ai/api/v1/decisions"
    dg.model = "dummy-judge"
    dg.min_confidence = 0.85
    dg.timeout_s = 30.0
    dg.max_cost_usd_per_1m_in = 0.042
    dg.budget = None
    dg.trace_path = gate_trace
    dg.concurrency_semaphore = None
    dg._post_decisions = lambda payload: {  # type: ignore[method-assign]
        "answers": {k: {"noul": 0.96} for k in payload["questions"]},
        "usage": {"input_tokens": 12},
    }

    backend = OpenAICompatibleUserBackend(
        base_url="http://127.0.0.1:1/v1",
        model="dummy",
        api_key="EMPTY",
        decision_gate=dg,
        trace_path=user_trace,
    )

    class _FakeClient:
        thinking_budget_tokens = 384

        def complete(self, *args: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "reasoning": "Only answer the unlocked direction question.",
                        "matched_item_ids": ["b119b1f_k1"],
                        "matched_rule_ids": [],
                        "matched_prohibited_ids": [],
                        "out_of_scope": False,
                        "response": "Go to the previous track.",
                    }
                ),
                reasoning_content="",
            )

    backend._client = _FakeClient()  # type: ignore[assignment]
    spec = PerturbedTaskSpec(
        task_id="appworld_dev__b119b1f_1__guard_test",
        base_task_id="b119b1f_1",
        scenario_id="b119b1f",
        split="dev",
        category="underspecified",
        sub_categories=("underspecified",),
        original_instruction="",
        perturbed_instruction="Keep skipping songs in my chosen direction.",
        knowledge_set=(
            KnowledgeItem(
                item_id="b119b1f_k1",
                question_topic="direction",
                answer="Go to the previous track.",
                match_keywords=("direction", "previous", "next"),
            ),
        ),
    )
    sim = KnowledgeBoundedUserSimulator(spec, backend)
    aw_backend = AppWorldCodeBackend(
        spec,
        sim,
        data_root=isolated,
        experiment_name=f"v77_guard_{tmp_path.name}",
    )
    try:
        res = aw_backend.execute("print(apis.supervisor.ask_user('Which direction should I go?'))")
        assert res.error is None, res.error
        assert len(res.ask_user_events) == 1
        assert "previous track" in res.stdout
    finally:
        aw_backend.close()

    assert user_trace.is_file()
    assert gate_trace.is_file()
    u_rows = [json.loads(ln) for ln in user_trace.read_text(encoding="utf-8").splitlines() if ln.strip()]
    g_rows = [json.loads(ln) for ln in gate_trace.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(r.get("stage") == "USERSIM_TURN" and r.get("thinking") for r in u_rows)
    assert any(r.get("stage") == "DECISION_GATE_USERSIM" and r.get("passed") is True for r in g_rows)
