"""Offline regression tests capturing bugs uncovered during live Nebius validation."""

import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from projects.appworld_ul.compiler.distribution import (
    build_realized_distribution_summary,
    compute_realized_distribution,
)
from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.llm_codegen import PipelineFunnelMetrics
from projects.appworld_ul.compiler.perturbations import apply_perturbations, build_counterfactual_twins
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import OpenAICompatibleLLM, extract_json_dict
from projects.appworld_ul.compiler.providers import CallBudgetTracker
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
from projects.appworld_ul.scripts.generate_phase2_dataset import _run_phase2_usersim_checks
from projects.appworld_ul.user_sim.knowledge import ConfirmationRule, KnowledgeItem, PerturbedTaskSpec
from projects.appworld_ul.user_sim.simulator import OpenAICompatibleUserBackend


class _FakeHTTPResponse:
    def __init__(self, body: dict[str, Any]) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _sample_spec() -> PerturbedTaskSpec:
    return PerturbedTaskSpec(
        task_id="t_live_reg_1",
        base_task_id="t_live_reg_1",
        scenario_id="s_live_reg_1",
        split="dev",
        category="underspecified",
        sub_categories=("underspecified",),
        original_instruction="Update ticket status.",
        perturbed_instruction="Update the ticket status once confirmed.",
        knowledge_set=(
            KnowledgeItem(
                item_id="k1",
                question_topic="target priority",
                answer="Set priority to urgent.",
                match_keywords=("priority",),
            ),
        ),
        required_elicitation_ids=("k1",),
    )


def test_extract_json_dict_rejects_truncated_root_object_instead_of_child_dict() -> None:
    truncated_root = (
        '{"schema_version": "v2", "world_id": "w1", '
        '"owner_profile": {"name": "Dana", "email": "dana@acme.test"}, '
        '"apps": [{"name": "tickets", "tables": ['
    )
    with pytest.raises(ValueError):
        extract_json_dict(truncated_root)

    with_think_and_prose = (
        "<think>Planning the world schema carefully.</think>\n"
        'Here is the JSON result:\n{"schema_version": "v2", "ok": true}'
    )
    parsed = extract_json_dict(with_think_and_prose)
    assert parsed == {"schema_version": "v2", "ok": True}


def test_openai_llm_raises_on_length_truncation_even_with_partial_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = OpenAICompatibleLLM(
        role="world_codegen",
        provider="nebius",
        api_key="dummy-key",
        trace_path=tmp_path / "traces.jsonl",
    )

    def _fake_urlopen(_req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        del timeout
        return _FakeHTTPResponse(
            {
                "usage": {"prompt_tokens": 120, "completion_tokens": 50},
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": '{"schema_version": "v2", "owner_profile": {"name": "Dana"}'},
                    }
                ],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    with pytest.raises(ValueError, match="finish_reason='length'"):
        llm.complete(system="sys", user='{"stage": "1_WORLD_IR_GEN"}', json_mode=True)
    assert (tmp_path / "traces.jsonl").is_file()


def test_openai_llm_sends_request_extra_and_strips_on_http_400(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_payloads: list[dict[str, Any]] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        del timeout
        payload = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(payload)
        if len(seen_payloads) == 1:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=400,
                msg="Bad Request",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "unsupported chat_template_kwargs"}'),
            )
        return _FakeHTTPResponse(
            {
                "usage": {"prompt_tokens": 40, "completion_tokens": 12},
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    llm = OpenAICompatibleLLM(role="world_codegen", provider="nebius", api_key="dummy-key", max_retries=0)
    out = llm.complete(system="sys", user="usr", json_mode=True)
    assert json.loads(out) == {"ok": True}
    assert len(seen_payloads) == 2
    assert seen_payloads[0].get("chat_template_kwargs") == {"enable_thinking": False}
    assert "chat_template_kwargs" not in seen_payloads[1]


def test_user_backend_sends_request_extra_strips_on_422_and_falls_back_to_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_payloads: list[dict[str, Any]] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        del timeout
        payload = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(payload)
        if len(seen_payloads) == 1:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=422,
                msg="Unprocessable Entity",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "unsupported extra parameter"}'),
            )
        return _FakeHTTPResponse(
            {
                "usage": {"prompt_tokens": 60, "completion_tokens": 18},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "",
                            "reasoning": json.dumps(
                                {
                                    "matched_item_ids": ["k1"],
                                    "matched_rule_ids": [],
                                    "matched_prohibited_ids": [],
                                    "out_of_scope": False,
                                    "response": "Set priority to urgent.",
                                }
                            ),
                        },
                    }
                ],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    backend = OpenAICompatibleUserBackend(provider="nebius", api_key="dummy-key", max_retries=0)
    resp = backend.respond("Which priority should I use?", _sample_spec(), frozenset())
    assert len(seen_payloads) == 2
    assert seen_payloads[0].get("chat_template_kwargs") == {"enable_thinking": False}
    assert "chat_template_kwargs" not in seen_payloads[1]
    assert resp.out_of_scope is False
    assert resp.matched_item_ids == ("k1",)
    assert "urgent" in resp.text.lower()


def _single_draft_invoice_world() -> WorldIR:
    return WorldIR(
        world_id="live_reg_billing_v2",
        domain="enterprise_billing",
        world_now="2025-07-14T16:20:00-04:00",
        owner_profile=OwnerProfileIR(
            name="Dana Whitfield",
            email="dana@northgate.test",
            handle="dana",
            role="controller",
            timezone="America/New_York",
        ),
        response_dialect="status_data_envelope",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="numeric",
        apps=[
            AppIR(
                name="ledger_bill",
                description="Enterprise billing ledger.",
                requires_login=True,
                tables=[
                    TableIR(
                        name="invoices",
                        primary_key="invoice_id",
                        owner_column="owner_email",
                        prose_columns=("description",),
                        prose_embedded_fields=("title",),
                        prose_target_column="description",
                        columns=[
                            ColumnIR(name="invoice_id", col_type="int"),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="status", col_type="enum", enum_values=("draft", "open", "paid", "void")),
                            ColumnIR(name="amount", col_type="float"),
                            ColumnIR(name="description", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "invoice_id": 1,
                                "title": "Platform Renewal",
                                "status": "open",
                                "amount": 1200.0,
                                "description": "Platform Renewal annual charge.",
                                "owner_email": "dana@northgate.test",
                            },
                            {
                                "invoice_id": 2,
                                "title": "Support Retainer",
                                "status": "paid",
                                "amount": 800.0,
                                "description": "Support Retainer monthly fee.",
                                "owner_email": "dana@northgate.test",
                            },
                            {
                                "invoice_id": 3,
                                "title": "Onboarding Sprint",
                                "status": "draft",
                                "amount": 450.0,
                                "description": "Onboarding Sprint setup fee.",
                                "owner_email": "dana@northgate.test",
                            },
                        ],
                    )
                ],
                state_machines=[
                    StateMachineIR(
                        name="invoice_sm",
                        table="invoices",
                        status_column="status",
                        states=("draft", "open", "paid", "void"),
                        initial_states=("draft",),
                        terminal_states=("void",),
                        transitions=[
                            TransitionRule(from_state="draft", to_state="open", action_name="finalize"),
                            TransitionRule(from_state="open", to_state="paid", action_name="pay"),
                            TransitionRule(from_state="open", to_state="void", action_name="void_inv"),
                            TransitionRule(from_state="paid", to_state="void", action_name="void_inv"),
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", requires_auth=False),
                    EndpointIR(
                        name="list_invoices",
                        kind="list_paginated",
                        table="invoices",
                        filterable_columns=("status",),
                    ),
                    EndpointIR(name="get_invoice", kind="get_by_id", table="invoices"),
                    EndpointIR(
                        name="finalize_invoice",
                        kind="state_transition",
                        table="invoices",
                        required_fields=("invoice_id",),
                        state_machine="invoice_sm",
                        action_name="finalize",
                    ),
                    EndpointIR(
                        name="pay_invoice",
                        kind="state_transition",
                        table="invoices",
                        required_fields=("invoice_id",),
                        state_machine="invoice_sm",
                        action_name="pay",
                    ),
                    EndpointIR(
                        name="void_invoice",
                        kind="state_transition",
                        table="invoices",
                        required_fields=("invoice_id",),
                        state_machine="invoice_sm",
                        action_name="void_inv",
                    ),
                ],
            )
        ],
    )


def _invoice_plan(*, pk_filter: Any, target_pk: str = "3") -> TaskPlanIR:
    return TaskPlanIR(
        plan_id="reg_invoice_finalize",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("ledger_bill",),
        target_table="invoices",
        target_pk=target_pk,
        summary_goal="Finalize the draft invoice.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="ledger_bill"),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app="ledger_bill",
                endpoint="list_invoices",
                table="invoices",
                params={"out_var": "rows", "filter": {}},
                depends_on=("s1",),
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                app="ledger_bill",
                table="invoices",
                params={"in_var": "rows", "out_var": "picked", "where": {"invoice_id": pk_filter}},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="ledger_bill",
                endpoint="finalize_invoice",
                table="invoices",
                params={"in_var": "picked", "row_arg_map": {"invoice_id": "invoice_id"}, "out_var": "mut"},
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None, "status": "success"}, depends_on=("s4",)),
        ],
    )


def test_compile_task_plan_coerces_int_pk_rejects_empty_diff_and_wraps_transition_errors() -> None:
    world = _single_draft_invoice_world()

    # String filter value "3" coerces against integer PK 3, and column-name target_pk cannot poison target_pks.
    base = compile_task_plan(world, _invoice_plan(pk_filter="3", target_pk="invoice_id"))
    assert base.verifier.expected_db_diff == {"ledger_bill.invoices": {"3": {"status": "open"}}}
    assert base.target_context["target_pks"] == ["3"]

    # Non-W8 mutating plan with 0 matching rows must raise WorkflowCompileError instead of flipping to readonly.
    with pytest.raises(WorkflowCompileError, match="zero DB diffs"):
        compile_task_plan(world, _invoice_plan(pk_filter=999, target_pk="invoice_id"))

    # Invalid state transition inside execute_oracle_and_diff must raise WorkflowCompileError for repair loop.
    with pytest.raises(WorkflowCompileError, match="ERR_INVALID_TRANSITION"):
        compile_task_plan(world, _invoice_plan(pk_filter=1, target_pk="1"))


def test_single_eligible_state_row_gets_negative_control_and_prose_sync_across_proof_gate() -> None:
    world = _single_draft_invoice_world()
    base = compile_task_plan(world, _invoice_plan(pk_filter=3, target_pk="3"))

    for ops in (
        ("C1_conditional_trigger_positive",),
        ("C0_negative_control",),
        ("CASCADE_user_mistake",),
        ("F5_true_abort",),
        ("U1_db_entity_collision",),
    ):
        cand = apply_perturbations(base, ops, seed=142, split="live_val")
        gate = run_proof_gate(cand)
        assert gate.passed, f"{ops} failed Proof Gate: {gate.failures}"
        lint = lint_compiled_task(cand, rerun_oracle=True)
        assert lint.ok, f"{ops} failed Linter: {lint.issues}"


def test_user_backend_missing_evidence_fallback_and_cascade_lockout(monkeypatch: pytest.MonkeyPatch) -> None:
    c1_spec = PerturbedTaskSpec(
        task_id="t_c1_ev",
        base_task_id="t_c1_ev",
        scenario_id="s_c1_ev",
        split="live_val",
        category="confirmation",
        sub_categories=("confirmation",),
        original_instruction="Finalize invoice.",
        perturbed_instruction="If amount >= 250, ask confirmation before executing.",
        confirmation_rules=(
            ConfirmationRule(
                rule_id="r_c1",
                app="ledger_bill",
                endpoint_pattern="finalize_invoice",
                policy_text="Confirm executing on 1001 with amount 12500 (>= 250).",
                confirmation_keywords=("confirm", "approve", "proceed", "invoice_id", "amount"),
                match_patterns=(r"confirm|approve|proceed|permission",),
                required_evidence_tokens=("1001", "12500"),
                answer="Yes, confirmed for 1001 at 12500.",
            ),
        ),
        required_elicitation_ids=("r_c1",),
    )

    def _fake_urlopen(_req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        del timeout
        return _FakeHTTPResponse(
            {
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "matched_item_ids": [],
                                    "matched_rule_ids": [],
                                    "matched_prohibited_ids": [],
                                    "out_of_scope": True,
                                    "response": "Could you specify invoice and amount?",
                                }
                            )
                        },
                    }
                ],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    backend = OpenAICompatibleUserBackend(provider="nebius", api_key="dummy-key", max_retries=0)

    miss_resp = backend.respond("Should I go ahead and execute this?", c1_spec, frozenset())
    assert miss_resp.out_of_scope is True
    assert miss_resp.missing_evidence_tokens == ("1001", "12500")

    oos_resp = backend.respond("What is the office weather?", c1_spec, frozenset())
    assert oos_resp.out_of_scope is True
    assert oos_resp.missing_evidence_tokens == ()

    cascade_spec = PerturbedTaskSpec(
        task_id="t_cas_lock",
        base_task_id="t_cas_lock",
        scenario_id="s_cas_lock",
        split="live_val",
        category="compositional",
        sub_categories=("compositional",),
        original_instruction="Process entries.",
        perturbed_instruction="Ask before processing.",
        knowledge_set=(
            KnowledgeItem(
                item_id="q1",
                question_topic="how many queue entries",
                answer="Process 9 entries.",
                match_keywords=("how many", "queue", "entries"),
            ),
            KnowledgeItem(
                item_id="q2",
                question_topic="revise count after discrepancy",
                answer="Process only 1001.",
                match_keywords=("revise", "exist", "mistake", "instead"),
                required_evidence_tokens=("9", "4"),
                depends_on_id="q1",
            ),
        ),
        required_elicitation_ids=("q1", "q2"),
    )
    locked_resp = backend.respond("Please revise since queue records differ.", cascade_spec, frozenset())
    assert locked_resp.out_of_scope is True
    assert locked_resp.missing_evidence_tokens == ()


def test_validate_live_pipeline_preserves_partial_usersim_results_on_budget_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _single_draft_invoice_world()
    base = compile_task_plan(world, _invoice_plan(pk_filter=3, target_pk="3"))
    c1_task, c0_task = build_counterfactual_twins(base, seed=42, split="live_val")
    c1_rule_id = c1_task.k_allowed[0].item_id

    calls = {"n": 0}

    def _fake_urlopen(_req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        del timeout
        calls["n"] += 1
        if calls["n"] == 1:
            msg_payload = {
                "matched_item_ids": [],
                "matched_rule_ids": [],
                "matched_prohibited_ids": [],
                "out_of_scope": True,
                "response": "Please cite invoice and amount.",
            }
        else:
            msg_payload = {
                "matched_item_ids": [],
                "matched_rule_ids": [c1_rule_id],
                "matched_prohibited_ids": [],
                "out_of_scope": False,
                "response": "Confirmed.",
            }
        return _FakeHTTPResponse(
            {
                "usage": {"prompt_tokens": 40, "completion_tokens": 15},
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(msg_payload)}}],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    budget = CallBudgetTracker(max_calls=2)
    backend = OpenAICompatibleUserBackend(provider="nebius", api_key="dummy-key", budget=budget, max_retries=0)
    funnel = PipelineFunnelMetrics()

    results = _run_phase2_usersim_checks([c1_task, c0_task], backend, funnel)
    assert len(results) == 1
    assert results[0]["check"] == "C1_evidence_and_approval"
    assert results[0]["ok"] is True
    assert any(ev["stage"] == "USERSIM_BUDGET" for ev in funnel.failure_events)


def test_realized_distribution_summary_tracks_source_modes_twins_dialects_and_k_counts(tmp_path: Path) -> None:
    world_fc = _single_draft_invoice_world()
    base_fc = compile_task_plan(world_fc, _invoice_plan(pk_filter=3, target_pk="3"))
    c1_fc, c0_fc = build_counterfactual_twins(base_fc, seed=42, split="live_val")

    world_sy = world_fc.model_copy(
        update={
            "world_id": "synth_lab_world",
            "domain": "clinical_lab_qc_dispatch",
            "response_dialect": "paginated_items_has_more",
            "error_dialect": "http_status_dict",
            "api_messiness": "bundled_overlapping",
            "page_size": 10,
            "naming_style": "camelCase",
        }
    )
    base_sy = compile_task_plan(world_sy, _invoice_plan(pk_filter=3, target_pk="3"))
    c1_sy, c0_sy = build_counterfactual_twins(base_sy, seed=99, split="live_val")
    u1_sy = apply_perturbations(base_sy, ("U1_db_entity_collision",), seed=120, split="live_val")

    records = [
        {"task": c1_fc.model_dump(), "lint_ok": True, "proof_ok": True, "source_mode": "firecrawl"},
        {"task": c0_fc.model_dump(), "lint_ok": True, "proof_ok": True, "source_mode": "firecrawl"},
        {"task": c1_sy.model_dump(), "lint_ok": True, "proof_ok": True, "source_mode": "synthetic"},
        {"task": c0_sy.model_dump(), "lint_ok": False, "proof_ok": True, "source_mode": "synthetic"},
        {"task": u1_sy.model_dump(), "lint_ok": True, "proof_ok": True, "source_mode": "synthetic"},
    ]

    dist = compute_realized_distribution(records)
    assert dist["totals"]["generated_tasks"] == 5
    assert dist["totals"]["surviving_tasks"] == 4
    assert dist["source_mode"]["firecrawl"] == {"generated": 2, "surviving": 2}
    assert dist["source_mode"]["synthetic"] == {"generated": 3, "surviving": 2}
    assert dist["domain_archetype"]["enterprise_billing"] == {"generated": 2, "surviving": 2}
    assert dist["domain_archetype"]["clinical_lab_qc_dispatch"] == {"generated": 3, "surviving": 2}
    assert dist["workflow"]["W1"] == {"generated": 5, "surviving": 4}
    assert dist["counterfactual_twins"]["twin_pairs_total"] == 2
    assert dist["counterfactual_twins"]["twin_pairs_both_survived"] == 1
    assert dist["counterfactual_twins"]["twin_pairing_survival_rate"] == 0.5
    assert dist["emitter_dialects"]["prose_embedded_fields"]["present"] == {"generated": 5, "surviving": 4}
    assert dist["knowledge_counts"]["k_allowed_total"] == 3
    assert dist["knowledge_counts"]["k_prohibited_total"] == 1

    iter_dir = tmp_path / "iter1"
    iter_dir.mkdir()
    for idx, rec in enumerate(records):
        (iter_dir / f"task_{idx:02d}.json").write_text(json.dumps(rec), encoding="utf-8")
    out_summary = tmp_path / "distribution_summary.json"
    summary = build_realized_distribution_summary(tmp_path, output_path=out_summary)
    assert out_summary.is_file()
    assert summary["totals"]["surviving_tasks"] == 4
