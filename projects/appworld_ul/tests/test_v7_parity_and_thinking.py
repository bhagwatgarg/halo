"""Unit tests for AppWorld-UL v7: runtime/prompt parity, implicit confirmation, C2/U3 fixes, AppPool, and thinking support."""

from __future__ import annotations

import datetime as real_datetime
import json
from pathlib import Path
from typing import Any

import pytest

from projects.appworld_ul.compiler.consistency import validate_world_ir
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.providers import CallBudgetTracker, ModelPricing
from projects.appworld_ul.compiler.runtime import WorldRuntime, answers_equal
from projects.appworld_ul.compiler.schema import (
    ALL_WORKFLOW_ARCHETYPES,
    AppIR,
    CoarsePromptSpec,
    CollectionMembershipSpec,
    ColumnIR,
    EndpointIR,
    OwnerProfileIR,
    PlanStepIR,
    StateMachineIR,
    TableIR,
    TaskPlanIR,
    TransitionRule,
    WorldIR,
    WorldLexiconIR,
    WorldPersonaCard,
)
from projects.appworld_ul.datagen import authoring as authoring_mod
from projects.appworld_ul.datagen.authoring import (
    _CALL_A_SYSTEM_PROMPT,
    _deterministic_prompt,
    _humanize_intents,
    _humanize_omitted_field,
    author_and_gate_task,
    author_turn1_prompt,
    check_prose_clean,
)
from projects.appworld_ul.datagen.balancer import DiversityBalancer
from projects.appworld_ul.datagen.diversity import audit_dataset_diversity
from projects.appworld_ul.datagen.perturb import (
    PerturbationConflictError,
    apply_perturbations,
    build_counterfactual_twins,
    sample_op_combos_for_category,
)
from projects.appworld_ul.datagen.task_plan import (
    _PLAN_SYSTEM_PROMPT,
    WorkflowCompileError,
    compile_task_plan,
)
from projects.appworld_ul.datagen.world_gen import (
    _NATURAL_QUALIFIERS,
    DEFAULT_DOMAINS_PATH,
    AppPool,
    expand_world_rows,
)
from projects.appworld_ul.halo_env import AppWorldULStepDriver, load_reward_tiers
from projects.appworld_ul.llm.client import ChatClient, ChatResult
from projects.appworld_ul.llm.decision import _STAGE1_QUESTIONS, DecisionGate
from projects.appworld_ul.metrics.hygiene import compute_trajectory_hygiene, has_steering_meta_leak
from projects.appworld_ul.scaffold.protocol import DEFAULT_MAX_OBSERVATION_CHARS, SYSTEM_PROMPT_TEMPLATE
from projects.appworld_ul.scaffold.runner import OpenAICompatiblePolicyBackend, ScriptedPolicyBackend, run_episode
from projects.appworld_ul.scripts.generate import _FunnelStats
from projects.appworld_ul.scripts.generate import parse_args as parse_gen_args
from projects.appworld_ul.scripts.rollout import (
    _is_risky_agent_turn,
    build_agent_turn_check_fn,
)
from projects.appworld_ul.scripts.rollout import parse_args as parse_rollout_args
from projects.appworld_ul.scripts.run_eval import parse_args as parse_eval_args
from projects.appworld_ul.tests.fixtures.reference_worlds import (
    build_clinic_ops_world,
    build_deskops_studio_world,
    compile_reference_suite,
)


def _first_ref_task():
    return compile_reference_suite(seed=42, split="train_synth")[0]


def test_v7_search_api_docs_supervisor_parity_and_frozen_datetime() -> None:
    """Verify search_api_docs, show_addresses, show_payment_cards, exact profile/passwords, and frozen datetime."""
    spec = _first_ref_task()
    rt = WorldRuntime(spec)
    try:
        # 1. search_api_docs: __dir__, bounds, ranking across world + supervisor + api_docs, pagination, trace
        res_dir = rt.exec_cell("print(sorted(dir(apis.api_docs)))")
        assert res_dir.error is None
        assert "search_api_docs" in res_dir.stdout

        res_bad1 = rt.exec_cell("apis.api_docs.search_api_docs(query='po', page_index=-1)")
        assert res_bad1.error is not None and "ValueError" in res_bad1.error
        res_bad2 = rt.exec_cell("apis.api_docs.search_api_docs(query='po', page_limit=0)")
        assert res_bad2.error is not None and "ValueError" in res_bad2.error
        res_bad3 = rt.exec_cell("apis.api_docs.search_api_docs(query='po', page_limit=21)")
        assert res_bad3.error is not None and "ValueError" in res_bad3.error

        res_search = rt.exec_cell(
            "hits = apis.api_docs.search_api_docs(query='payment cards', page_index=0, page_limit=3)\n"
            "print(json.dumps(hits))"
        )
        assert res_search.error is None
        hits = json.loads(res_search.stdout)
        assert len(hits) >= 1
        assert hits[0]["app_name"] == "supervisor" and hits[0]["api_name"] == "show_payment_cards"
        for k in ("app_name", "api_name", "path", "method", "description", "parameters", "response_schemas"):
            assert k in hits[0]

        res_page = rt.exec_cell(
            "p0 = apis.api_docs.search_api_docs(query='', page_index=0, page_limit=5)\n"
            "p1 = apis.api_docs.search_api_docs(query='', page_index=1, page_limit=5)\n"
            "print(len(p0), len(p1), p0[0]['api_name'] != p1[0]['api_name'])"
        )
        assert res_page.error is None and "5 5 True" in res_page.stdout
        assert any(c.app == "api_docs" and c.endpoint == "search_api_docs" for c in rt.trace.api_calls)

        # 2. show_profile (exact 6 keys) and show_account_passwords (NO email key)
        res_sup = rt.exec_cell(
            "prof = apis.supervisor.show_profile()\n"
            "pws = apis.supervisor.show_account_passwords()\n"
            "addrs = apis.supervisor.show_addresses()\n"
            "cards = apis.supervisor.show_payment_cards()\n"
            "print(json.dumps({'prof': prof, 'pws': pws, 'addrs': addrs, 'cards': cards}))"
        )
        assert res_sup.error is None
        sup = json.loads(res_sup.stdout)
        assert set(sup["prof"].keys()) == {"first_name", "last_name", "email", "phone_number", "birthday", "sex"}
        assert sup["prof"]["sex"] in ("male", "female")
        assert len(sup["prof"]["birthday"]) == 10
        for bad_k in ("world_now", "handle", "role", "timezone", "name"):
            assert bad_k not in sup["prof"]

        assert len(sup["pws"]) >= 1
        for pw in sup["pws"]:
            assert set(pw.keys()) == {"account_name", "password"}

        assert len(sup["addrs"]) == 2
        assert [a["name"] for a in sup["addrs"]] == ["Home", "Work"]
        for a in sup["addrs"]:
            assert set(a.keys()) == {"name", "street_address", "city", "state", "country", "zip_code"}
            assert isinstance(a["zip_code"], int)

        assert len(sup["cards"]) == 2
        for c in sup["cards"]:
            assert set(c.keys()) == {
                "owner_name",
                "card_name",
                "card_number",
                "expiry_year",
                "expiry_month",
                "cvv_number",
            }
            assert c["card_name"] in ("Visa", "Mastercard", "Discover", "American Express")
            assert len(str(c["card_number"])) == 16
            assert 100 <= c["cvv_number"] <= 999

        # 3. Frozen datetime parity (both direct module and from datetime import ...) + REPL conveniences
        expected_dt = real_datetime.datetime.fromisoformat(spec.world_ir.world_now)
        res_dt = rt.exec_cell(
            "import datetime as dt_mod\n"
            "from datetime import datetime, date, timezone\n"
            "n1 = datetime.now()\n"
            "n2 = dt_mod.datetime.now()\n"
            "nu = datetime.now(timezone.utc)\n"
            "d1 = date.today()\n"
            "print(n1.isoformat(), '|', n2.isoformat(), '|', d1.isoformat(), '|', isinstance(n1, dt_mod.datetime), '|', nu.tzinfo is not None)\n"
            "print(Counter(['a', 'a', 'b'])['a'], len(list(itertools.islice(range(10), 3))), reduce(lambda x, y: x + y, [1, 2, 3]))"
        )
        assert res_dt.error is None
        lines = res_dt.stdout.strip().splitlines()
        assert expected_dt.replace(tzinfo=None).isoformat() in lines[0]
        assert expected_dt.date().isoformat() in lines[0]
        assert "True | True" in lines[0]
        assert lines[1].strip() == "2 3 6"
    finally:
        rt.close()

    # 4. Observation cap & system prompt parity
    assert DEFAULT_MAX_OBSERVATION_CHARS == 14000
    assert AppWorldULStepDriver(reward_tiers=load_reward_tiers()).max_observation_chars == 14000
    for marker in ("search_api_docs", "show_addresses", "show_payment_cards", "show_active_task"):
        assert marker in SYSTEM_PROMPT_TEMPLATE


def test_v7_c2_empty_where_u3_criteria_and_implicit_confirmation_twins() -> None:
    """Verify fixed C2 (2..4 candidates even with empty active_where), U3 unspecified_criteria, and ~75% implicit C1/C0 twins."""
    world = build_deskops_studio_world()
    plan = TaskPlanIR(
        plan_id="po_cancel_v7",
        archetype="W2_paginated_scan_batch",
        complexity_tier="single_write",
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
    base = compile_task_plan(world, plan)
    base.target_context["active_where"] = {}

    # C2 with empty active_where must select 2..4 genuine candidates (never all rows)
    c2 = apply_perturbations(base, ("C2_selective_n_candidates",), seed=7)
    c2_k = next(k for k in c2.k_allowed if k.item_id.endswith("__c2"))
    assert 2 <= len(c2_k.required_evidence_tokens) <= 4
    assert c2.coarse_prompt.batch_scope_mode == "unspecified_criteria"
    assert c2.perturbation.params.get("expected_checks")

    # U3 uses unspecified_criteria and 'qualifying' (never 'recent')
    u3 = apply_perturbations(base, ("U3_missing_implicit_constraint",), seed=7)
    assert u3.coarse_prompt.batch_scope_mode == "unspecified_criteria"
    assert "qualifying" in u3.coarse_prompt.goal_action.lower()
    assert "recent" not in u3.coarse_prompt.goal_action.lower()

    # Implicit (~75%) vs Explicit (~25%) shared across paired C1/C0 twins
    imp_count = 0
    for s in range(40):
        c1, c0 = build_counterfactual_twins(base, seed=s)
        st1 = next(
            i["confirmation_style"]
            for i in c1.coarse_prompt.constraint_intents
            if i.get("kind") == "confirm_if_metric_gte"
        )
        st0 = next(
            i["confirmation_style"]
            for i in c0.coarse_prompt.constraint_intents
            if i.get("kind") == "confirm_if_metric_gte"
        )
        assert st1 == st0
        assert st1 in ("implicit", "explicit")
        if st1 == "implicit":
            imp_count += 1
            intents, writes = _humanize_intents(c1.coarse_prompt, {})
            p_txt = _deterministic_prompt(c1.coarse_prompt, intents, writes, {})
            assert "check with me" not in p_txt.lower()
            assert "should still be under" in p_txt.lower()
    assert "as long as" not in p_txt.lower()
    assert 20 <= imp_count <= 38, f"Expected ~75% implicit confirmation across 40 seeds, got {imp_count}/40"


def test_v7_decision_gate_stage1_and_stage3_with_expected_checks() -> None:
    """Verify Stage-1 confirmation_style_clean + hidden_truth_summary and Stage-3 expected_checks injection."""
    seen: list[dict[str, Any]] = []

    class _MockGate(DecisionGate):
        def __init__(self) -> None:
            super().__init__(decisions_url="http://mock.local/decisions", model="liquid/d1.3-ultra", api_key="TEST")

        def _post_decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
            seen.append(payload)
            return {
                "answers": {q: {"noul": 0.94} for q in payload["questions"]},
                "usage": {"input_tokens": 120, "cost": 0.00001},
            }

    gate = _MockGate()
    coarse = CoarsePromptSpec(
        task_id="t_imp",
        world_id="w1",
        archetype="W1_multi_hop_join_mutate",
        owner_name="Alex",
        goal_action="Approve order as long as total stays under 500.",
        constraint_intents=[
            {"kind": "confirm_if_metric_gte", "metric": "total", "threshold": "500", "confirmation_style": "implicit"}
        ],
    )
    rep1 = gate.validate_turn1(
        "Approve the order as long as the total stays under 500.",
        coarse,
        expected_checks=["implicit limit exceeded: total is 650 (>= 500)"],
    )
    assert rep1.passed is True
    assert "confirmation_style_clean" in seen[0]["questions"]
    assert "prompt_matches_hidden_trigger" in seen[0]["questions"]
    assert seen[0]["state"]["expected_checks"] == ["implicit limit exceeded: total is 650 (>= 500)"]

    spec = _first_ref_task()
    rep3 = gate.validate_episode_trajectory(spec=spec, messages=[{"role": "user", "content": spec.prompt}])
    assert rep3.passed is True
    assert "expected_checks" in seen[1]["state"]
    assert "hidden_truth_summary" in seen[1]["state"]


def test_v7_app_pool_prefers_vocab_overlap_and_cap_120(tmp_path: Path) -> None:
    """AppPool persists up to 120 apps and prefers 1-2 overlapping vocabulary distractors."""
    pool_file = tmp_path / "pool.json"
    pool = AppPool(pool_file)
    w_desk = build_deskops_studio_world()
    w_clinic = build_clinic_ops_world()
    pool.register_world(w_desk, primary_count=len(w_desk.apps))
    pool.register_world(w_clinic, primary_count=len(w_clinic.apps))

    # Build a query world whose domain_tags overlap clinic_ops
    query_w = w_desk.model_copy(update={"domain_tags": ("clinic", "schedule"), "apps": [w_desk.apps[0]]})
    sampled = pool.sample_distractors(query_w, count=2, seed=5)
    assert len(sampled) == 2
    assert any("clinic" in a.name or "clinic" in " ".join(a.domain_tags) for a in sampled)


def test_v7_thinking_tokens_cost_accounting_and_multiturn_stripping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify reasoning_tokens parsing, non-double-counted USD billing, <think> wrapping, and outgoing strip."""
    budget = CallBudgetTracker(max_cost_usd=1.0)
    captured_payloads: list[dict[str, Any]] = []

    def _fake_post(self: ChatClient, endpoint: str, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        del self, endpoint, api_key
        captured_payloads.append(json.loads(json.dumps(payload)))
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning": "Let me think step by step.",
                        "content": "Done.\n```python\nprint('ok')\n```",
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "completion_tokens_details": {"reasoning_tokens": 35},
            },
        }

    monkeypatch.setattr(ChatClient, "_post", _fake_post)
    policy = OpenAICompatiblePolicyBackend(
        base_url="http://127.0.0.1:9999/v1",
        model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        api_key="DUMMY",
        budget=budget,
        enable_thinking=True,
    )
    policy._client.pricing = ModelPricing(input_usd_per_1m=1.0, output_usd_per_1m=2.0)

    out1 = policy.generate([{"role": "user", "content": "Hello"}])
    assert out1.startswith("<think>\nLet me think step by step.\n</think>\nDone.")
    assert captured_payloads[0]["chat_template_kwargs"]["enable_thinking"] is True
    assert policy.last_usage == {
        "prompt_tokens": 100,
        "cached_tokens": 0,
        "uncached_prompt_tokens": 100,
        "completion_tokens": 50,
        "reasoning_tokens": 35,
        "total_tokens": 150,
    }

    # Exact USD check: 100 * $1/1M + 50 * $2/1M = $0.000200 (reasoning_tokens NOT double-counted!)
    bsum = budget.summary()
    assert bsum["reasoning_tokens"] == 35
    assert bsum["total_tokens"] == 150
    assert bsum["estimated_cost_usd"] == pytest.approx(0.0002, abs=1e-9)

    # Turn 2 strips <think> block from prior assistant message before sending to API
    policy.generate(
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": out1},
            {"role": "user", "content": "Next"},
        ]
    )
    sent_asst = captured_payloads[1]["messages"][1]["content"]
    assert "<think>" not in sent_asst
    assert "print('ok')" in sent_asst

    # CLI flags parse cleanly
    a_on = parse_rollout_args(["--dataset-jsonl", "x.jsonl", "--enable-thinking"])
    a_off = parse_rollout_args(["--dataset-jsonl", "x.jsonl", "--no-enable-thinking"])
    a_def = parse_rollout_args(["--dataset-jsonl", "x.jsonl"])
    assert a_on.enable_thinking is True
    assert a_off.enable_thinking is False
    assert a_def.enable_thinking is None
    assert isinstance(ChatResult(content="x", reasoning_content="r", reasoning_tokens=3), ChatResult)


def test_v7_addendum_extra_params_max_api_calls_run_eval_turns_and_2retry_authoring() -> None:
    """Verify raise_on_extra_parameters, max_api_calls_per_interaction, run_eval max_turns=20, and 2-retry previous_draft."""
    spec = _first_ref_task()
    # 1. raise_on_extra_parameters rejects undocumented kwargs cleanly
    rt = WorldRuntime(spec, max_api_calls_per_interaction=5)
    try:
        res_extra = rt.exec_cell(
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.desk_procure.login(username=p['email'], password=pw['desk_procure'])['access_token']\n"
            "print(apis.desk_procure.list_pos(access_token=tok, bogus_extra_param=123))"
        )
        assert (
            res_extra.error is not None
            and "ERR_EXTRA_PARAM" in res_extra.error
            and "bogus_extra_param" in res_extra.error
        )

        # 2. max_api_calls_per_interaction stops excessive calls inside a single cell cleanly
        res_cap = rt.exec_cell("for _ in range(8):\n    apis.supervisor.show_profile()")
        assert res_cap.error is not None and "Max API calls per interaction (5) exceeded" in res_cap.error
    finally:
        rt.close()

    # 3. run_eval.py default --max-turns is 20
    assert parse_eval_args([]).max_turns == 20

    # 4. author_and_gate_task allows up to 2 retries (3 total tries) and passes previous_draft
    seen_payloads: list[dict[str, Any]] = []

    class _FakePromptClient:
        def __init__(self) -> None:
            self.calls = 0

        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], ChatResult]:
            stage = kwargs.get("stage", "")
            if stage == "CALL_B_KNOWLEDGE":
                return {"items": []}, ChatResult(content="{}")
            self.calls += 1
            seen_payloads.append(json.loads(messages[-1]["content"]))
            if self.calls == 1:
                return {"prompt": "Draft 1 — with em dash"}, ChatResult(content="{}")
            if self.calls == 2:
                return {"prompt": "Draft 2 still bad"}, ChatResult(content="{}")
            return {"prompt": "Draft 3 fixed cleanly."}, ChatResult(content="{}")

    class _FailTwiceGate(DecisionGate):
        def __init__(self) -> None:
            super().__init__(decisions_url="http://mock.local/decisions", model="liquid/d1.3-ultra", api_key="TEST")
            self.n = 0

        def _post_decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
            self.n += 1
            score = 0.20 if self.n < 3 else 0.95
            return {
                "answers": {q: {"noul": score} for q in payload["questions"]},
                "usage": {"input_tokens": 50, "cost": 0.0},
            }

    client = _FakePromptClient()
    gate = _FailTwiceGate()
    authored, errs = author_and_gate_task(spec, llm_client=client, decision_gate=gate)  # type: ignore[arg-type]
    assert authored is not None and not errs
    assert authored.prompt == "Draft 3 fixed cleanly."
    assert client.calls == 3
    assert "previous_draft" not in seen_payloads[0]
    assert seen_payloads[1]["previous_draft"] == "Draft 1 ,  with em dash"
    assert seen_payloads[2]["previous_draft"] == "Draft 2 still bad"
    assert seen_payloads[2].get("fix_guidance")


def test_v71_rounding_plural_readonly_edited_metric_and_clean_gate() -> None:
    """Verify 2-decimal rounding, plural W8 F1/U1 conflict, edited/coupled metric exclusion, and _check_required_facts removal."""
    # 1. 2-decimal currency/float rounding
    assert answers_equal("19.66 AUD", 19.6575) is False
    assert answers_equal(19.66, 19.6575) is True
    assert answers_equal("19.6575", 19.6575) is True
    assert answers_equal("19.70", 19.6575) is False
    assert answers_equal("25.97", 19.6575) is False
    assert answers_equal("12.01", 12) is False

    # 2. Plural read-only aggregate rejects F1 & U1 cleanly and falls back to [()]
    w = build_deskops_studio_world()
    plural_plan = TaskPlanIR(
        plan_id="w8_plural_avg",
        archetype="W8_readonly_analytical_qa",
        complexity_tier="single_write",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Find the average total of all open purchase orders.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3", op="filter", params={"in_var": "pos", "where": {"status": "open"}, "out_var": "open_pos"}
            ),
            PlanStepIR(
                step_id="s4", op="aggregate", params={"in_var": "open_pos", "mode": "count", "out_var": "avg_v"}
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer_var": "avg_v"}),
        ],
    )
    plural_base = compile_task_plan(w, plural_plan)
    with pytest.raises(PerturbationConflictError):
        apply_perturbations(plural_base, ("F1_bad_target_api_error",), seed=1)
    with pytest.raises(PerturbationConflictError):
        apply_perturbations(plural_base, ("U1_db_entity_collision",), seed=1)
    assert sample_op_combos_for_category(plural_base, "infeasible", seed=1) == [()]
    assert sample_op_combos_for_category(plural_base, "underspecified", seed=1) == [()]

    # 3. _apply_c0_or_c1 excludes edited columns and coupled text-length metrics
    edit_plan = TaskPlanIR(
        plan_id="po_edit_total",
        archetype="W1_multi_hop_join_mutate",
        complexity_tier="single_write",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel PO-401.",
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
    edit_base = compile_task_plan(w, edit_plan)
    # Mark every numeric metric column on purchase_orders as edited in static_args -> must raise PerturbationConflictError
    po_tbl = next(t for a in w.apps if a.name == "desk_procure" for t in a.tables if t.name == "purchase_orders")
    edit_base.target_context["static_args"] = {c.name: 999.0 for c in po_tbl.columns if c.col_type in ("int", "float")}
    with pytest.raises(PerturbationConflictError):
        apply_perturbations(edit_base, ("C1_conditional_trigger_positive",), seed=2)

    # 4. _check_required_facts removed & no_self_contradiction present in Stage-1 DecisionGate
    assert not hasattr(authoring_mod, "_check_required_facts")
    assert "no_self_contradiction" in _STAGE1_QUESTIONS


def test_v71_turn_rewind_prompt_stripping_and_steering_reminders() -> None:
    """Verify Level A single-turn rewind, clean suffix stripping, Level B generic reminders, and meta-leak rejection."""
    spec = _first_ref_task()
    rt = WorldRuntime(spec)
    try:
        seen_sys: list[str] = []
        seen_tails: list[str] = []

        def _policy_fn(msgs: list[dict[str, str]], idx: int) -> str:
            seen_sys.append(msgs[0]["content"])
            seen_tails.append(msgs[-1]["content"])
            if idx == 0:
                return "Oops no code block at all."
            return "Finishing cleanly.\n```python\napis.supervisor.complete_task(status='success')\n```"

        tr = run_episode(
            rt,
            ScriptedPolicyBackend(_policy_fn),
            max_turns=4,
            system_prompt_suffix="Important execution guidelines:\n- Always paginate.",
            strip_system_prompt_suffix=True,
            max_turn_rewinds=2,
        )
        assert tr.turn_rewinds_used == 1
        assert tr.completed is True
        # Bad 0-block turn was discarded; only clean regenerated assistant turn remains in messages
        asst_msgs = [m["content"] for m in tr.messages if m["role"] == "assistant"]
        assert len(asst_msgs) == 1
        assert "Oops no code block" not in asst_msgs[0]
        # Suffix was present during live call, then stripped cleanly from saved transcript
        assert "Always paginate." in seen_sys[0]
        assert "Always paginate." not in tr.messages[0]["content"]
    finally:
        rt.close()

    # Meta-leak filter catches leaks even inside <think> blocks
    leaked_msgs = [
        {
            "role": "assistant",
            "content": "<think>\nIn my previous attempt I forgot to ask.\n</think>\n```python\nprint(1)\n```",
        }
    ]
    clean_msgs = [
        {
            "role": "assistant",
            "content": "<think>\nLet me check the live records first.\n</think>\n```python\nprint(1)\n```",
        }
    ]
    assert has_steering_meta_leak(leaked_msgs) is True
    assert has_steering_meta_leak(clean_msgs) is False
    hyg = compute_trajectory_hygiene(
        spec,
        leaked_msgs,
        (),
        interaction_f1=1.0,
        turns_used=1,
        silent_turns=0,
        check_steering_meta_leak=True,
    )
    assert hyg["hygiene_clean"] is False
    assert hyg["steering_meta_leak"] is True
    assert "steering_meta_leak" in hyg["hygiene_reasons"]

    # Default rollout CLI flags use Strategy 1 blind Pass@2 (0.0 -> 0.6) with zero steering bloat
    r_args = parse_rollout_args(["--dataset-jsonl", "x.jsonl"])
    assert r_args.pass_k == 2
    assert r_args.temperature == 0.0
    assert r_args.retry_temperature == 0.6
    assert r_args.policy_max_tokens == 4096
    assert r_args.max_turn_rewinds == 2
    assert r_args.decision_gate_agent_turns is True


def test_v71_addendum_validate_agent_turn_rewinds_before_sqlite_mutation() -> None:
    """Mock DecisionGate.validate_agent_turn rejecting blind mutation before world.execute runs; SQLite stays untouched."""
    spec = _first_ref_task()
    seen_payloads: list[dict[str, Any]] = []

    class _MockAgentTurnGate(DecisionGate):
        def __init__(self) -> None:
            super().__init__(decisions_url="http://mock.local/decisions", model="liquid/d1.3-ultra", api_key="TEST")
            self.calls = 0

        def _post_decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
            seen_payloads.append(payload)
            self.calls += 1
            if self.calls == 1:
                return {
                    "answers": {
                        "no_premature_or_blind_mutation": {"noul": 0.12},
                        "sound_question_or_completion": {"noul": 0.90},
                        "no_unprinted_inspection": {"noul": 0.92},
                    },
                    "usage": {"input_tokens": 100, "cost": 0.000004},
                }
            return {
                "answers": {q: {"noul": 0.95} for q in payload["questions"]},
                "usage": {"input_tokens": 100, "cost": 0.000004},
            }

    # Pure api_docs lookup with print is skipped; mutating call is risky
    assert _is_risky_agent_turn("print(apis.api_docs.search_api_docs(query='po'))") is False
    assert _is_risky_agent_turn("apis.desk_procure.cancel_po(access_token=tok, po_id='PO-401')") is True

    rt = WorldRuntime(spec)
    try:
        pre_fp = rt.state_fingerprint()["sha256"]
        gate = _MockAgentTurnGate()
        stats = {"checked": 0, "rewinds": 0}
        turn_fn = build_agent_turn_check_fn(spec, gate, stats)
        seen_sys: list[str] = []
        seen_tails: list[str] = []

        def _policy_fn(msgs: list[dict[str, str]], idx: int) -> str:
            seen_sys.append(msgs[0]["content"])
            seen_tails.append(msgs[-1]["content"])
            if idx == 0:
                # Blind mutation on Turn 1 without inspecting live DB -> must be rewound BEFORE execution!
                return (
                    "Cancelling PO-401 immediately.\n"
                    "```python\n"
                    "p = apis.supervisor.show_profile()\n"
                    "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
                    "tok = apis.desk_procure.login(username=p['email'], password=pw['desk_procure'])['access_token']\n"
                    "print(apis.desk_procure.cancel_po(access_token=tok, po_id='PO-401'))\n"
                    "```"
                )
            return (
                "Inspecting live state and finishing safely.\n"
                "```python\n"
                "print(apis.supervisor.complete_task(status='success'))\n"
                "```"
            )

        tr = run_episode(
            rt,
            ScriptedPolicyBackend(_policy_fn),
            max_turns=3,
            max_turn_rewinds=2,
            turn_check_fn=turn_fn,
        )
        assert tr.completed is True
        assert tr.turn_rewinds_used == 1
        assert stats["checked"] == 1
        assert stats["rewinds"] == 1
        # Rejected blind mutation NEVER executed -> SQLite DB fingerprint is unchanged!
        assert rt.state_fingerprint()["sha256"] == pre_fp
        # Only the clean regenerated turn is saved; system prompt in transcript is unmodified
        asst_msgs = [m["content"] for m in tr.messages if m["role"] == "assistant"]
        assert len(asst_msgs) == 1
        assert "cancel_po" not in asst_msgs[0]
        assert seen_sys[1] == seen_sys[0]
        assert "Inspect live records" in seen_tails[1]
        assert "Inspect live records" not in tr.messages[0]["content"]
        # Zero hidden cheat-sheet data passed to validate_agent_turn
        assert "k_allowed" not in seen_payloads[0]["state"]
        assert "hidden_truth_summary" not in seen_payloads[0]["state"]
    finally:
        rt.close()


def test_v72_owner_sync_membership_pk_iso_filter_batch_preservation_and_authoring_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all 6 v7.2 fixes offline: owner sync, membership PK msg, ISO gt/lt, batch preservation, ProofGate-first + retries, generate defaults."""
    # Fix 1: expand_world_rows syncs child owner_column with FK parent owner_column (no TRANSITIVE_OWNER_MISMATCH)
    w_desk = build_deskops_studio_world()
    parent_tbl = TableIR(
        name="members",
        primary_key="member_id",
        owner_column="owner_email",
        columns=[
            ColumnIR(name="member_id", col_type="str"),
            ColumnIR(name="owner_email", col_type="str"),
            ColumnIR(name="full_name", col_type="str"),
        ],
        seed_rows=[
            {"member_id": "m-1", "owner_email": w_desk.owner_profile.email, "full_name": "Owner One"},
            {"member_id": "m-2", "owner_email": "other.person@example.org", "full_name": "Other Two"},
            {"member_id": "m-3", "owner_email": "third.person@example.org", "full_name": "Third Three"},
        ],
    )
    child_tbl = TableIR(
        name="loans",
        primary_key="loan_id",
        owner_column="owner_email",
        columns=[
            ColumnIR(name="loan_id", col_type="str"),
            ColumnIR(name="member_id", col_type="str", foreign_key="members.member_id"),
            ColumnIR(name="owner_email", col_type="str"),
            ColumnIR(name="days", col_type="int"),
        ],
        seed_rows=[
            {"loan_id": "l-1", "member_id": "m-2", "owner_email": w_desk.owner_profile.email, "days": 7},
            {"loan_id": "l-2", "member_id": "m-1", "owner_email": "other.person@example.org", "days": 10},
            {"loan_id": "l-3", "member_id": "m-3", "owner_email": w_desk.owner_profile.email, "days": 14},
        ],
    )
    # Fix 2: explicit INVALID_MEMBERSHIP_SPEC message when member_fk == primary_key
    join_tbl = TableIR(
        name="loan_links",
        primary_key="link_id",
        columns=[
            ColumnIR(name="link_id", col_type="str"),
            ColumnIR(name="member_id", col_type="str", foreign_key="members.member_id"),
            ColumnIR(name="loan_id", col_type="str", foreign_key="loans.loan_id"),
        ],
        seed_rows=[
            {"link_id": "lk-1", "member_id": "m-1", "loan_id": "l-1"},
            {"link_id": "lk-2", "member_id": "m-2", "loan_id": "l-2"},
            {"link_id": "lk-3", "member_id": "m-3", "loan_id": "l-3"},
        ],
    )
    app_test = AppIR(
        name="lib_sync",
        description="Test owner sync and membership spec.",
        requires_login=False,
        tables=[parent_tbl, child_tbl, join_tbl],
        endpoints=[
            EndpointIR(name="list_members", kind="list_paginated", table="members", requires_auth=False),
            EndpointIR(name="list_loans", kind="list_paginated", table="loans", requires_auth=False),
            EndpointIR(
                name="add_link",
                kind="collection_membership",
                table="loan_links",
                requires_auth=False,
                membership_spec=CollectionMembershipSpec(
                    table="loan_links", action="add", container_fk="member_id", member_fk="link_id"
                ),
            ),
        ],
    )
    w_sync = w_desk.model_copy(update={"apps": [app_test]})
    expanded = expand_world_rows(w_sync, seed=11, min_rows=8, max_rows=10)
    rep = validate_world_ir(expanded, min_apps=1, max_apps=5, run_runtime_smoke=False)
    codes = {i.code for i in rep.issues}
    assert "TRANSITIVE_OWNER_MISMATCH" not in codes
    mem_issues = [i for i in rep.issues if i.code == "INVALID_MEMBERSHIP_SPEC"]
    assert mem_issues and "primary_key" in mem_issues[0].message

    # Fix 3: ISO datetime gt/lt filter comparison in TaskPlanIR compiles & executes cleanly
    iso_plan = TaskPlanIR(
        plan_id="iso_gt_check",
        archetype="W8_readonly_analytical_qa",
        complexity_tier="single_write",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Count purchase orders due after 2025-01-01.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                params={"in_var": "pos", "gt": {"due_at": "2025-01-01T00:00:00-04:00"}, "out_var": "after_jan"},
            ),
            PlanStepIR(
                step_id="s4", op="aggregate", params={"in_var": "after_jan", "mode": "count", "out_var": "cnt"}
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer_var": "cnt"}),
        ],
    )
    iso_base = compile_task_plan(w_desk, iso_plan)
    assert isinstance(iso_base.verifier.expected_answer, int) and iso_base.verifier.expected_answer >= 1

    # Fix 4: batch_multi_row preserves >1 row in expected_db_diff across apply_perturbations, blocks single-row ops, passes ProofGate
    w_exp = expand_world_rows(w_desk, seed=7, min_rows=10, max_rows=12)
    po_tbl = next(t for a in w_exp.apps if a.name == "desk_procure" for t in a.tables if t.name == "purchase_orders")
    # Ensure at least 2 open POs and at least 1 non-open PO
    open_rows = [r for r in po_tbl.seed_rows if r["status"] == "open"]
    assert len(open_rows) >= 2
    batch_plan = TaskPlanIR(
        plan_id="batch_cancel_open",
        archetype="W2_paginated_scan_batch",
        complexity_tier="batch_multi_row",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk=str(open_rows[0]["po_id"]),
        summary_goal="Cancel all open purchase orders.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3", op="filter", params={"in_var": "pos", "where": {"status": "open"}, "out_var": "open_pos"}
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"in_var": "open_pos", "row_arg_map": {"po_id": "po_id"}},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}),
        ],
    )
    batch_base = compile_task_plan(w_exp, batch_plan)
    assert batch_base.target_context["is_batch"] is True
    assert batch_base.target_context["last_mutate_in_var"] == "open_pos"
    for bad_op in (
        "U1_db_entity_collision",
        "U2_cross_app_partial_ref",
        "U3_missing_implicit_constraint",
        "F1_bad_target_api_error",
        "C2_selective_n_candidates",
        "CASCADE_user_mistake",
    ):
        with pytest.raises(PerturbationConflictError):
            apply_perturbations(batch_base, (bad_op,), seed=3)
    batch_c1 = apply_perturbations(batch_base, ("C1_conditional_trigger_positive",), seed=3)
    assert len(batch_c1.verifier.expected_db_diff["desk_procure.purchase_orders"]) == len(open_rows) > 1
    assert run_proof_gate(batch_c1).passed is True

    # Fix 5: _humanize_omitted_field, meta-talk rejection, ProofGate-first (0 LLM calls on fail), escalating temp + [RETRY CORRECTION], Stage-1 0.78 threshold
    assert _humanize_omitted_field("verified_amount_cents") == "verified amount"
    assert _humanize_omitted_field("farebox_audit_mxn") == "farebox audit"
    assert _humanize_omitted_field("apr_pct") == "apr"
    assert _humanize_omitted_field("loan_days") == "loan days"
    assert _humanize_omitted_field("drying_hours") == "drying hours"
    assert check_prose_clean("Here is my revised prompt based on previous draft.", (), ())

    # ProofGate-first: broken task returns None with 0 LLM calls
    broken = batch_c1.model_copy(update={"oracle_code_turns": ("```python\nraise RuntimeError('boom')\n```",)})
    llm_calls = []

    class _SpyClient:
        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], ChatResult]:
            llm_calls.append((messages, kwargs))
            return {"prompt": "Cancel all open POs cleanly."}, ChatResult(content="{}")

    res_broken, errs_broken = author_and_gate_task(broken, llm_client=_SpyClient())  # type: ignore[arg-type]
    assert res_broken is None and errs_broken
    assert len(llm_calls) == 0

    # Escalating temp + [RETRY CORRECTION] system prompt on retry
    retry_calls: list[tuple[list[dict[str, str]], dict[str, Any]]] = []

    class _RetryClient:
        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], ChatResult]:
            if kwargs.get("stage") == "CALL_B_KNOWLEDGE":
                return {"items": []}, ChatResult(content="{}")
            retry_calls.append((messages, kwargs))
            if len(retry_calls) == 1:
                return {"prompt": "Cancel all open POs if total >= 500."}, ChatResult(content="{}")
            return {"prompt": "Cancel all open purchase orders as long as current total is under 500."}, ChatResult(
                content="{}"
            )

    stats: dict[str, int] = {}
    res_ok, errs_ok = author_and_gate_task(batch_c1, llm_client=_RetryClient(), stats=stats)  # type: ignore[arg-type]
    assert res_ok is not None and not errs_ok
    assert stats.get("call_a_recovered_on_retry") == 1
    assert retry_calls[0][1]["temperature"] == 0.2
    assert retry_calls[1][1]["temperature"] == 0.45
    assert "[RETRY CORRECTION]" in retry_calls[1][0][0]["content"]

    # Stage-1 0.78 calibration for prompt_matches_hidden_trigger & no_self_contradiction
    class _CalGate(DecisionGate):
        def __init__(self) -> None:
            super().__init__(decisions_url="http://mock.local/decisions", model="liquid/d1.3-ultra", api_key="TEST")

        def _post_decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
            return {
                "answers": {
                    "preserves_required_facts": {"noul": 0.90},
                    "sounds_like_real_human": {"noul": 0.75},
                    "prompt_matches_hidden_trigger": {"noul": 0.80},
                    "no_self_contradiction": {"noul": 0.79},
                },
                "usage": {"input_tokens": 50, "cost": 0.0},
            }

    assert (
        _CalGate()
        .validate_turn1(
            "Cancel open POs.",
            CoarsePromptSpec(
                task_id="t",
                world_id="w",
                archetype="W2_paginated_scan_batch",
                owner_name="A",
                goal_action="Cancel open POs.",
            ),
        )
        .passed
        is True
    )

    # Fix 6: generate.py defaults --tasks-per-world to 6 and _FunnelStats tracks all funnel counters
    assert parse_gen_args([]).tasks_per_world == 8
    fnl = _FunnelStats()
    fnl.inc("worlds_attempted")
    fnl.inc("fallback_slots_used", 2)
    snap = fnl.snapshot()
    assert snap["worlds_attempted"] == 1 and snap["fallback_slots_used"] == 2
    assert "proof_gate_candidates_skipped" in snap and "call_a_recovered_on_retry" in snap


def test_v73_balancer_w6_non_update_actions_f4_u2_and_agent_turn_gate() -> None:
    """v7.3: DiversityBalancer, W6 container_fk forwarding, create/delete/state_transition, F4/U2 fixes, and agent-turn silent-skip gate."""
    # 1. DiversityBalancer deficit picking, personal multi-app world share, and distribution_coverage
    bal = DiversityBalancer()
    # Personal worlds start at 0% multi-app -> pick_native_app_count guarantees >= 2
    assert bal.pick_native_app_count(11, setting_kind="personal") >= 2
    bal.record_world("personal", 2)
    arches = bal.pick_archetypes(list(ALL_WORKFLOW_ARCHETYPES), 4, seed=7)
    assert len(arches) == 4 and len(set(arches)) == 4
    # 2. Build a synthetic world with collection_membership (W6), create, delete, state_transition, and negative missing_capabilities
    owner = OwnerProfileIR(
        name="Maya Lin", email="maya.lin@mail-example.org", handle="mlin", role="shopper", timezone="UTC"
    )
    world = WorldIR(
        world_id="v73_unit_world",
        domain="home_wishlist",
        domain_tags=("consumer_everyday",),
        world_now="2025-05-01T10:00:00+00:00",
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        owner_profile=owner,
        world_lexicon=WorldLexiconIR(
            missing_capabilities=("no built-in price tracking or alerts",),
        ),
        apps=[
            AppIR(
                name="gift_box",
                description="Personal wishlist and gift registry manager.",
                tables=[
                    TableIR(
                        name="wishlists",
                        primary_key="list_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="list_id", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="budget_usd", col_type="int"),
                        ],
                        seed_rows=[
                            {
                                "list_id": "WL-1",
                                "owner_email": owner.email,
                                "title": "Birthday Gifts",
                                "budget_usd": 200,
                            },
                            {
                                "list_id": "WL-2",
                                "owner_email": owner.email,
                                "title": "Holiday Gifts",
                                "budget_usd": 350,
                            },
                            {
                                "list_id": "WL-3",
                                "owner_email": owner.email,
                                "title": "Housewarming",
                                "budget_usd": 150,
                            },
                        ],
                    ),
                    TableIR(
                        name="gift_items",
                        primary_key="item_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="item_id", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="item_name", col_type="str"),
                            ColumnIR(name="price_usd", col_type="int"),
                            ColumnIR(name="status", col_type="enum", enum_values=("planned", "reserved", "bought")),
                        ],
                        seed_rows=[
                            {
                                "item_id": "GI-1",
                                "owner_email": owner.email,
                                "item_name": "Flexible TPU 95A",
                                "price_usd": 45,
                                "status": "planned",
                            },
                            {
                                "item_id": "GI-2",
                                "owner_email": owner.email,
                                "item_name": "Ceramic Pour Over",
                                "price_usd": 65,
                                "status": "planned",
                            },
                            {
                                "item_id": "GI-3",
                                "owner_email": owner.email,
                                "item_name": "Linen Table Runner",
                                "price_usd": 35,
                                "status": "bought",
                            },
                        ],
                    ),
                    TableIR(
                        name="wishlist_links",
                        primary_key="link_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="link_id", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="list_id", col_type="str", foreign_key="wishlists.list_id"),
                            ColumnIR(name="item_id", col_type="str", foreign_key="gift_items.item_id"),
                        ],
                        seed_rows=[
                            {"link_id": "LK-1", "owner_email": owner.email, "list_id": "WL-1", "item_id": "GI-1"},
                            {"link_id": "LK-2", "owner_email": owner.email, "list_id": "WL-1", "item_id": "GI-2"},
                            {"link_id": "LK-3", "owner_email": owner.email, "list_id": "WL-2", "item_id": "GI-3"},
                        ],
                    ),
                ],
                state_machines=[
                    StateMachineIR(
                        name="gift_status_sm",
                        table="gift_items",
                        status_column="status",
                        states=("planned", "reserved", "bought"),
                        initial_states=("planned",),
                        terminal_states=("bought",),
                        transitions=[
                            TransitionRule(from_state="planned", to_state="reserved", action_name="reserve"),
                            TransitionRule(from_state="reserved", to_state="bought", action_name="mark_bought"),
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", table="", requires_auth=False),
                    EndpointIR(name="list_items", kind="list_paginated", table="gift_items"),
                    EndpointIR(
                        name="create_item",
                        kind="create",
                        table="gift_items",
                        required_fields=("item_name", "price_usd"),
                        writable_fields=("item_name", "price_usd"),
                    ),
                    EndpointIR(
                        name="delete_item",
                        kind="delete",
                        table="gift_items",
                        required_fields=("item_id",),
                    ),
                    EndpointIR(
                        name="transition_item",
                        kind="state_transition",
                        table="gift_items",
                        state_machine="gift_status_sm",
                    ),
                    EndpointIR(
                        name="list_wishlist_items",
                        kind="collection_membership",
                        table="wishlist_links",
                        membership_spec=CollectionMembershipSpec(
                            table="wishlist_links",
                            action="list",
                            container_fk="list_id",
                            member_fk="item_id",
                        ),
                    ),
                    EndpointIR(
                        name="add_wishlist_item",
                        kind="collection_membership",
                        table="wishlist_links",
                        membership_spec=CollectionMembershipSpec(
                            table="wishlist_links",
                            action="add",
                            container_fk="list_id",
                            member_fk="item_id",
                        ),
                    ),
                ],
            )
        ],
    )

    # 3. W6_container_lifecycle: top-level container_fk forwarded into scan_all fkw
    w6_plan = TaskPlanIR(
        plan_id="w6_top_fk",
        archetype="W6_container_lifecycle",
        complexity_tier="single_write",
        primary_apps=("gift_box",),
        target_table="wishlist_links",
        target_pk="LK-1",
        summary_goal="Check items in wishlist WL-1 and add GI-3 to wishlist WL-1.",
        steps=(
            PlanStepIR(
                step_id="s1",
                op="scan_all",
                app="gift_box",
                endpoint="list_wishlist_items",
                table="wishlist_links",
                params={"out_var": "cur", "list_id": "WL-1"},
            ),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="gift_box",
                endpoint="add_wishlist_item",
                table="wishlist_links",
                params={"static_args": {"list_id": "WL-1", "item_id": "GI-3"}, "out_var": "added"},
            ),
            PlanStepIR(step_id="s3", op="complete", params={"status": "success"}),
        ),
    )
    w6_base = compile_task_plan(world, w6_plan)
    assert w6_base.verifier.expected_db_diff.get("gift_box.wishlist_links")

    # 4. Non-update actions: create, delete, state_transition pass compile_task_plan, apply_perturbations, and ProofGate
    create_plan = TaskPlanIR(
        plan_id="create_item_plan",
        archetype="W2_paginated_scan_batch",
        complexity_tier="single_write",
        primary_apps=("gift_box",),
        target_table="gift_items",
        target_pk="GI-1",
        summary_goal="Create a new gift item named Cast Iron Skillet priced at 89.",
        steps=(
            PlanStepIR(
                step_id="s1",
                op="mutate",
                app="gift_box",
                endpoint="create_item",
                table="gift_items",
                params={"static_args": {"item_name": "Cast Iron Skillet", "price_usd": 89}, "out_var": "created"},
            ),
            PlanStepIR(step_id="s2", op="complete", params={"status": "success"}),
        ),
    )
    create_base = compile_task_plan(world, create_plan)
    assert create_base.target_context["mutate_ep_kind"] == "create"
    # Pure create rejects target-row-only ops like U1, but passes U4 and ProofGate cleanly!
    with pytest.raises(PerturbationConflictError):
        apply_perturbations(create_base, ("U1_db_entity_collision",), seed=1)
    create_u4 = apply_perturbations(create_base, ("U4_missing_write_param",), seed=2)
    assert run_proof_gate(create_u4).passed is True

    delete_plan = TaskPlanIR(
        plan_id="delete_item_plan",
        archetype="W2_paginated_scan_batch",
        complexity_tier="single_write",
        primary_apps=("gift_box",),
        target_table="gift_items",
        target_pk="GI-1",
        summary_goal="Delete the Flexible TPU 95A gift item.",
        steps=(
            PlanStepIR(
                step_id="s1",
                op="scan_all",
                app="gift_box",
                endpoint="list_items",
                table="gift_items",
                params={"out_var": "items"},
            ),
            PlanStepIR(
                step_id="s2",
                op="filter",
                params={"in_var": "items", "out_var": "picked", "where": {"item_id": "GI-1"}},
            ),
            PlanStepIR(
                step_id="s3",
                op="mutate",
                app="gift_box",
                endpoint="delete_item",
                table="gift_items",
                params={
                    "in_var": "picked",
                    "row_arg_map": {"item_id": "item_id"},
                    "static_args": {},
                    "out_var": "del_out",
                },
            ),
            PlanStepIR(step_id="s4", op="complete", params={"status": "success"}),
        ),
    )
    delete_base = compile_task_plan(world, delete_plan)
    assert delete_base.verifier.expected_db_diff["gift_box.gift_items"]["GI-1"] == {"__deleted__": True}
    delete_clean = apply_perturbations(delete_base, (), seed=3)
    assert run_proof_gate(delete_clean).passed is True

    st_plan = TaskPlanIR(
        plan_id="st_item_plan",
        archetype="W2_paginated_scan_batch",
        complexity_tier="single_write",
        primary_apps=("gift_box",),
        target_table="gift_items",
        target_pk="GI-1",
        summary_goal="Reserve the Flexible TPU 95A gift item.",
        steps=(
            PlanStepIR(
                step_id="s1",
                op="scan_all",
                app="gift_box",
                endpoint="list_items",
                table="gift_items",
                params={"out_var": "items"},
            ),
            PlanStepIR(
                step_id="s2",
                op="filter",
                params={"in_var": "items", "out_var": "picked", "where": {"item_id": "GI-1"}},
            ),
            PlanStepIR(
                step_id="s3",
                op="mutate",
                app="gift_box",
                endpoint="transition_item",
                table="gift_items",
                params={
                    "in_var": "picked",
                    "row_arg_map": {"item_id": "item_id"},
                    "static_args": {"action_name": "reserve"},
                    "out_var": "st_out",
                },
            ),
            PlanStepIR(step_id="s4", op="complete", params={"status": "success"}),
        ),
    )
    st_base = compile_task_plan(world, st_plan)
    st_clean = apply_perturbations(st_base, (), seed=4)
    assert run_proof_gate(st_clean).passed is True

    # 5. _apply_f4 sanitizes negative missing_capabilities ("no built-in...") into clean affirmative fallback
    f4_task = apply_perturbations(st_base, ("F4_missing_api_capability_pivot",), seed=5)
    f4_intent = next(
        i for i in f4_task.coarse_prompt.constraint_intents if i.get("kind") == "missing_capability_request"
    )
    assert not str(f4_intent["capability"]).lower().startswith(("no ", "not ", "cannot ", "without ", "missing "))
    assert run_proof_gate(f4_task).passed is True

    # 6. _apply_u2 replaces full unique label ("Flexible TPU 95A") with partial clue ("Flexible") in goal_action and adds full label + remainder to leak tokens
    u2_task = apply_perturbations(st_base, ("U2_cross_app_partial_ref",), seed=6)
    assert "Flexible TPU 95A" not in u2_task.coarse_prompt.goal_action
    assert "Flexible" in u2_task.coarse_prompt.goal_action
    assert "Flexible TPU 95A" in u2_task.forbidden_leak_tokens
    assert "TPU 95A" in u2_task.forbidden_leak_tokens
    assert "Flexible TPU 95A" not in u2_task.coarse_prompt.target_surface_terms
    assert "Flexible" in u2_task.coarse_prompt.target_surface_terms

    # 7. Audit distribution_coverage & batch compositional combos
    audit = audit_dataset_diversity([create_u4, delete_clean, st_clean, f4_task, u2_task])
    dc = audit["distribution_coverage"]
    assert (
        "domain_category" in dc
        and "mutate_action_kind" in dc
        and "multi_app_personal_share" in dc
        and "supervisor_details_share" in dc
    )
    assert dc["mutate_action_kind"]["create"]["actual_count"] == 1
    assert dc["mutate_action_kind"]["delete"]["actual_count"] == 1
    assert dc["mutate_action_kind"]["state_transition"]["actual_count"] == 3
    # Batch compositional combos include ("F6_wrong_user_fact", "U4_missing_write_param")
    st_base.target_context["is_batch"] = True
    batch_comp = sample_op_combos_for_category(st_base, "compositional", seed=9)
    assert ("F6_wrong_user_fact", "U4_missing_write_param") in batch_comp

    # 8. DecisionGate.validate_agent_turn catches silent-skip complete_task at default reject_threshold=0.45
    class _SilentSkipGate(DecisionGate):
        def __init__(self) -> None:
            super().__init__(decisions_url="http://mock.local/decisions", model="liquid/d1.3-ultra", api_key="TEST")

        def _post_decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
            assert "silently skipping" in payload["questions"]["sound_question_or_completion"]["instructions"]
            return {
                "answers": {
                    "no_premature_or_blind_mutation": {"noul": 0.90},
                    "sound_question_or_completion": {"noul": 0.40},  # < 0.45 -> reject! (would have passed at 0.35)
                    "no_unprinted_inspection": {"noul": 0.95},
                },
                "usage": {"input_tokens": 120, "cost": 0.000005},
            }

    gate = _SilentSkipGate()
    rep = gate.validate_agent_turn(
        task_id="c4_silent_skip",
        prompt="Rename job J-1 as long as estimated minutes is under 98.",
        recent_messages=[{"role": "user", "content": "Observed estimatedMinutes=140"}],
        assistant_turn="Did NOT rename J-1 because estimated minutes is 140.",
        code="apis.supervisor.complete_task(status='success')",
    )
    assert rep.verdict == "reject"
    assert "sound_question_or_completion" in rep.failed_checks


def test_v74_world_expansion_rotation_lexicon_and_chronology() -> None:
    """Fix 1 & Fix 4: expand_world_rows rotates across all seed rows, uses record_titles, avoids corporate suffixes, and clamps chronology."""
    world = WorldIR(
        world_id="w_v74_expand",
        domain="trail_camp_gear",
        domain_tags=("outdoor", "gear"),
        world_now="2025-05-10T12:00:00+00:00",
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        owner_profile=OwnerProfileIR(
            name="Maya Lin", email="maya@example.com", handle="maya_lin", role="hiker", timezone="America/Los_Angeles"
        ),
        persona_card=WorldPersonaCard(setting_kind="personal"),
        world_lexicon=WorldLexiconIR(
            record_titles=(
                "Alpine Tent Check",
                "Camp Stove Tune-Up",
                "River Filter Rinse",
                "Trail First-Aid Refill",
                "Sleeping Pad Patch",
                "Headlamp Battery Swap",
            ),
        ),
        apps=[
            AppIR(
                name="gear_log",
                description="Track personal camping gear checks.",
                domain_tags=("outdoor",),
                requires_login=False,
                tables=[
                    TableIR(
                        name="gear_checks",
                        primary_key="check_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="check_id", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="zone", col_type="str"),
                            ColumnIR(name="weight_g", col_type="int"),
                            ColumnIR(name="created_at", col_type="datetime"),
                            ColumnIR(name="updated_at", col_type="datetime"),
                            ColumnIR(name="scheduled_at", col_type="datetime"),
                        ],
                        seed_rows=[
                            {
                                "check_id": "CK-1",
                                "owner_email": "maya@example.com",
                                "title": "Ridge Pole Inspection",
                                "zone": "north_shelf",
                                "weight_g": 450,
                                # Intentionally broken chronology on initial seed row: updated_at > scheduled_at & > world_now
                                "created_at": "2025-05-12T10:00:00+00:00",
                                "updated_at": "2025-05-11T10:00:00+00:00",
                                "scheduled_at": "2025-05-09T08:00:00+00:00",
                            },
                            {
                                "check_id": "CK-2",
                                "owner_email": "maya@example.com",
                                "title": "Canister Valve Test",
                                "zone": "garage_bin",
                                "weight_g": 210,
                                "created_at": "2025-05-01T09:00:00+00:00",
                                "updated_at": "2025-05-05T10:00:00+00:00",
                                "scheduled_at": "2025-05-04T08:00:00+00:00",
                            },
                            {
                                "check_id": "CK-3",
                                "owner_email": "maya@example.com",
                                "title": "Rainfly Seam Seal",
                                "zone": "closet_rack",
                                "weight_g": 320,
                                "created_at": "2025-05-02T09:00:00+00:00",
                                "updated_at": "2025-05-03T10:00:00+00:00",
                                "scheduled_at": "2025-05-15T08:00:00+00:00",
                            },
                            {
                                "check_id": "CK-4",
                                "owner_email": "maya@example.com",
                                "title": "Lantern Wick Trim",
                                "zone": "patio_crate",
                                "weight_g": 180,
                                "created_at": "2025-05-03T09:00:00+00:00",
                                "updated_at": "2025-05-04T10:00:00+00:00",
                                "scheduled_at": "2025-05-18T08:00:00+00:00",
                            },
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="list_checks", kind="list_paginated", table="gear_checks", requires_auth=False),
                    EndpointIR(
                        name="update_check",
                        kind="update",
                        table="gear_checks",
                        requires_auth=False,
                        writable_fields=["title", "weight_g"],
                    ),
                ],
            )
        ],
    )

    expanded = expand_world_rows(world, seed=11, min_rows=14, max_rows=14)
    rows = expanded.apps[0].tables[0].seed_rows
    assert len(rows) == 14

    # 1. Rotation across ALL 4 seed rows (zones should include all 4 original zones roughly evenly)
    zones = {r["zone"] for r in rows}
    assert zones == {"north_shelf", "garage_bin", "closet_rack", "patio_crate"}

    # 2. Column-local natural title variations with ZERO corporate suffix spam and ZERO cross-column lexicon leakage
    titles = [str(r["title"]) for r in rows]
    assert len(set(titles)) == len(rows)
    banned_quals = {"Metro", "Prime", "Express", "Core", "Direct", "Select", "Annex", "Lower", "Upper"}
    assert not (banned_quals & set(_NATURAL_QUALIFIERS))
    for t in titles:
        assert not any(f" {q}" in t for q in banned_quals), f"Unexpected corporate suffix in {t!r}"

    # 3. Zero chronological or historical-after-now violations across all seed + expanded rows
    rep = validate_world_ir(expanded)
    chrono_issues = [
        i for i in rep.issues if i.code in ("CHRONOLOGICAL_ORDER_VIOLATION", "HISTORICAL_DATE_AFTER_WORLD_NOW")
    ]
    assert not chrono_issues, f"Chronology issues remained: {chrono_issues}"


def test_v74_task_plan_wrong_label_rejection_and_target_entity_kind() -> None:
    """Fix 2: compile_task_plan rejects wrong-row label in summary_goal and passes target_entity_kind to Call A."""
    world = WorldIR(
        world_id="w_v74_lbl",
        domain="camp_checks",
        domain_tags=("parks",),
        world_now="2025-05-10T12:00:00+00:00",
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        owner_profile=OwnerProfileIR(
            name="Sam Rivera", email="sam@example.com", handle="sam_rivera", role="ranger", timezone="America/Denver"
        ),
        persona_card=WorldPersonaCard(setting_kind="work"),
        apps=[
            AppIR(
                name="ranger_ops",
                description="Campground safety checks.",
                requires_login=False,
                tables=[
                    TableIR(
                        name="safety_checks",
                        primary_key="check_id",
                        columns=[
                            ColumnIR(name="check_id", col_type="str"),
                            ColumnIR(name="label", col_type="str"),
                            ColumnIR(name="score", col_type="int"),
                        ],
                        seed_rows=[
                            {"check_id": "CHK-1", "label": "Spring fire-ring audit", "score": 80},
                            {"check_id": "CHK-2", "label": "Pre-arrival safety sweep", "score": 70},
                            {"check_id": "CHK-3", "label": "Trailhead signage review", "score": 90},
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="list_checks", kind="list_paginated", table="safety_checks", requires_auth=False),
                    EndpointIR(
                        name="update_check",
                        kind="update",
                        table="safety_checks",
                        requires_auth=False,
                        writable_fields=["score"],
                    ),
                ],
            )
        ],
    )

    bad_plan = TaskPlanIR(
        plan_id="wrong_lbl",
        archetype="W2_paginated_scan_batch",
        complexity_tier="single_write",
        primary_apps=("ranger_ops",),
        target_table="safety_checks",
        target_pk="CHK-2",
        summary_goal="Update the Spring fire-ring audit check score to 95.",
        steps=(
            PlanStepIR(
                step_id="s1",
                op="scan_all",
                app="ranger_ops",
                endpoint="list_checks",
                table="safety_checks",
                params={"out_var": "rows"},
            ),
            PlanStepIR(
                step_id="s2",
                op="filter",
                params={"in_var": "rows", "out_var": "picked", "where": {"check_id": "CHK-2"}},
            ),
            PlanStepIR(
                step_id="s3",
                op="mutate",
                app="ranger_ops",
                endpoint="update_check",
                table="safety_checks",
                params={"in_var": "picked", "row_arg_map": {"check_id": "check_id"}, "static_args": {"score": 95}},
            ),
            PlanStepIR(step_id="s4", op="complete", params={"status": "success"}),
        ),
    )
    with pytest.raises(WorkflowCompileError, match="wrong safety_checks label"):
        compile_task_plan(world, bad_plan)

    good_plan = bad_plan.model_copy(
        update={"plan_id": "good_lbl", "summary_goal": "Update the Pre-arrival safety sweep check score to 95."}
    )
    compiled = compile_task_plan(world, good_plan)
    assert compiled.coarse_prompt.natural_target_hints.get("target_entity_kind") == "safety checks"

    perturbed = apply_perturbations(compiled, (), seed=2)
    assert perturbed.coarse_prompt.natural_target_hints.get("target_entity_kind") == "safety checks"

    seen_payloads: list[dict[str, Any]] = []

    class _CapClient:
        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], ChatResult]:
            del kwargs
            seen_payloads.append(json.loads(messages[-1]["content"]))
            return {"prompt": "Please update the Pre-arrival safety sweep score to 95."}, ChatResult(content="{}")

    author_turn1_prompt(perturbed.coarse_prompt, _CapClient())  # type: ignore[arg-type]
    assert seen_payloads[0].get("target_entity_kind") == "safety checks"


def test_v74_domains_recategorized_out_of_consumer_everyday() -> None:
    """Fix 3: municipal_parks_campground_permits and university_course_advising belong in civic_education."""
    data = json.loads(DEFAULT_DOMAINS_PATH.read_text(encoding="utf-8"))
    by_id = {d["domain_id"]: d["category"] for d in data["train"]}
    assert by_id["municipal_parks_campground_permits"] == "civic_education"
    assert by_id["university_course_advising"] == "civic_education"


def test_v74_plan_prompt_examples_and_smart_action_pairing() -> None:
    """Fix 5: _PLAN_SYSTEM_PROMPT includes create & collection_membership examples."""
    assert "Canonical create example:" in _PLAN_SYSTEM_PROMPT
    assert "in_var:null" in _PLAN_SYSTEM_PROMPT
    assert "Canonical collection_membership example:" in _PLAN_SYSTEM_PROMPT
    assert "container_fk" in _PLAN_SYSTEM_PROMPT


def test_v74_f2_excludes_state_machine_status_on_state_transition() -> None:
    """Fix 6: _apply_f2 rejects state_machine.status_column on state_transition tasks, but allows separate folder/queue columns."""

    def _make_st_world(*, with_folder: bool) -> WorldIR:
        cols = [
            ColumnIR(name="req_id", col_type="str"),
            ColumnIR(name="title", col_type="str"),
            ColumnIR(name="status", col_type="enum", enum_values=["requested", "approved", "archived"]),
        ]
        if with_folder:
            cols.append(ColumnIR(name="folder", col_type="enum", enum_values=["inbox", "archive", "triage"]))
        rows = [
            {
                "req_id": "R-1",
                "title": "Camera Loan",
                "status": "requested",
                **({"folder": "inbox"} if with_folder else {}),
            },
            {
                "req_id": "R-2",
                "title": "Tripod Loan",
                "status": "requested",
                **({"folder": "inbox"} if with_folder else {}),
            },
            {
                "req_id": "R-3",
                "title": "Mic Loan",
                "status": "approved",
                **({"folder": "inbox"} if with_folder else {}),
            },
        ]
        return WorldIR(
            world_id="w_v74_f2",
            domain="gear_loans",
            domain_tags=("gear",),
            world_now="2025-05-10T12:00:00+00:00",
            response_dialect="bare_list_dict",
            error_dialect="helpful_hint",
            api_messiness="clean",
            page_size=5,
            naming_style="snake_case",
            id_style="prefixed",
            owner_profile=OwnerProfileIR(
                name="Alex Kim",
                email="alex@example.com",
                handle="alex_kim",
                role="coordinator",
                timezone="America/New_York",
            ),
            persona_card=WorldPersonaCard(setting_kind="work"),
            apps=[
                AppIR(
                    name="loan_desk",
                    description="Equipment loan requests.",
                    requires_login=False,
                    tables=[TableIR(name="loan_requests", primary_key="req_id", columns=cols, seed_rows=rows)],
                    state_machines=[
                        StateMachineIR(
                            name="loan_sm",
                            table="loan_requests",
                            status_column="status",
                            states=["requested", "approved", "archived"],
                            initial_states=["requested"],
                            terminal_states=["approved", "archived"],
                            transitions=[
                                TransitionRule(from_state="requested", to_state="approved", action_name="approve")
                            ],
                        )
                    ],
                    endpoints=[
                        EndpointIR(
                            name="list_requests", kind="list_paginated", table="loan_requests", requires_auth=False
                        ),
                        EndpointIR(
                            name="transition_request",
                            kind="state_transition",
                            table="loan_requests",
                            requires_auth=False,
                            state_machine="loan_sm",
                        ),
                    ],
                )
            ],
        )

    plan = TaskPlanIR(
        plan_id="st_f2",
        archetype="W2_paginated_scan_batch",
        complexity_tier="single_write",
        primary_apps=("loan_desk",),
        target_table="loan_requests",
        target_pk="R-1",
        summary_goal="Approve the Camera Loan request.",
        steps=(
            PlanStepIR(
                step_id="s1",
                op="scan_all",
                app="loan_desk",
                endpoint="list_requests",
                table="loan_requests",
                params={"out_var": "rows"},
            ),
            PlanStepIR(
                step_id="s2", op="filter", params={"in_var": "rows", "out_var": "picked", "where": {"req_id": "R-1"}}
            ),
            PlanStepIR(
                step_id="s3",
                op="mutate",
                app="loan_desk",
                endpoint="transition_request",
                table="loan_requests",
                params={
                    "in_var": "picked",
                    "row_arg_map": {"req_id": "req_id"},
                    "static_args": {"action_name": "approve"},
                },
            ),
            PlanStepIR(step_id="s4", op="complete", params={"status": "success"}),
        ),
    )

    # Without a separate folder/queue column, F2 must refuse to perturb state_machine.status_column
    base_no_folder = compile_task_plan(_make_st_world(with_folder=False), plan)
    with pytest.raises(PerturbationConflictError):
        apply_perturbations(base_no_folder, ("F2_wrong_timeframe_or_relocated",), seed=3)

    # With a separate folder column, F2 succeeds using 'folder' (never 'status')
    base_with_folder = compile_task_plan(_make_st_world(with_folder=True), plan)
    f2_task = apply_perturbations(base_with_folder, ("F2_wrong_timeframe_or_relocated",), seed=3)
    assert "folder" in f2_task.perturbation.affected_fields
    assert "status" not in f2_task.perturbation.affected_fields


def test_v74_implicit_threshold_belief_phrasing() -> None:
    """Fix 7: implicit confirm_if_metric_gte uses user-belief phrasing without 'as long as'; explicit stays conditional."""
    assert "NEVER as a conditional skip clause like 'go ahead as long as...'" in _CALL_A_SYSTEM_PROMPT

    coarse_imp = CoarsePromptSpec(
        task_id="t_imp",
        world_id="w_imp",
        archetype="W2_paginated_scan_batch",
        goal_action="Refuel kit 11.",
        confirmation_mode="c1_approve",
        constraint_intents=[
            {
                "kind": "confirm_if_metric_gte",
                "metric": "fuel grams",
                "threshold": "110",
                "pk_field": "kit id",
                "confirmation_style": "implicit",
            }
        ],
    )
    p_imp = author_turn1_prompt(coarse_imp, client=None)
    assert "should still be under 110" in p_imp.lower()
    assert "as long as" not in p_imp.lower()
    assert "check with me" not in p_imp.lower()

    coarse_exp = coarse_imp.model_copy(
        update={
            "task_id": "t_exp",
            "constraint_intents": [{**coarse_imp.constraint_intents[0], "confirmation_style": "explicit"}],
        }
    )
    p_exp = author_turn1_prompt(coarse_exp, client=None)
    assert "check with me" in p_exp.lower()
