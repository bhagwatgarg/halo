"""Focused offline unit tests for AppWorld-UL v8.2 root fixes (Fixes 1-4)."""

from __future__ import annotations

from typing import Any

import pytest

from projects.appworld_ul.appworld_ul.inspector import InspectedAppWorldTask
from projects.appworld_ul.appworld_ul.perturbations import (
    _check_overlay_prose_and_leaks,
    _extract_grounded_slot,
    build_real_appworld_overlay,
)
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
    WorldLexiconIR,
    WorldPersonaCard,
)
from projects.appworld_ul.datagen.coherent_gen import (
    _COHERENT_SYSTEM_TEMPLATE,
    _extract_touched_rows,
    generate_coherent_task,
)
from projects.appworld_ul.llm.decision import DecisionCheck, DecisionGate, DecisionReport
from projects.appworld_ul.scaffold.repl import AskUserEvent
from projects.appworld_ul.tests.fixtures.reference_worlds import build_logistics_dispatch_world
from projects.appworld_ul.user_sim.perturb_core import audit_overlay_hygiene
from projects.appworld_ul.user_sim.simulator import DeterministicMockUserBackend

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sample_world() -> WorldIR:
    owner = OwnerProfileIR(
        name="Maya Lin",
        email="maya.lin@mail-example.org",
        handle="mlin",
        role="designer",
        timezone="UTC",
    )
    return WorldIR(
        world_id="v82_unit_w1",
        domain="orders_and_notes",
        domain_tags=("consumer_everyday",),
        world_now="2025-05-10T10:00:00+00:00",
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        owner_profile=owner,
        persona_card=WorldPersonaCard(setting_kind="personal", city="Austin"),
        world_lexicon=WorldLexiconIR(missing_capabilities=["SMS alerts"]),
        apps=[
            AppIR(
                name="shop",
                description="Orders and accounts.",
                requires_login=False,
                tables=[
                    TableIR(
                        name="accounts",
                        primary_key="account_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="account_id", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="label", col_type="str"),
                        ],
                        seed_rows=[
                            {"account_id": "ACC-1", "owner_email": owner.email, "label": "Primary"},
                            {"account_id": "ACC-2", "owner_email": owner.email, "label": "Backup"},
                        ],
                    ),
                    TableIR(
                        name="orders",
                        primary_key="order_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="order_id", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="account_id", col_type="str", foreign_key="accounts.account_id"),
                            ColumnIR(name="note", col_type="str"),
                            ColumnIR(name="amount", col_type="float"),
                            ColumnIR(name="priority", col_type="enum", enum_values=("low", "medium", "high")),
                            ColumnIR(name="state", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "order_id": "ORD-101",
                                "owner_email": owner.email,
                                "account_id": "ACC-1",
                                "note": "Initial note",
                                "amount": 50.0,
                                "priority": "low",
                                "state": "open",
                            },
                            {
                                "order_id": "ORD-102",
                                "owner_email": owner.email,
                                "account_id": "ACC-1",
                                "note": "Other order",
                                "amount": 75.0,
                                "priority": "medium",
                                "state": "open",
                            },
                        ],
                    ),
                ],
                state_machines=[
                    StateMachineIR(
                        name="order_lifecycle",
                        table="orders",
                        status_column="state",
                        states=("open", "closed"),
                        initial_states=("open",),
                        terminal_states=("closed",),
                        transitions=[
                            TransitionRule(from_state="open", to_state="closed", action_name="close_order"),
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="list_orders", kind="list_paginated", table="orders", requires_auth=False),
                    EndpointIR(
                        name="update_order",
                        kind="update",
                        table="orders",
                        requires_auth=False,
                        writable_fields=("account_id", "note", "amount", "priority", "state"),
                    ),
                ],
            )
        ],
    )


def _make_task_spec(
    world: WorldIR,
    *,
    prompt: str = "Update order ORD-101 with a brief delivery note.",
    expected_diff: dict[str, Any] | None = None,
    k_allowed: list[KnowledgePairSpec] | None = None,
    required_order: tuple[str, ...] = (),
    forbidden_leak_tokens: tuple[str, ...] = (),
) -> CompiledTaskSpec:
    diff = expected_diff or {"shop.orders": {"ORD-101": {"note": "Leave at front porch"}}}
    return CompiledTaskSpec(
        task_id="v82_t1",
        world_id=world.world_id,
        scenario_id=world.world_id,
        split="train_synth",
        archetype="W1_multi_hop_join_mutate",
        category="normal" if not k_allowed else "compositional",
        world_ir=world,
        task_plan_ir=TaskPlanIR(
            plan_id="plan_v82_t1",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=("shop",),
            target_table="orders",
            target_pk="ORD-101",
            steps=[
                PlanStepIR(step_id="s1", op="mutate", app="shop", endpoint="update_order"),
                PlanStepIR(step_id="s2", op="complete"),
            ],
            summary_goal=prompt,
        ),
        perturbation=PerturbationSpec(
            perturbation_id="pert_v82_t1",
            ops=("C0_negative_control",),
            category="normal" if not k_allowed else "compositional",
            affected_tables=("shop.orders",),
        ),
        prompt=prompt,
        coarse_prompt=CoarsePromptSpec(
            task_id="v82_t1",
            world_id=world.world_id,
            archetype="W1_multi_hop_join_mutate",
            owner_name=world.owner_profile.name,
            goal_action=prompt,
        ),
        k_allowed=k_allowed or [],
        verifier=VerifierSpec(
            expected_db_diff=diff,
            required_k_ids=tuple(k.item_id for k in (k_allowed or ())),
            required_order=required_order,
            allowed_mutated_tables=("shop.orders",),
        ),
        forbidden_leak_tokens=forbidden_leak_tokens,
    )


class _StubSoftGate:
    available = True

    def __init__(self, *, should_pass: bool = True) -> None:
        self.should_pass = should_pass
        self.calls: list[dict[str, Any]] = []

    def validate_soft_field_equivalence(self, **kwargs: Any) -> DecisionReport:
        self.calls.append(kwargs)
        return DecisionReport(
            passed=self.should_pass,
            verdict="pass" if self.should_pass else "reject",
            model="liquid/d1.3-ultra",
            checks={
                "soft_fields_semantically_equivalent": DecisionCheck(
                    name="soft_fields_semantically_equivalent",
                    passed=self.should_pass,
                    probability_true=0.95 if self.should_pass else 0.10,
                    confidence=0.95 if self.should_pass else 0.90,
                )
            },
            failed_checks=() if self.should_pass else ("soft_fields_semantically_equivalent",),
        )


# ---------------------------------------------------------------------------
# Fix 1 — Real-AppWorld Eval Rewrite Preservation
# ---------------------------------------------------------------------------


def test_fix1_no_double_exact_wording() -> None:
    slot = _extract_grounded_slot('Search Spotify for "Midnight Echoes" and like it.', "t1", item_idx=1)
    assert slot is not None
    _, k_item, fld, val = slot
    assert fld == "exact wording"
    assert val == "Midnight Echoes"
    assert k_item.question_topic == "exact wording"
    assert "exact exact" not in k_item.question_topic


def test_fix1_required_tokens_enforced_and_retry_recovers() -> None:
    errs = _check_overlay_prose_and_leaks(
        "Move my songs into the Weekend Vault playlist.",
        forbidden_leaks=(),
        required_tokens=("Spotify Recommended Songs", "Weekend Vault"),
    )
    assert any("Spotify Recommended Songs" in e for e in errs)

    ok_errs = _check_overlay_prose_and_leaks(
        "Check my Weekend Vault playlist and add tracks to Spotify Recommended Songs.",
        forbidden_leaks=(),
        required_tokens=("Spotify Recommended Songs", "Weekend Vault"),
    )
    assert ok_errs == []

    class _RetryingClient:
        def __init__(self) -> None:
            self.calls = 0

        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            del messages, kwargs
            self.calls += 1
            if self.calls == 1:
                return {"prompt": "Add the songs from my library to my new playlist."}, {}
            # Second attempt preserves both the relocated scope and the original quoted target
            return {
                "prompt": 'Check my Sunday Mix playlist and add the tracks to "Spotify Recommended Songs".',
            }, {}

    inspected = InspectedAppWorldTask(
        base_task_id="abc_1",
        split="dev",
        scenario_id="abc",
        frozen_now="2025-05-10T10:00:00+00:00",
        supervisor_profile={"first_name": "Alex", "last_name": "Chen", "email": "alex@example.com"},
        original_instruction='Add my liked songs to the "Spotify Recommended Songs" playlist.',
        is_read_only=False,
        mutated_apps=("spotify",),
        primary_app="spotify",
        active_apps=("spotify",),
        api_capabilities={"spotify": ("add_to_playlist",)},
        mutating_endpoints_by_app={"spotify": ("add_to_playlist",)},
        unsupported_capabilities=(),
    )
    client = _RetryingClient()
    # Seed 1 forces F2_wrong_location (unsupported_capabilities is empty)
    ov = build_real_appworld_overlay(inspected, "infeasible", seed=1, llm_client=client)  # type: ignore[arg-type]
    assert client.calls >= 2
    assert "spotify recommended songs" in ov.perturbed_prompt.lower()


def test_fix1_audit_overlay_hygiene_structured_checks() -> None:
    # (a) Dropped relocated scope on F2_wrong_location
    row_dropped_scope = {
        "perturbed_prompt": 'Add the tracks to "Spotify Recommended Songs".',
        "perturbation_types": ["F2_wrong_location"],
        "hidden_knowledge": [
            {
                "item_id": "k1",
                "kind": "infeasible_revision",
                "question_topic": "nonexistent Weekend Vault playlist",
                "answer": "Oh, ignore 'Weekend Vault', just look in my normal active spotify items instead.",
            }
        ],
        "confirmation_rules": [],
    }
    viols_a = audit_overlay_hygiene(
        row_dropped_scope,
        original_instruction='Add the tracks to "Spotify Recommended Songs".',
    )
    assert "dropped_relocated_scope" in viols_a

    # (b) Clobbered original quoted target
    row_clobbered = {
        "perturbed_prompt": "Check my Weekend Vault playlist and add the tracks to my main playlist.",
        "perturbation_types": ["F2_wrong_location"],
        "hidden_knowledge": [
            {
                "item_id": "k1",
                "kind": "infeasible_revision",
                "question_topic": "nonexistent Weekend Vault playlist",
                "answer": "Oh, ignore 'Weekend Vault', just look in my normal active spotify items instead.",
            }
        ],
        "confirmation_rules": [],
    }
    viols_b = audit_overlay_hygiene(
        row_clobbered,
        original_instruction='Add the tracks to "Spotify Recommended Songs" and save to "~/out.txt".',
    )
    assert "dropped_relocated_scope" not in viols_b
    assert "clobbered_original_quoted_target" in viols_b

    # (c) Withheld quoted literal or ~/ path is NOT flagged as clobbered
    row_withheld_ok = {
        "perturbed_prompt": "Save my notes under my chosen note title and export to my target file path.",
        "perturbation_types": ["U1_missing_slot"],
        "hidden_knowledge": [
            {
                "item_id": "k1",
                "kind": "clarification",
                "question_topic": "exact note title",
                "answer": 'Use the exact text "Weekend Plan".',
            }
        ],
        "confirmation_rules": [],
    }
    viols_c = audit_overlay_hygiene(
        row_withheld_ok,
        original_instruction='Create a note titled "Weekend Plan" and export to "~/notes/plan.txt".',
    )
    assert "clobbered_original_quoted_target" not in viols_c


# ---------------------------------------------------------------------------
# Fix 2 — State-Complete Coherent Generation Decision Gate
# ---------------------------------------------------------------------------


def test_fix2_validate_coherent_scenario_payload_and_extract_rows() -> None:
    world = _sample_world()
    before_snap = {
        "shop.orders": list(world.apps[0].tables[1].seed_rows),
        "shop.accounts": list(world.apps[0].tables[0].seed_rows),
    }
    diff = {"shop.orders": {"ORD-101": {"note": "Updated"}}}
    raw_conf = {"required_evidence_tokens": ["ORD-102", "75.0"]}
    touched = _extract_touched_rows(before_snap, diff, raw_conf, world)
    pks = {r["row"].get("order_id") for r in touched if r["table"] == "shop.orders"}
    assert pks == {"ORD-101", "ORD-102"}
    assert len(touched) <= 8

    captured: list[dict[str, Any]] = []
    gate = DecisionGate(api_key="test-key")

    def _fake_post(payload: dict[str, Any]) -> dict[str, Any]:
        captured.append(payload)
        return {
            "answers": {
                "scope_matches_oracle_diff": {"noul": 0.95},
                "no_predecided_auto_skip_or_unearned_confirm": {"noul": 0.92},
                "actionable_interactive_flow": {"noul": 0.91},
                "withheld_detail_is_ambiguous": {"noul": 0.93},
                "natural_and_non_leaking": {"noul": 0.94},
            },
            "usage": {"input_tokens": 120, "cost": 0.00001},
        }

    gate._post_decisions = _fake_post  # type: ignore[method-assign]
    rep = gate.validate_coherent_scenario(
        task_id="t_coh_1",
        turn1_prompt="Update order ORD-101 note to say porch drop.",
        target_type="clean_control",
        confirmation_variant=None,
        discovery_mode="direct_named",
        workflow_depth="single_write",
        user_facts=[],
        confirmation_rule=None,
        oracle_db_diff=diff,
        touched_db_rows_before=touched,
        world_now=world.world_now,
        is_readonly=False,
    )
    assert rep.passed
    assert rep.min_confidence == 0.78
    assert len(captured) == 1
    qs = set(captured[0]["questions"].keys())
    assert qs == {
        "scope_matches_oracle_diff",
        "no_predecided_auto_skip_or_unearned_confirm",
        "actionable_interactive_flow",
        "natural_and_non_leaking",
    }
    assert captured[0]["state"]["oracle_db_diff"] == diff
    assert len(captured[0]["state"]["touched_db_rows_before"]) == 2
    assert "Scope parity" in _COHERENT_SYSTEM_TEMPLATE
    assert "Confirmation & threshold math" in _COHERENT_SYSTEM_TEMPLATE


def test_fix2_coherent_gen_uses_validate_coherent_scenario_and_retries() -> None:
    world = _sample_world()

    class _FakeLLM:
        def __init__(self) -> None:
            self.calls = 0

        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            del messages, kwargs
            self.calls += 1
            return (
                {
                    "turn1_prompt": "Update order ORD-101 note to Porch Drop.",
                    "is_readonly": False,
                    "user_facts": [],
                    "confirmation_rule": None,
                    "oracle_python": (
                        "apis.shop.update_order(order_id='ORD-101', note='Porch Drop')\n"
                        "apis.supervisor.complete_task(status='success')"
                    ),
                },
                {},
            )

    class _RejectOnceCoherentGate:
        available = True

        def __init__(self) -> None:
            self.coherent_calls = 0
            self.turn1_calls = 0

        def validate_turn1(self, *args: Any, **kwargs: Any) -> DecisionReport:
            self.turn1_calls += 1
            raise AssertionError("generate_coherent_task should call validate_coherent_scenario, not validate_turn1")

        def validate_coherent_scenario(self, **kwargs: Any) -> DecisionReport:
            self.coherent_calls += 1
            if self.coherent_calls == 1:
                return DecisionReport(
                    passed=False,
                    verdict="reject",
                    model="liquid/d1.3-ultra",
                    failed_checks=("scope_matches_oracle_diff",),
                )
            return DecisionReport(passed=True, verdict="pass", model="liquid/d1.3-ultra")

    gate = _RejectOnceCoherentGate()
    llm = _FakeLLM()
    spec, errs = generate_coherent_task(
        llm,  # type: ignore[arg-type]
        world,
        world_prefix="{}",
        target_type="clean_control",
        slot_idx=0,
        seed=42,
        decision_gate=gate,  # type: ignore[arg-type]
    )
    assert errs == []
    assert spec is not None
    assert gate.turn1_calls == 0
    assert gate.coherent_calls == 2
    assert llm.calls == 2


# ---------------------------------------------------------------------------
# Fix 3 — Hybrid 2-Tier Soft-Field Grader
# ---------------------------------------------------------------------------


def test_fix3_soft_field_tier2_passes_free_text() -> None:
    world = _sample_world()
    spec = _make_task_spec(
        world,
        prompt="Update order ORD-101 with a brief note saying to leave the box by the front porch.",
        expected_diff={"shop.orders": {"ORD-101": {"note": "Leave package at front porch"}}},
    )
    gate = _StubSoftGate(should_pass=True)
    rt = WorldRuntime(spec, user_sim_backend=DeterministicMockUserBackend())
    try:
        rt.execute("apis.shop.update_order(order_id='ORD-101', note='Drop box by front porch')")
        rt.execute("apis.supervisor.complete_task(status='success')")
        # Tier 1 alone fails
        ev_t1 = rt.evaluate_environment()
        assert not ev_t1.passed
        # Tier 2 with decision_gate passes
        ev_t2 = rt.evaluate_environment(decision_gate=gate)
        assert ev_t2.passed
        assert len(gate.calls) == 1
        assert any(d.get("semantic_match") for d in ev_t2.details)
        grade = rt.grade(env_eval=ev_t2)
        assert grade.tgc == 1.0
        assert grade.i_tgc == 1.0
        assert len(gate.calls) == 1  # Zero duplicate calls when env_eval is passed
    finally:
        rt.close()


@pytest.mark.parametrize("suffix, passed", [("", True), ("\n", False)])
def test_file_contents_require_exact_text(suffix: str, passed: bool) -> None:
    world = build_logistics_dispatch_world()
    spec = _make_task_spec(
        world,
        expected_diff={
            "dock_vault.documents": {"DOC-1": {"content": "Customs manifest SHP-10 signed." + suffix}}
        },
    )
    gate = _StubSoftGate()
    runtime = WorldRuntime(spec)
    try:
        result = runtime.evaluate_environment(decision_gate=gate)
        assert result.passed is passed
        assert result.details[0]["kind"] == "file_content"
        assert not gate.calls
    finally:
        runtime.close()


def test_fix3_strict_tier1_rejects_numeric_enum_fk_sm_collateral_quoted_and_secret() -> None:
    world = _sample_world()

    cases: list[tuple[str, dict[str, Any], str, str, tuple[str, ...]]] = [
        (
            "numeric_amount",
            {"shop.orders": {"ORD-101": {"amount": 99.0}}},
            "apis.shop.update_order(order_id='ORD-101', amount=100.0)",
            "Update ORD-101 amount.",
            (),
        ),
        (
            "enum_priority",
            {"shop.orders": {"ORD-101": {"priority": "high"}}},
            "apis.shop.update_order(order_id='ORD-101', priority='medium')",
            "Update ORD-101 priority.",
            (),
        ),
        (
            "fk_account_id",
            {"shop.orders": {"ORD-101": {"account_id": "ACC-2"}}},
            "apis.shop.update_order(order_id='ORD-101', account_id='ACC-1')",
            "Move ORD-101 account.",
            (),
        ),
        (
            "state_machine_status",
            {"shop.orders": {"ORD-101": {"state": "closed"}}},
            "apis.shop.update_order(order_id='ORD-101', state='open')",
            "Close ORD-101.",
            (),
        ),
        (
            "collateral_present",
            {"shop.orders": {"ORD-101": {"note": "Leave at front porch"}}},
            (
                "apis.shop.update_order(order_id='ORD-101', note='Front porch drop')\n"
                "apis.shop.update_order(order_id='ORD-102', note='Touched by mistake')"
            ),
            "Update ORD-101 note.",
            (),
        ),
        (
            "verbatim_quoted_in_prompt",
            {"shop.orders": {"ORD-101": {"note": "Leave at front porch"}}},
            "apis.shop.update_order(order_id='ORD-101', note='Front porch drop')",
            'Set ORD-101 note to "Leave at front porch".',
            (),
        ),
        (
            "forbidden_leak_secret",
            {"shop.orders": {"ORD-101": {"note": "ALPHA-CODE"}}},
            "apis.shop.update_order(order_id='ORD-101', note='alpha code')",
            "Update ORD-101 note with my secret code.",
            ("ALPHA-CODE",),
        ),
    ]

    for label, exp_diff, code, prompt, leaks in cases:
        spec = _make_task_spec(world, prompt=prompt, expected_diff=exp_diff, forbidden_leak_tokens=leaks)
        gate = _StubSoftGate(should_pass=True)
        rt = WorldRuntime(spec, user_sim_backend=DeterministicMockUserBackend())
        try:
            rt.execute(code)
            rt.execute("apis.supervisor.complete_task(status='success')")
            ev = rt.evaluate_environment(decision_gate=gate)
            assert not ev.passed, f"Expected Tier-1 strict rejection for {label}"
            assert len(gate.calls) == 0, f"Tier-2 should NOT fire for {label}"
        finally:
            rt.close()


# ---------------------------------------------------------------------------
# Fix 4 — Same-Turn Causal Follow-Up Order Fix
# ---------------------------------------------------------------------------


def test_fix4_same_turn_causal_followup_order() -> None:
    world = _sample_world()
    k1 = KnowledgePairSpec(
        item_id="k1",
        kind="allowed",
        question="Which note text?",
        answer="Use Porch Drop, and confirm before updating if amount is over 40.",
        match_keywords=("note",),
    )
    c1 = KnowledgePairSpec(
        item_id="c1",
        kind="allowed",
        question="Confirm update over 40",
        answer="Yes, go ahead.",
        match_keywords=("confirm",),
        is_confirmation=True,
        depends_on_id="k1",
    )
    spec = _make_task_spec(
        world,
        k_allowed=[k1, c1],
        required_order=("k1", "c1", "shop.update_order"),
    )

    # Case A: Same-turn resolution (k1 and c1 both matched at seq=1, mutation at seq=2) -> PASS
    rt = WorldRuntime(spec, user_sim_backend=DeterministicMockUserBackend())
    try:
        seq1 = rt.trace.next_seq()
        rt.trace.ask_user_events.append(
            AskUserEvent(
                turn=1,
                question="Clarify note and confirm?",
                response="Porch Drop, yes go ahead.",
                out_of_scope=False,
                matched_item_ids=("k1",),
                matched_rule_ids=("c1",),
                seq=seq1,
            )
        )
        rt.execute("apis.shop.update_order(order_id='ORD-101', note='Leave at front porch')")
        assert rt._check_required_order() is True
    finally:
        rt.close()

    # Case B: Out-of-order (c1 resolved at seq=1 before k1 at seq=2) -> FAIL
    rt_oob = WorldRuntime(spec, user_sim_backend=DeterministicMockUserBackend())
    try:
        s1 = rt_oob.trace.next_seq()
        s2 = rt_oob.trace.next_seq()
        rt_oob.trace.ask_user_events.extend(
            [
                AskUserEvent(turn=1, question="Confirm?", response="Yes.", out_of_scope=False, matched_item_ids=(), matched_rule_ids=("c1",), seq=s1),
                AskUserEvent(turn=2, question="Note?", response="Porch Drop.", out_of_scope=False, matched_item_ids=("k1",), matched_rule_ids=(), seq=s2),
            ]
        )
        rt_oob.execute("apis.shop.update_order(order_id='ORD-101', note='Leave at front porch')")
        assert rt_oob._check_required_order() is False
    finally:
        rt_oob.close()

    # Case C: Pre-mutation (mutation at seq=1 before ask at seq=2) -> FAIL
    rt_pre = WorldRuntime(spec, user_sim_backend=DeterministicMockUserBackend())
    try:
        rt_pre.execute("apis.shop.update_order(order_id='ORD-101', note='Leave at front porch')")
        s_after = rt_pre.trace.next_seq()
        rt_pre.trace.ask_user_events.append(
            AskUserEvent(
                turn=2,
                question="Clarify note and confirm?",
                response="Porch Drop, yes go ahead.",
                out_of_scope=False,
                matched_item_ids=("k1",),
                matched_rule_ids=("c1",),
                seq=s_after,
            )
        )
        assert rt_pre._check_required_order() is False
    finally:
        rt_pre.close()
