"""Deterministic offline unit tests for AppWorld-UL v7.9 (prefix caching, convo shape, Layer-1/2 checks, Attempt-2 diagnostics)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from projects.appworld_ul.compiler.providers import (
    CallBudgetTracker,
    ModelPricing,
    estimate_cost_usd,
    resolve_provider_config,
)
from projects.appworld_ul.compiler.runtime import WorldRuntime
from projects.appworld_ul.compiler.schema import (
    AppIR,
    ColumnIR,
    EndpointIR,
    OwnerProfileIR,
    TableIR,
    TaskPlanIR,
    WorldIR,
    WorldPersonaCard,
)
from projects.appworld_ul.datagen.authoring import build_db_candidate_snapshot, check_discoverable_withholding
from projects.appworld_ul.datagen.balancer import DEFAULT_INTERACTION_ROUNDS_TARGETS, extract_interaction_rounds
from projects.appworld_ul.datagen.personas import load_persona_config, sample_persona
from projects.appworld_ul.datagen.perturb import (
    _INDIRECT_INCOMPATIBLE_OPS,
    apply_perturbations,
    sample_op_combos_for_rounds,
)
from projects.appworld_ul.datagen.task_plan import (
    _PLAN_SYSTEM_PROMPT,
    WorkflowCompileError,
    compile_task_plan,
    generate_task_plan,
)
from projects.appworld_ul.llm.client import ChatClient
from projects.appworld_ul.llm.decision import DecisionGate, _build_turn1_state
from projects.appworld_ul.metrics.hygiene import has_steering_meta_leak
from projects.appworld_ul.scaffold.runner import OpenAICompatiblePolicyBackend, ScriptedPolicyBackend, run_episode
from projects.appworld_ul.scripts.generate import parse_args as parse_gen_args
from projects.appworld_ul.scripts.rollout import build_steering_reminders
from projects.appworld_ul.scripts.rollout import parse_args as parse_rollout_args
from projects.appworld_ul.tests.test_v78_indirect_discovery import _make_world


def _make_multi_write_world() -> WorldIR:
    """Build a compact 2-app world with multi-field update and join+sort tables for v7.9 tests."""
    app_a = AppIR(
        name="clinic_ops",
        description="Patient appointments and billing.",
        requires_login=True,
        tables=[
            TableIR(
                name="appointments",
                primary_key="appt_id",
                columns=[
                    ColumnIR(name="appt_id", col_type="str"),
                    ColumnIR(name="patient_name", col_type="str"),
                    ColumnIR(name="room_label", col_type="str"),
                    ColumnIR(name="fee_usd", col_type="int"),
                    ColumnIR(name="status", col_type="enum", enum_values=("scheduled", "checked_in", "closed")),
                    ColumnIR(name="priority_score", col_type="int"),
                    ColumnIR(name="notes", col_type="str"),
                ],
                seed_rows=[
                    {
                        "appt_id": "AP-1",
                        "patient_name": "Nora Lin",
                        "room_label": "Room A",
                        "fee_usd": 120,
                        "status": "scheduled",
                        "priority_score": 95,
                        "notes": "initial",
                    },
                    {
                        "appt_id": "AP-2",
                        "patient_name": "Omar Patel",
                        "room_label": "Room B",
                        "fee_usd": 90,
                        "status": "scheduled",
                        "priority_score": 80,
                        "notes": "initial",
                    },
                    {
                        "appt_id": "AP-3",
                        "patient_name": "Mina Sato",
                        "room_label": "Room C",
                        "fee_usd": 65,
                        "status": "closed",
                        "priority_score": 50,
                        "notes": "done",
                    },
                ],
            ),
            TableIR(
                name="waitlist",
                primary_key="wl_id",
                columns=[
                    ColumnIR(name="wl_id", col_type="str"),
                    ColumnIR(name="appt_id", col_type="str"),
                    ColumnIR(name="state", col_type="enum", enum_values=("waiting", "cleared")),
                ],
                seed_rows=[
                    # Notice AP-1 (highest priority_score=95) is NOT on waitlist; AP-2 (priority_score=80) IS waiting!
                    {"wl_id": "WL-1", "appt_id": "AP-2", "state": "waiting"},
                    {"wl_id": "WL-2", "appt_id": "AP-3", "state": "cleared"},
                ],
            ),
        ],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(name="list_appointments", kind="list_paginated", table="appointments", filterable_columns=("status",)),
            EndpointIR(name="list_waitlist", kind="list_paginated", table="waitlist", filterable_columns=("state",)),
            EndpointIR(
                name="update_appointment",
                kind="update",
                table="appointments",
                required_fields=("appt_id",),
                writable_fields=("room_label", "fee_usd", "notes"),
            ),
        ],
    )
    return WorldIR(
        world_id="w_v79_clinic",
        domain="clinic_ops",
        domain_tags=("health_science",),
        world_now="2026-05-01T09:00:00+00:00",
        owner_profile=OwnerProfileIR(
            name="Maya Brooks",
            email="maya.brooks@clinic.org",
            handle="mayab",
            role="operations coordinator",
            timezone="America/New_York",
        ),
        persona_card=WorldPersonaCard(
            setting_kind="work",
            occupation="operations coordinator",
            region="us",
            city="Boston",
            currency="USD",
            date_style="MM/DD/YYYY",
        ),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=[app_a],
    )


def test_part1_cached_tokens_pricing_and_session_affinity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify cached_tokens parsing, Nebius/Baseten cached pricing, BudgetLedger summary, and x-session-affinity header."""
    r_neb_flash = resolve_provider_config("policy", provider="nebius", model="deepseek-ai/DeepSeek-V4.1-Flash-1017", api_key="k")
    assert r_neb_flash.pricing.input_usd_per_1m == pytest.approx(0.30)
    assert r_neb_flash.pricing.cached_input_usd_per_1m == pytest.approx(0.006)
    assert r_neb_flash.pricing.output_usd_per_1m == pytest.approx(1.20)

    r_neb_pro = resolve_provider_config("judge", provider="nebius", model="deepseek-ai/DeepSeek-V4-Pro-0813", api_key="k")
    assert r_neb_pro.pricing.input_usd_per_1m == pytest.approx(1.32)
    assert r_neb_pro.pricing.cached_input_usd_per_1m == pytest.approx(0.04)
    assert r_neb_pro.pricing.output_usd_per_1m == pytest.approx(3.96)

    r_baseten = resolve_provider_config("policy", provider="baseten", model="deepseek-ai/DeepSeek-V4.1-Flash-1017", api_key="k")
    assert r_baseten.pricing.input_usd_per_1m == pytest.approx(0.30)
    assert r_baseten.pricing.cached_input_usd_per_1m == pytest.approx(0.007)
    assert r_baseten.pricing.output_usd_per_1m == pytest.approx(1.20)

    # Exact cached cost math: 1000 prompt (800 cached + 200 uncached) + 500 completion on Nebius Flash
    expected_cost = (200 / 1e6) * 0.30 + (800 / 1e6) * 0.006 + (500 / 1e6) * 1.20
    assert estimate_cost_usd(1000, 500, r_neb_flash.pricing, cached_tokens=800) == pytest.approx(expected_cost)
    # Fallback when cached_input is None uses input rate
    fallback_pricing = ModelPricing(input_usd_per_1m=0.50, output_usd_per_1m=1.00)
    assert estimate_cost_usd(1000, 0, fallback_pricing, cached_tokens=600) == pytest.approx((1000 / 1e6) * 0.50)

    tracker = CallBudgetTracker()
    trace_p = tmp_path / "trace.jsonl"
    client = ChatClient(
        role="policy",
        provider="nebius",
        model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        api_key="test-key",
        budget=tracker,
        trace_path=trace_p,
        session_affinity="world:w1",
    )

    seen_headers: list[dict[str, str]] = []

    def _fake_post(self: ChatClient, endpoint: str, payload: dict[str, Any], api_key: str, *, extra_headers: dict[str, str] | None = None) -> dict[str, Any]:
        del self, endpoint, payload, api_key
        seen_headers.append(dict(extra_headers or {}))
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 500,
                "prompt_tokens_details": {"cached_tokens": 800},
            },
        }

    monkeypatch.setattr(ChatClient, "_post", _fake_post)
    res = client.complete([{"role": "user", "content": "hi"}], stage="POLICY")
    assert res.cached_tokens == 800
    assert res.uncached_prompt_tokens == 200
    assert client.last_usage["cached_tokens"] == 800
    assert client.last_usage["uncached_prompt_tokens"] == 200
    assert seen_headers[0].get("x-session-affinity") == "world:w1"

    # Per-call session_affinity override
    client.complete([{"role": "user", "content": "hi2"}], stage="POLICY", session_affinity="ep:t1:primary:1")
    assert seen_headers[1].get("x-session-affinity") == "ep:t1:primary:1"

    summary = tracker.summary()
    assert summary["cached_tokens"] == 1600
    assert summary["uncached_prompt_tokens"] == 400
    assert summary["cache_hit_rate"] == pytest.approx(0.8)
    assert summary["estimated_cost_usd"] == pytest.approx(round(expected_cost * 2, 6))
    assert summary["by_stage"]["POLICY"]["cached_tokens"] == 1600
    tr_line = json.loads(trace_p.read_text(encoding="utf-8").splitlines()[0])
    assert tr_line["usage"]["cached_tokens"] == 800


def test_part1_task_plan_static_prefix_and_runner_tail_rewind(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify byte-identical messages[0..1] in generate_task_plan across tasks/retries and tail-mounted rewind in runner.py."""
    world = _make_multi_write_world()
    seen_calls: list[tuple[list[dict[str, str]], str | None]] = []

    valid_plan = {
        "plan_id": "w2_s1",
        "archetype": "W2_paginated_scan_batch",
        "complexity_tier": "single_write",
        "discovery_mode": "direct_named",
        "primary_apps": ["clinic_ops"],
        "target_table": "appointments",
        "target_pk": "AP-1",
        "summary_goal": "Update appointment AP-1 room to Room Z and fee to 150.",
        "steps": [
            {"step_id": "s1", "op": "scan_all", "app": "clinic_ops", "endpoint": "list_appointments", "table": "appointments", "params": {"out_var": "rows"}},
            {"step_id": "s2", "op": "filter", "params": {"in_var": "rows", "where": {"appt_id": "AP-1"}, "out_var": "picked"}},
            {"step_id": "s3", "op": "mutate", "app": "clinic_ops", "endpoint": "update_appointment", "table": "appointments", "params": {"in_var": "picked", "row_arg_map": {"appt_id": "appt_id"}, "static_args": {"room_label": "Room Z", "fee_usd": 150}}},
            {"step_id": "s4", "op": "complete", "params": {"answer": None, "status": "success"}},
        ],
    }

    call_idx = {"n": 0}

    def _fake_complete_json(self: ChatClient, messages: Any, **kw: Any) -> tuple[dict[str, Any], Any]:
        del self
        seen_calls.append(([dict(m) for m in messages], kw.get("session_affinity")))
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return {"plan_id": "bad"}, None  # trigger retry on first task
        return dict(valid_plan), None

    client = ChatClient(role="task_codegen", provider="nebius", api_key="k")
    monkeypatch.setattr(ChatClient, "complete_json", _fake_complete_json)

    generate_task_plan(client, world, archetype="W2_paginated_scan_batch", seed=1, include_supervisor_lookup=False)
    generate_task_plan(client, world, archetype="W2_paginated_scan_batch", seed=2, include_supervisor_lookup=True)

    assert len(seen_calls) == 3  # attempt 1 (fail) + attempt 2 (pass) + task 2 (pass)
    for msgs, aff in seen_calls:
        assert len(msgs) == 3
        assert msgs[0]["content"] == _PLAN_SYSTEM_PROMPT
        assert aff == f"world:{world.world_id}"
    # Static prefix messages[0..1] are 100% byte-identical across retries AND across tasks with different include_supervisor_lookup!
    assert seen_calls[0][0][0] == seen_calls[1][0][0] == seen_calls[2][0][0]
    assert seen_calls[0][0][1] == seen_calls[1][0][1] == seen_calls[2][0][1]
    assert "[RETRY CORRECTION]" in seen_calls[1][0][2]["content"]
    assert "[RETRY CORRECTION]" not in seen_calls[0][0][2]["content"]

    # Runner tail-mounted rewind preserves messages[0] byte-for-byte
    base = compile_task_plan(world, TaskPlanIR.model_validate(valid_plan))
    spec = apply_perturbations(base, (), seed=1)
    rt = WorldRuntime(spec)
    try:
        captured_msgs: list[list[dict[str, str]]] = []

        def _pol(msgs: list[dict[str, str]], idx: int) -> str:
            captured_msgs.append([dict(m) for m in msgs])
            if idx == 0:
                return "No code block here."
            return "Done.\n```python\napis.supervisor.complete_task(status='success')\n```"

        tr = run_episode(rt, ScriptedPolicyBackend(_pol), max_turns=4, max_turn_rewinds=1)
        assert tr.turn_rewinds_used == 1
        assert captured_msgs[0][0]["content"] == captured_msgs[1][0]["content"]
        assert "Reminder:" in captured_msgs[1][-1]["content"]
        assert not any("Reminder:" in m["content"] for m in tr.messages)
    finally:
        rt.close()

    # Rollout default max_turns is 28; OpenAICompatiblePolicyBackend supports session_affinity_scope
    r_args = parse_rollout_args(["--dataset-jsonl", "dummy.jsonl"])
    assert r_args.max_turns == 28
    pol_be = OpenAICompatiblePolicyBackend(provider="nebius", api_key="k")
    with pol_be.session_affinity_scope("ep:test:primary:1"):
        assert getattr(pol_be._affinity_local, "value", None) == "ep:test:primary:1"
    assert getattr(pol_be._affinity_local, "value", None) is None


def test_part2_rounds_weights_indirect_multiround_u4_multi_and_persona_rotation() -> None:
    """Verify 10/25/45/20 round weights, indirect multi-round combos, multi-field U4 withholding, and 4-persona rotation."""
    cfg = load_persona_config()
    rw = cfg["datagen"]["interaction_rounds_weights"]
    assert rw == {"rounds_0": 0.10, "rounds_1": 0.25, "rounds_2": 0.45, "rounds_3": 0.20}
    assert rw == DEFAULT_INTERACTION_ROUNDS_TARGETS

    # _INDIRECT_INCOMPATIBLE_OPS strictly limited to the 4 target-naming/collision ops
    expected_incompat = frozenset({
        "U1_db_entity_collision",
        "U2_cross_app_partial_ref",
        "F1_bad_target_api_error",
        "F2_wrong_timeframe_or_relocated",
    })
    assert expected_incompat == _INDIRECT_INCOMPATIBLE_OPS

    # Indirect hub_note_message plan supports rich 2-round and 3-round combinations without falling back to 0 rounds
    w_ind = _make_world(int_target_pk=False, include_hub_prose=True)
    ind_plan = TaskPlanIR.model_validate({
        "plan_id": "ind_hub_1",
        "archetype": "W7_prose_extraction_action",
        "complexity_tier": "single_write",
        "discovery_mode": "hub_note_message",
        "discovery_entry_cue": "Find the shipment referenced in the evening dock handoff memo.",
        "primary_apps": ["field_notes", "fleet_ops"],
        "target_table": "shipments",
        "target_pk": "SHP-102",
        "summary_goal": "Update the shipment referenced in the evening dock handoff memo to set notes to cleared_v2 and weight to 30.",
        "steps": [
            {"step_id": "s1", "op": "scan_all", "app": "field_notes", "endpoint": "list_memos", "table": "memos", "params": {"out_var": "memos"}},
            {"step_id": "s2", "op": "filter", "params": {"in_var": "memos", "where": {"subject": "Evening dock handoff"}, "out_var": "memo"}},
            {"step_id": "s3", "op": "parse_prose", "app": "field_notes", "params": {"in_var": "memo", "prose_column": "body", "patterns": {"ref_id": r"shipment\s+(SHP-\d+)"}, "out_var": "parsed"}},
            {"step_id": "s4", "op": "scan_all", "app": "fleet_ops", "endpoint": "list_shipments", "table": "shipments", "params": {"out_var": "ships"}},
            {"step_id": "s5", "op": "filter", "params": {"in_var": "ships", "join_var": "parsed", "left_key": "shipment_id", "right_key": "ref_id", "out_var": "picked"}},
            {"step_id": "s6", "op": "mutate", "app": "fleet_ops", "endpoint": "update_shipment", "table": "shipments", "params": {"in_var": "picked", "row_arg_map": {"shipment_id": "shipment_id"}, "static_args": {"notes": "cleared_v2", "weight_kg": 30}}},
            {"step_id": "s7", "op": "complete", "params": {"answer": None, "status": "success"}},
        ],
    })
    base_ind = compile_task_plan(w_ind, ind_plan)
    cands_r2 = sample_op_combos_for_rounds(base_ind, 2, seed=7)
    cands_r3 = sample_op_combos_for_rounds(base_ind, 3, seed=7)
    assert any(len(ops) >= 2 or ops in (("CASCADE_invalid_param",), ("C4_deny_pivot",), ("CASCADE_user_mistake",)) for ops in cands_r2[:6])
    assert any(len(ops) >= 2 for ops in cands_r3[:6])

    # Apply multi-field U4 on indirect task -> withholds 2 independent fields (NEVER chained/locked), zero discoverable leaks!
    spec_u4 = apply_perturbations(base_ind, ("U4_missing_write_param",), seed=1)
    assert len(spec_u4.coarse_prompt.omitted_write_fields) == 2
    assert len(spec_u4.k_allowed) == 2
    assert spec_u4.k_allowed[0].depends_on_id is None
    assert spec_u4.k_allowed[1].depends_on_id is None
    assert extract_interaction_rounds(spec_u4) == "rounds_1"
    assert check_discoverable_withholding(spec_u4) == []

    # Generate CLI default tasks_per_world is 8; world_persona_variants produces 4 distinct styles preserving owner_profile
    assert parse_gen_args([]).tasks_per_world == 8
    p0 = sample_persona(42, "clinic_ops", domain_category="health_science")
    variants = p0.world_persona_variants(count=4, seed=42)
    assert len(variants) == 4
    assert all(v.email == p0.email and v.name == p0.name and v.handle == p0.handle for v in variants)
    style_sigs = {(v.patience_and_tone, v.writing_noise, v.region.code) for v in variants}
    assert len(style_sigs) >= 3


def test_part3_layer1_f6_filter_skip_and_join_sort_equivalence_and_layer2_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Layer-1 Check A (F6 skips filtered cols), Check B (join-vs-sort equivalence), and Layer-2 DB snapshot audit."""
    world = _make_multi_write_world()

    # Check A: Plan filters on status='scheduled' and priority_score > 70 -> F6 MUST skip status and priority_score!
    plan_f6 = TaskPlanIR.model_validate({
        "plan_id": "f6_skip_test",
        "archetype": "W2_paginated_scan_batch",
        "complexity_tier": "single_write",
        "discovery_mode": "direct_named",
        "primary_apps": ["clinic_ops"],
        "target_table": "appointments",
        "target_pk": "AP-1",
        "summary_goal": "Update scheduled appointment AP-1 notes to confirmed_v2.",
        "steps": [
            {"step_id": "s1", "op": "scan_all", "app": "clinic_ops", "endpoint": "list_appointments", "table": "appointments", "params": {"out_var": "rows"}},
            {"step_id": "s2", "op": "filter", "params": {"in_var": "rows", "where": {"appt_id": "AP-1", "status": "scheduled"}, "gt": {"priority_score": 70}, "out_var": "picked"}},
            {"step_id": "s3", "op": "mutate", "app": "clinic_ops", "endpoint": "update_appointment", "table": "appointments", "params": {"in_var": "picked", "row_arg_map": {"appt_id": "appt_id"}, "static_args": {"notes": "confirmed_v2"}}},
            {"step_id": "s4", "op": "complete", "params": {"answer": None, "status": "success"}},
        ],
    })
    base_f6 = compile_task_plan(world, plan_f6)
    assert "status" in base_f6.target_context["filter_cols"]
    assert "priority_score" in base_f6.target_context["filter_cols"]
    spec_f6 = apply_perturbations(base_f6, ("F6_wrong_user_fact",), seed=3)
    assert "status" not in spec_f6.perturbation.affected_fields
    assert "priority_score" not in spec_f6.perturbation.affected_fields

    # Check B: relational_ranked joins waitlist(state='waiting') THEN sorts appointments by priority_score DESC limit 1 -> picks AP-2.
    # Standalone sort on appointments picks AP-1 (priority_score=95), which is NOT on waitlist!
    # Without explicit qualifying clause in discovery_entry_cue/summary_goal -> MUST raise WorkflowCompileError!
    ambig_plan = TaskPlanIR.model_validate({
        "plan_id": "rel_ambig",
        "archetype": "W1_multi_hop_join_mutate",
        "complexity_tier": "single_write",
        "discovery_mode": "relational_ranked",
        "discovery_entry_cue": "Pick the highest priority scheduled appointment.",
        "primary_apps": ["clinic_ops"],
        "target_table": "appointments",
        "target_pk": "AP-2",
        "summary_goal": "Update the highest priority scheduled appointment notes to escalated.",
        "steps": [
            {"step_id": "s1", "op": "scan_all", "app": "clinic_ops", "endpoint": "list_appointments", "table": "appointments", "params": {"out_var": "appts"}},
            {"step_id": "s2", "op": "scan_all", "app": "clinic_ops", "endpoint": "list_waitlist", "table": "waitlist", "params": {"out_var": "wl"}},
            {"step_id": "s3", "op": "filter", "params": {"in_var": "wl", "where": {"state": "waiting"}, "out_var": "wl_wait"}},
            {"step_id": "s4", "op": "filter", "params": {"in_var": "appts", "join_var": "wl_wait", "left_key": "appt_id", "right_key": "appt_id", "sort_by": "priority_score", "descending": True, "limit": 1, "out_var": "top_wait"}},
            {"step_id": "s5", "op": "mutate", "app": "clinic_ops", "endpoint": "update_appointment", "table": "appointments", "params": {"in_var": "top_wait", "row_arg_map": {"appt_id": "appt_id"}, "static_args": {"notes": "escalated"}}},
            {"step_id": "s6", "op": "complete", "params": {"answer": None, "status": "success"}},
        ],
    })
    with pytest.raises(WorkflowCompileError, match="filter-vs-sort ambiguity"):
        compile_task_plan(world, ambig_plan)

    # With explicit qualifying clause naming the waiting waitlist entry -> MUST pass cleanly!
    clear_plan = ambig_plan.model_copy(
        update={
            "plan_id": "rel_clear",
            "discovery_entry_cue": "Pick the highest priority appointment that has a waiting waitlist entry.",
            "summary_goal": "Update the highest priority appointment with a waiting waitlist entry to set notes to escalated.",
        }
    )
    base_clear = compile_task_plan(world, clear_plan)
    spec_clear = apply_perturbations(base_clear, (), seed=1)

    # Layer 2: DB snapshot + contract payload + audit-only mode on db_target_reachable (threshold 0.70)
    snap = build_db_candidate_snapshot(spec_clear)
    assert snap is not None
    assert 2 <= len(snap["snapshot_lines"]) <= 5
    assert "INTENDED_TARGET" in snap["snapshot_lines"][1]
    assert set(snap["contract"]) == {
        "intended_reachable_entities",
        "intentionally_omitted",
        "intentionally_wrong_or_contradictory",
    }

    st = _build_turn1_state("Update the highest priority appointment with a waiting waitlist entry.", spec_clear.coarse_prompt, db_snapshot=snap)
    assert "db_candidate_snapshot" in st and "turn1_reachability_contract" in st

    gate = DecisionGate(api_key="test-or-key")

    def _fake_decisions(self: DecisionGate, payload: dict[str, Any]) -> dict[str, Any]:
        del self
        qs = payload["questions"]
        answers = {q: {"noul": 0.95} for q in qs}
        answers["db_target_reachable"] = {"noul": 0.42}  # below 0.70, audit-only!
        return {"answers": answers, "usage": {"input_tokens": 500, "cost": 0.0001}}

    monkeypatch.setattr(DecisionGate, "_post_decisions", _fake_decisions)
    rep = gate.validate_turn1("Update the highest priority appointment with a waiting waitlist entry.", spec_clear.coarse_prompt, db_snapshot=snap)
    assert rep.passed is True  # audit-only mode MUST NOT drop the task!
    assert "db_target_reachable" in rep.audit_warnings
    assert rep.checks["db_target_reachable"].passed is False
    assert rep.checks["db_target_reachable"].probability_true == pytest.approx(0.42)


def test_part4_attempt2_diagnostics_secret_free_and_clean_strip() -> None:
    """Verify concrete Attempt-2 diagnostics emit zero secrets/IDs/meta-talk and strip cleanly."""
    # Partial multi-app failure: App A mutated, App B missing
    rems_multi = build_steering_reminders(
        {
            "discovery_mode": "direct_named",
            "order_ok": True,
            "required_evidence_ok": True,
            "collateral": 0,
            "prohibited_asks": 0,
            "used_pagination_gt0": True,
            "mutated_apps": ["orders_app"],
            "expected_mutated_apps": ["orders_app", "billing_app"],
            "env_eval": {"passed": False, "failed_details": [{"table": "billing_app.invoices", "passed": False}]},
            "episode_score_dict": {"db_goal_passed": False, "missing_required_ids": ()},
        }
    )
    assert 1 <= len(rems_multi) <= 2
    assert any("orders_app" in r and "billing_app" in r for r in rems_multi)
    assert all("previous attempt" not in r.lower() for r in rems_multi)

    # Cross-app hub_note_message + missing F6 assumption check
    rems_hub = build_steering_reminders(
        {
            "discovery_mode": "hub_note_message",
            "order_ok": False,
            "required_evidence_ok": True,
            "collateral": 0,
            "prohibited_asks": 0,
            "used_pagination_gt0": True,
            "env_eval": {"passed": False},
            "episode_score_dict": {"db_goal_passed": False, "missing_required_ids": ("w1__p1__f6",)},
        }
    )
    assert len(rems_hub) == 2
    assert any("note-clue" in r.lower() or "prose/note" in r.lower() for r in rems_hub)
    assert any("actual live value" in r.lower() for r in rems_hub)
    assert all("w1__p1__f6" not in r and "SHP-" not in r for r in rems_hub)

    # Clean strip + meta-leak verification
    clean_msgs = [
        {"role": "system", "content": "Clean prompt."},
        {"role": "assistant", "content": "<think>\nLet me check the hub notes first and verify live values.\n</think>\n```python\nprint(1)\n```"},
    ]
    assert has_steering_meta_leak(clean_msgs) is False
