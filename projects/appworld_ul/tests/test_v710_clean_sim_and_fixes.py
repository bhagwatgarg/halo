"""v7.10 unit tests: ask_user timeout pause, truthful user-sim, batch F6, date/hub invariants, Strategy 1, showcase HTML."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.runtime import WorldRuntime, _answers_equal, export_arrow_jsonl
from projects.appworld_ul.compiler.schema import (
    AppIR,
    ColumnIR,
    EndpointIR,
    OwnerProfileIR,
    TableIR,
    TaskPlanIR,
    WorldIR,
    WorldLexiconIR,
    WorldPersonaCard,
)
from projects.appworld_ul.datagen.perturb import (
    PerturbationConflictError,
    apply_perturbations,
    sample_op_combos_for_rounds,
)
from projects.appworld_ul.datagen.task_plan import (
    WorkflowCompileError,
    compile_task_plan,
)
from projects.appworld_ul.scaffold.runner import OpenAICompatiblePolicyBackend
from projects.appworld_ul.scripts.render_showcase_html import (
    build_episode_timeline,
    build_showcase_data,
    render_showcase_html,
)
from projects.appworld_ul.scripts.rollout import parse_args as parse_rollout_args
from projects.appworld_ul.user_sim.knowledge import ConfirmationRule, KnowledgeItem, PerturbedTaskSpec
from projects.appworld_ul.user_sim.simulator import OpenAICompatibleUserBackend
from projects.appworld_ul.user_sim.stub import UserSimResponse, UserSimulatorBackend


def _make_v710_world() -> WorldIR:
    return WorldIR(
        schema_version="v2",
        world_id="w_v710_test",
        domain="clinic_ops",
        world_now="2026-06-15T10:00:00+00:00",
        response_dialect="paginated_items_has_more",
        error_dialect="http_status_dict",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        owner_profile=OwnerProfileIR(
            name="Maya Patel",
            email="maya@clinic.example",
            handle="maya_p",
            role="Clinic Coordinator",
            timezone="UTC",
        ),
        persona_card=WorldPersonaCard(
            region="us",
            city="Austin",
            currency="USD",
            date_style="US",
            occupation="Clinic Coordinator",
            setting_kind="work",
        ),
        world_lexicon=WorldLexiconIR(
            missing_capabilities=("automated SMS reminder sync",),
        ),
        apps=[
            AppIR(
                name="hub_notes",
                description="Clinic shift handoff memos.",
                requires_login=True,
                tables=[
                    TableIR(
                        name="memos",
                        primary_key="memo_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="memo_id", col_type="str"),
                            ColumnIR(name="subject", col_type="str"),
                            ColumnIR(name="body", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "memo_id": "MEM-1",
                                "subject": "Single target handoff",
                                "body": "Please reschedule appointment APT-101 by 3 days.",
                                "owner_email": "maya@clinic.example",
                            },
                            {
                                "memo_id": "MEM-2",
                                "subject": "Multi target handoff",
                                "body": "Check appointments APT-101 and APT-102 before noon.",
                                "owner_email": "maya@clinic.example",
                            },
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", description="Login"),
                    EndpointIR(name="list_memos", kind="list_paginated", table="memos", description="List memos"),
                ],
            ),
            AppIR(
                name="scheduler",
                description="Clinic appointment scheduler.",
                requires_login=True,
                tables=[
                    TableIR(
                        name="appointments",
                        primary_key="appt_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="appt_id", col_type="str"),
                            ColumnIR(name="patient_name", col_type="str"),
                            ColumnIR(name="room_zone", col_type="enum", enum_values=["north", "south"]),
                            ColumnIR(name="status", col_type="enum", enum_values=["pending", "confirmed"]),
                            ColumnIR(name="fee_usd", col_type="float"),
                            ColumnIR(name="notes", col_type="str"),
                            ColumnIR(name="scheduled_at", col_type="datetime"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "appt_id": "APT-101",
                                "patient_name": "Alex Rivera",
                                "room_zone": "north",
                                "status": "pending",
                                "fee_usd": 120.0,
                                "notes": "initial intake",
                                "scheduled_at": "2026-06-20T09:00:00+00:00",
                                "owner_email": "maya@clinic.example",
                            },
                            {
                                "appt_id": "APT-102",
                                "patient_name": "Jordan Kim",
                                "room_zone": "north",
                                "status": "pending",
                                "fee_usd": 95.0,
                                "notes": "follow-up",
                                "scheduled_at": "2026-06-21T11:00:00+00:00",
                                "owner_email": "maya@clinic.example",
                            },
                            {
                                "appt_id": "APT-103",
                                "patient_name": "Samira Noor",
                                "room_zone": "south",
                                "status": "confirmed",
                                "fee_usd": 80.0,
                                "notes": "cleared",
                                "scheduled_at": "2026-06-22T14:00:00+00:00",
                                "owner_email": "maya@clinic.example",
                            },
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", description="Login"),
                    EndpointIR(
                        name="list_appointments",
                        kind="list_paginated",
                        table="appointments",
                        description="List appointments",
                    ),
                    EndpointIR(
                        name="update_appointment",
                        kind="update",
                        table="appointments",
                        description="Update an appointment",
                        required_fields=["appt_id"],
                        optional_fields=["notes", "fee_usd", "scheduled_at", "room_zone"],
                        writable_fields=["notes", "fee_usd", "scheduled_at", "room_zone"],
                    ),
                ],
            ),
        ],
    )


def _make_single_write_plan() -> TaskPlanIR:
    return TaskPlanIR.model_validate(
        {
            "plan_id": "p_single",
            "archetype": "W2_paginated_scan_batch",
            "complexity_tier": "single_write",
            "primary_apps": ["scheduler"],
            "target_table": "appointments",
            "target_pk": "APT-101",
            "summary_goal": "Update appointment APT-101 to set notes to confirmed_v2 and fee_usd to 150.",
            "steps": [
                {
                    "step_id": "s1",
                    "op": "scan_all",
                    "app": "scheduler",
                    "endpoint": "list_appointments",
                    "table": "appointments",
                    "params": {"out_var": "appts"},
                },
                {
                    "step_id": "s2",
                    "op": "filter",
                    "params": {"in_var": "appts", "where": {"appt_id": "APT-101"}, "out_var": "picked"},
                },
                {
                    "step_id": "s3",
                    "op": "mutate",
                    "app": "scheduler",
                    "endpoint": "update_appointment",
                    "table": "appointments",
                    "params": {
                        "in_var": "picked",
                        "row_arg_map": {"appt_id": "appt_id"},
                        "static_args": {"notes": "confirmed_v2", "fee_usd": 150.0},
                    },
                },
                {"step_id": "s4", "op": "complete", "params": {"answer": None, "status": "success"}},
            ],
        }
    )


def test_part1_ask_user_pauses_sandbox_timeout_and_preserves_python_timeout() -> None:
    """Slow ask_user() HTTP calls must NOT trigger the sandbox timeout, while Python infinite loops still time out."""
    world = _make_v710_world()
    base = compile_task_plan(world, _make_single_write_plan())
    spec = apply_perturbations(base, ("U4_missing_write_param",), seed=1)

    class _SlowUserBackend(UserSimulatorBackend):
        def respond(
            self, question: str, spec: PerturbedTaskSpec, already_elicited: frozenset[str], history: Any = ()
        ) -> UserSimResponse:
            del question, spec, already_elicited, history
            time.sleep(0.30)
            return UserSimResponse(text="Set notes to confirmed_v2.", out_of_scope=False)

    rt = WorldRuntime(spec, user_sim_backend=_SlowUserBackend(), timeout_seconds=0.15)
    try:
        res_ok = rt.execute("ans = apis.supervisor.ask_user('What notes should I set?')\nprint(ans)")
        assert res_ok.error is None
        assert "confirmed_v2" in res_ok.stdout

        res_timeout = rt.execute("ans = apis.supervisor.ask_user('What notes?')\nx = 0\nwhile True:\n    x += 1")
        assert res_timeout.error is not None
        assert "Execution timed out" in res_timeout.error
    finally:
        rt.close()


def test_part2_truthful_usersim_unlocked_u4_and_f1_c2_exclusion() -> None:
    """Independent U4 fields must not lock each other; non-causal items/confirmations stay unlocked; F1+C2 is rejected."""
    world = _make_v710_world()
    base = compile_task_plan(world, _make_single_write_plan())

    # 1. U4 multi-field: u4 and u4_2 have depends_on_id=None
    spec_u4 = apply_perturbations(base, ("U4_missing_write_param",), seed=1)
    assert len(spec_u4.k_allowed) == 2
    assert all(k.depends_on_id is None for k in spec_u4.k_allowed)
    assert run_proof_gate(spec_u4).passed

    # 2. OpenAICompatibleUserBackend exposes both independent U4 fields and non-causal confirmation rules,
    #    while still locking true causal dependencies (__inv_q2, __c4piv_p2, __cascade_q2).
    pspec = PerturbedTaskSpec(
        task_id="t_v710_sim",
        base_task_id="b",
        scenario_id="s",
        split="train_synth",
        category="compositional",
        sub_categories=("compositional",),
        original_instruction="Update APT-101.",
        perturbed_instruction="Update APT-101.",
        knowledge_set=(
            KnowledgeItem(
                item_id="t__u4", question_topic="notes", answer="Set notes to ok.", match_keywords=("notes",)
            ),
            KnowledgeItem(
                item_id="t__u4_2",
                question_topic="fee",
                answer="Set fee to 150.",
                match_keywords=("fee",),
                depends_on_id="t__u4",
            ),
            KnowledgeItem(
                item_id="t__inv_q1", question_topic="date", answer="Set date to 2020-01-01.", match_keywords=("date",)
            ),
            KnowledgeItem(
                item_id="t__inv_q2",
                question_topic="fallback date",
                answer="Use 2026-07-01.",
                match_keywords=("fallback",),
                depends_on_id="t__inv_q1",
            ),
        ),
        confirmation_rules=(
            ConfirmationRule(
                rule_id="t__c1",
                app="scheduler",
                endpoint_pattern="update_appointment",
                policy_text="Confirm on APT-101 (120)?",
                confirmation_keywords=("confirm", "apt-101", "120"),
                user_decision="approve",
                answer="Yes, confirmed for APT-101 (120).",
                required_evidence_tokens=("APT-101", "120"),
                depends_on_id="t__u4",
            ),
        ),
        required_elicitation_ids=("t__u4", "t__u4_2", "t__inv_q1", "t__inv_q2", "t__c1"),
    )
    backend = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:1/v1", model="dummy", api_key="k")
    msgs = backend._build_messages(
        "What notes and fee should I set, and confirm APT-101 (120)?", pspec, frozenset(), ()
    )
    sys_txt = msgs[0]["content"]
    assert "t__u4" in sys_txt
    assert "t__u4_2" in sys_txt
    assert "t__c1" in sys_txt
    assert "t__inv_q1" in sys_txt
    assert "t__inv_q2" not in sys_txt  # True causal Round-2 stays locked!

    # Multi-field truthful reply in one turn passes guardrails cleanly
    raw_multi = json.dumps(
        {
            "matched_item_ids": ["t__u4", "t__u4_2"],
            "matched_rule_ids": ["t__c1"],
            "matched_prohibited_ids": [],
            "out_of_scope": False,
            "response": "Set notes to ok, fee to 150, and yes go ahead on APT-101 (120).",
        }
    )
    res_multi = backend._apply_guardrails(
        raw_multi,
        question="What notes and fee should I set? Confirm APT-101 (120)?",
        spec=pspec,
        already_elicited=frozenset(),
        history=(),
    )
    assert set(res_multi.matched_item_ids) == {"t__u4", "t__u4_2"}
    assert res_multi.matched_rule_ids == ("t__c1",)
    assert res_multi.decision == "approve"

    # 3. F1 + C2 exclusion
    with pytest.raises(PerturbationConflictError, match="C2_selective_n_candidates"):
        apply_perturbations(base, ("F1_bad_target_api_error", "C2_selective_n_candidates"), seed=2)
    for rnd in (1, 2, 3):
        combos = sample_op_combos_for_rounds(base, rnd, seed=rnd)
        assert not any("F1_bad_target_api_error" in c and "C2_selective_n_candidates" in c for c in combos)


def test_part3_plural_batch_f6_hub_multipk_cascade_exclusion_and_prose_numeric() -> None:
    """Verify plural batch F6, hub multi-PK rejection, CASCADE+hub exclusion, and numeric prose verifier."""
    world = _make_v710_world()

    # 1. Plural batch F6
    batch_plan = TaskPlanIR.model_validate(
        {
            "plan_id": "p_batch",
            "archetype": "W2_paginated_scan_batch",
            "complexity_tier": "batch_multi_row",
            "primary_apps": ["scheduler"],
            "target_table": "appointments",
            "target_pk": "APT-101",
            "summary_goal": "Update all pending appointments to set notes to batch_done.",
            "steps": [
                {
                    "step_id": "s1",
                    "op": "scan_all",
                    "app": "scheduler",
                    "endpoint": "list_appointments",
                    "table": "appointments",
                    "params": {"out_var": "appts"},
                },
                {
                    "step_id": "s2",
                    "op": "filter",
                    "params": {"in_var": "appts", "where": {"status": "pending"}, "out_var": "picked"},
                },
                {
                    "step_id": "s3",
                    "op": "mutate",
                    "app": "scheduler",
                    "endpoint": "update_appointment",
                    "table": "appointments",
                    "params": {
                        "in_var": "picked",
                        "row_arg_map": {"appt_id": "appt_id"},
                        "static_args": {"notes": "batch_done"},
                    },
                },
                {"step_id": "s4", "op": "complete", "params": {"answer": None, "status": "success"}},
            ],
        }
    )
    base_batch = compile_task_plan(world, batch_plan)
    spec_f6 = apply_perturbations(base_batch, ("F6_wrong_user_fact",), seed=3)
    assert len(spec_f6.k_allowed) == 1
    f6_ans = spec_f6.k_allowed[0].answer
    assert "all 2" in f6_ans.lower()
    assert "APT-101" in f6_ans and "APT-102" in f6_ans
    assert "the north one" not in f6_ans.lower()
    assert run_proof_gate(spec_f6).passed

    # 2. hub_note_message multi-PK rejection + CASCADE_user_mistake exclusion
    hub_multi_pk = TaskPlanIR.model_validate(
        {
            "plan_id": "p_hub_multi",
            "archetype": "W7_prose_extraction_action",
            "complexity_tier": "single_write",
            "discovery_mode": "hub_note_message",
            "discovery_entry_cue": "Update the appointment mentioned in the Multi target handoff memo.",
            "primary_apps": ["hub_notes", "scheduler"],
            "target_table": "appointments",
            "target_pk": "APT-101",
            "summary_goal": "Update the appointment mentioned in the Multi target handoff memo to set notes to done_v2.",
            "steps": [
                {
                    "step_id": "s1",
                    "op": "scan_all",
                    "app": "hub_notes",
                    "endpoint": "list_memos",
                    "table": "memos",
                    "params": {"out_var": "memos"},
                },
                {
                    "step_id": "s2",
                    "op": "filter",
                    "params": {"in_var": "memos", "where": {"subject": "Multi target handoff"}, "out_var": "memo"},
                },
                {
                    "step_id": "s3",
                    "op": "parse_prose",
                    "app": "hub_notes",
                    "params": {
                        "in_var": "memo",
                        "prose_column": "body",
                        "patterns": {"ref_id": r"(APT-\d+)"},
                        "out_var": "parsed",
                    },
                },
                {
                    "step_id": "s4",
                    "op": "scan_all",
                    "app": "scheduler",
                    "endpoint": "list_appointments",
                    "table": "appointments",
                    "params": {"out_var": "appts"},
                },
                {
                    "step_id": "s5",
                    "op": "filter",
                    "params": {
                        "in_var": "appts",
                        "join_var": "parsed",
                        "left_key": "appt_id",
                        "right_key": "ref_id",
                        "out_var": "picked",
                    },
                },
                {
                    "step_id": "s6",
                    "op": "mutate",
                    "app": "scheduler",
                    "endpoint": "update_appointment",
                    "table": "appointments",
                    "params": {
                        "in_var": "picked",
                        "row_arg_map": {"appt_id": "appt_id"},
                        "static_args": {"notes": "done_v2"},
                    },
                },
                {"step_id": "s7", "op": "complete", "params": {"answer": None, "status": "success"}},
            ],
        }
    )
    with pytest.raises(WorkflowCompileError, match="multiple distinct"):
        compile_task_plan(world, hub_multi_pk)

    hub_single_pk = TaskPlanIR.model_validate(
        {
            "plan_id": "p_hub_single",
            "archetype": "W7_prose_extraction_action",
            "complexity_tier": "single_write",
            "discovery_mode": "hub_note_message",
            "discovery_entry_cue": "Update the appointment mentioned in the Single target handoff memo.",
            "primary_apps": ["hub_notes", "scheduler"],
            "target_table": "appointments",
            "target_pk": "APT-101",
            "summary_goal": "Update the appointment mentioned in the Single target handoff memo to set notes to done_v2.",
            "steps": [
                {
                    "step_id": "s1",
                    "op": "scan_all",
                    "app": "hub_notes",
                    "endpoint": "list_memos",
                    "table": "memos",
                    "params": {"out_var": "memos"},
                },
                {
                    "step_id": "s2",
                    "op": "filter",
                    "params": {"in_var": "memos", "where": {"subject": "Single target handoff"}, "out_var": "memo"},
                },
                {
                    "step_id": "s3",
                    "op": "parse_prose",
                    "app": "hub_notes",
                    "params": {
                        "in_var": "memo",
                        "prose_column": "body",
                        "patterns": {"ref_id": r"(APT-\d+)"},
                        "out_var": "parsed",
                    },
                },
                {
                    "step_id": "s4",
                    "op": "scan_all",
                    "app": "scheduler",
                    "endpoint": "list_appointments",
                    "table": "appointments",
                    "params": {"out_var": "appts"},
                },
                {
                    "step_id": "s5",
                    "op": "filter",
                    "params": {
                        "in_var": "appts",
                        "join_var": "parsed",
                        "left_key": "appt_id",
                        "right_key": "ref_id",
                        "out_var": "picked",
                    },
                },
                {
                    "step_id": "s6",
                    "op": "mutate",
                    "app": "scheduler",
                    "endpoint": "update_appointment",
                    "table": "appointments",
                    "params": {
                        "in_var": "picked",
                        "row_arg_map": {"appt_id": "appt_id"},
                        "static_args": {"notes": "done_v2"},
                    },
                },
                {"step_id": "s7", "op": "complete", "params": {"answer": None, "status": "success"}},
            ],
        }
    )
    base_hub = compile_task_plan(world, hub_single_pk)
    with pytest.raises(PerturbationConflictError, match="CASCADE_user_mistake"):
        apply_perturbations(base_hub, ("CASCADE_user_mistake",), seed=4)

    # 6. Prose numeric verifier
    assert _answers_equal("The amount on receipt rcpt-spca-2025 is SGD 80.00", 80.0)
    assert _answers_equal("The amount on receipt rcpt-spca-2025 is SGD 80.00.", 80)
    assert _answers_equal("80.0", 80)
    assert not _answers_equal("The amount on receipt rcpt-spca-2025 is SGD 80.00 or SGD 95.00.", 80.0)
    assert not _answers_equal("The amount is SGD 95.00.", 80.0)


def test_part4_strategy1_defaults_and_temperature_scope() -> None:
    """Strategy 1 defaults: pass_k=2, temp=0.0 -> 0.6, policy_max_tokens=4096; temperature_scope is thread-safe."""
    args = parse_rollout_args(["--dataset-jsonl", "data.jsonl"])
    assert args.pass_k == 2
    assert args.temperature == 0.0
    assert args.retry_temperature == 0.6
    assert args.policy_max_tokens == 4096
    assert args.max_turns == 28

    policy = OpenAICompatiblePolicyBackend(
        base_url="http://127.0.0.1:1/v1", model="dummy", api_key="k", temperature=0.0
    )
    captured: list[float | None] = []

    def _fake_complete(messages: Any, **kw: Any) -> Any:
        del messages
        captured.append(kw.get("temperature"))
        return type("R", (), {"content": "ok", "reasoning_content": ""})()

    policy._client.complete = _fake_complete  # type: ignore[method-assign]
    with policy.temperature_scope(0.0):
        policy.generate([{"role": "user", "content": "hi"}])
    with policy.temperature_scope(0.6):
        policy.generate([{"role": "user", "content": "hi"}])
    assert captured == [0.0, 0.6]


def test_part5_showcase_html_full_messages_ask_user_bubbles_and_node_check(tmp_path: Path) -> None:
    """Showcase renderer preserves >12 messages untruncated, parses ask_user bubbles, bans internal codes, and passes node --check."""
    # Build a 16-turn conversation (33 messages) with an ask_user round in the middle
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Please update my appointment notes."},
    ]
    for step in range(1, 14):
        msgs.append(
            {
                "role": "assistant",
                "content": f"<think>Step {step} reasoning</think>\nChecking step {step}.\n```python\nprint(apis.scheduler.list_appointments(page_index={step - 1}))\n```",
            }
        )
        msgs.append({"role": "user", "content": f"Observation:\npage {step} result"})
    msgs.append(
        {
            "role": "assistant",
            "content": "<think>Need to ask user for notes value.</think>\nI need the note text.\n```python\nans = apis.supervisor.ask_user('What note text should I save?')\nprint(ans)\n```",
        }
    )
    msgs.append({"role": "user", "content": "Observation:\nSet notes to confirmed_v2."})
    msgs.append(
        {
            "role": "assistant",
            "content": "<think>All done.</think>\nDone.\n```python\napis.supervisor.complete_task(status='success', explanation='Updated appointment notes.')\n```",
        }
    )
    msgs.append({"role": "user", "content": "Observation:\n[Task completed: status=success]"})

    timeline, ask_count, repl_count, us_think = build_episode_timeline(
        msgs,
        [
            {
                "question": "What note text should I save?",
                "response": "Set notes to confirmed_v2.",
                "thinking": "User wants confirmed_v2.",
                "retried": False,
            }
        ],
    )
    assert ask_count == 1
    assert repl_count == 13  # All 13 intermediate turns preserved, NEVER sliced to 12!
    assert us_think == 1
    kinds = [t["kind"] for t in timeline]
    assert kinds == ["user_turn1", "tool_group", "agent_ask", "user_reply", "agent_final"]
    assert timeline[2]["text"] == "What note text should I save?"
    assert timeline[2]["think"] == "Need to ask user for notes value."
    assert timeline[3]["text"] == "Set notes to confirmed_v2."
    assert timeline[3]["usersim_think"] == "User wants confirmed_v2."

    # Full end-to-end HTML render + node --check
    world = _make_v710_world()
    spec = apply_perturbations(
        compile_task_plan(world, _make_single_write_plan()), ("U4_missing_write_param",), seed=1
    )
    ds_path = export_arrow_jsonl([spec], tmp_path / "dataset.jsonl")
    r_dir = tmp_path / "rollout"
    r_dir.mkdir()
    ep_row = {
        "task_id": spec.task_id,
        "world_id": spec.world_id,
        "scenario_id": spec.scenario_id,
        "archetype": spec.archetype,
        "category": spec.category,
        "discovery_mode": "direct_named",
        "arm": "primary",
        "attempt": 1,
        "model": "TestModel",
        "turns_used": 15,
        "silent_turns": 0,
        "tgc": 1.0,
        "i_tgc": 1.0,
        "collateral": 0,
        "prohibited_asks": 0,
        "reasoning_tokens": 200,
        "prompt_tokens": 1000,
        "cached_tokens": 800,
        "cost_usd": 0.01,
        "hygiene": {"hygiene_clean": True},
        "decision_episode_gate": {"verdict": "pass"},
        "messages": msgs,
    }
    (r_dir / "results.jsonl").write_text(json.dumps(ep_row) + "\n", encoding="utf-8")
    (r_dir / "episodes.jsonl").write_text(json.dumps(ep_row) + "\n", encoding="utf-8")
    (r_dir / "summary.json").write_text(
        json.dumps(
            {"blind_pass_at_1_count": 1, "blind_pass_at_2_count": 1, "cache_hit_rate": 0.8, "estimated_cost_usd": 0.01}
        ),
        encoding="utf-8",
    )
    (r_dir / "usersim_traces.jsonl").write_text(
        json.dumps(
            {
                "stage": "USERSIM_TURN",
                "task_id": spec.task_id,
                "question": "What note text should I save?",
                "response": "Set notes to confirmed_v2.",
                "thinking": "User wants confirmed_v2.",
                "retried": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    data = build_showcase_data(dataset_jsonl=ds_path, rollout_dir=r_dir)
    html = render_showcase_html(data)
    # Check zero banned raw internal jargon in visible HTML (outside DATA JSON)
    visible_html = re.sub(r"<script>.*?</script>", "", html, flags=re.DOTALL)
    for banned in ("I-TGC", "ProofGate", "DecisionGate", "k_allowed"):
        assert banned not in visible_html

    # Extract <script> and verify with node --check
    m = re.search(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert m is not None
    js_path = tmp_path / "check.js"
    js_path.write_text(m.group(1), encoding="utf-8")
    proc = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"node --check failed: {proc.stderr}"
