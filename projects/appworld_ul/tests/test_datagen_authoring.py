"""Authoring prompt and feedback: per-slot rules, retry history with every error, and specific gate feedback."""

from __future__ import annotations

import json
from typing import Any, get_args

from projects.appworld_ul.compiler.providers import BudgetExceededError
from projects.appworld_ul.datagen.coherent_gen import (
    _COHERENT_SYSTEM_TEMPLATE,
    _CONFIRMATION_RULES,
    _TYPE_RULES,
    _retry_feedback,
    _rules_for,
    generate_coherent_task,
    generate_coherent_tasks_for_world,
)
from projects.appworld_ul.datagen.verification import SlotContext, verify_candidate
from projects.appworld_ul.llm.decision import DecisionCheck, DecisionReport
from projects.appworld_ul.tests.test_v83_clean_datagen_and_rl import _build_world
from projects.appworld_ul.user_sim.perturb_core import UnifiedPerturbationType


def test_type_rules_cover_exactly_the_slot_types() -> None:
    assert set(_TYPE_RULES) == set(get_args(UnifiedPerturbationType))


def test_each_slot_gets_only_the_rules_it_needs() -> None:
    clean = _rules_for("clean_control", None)
    assert clean == _TYPE_RULES["clean_control"]
    gaps = _rules_for("multi_gap", "independent_gaps")
    assert _TYPE_RULES["missing_user_detail"] in gaps and _CONFIRMATION_RULES not in gaps
    assert _CONFIRMATION_RULES in _rules_for("multi_gap", "gap_plus_confirmation")
    assert _CONFIRMATION_RULES in _rules_for("task_relevant_confirmation", "negative_control")
    assert "`multi_gap`" not in _COHERENT_SYSTEM_TEMPLATE and "STRUCTURED CONFIRMATION TRIGGER" not in _COHERENT_SYSTEM_TEMPLATE


def test_request_carries_the_slot_rules() -> None:
    seen: list[list[dict[str, str]]] = []

    class _Client:
        def complete_json(self, messages: list[dict[str, str]], **_: Any) -> tuple[dict[str, Any], None]:
            seen.append(messages)
            return {}, None

    generate_coherent_task(_Client(), _build_world(), target_type="wrong_user_assumption", max_retries=1)  # type: ignore[arg-type]
    assert json.loads(seen[0][1]["content"])["rules_for_this_task"] == _rules_for("wrong_user_assumption", None)
    assert "Attempt 1 failed verification" in seen[1][-1]["content"]


def test_retry_feedback_keeps_every_attempt() -> None:
    text = _retry_feedback([["leaked secret"], ["oracle crashed", "unbound secret"]], None)
    assert "Attempt 1 failed verification:\n- leaked secret" in text
    assert "Attempt 2 failed verification:\n- oracle crashed\n- unbound secret" in text
    assert "earlier fix" in text


def test_verification_reports_errors_from_every_stage_that_can_run() -> None:
    ctx = SlotContext(
        world_ir=_build_world(),
        target_type="clean_control",
        variant=None,
        discovery_mode="direct_named",
        workflow_depth="batch_multi_row",
        action_verb=None,
        native_app_count=1,
    )
    raw = {
        "turn1_prompt": "Please update the note on my Metro Express Monthly pass, thx",
        "is_readonly": False,
        "user_facts": [],
        "oracle_python": "apis.transit.update_pass(pass_id='PASS-101', note='Weekend only')\napis.supervisor.complete_task(status='success')\n",
    }
    cand, errs = verify_candidate(raw, ctx)
    assert cand is None
    assert any("banned slang" in e for e in errs)
    assert any("mutate >= 2 rows" in e for e in errs)


def test_gate_feedback_says_what_the_reviewer_saw() -> None:
    report = DecisionReport(
        passed=False,
        model="m",
        checks={"actionable_interactive_flow": DecisionCheck(name="actionable_interactive_flow", passed=False, probability_true=0.2, confidence=0.8)},
        failed_checks=("actionable_interactive_flow",),
    )
    (line,) = report.failure_guidance()
    assert "rejected because: Phrases a write or interactive task as a read-only question" in line
    assert "reviewer confidence 80%" in line and "Fix:" in line


def test_retry_repairs_the_last_output() -> None:
    text = _retry_feedback([["leaked secret"]], {"turn1_prompt": "Fix my pass", "oracle_python": "x = 1"})
    assert '"turn1_prompt": "Fix my pass"' in text and "change only the fields these errors concern" in text


def test_a_spent_budget_keeps_the_tasks_a_world_already_accepted() -> None:
    oracle = "rows = _scan_all('transit', 'list_passes', status='active')\napis.supervisor.complete_task(status='success', answer=str(len(rows)))\n"
    payload = {"turn1_prompt": "How many of my transit passes are active right now?", "is_readonly": True, "user_facts": [], "oracle_python": oracle}
    calls: list[int] = []

    class _Client:
        def complete_json(self, messages: list[dict[str, str]], **_: Any) -> tuple[dict[str, Any], None]:
            calls.append(1)
            if len(calls) > 1:
                raise BudgetExceededError("USD cost budget exhausted")
            return payload, None

    stats: dict[str, int] = {}
    outcomes: list[dict[str, Any]] = []
    tasks = generate_coherent_tasks_for_world(
        _Client(),  # type: ignore[arg-type]
        _build_world(),
        num_tasks=4,
        seed=3,
        borrowed_distractors=[],
        persona=None,
        decision_gate=None,
        stats=stats,
        slot_weights={"clean_control": 1.0},
        outcomes=outcomes,
    )
    assert len(tasks) == 1 and stats["stopped_by_budget"] == 1
    (record,) = outcomes
    assert record["accepted"] and record["last_errors"] == [] and record["picks"]["slot_type"] == "clean_control"
