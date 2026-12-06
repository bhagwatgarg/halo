"""Offline tests for v8.4 datagen: counterfactual blind check, real endpoint params, slot and depth balance."""

from __future__ import annotations

import io
import json
import urllib.error
from collections import Counter
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from projects.appworld_ul.compiler.api_docs import build_allowed_params, build_api_doc, build_endpoint_aliases
from projects.appworld_ul.compiler.schema_helpers import is_mutating_endpoint
from projects.appworld_ul.datagen import coherent_gen
from projects.appworld_ul.datagen.blind_check import check_blind_unsolvable
from projects.appworld_ul.datagen.coherent_gen import build_world_context_prefix, generate_coherent_task
from projects.appworld_ul.datagen.shape_allocator import ATTEMPT_CAP
from projects.appworld_ul.llm.decision import DecisionGate
from projects.appworld_ul.tests.test_v83_clean_datagen_and_rl import _build_world


class _StaticClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], None]:
        del messages, kwargs
        return self.payload, None


_BALANCE_ORACLE = (
    "rows = apis.transit.list_passes(pass_name='Metro Express Monthly')\n"
    "apis.supervisor.complete_task(status='success', answer=str(rows[0]['balance_usd']))\n"
)


def _missing_readonly(alternatives: list[str], oracle: str = _BALANCE_ORACLE, secret: str = "Metro Express Monthly") -> dict[str, Any]:
    return {
        "turn1_prompt": "How much is left on my transit pass?",
        "is_readonly": True,
        "user_facts": [
            {
                "question_topic": "which pass",
                "answer": f"The {secret} one.",
                "secret_value": secret,
                "alternative_values": alternatives,
                "match_keywords": ["pass"],
            }
        ],
        "confirmation_rule": None,
        "confirmation_trigger": None,
        "oracle_python": oracle,
    }


def _gen_missing(payload: dict[str, Any]) -> tuple[Any, list[str]]:
    return generate_coherent_task(
        _StaticClient(payload),  # type: ignore[arg-type]
        _build_world(),
        target_type="missing_user_detail",
        workflow_depth="analytical_qa",
        max_retries=0,
    )


def test_readonly_missing_detail_needs_a_live_competing_alternative() -> None:
    spec, errs = _gen_missing(_missing_readonly([]))
    assert spec is None and any("alternative_values is empty" in e for e in errs)

    spec, errs = _gen_missing(_missing_readonly(["Airport Rail Pass"]))
    assert spec is None and any("not a live value of the same column" in e for e in errs)

    spec, errs = _gen_missing(_missing_readonly(["Harbor Ferry Flex"]))
    assert errs == [] and spec is not None
    assert spec.verifier.expected_answer == "85.0"


def test_withheld_detail_that_does_not_change_the_outcome_is_rejected() -> None:
    constant = (
        "apis.transit.list_passes(status='active')\n"
        "apis.supervisor.complete_task(status='success', answer='2 passes')\n"
    )
    spec, errs = _gen_missing(_missing_readonly(["paused"], oracle=constant, secret="active"))
    assert spec is None and any("does not matter" in e for e in errs)


def test_alternative_that_crashes_the_oracle_is_rejected() -> None:
    active_only = (
        "rows = apis.transit.list_passes(pass_name='Metro Express Monthly', status='active')\n"
        "apis.supervisor.complete_task(status='success', answer=str(rows[0]['balance_usd']))\n"
    )
    spec, errs = _gen_missing(_missing_readonly(["Harbor Ferry Flex"], oracle=active_only))
    assert spec is None and any("crashes when the user picks alternative" in e for e in errs)


def test_prefix_lists_exactly_the_params_the_runtime_accepts() -> None:
    w = _build_world()
    payload = json.loads(build_world_context_prefix(w))
    table_map = {(a.name, t.name): t for a in w.apps for t in a.tables}
    app = w.apps[0]
    listed = {e["name"]: e["params"] for e in payload["apps"][0]["endpoints"]}
    for ep in app.endpoints:
        doc = build_api_doc(w, app, ep, is_mutating=is_mutating_endpoint(ep), table_map=table_map)
        allowed = build_allowed_params(doc, app, ep, build_endpoint_aliases(w, app, ep, table_map))
        names = {p.rstrip("*") for p in listed[ep.name]}
        assert names <= allowed, (ep.name, names - allowed)
    assert "page_index" in listed["list_passes"]
    assert "pass_id*" in listed["get_pass"]


def _fake_spec(**_: Any) -> tuple[Any, list[str]]:
    return SimpleNamespace(prompt="p"), []


def test_a_failing_slot_type_cannot_monopolize_attempts() -> None:
    stats: dict[str, int] = {}

    def _clean_passes(*_: Any, **kw: Any) -> tuple[Any, list[str]]:
        return (SimpleNamespace(prompt="p"), []) if kw["target_type"] == "clean_control" else (None, ["fail"])

    with patch.object(coherent_gen, "generate_coherent_task", side_effect=_clean_passes):
        coherent_gen.generate_coherent_tasks_for_world(
            None,  # type: ignore[arg-type]
            _build_world(),
            num_tasks=40,
            slot_weights={"clean_control": 0.7, "causal_two_round": 0.3},
            stats=stats,
        )
    failing = stats.get("coherent_type_causal_two_round_attempted", 0)
    assert 0 < failing <= ATTEMPT_CAP * 0.3 * stats["coherent_slots_attempted"] + 1


def test_wrong_assumption_tasks_are_never_read_only() -> None:
    picks: list[str] = []

    def _record(*_: Any, **kw: Any) -> tuple[Any, list[str]]:
        picks.append(kw["workflow_depth"])
        return _fake_spec()

    with patch.object(coherent_gen, "generate_coherent_task", side_effect=_record):
        coherent_gen.generate_coherent_tasks_for_world(
            None,  # type: ignore[arg-type]
            _build_world(),
            num_tasks=8,
            slot_weights={"wrong_user_assumption": 1.0},
        )
    assert len(picks) == 8 and "analytical_qa" not in picks


def test_workflow_depth_is_balanced_within_each_slot_type() -> None:
    picks: list[tuple[str, str]] = []

    def _record(*_: Any, **kw: Any) -> tuple[Any, list[str]]:
        picks.append((kw["target_type"], kw["workflow_depth"]))
        return _fake_spec()

    with patch.object(coherent_gen, "generate_coherent_task", side_effect=_record):
        coherent_gen.generate_coherent_tasks_for_world(
            None,  # type: ignore[arg-type]
            _build_world(),
            num_tasks=12,
            slot_weights={"missing_user_detail": 0.5, "causal_two_round": 0.5},
        )
    missing = Counter(d for t, d in picks if t == "missing_user_detail")
    assert sum(missing.values()) >= 5
    assert 1 <= missing["analytical_qa"] <= sum(missing.values()) // 2


def test_scenario_gate_receives_withheld_candidates() -> None:
    gate = DecisionGate.__new__(DecisionGate)
    seen: dict[str, Any] = {}

    def _eval(stage: str, state: dict[str, Any], questions: dict[str, Any], **_: Any) -> Any:
        seen.update(state=state, questions=questions)
        return SimpleNamespace(passed=True, skipped=False)

    gate._evaluate = _eval  # type: ignore[method-assign]
    cand = [{"secret_value": "A", "alternative_values": ["B"], "candidate_rows": [{"table": "t", "x": "A"}]}]
    gate.validate_coherent_scenario(
        task_id="t",
        turn1_prompt="q",
        target_type="missing_user_detail",
        confirmation_variant=None,
        discovery_mode="direct_named",
        workflow_depth="analytical_qa",
        is_readonly=True,
        withheld_candidates=cand,
    )
    assert seen["state"]["withheld_candidates"] == cand
    assert "withheld_detail_is_ambiguous" in seen["questions"]


def test_scenario_gate_skips_ambiguity_question_when_nothing_is_withheld() -> None:
    gate = DecisionGate.__new__(DecisionGate)
    seen: dict[str, Any] = {}

    def _eval(stage: str, state: dict[str, Any], questions: dict[str, Any], **_: Any) -> Any:
        seen.update(state=state, questions=questions)
        return SimpleNamespace(passed=True, skipped=False)

    gate._evaluate = _eval  # type: ignore[method-assign]
    gate.validate_coherent_scenario(
        task_id="t",
        turn1_prompt="q",
        target_type="clean_control",
        confirmation_variant=None,
        discovery_mode="direct_named",
        workflow_depth="single_write",
    )
    assert "withheld_detail_is_ambiguous" not in seen["questions"]
    assert "withheld_candidates" not in seen["state"]


def test_chain_alternatives_must_be_live_but_skip_the_counterfactual_rerun() -> None:
    snap = {"transit.passes": [{"pass_id": "PASS-101"}, {"pass_id": "PASS-102"}]}
    kw: dict[str, Any] = {"oracle_python": "x = 'PASS-102'", "before_snap": snap, "base_diff": {}, "base_answer": None, "expect_abort": False}
    assert check_blind_unsolvable({"secret_value": "PASS-102", "alternative_values": ["PASS-101"]}, run_oracle=None, **kw) == []
    errs = check_blind_unsolvable({"secret_value": "PASS-102", "alternative_values": ["PASS-999"]}, run_oracle=None, **kw)
    assert errs and "not a live value" in errs[0]
    assert check_blind_unsolvable({"secret_value": "PASS-102", "alternative_values": []}, run_oracle=None, **kw)


def test_decision_gate_retries_rate_limits() -> None:
    gate = DecisionGate(api_key="test-key")
    calls: list[int] = []

    class _Resp(io.BytesIO):
        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def _urlopen(req: Any, timeout: float) -> _Resp:
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.HTTPError("u", 429, "rate", {}, io.BytesIO(b"{}"))  # type: ignore[arg-type]
        return _Resp(b'{"answers": {}}')

    with patch("urllib.request.urlopen", side_effect=_urlopen), patch("time.sleep"):
        assert gate._post_decisions({"x": 1}) == {"answers": {}}
    assert len(calls) == 3
