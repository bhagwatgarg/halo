"""Task verification: blind check, multi-gap facts, record choices, shapes, operations, triggers and the scenario gate."""

from __future__ import annotations

import io
import json
import urllib.error
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from projects.appworld_ul.compiler.api_docs import build_allowed_params, build_api_doc, build_endpoint_aliases
from projects.appworld_ul.compiler.oracle_helpers import oracle_helper_lines, with_oracle_helpers
from projects.appworld_ul.compiler.schema import ColumnIR, TableIR
from projects.appworld_ul.compiler.schema_helpers import is_mutating_endpoint
from projects.appworld_ul.datagen.blind_check import check_blind_unsolvable
from projects.appworld_ul.datagen.coherent_gen import (
    _record_choice_hint,
    build_world_context_prefix,
    generate_coherent_task,
)
from projects.appworld_ul.datagen.record_choice import (
    describe_candidate_group,
    describe_container_choice,
    find_candidate_groups,
    find_container_groups,
    names_a_record,
)
from projects.appworld_ul.datagen.task_plan import _repl_preamble
from projects.appworld_ul.datagen.verification import (
    _check_confirmation_trigger,
    _check_multi_gap_shape,
    _writes_beyond_page_one,
    execute_oracle_probe,
)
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


def _missing_readonly(
    alternatives: list[str], oracle: str = _BALANCE_ORACLE, secret: str = "Metro Express Monthly"
) -> dict[str, Any]:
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


def test_chain_alternatives_must_be_live_but_skip_the_counterfactual_rerun() -> None:
    snap = {"transit.passes": [{"pass_id": "PASS-101"}, {"pass_id": "PASS-102"}]}
    kw: dict[str, Any] = {
        "oracle_python": "x = 'PASS-102'",
        "before_snap": snap,
        "base_diff": {},
        "base_answer": None,
        "expect_abort": False,
    }
    assert (
        check_blind_unsolvable({"secret_value": "PASS-102", "alternative_values": ["PASS-101"]}, run_oracle=None, **kw)
        == []
    )
    errs = check_blind_unsolvable(
        {"secret_value": "PASS-102", "alternative_values": ["PASS-999"]}, run_oracle=None, **kw
    )
    assert errs and "not a live value" in errs[0]
    assert check_blind_unsolvable({"secret_value": "PASS-102", "alternative_values": []}, run_oracle=None, **kw)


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


def _two_gap_payload(**fact_overrides: Any) -> dict[str, Any]:
    return {
        "turn1_prompt": "Please update the note on one of my transit passes.",
        "is_readonly": False,
        "user_facts": [
            {
                "question_topic": "which pass",
                "answer": "The Harbor Ferry Flex one.",
                "secret_value": "Harbor Ferry Flex",
                "alternative_values": ["Metro Express Monthly"],
                "match_keywords": ["pass"],
            },
            {
                "question_topic": "new note text",
                "answer": "Make it say Summer Commute.",
                "secret_value": "Summer Commute",
                "alternative_values": ["Winter Commute"],
                "match_keywords": ["note"],
                **fact_overrides,
            },
        ],
        "confirmation_rule": None,
        "confirmation_trigger": None,
        "oracle_python": (
            "rows = apis.transit.list_passes(pass_name='Harbor Ferry Flex')\n"
            "apis.transit.update_pass(pass_id=rows[0]['pass_id'], note='Summer Commute')\n"
            "apis.supervisor.complete_task(status='success')\n"
        ),
    }


def _gen(payload: dict[str, Any], variant: str) -> tuple[Any, list[str]]:
    return generate_coherent_task(
        _StaticClient(payload),  # type: ignore[arg-type]
        _build_world(),
        target_type="multi_gap",
        confirmation_variant=variant,
        max_retries=0,
    )


def test_multi_gap_independent_facts_can_be_asked_together() -> None:
    spec, errs = _gen(_two_gap_payload(), "independent_gaps")
    assert errs == [] and spec is not None
    assert spec.category == "compositional"
    assert [k.depends_on_id for k in spec.k_allowed] == [None, None]


def test_multi_gap_ambiguity_after_answer_locks_the_second_fact() -> None:
    spec, errs = _gen(_two_gap_payload(depends_on_previous=True), "ambiguity_after_answer")
    assert errs == [] and spec is not None
    assert spec.k_allowed[1].depends_on_id == spec.k_allowed[0].item_id


def test_multi_gap_every_fact_must_pass_the_blind_check() -> None:
    spec, errs = _gen(_two_gap_payload(alternative_values=[]), "independent_gaps")
    assert spec is None and any("alternative_values is empty" in e for e in errs)


def test_multi_gap_shape_rules() -> None:
    fact = {"secret_value": "a"}
    assert _check_multi_gap_shape("independent_gaps", [fact], None)
    assert _check_multi_gap_shape("independent_gaps", [fact, fact], {"x": 1})
    assert _check_multi_gap_shape("ambiguity_after_answer", [fact, fact], None)
    assert not _check_multi_gap_shape("ambiguity_after_answer", [fact, {**fact, "depends_on_previous": True}], None)
    assert _check_multi_gap_shape("gap_plus_confirmation", [fact], None)
    assert not _check_multi_gap_shape("gap_plus_confirmation", [fact], {"x": 1})


def test_multi_gap_needs_a_record_choice() -> None:
    payload = _two_gap_payload()
    payload["user_facts"][0] = {
        **payload["user_facts"][0],
        "secret_value": "Night Owl",
        "alternative_values": ["Early Bird"],
    }
    payload["oracle_python"] = (
        "apis.transit.update_pass(pass_id='PASS-101', note='Night Owl Summer Commute')\\n"
        "apis.supervisor.complete_task(status='success')\\n"
    )
    spec, errs = _gen(payload, "independent_gaps")
    assert spec is None and any("picks between existing records" in e for e in errs)


def _world_with_packed_kits() -> Any:
    world = _build_world()
    rows = list(world.apps[0].tables[0].seed_rows)
    extra = {**rows[0], "pass_id": "PASS-103", "pass_name": "Riverside Day Saver", "note": "Weekday commute"}
    tbl = world.apps[0].tables[0].model_copy(update={"seed_rows": [*rows, extra]})
    app = world.apps[0].model_copy(update={"tables": [tbl]})
    return world.model_copy(update={"apps": [app]})


def test_candidate_groups_are_rows_that_share_a_value() -> None:
    world = _world_with_packed_kits()
    groups = find_candidate_groups(world)
    active = next(g for g in groups if g.column == "status" and g.value == "active")
    assert set(active.primary_keys) == {"PASS-101", "PASS-103"}
    assert "Riverside Day Saver" in describe_candidate_group(active)
    assert names_a_record(world, "PASS-103") and names_a_record(world, "metro express monthly")
    assert not names_a_record(world, "Summer Commute")


def test_paginated_batch_needs_a_row_beyond_page_one() -> None:
    world = _build_world().model_copy(update={"page_size": 1})
    assert _writes_beyond_page_one(world, {"transit.passes": {"PASS-102": {"note": "x"}}})
    assert not _writes_beyond_page_one(world, {"transit.passes": {"PASS-101": {"note": "x"}}})
    assert not _writes_beyond_page_one(world, {"transit.passes": {"PASS-999": {"note": "new row"}}})


def test_a_write_that_points_to_a_page_two_record_counts_as_paginated() -> None:
    world = _playlist_world().model_copy(update={"page_size": 1})
    assert _writes_beyond_page_one(world, {"transit.songs": {"S9": {"song_id": "S9", "pass_id": "PASS-102"}}})
    assert not _writes_beyond_page_one(world, {"transit.songs": {"S9": {"song_id": "S9", "pass_id": "PASS-101"}}})


def test_requested_operation_is_checked() -> None:
    spec, errs = generate_coherent_task(
        _StaticClient(_two_gap_payload()),  # type: ignore[arg-type]
        _build_world(),
        target_type="multi_gap",
        confirmation_variant="independent_gaps",
        action_verb="delete",
        max_retries=0,
    )
    assert spec is None and any("main write must be a `delete`" in e for e in errs)


def test_confirmation_trigger_accepts_a_unique_bare_table_name() -> None:
    world = _build_world()
    snap = {"transit.passes": list(world.apps[0].tables[0].seed_rows)}
    trig = {
        "kind": "violated_threshold",
        "table": "passes",
        "pk": "PASS-102",
        "column": "balance_usd",
        "operator": "<",
        "stated_limit": 100,
        "actual_value": 140.0,
        "cue_in": "turn1",
    }
    turn1 = "Top up my ferry pass, it should still be under 100."
    assert (
        _check_confirmation_trigger(world, snap, turn1, [], {"x": 1}, trig, is_neg_ctrl=False, expect_abort=False)
        == []
    )
    bad = {**trig, "table": "cards"}
    assert _check_confirmation_trigger(world, snap, turn1, [], {"x": 1}, bad, is_neg_ctrl=False, expect_abort=False)


def test_secret_used_only_to_pick_a_row_client_side_passes_through_the_rerun() -> None:
    by_name = (
        "rows = _scan_all('transit', 'list_passes')\n"
        "p = next(r for r in rows if r['pass_name'] == 'Metro Express Monthly')\n"
        "apis.supervisor.complete_task(status='success', answer=str(p['balance_usd']))\n"
    )
    spec, errs = _gen_missing(_missing_readonly(["Harbor Ferry Flex"], oracle=by_name))
    assert errs == [] and spec is not None


def test_a_write_that_changes_nothing_is_named() -> None:
    same_note = "apis.transit.update_pass(**_ak('transit'), pass_id='PASS-101', note='Weekday commute')\napis.supervisor.complete_task(status='success')\n"
    spec, errs = generate_coherent_task(
        _StaticClient(
            {
                "turn1_prompt": "Set the note on my monthly pass to Weekday commute.",
                "is_readonly": False,
                "user_facts": [],
                "oracle_python": same_note,
            }
        ),  # type: ignore[arg-type]
        _build_world(),
        target_type="clean_control",
        max_retries=0,
    )
    assert spec is None and any("0 DB mutations" in e and "transit.update_pass" in e for e in errs)


def test_oracle_helpers_are_predefined() -> None:
    oracle = (
        "rows = _scan_all('transit', 'list_passes', status='active')\n"
        "apis.transit.update_pass(**_ak('transit'), pass_id=rows[0]['pass_id'], note='Night bus')\n"
        "apis.supervisor.complete_task(status='success')\n"
    )
    spec, errs = generate_coherent_task(
        _StaticClient(
            {
                "turn1_prompt": "Change the note on my active pass to Night bus.",
                "is_readonly": False,
                "user_facts": [],
                "oracle_python": oracle,
            }
        ),  # type: ignore[arg-type]
        _build_world(),
        target_type="clean_control",
        max_retries=0,
    )
    assert errs == [] and spec is not None
    assert spec.oracle_code_turns[0].startswith("prof = apis.supervisor.show_profile()")


def test_prefix_marks_exactly_the_fields_list_responses_leave_out() -> None:
    world = _build_world()
    passes = world.apps[0].tables[0]
    hidden_tbl = TableIR.model_validate(
        {**passes.model_dump(), "prose_columns": ("note",), "prose_embedded_fields": ("balance_usd",)}
    )
    app = world.apps[0].model_copy(update={"tables": [hidden_tbl, *world.apps[0].tables[1:]]})
    world = world.model_copy(update={"apps": [app]})
    (tbl,) = [t for t in json.loads(build_world_context_prefix(world))["apps"][0]["tables"] if t["name"] == "passes"]
    assert tbl["not_in_api_responses"] == ["balance_usd"]
    probe = "rows = _scan_all('transit', 'list_passes')\napis.supervisor.complete_task(status='success', answer=str('balance_usd' in rows[0]))\n"
    _diff, answer, *_rest, err = execute_oracle_probe(world, with_oracle_helpers(world, probe))
    assert err is None and answer == "False"


def test_scan_all_reads_an_endpoint_without_pages_in_one_call() -> None:
    oracle = "rows = _scan_all('transit', 'get_pass', pass_id='PASS-101')\napis.supervisor.complete_task(status='success', answer=rows[0]['pass_name'])\n"
    spec, errs = generate_coherent_task(
        _StaticClient(
            {
                "turn1_prompt": "What is the name of my pass PASS-101?",
                "is_readonly": True,
                "user_facts": [],
                "oracle_python": oracle,
            }
        ),  # type: ignore[arg-type]
        _build_world(),
        target_type="clean_control",
        max_retries=0,
    )
    assert errs == [] and spec is not None and spec.verifier.expected_answer == "Metro Express Monthly"


def test_legacy_planner_preamble_still_starts_with_the_shared_helpers() -> None:
    world = _build_world()
    assert _repl_preamble(world, ["transit"]).startswith("\n".join(oracle_helper_lines(world, ["transit"])))


def _readonly_payload(oracle: str) -> dict[str, Any]:
    return {
        "turn1_prompt": "How many transit passes do I have in total?",
        "is_readonly": True,
        "user_facts": [],
        "oracle_python": oracle,
    }


def test_read_only_answer_must_need_records_beyond_page_one() -> None:
    world = _build_world().model_copy(update={"page_size": 1})
    count_all = "rows = _scan_all('transit', 'list_passes')\napis.supervisor.complete_task(status='success', answer=str(len(rows)))\n"
    first_only = "p = apis.transit.get_pass(pass_id='PASS-101')\napis.supervisor.complete_task(status='success', answer=p['pass_name'])\n"
    ok, errs = generate_coherent_task(
        _StaticClient(_readonly_payload(count_all)),
        world,
        target_type="clean_control",
        workflow_depth="analytical_qa",
        max_retries=0,
    )  # type: ignore[arg-type]
    assert errs == [] and ok is not None
    bad, errs = generate_coherent_task(
        _StaticClient(_readonly_payload(first_only)),
        world,
        target_type="clean_control",
        workflow_depth="analytical_qa",
        max_retries=0,
    )  # type: ignore[arg-type]
    assert bad is None and any("beyond page 1" in e for e in errs)


def _playlist_world() -> Any:
    world = _build_world()
    songs = TableIR(
        name="songs",
        primary_key="song_id",
        columns=[
            ColumnIR(name="song_id", col_type="str", nullable=False),
            ColumnIR(name="song_title", col_type="str", nullable=False),
            ColumnIR(name="pass_id", col_type="str", nullable=False, foreign_key="passes.pass_id"),
        ],
        seed_rows=[
            {"song_id": "S1", "song_title": "Blue Train", "pass_id": "PASS-101"},
            {"song_id": "S2", "song_title": "Red Line", "pass_id": "PASS-101"},
            {"song_id": "S3", "song_title": "Ferry Song", "pass_id": "PASS-102"},
            {"song_id": "S4", "song_title": "Harbor Waltz", "pass_id": "PASS-102"},
        ],
    )
    app = world.apps[0].model_copy(update={"tables": [*world.apps[0].tables, songs]})
    return world.model_copy(update={"apps": [app]})


def test_container_choice_offers_a_second_choice_inside_the_first() -> None:
    (groups,) = find_container_groups(_playlist_world())
    assert {g.value for g in groups} == {"PASS-101", "PASS-102"}
    text = describe_container_choice(groups, 0)
    assert "depends_on_previous=true" in text and "user_facts[0] is which pass_id" in text


def test_page_two_slots_get_a_record_choice_that_includes_a_page_two_row() -> None:
    world = _playlist_world().model_copy(update={"page_size": 2})
    songs = [g for g in find_candidate_groups(world) if g.table == "transit.songs" and g.column == "pass_id"]
    assert {g.value: g.pages for g in songs} == {"PASS-101": (1, 1), "PASS-102": (2, 2)}
    hints = {_record_choice_hint(None, songs, [], seed, page_two=True) for seed in range(20)}
    assert all("PASS-102" in h and "page 2" in h for h in hints)
    assert any("PASS-101" in str(_record_choice_hint(None, songs, [], seed, page_two=False)) for seed in range(20))
