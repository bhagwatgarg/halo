"""Offline tests for v8.5 datagen: everyday-app domains, multi-gap tasks, paginated bulk, kept workflow depth."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from projects.appworld_ul.compiler.schema import EndpointIR
from projects.appworld_ul.datagen import coherent_gen
from projects.appworld_ul.datagen.balancer import DiversityBalancer
from projects.appworld_ul.datagen.coherent_gen import (
    _check_confirmation_trigger,
    _check_multi_gap_shape,
    _mutates_row_beyond_page_one,
    generate_coherent_task,
)
from projects.appworld_ul.datagen.personas import PERSONAL_DOMAIN_CATS
from projects.appworld_ul.datagen.record_choice import describe_candidate_group, find_candidate_groups, names_a_record
from projects.appworld_ul.datagen.shape_allocator import FLOOR_MIN_ATTEMPTS, ShapeAllocator
from projects.appworld_ul.datagen.world_gen import get_domains, missing_feature_issues
from projects.appworld_ul.tests.test_v83_clean_datagen_and_rl import _build_world


class _StaticClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], None]:
        del messages, kwargs
        return self.payload, None


def test_training_domains_are_personal_and_balanced_per_domain() -> None:
    domains = get_domains("train")
    assert {str(d["category"]) for d in domains} <= PERSONAL_DOMAIN_CATS
    assert sum(d["category"] == "personal_apps" for d in domains) >= 15
    bal = DiversityBalancer()
    picks = []
    for i in range(60):
        setting = bal.pick_setting_kind(i)
        assert setting == "personal"
        picks.append(bal.pick_domain(domains, i, setting_kind=setting))
    cats = Counter(str(d["category"]) for d in picks)
    assert 0.55 <= cats["personal_apps"] / len(picks) <= 0.75
    assert max(Counter(d["domain_id"] for d in picks).values()) / len(picks) <= 0.08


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


def test_paginated_batch_needs_a_row_beyond_page_one() -> None:
    world = _build_world().model_copy(update={"page_size": 1})
    assert _mutates_row_beyond_page_one(world, {"transit.passes": {"PASS-102": {"note": "x"}}})
    assert not _mutates_row_beyond_page_one(world, {"transit.passes": {"PASS-101": {"note": "x"}}})
    assert not _mutates_row_beyond_page_one(world, {"transit.passes": {"PASS-999": {"note": "new row"}}})


def test_structural_depth_survives_the_lever_cap() -> None:
    picks: list[tuple[str, str]] = []

    def _record(*_: Any, **kw: Any) -> tuple[Any, list[str]]:
        picks.append((kw["workflow_depth"], kw["discovery_mode"]))
        return SimpleNamespace(prompt="p"), []

    world = _build_world().model_copy(update={"page_size": 1})
    with patch.object(coherent_gen, "generate_coherent_task", side_effect=_record):
        coherent_gen.generate_coherent_tasks_for_world(
            None,  # type: ignore[arg-type]
            world,
            num_tasks=14,
            slot_weights={"multi_gap": 1.0},
        )
    depths = Counter(d for d, _ in picks)
    assert depths["paginated_batch"] >= 2
    assert "analytical_qa" not in depths


def test_confirmation_trigger_accepts_a_unique_bare_table_name() -> None:
    world = _build_world()
    snap = {"transit.passes": list(world.apps[0].tables[0].seed_rows)}
    trig = {
        "kind": "violated_threshold", "table": "passes", "pk": "PASS-102", "column": "balance_usd",
        "operator": "<", "stated_limit": 100, "actual_value": 140.0, "cue_in": "turn1",
    }
    turn1 = "Top up my ferry pass, it should still be under 100."
    assert _check_confirmation_trigger(world, snap, turn1, [], {"x": 1}, trig, is_neg_ctrl=False, expect_abort=False) == []
    bad = {**trig, "table": "cards"}
    assert _check_confirmation_trigger(world, snap, turn1, [], {"x": 1}, bad, is_neg_ctrl=False, expect_abort=False)


def test_shape_allocator_caps_a_failing_shape_and_shuts_it_off() -> None:
    alloc = ShapeAllocator({"easy": 0.6, "mid": 0.2, "broken": 0.2})
    picks: Counter[str] = Counter()
    for i in range(100):
        shape = alloc.pick("t", ["easy", "mid", "broken"], i)
        picks[shape] += 1
        if shape != "broken":
            alloc.record_pass("t", shape)
    assert picks["broken"] <= FLOOR_MIN_ATTEMPTS
    assert alloc.report()["t"]["broken"]["below_floor"] is True
    assert picks["easy"] > picks["mid"] > 0


def test_shape_allocator_balances_accepted_tasks_not_attempts() -> None:
    alloc = ShapeAllocator({"a": 0.5, "b": 0.5})
    accepted: Counter[str] = Counter()
    for i in range(60):
        shape = alloc.pick("t", ["a", "b"], i)
        if shape == "a" or i % 2 == 0:
            alloc.record_pass("t", shape)
            accepted[shape] += 1
    assert abs(accepted["a"] - accepted["b"]) <= 3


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


def test_multi_gap_needs_a_record_choice() -> None:
    payload = _two_gap_payload()
    payload["user_facts"][0] = {**payload["user_facts"][0], "secret_value": "Night Owl", "alternative_values": ["Early Bird"]}
    payload["oracle_python"] = (
        "apis.transit.update_pass(pass_id='PASS-101', note='Night Owl Summer Commute')\\n"
        "apis.supervisor.complete_task(status='success')\\n"
    )
    spec, errs = _gen(payload, "independent_gaps")
    assert spec is None and any("picks between existing records" in e for e in errs)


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


def test_world_feature_check_requires_a_delete_endpoint() -> None:
    world = _build_world()
    assert any("MISSING_DELETE_ENDPOINT" in i for i in missing_feature_issues(world, {"require_delete_endpoint": True}))
    app = world.apps[0]
    with_delete = app.model_copy(update={"endpoints": [*app.endpoints, EndpointIR(name="delete_pass", kind="delete", table="passes")]})
    assert missing_feature_issues(world.model_copy(update={"apps": [with_delete]}), {"require_delete_endpoint": True}) == []
