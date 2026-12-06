"""Offline tests for v8.5 datagen: everyday-app domains, multi-gap tasks, paginated bulk, kept workflow depth."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from projects.appworld_ul.datagen import coherent_gen
from projects.appworld_ul.datagen.balancer import DiversityBalancer
from projects.appworld_ul.datagen.coherent_gen import (
    _check_confirmation_trigger,
    _check_multi_gap_shape,
    _mutates_row_beyond_page_one,
    generate_coherent_task,
)
from projects.appworld_ul.datagen.personas import PERSONAL_DOMAIN_CATS
from projects.appworld_ul.datagen.world_gen import get_domains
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
