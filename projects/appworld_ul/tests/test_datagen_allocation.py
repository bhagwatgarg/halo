"""Allocation of slot types, workflow shapes and optional levers: balanced by accepted tasks, never starving an option."""

from __future__ import annotations

import threading
import time
from collections import Counter
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from projects.appworld_ul.datagen import coherent_gen
from projects.appworld_ul.datagen.allocation import (
    ATTEMPT_CAP,
    FLOOR_MIN_ATTEMPTS,
    Allocator,
    load_allocation_targets,
)
from projects.appworld_ul.tests.test_v83_clean_datagen_and_rl import _build_world


def _fake_spec(**_: Any) -> tuple[Any, list[str]]:
    return SimpleNamespace(prompt="p"), []


def test_failing_option_is_capped_then_shut_off() -> None:
    alloc = Allocator({"shape": {"easy": 0.6, "mid": 0.2, "broken": 0.2}})
    picks: Counter[str] = Counter()
    for i in range(100):
        option = alloc.pick("shape", ["easy", "mid", "broken"], i)
        picks[option] += 1
        if option != "broken":
            alloc.record_pass("shape", option)
    assert picks["broken"] <= FLOOR_MIN_ATTEMPTS
    assert alloc.report()["shape"]["all"]["broken"]["below_floor"] is True
    assert picks["easy"] > picks["mid"] > 0


def test_easy_option_is_not_starved_by_its_early_passes() -> None:
    # The hard option passes 1 in 8 tries: rarely enough that its deficit never closes, often enough to stay above
    # the yield floor. Without an attempt floor the easy option would never be tried again after its first pass.
    alloc = Allocator({"slot": {"easy": 0.2, "hard": 0.8}})
    picks: Counter[str] = Counter()
    for i in range(80):
        option = alloc.pick("slot", ["easy", "hard"], i)
        picks[option] += 1
        if option == "easy" or picks["hard"] % 8 == 0:
            alloc.record_pass("slot", option)
    assert picks["easy"] >= 0.5 * 0.2 * 80 - 1


def test_accepted_outcomes_track_the_targets() -> None:
    alloc = Allocator({"x": {"a": 0.5, "b": 0.5}})
    accepted: Counter[str] = Counter()
    for i in range(60):
        option = alloc.pick("x", ["a", "b"], i)
        if option == "a" or i % 2 == 0:
            alloc.record_pass("x", option)
            accepted[option] += 1
    assert abs(accepted["a"] - accepted["b"]) <= 3


def test_counts_are_scoped_by_within() -> None:
    alloc = Allocator({"shape": {"a": 0.5, "b": 0.5}})
    alloc.record_pass("shape", "a", within="t1")
    assert alloc.pick("shape", ["a", "b"], 0, within="t1") == "b"
    report = alloc.report()["shape"]
    assert set(report) == {"t1"} and report["t1"]["b"]["attempts"] == 1


def test_targets_come_from_config_with_a_run_override() -> None:
    targets = load_allocation_targets()
    assert {"slot_type", "workflow_shape", "action_kind", "discovery_mode", "page_target", "domain_category", "supervisor_details"} <= set(targets)
    assert abs(sum(targets["supervisor_details"].values()) - 1.0) < 1e-9
    assert load_allocation_targets(slot_weights={"multi_gap": 1.0})["slot_type"] == {"multi_gap": 1.0}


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


def test_structural_shape_is_always_kept() -> None:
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


def test_shared_allocator_closes_deficits_across_worlds() -> None:
    alloc = Allocator(load_allocation_targets(slot_weights={"clean_control": 0.5, "missing_user_detail": 0.5}))
    with patch.object(coherent_gen, "generate_coherent_task", side_effect=lambda *_, **kw: _fake_spec()):
        for w in range(4):
            coherent_gen.generate_coherent_tasks_for_world(None, _build_world(), num_tasks=3, seed=w, allocator=alloc)  # type: ignore[arg-type]
    slots = alloc.report()["slot_type"]["all"]
    assert abs(slots["clean_control"]["accepted"] - slots["missing_user_detail"]["accepted"]) <= 1


def test_hub_discovery_needs_prose_and_two_apps() -> None:
    picks: list[str] = []

    def _record(*_: Any, **kw: Any) -> tuple[Any, list[str]]:
        picks.append(kw["discovery_mode"])
        return _fake_spec()

    with patch.object(coherent_gen, "generate_coherent_task", side_effect=_record):
        coherent_gen.generate_coherent_tasks_for_world(None, _build_world(), num_tasks=20, slot_weights={"clean_control": 1.0})  # type: ignore[arg-type]
    assert "hub_note_message" not in picks and "relational_ranked" in picks


def test_allocator_and_slot_weights_are_exclusive() -> None:
    try:
        coherent_gen.generate_coherent_tasks_for_world(None, _build_world(), allocator=Allocator({}), slot_weights={"x": 1.0})  # type: ignore[arg-type]
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_tasks_carry_at_most_two_hard_requirements() -> None:
    picks: list[dict[str, Any]] = []

    def _record(*_: Any, **kw: Any) -> tuple[Any, list[str]]:
        picks.append(kw)
        return _fake_spec()

    world = _build_world().model_copy(update={"page_size": 1})
    with patch.object(coherent_gen, "generate_coherent_task", side_effect=_record):
        coherent_gen.generate_coherent_tasks_for_world(None, world, num_tasks=40)  # type: ignore[arg-type]
    for kw in picks:
        depth = kw["workflow_depth"]
        hard = (
            int(depth in ("multi_app_chain", "three_app_chain", "batch_multi_row", "paginated_batch"))
            + int(kw["action_verb"] is not None)
            + int(kw["discovery_mode"] != "direct_named")
            + int(kw["page_target"] == "page_2_plus" and depth not in ("paginated_batch", "analytical_qa"))
            + int(kw["use_supervisor_details"])
        )
        assert hard <= 2, kw
    assert any(kw["action_verb"] is not None for kw in picks)
    assert any(kw["workflow_depth"] == "paginated_batch" for kw in picks)


def test_parallel_slots_overlap_and_never_write_more_than_the_world_needs() -> None:
    lock, running, peak = threading.Lock(), [0], [0]

    def _slow_pass(*_: Any, **kw: Any) -> tuple[Any, list[str]]:
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        return (SimpleNamespace(prompt=f"p{kw['slot_idx']}"), []) if kw["slot_idx"] % 3 else (None, ["fail"])

    stats: dict[str, int] = {}
    outcomes: list[dict[str, Any]] = []
    with patch.object(coherent_gen, "generate_coherent_task", side_effect=_slow_pass):
        tasks = coherent_gen.generate_coherent_tasks_for_world(
            None,  # type: ignore[arg-type]
            _build_world(),
            num_tasks=6,
            stats=stats,
            outcomes=outcomes,
            slot_workers=4,
        )
    assert peak[0] > 1
    # Every launched slot that passed was kept: no slot ran beyond what the world still needed.
    launched = [o["slot"] for o in outcomes]
    assert launched == sorted(launched) == list(range(stats["coherent_slots_attempted"]))
    assert [t.prompt for t in tasks] == [f"p{i}" for i in launched if i % 3][:6] == [f"p{i}" for i in launched if i % 3]
    assert stats["coherent_slots_passed"] == len(tasks) == 6
