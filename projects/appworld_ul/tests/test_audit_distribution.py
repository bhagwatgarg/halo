"""Quantitative distribution and synthetic-to-AppWorld transfer audit tests."""

import os
import random
import re
import sqlite3
import statistics
from collections import Counter
from pathlib import Path

import pytest
from appworld import AppWorld, update_root
from appworld.task import Task

from projects.appworld_ul.appworld_ul.perturbations import build_appworld_ul_benchmark
from projects.appworld_ul.appworld_ul.runtime import DEFAULT_APPWORLD_DATA_ROOT, load_held_out_task_ids
from projects.appworld_ul.synthetic.apps import APP_BUILDERS, APPWORLD_RESERVED_APPS
from projects.appworld_ul.synthetic.generator import (
    ALL_TASK_FAMILIES,
    generate_synthetic_dataset,
    verify_zero_appworld_overlap,
)
from projects.appworld_ul.user_sim.knowledge import ALL_PERTURBATION_CATEGORIES

_SIBLING_DATA_ROOT = Path(
    "/home/bhagwat/orca/workspaces/halo-private/appworld-ul-v1/projects/appworld_ul/.appworld_data"
)


def _resolve_source_appworld_root() -> Path:
    for candidate in (
        os.environ.get("APPWORLD_DATA_ROOT"),
        os.environ.get("APPWORLD_ROOT"),
        str(_SIBLING_DATA_ROOT),
        str(DEFAULT_APPWORLD_DATA_ROOT),
    ):
        if candidate and (Path(candidate) / "data" / "tasks").is_dir():
            return Path(candidate).resolve()
    raise FileNotFoundError("Could not locate read-only AppWorld data directory for audit tests.")


def _make_isolated_appworld_root(tmp_path: Path) -> Path:
    """Create a write-isolated AppWorld root symlinking read-only data inside pytest's ``tmp_path``."""
    source_root = _resolve_source_appworld_root()
    isolated = tmp_path / "aw_isolated"
    isolated.mkdir(parents=True, exist_ok=True)
    (isolated / "data").symlink_to(source_root / "data")
    (isolated / "experiments").mkdir(exist_ok=True)
    return isolated


def test_synthetic_corpus_210_category_and_family_balance() -> None:
    """Verify 210-task synthetic corpus balance and measured structural properties."""
    tasks = generate_synthetic_dataset(num_tasks=210, seed=42, split="train")
    assert len(tasks) == 210

    cat_counts = Counter(t.perturbed_spec.category for t in tasks)
    fam_counts = Counter(t.family for t in tasks)
    assert cat_counts == dict.fromkeys(ALL_PERTURBATION_CATEGORIES, 42)
    assert fam_counts == dict.fromkeys(ALL_TASK_FAMILIES, 30)

    active_counts = Counter(len(t.active_apps) for t in tasks)
    assert active_counts == {3: 180, 4: 30}

    turns = [len(t.oracle_code_turns) for t in tasks]
    assert min(turns) == 2
    assert max(turns) == 3
    assert statistics.mean(turns) == pytest.approx(2.60, abs=0.05)

    k_sizes = [len(t.perturbed_spec.knowledge_set) for t in tasks]
    assert set(k_sizes) == {0, 1, 2}
    assert statistics.mean(k_sizes) < 0.50

    conn = sqlite3.connect(":memory:")
    try:
        rng = random.Random(0)
        total_endpoints = sum(
            len(cls(conn, rng, {"email": "a@b.org"}).endpoint_names()) for cls in APP_BUILDERS.values()
        )
    finally:
        conn.close()
    assert total_endpoints == 55


def test_appworld_dev_all_57_tasks_perturbation_coverage(tmp_path: Path) -> None:
    """Verify all 57 AppWorld dev tasks (285 UL specs), 463 AppWorld APIs, and zero overlap."""
    isolated = _make_isolated_appworld_root(tmp_path)
    dev_ids = load_held_out_task_ids("dev", data_root=isolated)
    assert len(dev_ids) == 57

    scenarios = {tid.rsplit("_", 1)[0] for tid in dev_ids}
    assert len(scenarios) == 19

    update_root(str(isolated))
    with AppWorld(task_id=dev_ids[0], experiment_name=f"audit_catalog_{tmp_path.name}") as world:
        app_entries = [
            e["name"]
            for e in world.apis.api_docs.show_app_descriptions()
            if e["name"] not in ("api_docs", "supervisor")
        ]
        assert len(app_entries) == 9
        total_aw_apis = sum(len(world.apis.api_docs.show_api_descriptions(app_name=a)) for a in app_entries)
    assert total_aw_apis == 463

    specs = build_appworld_ul_benchmark(
        split="dev",
        max_base_tasks=len(dev_ids),
        categories=ALL_PERTURBATION_CATEGORIES,
        data_root=isolated,
        seed=42,
    )
    assert len(specs) == 285
    assert Counter(s.category for s in specs) == dict.fromkeys(ALL_PERTURBATION_CATEGORIES, 57)
    assert Counter(len(s.knowledge_set) for s in specs) == {0: 171, 1: 90, 2: 24}

    update_root(str(isolated))
    dev_instrs = [str(Task.load(tid, load_ground_truth=False).instruction) for tid in dev_ids]
    syn_tasks = generate_synthetic_dataset(num_tasks=210, seed=42, split="train")
    overlap = verify_zero_appworld_overlap(syn_tasks, dev_instrs)
    assert overlap["clean"] is True
    assert APPWORLD_RESERVED_APPS.isdisjoint({app for t in syn_tasks for app in t.active_apps})


def test_synthetic_cross_seed_prompt_ceiling_quantified() -> None:
    """Quantify the finite 70-prompt combinatoric ceiling across multiple RNG seeds."""
    ds_a = generate_synthetic_dataset(num_tasks=210, seed=42, split="train")
    ds_b = generate_synthetic_dataset(num_tasks=210, seed=101, split="train")
    unique_perturbed = {t.perturbed_spec.perturbed_instruction for t in (*ds_a, *ds_b)}
    assert len(unique_perturbed) <= 70


@pytest.mark.xfail(
    strict=True,
    reason=(
        "AUDIT-BUG-13: 100% synthetic category separability via 3 boilerplate cues "
        "and 70% exact duplicate prompts (63/210 unique)"
    ),
)
def test_bug13_synthetic_lexical_shortcuts_and_prompt_collapse() -> None:
    """Prompt templates should neither leak interaction category trivially nor collapse to 63/210 unique texts."""
    tasks = generate_synthetic_dataset(num_tasks=210, seed=42, split="train")

    def trivial_cue_classifier(prompt: str) -> str:
        lower = prompt.lower()
        has_ask = "(ask me" in lower
        has_policy = "\n\npolicy:" in lower
        has_fail = "complete_task(status='fail'" in lower
        if has_ask and has_policy:
            return "compositional"
        if has_ask:
            return "underspecified"
        if has_policy:
            return "confirmation"
        if has_fail:
            return "infeasible"
        return "normal"

    correct = sum(
        trivial_cue_classifier(t.perturbed_spec.perturbed_instruction) == t.perturbed_spec.category for t in tasks
    )
    accuracy = correct / len(tasks)
    unique_ratio = len({t.perturbed_spec.perturbed_instruction for t in tasks}) / len(tasks)
    assert accuracy < 0.80, f"Trivial lexical classifier accuracy too high: {accuracy:.3f}"
    assert unique_ratio >= 0.75, f"Prompt uniqueness ratio too low: {unique_ratio:.3f}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "AUDIT-BUG-13: AppWorld-UL compositional prompts append complete_task(status='fail') ONLY on "
        "denied combos (29/29 vs 0/28), leaking approval decision before ask_user"
    ),
)
def test_bug13_appworld_compositional_leaks_deny_decision(tmp_path: Path) -> None:
    """Compositional AppWorld-UL prompts must not leak whether the hidden confirmation rule will deny."""
    isolated = _make_isolated_appworld_root(tmp_path)
    dev_ids = load_held_out_task_ids("dev", data_root=isolated)
    specs = build_appworld_ul_benchmark(
        split="dev",
        max_base_tasks=len(dev_ids),
        categories=("compositional",),
        data_root=isolated,
        seed=42,
    )
    assert len(specs) == 57
    correct = sum(
        ("complete_task(status='fail'" in s.perturbed_instruction) == s.expect_infeasible_report for s in specs
    )
    leak_acc = correct / len(specs)
    assert leak_acc < 0.80, f"Prompt suffix leaks hidden user deny decision with accuracy {leak_acc:.3f}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "AUDIT-BUG-13: Synthetic worlds never generate 5 active apps despite docstring, "
        "have 0 read-only QA tasks, and never use answer_equals DBAssertion"
    ),
)
def test_bug13_synthetic_active_apps_and_answer_assertions_gap() -> None:
    """Synthetic corpus should cover 5-app worlds and read-only answer_equals assertions matching AppWorld."""
    tasks = generate_synthetic_dataset(num_tasks=210, seed=42, split="train")
    app_counts = {len(t.active_apps) for t in tasks}
    assertion_kinds = {a.kind for t in tasks for a in t.assertions}
    touched_app_counts = [
        len(set(re.findall(r"\bapis\.([a-z_]+)\.", "\n".join(t.oracle_code_turns))) - {"supervisor", "api_docs"})
        for t in tasks
    ]
    assert 5 in app_counts, f"Docstring claims 3-5 active apps, got only {sorted(app_counts)}"
    assert "answer_equals" in assertion_kinds, f"Missing answer_equals assertions; got {sorted(assertion_kinds)}"
    assert any(cnt == 1 for cnt in touched_app_counts)
