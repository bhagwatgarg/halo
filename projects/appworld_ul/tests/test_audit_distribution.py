"""Quantitative distribution and compiled-to-AppWorld transfer audit tests."""

import json
import re
from collections import Counter
from pathlib import Path

from appworld import AppWorld, update_root
from appworld.task import Task

from projects.appworld_ul.appworld_ul.perturbations import build_appworld_ul_benchmark
from projects.appworld_ul.appworld_ul.runtime import load_held_out_task_ids, resolve_appworld_data_root
from projects.appworld_ul.compiler.distribution import (
    ALL_PERTURBATION_OPS,
    SYNTHETIC_DOMAIN_CATALOG,
    Phase2DistributionScheduler,
    verify_compiled_zero_appworld_overlap,
)
from projects.appworld_ul.compiler.firecrawl_grounding import blueprint_to_domain_grounding
from projects.appworld_ul.compiler.schema import (
    ALL_API_MESSINESS,
    ALL_ERROR_DIALECTS,
    ALL_PAGE_SIZES,
    ALL_RESPONSE_DIALECTS,
    ALL_WORKFLOW_ARCHETYPES,
    APPWORLD_RESERVED_APPS,
)
from projects.appworld_ul.tests.conftest import make_isolated_appworld_root
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite
from projects.appworld_ul.user_sim.knowledge import ALL_PERTURBATION_CATEGORIES

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_source_appworld_root() -> Path:
    candidate = resolve_appworld_data_root()
    if (candidate / "data" / "tasks").is_dir():
        return candidate
    raise FileNotFoundError(
        f"Could not locate read-only AppWorld data directory at {candidate}; set APPWORLD_DATA_ROOT."
    )


def _make_isolated_appworld_root(tmp_path: Path) -> Path:
    """Create a write-isolated AppWorld root symlinking read-only data inside pytest's ``tmp_path``."""
    _ = _resolve_source_appworld_root()
    return make_isolated_appworld_root(tmp_path)


def test_compiled_scheduler_balance_dialects_and_reserved_apps() -> None:
    """Verify Phase2DistributionScheduler batch covers all workflows, operators, dialects, and avoids AppWorld names."""
    bp_payload = json.loads((PROJECT_ROOT / "configs" / "domain_blueprints_v1.json").read_text(encoding="utf-8"))
    bps = [blueprint_to_domain_grounding(c) for c in bp_payload["blueprints"]]
    sched = Phase2DistributionScheduler(seed=42, synthetic_ratio=0.80, blueprints=bps)
    batch = sched.schedule_batch(10, tasks_per_world=5)
    assert len(batch) == 10
    assert Counter(w.source_mode for w in batch) == {"synthetic": 8, "firecrawl": 2}
    assert {w.axes["response_dialect"] for w in batch} == set(ALL_RESPONSE_DIALECTS)
    assert {w.axes["error_dialect"] for w in batch} == set(ALL_ERROR_DIALECTS)
    assert {w.axes["api_messiness"] for w in batch} == set(ALL_API_MESSINESS)
    assert {w.axes["page_size"] for w in batch} == set(ALL_PAGE_SIZES)

    wfs_seen = {s.archetype for w in batch for s in w.task_slots}
    assert wfs_seen == set(ALL_WORKFLOW_ARCHETYPES)
    ops_seen = {
        op
        for w in batch
        for s in w.task_slots
        for op in (("C1_conditional_trigger_positive", "C0_negative_control") if s.is_twin_pair else s.ops)
    }
    assert ops_seen == set(ALL_PERTURBATION_OPS)

    budgets_seen = {
        0 if (not s.is_twin_pair and len(s.ops) == 0) else (1 if s.is_twin_pair else len(s.ops))
        for w in batch
        for s in w.task_slots
    }
    assert budgets_seen == {0, 1, 2, 3}

    catalog_ids = {entry["domain_id"] for entry in SYNTHETIC_DOMAIN_CATALOG}
    assert APPWORLD_RESERVED_APPS.isdisjoint(catalog_ids)

    ref_tasks = compile_reference_suite(seed=42, split="train_synth")
    apps_seen = {app.name for t in ref_tasks for app in t.world_ir.apps}
    assert APPWORLD_RESERVED_APPS.isdisjoint(apps_seen)


def test_appworld_dev_all_57_tasks_perturbation_coverage(tmp_path: Path) -> None:
    """Verify all 57 AppWorld dev tasks (285 UL specs), 463 AppWorld APIs, zero fallbacks, and zero overlap."""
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
    assert {len(s.knowledge_set) for s in specs} == {0, 1, 2}
    assert all(len(s.knowledge_set) >= 1 for s in specs if s.category in ("underspecified", "compositional"))

    update_root(str(isolated))
    dev_instrs = [str(Task.load(tid, load_ground_truth=False).instruction) for tid in dev_ids]
    ref_tasks = compile_reference_suite(seed=42, split="train_synth")
    overlap = verify_compiled_zero_appworld_overlap(ref_tasks, dev_instrs)
    assert overlap["clean"] is True
    assert APPWORLD_RESERVED_APPS.isdisjoint({app.name for t in ref_tasks for app in t.world_ir.apps})


def test_bug13_compiled_lexical_shortcuts_and_prompt_uniqueness() -> None:
    """Compiled v2 prompts should neither leak interaction category trivially nor collapse."""
    tasks = compile_reference_suite(seed=42, split="train_synth")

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

    correct = sum(trivial_cue_classifier(t.prompt) == t.category for t in tasks)
    accuracy = correct / len(tasks)
    non_c0 = [t for t in tasks if "C0_negative_control" not in t.perturbation.ops]
    unique_ratio = len({t.prompt for t in non_c0}) / len(non_c0)
    assert accuracy < 0.80, f"Trivial lexical classifier accuracy too high: {accuracy:.3f}"
    assert unique_ratio >= 0.85, f"Prompt uniqueness ratio too low: {unique_ratio:.3f}"
    c1 = next(t for t in tasks if t.task_id.endswith("twin_c1_s142"))
    c0 = next(t for t in tasks if t.task_id.endswith("twin_c0_s142"))
    assert c1.prompt == c0.prompt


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


def test_bug13_compiled_multi_app_and_readonly_answer_coverage() -> None:
    """Compiled reference worlds should cover multi-app layouts, read-only expected_answer, and zero reserved names."""
    tasks = compile_reference_suite(seed=42, split="train_synth")
    app_counts = {len(t.world_ir.apps) for t in tasks}
    readonly_answers = [t.verifier.expected_answer for t in tasks if t.verifier.expect_zero_mutations]
    touched_app_counts = [
        len(set(re.findall(r"\bapis\.([a-z_]+)\.", "\n".join(t.oracle_code_turns))) - {"supervisor", "api_docs"})
        for t in tasks
    ]
    assert all(cnt >= 4 for cnt in app_counts), f"Expected multi-app worlds (>=4 apps), got {sorted(app_counts)}"
    assert any(ans is not None for ans in readonly_answers), "Missing expected_answer on read-only tasks"
    assert any(cnt >= 1 for cnt in touched_app_counts)
    assert APPWORLD_RESERVED_APPS.isdisjoint({app.name for t in tasks for app in t.world_ir.apps})
