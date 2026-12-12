"""v7.11 tests: unified 5-type core, task-relevant confirmation filter, boilerplate removal, manifests & review HTML."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from projects.appworld_ul.appworld_ul.inspector import inspect_appworld_task
from projects.appworld_ul.appworld_ul.perturbations import build_real_appworld_overlay
from projects.appworld_ul.appworld_ul.runtime import extract_scenario_id, resolve_appworld_data_root
from projects.appworld_ul.datagen.perturb import (
    sample_op_combos,
    sample_op_combos_for_category,
    sample_op_combos_for_rounds,
)
from projects.appworld_ul.datagen.task_plan import compile_task_plan
from projects.appworld_ul.scripts.render_eval_review_html import build_review_payload, render_review_html
from projects.appworld_ul.scripts.run_eval import DEFAULT_EVAL_MANIFESTS_PATH
from projects.appworld_ul.tests.conftest import check_js_syntax, make_isolated_appworld_root
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite
from projects.appworld_ul.user_sim.perturb_core import (
    ALL_UNIFIED_PERTURBATION_TYPES,
    BOILERPLATE_RE,
    EVAL_UNIFIED_MIX,
    audit_overlay_hygiene,
    is_metric_task_relevant,
)


def test_unified_5_type_core_and_metric_relevance_filter() -> None:
    assert len(ALL_UNIFIED_PERTURBATION_TYPES) == 5
    assert abs(sum(EVAL_UNIFIED_MIX.values()) - 1.0) < 1e-6

    # Mutating Venmo task accepts venmo_balance, rejects unrelated phone alarms / amazon orders.
    assert is_metric_task_relevant(
        "venmo",
        "venmo_balance",
        is_read_only=False,
        mutated_apps=("venmo",),
        instruction_unquoted_lower="send money on venmo",
    )
    assert not is_metric_task_relevant(
        "phone",
        "alarm_count",
        is_read_only=False,
        mutated_apps=("venmo",),
        instruction_unquoted_lower="send money on venmo",
    )
    assert not is_metric_task_relevant(
        "amazon",
        "order_count",
        is_read_only=False,
        mutated_apps=("venmo",),
        instruction_unquoted_lower="send money on venmo",
    )
    # Song-skip task strictly forbids Spotify playlist_count.
    assert not is_metric_task_relevant(
        "spotify",
        "playlist_count",
        is_read_only=False,
        mutated_apps=("spotify",),
        instruction_unquoted_lower="keep going to the previous song on spotify",
    )
    # Read-only tasks NEVER accept confirmation metrics.
    assert not is_metric_task_relevant(
        "venmo",
        "venmo_balance",
        is_read_only=True,
        mutated_apps=(),
        instruction_unquoted_lower="what is my venmo balance?",
    )


def test_cascade_user_mistake_excluded_from_default_synthetic_sampling() -> None:
    suite = compile_reference_suite()
    for spec in suite[:3]:
        base = compile_task_plan(spec.world_ir, spec.task_plan_ir)
        for rounds in (0, 1, 2, 3):
            for ops in sample_op_combos_for_rounds(base, rounds, seed=17):
                assert "CASCADE_user_mistake" not in ops
        for cat in ("normal", "underspecified", "infeasible", "confirmation", "compositional"):
            for ops in sample_op_combos_for_category(base, cat, seed=17):
                assert "CASCADE_user_mistake" not in ops
        for ops in sample_op_combos(base, seed=17):
            assert "CASCADE_user_mistake" not in ops


def test_boilerplate_removal_and_readonly_confirmation_forbidden(tmp_path: Path) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    # 50e1ac9_1 is read-only Spotify; requesting confirmation must re-route and emit 0 confirmation rules.
    ro_ins = inspect_appworld_task("50e1ac9_1", split="dev", data_root=isolated)
    assert ro_ins.is_read_only is True
    ov_ro = build_real_appworld_overlay(ro_ins, "confirmation", seed=7)
    assert ov_ro.confirmation_rules == ()
    assert (
        audit_overlay_hygiene(
            ov_ro.to_jsonl_dict(),
            original_instruction=ro_ins.original_instruction,
            is_read_only=True,
            mutated_apps=(),
        )
        == []
    )

    # Song-skip task b119b1f_1 must never get playlist_count threshold.
    skip_ins = inspect_appworld_task("b119b1f_1", split="dev", data_root=isolated)
    ov_skip = build_real_appworld_overlay(skip_ins, "confirmation", seed=3)
    assert ov_skip.confirmation_rules
    assert "playlist" not in ov_skip.confirmation_rules[0].policy_text.lower()

    # Wrong user assumption never emits "Legacy Favorites 2021" or "only from 2025".
    for seed in range(6):
        ov_wa = build_real_appworld_overlay(ro_ins, "infeasible", seed=seed)
        blob = ov_wa.perturbed_prompt + "\n" + "\n".join(k.answer for k in ov_wa.hidden_knowledge)
        assert not BOILERPLATE_RE.search(blob)


def test_dev_ul_45_and_test_ul_60_manifests_difficulty_and_disjointness() -> None:
    data_root = resolve_appworld_data_root()
    payload = json.loads(DEFAULT_EVAL_MANIFESTS_PATH.read_text(encoding="utf-8"))
    manifests = payload["manifests"]
    assert "dev_ul_45" in manifests
    assert "test_ul_60" in manifests

    dev_m = manifests["dev_ul_45"]
    test_m = manifests["test_ul_60"]
    assert len(dev_m["base_task_ids"]) == 45
    assert len(set(dev_m["base_task_ids"])) == 45
    assert len(test_m["base_task_ids"]) == 60
    assert len(set(test_m["base_task_ids"])) == 60

    def _split_set(name: str) -> set[str]:
        return {
            ln.strip()
            for ln in (data_root / "data" / "datasets" / f"{name}.txt").read_text().splitlines()
            if ln.strip()
        }

    dev_ids = _split_set("dev")
    train_ids = _split_set("train")
    tn_ids = _split_set("test_normal")
    tc_ids = _split_set("test_challenge")

    assert set(dev_m["base_task_ids"]) <= (dev_ids | train_ids)
    assert not (set(dev_m["base_task_ids"]) & (tn_ids | tc_ids))
    assert set(test_m["base_task_ids"]) <= (tn_ids | tc_ids)
    assert sum(1 for t in test_m["base_task_ids"] if t in tn_ids) == 30
    assert sum(1 for t in test_m["base_task_ids"] if t in tc_ids) == 30

    # Zero scenario overlap
    dev_sc = {extract_scenario_id(t) for t in dev_m["base_task_ids"]}
    test_sc = {extract_scenario_id(t) for t in test_m["base_task_ids"]}
    assert not (dev_sc & test_sc)

    def _diff(tid: str) -> int:
        return int(
            json.loads((data_root / "data" / "tasks" / tid / "ground_truth" / "metadata.json").read_text())[
                "difficulty"
            ]
        )

    assert Counter(_diff(t) for t in dev_m["base_task_ids"]) == {1: 15, 2: 15, 3: 15}
    assert Counter(_diff(t) for t in test_m["base_task_ids"] if t in tn_ids) == {1: 10, 2: 10, 3: 10}
    assert Counter(_diff(t) for t in test_m["base_task_ids"] if t in tc_ids) == {2: 10, 3: 20}


def test_test_ul_90_manifest_balanced_superset_and_disjoint() -> None:
    data_root = resolve_appworld_data_root()
    payload = json.loads(DEFAULT_EVAL_MANIFESTS_PATH.read_text(encoding="utf-8"))
    manifests = payload["manifests"]
    assert "test_ul_90" in manifests

    dev_m = manifests["dev_ul_45"]
    test60_m = manifests["test_ul_60"]
    test90_m = manifests["test_ul_90"]

    assert test90_m["split"] == "test_combined"
    assert test90_m["one_to_one"] is True
    assert test90_m["difficulty_counts"] == {"easy": 30, "medium": 30, "hard": 30}

    ids90 = test90_m["base_task_ids"]
    ids60 = test60_m["base_task_ids"]
    assert len(ids90) == 90
    assert len(set(ids90)) == 90
    assert ids90[:60] == ids60

    sc90 = {extract_scenario_id(t) for t in ids90}
    assert len(sc90) == 90

    def _split_set(name: str) -> set[str]:
        return {
            ln.strip()
            for ln in (data_root / "data" / "datasets" / f"{name}.txt").read_text().splitlines()
            if ln.strip()
        }

    dev_ids = _split_set("dev")
    train_ids = _split_set("train")
    tn_ids = _split_set("test_normal")
    tc_ids = _split_set("test_challenge")

    assert set(ids90) <= (tn_ids | tc_ids)
    assert not (set(ids90) & (dev_ids | train_ids | set(dev_m["base_task_ids"])))
    forbidden_sc = {extract_scenario_id(t) for t in (dev_ids | train_ids | set(dev_m["base_task_ids"]))}
    assert not (sc90 & forbidden_sc)

    def _diff(tid: str) -> int:
        return int(
            json.loads((data_root / "data" / "tasks" / tid / "ground_truth" / "metadata.json").read_text())[
                "difficulty"
            ]
        )

    assert Counter(_diff(t) for t in ids90) == {1: 30, 2: 30, 3: 30}
    assert Counter(_diff(t) for t in ids90[60:]) == {1: 20, 2: 10}
    assert sum(1 for t in ids90 if t in tn_ids) == 45
    assert sum(1 for t in ids90 if t in tc_ids) == 45


def test_review_html_renderer_orca_compliant_and_js_valid(tmp_path: Path) -> None:
    data_root = resolve_appworld_data_root()
    sample_dev = [
        {
            "task_id": "appworld_dev_train__50e1ac9_1__norm_0r",
            "base_task_id": "50e1ac9_1",
            "category": "normal",
            "target_rounds": 0,
            "perturbation_types": ["N0_clean_normal"],
            "perturbed_prompt": "Please list my top 4 most played r&b songs.",
            "hidden_knowledge": [],
            "confirmation_rules": [],
            "infeasibility_spec": None,
        }
    ]
    sample_test = [
        {
            "task_id": "appworld_test_combined__3d9a636_1__under_1r",
            "base_task_id": "3d9a636_1",
            "category": "underspecified",
            "target_rounds": 1,
            "perturbation_types": ["U1_missing_slot"],
            "perturbed_prompt": "Send the note.",
            "hidden_knowledge": [{"question_topic": "note title", "answer": "Use title X."}],
            "confirmation_rules": [],
            "infeasibility_spec": None,
        }
    ]
    payload = build_review_payload(
        dev_rows=sample_dev,
        test_rows=sample_test,
        verification={
            "dev_solutions_passed": 1,
            "dev_solutions_total": 1,
            "test_loaded_valid": 1,
            "test_total": 1,
            "total_hygiene_violations": 0,
            "scenario_overlap": 0,
            "audit_checks": [{"name": "Zero hygiene violations", "result": "PASS"}],
        },
        dev_spend_usd=0.02,
        test_spend_usd=0.03,
        data_root=data_root,
    )
    rendered = render_review_html(payload)
    assert len(rendered.encode("utf-8")) < 400_000
    assert ":root" not in rendered
    assert "100vh" not in rendered
    # Plain English only — no internal codes in rendered HTML
    for code in ("TGC", "SGC", "k_allowed", "DecisionGate", "U1_missing_slot", "N0_clean_normal"):
        assert code not in rendered

    m = re.search(r"<script>(.*)</script>", rendered, re.DOTALL)
    assert m is not None
    check_js_syntax(m.group(1), tmp_path)
