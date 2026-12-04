"""Tests for frozen held-out eval manifests, 75-task dev_ul_75 audit invariants, and run_eval.py upgrades."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from projects.appworld_ul.appworld_ul.runtime import (
    extract_scenario_id,
    load_held_out_task_ids,
    resolve_appworld_data_root,
)
from projects.appworld_ul.scripts.run_eval import (
    DEFAULT_EVAL_MANIFESTS_PATH,
    _resolve_live_endpoints,
    build_specs_from_manifest,
    load_eval_manifest,
    parse_args,
)
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_CATEGORIES = ["normal", "underspecified", "confirmation", "infeasible", "compositional"]

_DOUBLED_WORD_RE = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE)
_THE_MY_RE = re.compile(r"\bthe\s+my\b", re.IGNORECASE)
_PHONE_X2_RE = re.compile(r"phone\s+number\b[^.]{0,30}phone\s+number", re.IGNORECASE)
_PREFIX_X2_RE = re.compile(r"\bprefix\b[^.]{0,20}\bprefix\b", re.IGNORECASE)


def test_eval_manifests_schema_and_zero_train_contamination() -> None:
    assert DEFAULT_EVAL_MANIFESTS_PATH.is_file()
    payload = json.loads(DEFAULT_EVAL_MANIFESTS_PATH.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    manifests = payload["manifests"]
    assert "dev_ul_75" in manifests
    assert "test_normal_ul_100" in manifests

    data_root = resolve_appworld_data_root()
    train_ids = set((data_root / "data" / "datasets" / "train.txt").read_text(encoding="utf-8").splitlines())
    train_scenarios = {extract_scenario_id(tid) for tid in train_ids}
    dev_ids = set(load_held_out_task_ids("dev", data_root=data_root))
    test_normal_ids = set(load_held_out_task_ids("test_normal", data_root=data_root))

    expected = [
        ("dev_ul_75", "dev", 15, 75, dev_ids),
        ("test_normal_ul_100", "test_normal", 20, 100, test_normal_ids),
    ]
    for name, expected_split, expected_base_count, expected_ul_count, valid_split_ids in expected:
        m = manifests[name]
        assert m["split"] == expected_split
        assert m["seed"] == 42
        assert m["categories"] == EXPECTED_CATEGORIES
        base_ids = m["base_task_ids"]
        assert len(base_ids) == expected_base_count
        assert len(base_ids) * len(m["categories"]) == expected_ul_count
        assert len(set(base_ids)) == expected_base_count
        # Zero duplicate scenarios within a manifest.
        scenarios = {extract_scenario_id(tid) for tid in base_ids}
        assert len(scenarios) == expected_base_count
        # All IDs belong to the declared held-out split and never overlap train.
        assert set(base_ids) <= valid_split_ids
        assert not (set(base_ids) & train_ids)
        assert not (scenarios & train_scenarios)


def test_dev_ul_75_all_specs_audit_invariants() -> None:
    data_root = resolve_appworld_data_root()
    name, manifest = load_eval_manifest("dev_ul_75")
    assert name == "dev_ul_75"
    specs = build_specs_from_manifest(manifest, data_root=data_root)
    assert len(specs) == 75

    by_cat = Counter(s.category for s in specs)
    for cat in EXPECTED_CATEGORIES:
        assert by_cat[cat] == 15

    comp_feasible = 0
    comp_infeasible = 0
    for spec in specs:
        assert isinstance(spec, PerturbedTaskSpec)
        instr = spec.perturbed_instruction
        assert "{val}" not in instr, spec.task_id
        assert not _DOUBLED_WORD_RE.search(instr), f"{spec.task_id}: doubled word in {instr!r}"
        assert not _THE_MY_RE.search(instr), f"{spec.task_id}: 'the my' in {instr!r}"
        assert not _PHONE_X2_RE.search(instr), f"{spec.task_id}: doubled phone number in {instr!r}"
        assert not _PREFIX_X2_RE.search(instr), f"{spec.task_id}: doubled prefix in {instr!r}"

        if spec.category in ("underspecified", "compositional"):
            assert len(spec.knowledge_set) >= 1, spec.task_id
            for item in spec.knowledge_set:
                quoted = re.search(r'"([^"]+)"', item.answer)
                if quoted:
                    assert quoted.group(1) not in instr, f"{spec.task_id}: leaked {quoted.group(1)!r}"

        if spec.category in ("confirmation", "compositional"):
            assert len(spec.confirmation_rules) == 1, spec.task_id
            rule = spec.confirmation_rules[0]
            assert rule.app and rule.app != "*", spec.task_id
            assert rule.required_evidence_tokens, spec.task_id

        if spec.category == "infeasible":
            assert spec.infeasibility is not None, spec.task_id
            assert spec.expect_infeasible_report is True
            assert spec.expect_zero_db_mutations is True

        if spec.category == "compositional":
            if spec.expect_infeasible_report:
                comp_infeasible += 1
                assert spec.infeasibility is not None
                assert spec.confirmation_rules[0].user_decision == "deny"
            else:
                comp_feasible += 1
                assert spec.infeasibility is None
                assert spec.confirmation_rules[0].user_decision == "approve"

    assert comp_feasible >= 1 and comp_infeasible >= 1


def test_run_eval_cli_manifest_dry_run_dump(tmp_path: Path) -> None:
    out_dir = tmp_path / "dry_run_dev_ul_75"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "projects.appworld_ul.scripts.run_eval",
            "--manifest",
            "dev_ul_75",
            "--dry-run-dump",
            "--output-dir",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["dry_run"] is True
    assert summary["manifest"] == "dev_ul_75"
    assert summary["split"] == "dev"
    assert summary["num_tasks"] == 75
    assert summary["num_base_tasks"] == 15
    assert summary["num_scenarios"] == 15
    assert summary["by_category"] == {cat: 15 for cat in EXPECTED_CATEGORIES}
    assert set(summary["app_coverage"]) >= {"file_system", "phone", "simple_note", "spotify", "venmo"}

    specs_file = out_dir / "dry_run_specs.jsonl"
    assert specs_file.is_file()
    lines = [json.loads(line) for line in specs_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 75
    assert len({row["task_id"] for row in lines}) == 75

    # Verify --max-tasks explicitly overrides full manifest length and custom manifest path works.
    custom_manifest = tmp_path / "custom_manifest.json"
    custom_manifest.write_text(
        json.dumps(
            {
                "split": "dev",
                "seed": 42,
                "categories": EXPECTED_CATEGORIES,
                "base_task_ids": ["37a8675_1", "68ee2c9_1", "6c2c621_1"],
            }
        ),
        encoding="utf-8",
    )
    out_dir_2 = tmp_path / "dry_run_custom"
    proc2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "projects.appworld_ul.scripts.run_eval",
            "--manifest",
            str(custom_manifest),
            "--max-tasks",
            "2",
            "--dry-run-dump",
            "--output-dir",
            str(out_dir_2),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    summary2 = json.loads(proc2.stdout)
    assert summary2["num_tasks"] == 10
    assert summary2["num_base_tasks"] == 2


def test_run_eval_hybrid_provider_and_budget_wiring() -> None:
    # Hybrid: keyless local_vllm policy + paid mistral user_sim -> CallBudgetTracker wired with budget cap.
    args_hybrid = parse_args(
        [
            "--policy-provider",
            "local_vllm",
            "--user-sim-provider",
            "mistral",
            "--budget-cap-usd",
            "2.5",
        ]
    )
    policy_cfg, user_cfg, budget = _resolve_live_endpoints(args_hybrid)
    assert policy_cfg is not None and policy_cfg.provider == "local_vllm" and policy_cfg.keyless is True
    assert user_cfg is not None and user_cfg.provider == "mistral" and user_cfg.keyless is False
    assert budget is not None and budget.max_cost_usd == pytest.approx(2.5)

    # Pure local_vllm -> keyless, no paid budget tracker needed.
    args_local = parse_args(["--policy-backend", "local_vllm", "--user-sim-backend", "local_vllm"])
    p_loc, u_loc, b_loc = _resolve_live_endpoints(args_local)
    assert p_loc is not None and p_loc.keyless is True
    assert u_loc is not None and u_loc.keyless is True
    assert b_loc is None
