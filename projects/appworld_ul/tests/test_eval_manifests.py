"""Tests for clean 1-to-1 held-out eval manifests (zero 5x repetition) and run_eval.py CLI."""

from __future__ import annotations

import json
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


def test_eval_manifests_schema_and_zero_train_contamination() -> None:
    assert DEFAULT_EVAL_MANIFESTS_PATH.is_file()
    payload = json.loads(DEFAULT_EVAL_MANIFESTS_PATH.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    manifests = payload["manifests"]
    assert "dev_ul_57" in manifests
    assert "test_normal_ul_60" in manifests
    assert "dev_ul_75" not in manifests
    assert "test_normal_ul_100" not in manifests

    data_root = resolve_appworld_data_root()
    train_ids = set((data_root / "data" / "datasets" / "train.txt").read_text(encoding="utf-8").splitlines())
    train_scenarios = {extract_scenario_id(tid) for tid in train_ids}
    dev_ids = set(load_held_out_task_ids("dev", data_root=data_root))
    test_normal_ids = set(load_held_out_task_ids("test_normal", data_root=data_root))

    expected = [
        ("dev_ul_57", "dev", 57, dev_ids),
        ("test_normal_ul_60", "test_normal", 60, test_normal_ids),
    ]
    for name, expected_split, expected_base_count, valid_split_ids in expected:
        m = manifests[name]
        assert m["split"] == expected_split
        assert m["one_to_one"] is True
        base_ids = m["base_task_ids"]
        assert len(base_ids) == expected_base_count
        assert len(set(base_ids)) == expected_base_count
        assert set(base_ids) <= valid_split_ids
        assert not (set(base_ids) & train_ids)
        scenarios = {extract_scenario_id(tid) for tid in base_ids}
        assert not (scenarios & train_scenarios)


def test_dev_ul_57_manifest_builds_one_to_one_balanced_specs() -> None:
    data_root = resolve_appworld_data_root()
    name, manifest = load_eval_manifest("dev_ul_57")
    assert name == "dev_ul_57"
    specs = build_specs_from_manifest(manifest, data_root=data_root, max_tasks=5)
    assert len(specs) == 5
    assert len({s.base_task_id for s in specs}) == 5
    for spec in specs:
        assert isinstance(spec, PerturbedTaskSpec)
        assert spec.original_instruction == ""
        assert spec.perturbed_instruction.strip()
        assert len(spec.prohibited_qa) >= 1


def test_run_eval_cli_manifest_dry_run_dump(tmp_path: Path) -> None:
    out_dir = tmp_path / "dry_run_dev_ul_57"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "projects.appworld_ul.scripts.run_eval",
            "--manifest",
            "dev_ul_57",
            "--max-tasks",
            "3",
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
    assert summary["manifest"] == "dev_ul_57"
    assert summary["split"] == "dev"
    assert summary["num_tasks"] == 3
    assert summary["num_base_tasks"] == 3
    assert sum(Counter(summary["by_category"]).values()) == 3

    specs_file = out_dir / "dry_run_specs.jsonl"
    assert specs_file.is_file()
    lines = [json.loads(line) for line in specs_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3
    assert len({row["base_task_id"] for row in lines}) == 3


def test_run_eval_hybrid_provider_and_budget_wiring() -> None:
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

    args_local = parse_args(["--policy-backend", "local_vllm", "--user-sim-backend", "local_vllm"])
    p_loc, u_loc, b_loc = _resolve_live_endpoints(args_local)
    assert p_loc is not None and p_loc.keyless is True
    assert u_loc is not None and u_loc.keyless is True
    assert b_loc is None
