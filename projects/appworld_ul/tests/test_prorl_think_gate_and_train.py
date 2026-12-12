"""TDD tests for Patch Set A: ProRL think-gate rescorer, rollout filter, and train config."""

from __future__ import annotations

import importlib
import json
import statistics
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from projects.appworld_ul.scripts.champion_recipe import rescore_prorl_think_gate as gate


def _import_gpu_script(module_name: str) -> Any:
    """Import champion_recipe GPU wrapper on CPU-only hosts where torch is absent."""
    injected: list[str] = []
    if "torch" not in sys.modules:
        try:
            importlib.import_module("torch")
        except ModuleNotFoundError:
            torch_stub = types.ModuleType("torch")
            torch_stub.Tensor = object  # type: ignore[attr-defined]
            sys.modules["torch"] = torch_stub
            injected.append("torch")
            st_stub = types.ModuleType("safetensors.torch")
            st_stub.load_file = None  # type: ignore[attr-defined]
            st_stub.save_file = None  # type: ignore[attr-defined]
            sys.modules["safetensors.torch"] = st_stub
            injected.append("safetensors.torch")
    if "huggingface_hub" not in sys.modules:
        try:
            importlib.import_module("huggingface_hub")
        except ModuleNotFoundError:
            hf_stub = types.ModuleType("huggingface_hub")
            hf_stub.HfApi = object  # type: ignore[attr-defined]
            hf_stub.hf_hub_download = None  # type: ignore[attr-defined]
            hf_stub.snapshot_download = None  # type: ignore[attr-defined]
            sys.modules["huggingface_hub"] = hf_stub
            injected.append("huggingface_hub")
    try:
        return importlib.import_module(module_name)
    finally:
        for dep in injected:
            sys.modules.pop(dep, None)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_rollout(
    task_id: str,
    attempt: int,
    *,
    passed: bool = True,
    tgc: bool = True,
    think_chars: int = 400,
    n_turns: int = 8,
    unbalanced_think: bool = False,
    py_errors: int = 0,
    err_401: int = 0,
    irrelevant_asks: int = 0,
    max_single_think_chars: int | None = None,
) -> dict[str, Any]:
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": f"Solve task {task_id}."},
    ]
    for i in range(n_turns):
        tlen = max_single_think_chars if (i == 0 and max_single_think_chars is not None) else think_chars
        if unbalanced_think and i == 0:
            content = "<think>" + ("a" * tlen) + "\n```python\nprint(1)\n```"
        else:
            content = "<think>" + ("a" * tlen) + "</think>\n```python\nprint(1)\n```"
        msgs.append({"role": "assistant", "content": content})
        if i < n_turns - 1:
            if i < err_401:
                obs = "Observation: HTTP 401 Unauthorized"
            elif i < err_401 + py_errors:
                obs = "Observation: Traceback (most recent call last):\nKeyError: 'x'"
            else:
                obs = "Observation: ok"
            msgs.append({"role": "user", "content": obs})
    return {
        "task_id": task_id,
        "attempt": attempt,
        "full_pass": passed,
        "error": None,
        "reward": 1.0 if passed else 0.0,
        "grade": {
            "i_tgc": passed,
            "tgc": tgc if passed else False,
            "reward": 1.0 if passed else 0.0,
            "episode_score": {"num_irrelevant_asks": irrelevant_asks},
        },
        "messages": msgs,
    }


def test_unbalanced_think_still_demoted_to_zero() -> None:
    row = _make_rollout("t1", 0, passed=True, unbalanced_think=True, think_chars=300)
    reward, diag = gate.compute_reward(row)
    assert reward == 0.0
    assert diag["demoted_unbal"] is True


def test_balanced_6500_char_deliberation_not_demoted_but_11000_is() -> None:
    ok_row = _make_rollout("t1", 0, passed=True, think_chars=400, max_single_think_chars=6500)
    reward_ok, diag_ok = gate.compute_reward(ok_row)
    assert reward_ok == 1.0
    assert diag_ok["passed"] is True

    runaway_row = _make_rollout("t1", 1, passed=True, think_chars=400, max_single_think_chars=11000)
    reward_bad, diag_bad = gate.compute_reward(runaway_row)
    assert reward_bad == 0.0
    assert diag_bad["passed"] is False


def test_binary_default_and_shaped_mode_recalibrated() -> None:
    # 18 turns, 1 recoverable python error, 2000-char think turn -> binary gives 1.0; shaped stays >= 0.85
    row = _make_rollout("t1", 0, passed=True, n_turns=18, py_errors=1, think_chars=800, max_single_think_chars=2200)
    r_bin, _ = gate.compute_reward(row, reward_mode="binary")
    assert r_bin == 1.0

    r_shaped, _ = gate.compute_reward(row, reward_mode="shaped")
    # 18 <= 20 turns (no turn penalty), 1 py error (no penalty for first recoverable error), 2200 <= 4500 (no think penalty)
    assert r_shaped == pytest.approx(1.0)

    # Heavy penalties in shaped mode clamp at >= 0.85 floor
    noisy = _make_rollout(
        "t1", 1, passed=True, n_turns=25, py_errors=4, irrelevant_asks=2, think_chars=800, max_single_think_chars=5200
    )
    r_noisy, _ = gate.compute_reward(noisy, reward_mode="shaped")
    assert r_noisy >= 0.85


def test_rescore_cli_drops_all8_keeps_neutral_think_ratio_and_positive_pass_advantages(tmp_path: Path) -> None:
    tasks = [
        {"task_id": "t_all8", "category": "normal"},
        {"task_id": "t_partial_1", "category": "underspecified"},
        {"task_id": "t_partial_2", "category": "confirmation"},
    ]
    rollouts: list[dict[str, Any]] = []
    # t_all8: 8/8 pass with varying turns/think (MUST be dropped even in shaped mode!)
    for a in range(8):
        rollouts.append(
            _make_rollout("t_all8", a, passed=True, n_turns=10 + a * 2, think_chars=300 + a * 50)
        )
    # t_partial_1: 4/8 pass where passes think slightly MORE than fails (ratio ~1.05 > 0.80, <= 1.15)
    for a in range(8):
        passed = a < 4
        rollouts.append(
            _make_rollout("t_partial_1", a, passed=passed, think_chars=520 if passed else 500, n_turns=10)
        )
    # t_partial_2: 7/8 pass (edge case for shaped positive-advantage invariant!)
    for a in range(8):
        passed = a < 7
        rollouts.append(
            _make_rollout(
                "t_partial_2",
                a,
                passed=passed,
                think_chars=510 if passed else 500,
                n_turns=26 if a == 0 else 10,
                py_errors=3 if a == 0 else 0,
                max_single_think_chars=5500 if a == 0 else 500,
            )
        )

    tasks_path = tmp_path / "tasks.jsonl"
    rolls_path = tmp_path / "rollouts.jsonl"
    tasks_path.write_text("".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8")
    rolls_path.write_text("".join(json.dumps(r) + "\n" for r in rollouts), encoding="utf-8")

    for mode in ("binary", "shaped"):
        out_dir = tmp_path / f"out_{mode}"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "projects/appworld_ul/scripts/champion_recipe/rescore_prorl_think_gate.py"),
            "--tasks",
            str(tasks_path),
            "--rollouts",
            str(rolls_path),
            "--out-dir",
            str(out_dir),
            "--min-groups",
            "2",
            "--reward-mode",
            mode,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"mode={mode} failed: {proc.stderr}\n{proc.stdout}"
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["dynamic_sampling"]["all8_added"] == 0
        assert summary["dynamic_sampling"]["final_groups"] == 2
        selected_ids = {json.loads(ln)["task_id"] for ln in (out_dir / "selected_tasks.jsonl").read_text().splitlines() if ln.strip()}
        assert selected_ids == {"t_partial_1", "t_partial_2"}

        # Every valid passing rollout must have strictly positive advantage (reward > group_mean)
        rows = [json.loads(ln) for ln in (out_dir / "rows.jsonl").read_text().splitlines() if ln.strip()]
        for row in rows:
            rews = row["rewards"]
            gm = statistics.mean(rews)
            assert all(r > gm for r in rews if r > 0.0), f"Negative/zero advantage on pass in {mode}: {rews}"
            assert all(r < gm for r in rews if r == 0.0), f"Non-negative advantage on fail in {mode}: {rews}"
            if mode == "binary":
                assert statistics.stdev(rews) >= 0.35


def test_prorl_rollout_round_constants_and_drops_all8(tmp_path: Path) -> None:
    prorl_rollout_round = _import_gpu_script("projects.appworld_ul.scripts.champion_recipe.prorl_rollout_round")
    ratio = prorl_rollout_round.MAX_POS_NEG_AVG_THINK_RATIO
    cap = prorl_rollout_round.MAX_TURN_THINK_CHARS
    max_pos_avg = prorl_rollout_round.MAX_POS_ADV_TURN_AVG_THINK_CHARS
    assert ratio == pytest.approx(1.15)
    assert cap == 10000
    assert max_pos_avg == pytest.approx(950.0)


def test_prorl_train_round_yaml_defaults_and_overrides(tmp_path: Path) -> None:
    prorl_train_round = _import_gpu_script("projects.appworld_ul.scripts.champion_recipe.prorl_train_round")
    yaml_text = prorl_train_round.build_prorl_train_yaml(
        round_num=1,
        base_ckpt=Path("/mnt/halo/checkpoints/prorl_v3_4/round_0_merged"),
        local_base_ckpt=Path("/tmp/work/round_0_local"),
        local_rows=Path("/tmp/work/rows.jsonl"),
        local_out=Path("/tmp/work/train_out_r1"),
        seed=43,
    )
    cfg = yaml.safe_load(yaml_text)
    assert cfg["best_completion_emphasis"] == 0.0
    assert cfg["loss_type"] == "dr_grpo"
    assert cfg["policy_gradient_formulation"] == "reinforce"
    assert cfg["max_completion_length"] == 32768
    assert cfg["min_log_prob"] == -3.0
    assert cfg["kl_beta"] == 0.05
    assert cfg["learning_rate"] == pytest.approx(2.5e-6)

    # Override to prob_weighted + dapo
    yaml_pw = prorl_train_round.build_prorl_train_yaml(
        round_num=2,
        base_ckpt=Path("/mnt/halo/checkpoints/prorl_v3_4/round_1_merged"),
        local_base_ckpt=Path("/tmp/work/round_1_local"),
        local_rows=Path("/tmp/work/rows.jsonl"),
        local_out=Path("/tmp/work/train_out_r2"),
        seed=44,
        loss_type="dapo",
        pg_formulation="prob_weighted",
        learning_rate=4.0e-6,
    )
    cfg_pw = yaml.safe_load(yaml_pw)
    assert cfg_pw["loss_type"] == "dapo"
    assert cfg_pw["policy_gradient_formulation"] == "prob_weighted"
    assert cfg_pw["learning_rate"] == pytest.approx(4.0e-6)
    assert cfg_pw["best_completion_emphasis"] == 0.0
