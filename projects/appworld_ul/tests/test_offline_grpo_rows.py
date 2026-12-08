"""Offline GRPO rows from sorted attempts, and the Modal image that trains them with this checkout's Halo."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

from projects.appworld_ul.scripts import build_offline_grpo_rows, modal_train_and_eval

_REPO = Path(__file__).resolve().parents[3]
_PROMPT = [{"role": "system", "content": "agent"}, {"role": "user", "content": "archive the note"}]


def _attempt(task: str, attempt: int, reward: float, reply: str | None) -> dict:
    messages = None if reply is None else [*_PROMPT, {"role": "assistant", "content": reply, "extra": 1}]
    return {"task_id": task, "attempt": attempt, "reward": reward, "messages": messages}


def test_rows_group_each_task_s_attempts_under_one_prompt() -> None:
    rollouts = [
        _attempt("t1", 1, 0.0, "wrong"),
        _attempt("t1", 0, 1.0, "right"),
        _attempt("t2", 0, 1.0, "right"),
        _attempt("t2", 1, 0.0, None),
    ]
    rows, dropped = build_offline_grpo_rows.build_rows(rollouts, ["t1", "t2"])
    assert dropped == {"errored_attempts": 1, "tasks_under_two_attempts": 1}
    assert rows == [
        {
            "task_id": "t1",
            "prompt": _PROMPT,
            "completions": [[{"role": "assistant", "content": "right"}], [{"role": "assistant", "content": "wrong"}]],
            "rewards": [1.0, 0.0],
        }
    ]


def test_attempts_from_different_prompts_are_refused() -> None:
    other = _attempt("t1", 1, 0.0, "x")
    other["messages"][1] = {"role": "user", "content": "another task"}
    with pytest.raises(SystemExit, match="different prompts"):
        build_offline_grpo_rows.build_rows([_attempt("t1", 0, 1.0, "y"), other], ["t1"])


def test_rows_trim_trailing_non_assistant_turns_and_drop_assistantless_attempts() -> None:
    a0 = {
        "task_id": "t1",
        "attempt": 0,
        "reward": 1.0,
        "messages": [
            *_PROMPT,
            {"role": "assistant", "content": "step 1"},
            {"role": "user", "content": "Observation: mid"},
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "Observation: [Task completed: status=success]"},
        ],
    }
    a1 = {
        "task_id": "t1",
        "attempt": 1,
        "reward": 0.0,
        "messages": [
            *_PROMPT,
            {"role": "assistant", "content": "wrong"},
            {"role": "user", "content": "Observation: error"},
        ],
    }
    a2_no_asst = {
        "task_id": "t1",
        "attempt": 2,
        "reward": 0.0,
        "messages": [*_PROMPT, {"role": "user", "content": "orphan observation"}],
    }
    rows, dropped = build_offline_grpo_rows.build_rows([a0, a1, a2_no_asst], ["t1"])
    assert dropped == {"errored_attempts": 1, "tasks_under_two_attempts": 0}
    assert len(rows) == 1
    assert rows[0]["completions"] == [
        [
            {"role": "assistant", "content": "step 1"},
            {"role": "user", "content": "Observation: mid"},
            {"role": "assistant", "content": "done"},
        ],
        [{"role": "assistant", "content": "wrong"}],
    ]
    assert all(comp[-1]["role"] == "assistant" for comp in rows[0]["completions"])


def test_rows_binarize_rewards_at_threshold() -> None:
    rollouts = [
        _attempt("t1", 0, 1.0, "clean pass"),
        _attempt("t1", 1, 0.98, "shaved pass"),
        _attempt("t1", 2, 0.28, "goal only"),
        _attempt("t1", 3, 0.0, "fail"),
    ]
    raw_rows, _ = build_offline_grpo_rows.build_rows(rollouts, ["t1"])
    assert raw_rows[0]["rewards"] == [1.0, 0.98, 0.28, 0.0]

    bin_rows, _ = build_offline_grpo_rows.build_rows(rollouts, ["t1"], binarize_at=0.9)
    assert bin_rows[0]["rewards"] == [1.0, 1.0, 0.0, 0.0]


def test_build_rows_cli_reports_binarized_and_degenerate_counts(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    rollouts_path = tmp_path / "rollouts.jsonl"
    tasks_path = tmp_path / "tasks.jsonl"
    out_path = tmp_path / "rows.jsonl"
    rollouts = [
        _attempt("t1", 0, 1.0, "ok"),
        _attempt("t1", 1, 0.28, "partial"),
        _attempt("t2", 0, 1.0, "ok"),
        _attempt("t2", 1, 0.98, "shaved"),
    ]
    rollouts_path.write_text("\n".join(json.dumps(r) for r in rollouts) + "\n", encoding="utf-8")
    tasks_path.write_text('{"task_id": "t1"}\n{"task_id": "t2"}\n', encoding="utf-8")

    rc = build_offline_grpo_rows.main(
        [
            "--rollouts",
            str(rollouts_path),
            "--tasks",
            str(tasks_path),
            "--binarize-at",
            "0.9",
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out.strip())
    assert summary == {
        "tasks": 2,
        "rows": 2,
        "degenerate_groups": 1,
        "non_degenerate_rows": 1,
        "completions": 4,
        "non_degenerate_completions": 2,
        "errored_attempts": 0,
        "tasks_under_two_attempts": 0,
        "binarize_at": 0.9,
    }


def test_offline_grpo_runtime_yaml_supports_smoke_and_lr_arm_overrides(tmp_path: Path) -> None:
    base_yaml = _REPO / "projects/appworld_ul/configs/grpo_ministral3_14b_offline.yaml"
    smoke_path = modal_train_and_eval.write_runtime_sft_yaml(
        base_yaml,
        tmp_path / "smoke.yaml",
        dataset_paths=["/mnt/halo/datasets/appworld_ul/grpo_offline/rows.jsonl"],
        output_dir="/mnt/halo/runs/grpo_smoke",
        model_path="/mnt/halo/checkpoints/appworld-v3-a-117-merged",
        learning_rate=2.0e-5,
        overrides={"max_steps": 5, "save_strategy": "no"},
    )
    loaded = yaml.safe_load(smoke_path.read_text(encoding="utf-8"))
    assert loaded["learning_rate"] == pytest.approx(2.0e-5)
    assert loaded["max_steps"] == 5
    assert loaded["save_strategy"] == "no"
    assert loaded["advantage_method"] == "quantile_uniform"
    assert loaded["min_log_prob"] == pytest.approx(-3.0)


def test_the_modal_image_ships_every_directory_training_imports() -> None:
    assert modal_train_and_eval.FORK_ROOT == "/fork"
    for rel in modal_train_and_eval.FORK_DIRS:
        assert (_REPO / rel).is_dir(), rel
    assert {"halo", "scripts"} <= set(modal_train_and_eval.FORK_DIRS)


def test_the_stage_command_refuses_output_inside_the_checkout(tmp_path: Path) -> None:
    script = _REPO / "projects/appworld_ul/scripts/train_grpo_offline.sh"
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "MODAL_TOKEN_ID": "x", "MODAL_TOKEN_SECRET": "y"}
    proc = subprocess.run(
        ["bash", str(script), "--tasks", "k.jsonl", "--out", str(_REPO / "out"), "--output-dir", "/mnt/x"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 2 and "outside the checkout" in proc.stderr
    assert not (_REPO / "out").exists()


def test_the_stage_command_refuses_a_start_adapter_it_cannot_serve_or_merge(tmp_path: Path) -> None:
    """A bare path gives the collection no served name, and a path off the volume has nothing to merge."""
    script = _REPO / "projects/appworld_ul/scripts/train_grpo_offline.sh"
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "MODAL_TOKEN_ID": "x", "MODAL_TOKEN_SECRET": "y"}
    for spec in ("/mnt/halo/runs/a/checkpoint-9", "a=/tmp/a/checkpoint-9", "a=/mnt/halo/runs/a/final"):
        proc = subprocess.run(
            [
                "bash",
                str(script),
                "--tasks",
                "k.jsonl",
                "--out",
                str(tmp_path / "o"),
                "--output-dir",
                "/mnt/x",
                "--start-adapter",
                spec,
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 2 and "--start-adapter is name=" in proc.stderr, spec
    assert not (tmp_path / "o").exists()


def test_validate_collector_env_requires_live_api_keys() -> None:
    modal_train_and_eval.validate_collector_env(
        "nebius",
        {"NEBIUS_API_KEY": "nk-1", "OPENROUTER_API_KEY": "ok-1"},
    )
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        modal_train_and_eval.validate_collector_env("nebius", {"NEBIUS_API_KEY": "nk-1", "OPENROUTER_API_KEY": "  "})
    with pytest.raises(ValueError, match="NEBIUS_API_KEY"):
        modal_train_and_eval.validate_collector_env("nebius", {"OPENROUTER_API_KEY": "ok-1"})
    modal_train_and_eval.validate_collector_env("mock", {})
    modal_train_and_eval.validate_collector_env("local_vllm", {})


def test_collect_grpo_modal_rejects_bad_adapter_and_output_dir(tmp_path: Path) -> None:
    script = _REPO / "projects/appworld_ul/scripts/collect_grpo_modal.sh"
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text('{"task_id": "t1"}\n', encoding="utf-8")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}

    for spec in ("/mnt/halo/runs/a/checkpoint-9", "a=/tmp/a/checkpoint-9", "a=/mnt/halo/runs/a/final"):
        proc = subprocess.run(
            [
                "bash",
                str(script),
                "--tasks",
                str(tasks),
                "--output-dir",
                "/mnt/halo/datasets/appworld_ul/grpo_offline/out",
                "--start-adapter",
                spec,
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 2 and "--start-adapter must be name=" in proc.stderr, spec

    proc_out = subprocess.run(
        [
            "bash",
            str(script),
            "--tasks",
            str(tasks),
            "--output-dir",
            "/tmp/not_on_volume",
            "--start-adapter",
            "v3_a=/mnt/halo/checkpoints/appworld-v3-a/checkpoint-117",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_out.returncode == 2 and "--output-dir must start with /mnt/halo/" in proc_out.stderr


def test_train_grpo_offline_forwards_base_model_to_sweep_and_modal(tmp_path: Path) -> None:
    script = _REPO / "projects/appworld_ul/scripts/train_grpo_offline.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture_file = tmp_path / "captured.txt"
    fake_uvx = fake_bin / "uvx"
    fake_uvx.write_text(
        "#!/usr/bin/env bash\n"
        f"if [[ \"$*\" == *deploy* ]]; then\n"
        f"  printf 'DEPLOY_BASE=%s\\n' \"${{APPWORLD_VLLM_MODEL-<unset>}}\" > {capture_file}\n"
        "  exit 17\n"
        "fi\n"
        f"if [[ \"$*\" == *train_grpo_offline* ]]; then\n"
        f"  printf '%s\\n' \"$@\" > {capture_file}\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_uvx.chmod(fake_uvx.stat().st_mode | stat.S_IEXEC)

    env = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(tmp_path),
        "MODAL_TOKEN_ID": "x",
        "MODAL_TOKEN_SECRET": "y",
    }
    reasoning_base = "/mnt/halo/hf/ministral3-14b-reasoning"
    adapter = "r=/mnt/halo/checkpoints/appworld-v3-1-reasoning-a/checkpoint-100"

    # 1. Collection step forwards --base-model to run_modal_eval_sweep.sh (setting APPWORLD_VLLM_MODEL).
    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(json.dumps({"task_id": "t1"}) + "\n", encoding="utf-8")
    proc_collect = subprocess.run(
        [
            "bash",
            str(script),
            "--tasks",
            str(tasks_file),
            "--out",
            str(tmp_path / "out_collect"),
            "--output-dir",
            "/mnt/halo/runs/grpo_r",
            "--start-adapter",
            adapter,
            "--base-model",
            reasoning_base,
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_collect.returncode == 17, proc_collect.stderr
    assert capture_file.read_text(encoding="utf-8").strip() == f"DEPLOY_BASE={reasoning_base}"

    # 2. Training step forwards --base-model-dir to modal_train_and_eval.py --action train_grpo_offline.
    rollouts_file = tmp_path / "rollouts.jsonl"
    rollouts_file.write_text(
        "\n".join(json.dumps(r) for r in (_attempt("t1", 0, 1.0, "right"), _attempt("t1", 1, 0.0, "wrong"))) + "\n",
        encoding="utf-8",
    )
    capture_file.unlink()
    proc_train = subprocess.run(
        [
            "bash",
            str(script),
            "--tasks",
            str(tasks_file),
            "--rollouts",
            str(rollouts_file),
            "--out",
            str(tmp_path / "out_train"),
            "--output-dir",
            "/mnt/halo/runs/grpo_r",
            "--start-adapter",
            adapter,
            "--base-model",
            reasoning_base,
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_train.returncode == 0, proc_train.stderr
    argv_lines = capture_file.read_text(encoding="utf-8").splitlines()
    assert "--base-model-dir" in argv_lines
    assert argv_lines[argv_lines.index("--base-model-dir") + 1] == reasoning_base

    # 3. Without --base-model, --base-model-dir is omitted so Instruct/adapter_config defaults remain intact.
    capture_file.unlink()
    proc_default = subprocess.run(
        [
            "bash",
            str(script),
            "--tasks",
            str(tasks_file),
            "--rollouts",
            str(rollouts_file),
            "--out",
            str(tmp_path / "out_default"),
            "--output-dir",
            "/mnt/halo/runs/grpo_i",
            "--start-adapter",
            adapter,
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_default.returncode == 0, proc_default.stderr
    assert "--base-model-dir" not in capture_file.read_text(encoding="utf-8").splitlines()
