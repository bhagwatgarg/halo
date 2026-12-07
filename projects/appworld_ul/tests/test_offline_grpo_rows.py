"""Offline GRPO rows from sorted attempts, and the Modal image that trains them with this checkout's Halo."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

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
