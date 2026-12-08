"""Unit tests for gated-decay GRPO rollout rescoring and category filtering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from projects.appworld_ul.scripts import rescore_and_filter as raf


def _assistant_msg(content: str = "<think>ok</think>\n```python\nprint(1)\n```") -> dict[str, str]:
    return {"role": "assistant", "content": content}


def _make_rollout(
    task_id: str,
    attempt: int,
    *,
    full_pass: bool = True,
    i_tgc: bool = True,
    error: str | None = None,
    num_irrelevant_asks: int = 0,
    num_assistant_turns: int = 3,
    assistant_contents: list[str] | None = None,
) -> dict[str, Any]:
    if assistant_contents is not None:
        msgs = [{"role": "user", "content": "hi"}, *({"role": "assistant", "content": c} for c in assistant_contents)]
    else:
        msgs = [{"role": "user", "content": "hi"}, *(_assistant_msg() for _ in range(num_assistant_turns))]
    return {
        "task_id": task_id,
        "attempt": attempt,
        "full_pass": full_pass,
        "error": error,
        "reward": 0.0,
        "grade": {
            "i_tgc": i_tgc,
            "reward": 0.0,
            "episode_score": {"num_irrelevant_asks": num_irrelevant_asks},
        },
        "messages": msgs,
    }


def test_gated_decay_reward_zero_on_non_pass() -> None:
    """Any failed full_pass, missing i_tgc, or runtime error gates reward strictly to 0.0."""
    for kwargs in (
        {"full_pass": False, "i_tgc": True},
        {"full_pass": True, "i_tgc": False},
        {"full_pass": True, "i_tgc": True, "error": "timeout"},
    ):
        reward, diag = raf.compute_gated_decay_reward(_make_rollout("t1", 0, **kwargs))
        assert reward == 0.0
        assert diag["passed"] is False


def test_gated_decay_reward_clean_pass_is_one() -> None:
    """Clean passing rollout with <= 14 turns and valid code/think hygiene scores 1.0."""
    reward, diag = raf.compute_gated_decay_reward(_make_rollout("t1", 0, num_assistant_turns=14))
    assert reward == 1.0
    assert diag == {
        "passed": True,
        "irrelevant_asks": 0,
        "excess_turns": 0,
        "hygiene_fault": False,
        "clamped": False,
    }


def test_gated_decay_reward_applies_irrelevant_asks_and_excess_turns() -> None:
    """Irrelevant asks (-0.10 each) and turns beyond 14 (-0.02 each) decay passing reward."""
    reward, diag = raf.compute_gated_decay_reward(
        _make_rollout("t1", 0, num_irrelevant_asks=2, num_assistant_turns=17)
    )
    assert reward == pytest.approx(0.74)
    assert diag["irrelevant_asks"] == 2
    assert diag["excess_turns"] == 3
    assert diag["hygiene_fault"] is False
    assert diag["clamped"] is False


@pytest.mark.parametrize(
    "bad_content",
    [
        "<think>unclosed\n```python\nprint(1)\n```",
        "<think>no code block here</think>\nDone.",
        "<think>ok</think>\n```python\n" + ("x" * 14000) + "\n```",
    ],
    ids=["unbalanced_think", "zero_code_blocks", "turn_too_long"],
)
def test_gated_decay_reward_hygiene_fault_penalty(bad_content: str) -> None:
    """Unbalanced think tags, missing fenced code blocks, or >= 14k-char turns subtract 0.10."""
    reward, diag = raf.compute_gated_decay_reward(_make_rollout("t1", 0, assistant_contents=[bad_content]))
    assert reward == pytest.approx(0.90)
    assert diag["hygiene_fault"] is True


def test_gated_decay_reward_clamps_passing_floor_at_half() -> None:
    """Passing rollouts with heavy penalties clamp at the 0.50 floor instead of dropping below."""
    reward, diag = raf.compute_gated_decay_reward(
        _make_rollout("t1", 0, num_irrelevant_asks=5, num_assistant_turns=25, assistant_contents=["no code"] * 25)
    )
    assert reward == 0.5
    assert diag["clamped"] is True


def test_stratified_cap_is_deterministic_and_preserves_quotas() -> None:
    """Stratified cap hits exact cap via largest-remainder allocation and repeats identically for a seed."""
    items = [
        ("c1_a", 1),
        ("c1_b", 1),
        ("c1_c", 1),
        ("c2_a", 2),
        ("c2_b", 2),
        ("c3_a", 3),
        ("c3_b", 3),
    ]
    chosen1, alloc1 = raf.stratified_cap(items, cap=4, seed=42)
    chosen2, alloc2 = raf.stratified_cap(items, cap=4, seed=42)
    assert chosen1 == chosen2
    assert alloc1 == alloc2
    assert len(chosen1) == 4
    # Exact proportional quotas: 12/7=1.71, 8/7=1.14, 8/7=1.14 -> floor (1,1,1) + remainder -> (2,1,1).
    assert alloc1 == {1: (3, 2), 2: (2, 1), 3: (2, 1)}


def test_rescore_and_filter_cli_end_to_end(tmp_path: Path) -> None:
    """CLI rescores rewards, drops degenerate & infeasible groups, keeps 8/8-with-variance, and caps compositional."""
    tasks = [
        {"task_id": "u_mixed", "category": "underspecified"},
        {"task_id": "n_degen_all_pass", "category": "normal"},
        {"task_id": "n_all_pass_with_var", "category": "normal"},
        {"task_id": "inf_mixed", "category": "infeasible"},
        {"task_id": "comp_1", "category": "compositional"},
        {"task_id": "comp_2", "category": "compositional"},
        {"task_id": "comp_3", "category": "compositional"},
    ]
    rollouts = [
        # u_mixed: 1 pass + 1 fail -> kept (non-degenerate), attempts intentionally reversed to check sorting.
        _make_rollout("u_mixed", 1, full_pass=False),
        _make_rollout("u_mixed", 0, full_pass=True),
        # n_degen_all_pass: both clean passes -> reward 1.0 & 1.0 -> pstdev 0 -> dropped.
        _make_rollout("n_degen_all_pass", 0, full_pass=True),
        _make_rollout("n_degen_all_pass", 1, full_pass=True),
        # n_all_pass_with_var: both pass, but attempt 1 has an irrelevant ask (0.9 vs 1.0) -> kept!
        _make_rollout("n_all_pass_with_var", 0, full_pass=True, num_irrelevant_asks=0),
        _make_rollout("n_all_pass_with_var", 1, full_pass=True, num_irrelevant_asks=1),
        # inf_mixed: non-degenerate, but infeasible is excluded by default.
        _make_rollout("inf_mixed", 0, full_pass=True),
        _make_rollout("inf_mixed", 1, full_pass=False),
        # 3 non-degenerate compositional tasks -> capped to 2.
        _make_rollout("comp_1", 0, full_pass=True),
        _make_rollout("comp_1", 1, full_pass=False),
        _make_rollout("comp_2", 0, full_pass=True),
        _make_rollout("comp_2", 1, full_pass=False),
        _make_rollout("comp_3", 0, full_pass=True),
        _make_rollout("comp_3", 1, full_pass=False),
    ]

    rollouts_path = tmp_path / "rollouts.jsonl"
    tasks_path = tmp_path / "tasks.jsonl"
    out_dir = tmp_path / "out"
    raf.write_jsonl(rollouts_path, rollouts)
    raf.write_jsonl(tasks_path, tasks)

    rc = raf.main(
        [
            "--rollouts",
            str(rollouts_path),
            "--tasks",
            str(tasks_path),
            "--out-dir",
            str(out_dir),
            "--compositional-cap",
            "2",
            "--seed",
            "42",
            "--expected-rollouts",
            str(len(rollouts)),
        ]
    )
    assert rc == 0

    kept_tasks = [json.loads(line) for line in (out_dir / "kept_tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    kept_rollouts = [
        json.loads(line) for line in (out_dir / "kept_tasks.rollouts.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    kept_ids = [t["task_id"] for t in kept_tasks]
    assert kept_ids[:2] == ["u_mixed", "n_all_pass_with_var"]
    assert "n_degen_all_pass" not in kept_ids
    assert "inf_mixed" not in kept_ids
    assert len([tid for tid in kept_ids if tid.startswith("comp_")]) == 2
    assert len(kept_rollouts) == 8

    # Verify attempts are sorted and both top-level and grade rewards are updated.
    u_rows = [r for r in kept_rollouts if r["task_id"] == "u_mixed"]
    assert [r["attempt"] for r in u_rows] == [0, 1]
    assert [r["reward"] for r in u_rows] == [1.0, 0.0]
    assert [r["grade"]["reward"] for r in u_rows] == [1.0, 0.0]

    var_rows = [r for r in kept_rollouts if r["task_id"] == "n_all_pass_with_var"]
    assert [r["reward"] for r in var_rows] == [1.0, 0.9]


def test_rescore_and_filter_rejects_duplicates_and_wrong_expected_count() -> None:
    """Duplicate (task_id, attempt) pairs and mismatched --expected-rollouts fail loudly."""
    tasks = [{"task_id": "t1", "category": "normal"}]
    dup_rollouts = [_make_rollout("t1", 0, full_pass=True), _make_rollout("t1", 0, full_pass=False)]

    with pytest.raises(ValueError, match="Duplicate"):
        raf.rescore_and_filter(dup_rollouts, tasks)

    with pytest.raises(ValueError, match="Expected 5 rollouts"):
        raf.rescore_and_filter([_make_rollout("t1", 0)], tasks, expected_rollouts=5)
