"""The seed-sweep summary, the GRPO task filter that reads it, and the Modal GPU stage guard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from projects.appworld_ul.metrics.scoring import EpisodeScore
from projects.appworld_ul.scripts import gpu_guard, sort_grpo_tasks, summarize_pass4

_SOLVES = {"a": [True, True, True, True], "b": [True, False, False, True], "c": [False] * 4}


def _write_reports(root: Path, model: str, solves: dict[str, list[bool]]) -> None:
    for seed in range(len(next(iter(solves.values())))):
        out = root / f"seed_{seed}" / f"eval_v2_{model}"
        out.mkdir(parents=True)
        episodes = [{"task_id": t, "category": "normal", "i_tgc": v[seed]} for t, v in solves.items()]
        (out / "eval_report.json").write_text(json.dumps({"episodes": episodes}))


def test_summary_counts_pass_at_1_and_pass_at_k(tmp_path: Path) -> None:
    _write_reports(tmp_path, "ep2", _SOLVES)
    summary = summarize_pass4.summarize(*summarize_pass4.solve_counts(tmp_path, "ep2"))
    assert summary["attempts"] == 4 and summary["pass_at_4"] == round(2 / 3, 4)
    assert summary["pass_at_1"] == round((1 + 0.5 + 0) / 3, 4)
    assert summary["solved_count_histogram"] == {0: 1, 2: 1, 4: 1}


def test_summary_refuses_reports_that_disagree_on_tasks(tmp_path: Path) -> None:
    _write_reports(tmp_path, "ep2", _SOLVES)
    report = tmp_path / "seed_3/eval_v2_ep2/eval_report.json"
    data = json.loads(report.read_text())
    report.write_text(json.dumps({"episodes": data["episodes"][:2]}))
    with pytest.raises(SystemExit, match="miss a result"):
        summarize_pass4.solve_counts(tmp_path, "ep2")


def _graded_episodes(root: Path, model: str, solves: dict[str, list[bool]]) -> None:
    score = EpisodeScore.from_dict(
        {
            "task_id": "t",
            "scenario_id": "s",
            "category": "normal",
            "tgc": True,
            "i_tgc": True,
            "db_goal_passed": True,
            "all_required_elicited": True,
            "confirmation_order_passed": True,
            "infeasible_reported": False,
            "has_collateral_damage": False,
            "collateral_mutation_count": 0,
            "false_positive_ask": False,
            "false_positive_refusal": False,
            "num_required": 0,
            "num_elicited_required": 0,
            "num_asks": 0,
            "num_relevant_asks": 0,
            "num_irrelevant_asks": 0,
        }
    )
    for seed in range(len(next(iter(solves.values())))):
        out = root / f"seed_{seed}" / f"eval_v2_{model}"
        out.mkdir(parents=True)
        (out / "eval_report.json").write_text("{}")
        recs = []
        for task, verdicts in solves.items():
            solved = verdicts[seed]
            grade = {
                "i_tgc": float(solved),
                "goal_verified": solved,
                "episode_score": {**score.to_dict(), "task_id": task, "i_tgc": solved, "tgc": solved},
            }
            recs.append(
                {
                    "spec": {"task_id": task},
                    "score": {"category": "normal"},
                    "transcript": {"messages": [{"role": "user", "content": task}]},
                    "grade": grade,
                }
            )
        (out / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def test_grpo_filter_keeps_tasks_solved_on_some_attempts_and_keeps_every_rollout(tmp_path: Path) -> None:
    _graded_episodes(tmp_path / "evals", "pol", _SOLVES)
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps({"task_id": t, "category": "normal"}) + "\n" for t in _SOLVES))
    out = tmp_path / "kept.jsonl"
    sort_grpo_tasks.main(
        [
            *("--tasks", str(tasks), "--output", str(out), "--eval-root", str(tmp_path / "evals")),
            *("--policy-base-url", "http://unused", "--policy-model", "pol", "--user-sim-provider", "nebius"),
            *("--budget-cap-usd", "1"),
        ]
    )
    assert [json.loads(line)["task_id"] for line in out.read_text().splitlines()] == ["b"]
    rollouts = [json.loads(line) for line in out.with_suffix(".rollouts.jsonl").read_text().splitlines()]
    assert len(rollouts) == 12 and {r["attempt"] for r in rollouts} == {0, 1, 2, 3}
    assert {(r["task_id"], r["attempt"]): r["reward"] for r in rollouts}[("b", 0)] == 1.0
    assert {(r["task_id"], r["attempt"]): r["reward"] for r in rollouts}[("b", 1)] == 0.0
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["reward_histogram"] == {"0.0": 6, "1.0": 6} and summary["kept_tasks"] == 1


def test_gpu_guard_runs_a_stage_and_refuses_past_its_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_guard, "_modal_json", lambda *args: [])
    common = ["--budget-usd", "1", "--usd-per-hour", "36", "--state-dir", str(tmp_path)]
    assert gpu_guard.main([*common, "first", sys.executable, "-c", "print('ok')"]) == 0
    state = json.loads((tmp_path / "state.json").read_text())
    assert state[0]["status"] == "done" and state[0]["remaining_containers"] == 0
    assert (tmp_path / "first.log").read_text().strip() == "ok"
    # $1 at $36/h is 100 seconds of GPU time.
    state[0]["seconds"] = 100.0
    (tmp_path / "state.json").write_text(json.dumps(state))
    with pytest.raises(SystemExit, match="spent"):
        gpu_guard.main([*common, "second", sys.executable, "-c", "print('late')"])


def test_gpu_guard_refuses_while_a_container_is_live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_guard, "_modal_json", lambda *args: [{"container_id": "c1"}])
    with pytest.raises(SystemExit, match="active container"):
        gpu_guard.main(["--budget-usd", "1", "--usd-per-hour", "9.6", "--state-dir", str(tmp_path), "x", "true"])


def test_grpo_filter_runs_every_task_on_each_missing_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _graded_episodes(tmp_path / "evals", "pol", {t: v[:3] for t, v in _SOLVES.items()})
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps({"task_id": t, "category": "normal"}) + "\n" for t in _SOLVES))
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], check: bool) -> None:
        calls.append(cmd)
        _graded_episodes(tmp_path / "late", "pol", {t: [v[3]] for t, v in _SOLVES.items()})
        (tmp_path / "evals/seed_3").mkdir()
        (tmp_path / "late/seed_0/eval_v2_pol").rename(tmp_path / "evals/seed_3/eval_v2_pol")

    monkeypatch.setattr(sort_grpo_tasks.subprocess, "run", _fake_run)
    sort_grpo_tasks.main(
        [
            *("--tasks", str(tasks), "--output", str(tmp_path / "kept.jsonl"), "--eval-root", str(tmp_path / "evals")),
            *("--policy-base-url", "http://u", "--policy-model", "pol", "--user-sim-provider", "nebius"),
            *("--budget-cap-usd", "1"),
        ]
    )
    assert len(calls) == 1 and calls[0][calls[0].index("--seed") + 1] == "3"
    assert calls[0][calls[0].index("--max-tasks") + 1] == "3" and "--resume" in calls[0]
