"""Infra-failure detection, repair and INVALID reporting for ``scripts/eval_health.py`` (pure CPU)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from projects.appworld_ul.scripts import eval_health


def _episode(task: str, *, timeout: bool = False, error: str | None = None) -> dict:
    return {
        "spec": {"task_id": task},
        "score": {"task_id": task, "i_tgc": True},
        "transcript": None if error else {"episode_timeout": timeout, "turns_used": 12},
        **({"error": error} if error else {}),
    }


def _write_run(out: Path, split: str, seed: str, episodes: list[dict], *, report: bool = True) -> Path:
    run = out / f"{split}_seed{seed}"
    run.mkdir(parents=True)
    (run / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes), encoding="utf-8")
    if report:
        metrics = {"num_episodes": len(episodes), "i_tgc": 0.5, "tgc": 0.6}
        (run / "eval_report.json").write_text(json.dumps({"metrics": metrics}), encoding="utf-8")
    return run


def test_clean_episodes_report_no_failures(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "dev", "0", [_episode("a"), _episode("b")])
    assert eval_health.check_run(run) == {}


def test_timeouts_and_user_sim_errors_are_infra_failures(tmp_path: Path) -> None:
    episodes = [
        _episode("ok"),
        _episode("slow", timeout=True),
        _episode("sim", error="user_sim endpoint HTTP 429: rate limit"),
    ]
    failures = eval_health.check_run(_write_run(tmp_path, "dev", "0", episodes))
    assert set(failures) == {"slow", "sim"}
    assert failures["slow"] == ["episode_timeout"]
    assert "HTTP 429" in failures["sim"][0]


def test_missing_report_fails_the_whole_run(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "dev", "0", [_episode("a")], report=False)
    assert "<run>" in eval_health.check_run(run)


def test_prune_removes_only_failed_episodes_so_resume_reruns_them(tmp_path: Path) -> None:
    run = _write_run(
        tmp_path, "dev", "0", [_episode("ok"), _episode("slow", timeout=True), _episode("sim", error="boom")]
    )
    assert sorted(eval_health.prune_failed_episodes(run)) == ["sim", "slow"]
    assert [r["spec"]["task_id"] for r in eval_health.read_episodes(run)] == ["ok"]
    assert eval_health.prune_failed_episodes(run) == []


def test_truncated_trailing_line_does_not_hide_failures(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "dev", "0", [_episode("slow", timeout=True)])
    with (run / "episodes.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"spec": {"task_id": "cut')
    assert set(eval_health.check_run(run)) == {"slow"}


def test_clean_summary_is_valid_and_aggregates_seeds(tmp_path: Path) -> None:
    for seed in ("0", "1"):
        _write_run(tmp_path, "dev", seed, [_episode("a"), _episode("b")])
    summary = eval_health.summarize(tmp_path, ["dev"], ["0", "1"])
    assert summary["valid"] is True
    assert summary["splits"]["dev"]["i_tgc_mean_pct"] == 50.0
    assert eval_health.render_summary(summary).startswith("SCORE VALID")


def test_one_timeout_makes_the_whole_summary_invalid_and_the_banner_says_so(tmp_path: Path) -> None:
    _write_run(tmp_path, "dev", "0", [_episode("a")])
    _write_run(tmp_path, "dev", "1", [_episode("a"), _episode("slow", timeout=True)])
    summary = eval_health.summarize(tmp_path, ["dev"], ["0", "1"])
    text = eval_health.render_summary(summary)
    assert summary["valid"] is False
    assert text.startswith("SCORE INVALID")
    assert "SCORE VALID" not in text
    assert "dev seed 1: slow: episode_timeout" in text


def test_a_split_with_no_report_is_invalid(tmp_path: Path) -> None:
    summary = eval_health.summarize(tmp_path, ["dev"], ["0"])
    assert summary["valid"] is False


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, eval_health.__file__, *args], capture_output=True, text=True, check=False)


def test_cli_summarize_exits_3_on_infra_failures_and_never_prints_a_valid_score(tmp_path: Path) -> None:
    _write_run(tmp_path, "dev", "0", [_episode("slow", timeout=True)])
    proc = _cli("summarize", str(tmp_path), "dev", "0")
    assert proc.returncode == eval_health.EXIT_INVALID
    assert "SCORE INVALID" in proc.stdout and "SCORE VALID" not in proc.stdout
    assert json.loads((tmp_path / "summary_3seed.json").read_text())["valid"] is False


def test_cli_check_and_prune_round_trip(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "dev", "0", [_episode("ok"), _episode("slow", timeout=True)])
    assert _cli("check", str(run)).returncode == eval_health.EXIT_INVALID
    assert _cli("prune", str(run)).returncode == 0
    assert _cli("check", str(run)).returncode == 0


@pytest.mark.parametrize("rec", [{}, {"transcript": "not-a-dict"}, {"error": ""}])
def test_malformed_records_are_not_misread_as_failures(rec: dict) -> None:
    assert eval_health.classify_episode(rec) == []
