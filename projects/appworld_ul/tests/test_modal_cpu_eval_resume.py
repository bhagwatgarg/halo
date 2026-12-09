"""TDD tests for incremental volume checkpointing and preemption resume in modal_cpu_eval, evaluator, and sort_grpo_tasks."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from projects.appworld_ul.appworld_ul.perturbations import RealAppWorldOverlay, save_overlay_jsonl
from projects.appworld_ul.eval.evaluator import evaluate_suite
from projects.appworld_ul.metrics.scoring import EpisodeScore
from projects.appworld_ul.scaffold.repl import CompletionRecord, EnvironmentEvalResult, EpisodeTrace, ExecutionResult
from projects.appworld_ul.scripts import modal_cpu_eval as mce
from projects.appworld_ul.scripts import run_eval, sort_grpo_tasks
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec


def _make_spec(task_id: str, category: str = "normal") -> PerturbedTaskSpec:
    return PerturbedTaskSpec(
        task_id=task_id,
        base_task_id=f"base_{task_id}",
        scenario_id=f"sc_{task_id}",
        split="dev",
        category=category,  # type: ignore[arg-type]
        sub_categories=(),
        original_instruction=f"Do {task_id}",
        perturbed_instruction=f"Do {task_id}",
    )


def _sample_overlay(task_id: str, base_task_id: str, category: str = "normal") -> RealAppWorldOverlay:
    return RealAppWorldOverlay(
        task_id=task_id,
        base_task_id=base_task_id,
        split="dev_train",
        scenario_id=base_task_id.rsplit("_", 1)[0],
        category=category,  # type: ignore[arg-type]
        target_rounds=0,
        perturbation_types=("N0_clean_normal",),
        perturbed_prompt=f"Complete task {task_id}.",
        hidden_knowledge=(),
        confirmation_rules=(),
        prohibited_questions=(),
        infeasibility_spec=None,
        user_persona={"owner_name": "Alex"},
    )


def _score_dict(task_id: str, *, i_tgc: bool, category: str = "normal") -> dict[str, Any]:
    return EpisodeScore.from_dict(
        {
            "task_id": task_id,
            "scenario_id": task_id.rsplit("_", 1)[0],
            "category": category,
            "tgc": i_tgc,
            "i_tgc": i_tgc,
            "db_goal_passed": i_tgc,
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
    ).to_dict()


class _MiniWorld:
    app_descriptions: dict[str, str] = {}
    supervisor_profile: dict[str, Any] = {}

    def __init__(self, spec: PerturbedTaskSpec) -> None:
        self.task_id = spec.task_id
        self.scenario_id = spec.scenario_id
        self.instruction = spec.perturbed_instruction
        self.trace = EpisodeTrace()

    def execute(self, code: str) -> ExecutionResult:
        self.trace.completion = CompletionRecord(seq=1, turn=1, status="success", explanation="ok")
        return ExecutionResult(stdout="ok", error=None, completed=True, completion=self.trace.completion)

    def evaluate_environment(self) -> EnvironmentEvalResult:
        ok = self.trace.completion is not None
        return EnvironmentEvalResult(passed=ok, num_passed=int(ok), num_total=1)

    def close(self) -> None:
        pass


def test_modal_cpu_eval_defaults_to_resume_enabled_with_no_resume_opt_out() -> None:
    eval_default = mce.build_eval_command(
        base_url="https://vllm.modal.run/v1",
        model="armA",
        overlay_jsonl="/mnt/halo/evals/in/dev.jsonl",
        remote_output_dir="/mnt/halo/evals/r1",
    )
    assert "--resume" in eval_default

    eval_no_resume = mce.build_eval_command(
        base_url="https://vllm.modal.run/v1",
        model="armA",
        overlay_jsonl="/mnt/halo/evals/in/dev.jsonl",
        remote_output_dir="/mnt/halo/evals/r1",
        resume=False,
    )
    assert "--resume" not in eval_no_resume

    sort_default = mce.build_grpo_sort_command(
        base_url="https://vllm.modal.run/v1",
        model="armA",
        tasks_path="/mnt/halo/datasets/tasks.jsonl",
        remote_output_dir="/mnt/halo/grpo_sort/s1",
    )
    assert "--no-resume" not in sort_default

    sort_no_resume = mce.build_grpo_sort_command(
        base_url="https://vllm.modal.run/v1",
        model="armA",
        tasks_path="/mnt/halo/datasets/tasks.jsonl",
        remote_output_dir="/mnt/halo/grpo_sort/s1",
        resume=False,
    )
    assert "--no-resume" in sort_no_resume


def test_run_and_commit_commits_periodically_by_task_count_and_interval_under_lock(tmp_path: Path) -> None:
    watch_dir = tmp_path / "run_count"
    watch_dir.mkdir()
    ep_file = watch_dir / "episodes.jsonl"

    commit_timestamps: list[float] = []
    in_flight = 0
    overlap_detected = False
    state_lock = threading.Lock()

    def _commit() -> None:
        nonlocal in_flight, overlap_detected
        with state_lock:
            in_flight += 1
            if in_flight > 1:
                overlap_detected = True
        time.sleep(0.03)
        commit_timestamps.append(time.monotonic())
        with state_lock:
            in_flight -= 1

    # Child writes 4 JSONL lines immediately, sleeps briefly so the watcher observes the 4-task threshold, then exits.
    writer_code = (
        "import pathlib, time; "
        f"p = pathlib.Path({str(ep_file)!r}); "
        "f = p.open('w', encoding='utf-8'); "
        "[(f.write(f'{{\"id\": {i}}}\\n'), f.flush()) for i in range(4)]; "
        "time.sleep(0.35); "
        "f.write('{\"id\": 4}\\n'); f.flush(); f.close()"
    )
    t0 = time.monotonic()
    mce._run_and_commit(
        [sys.executable, "-c", writer_code],
        commit_fn=_commit,
        cwd=tmp_path,
        watch_dir=watch_dir,
        commit_interval_s=60.0,
        commit_every_tasks=4,
        poll_interval_s=0.05,
    )
    t_end = time.monotonic()
    assert not overlap_detected
    # At least one mid-run commit triggered by the 4-task threshold before process exit, plus final commit.
    assert len(commit_timestamps) >= 2
    assert commit_timestamps[0] - t0 < (t_end - t0) - 0.1

    # Time-interval trigger: 1 line written (< commit_every_tasks=4) should still commit after commit_interval_s.
    watch_dir2 = tmp_path / "run_interval"
    watch_dir2.mkdir()
    seed_ep = watch_dir2 / "seed_0" / "eval_v2_m" / "episodes.jsonl"
    interval_commits: list[float] = []
    writer_code2 = (
        "import pathlib, time; "
        f"p = pathlib.Path({str(seed_ep)!r}); "
        "p.parent.mkdir(parents=True, exist_ok=True); "
        "p.write_text('{\"id\": 0}\\n', encoding='utf-8'); "
        "time.sleep(0.35)"
    )
    mce._run_and_commit(
        [sys.executable, "-c", writer_code2],
        commit_fn=lambda: interval_commits.append(time.monotonic()),
        cwd=tmp_path,
        watch_dir=watch_dir2,
        commit_interval_s=0.12,
        commit_every_tasks=4,
        poll_interval_s=0.04,
    )
    assert len(interval_commits) >= 2


def test_eval_preemption_resume_and_truncated_trailing_line_matches_clean_run(tmp_path: Path) -> None:
    specs = [_make_spec(f"t{i}") for i in range(1, 5)]

    def _policy_factory(executed: list[str]):
        class _CountingPolicy:
            def __init__(self, tid: str) -> None:
                self._tid = tid

            def generate(self, messages: list[dict[str, str]]) -> str:
                executed.append(self._tid)
                return f"```python\n# {self._tid}\napis.supervisor.complete_task(status='success')\n```"

        return lambda sp: _CountingPolicy(sp.task_id)

    # 1. Clean uninterrupted 4-task run as ground truth.
    clean_dir = tmp_path / "clean"
    clean_executed: list[str] = []
    evaluate_suite(
        [(s, lambda sp=s: _MiniWorld(sp)) for s in specs],
        _policy_factory(clean_executed),
        max_turns=4,
        output_dir=clean_dir,
        max_workers=2,
    )
    assert set(clean_executed) == {"t1", "t2", "t3", "t4"}

    # 2. Simulate preemption after 2 of 4 tasks + truncated trailing JSONL line (no trailing newline).
    resumed_dir = tmp_path / "resumed"
    partial_executed: list[str] = []
    evaluate_suite(
        [(s, lambda sp=s: _MiniWorld(sp)) for s in specs[:2]],
        _policy_factory(partial_executed),
        max_turns=4,
        output_dir=resumed_dir,
        max_workers=2,
    )
    assert set(partial_executed) == {"t1", "t2"}

    # Append a half-written JSON line with no newline to simulate SIGKILL mid-write of t3.
    with (resumed_dir / "episodes.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"spec": {"task_id": "t3"}, "score": {"task_id": "t')

    # 3. Restart on the same checkpoint directory with resume=True.
    restart_executed: list[str] = []
    evaluate_suite(
        [(s, lambda sp=s: _MiniWorld(sp)) for s in specs],
        _policy_factory(restart_executed),
        max_turns=4,
        output_dir=resumed_dir,
        max_workers=2,
        resume=True,
    )

    assert set(restart_executed) == {"t3", "t4"}
    assert (resumed_dir / "episodes.jsonl").read_text(encoding="utf-8") == (clean_dir / "episodes.jsonl").read_text(
        encoding="utf-8"
    )
    assert (resumed_dir / "eval_report.json").read_text(encoding="utf-8") == (
        clean_dir / "eval_report.json"
    ).read_text(encoding="utf-8")


def test_eval_resume_raises_on_mid_file_corruption(tmp_path: Path) -> None:
    specs = [_make_spec("t1"), _make_spec("t2")]
    clean_dir = tmp_path / "clean"

    class _OkPolicy:
        def generate(self, messages: list[dict[str, str]]) -> str:
            return "```python\napis.supervisor.complete_task(status='success')\n```"

    evaluate_suite(
        [(s, lambda sp=s: _MiniWorld(sp)) for s in specs],
        lambda _sp: _OkPolicy(),
        max_turns=4,
        output_dir=clean_dir,
        max_workers=1,
    )
    good_lines = (clean_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "episodes.jsonl").write_text(
        "\n".join([good_lines[0], '{"spec": {"task_id": "bad_mid"', good_lines[1]]) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(json.JSONDecodeError):
        evaluate_suite(
            [(s, lambda sp=s: _MiniWorld(sp)) for s in specs],
            lambda _sp: _OkPolicy(),
            max_turns=4,
            output_dir=corrupt_dir,
            max_workers=1,
            resume=True,
        )


def test_grpo_sort_preemption_resume_and_truncated_tail_matches_clean_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    overlays = [
        _sample_overlay("aw_1", "07b42fd_1", "normal"),
        _sample_overlay("aw_2", "07b42fd_2", "confirmation"),
        _sample_overlay("aw_3", "07b42fd_3", "underspecified"),
        _sample_overlay("aw_4", "07b42fd_4", "infeasible"),
    ]
    overlay_path = save_overlay_jsonl(overlays, tmp_path / "overlays.jsonl")
    verdict_map = {
        ("aw_1", 0): True,
        ("aw_1", 1): True,
        ("aw_1", 2): True,
        ("aw_2", 0): True,
        ("aw_2", 1): False,
        ("aw_2", 2): True,
        ("aw_3", 0): False,
        ("aw_3", 1): True,
        ("aw_3", 2): False,
        ("aw_4", 0): False,
        ("aw_4", 1): False,
        ("aw_4", 2): False,
    }

    def _make_worker(executed: list[tuple[str, int]]):
        def _fake_worker(idx: int, payload: run_eval._EvalWorkerPayload) -> dict[str, Any]:
            tid = payload.spec.task_id
            seed = int(payload.seed or 0)
            executed.append((tid, seed))
            solved = verdict_map[(tid, seed)]
            sc = EpisodeScore.from_dict(_score_dict(tid, i_tgc=solved, category=payload.spec.category))
            return {
                "index": idx,
                "score": sc,
                "rec": {
                    "spec": payload.spec.to_dict(),
                    "score": sc.to_dict(),
                    "transcript": {
                        "messages": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": payload.spec.perturbed_instruction},
                            {"role": "assistant", "content": f"ans_{tid}_{seed}"},
                        ]
                    },
                },
                "budget_exceeded": False,
                "budget_error": None,
                "budget_summary": None,
                "usersim_stage2_gate": None,
            }

        return _fake_worker

    monkeypatch.setattr(run_eval, "_preflight_openai_endpoint", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        sort_grpo_tasks.subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should use flat pool")),
    )

    # 1. Clean uninterrupted 4-task x 3-attempt run.
    clean_executed: list[tuple[str, int]] = []
    monkeypatch.setattr(run_eval, "_run_eval_worker", _make_worker(clean_executed))
    clean_root = tmp_path / "clean_evals"
    clean_kept = tmp_path / "clean_kept.jsonl"
    sort_grpo_tasks.main(
        [
            *("--suite", "appworld_ul", "--tasks", str(overlay_path)),
            *("--output", str(clean_kept), "--eval-root", str(clean_root)),
            *("--policy-base-url", "http://127.0.0.1:8000/v1", "--policy-model", "pol"),
            *("--user-sim-provider", "nebius", "--attempts", "3", "--max-workers", "1"),
            *("--budget-cap-usd", "1", "--data-root", str(tmp_path)),
        ]
    )
    assert len(clean_executed) == 12

    # 2. Simulate preemption mid-sort:
    #    - seed_0 has 3 valid tasks + 1 truncated trailing line (4 total lines!)
    #    - seed_1 has 2 valid tasks
    #    - seed_2 has 0 tasks
    resumed_root = tmp_path / "resumed_evals"
    s0_clean_lines = (
        (clean_root / "seed_0" / "eval_v2_pol" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    )
    s1_clean_lines = (
        (clean_root / "seed_1" / "eval_v2_pol" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    )

    s0_dir = resumed_root / "seed_0" / "eval_v2_pol"
    s0_dir.mkdir(parents=True)
    (s0_dir / "episodes.jsonl").write_text(
        "\n".join(s0_clean_lines[:3]) + '\n{"spec": {"task_id": "aw_4"}, "score": {"trunc',
        encoding="utf-8",
    )
    s1_dir = resumed_root / "seed_1" / "eval_v2_pol"
    s1_dir.mkdir(parents=True)
    (s1_dir / "episodes.jsonl").write_text("\n".join(s1_clean_lines[:2]) + "\n", encoding="utf-8")

    # 3. Restart on the same eval_root (resume enabled by default).
    resumed_executed: list[tuple[str, int]] = []
    monkeypatch.setattr(run_eval, "_run_eval_worker", _make_worker(resumed_executed))
    resumed_kept = tmp_path / "resumed_kept.jsonl"
    sort_grpo_tasks.main(
        [
            *("--suite", "appworld_ul", "--tasks", str(overlay_path)),
            *("--output", str(resumed_kept), "--eval-root", str(resumed_root)),
            *("--policy-base-url", "http://127.0.0.1:8000/v1", "--policy-model", "pol"),
            *("--user-sim-provider", "nebius", "--attempts", "3", "--max-workers", "1"),
            *("--budget-cap-usd", "1", "--data-root", str(tmp_path)),
        ]
    )

    already_done = {("aw_1", 0), ("aw_2", 0), ("aw_3", 0), ("aw_1", 1), ("aw_2", 1)}
    assert set(resumed_executed) == set(verdict_map) - already_done
    assert resumed_kept.read_text(encoding="utf-8") == clean_kept.read_text(encoding="utf-8")
    assert resumed_kept.with_suffix(".rollouts.jsonl").read_text(encoding="utf-8") == clean_kept.with_suffix(
        ".rollouts.jsonl"
    ).read_text(encoding="utf-8")
    assert resumed_kept.with_suffix(".summary.json").read_text(encoding="utf-8") == clean_kept.with_suffix(
        ".summary.json"
    ).read_text(encoding="utf-8")


def test_grpo_sort_no_resume_reruns_all_attempts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    overlays = [_sample_overlay("aw_1", "07b42fd_1", "normal"), _sample_overlay("aw_2", "07b42fd_2", "normal")]
    overlay_path = save_overlay_jsonl(overlays, tmp_path / "overlays.jsonl")

    executed: list[tuple[str, int]] = []

    def _fake_worker(idx: int, payload: run_eval._EvalWorkerPayload) -> dict[str, Any]:
        tid = payload.spec.task_id
        seed = int(payload.seed or 0)
        executed.append((tid, seed))
        sc = EpisodeScore.from_dict(_score_dict(tid, i_tgc=(tid == "aw_1" and seed == 0)))
        return {
            "index": idx,
            "score": sc,
            "rec": {
                "spec": payload.spec.to_dict(),
                "score": sc.to_dict(),
                "transcript": {"messages": [{"role": "user", "content": tid}, {"role": "assistant", "content": "ok"}]},
            },
            "budget_exceeded": False,
            "budget_error": None,
            "budget_summary": None,
            "usersim_stage2_gate": None,
        }

    monkeypatch.setattr(run_eval, "_preflight_openai_endpoint", lambda *_a, **_kw: None)
    monkeypatch.setattr(run_eval, "_run_eval_worker", _fake_worker)

    eval_root = tmp_path / "evals"
    out_kept = tmp_path / "kept.jsonl"
    base_args = [
        *("--suite", "appworld_ul", "--tasks", str(overlay_path)),
        *("--output", str(out_kept), "--eval-root", str(eval_root)),
        *("--policy-base-url", "http://127.0.0.1:8000/v1", "--policy-model", "pol"),
        *("--user-sim-provider", "nebius", "--attempts", "2", "--max-workers", "1"),
        *("--budget-cap-usd", "1", "--data-root", str(tmp_path)),
    ]
    sort_grpo_tasks.main(base_args)
    assert len(executed) == 4

    executed.clear()
    sort_grpo_tasks.main([*base_args, "--no-resume"])
    assert len(executed) == 4
