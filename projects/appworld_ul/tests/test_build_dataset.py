"""Guards of the single-command dataset builds: the stall watchdog, the resume check and the key check."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from projects.appworld_ul.scripts import build_dataset
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite


def test_a_stage_that_stops_writing_is_stopped(tmp_path: Path) -> None:
    t0 = time.monotonic()
    with pytest.raises(build_dataset.StageStopped, match="no new output"):
        build_dataset._run_stage(
            "silent",
            [sys.executable, "-c", "import time; time.sleep(60)"],
            watch=tmp_path,
            log=tmp_path / "silent.log",
            stall_s=1.0,
            timeout_s=60.0,
        )
    assert time.monotonic() - t0 < 10


def test_a_stage_past_its_time_limit_is_stopped(tmp_path: Path) -> None:
    chatty = "import time\nfor i in range(600):\n    print(i, flush=True)\n    time.sleep(0.1)"
    with pytest.raises(build_dataset.StageStopped, match="ran past"):
        build_dataset._run_stage(
            "chatty",
            [sys.executable, "-c", chatty],
            watch=tmp_path,
            log=tmp_path / "chatty.log",
            stall_s=4.0,
            timeout_s=2.0,
        )


def test_resume_refuses_a_build_from_another_generator(tmp_path: Path) -> None:
    prov = {"mode": "sft", "generator_hash": "a", "num_worlds": 2, "seed": 1, "tasks_per_world": 10}
    build_dataset._record_provenance(tmp_path, prov)
    build_dataset._record_provenance(tmp_path, {**prov, "max_cost_usd": 9.0})
    with pytest.raises(SystemExit, match="generator_hash"):
        build_dataset._record_provenance(tmp_path, {**prov, "generator_hash": "b"})
    assert json.loads((tmp_path / "provenance.json").read_text())["generator_hash"] == "a"


def test_a_missing_gate_key_stops_the_build_before_any_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("OPENROUTER_API_KEY", "NEBIUS_API_KEY", "HALO_SECRETS_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NEBIUS_API_KEY", "k")
    monkeypatch.setattr(build_dataset, "_run_stage", lambda *a, **k: pytest.fail("a stage ran"))
    with pytest.raises(SystemExit, match="OpenRouter key"):
        build_dataset.main(
            [
                "sft",
                "--out",
                str(tmp_path / "out"),
                "--num-worlds",
                "1",
                "--seed",
                "1",
                "--max-cost-usd",
                "0.1",
                "--secrets-dir",
                str(tmp_path / "no_secrets"),
            ]
        )


def test_the_build_script_imports_in_a_fresh_interpreter() -> None:
    repo_root = Path(build_dataset.__file__).resolve().parents[3]
    run = subprocess.run(
        [sys.executable, "-c", "import projects.appworld_ul.scripts.build_dataset"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr


def test_the_rollout_gets_only_what_generation_left(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    cmds: dict[str, list[str]] = {}

    def _fake_stage(name: str, cmd: list[str], **_: object) -> float:
        cmds[name] = cmd
        if name == "generate":
            (out / "gen").mkdir(parents=True, exist_ok=True)
            ledger = {"cumulative": {"estimated_cost_usd": 0.064}}
            (out / "gen/budget_ledger.json").write_text(json.dumps(ledger))
        return 1.0

    monkeypatch.setattr(
        build_dataset,
        "_provenance",
        lambda args: {
            "mode": args.mode,
            "git_commit": "c",
            "generator_hash": "h",
            "models": {},
            "uncommitted_changes": False,
        },
    )
    monkeypatch.setattr(build_dataset, "_run_stage", _fake_stage)
    build_dataset.main(
        [
            "sft",
            "--out",
            str(out),
            "--num-worlds",
            "1",
            "--seed",
            "1",
            "--max-cost-usd",
            "0.10",
            "--exclude-worlds-from",
        ]
    )
    gen_cap = cmds["generate"][cmds["generate"].index("--max-cost-usd") + 1]
    ro_cap = cmds["rollout"][cmds["rollout"].index("--max-cost-usd") + 1]
    assert (float(gen_cap), float(ro_cap)) == (0.06, pytest.approx(0.036))


def test_an_interrupted_driver_stops_its_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pid_file = tmp_path / "pid"
    child = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    real_sleep = time.sleep

    def _interrupt(seconds: float) -> None:
        real_sleep(0.5)
        raise KeyboardInterrupt

    monkeypatch.setattr(build_dataset.time, "sleep", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        build_dataset._run_stage(
            "child",
            [sys.executable, "-c", child],
            watch=tmp_path,
            log=tmp_path / "c.log",
            stall_s=60.0,
            timeout_s=60.0,
        )
    pid = int(pid_file.read_text())
    real_sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_a_rerun_takes_the_source_tasks_today_s_generator_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = compile_reference_suite(seed=42, split="train_synth")[0]
    bundled = task.model_copy(
        update={
            "task_id": "bundled",
            "verifier": task.verifier.model_copy(update={"expected_answer": {"status": "open", "total": 3}}),
        }
    )
    source = tmp_path / "source"
    (source / "gen").mkdir(parents=True)
    lines = [json.dumps({"task_id": t.task_id, "spec_json": t.model_dump_json()}) + "\n" for t in (task, bundled)]
    (source / "gen/train.jsonl").write_text("".join(lines))
    out, stages = tmp_path / "out", {}

    def _fake_stage(name: str, cmd: list[str], **_: object) -> float:
        stages[name] = cmd
        return 1.0

    monkeypatch.setattr(
        build_dataset,
        "_provenance",
        lambda args: {"git_commit": "c", "generator_hash": "h", "models": {}, "uncommitted_changes": False}
        | {"from_tasks": build_dataset._from_tasks_record(args)},
    )
    monkeypatch.setattr(build_dataset, "_run_stage", _fake_stage)
    argv = ["sft", "--out", str(out), "--num-worlds", "1", "--seed", "1", "--max-cost-usd", "0.10"]
    build_dataset.main([*argv, "--from-tasks", str(source), "--exclude-worlds-from"])
    assert "generate" not in stages
    assert (out / "gen/train.jsonl").read_text() == lines[0]
    assert float(stages["rollout"][stages["rollout"].index("--max-cost-usd") + 1]) == pytest.approx(0.10)
    with pytest.raises(SystemExit, match="no teacher"):
        build_dataset.main(["grpo", *argv[1:], "--from-tasks", str(source)])


def test_a_rerun_sample_keeps_each_category_s_share() -> None:
    lines = [
        json.dumps({"task_id": f"{c}{i}", "category": c}).encode() + b"\n"
        for c, k in (("a", 60), ("b", 30), ("c", 10))
        for i in range(k)
    ]
    picked = build_dataset.stratified_sample(lines, 15, seed=3)
    cats = [json.loads(line)["category"] for line in picked]
    # Quotas 9, 4.5 and 1.5: the one row left over goes to the first of the tied remainders.
    assert (cats.count("a"), cats.count("b"), cats.count("c")) == (9, 5, 1)
    assert picked == build_dataset.stratified_sample(lines, 15, seed=3) and picked == sorted(picked, key=lines.index)
    assert picked != build_dataset.stratified_sample(lines, 15, seed=4)
