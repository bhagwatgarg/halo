"""Guards of the single-command dataset builds: the stall watchdog, the resume check and the key check."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from projects.appworld_ul.scripts import build_dataset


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
