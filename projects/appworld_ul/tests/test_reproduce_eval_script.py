"""Behaviour tests for ``scripts/reproduce_eval.sh``: dry-run plans per GPU profile, overrides, fail-loud reruns."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from projects.appworld_ul.hub_repos import EVALS_REPO, EVALS_REVISION, MODEL_REPO, MODEL_REVISION

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
SCRIPT = SCRIPTS / "reproduce_eval.sh"
GPU = {
    "L40S": "NVIDIA L40S:45.0",
    "A100-40": "NVIDIA A100-SXM4-40GB:39.6",
    "A100-80": "NVIDIA A100-SXM4-80GB:79.2",
    "H100": "NVIDIA H100 80GB HBM3:79.6",
    "H200": "NVIDIA H200:140.4",
    "B200": "NVIDIA B200:179.1",
}


def _spec(profile: str, count: int) -> str:
    return ",".join([GPU[profile]] * count)


def _run(
    args: list[str], env: dict[str, str] | None = None, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    base = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ.get("HOME", "/tmp"),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
    }
    return subprocess.run(
        ["bash", str(SCRIPT), *args], capture_output=True, text=True, env={**base, **(env or {})}, cwd=cwd, check=False
    )


def _dry(profile: str, count: int, *extra: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return _run(
        ["--model", "org/model", "--dry-run", "--splits", "dev_ul_45", "--seeds", "0", *extra],
        env={"REPRODUCE_EVAL_GPU_SPEC": _spec(profile, count), **(env or {})},
    )


def _flag(text: str, flag: str) -> str:
    return re.search(re.escape(flag) + r" (\S+)", text).group(1)  # type: ignore[union-attr]


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
def test_script_passes_shellcheck() -> None:
    proc = subprocess.run(["shellcheck", "-S", "warning", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout


def test_bash_syntax_is_valid() -> None:
    assert subprocess.run(["bash", "-n", str(SCRIPT)], check=False).returncode == 0


def test_help_documents_every_mode_and_exits_zero() -> None:
    proc = _run(["--help"])
    assert proc.returncode == 0
    for needle in ("--dry-run", "WORKERS", "EPISODE_TIMEOUT_S", "SCORE INVALID", "--gpu-spec"):
        assert needle in proc.stdout


def test_unknown_argument_and_missing_model_exit_2() -> None:
    assert _run(["--model", "m", "--bogus"]).returncode == 2
    assert _run(["--dry-run"]).returncode == 2


@pytest.mark.parametrize(
    ("profile", "count", "workers", "max_len", "shared"),
    [
        ("A100-40", 4, 12, 131072, False),
        ("H100", 2, 13, 131072, False),
        ("H200", 1, 16, 131072, True),
        ("B200", 8, 16, 131072, False),
    ],
)
def test_dry_run_prints_a_safe_plan_for_each_gpu_profile_and_launches_nothing(
    profile: str, count: int, workers: int, max_len: int, shared: bool
) -> None:
    proc = _dry(profile, count)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "nothing is launched" in out
    assert _flag(out, "--max-workers") == str(workers)
    assert _flag(out, "--max-model-len") == str(max_len)
    assert ("share one GPU" in out) is shared
    assert "vllm serve org/model" in out and "vllm serve Qwen/Qwen3.8-27B-FP8" in out
    assert "--no-decision-gate-turns" in out and "--policy-max-tokens 4096" in out


def test_self_served_submission_model_is_pinned_and_any_other_model_is_not() -> None:
    env = {"REPRODUCE_EVAL_GPU_SPEC": _spec("H200", 1)}
    pinned = _run(["--model", MODEL_REPO, "--dry-run", "--splits", "dev_ul_45", "--seeds", "0"], env=env)
    assert pinned.returncode == 0, pinned.stderr
    assert _flag(pinned.stdout, "--revision") == MODEL_REVISION
    other = _dry("H200", 1)
    assert other.returncode == 0, other.stderr
    assert "--revision" not in other.stdout


def test_dry_run_with_tensor_parallel_policy_and_separate_user_sim_gpu() -> None:
    out = _dry("A100-40", 4).stdout
    assert "policy GPUs=0,1" in out and "--tensor-parallel-size 2" in out and "user-sim GPUs=2" in out


def test_dry_run_on_unusable_hardware_exits_2_with_the_remedy() -> None:
    proc = _dry("L40S", 1)
    assert proc.returncode == 2
    assert "need more GPU memory" in proc.stderr


@pytest.mark.parametrize(("profile", "count"), [("L40S", 2), ("A100-80", 1), ("H100", 1)])
def test_hardware_short_of_the_reported_context_exits_2_instead_of_shrinking_it(profile: str, count: int) -> None:
    proc = _dry(profile, count)
    assert proc.returncode == 2
    assert "POLICY_MAX_MODEL_LEN" in proc.stderr and "--max-model-len 65536" not in proc.stdout


def test_hosted_user_sim_and_an_explicit_shorter_context_make_one_small_gpu_usable() -> None:
    proc = _dry("L40S", 1, "--user-sim-provider", "nebius", env={"POLICY_MAX_MODEL_LEN": "65536"})
    assert proc.returncode == 0, proc.stderr
    assert "vllm serve Qwen" not in proc.stdout and _flag(proc.stdout, "--max-model-len") == "65536"


def test_local_vllm_user_sim_never_thinks_whoever_launched_it() -> None:
    external = _dry("H100", 2, "--user-sim-provider", "local_vllm", "--user-sim-base-url", "http://h:9/v1").stdout
    assert "vllm serve Qwen" not in external and "--no-user-sim-enable-thinking" in external
    assert "--no-user-sim-enable-thinking" in _dry("H100", 2).stdout
    assert "--no-user-sim-enable-thinking" not in _dry("H100", 2, "--user-sim-provider", "nebius").stdout


def test_env_overrides_beat_the_plan_and_the_cli_beats_env() -> None:
    env = {"WORKERS": "6", "EPISODE_TIMEOUT_S": "1234", "POLICY_MAX_MODEL_LEN": "50000", "USER_SIM_MAX_NUM_SEQS": "9"}
    out = _dry("H100", 2, env=env).stdout
    assert _flag(out, "--max-workers") == "6"
    assert _flag(out, "--episode-timeout-s") == "1234"
    assert _flag(out, "--max-model-len") == "50000" or "--max-model-len 50000" in out
    assert "--max-num-seqs 9" in out
    assert _flag(_dry("H100", 2, "--max-workers", "4", env=env).stdout, "--max-workers") == "4"
    assert _flag(_dry("H100", 2, "--episode-timeout-s", "777", env=env).stdout, "--episode-timeout-s") == "777"


def test_invalid_override_exits_2_instead_of_being_ignored() -> None:
    assert _dry("H100", 2, env={"WORKERS": "0"}).returncode == 2


def test_limit_reaches_run_eval_only_when_given() -> None:
    assert _flag(_dry("H200", 1, "--limit", "3").stdout, "--limit") == "3"
    assert "--limit" not in _dry("H200", 1).stdout


def test_manifest_eval_command_runs_the_headline_setup_against_the_judges_server() -> None:
    manifest = yaml.safe_load((REPO / "competition" / "submission.yaml").read_text(encoding="utf-8"))
    for command in (manifest["finetune"]["eval_command"], manifest["run"]["command"]):
        argv = shlex.split(command)
        assert argv[:2] == ["bash", "projects/appworld_ul/scripts/reproduce_eval.sh"]
        proc = subprocess.run(
            ["bash", str(REPO / argv[1]), *argv[2:], "--dry-run"],
            capture_output=True,
            text=True,
            env={"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/tmp")},
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        out = proc.stdout
        assert "vllm serve" not in out  # the judges serve the policy from the launch line
        assert _flag(out, "--policy-base-url") == "http://127.0.0.1:8000/v1"
        assert _flag(out, "--user-sim-provider") == "nebius" and "--user-sim-enable-thinking" not in out
        for flag, value in (
            ("--max-workers", "16"),
            ("--policy-temperature", "0.6"),
            ("--policy-top-p", "0.95"),
            ("--policy-max-tokens", "4096"),
            ("--max-turns", "30"),
            ("--max-consecutive-truncated-no-code", "3"),
        ):
            assert _flag(out, flag) == value, flag
        assert "--policy-keep-think-history" in out and "--no-decision-gate-turns" in out and "--limit" not in out
        overlays = re.findall(r"--overlay-jsonl (\S+)", out)
        assert overlays == [
            f"hf://datasets/{EVALS_REPO}@{EVALS_REVISION}/v3_2_v3_3/{split}.jsonl"
            for split in ("dev_ul_45", "test_ul_60")
            for _seed in range(3)
        ]


@pytest.fixture
def fake_env(tmp_path: Path) -> dict[str, str]:
    """A prebuilt 'venv' and data root so the script skips bootstrap; run_eval is replaced by a scripted fake."""
    venv_bin = tmp_path / "env" / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(sys.executable)
    (tmp_path / "env" / "appworld_data" / "data" / "tasks").mkdir(parents=True)
    fake = tmp_path / "fake_run_eval.py"
    fake.write_text(
        """
import argparse, json, os, sys
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--output-dir"); p.add_argument("--max-workers"); p.add_argument("--episode-timeout-s")
args, _ = p.parse_known_args()
out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
(out / "calls.log").open("a").write(f"workers={args.max_workers} timeout={args.episode_timeout_s}\\n")
mode = os.environ["FAKE_MODE"]
calls = len((out / "calls.log").read_text().splitlines())
ep = out / "episodes.jsonl"
have = [json.loads(l) for l in ep.read_text().splitlines()] if ep.exists() else []
done = {r["spec"]["task_id"] for r in have}
def rec(tid, timeout=False, error=None):
    r = {"spec": {"task_id": tid}, "score": {"task_id": tid}, "transcript": None if error else {"episode_timeout": timeout}}
    if error: r["error"] = error
    return r
bad = (mode == "always_timeout") or (mode == "timeout_once" and calls == 1)
new = [rec(t, timeout=(bad and t == "t2"), error=("user_sim HTTP 500" if mode == "sim_error" and t == "t2" else None)) for t in ("t1", "t2", "t3") if t not in done]
with ep.open("a") as fh:
    for r in new: fh.write(json.dumps(r) + "\\n")
(out / "eval_report.json").write_text(json.dumps({"metrics": {"num_episodes": 3, "i_tgc": 0.5, "tgc": 0.5}}))
sys.exit(1 if mode == "crash_once" and calls == 1 else 0)
""",
        encoding="utf-8",
    )
    return {
        "APPWORLD_VENV": str(tmp_path / "env" / "venv"),
        "APPWORLD_DATA_ROOT": str(tmp_path / "env" / "appworld_data"),
        "APPWORLD_REPRO_ENV_ROOT": str(tmp_path / "env"),
        "REPRODUCE_EVAL_RUN_EVAL_SCRIPT": str(fake),
        "REPRODUCE_EVAL_SKIP_PREFLIGHT_NETWORK": "1",
        "REPRODUCE_EVAL_TOOL_PYTHON": sys.executable,
        "NEBIUS_API_KEY": "test-key",
    }


def _real(tmp_path: Path, env: dict[str, str], mode: str, *extra: str) -> subprocess.CompletedProcess[str]:
    out = tmp_path / "out"
    return _run(
        [
            "--model",
            "org/model",
            "--vllm-url",
            "http://127.0.0.1:1/v1",
            "--user-sim-provider",
            "nebius",
            "--splits",
            "dev",
            "--seeds",
            "0",
            "--output-dir",
            str(out),
            *extra,
        ],
        env={**env, "FAKE_MODE": mode},
    )


def test_clean_run_is_valid_exits_zero_and_runs_each_split_once(fake_env: dict[str, str], tmp_path: Path) -> None:
    proc = _real(tmp_path, fake_env, "clean")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SCORE VALID" in proc.stdout and "INVALID" not in proc.stdout
    assert len((tmp_path / "out" / "dev_seed0" / "calls.log").read_text().splitlines()) == 1


def test_nebius_user_sim_without_a_key_exits_2_before_any_eval(fake_env: dict[str, str], tmp_path: Path) -> None:
    env = {k: v for k, v in fake_env.items() if k != "NEBIUS_API_KEY"}
    proc = _real(tmp_path, env, "clean")
    assert proc.returncode == 2
    assert "NEBIUS_API_KEY" in proc.stderr and not (tmp_path / "out").exists()


def test_timed_out_episode_is_rerun_once_with_fewer_workers_and_a_longer_timeout(
    fake_env: dict[str, str], tmp_path: Path
) -> None:
    proc = _real(tmp_path, fake_env, "timeout_once", "--max-workers", "6", "--episode-timeout-s", "700")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (tmp_path / "out" / "dev_seed0" / "calls.log").read_text().splitlines() == [
        "workers=6 timeout=700",
        "workers=3 timeout=1400",
    ]
    assert "SCORE VALID" in proc.stdout


@pytest.mark.parametrize("mode", ["always_timeout", "sim_error"])
def test_persistent_infra_failures_exit_3_and_never_print_a_clean_score(
    fake_env: dict[str, str], tmp_path: Path, mode: str
) -> None:
    proc = _real(tmp_path, fake_env, mode)
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert "SCORE INVALID" in proc.stdout and "SCORE VALID" not in proc.stdout
    assert len((tmp_path / "out" / "dev_seed0" / "calls.log").read_text().splitlines()) == 2  # one rerun, no more
    assert json.loads((tmp_path / "out" / "summary_3seed.json").read_text())["valid"] is False


def test_run_eval_crash_after_partial_output_is_repaired_by_the_rerun(
    fake_env: dict[str, str], tmp_path: Path
) -> None:
    proc = _real(tmp_path, fake_env, "crash_once")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "run_eval exited with status 1" in proc.stderr


def test_reinvocation_reruns_failures_left_by_an_earlier_invalid_run(fake_env: dict[str, str], tmp_path: Path) -> None:
    assert _real(tmp_path, fake_env, "always_timeout").returncode == 3
    again = _real(tmp_path, fake_env, "clean")
    assert again.returncode == 0, again.stdout + again.stderr
    assert "SCORE VALID" in again.stdout


def test_preflight_rejects_a_busy_port_before_launching_anything(fake_env: dict[str, str], tmp_path: Path) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.listen(1)
        proc = _run(
            [
                "--model",
                "org/model",
                "--user-sim-provider",
                "nebius",
                "--vllm-port",
                str(port),
                "--output-dir",
                str(tmp_path / "o"),
            ],
            env={
                **fake_env,
                "REPRODUCE_EVAL_GPU_SPEC": _spec("H100", 1),
                "POLICY_WEIGHT_GIB": "26.2",
                "FAKE_MODE": "clean",
            },
        )
    assert proc.returncode == 2
    assert f"port {port} is not free" in proc.stderr
