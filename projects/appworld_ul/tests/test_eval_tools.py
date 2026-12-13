"""The seed-sweep summary, the GRPO task filter that reads it, and the Modal GPU stage guard."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from projects.appworld_ul.appworld_ul.perturbations import RealAppWorldOverlay, save_overlay_jsonl
from projects.appworld_ul.appworld_ul.runtime import AppWorldCodeBackend
from projects.appworld_ul.compiler.secrets import SecretNotFoundError
from projects.appworld_ul.metrics.scoring import EpisodeScore
from projects.appworld_ul.scripts import (
    _cli_common,
    build_offline_grpo_rows,
    gpu_guard,
    run_eval,
    sort_grpo_tasks,
    summarize_pass4,
)
from projects.appworld_ul.scripts import modal_cpu_eval as mce
from projects.appworld_ul.scripts._cli_common import (
    APPWORLD_WORKER_RSS_MB,
    COMPILED_WORKER_RSS_MB,
    cap_worker_concurrency,
    safe_max_workers,
)
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec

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
    assert "--policy-keep-think-history" in calls[0]


def test_worker_cap_respects_host_ram_budget(capsys: pytest.CaptureFixture[str]) -> None:
    ram_16g = 16 * 1024**3
    ram_256g = 256 * 1024**3
    assert safe_max_workers(worker_rss_mb=APPWORLD_WORKER_RSS_MB, total_ram_bytes=ram_16g) == 3
    assert safe_max_workers(worker_rss_mb=COMPILED_WORKER_RSS_MB, total_ram_bytes=ram_16g) == 9
    assert cap_worker_concurrency(45, worker_rss_mb=APPWORLD_WORKER_RSS_MB, total_ram_bytes=ram_16g) == 3
    assert "[worker-cap]" in capsys.readouterr().err
    assert cap_worker_concurrency(45, worker_rss_mb=APPWORLD_WORKER_RSS_MB, total_ram_bytes=ram_256g) == 45
    assert capsys.readouterr().err == ""


def test_grpo_filter_caps_unsafe_max_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _graded_episodes(tmp_path / "evals", "pol", {t: v[:3] for t, v in _SOLVES.items()})
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps({"task_id": t, "category": "normal"}) + "\n" for t in _SOLVES))
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], check: bool) -> None:
        calls.append(cmd)
        _graded_episodes(tmp_path / "late", "pol", {t: [v[3]] for t, v in _SOLVES.items()})
        (tmp_path / "evals/seed_3").mkdir()
        (tmp_path / "late/seed_0/eval_v2_pol").rename(tmp_path / "evals/seed_3/eval_v2_pol")

    monkeypatch.setattr(_cli_common, "host_total_ram_bytes", lambda: 16 * 1024**3)
    monkeypatch.setattr(sort_grpo_tasks.subprocess, "run", _fake_run)
    sort_grpo_tasks.main(
        [
            *("--tasks", str(tasks), "--output", str(tmp_path / "kept.jsonl"), "--eval-root", str(tmp_path / "evals")),
            *("--policy-base-url", "http://u", "--policy-model", "pol", "--user-sim-provider", "nebius"),
            *("--max-workers", "45", "--budget-cap-usd", "1"),
        ]
    )
    assert calls[0][calls[0].index("--max-workers") + 1] == "9"


def test_appworld_close_clears_shell_namespace_and_is_idempotent(tmp_path: Path) -> None:
    closed: list[bool] = []
    ns = {"apis": object(), "scratch": [1, 2, 3]}
    fake_world = SimpleNamespace(shell=SimpleNamespace(user_ns=ns), close=lambda: closed.append(True))
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()

    backend = AppWorldCodeBackend.__new__(AppWorldCodeBackend)
    backend._world = fake_world
    backend._cleanup_experiment_dir = True
    backend._exp_dir = exp_dir

    backend.close()
    backend.close()
    assert closed == [True]
    assert ns == {}
    assert not exp_dir.exists()


def test_eval_worker_builds_policy_before_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    opened = False

    def _fail_policy(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("policy boom")

    def _track_world(*_args: object, **_kwargs: object) -> object:
        nonlocal opened
        opened = True
        raise AssertionError("world should not open before policy succeeds")

    monkeypatch.setattr(run_eval, "OpenAICompatiblePolicyBackend", _fail_policy)
    monkeypatch.setattr(run_eval, "AppWorldCodeBackend", _track_world)

    spec = PerturbedTaskSpec(
        task_id="t1",
        base_task_id="b1",
        scenario_id="s1",
        split="dev",
        category="normal",
        sub_categories=(),
        original_instruction="orig",
        perturbed_instruction="orig",
    )
    payload = run_eval._EvalWorkerPayload(
        index=0,
        suite="appworld",
        spec=spec,
        compiled_task_json=None,
        data_root=str(tmp_path),
        experiment_name="exp",
        max_turns=1,
        output_dir=str(tmp_path),
        policy_provider="local_vllm",
        policy_base_url="http://localhost:8000/v1",
        policy_model="base",
        policy_keyless=True,
        policy_enable_thinking=None,
        user_provider=None,
        user_base_url=None,
        user_model=None,
        user_keyless=True,
        user_enable_thinking=None,
        decision_gate_turns=False,
        provider_config=None,
        secrets_dir=None,
        budget_cap_usd=None,
    )
    with pytest.raises(RuntimeError, match="policy boom"):
        run_eval._run_eval_worker(0, payload)
    assert opened is False


def _worker_payload(tmp_path: Path, **overrides: object) -> run_eval._EvalWorkerPayload:
    spec = PerturbedTaskSpec(
        task_id="t1",
        base_task_id="b1",
        scenario_id="s1",
        split="dev",
        category="normal",
        sub_categories=(),
        original_instruction="orig",
        perturbed_instruction="orig",
    )
    fields: dict[str, object] = {
        "index": 0,
        "suite": "appworld",
        "spec": spec,
        "compiled_task_json": None,
        "data_root": str(tmp_path),
        "experiment_name": "exp",
        "max_turns": 1,
        "output_dir": str(tmp_path),
        "policy_provider": "local_vllm",
        "policy_base_url": "http://localhost:8000/v1",
        "policy_model": "base",
        "policy_keyless": True,
        "policy_enable_thinking": None,
        "user_provider": None,
        "user_base_url": None,
        "user_model": None,
        "user_keyless": True,
        "user_enable_thinking": None,
        "decision_gate_turns": False,
        "provider_config": None,
        "secrets_dir": None,
        "budget_cap_usd": None,
        "episode_timeout_s": 600.0,
    }
    return run_eval._EvalWorkerPayload(**{**fields, **overrides})


@pytest.mark.parametrize(("episode_timeout_s", "expected"), [(900.0, 900.0), (0.0, None)])
def test_eval_worker_gives_the_policy_request_the_episode_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, episode_timeout_s: float, expected: float | None
) -> None:
    seen: dict[str, object] = {}

    def _capture_policy(*_args: object, **kwargs: object) -> object:
        seen.update(kwargs)
        raise RuntimeError("captured")

    monkeypatch.setattr(run_eval, "OpenAICompatiblePolicyBackend", _capture_policy)
    with pytest.raises(RuntimeError, match="captured"):
        run_eval._run_eval_worker(0, _worker_payload(tmp_path, episode_timeout_s=episode_timeout_s))
    assert seen["timeout"] == expected


@pytest.fixture
def nebius_and_jarvislabs_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    # With both keys present the configured nebius -> jarvislabs fallback could activate, so only the eval's own
    # choice keeps it off.
    monkeypatch.setenv("NEBIUS_API_KEY", "test-nebius")
    monkeypatch.setenv("JARVISLABS_API_KEY", "test-jarvis")


@pytest.mark.usefixtures("nebius_and_jarvislabs_keys")
def test_eval_user_sim_has_no_provider_fallback_in_the_sequential_path() -> None:
    args = run_eval.parse_args(
        ["--policy-base-url", "http://localhost:8000/v1", "--policy-model", "m", "--user-sim-provider", "nebius"]
    )
    _, user_cfg, budget = run_eval._resolve_live_endpoints(args)
    backend = run_eval._build_user_backend(args, user_cfg, budget)
    assert backend._client.provider == "nebius"
    assert backend._client._activate_fallback(reason="HTTP 503") is False
    assert backend._client.provider == "nebius"


@pytest.mark.usefixtures("nebius_and_jarvislabs_keys")
def test_eval_user_sim_has_no_provider_fallback_in_the_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[object] = []
    real_backend = run_eval.OpenAICompatibleUserBackend

    def _record(*args: object, **kwargs: object) -> object:
        built.append(real_backend(*args, **kwargs))
        return built[-1]

    def _stop(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("stop")

    monkeypatch.setattr(run_eval, "OpenAICompatibleUserBackend", _record)
    monkeypatch.setattr(run_eval, "OpenAICompatiblePolicyBackend", _stop)
    payload = _worker_payload(tmp_path, user_provider="nebius", user_keyless=False)
    with pytest.raises(RuntimeError, match="stop"):
        run_eval._run_eval_worker(0, payload)
    (backend,) = built
    assert backend._client.provider == "nebius"
    assert backend._client._activate_fallback(reason="HTTP 503") is False


def test_sequential_policy_client_request_timeout_is_the_episode_timeout() -> None:
    args = run_eval.parse_args(
        ["--policy-base-url", "http://localhost:8000/v1", "--policy-model", "m", "--episode-timeout-s", "900"]
    )
    policy_cfg, _, budget = run_eval._resolve_live_endpoints(args)
    assert policy_cfg is not None
    client = run_eval._build_policy_client(args, policy_cfg, budget)
    assert client._client.timeout_s == 900.0


def test_sweep_and_judge_scripts_use_ram_capped_default_workers() -> None:
    repo = Path(__file__).resolve().parents[3]
    for name in ("run_modal_eval_sweep.sh", "eval_judge.sh"):
        text = (repo / "projects/appworld_ul/scripts" / name).read_text(encoding="utf-8")
        assert 'MAX_WORKERS="45"' not in text, name
        assert "safe_max_workers" in text, name


def test_cgroup_memory_limit_parsing_handles_finite_max_and_missing(tmp_path: Path) -> None:
    v2 = tmp_path / "memory.max"
    v1 = tmp_path / "memory.limit_in_bytes"
    missing = tmp_path / "nonexistent"

    assert _cli_common.cgroup_memory_limit_bytes((missing,)) is None

    v2.write_text("34359738368\n", encoding="utf-8")
    assert _cli_common.cgroup_memory_limit_bytes((v2, v1)) == 32 * 1024**3

    v2.write_text("max\n", encoding="utf-8")
    assert _cli_common.cgroup_memory_limit_bytes((v2, missing)) is None

    v1.write_text("17179869184\n", encoding="utf-8")
    assert _cli_common.cgroup_memory_limit_bytes((v2, v1)) == 16 * 1024**3


def test_host_total_ram_bytes_prefers_smaller_cgroup_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _cli_common.os, "sysconf", lambda name: 4096 if name == "SC_PAGE_SIZE" else 64 * 1024**3 // 4096
    )
    monkeypatch.setattr(_cli_common, "cgroup_memory_limit_bytes", lambda: 32 * 1024**3)
    assert _cli_common.host_total_ram_bytes() == 32 * 1024**3

    monkeypatch.setattr(_cli_common, "cgroup_memory_limit_bytes", lambda: 128 * 1024**3)
    assert _cli_common.host_total_ram_bytes() == 64 * 1024**3

    monkeypatch.setattr(_cli_common, "cgroup_memory_limit_bytes", lambda: None)
    assert _cli_common.host_total_ram_bytes() == 64 * 1024**3


def test_dedicated_container_ram_budget_fraction_and_worker_caps(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("APPWORLD_RAM_BUDGET_FRACTION", raising=False)
    assert _cli_common.ram_budget_fraction() == pytest.approx(0.15)
    assert safe_max_workers(worker_rss_mb=APPWORLD_WORKER_RSS_MB, total_ram_bytes=16 * 1024**3) == 3

    monkeypatch.setenv("APPWORLD_RAM_BUDGET_FRACTION", "0.55")
    assert _cli_common.ram_budget_fraction() == pytest.approx(0.55)
    ram_32g = 32 * 1024**3
    assert cap_worker_concurrency(16, worker_rss_mb=APPWORLD_WORKER_RSS_MB, total_ram_bytes=ram_32g) == 16
    assert cap_worker_concurrency(24, worker_rss_mb=COMPILED_WORKER_RSS_MB, total_ram_bytes=ram_32g) == 24
    assert capsys.readouterr().err == ""

    assert cap_worker_concurrency(100, worker_rss_mb=APPWORLD_WORKER_RSS_MB, total_ram_bytes=ram_32g) == 25
    assert "[worker-cap]" in capsys.readouterr().err
    assert cap_worker_concurrency(100, worker_rss_mb=COMPILED_WORKER_RSS_MB, total_ram_bytes=ram_32g) == 72
    assert "[worker-cap]" in capsys.readouterr().err

    for bad in ("0.05", "0.01", "0.71", "nan", "inf", "abc"):
        monkeypatch.setenv("APPWORLD_RAM_BUDGET_FRACTION", bad)
        with pytest.raises(ValueError):
            _cli_common.ram_budget_fraction()


def test_grpo_sort_passes_explicit_policy_max_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
            *("--policy-max-tokens", "3072", "--budget-cap-usd", "1"),
        ]
    )
    assert calls[0][calls[0].index("--policy-max-tokens") + 1] == "3072"


def test_modal_cpu_eval_prepare_work_dir_symlinks_baked_data(tmp_path: Path) -> None:
    baked = tmp_path / "baked"
    (baked / "data").mkdir(parents=True)
    (baked / "data" / "sentinel.txt").write_text("ok", encoding="utf-8")
    work = tmp_path / "work"

    out = mce.prepare_local_appworld_work_dir(baked_root=baked, work_root=work)
    assert out == work
    assert (work / "data").is_symlink()
    assert (work / "data").resolve() == (baked / "data").resolve()
    assert (work / "experiments").is_dir()
    # Idempotent on repeated calls.
    assert mce.prepare_local_appworld_work_dir(baked_root=baked, work_root=work) == work

    with pytest.raises(FileNotFoundError):
        mce.prepare_local_appworld_work_dir(baked_root=tmp_path / "missing", work_root=work)


def test_modal_cpu_eval_input_and_volume_path_helpers(tmp_path: Path) -> None:
    assert mce.volume_relative_path("/mnt/halo/evals/run1/eval_report.json") == "/evals/run1/eval_report.json"
    with pytest.raises(ValueError, match="/mnt/halo"):
        mce.volume_relative_path("/tmp/not_volume.json")

    remote, local = mce.resolve_input_jsonl_target("/mnt/halo/datasets/dev.jsonl", volume_staging_dir="/evals/in")
    assert remote == "/mnt/halo/datasets/dev.jsonl" and local is None

    remote, local = mce.resolve_input_jsonl_target("hf://datasets/org/repo/dev.jsonl", volume_staging_dir="/evals/in")
    assert remote == "hf://datasets/org/repo/dev.jsonl" and local is None

    src = tmp_path / "dev_ul_45.jsonl"
    src.write_text("{}\n", encoding="utf-8")
    remote, local = mce.resolve_input_jsonl_target(str(src), volume_staging_dir="/evals/in/r1")
    assert remote == "/mnt/halo/evals/in/r1/dev_ul_45.jsonl" and local == src.resolve()

    with pytest.raises(FileNotFoundError):
        mce.resolve_input_jsonl_target(str(tmp_path / "missing.jsonl"), volume_staging_dir="/evals/in")


def test_modal_cpu_eval_collect_provider_secrets_resolves_only_needed_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("NEBIUS_API_KEY", "JARVISLABS_API_KEY", "OPENROUTER_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "nebius.key").write_text("neb-test-key\n", encoding="utf-8")
    (secrets_dir / "openrouter.key").write_text("or-test-key\n", encoding="utf-8")
    (secrets_dir / "mistral.key").write_text("unused-mistral-key\n", encoding="utf-8")

    collected = mce.collect_provider_secrets("nebius", secrets_dir=secrets_dir)
    assert collected == {"NEBIUS_API_KEY": "neb-test-key", "OPENROUTER_API_KEY": "or-test-key"}

    empty_dir = tmp_path / "empty_secrets"
    empty_dir.mkdir()
    with pytest.raises(SecretNotFoundError):
        mce.collect_provider_secrets("nebius", secrets_dir=empty_dir)


def test_modal_cpu_eval_command_builders() -> None:
    eval_cmd = mce.build_eval_command(
        base_url="https://vllm.modal.run/v1",
        model="armA_ep2",
        overlay_jsonl="/mnt/halo/evals/in/dev_ul_45.jsonl",
        remote_output_dir="/mnt/halo/evals/r1",
        workers=16,
        policy_max_tokens=4096,
        seed=7,
        limit=5,
        resume=True,
    )
    assert eval_cmd[1].endswith("projects/appworld_ul/scripts/run_eval.py")
    assert eval_cmd[eval_cmd.index("--policy-base-url") + 1] == "https://vllm.modal.run/v1"
    assert eval_cmd[eval_cmd.index("--policy-model") + 1] == "armA_ep2"
    assert eval_cmd[eval_cmd.index("--max-workers") + 1] == "16"
    assert eval_cmd[eval_cmd.index("--policy-max-tokens") + 1] == "4096"
    assert eval_cmd[eval_cmd.index("--data-root") + 1] == mce.LOCAL_APPWORLD_WORK_ROOT
    assert eval_cmd[eval_cmd.index("--limit") + 1] == "5"
    assert "--policy-keep-think-history" in eval_cmd and "--resume" in eval_cmd

    sort_cmd = mce.build_grpo_sort_command(
        base_url="https://vllm.modal.run/v1",
        model="armA_ep2",
        tasks_path="/mnt/halo/datasets/appworld_ul/grpo_tasks/tasks.jsonl",
        remote_output_dir="/mnt/halo/grpo_sort/s1",
        workers=24,
        policy_max_tokens=4096,
        num_rollouts=8,
    )
    assert sort_cmd[1].endswith("projects/appworld_ul/scripts/sort_grpo_tasks.py")
    assert sort_cmd[sort_cmd.index("--max-workers") + 1] == "24"
    assert sort_cmd[sort_cmd.index("--attempts") + 1] == "8"
    assert sort_cmd[sort_cmd.index("--policy-max-tokens") + 1] == "4096"
    assert sort_cmd[sort_cmd.index("--output") + 1] == "/mnt/halo/grpo_sort/s1/kept_tasks.jsonl"
    assert sort_cmd[sort_cmd.index("--data-root") + 1] == mce.LOCAL_APPWORLD_WORK_ROOT
    assert "--policy-keep-think-history" in sort_cmd


def test_modal_cpu_eval_image_spec_derives_from_project_files() -> None:
    pkgs, cmds = mce.load_appworld_image_spec()
    assert any(p.startswith("appworld @ git+") for p in pkgs)
    assert "sqlmodel==0.0.44" in pkgs and "fastapi==0.136.3" in pkgs and "huggingface_hub" in pkgs
    assert "fastapi<0.165" not in pkgs
    assert not any(p.startswith(("pytest", "ruff", "transformers", "datasets")) for p in pkgs)
    assert len(cmds) == 3 and cmds[1] == "appworld install"
    assert mce.BAKED_APPWORLD_DATA_ROOT in cmds[2]


def test_modal_cpu_eval_app_name_override_and_default(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib  # noqa: PLC0415

    try:
        with monkeypatch.context() as mp:
            mp.delenv("APPWORLD_CPU_APP_NAME", raising=False)
            assert importlib.reload(mce).APP_NAME == "halo-appworld-ul-cpu-driver"

            mp.setenv("APPWORLD_CPU_APP_NAME", "")
            assert importlib.reload(mce).APP_NAME == "halo-appworld-ul-cpu-driver"

            mp.setenv("APPWORLD_CPU_APP_NAME", "halo-appworld-ul-cpu-shard-0")
            assert importlib.reload(mce).APP_NAME == "halo-appworld-ul-cpu-shard-0"
    finally:
        importlib.reload(mce)


def test_modal_cpu_eval_commits_volume_on_success_and_error(tmp_path: Path) -> None:
    commits: list[str] = []

    mce._run_and_commit([sys.executable, "-c", "pass"], commit_fn=lambda: commits.append("ok"), cwd=tmp_path)
    assert commits == ["ok"]

    with pytest.raises(mce.subprocess.CalledProcessError):
        mce._run_and_commit(
            [sys.executable, "-c", "import sys; sys.exit(2)"],
            commit_fn=lambda: commits.append("err"),
            cwd=tmp_path,
        )
    assert commits == ["ok", "err"]

    src = (Path(__file__).resolve().parents[1] / "scripts" / "modal_cpu_eval.py").read_text(encoding="utf-8")
    assert src.count("_run_and_commit(cmd, commit_fn=volume.commit, watch_dir=out_dir)") == 2


def test_modal_cpu_eval_grpo_sort_sharded_flags_and_budget() -> None:
    shard_path = "/mnt/halo/datasets/appworld_ul/grpo_tasks/shards_3/shard_0.jsonl"
    remote, local = mce.resolve_input_jsonl_target(shard_path, volume_staging_dir="/grpo_sort/s0/inputs")
    assert remote == shard_path and local is None

    cmd = mce.build_grpo_sort_command(
        base_url="https://shard0.modal.run/v1",
        model="sft_v3_1_instruct_a",
        tasks_path=remote,
        remote_output_dir="/mnt/halo/grpo_sort/s0",
        workers=24,
        policy_max_tokens=4096,
        policy_keep_think_history=True,
        num_rollouts=8,
        budget_cap_usd=3.0,
    )
    assert cmd[cmd.index("--tasks") + 1] == shard_path
    assert cmd[cmd.index("--budget-cap-usd") + 1] == "3.0"
    assert cmd[cmd.index("--policy-max-tokens") + 1] == "4096"
    assert cmd[cmd.index("--attempts") + 1] == "8"
    assert "--policy-keep-think-history" in cmd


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


def _episode_score_dict(task_id: str, *, i_tgc: bool, category: str = "normal") -> dict:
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


def test_grpo_sort_appworld_ul_score_conversion_and_mixed_offline_grpo_staging(tmp_path: Path) -> None:
    overlays = [
        _sample_overlay("aw_always", "07b42fd_1", "normal"),
        _sample_overlay("aw_mixed", "07b42fd_2", "underspecified"),
        _sample_overlay("aw_never", "07b42fd_3", "infeasible"),
    ]
    overlay_path = save_overlay_jsonl(overlays, tmp_path / "overlays.jsonl")

    verdicts = {
        "aw_always": [True, True, True, True],
        "aw_mixed": [True, False, None, True],  # None -> errored attempt
        "aw_never": [False, False, False, False],
    }
    cats = {ov.task_id: ov.category for ov in overlays}
    for seed in range(4):
        out = tmp_path / "evals" / f"seed_{seed}" / "eval_v2_pol"
        out.mkdir(parents=True)
        recs = []
        for tid, seq in verdicts.items():
            v = seq[seed]
            if v is None:
                recs.append(
                    {
                        "spec": {"task_id": tid},
                        "score": _episode_score_dict(tid, i_tgc=False, category=cats[tid]),
                        "transcript": None,
                        "error": "timeout",
                    }
                )
            else:
                recs.append(
                    {
                        "spec": {"task_id": tid},
                        "score": _episode_score_dict(tid, i_tgc=v, category=cats[tid]),
                        "transcript": {
                            "messages": [
                                {"role": "system", "content": "sys"},
                                {"role": "user", "content": f"do {tid}"},
                                {"role": "assistant", "content": f"reply_{seed}_{v}"},
                            ]
                        },
                    }
                )
        (out / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")

    out_kept = tmp_path / "kept.jsonl"
    sort_grpo_tasks.main(
        [
            *("--suite", "appworld_ul", "--overlay-jsonl", str(overlay_path)),
            *("--output", str(out_kept), "--eval-root", str(tmp_path / "evals")),
            *("--policy-base-url", "http://unused", "--policy-model", "pol", "--user-sim-provider", "nebius"),
            *("--budget-cap-usd", "1"),
        ]
    )

    assert [json.loads(ln)["task_id"] for ln in out_kept.read_text(encoding="utf-8").splitlines()] == ["aw_mixed"]
    aw_rollouts = [
        json.loads(ln) for ln in out_kept.with_suffix(".rollouts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    by_key = {(r["task_id"], r["attempt"]): r for r in aw_rollouts}
    assert by_key[("aw_mixed", 0)]["full_pass"] is True and by_key[("aw_mixed", 0)]["reward"] == 1.0
    assert by_key[("aw_mixed", 0)]["grade"]["i_tgc"] == 1.0
    assert by_key[("aw_mixed", 1)]["full_pass"] is False and by_key[("aw_mixed", 1)]["reward"] == 0.0
    assert by_key[("aw_mixed", 1)]["grade"]["i_tgc"] == 0.0
    assert by_key[("aw_mixed", 2)]["grade"] is None and by_key[("aw_mixed", 2)]["error"] == "timeout"

    # Concatenate real AppWorld rollouts with compiled rollouts and stage via build_offline_grpo_rows.
    compiled_prompt = [{"role": "system", "content": "sys"}, {"role": "user", "content": "compiled prompt"}]
    compiled_rollouts = [
        {
            "task_id": "comp_1",
            "category": "normal",
            "attempt": 0,
            "full_pass": True,
            "reward": 1.0,
            "messages": [*compiled_prompt, {"role": "assistant", "content": "ok"}],
            "grade": {"i_tgc": 1.0, "goal_verified": True, "episode_score": _episode_score_dict("comp_1", i_tgc=True)},
            "error": None,
        },
        {
            "task_id": "comp_1",
            "category": "normal",
            "attempt": 1,
            "full_pass": False,
            "reward": 0.0,
            "messages": [*compiled_prompt, {"role": "assistant", "content": "bad"}],
            "grade": {
                "i_tgc": 0.0,
                "goal_verified": False,
                "episode_score": _episode_score_dict("comp_1", i_tgc=False),
            },
            "error": None,
        },
    ]
    rows, dropped = build_offline_grpo_rows.build_rows([*compiled_rollouts, *aw_rollouts], ["comp_1", "aw_mixed"])
    assert dropped == {"errored_attempts": 1, "tasks_under_two_attempts": 0}
    assert [r["task_id"] for r in rows] == ["comp_1", "aw_mixed"]
    assert rows[0]["rewards"] == [1.0, 0.0]
    assert rows[1]["rewards"] == [1.0, 0.0, 1.0]


def test_grpo_sort_appworld_ul_caps_workers_using_appworld_rss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _graded_episodes(tmp_path / "evals", "pol", {t: v[:3] for t, v in _SOLVES.items()})
    tasks = tmp_path / "overlays.jsonl"
    tasks.write_text(
        "".join(json.dumps({"task_id": t, "category": "normal"}) + "\n" for t in _SOLVES), encoding="utf-8"
    )
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], check: bool) -> None:
        calls.append(cmd)
        _graded_episodes(tmp_path / "late", "pol", {t: [v[3]] for t, v in _SOLVES.items()})
        (tmp_path / "evals/seed_3").mkdir()
        (tmp_path / "late/seed_0/eval_v2_pol").rename(tmp_path / "evals/seed_3/eval_v2_pol")

    monkeypatch.setattr(_cli_common, "host_total_ram_bytes", lambda: 16 * 1024**3)
    monkeypatch.setattr(sort_grpo_tasks.subprocess, "run", _fake_run)
    sort_grpo_tasks.main(
        [
            *("--suite", "appworld_ul", "--tasks", str(tasks)),
            *("--output", str(tmp_path / "kept.jsonl"), "--eval-root", str(tmp_path / "evals")),
            *("--policy-base-url", "http://u", "--policy-model", "pol", "--user-sim-provider", "nebius"),
            *("--max-workers", "45", "--budget-cap-usd", "1"),
        ]
    )
    assert calls[0][calls[0].index("--suite") + 1] == "appworld_ul"
    assert calls[0][calls[0].index("--overlay-jsonl") + 1] == str(tasks)
    assert calls[0][calls[0].index("--max-workers") + 1] == "3"


def test_grpo_sort_flattened_pool_unique_experiment_names_and_aggregation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    overlays = [
        _sample_overlay("aw_t1", "07b42fd_1", "normal"),
        _sample_overlay("aw_t2", "07b42fd_2", "confirmation"),
    ]
    overlay_path = save_overlay_jsonl(overlays, tmp_path / "overlays.jsonl")

    seen_payloads: list[run_eval._EvalWorkerPayload] = []
    verdict_map = {
        ("aw_t1", 0): True,
        ("aw_t1", 1): False,
        ("aw_t1", 2): True,
        ("aw_t2", 0): False,
        ("aw_t2", 1): False,
        ("aw_t2", 2): False,
    }

    def _fake_worker(idx: int, payload: run_eval._EvalWorkerPayload) -> dict:
        seen_payloads.append(payload)
        tid = payload.spec.task_id
        solved = verdict_map[(tid, int(payload.seed or 0))]
        sc = EpisodeScore.from_dict(_episode_score_dict(tid, i_tgc=solved, category=payload.spec.category))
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
                        {"role": "assistant", "content": f"ans_{payload.seed}"},
                    ]
                },
            },
            "budget_exceeded": False,
            "budget_error": None,
            "budget_summary": None,
            "usersim_stage2_gate": None,
        }

    monkeypatch.setattr(run_eval, "_preflight_openai_endpoint", lambda *_a, **_kw: None)
    monkeypatch.setattr(run_eval, "_run_eval_worker", _fake_worker)
    monkeypatch.setattr(
        sort_grpo_tasks.subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should use flat pool")),
    )

    out_kept = tmp_path / "kept.jsonl"
    sort_grpo_tasks.main(
        [
            *("--suite", "appworld_ul", "--tasks", str(overlay_path)),
            *("--output", str(out_kept), "--eval-root", str(tmp_path / "evals")),
            *("--policy-base-url", "http://127.0.0.1:8000/v1", "--policy-model", "pol"),
            *("--user-sim-provider", "nebius", "--attempts", "3", "--max-workers", "1"),
            *("--budget-cap-usd", "1", "--data-root", str(tmp_path)),
        ]
    )

    assert len(seen_payloads) == 6
    assert all(pickle.dumps(p) for p in seen_payloads)
    exp_names = [p.experiment_name for p in seen_payloads]
    assert len(set(exp_names)) == 6
    assert {(p.spec.task_id, p.seed) for p in seen_payloads} == set(verdict_map)
    assert [json.loads(ln)["task_id"] for ln in out_kept.read_text(encoding="utf-8").splitlines()] == ["aw_t1"]
    summary = json.loads(out_kept.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert summary["kept_tasks"] == 1 and summary["attempts"] == 3


def test_modal_cpu_eval_grpo_sort_appworld_ul_command_and_worker_defaults() -> None:
    assert mce.default_grpo_sort_workers("compiled") == mce.DEFAULT_GRPO_SORT_WORKERS == 24
    assert mce.default_grpo_sort_workers("appworld_ul") == mce.DEFAULT_EVAL_WORKERS == 16
    with pytest.raises(ValueError, match="suite"):
        mce.default_grpo_sort_workers("invalid_suite")

    cmd = mce.build_grpo_sort_command(
        base_url="https://vllm.modal.run/v1",
        model="grpo_r2",
        tasks_path="/mnt/halo/datasets/appworld_ul/real_appworld_train_grpo/shard_0.jsonl",
        remote_output_dir="/mnt/halo/grpo_sort/real_s0",
        workers=16,
        num_rollouts=8,
        suite="appworld_ul",
    )
    assert cmd[cmd.index("--suite") + 1] == "appworld_ul"
    assert cmd[cmd.index("--tasks") + 1] == "/mnt/halo/datasets/appworld_ul/real_appworld_train_grpo/shard_0.jsonl"
    assert cmd[cmd.index("--max-workers") + 1] == "16"
    assert cmd[cmd.index("--attempts") + 1] == "8"


@pytest.mark.parametrize(
    ("uri", "repo_id", "revision"),
    [
        ("hf://datasets/org/evals@abc123/v3_2_v3_3/dev_ul_45.jsonl", "org/evals", "abc123"),
        ("hf://datasets/org/evals/v3_2_v3_3/dev_ul_45.jsonl", "org/evals", None),
    ],
)
def test_overlay_uri_downloads_the_named_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, uri: str, repo_id: str, revision: str | None
) -> None:
    calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(tmp_path / "dev_ul_45.jsonl")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=fake_download))
    assert run_eval.resolve_overlay_jsonl_path(uri) == tmp_path / "dev_ul_45.jsonl"
    assert calls == [
        {"repo_id": repo_id, "filename": "v3_2_v3_3/dev_ul_45.jsonl", "repo_type": "dataset", "revision": revision}
    ]
