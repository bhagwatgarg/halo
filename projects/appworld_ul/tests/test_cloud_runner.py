"""TDD behavioral test suite for the modular CloudRift GPU runner."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import signal
import subprocess
import sys
import tarfile
import types
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from projects.appworld_ul.scripts.cloud_runner.cloudinit_mode import (
    CLOUDINIT_MAX_BYTES,
    CloudInitBundleRef,
    build_cloudinit_user_data,
    build_secret_free_bundle_tarball,
    monitor_cloudinit_run,
    resolve_execution_mode,
    run_reaper_loop,
    upload_cloudinit_bundle_to_hf,
)
from projects.appworld_ul.scripts.cloud_runner.cloudrift_client import (
    CloudRiftClient,
    GpuOffer,
    SshTarget,
    _format_availability_report,
    extract_ssh_endpoint,
    pick_priority_2x_offer,
    resolve_docker_image_for_gpu,
)
from projects.appworld_ul.scripts.cloud_runner.config_builder import (
    DEFAULT_USER_SIM_MODEL,
    TOPOLOGY_2X_80GB,
    TOPOLOGY_4X_L40S_48GB,
    CispoRunSpec,
    ConfigContractError,
    build_cispo_config,
    render_cispo_yaml,
    resolve_topology,
    validate_cispo_config,
    validate_runner_bundle,
)
from projects.appworld_ul.scripts.cloud_runner.paths import WorkPaths
from projects.appworld_ul.scripts.cloud_runner.remote_ops import (
    CHAMPION_RFT_V3_8_ADAPTER_CHAIN,
    BasetenRateLimitProxy,
    EvalGateStats,
    Seed0GateConfig,
    _cmd_fold,
    build_dual_eval_commands,
    build_remote_stage_commands,
    compute_watchdog_seconds,
    ensure_checkpoint_local,
    evaluate_seed0_gate,
    execute_train_and_eval_pipeline,
    extract_think_stats_from_episodes,
    fold_adapter_chain,
    normalize_ministral_module_key,
    parse_nan_inf_count,
    resolve_adapter_chain,
    run_dual_gpu_eval,
    select_seed0_winner,
    terminate_process_cleanly,
    upload_checkpoint_to_hf,
)
from projects.appworld_ul.scripts.cloud_runner.run_cispo import (
    _default_ssh_remote_executor,
    _read_local_secrets_env,
    _scp_cmd,
    _ssh_cmd,
    build_host_docker_pipeline_script,
    build_host_eval_only_pipeline_script,
    parse_args,
    run_dry_run,
    run_live,
)
from projects.appworld_ul.scripts.cloud_runner.run_cispo import (
    main as run_cispo_main,
)
from projects.appworld_ul.scripts.train_grpo_wrapper import audit_gradient_checkpointing

# Constructed from fragments so this test file itself never triggers literal split scans.
_FORBIDDEN_TEST_SPLIT = "test_" + "ul_60"


# ---------------------------------------------------------------------------
# 1. Path contract parity across every stage
# ---------------------------------------------------------------------------


def test_work_paths_single_source_of_truth_parity(tmp_path: Path) -> None:
    paths = WorkPaths(tmp_path / "work_custom")
    spec = CispoRunSpec(paths=paths)
    cfg = build_cispo_config(spec)
    stage_cmds = build_remote_stage_commands(paths)

    assert cfg["model_name_or_path"] == str(paths.sft_merged)
    assert cfg["dataset"] == [str(paths.tasks_jsonl)]
    assert cfg["output_dir"] == str(paths.checkpoints_dir)

    assert str(paths.base_model) in stage_cmds["download_assets"]
    assert str(paths.sft_adapter) in stage_cmds["download_assets"]
    assert str(paths.tasks_jsonl) in stage_cmds["download_assets"]
    assert str(paths.dev_ul_45) in stage_cmds["download_assets"]

    assert str(paths.base_model) in stage_cmds["fold_adapter"]
    assert str(paths.sft_adapter) in stage_cmds["fold_adapter"]
    assert str(paths.sft_merged) in stage_cmds["fold_adapter"]

    assert str(paths.sft_merged) in stage_cmds["vllm_serve"]
    assert str(paths.train_yaml) in stage_cmds["train_cispo"]
    assert str(paths.master_log) in stage_cmds["train_cispo"]
    assert str(paths.run_rc) in stage_cmds["train_cispo"]

    assert str(paths.checkpoints_dir) in stage_cmds["dual_eval"]
    assert str(paths.dev_ul_45) in stage_cmds["dual_eval"]
    assert str(paths.evals_dir) in stage_cmds["dual_eval"]
    assert paths.docker_volume_arg("/mnt/host_work") == f"/mnt/host_work:{paths.work_dir}"


# ---------------------------------------------------------------------------
# 2. All preflight contract assertions
# ---------------------------------------------------------------------------


def _valid_cfg() -> dict[str, Any]:
    return build_cispo_config(CispoRunSpec(paths=WorkPaths("/work")))


def test_valid_default_cispo_config_passes_all_contracts() -> None:
    spec = CispoRunSpec(paths=WorkPaths("/work"))
    cfg = build_cispo_config(spec)
    validate_cispo_config(
        cfg,
        trainer_pip_packages=spec.trainer_pip_packages,
        user_sim_provider=spec.user_sim_provider,
        user_sim_model=spec.user_sim_model,
    )
    rendered = render_cispo_yaml(spec)
    parsed = yaml.safe_load(rendered)
    assert parsed["loss_type"] == "cispo"
    assert parsed["epsilon_high"] == 5.0
    assert parsed["attn_implementation"] == "flash_attention_2"
    assert parsed["enable_prefetch"] is True


def test_contract_rejects_sdpa_attention() -> None:
    cfg = _valid_cfg()
    cfg["attn_implementation"] = "sdpa"
    with pytest.raises(ConfigContractError, match="flash_attention_2"):
        validate_cispo_config(cfg)


def test_contract_rejects_episode_cap_above_24576() -> None:
    cfg = _valid_cfg()
    cfg["rollout_max_episode_tokens"] = 32768
    with pytest.raises(ConfigContractError, match="24576"):
        validate_cispo_config(cfg)


def test_contract_rejects_turn_shaping_enabled() -> None:
    cfg = _valid_cfg()
    cfg["environment_kwargs"]["turn_shaping_enabled"] = True
    with pytest.raises(ConfigContractError, match="turn_shaping_enabled"):
        validate_cispo_config(cfg)


def test_contract_rejects_nonzero_per_irrelevant_ask_or_goal_only() -> None:
    cfg = _valid_cfg()
    cfg["environment_kwargs"]["reward_tiers"]["per_irrelevant_ask"] = 0.02
    with pytest.raises(ConfigContractError, match="reward_tiers"):
        validate_cispo_config(cfg)

    cfg2 = _valid_cfg()
    cfg2["environment_kwargs"]["reward_tiers"]["goal_only"] = 0.3
    with pytest.raises(ConfigContractError, match="reward_tiers"):
        validate_cispo_config(cfg2)


def test_contract_rejects_disabled_prefetch() -> None:
    cfg = _valid_cfg()
    cfg["enable_prefetch"] = False
    with pytest.raises(ConfigContractError, match="enable_prefetch"):
        validate_cispo_config(cfg)


def test_contract_rejects_wrong_cispo_epsilon_high() -> None:
    cfg = _valid_cfg()
    cfg["epsilon_high"] = 0.28
    with pytest.raises(ConfigContractError, match="epsilon_high"):
        validate_cispo_config(cfg)


def test_contract_rejects_save_steps_greater_than_max_steps_or_zero() -> None:
    cfg = _valid_cfg()
    cfg["save_steps"] = cfg["max_steps"] + 1
    with pytest.raises(ConfigContractError, match="save_steps"):
        validate_cispo_config(cfg)

    cfg2 = _valid_cfg()
    cfg2["save_steps"] = 0
    with pytest.raises(ConfigContractError, match="save_steps"):
        validate_cispo_config(cfg2)


def test_contract_rejects_mistral_common_in_trainer_pip_packages() -> None:
    cfg = _valid_cfg()
    with pytest.raises(ConfigContractError, match="mistral-common"):
        validate_cispo_config(cfg, trainer_pip_packages=("faker", "mistral-common==1.5.4"))

    with pytest.raises(ConfigContractError, match="mistral-common"):
        validate_cispo_config(cfg, trainer_pip_packages=("mistral_common>=1.0",))


def test_contract_rejects_openrouter_and_unapproved_nebius_user_sim() -> None:
    cfg = _valid_cfg()
    with pytest.raises(ConfigContractError, match="openrouter"):
        validate_cispo_config(cfg, user_sim_provider="openrouter", user_sim_model=DEFAULT_USER_SIM_MODEL)

    with pytest.raises(ConfigContractError, match="baseten"):
        validate_cispo_config(cfg, user_sim_provider="nebius", user_sim_model=DEFAULT_USER_SIM_MODEL)

    # Explicit Nebius override is permitted, while OpenRouter is NEVER permitted even with override.
    validate_cispo_config(
        cfg,
        user_sim_provider="nebius",
        user_sim_model=DEFAULT_USER_SIM_MODEL,
        allow_nebius_override=True,
    )
    with pytest.raises(ConfigContractError, match="openrouter"):
        validate_cispo_config(
            cfg,
            user_sim_provider="openrouter",
            user_sim_model=DEFAULT_USER_SIM_MODEL,
            allow_nebius_override=True,
        )


def test_contract_rejects_forbidden_test_split_in_bundle_and_config(tmp_path: Path) -> None:
    bad_script = tmp_path / "runner_bad.py"
    bad_script.write_text(f'MANIFEST = "{_FORBIDDEN_TEST_SPLIT}"\n', encoding="utf-8")
    with pytest.raises(ConfigContractError, match=_FORBIDDEN_TEST_SPLIT):
        validate_runner_bundle([bad_script], _valid_cfg())

    cfg = _valid_cfg()
    cfg["dataset"] = [f"/work/{_FORBIDDEN_TEST_SPLIT}.jsonl"]
    with pytest.raises(ConfigContractError, match=_FORBIDDEN_TEST_SPLIT):
        validate_cispo_config(cfg)


# ---------------------------------------------------------------------------
# 3. Crash-resilient checkpoint upload, eval ordering & VM teardown
# ---------------------------------------------------------------------------


class _RecordingHfApi:
    """Fake HfApi recording folder & file uploads and enforcing README.md exclusion."""

    def __init__(self, *, fail_folder_for: set[str] | None = None) -> None:
        self.events: list[tuple[str, str, list[str] | None]] = []
        self.fail_folder_for = fail_folder_for or set()

    def upload_folder(
        self,
        *,
        folder_path: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "model",
        ignore_patterns: list[str] | None = None,
        commit_message: str = "",
    ) -> None:
        folder = Path(folder_path)
        assert ignore_patterns is not None and "README.md" in ignore_patterns
        assert not (folder / "README.md").exists(), "README.md must be stripped before upload"
        if folder.name in self.fail_folder_for:
            raise RuntimeError(f"Simulated upload_folder failure for {folder.name}")
        self.events.append(("folder", path_in_repo, sorted(p.name for p in folder.iterdir() if p.is_file())))

    def upload_file(
        self,
        *,
        path_or_fileobj: str,
        path_in_repo: str,
        repo_id: str,
        repo_type: str = "model",
        commit_message: str = "",
    ) -> None:
        assert not path_in_repo.endswith("README.md")
        self.events.append(("file", path_in_repo, [Path(path_or_fileobj).name]))


def _write_fake_ckpt(ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "adapter_model.safetensors").write_bytes(b"fake-safetensors-bytes")
    (ckpt_dir / "adapter_config.json").write_text('{"r": 32, "lora_alpha": 32}\n', encoding="utf-8")
    (ckpt_dir / "README.md").write_text("# auto-generated readme that breaks HF validation\n", encoding="utf-8")


def test_upload_checkpoint_excludes_readme_and_falls_back_file_by_file(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoint-5"
    _write_fake_ckpt(ckpt)
    api = _RecordingHfApi(fail_folder_for={"checkpoint-5"})
    uploaded = upload_checkpoint_to_hf(
        api,
        ckpt,
        repo_id="org/repo",
        path_in_repo="runs/r1/checkpoint-5",
        commit_message="Upload ckpt 5",
    )
    assert uploaded == ["runs/r1/checkpoint-5/adapter_model.safetensors", "runs/r1/checkpoint-5/adapter_config.json"]
    assert all("README.md" not in path for _, path, _ in api.events)


def test_step13_crash_flushes_both_checkpoints_then_runs_dual_eval(tmp_path: Path) -> None:
    paths = WorkPaths(tmp_path / "work")
    paths.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    paths.evals_dir.mkdir(parents=True, exist_ok=True)

    timeline: list[str] = []
    api = _RecordingHfApi()

    orig_upload_folder = api.upload_folder

    def tracked_upload_folder(**kwargs: Any) -> None:
        orig_upload_folder(**kwargs)
        timeline.append(f"upload:{Path(kwargs['folder_path']).name}")

    api.upload_folder = tracked_upload_folder  # type: ignore[method-assign]

    def crashing_trainer(_paths: WorkPaths) -> int:
        # Simulate checkpoints saved at step 5 and step 10, clean losses, then step-13 crash (rc=1).
        _write_fake_ckpt(paths.checkpoints_dir / "checkpoint-5")
        _write_fake_ckpt(paths.checkpoints_dir / "checkpoint-10")
        paths.master_log.write_text(
            "{'loss': 0.142, 'grad_norm': 0.31}\n"
            "{'loss': 0.118, 'grad_norm': 0.28}\n"
            "RuntimeError: simulated step-13 crash\n",
            encoding="utf-8",
        )
        timeline.append("train_crashed_rc1")
        return 1

    evaluated_ckpts: list[str] = []

    def fake_dual_eval(_paths: WorkPaths, ckpt_dirs: list[Path]) -> dict[str, Any]:
        evaluated_ckpts.extend(p.name for p in ckpt_dirs)
        timeline.append("dual_eval:" + ",".join(p.name for p in ckpt_dirs))
        return {"phase_a_passed": True, "winner": ckpt_dirs[-1].name}

    res = execute_train_and_eval_pipeline(
        paths=paths,
        train_fn=crashing_trainer,
        eval_fn=fake_dual_eval,
        hf_api=api,
        hf_repo_id="org/adapters",
        hf_path_prefix="cispo/r1",
        watcher_poll_s=0.05,
    )

    assert res.train_rc == 1
    assert res.nan_inf_count == 0
    assert sorted(res.uploaded_checkpoints) == ["checkpoint-10", "checkpoint-5"]
    assert res.eval_ran is True
    assert evaluated_ckpts == ["checkpoint-5", "checkpoint-10"]

    # Both checkpoints must be flushed BEFORE dual_eval starts!
    eval_idx = next(i for i, ev in enumerate(timeline) if ev.startswith("dual_eval:"))
    u5_idx = timeline.index("upload:checkpoint-5")
    u10_idx = timeline.index("upload:checkpoint-10")
    assert u5_idx < eval_idx and u10_idx < eval_idx
    assert paths.run_rc.read_text(encoding="utf-8").strip() == "1"


def test_pipeline_skips_eval_when_nan_inf_detected(tmp_path: Path) -> None:
    paths = WorkPaths(tmp_path / "work")
    paths.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    api = _RecordingHfApi()

    def nan_trainer(_paths: WorkPaths) -> int:
        _write_fake_ckpt(paths.checkpoints_dir / "checkpoint-5")
        paths.master_log.write_text("{'loss': float('nan'), 'grad_norm': 'nan'}\n", encoding="utf-8")
        return 1

    eval_called = False

    def fake_eval(_paths: WorkPaths, _ckpts: list[Path]) -> dict[str, Any]:
        nonlocal eval_called
        eval_called = True
        return {}

    res = execute_train_and_eval_pipeline(
        paths=paths,
        train_fn=nan_trainer,
        eval_fn=fake_eval,
        hf_api=api,
        hf_repo_id="org/adapters",
        hf_path_prefix="cispo/r_nan",
        watcher_poll_s=0.05,
    )
    assert res.nan_inf_count > 0
    assert res.uploaded_checkpoints == ["checkpoint-5"]
    assert res.eval_ran is False
    assert eval_called is False


def test_parse_nan_inf_count_detects_numeric_and_string_nan() -> None:
    assert parse_nan_inf_count("{'loss': 0.12, 'grad_norm': 0.5}\n") == 0
    assert parse_nan_inf_count("{'loss': nan, 'grad_norm': 0.5}\n") >= 1
    assert parse_nan_inf_count("{'loss': 0.12, 'grad_norm': 'inf'}\n") >= 1


def test_think_stats_and_seed0_gate_from_episode_transcripts(tmp_path: Path) -> None:
    ep_path = tmp_path / "episodes.jsonl"
    good_think = "<think>" + ("reasoning step " * 30) + "</think>\n```python\nprint('ok')\n```"
    rows = []
    for i in range(45):
        passed = i < 25
        rows.append(
            {
                "score": {"i_tgc": passed},
                "transcript": {
                    "messages": [
                        {"role": "user", "content": "Solve task"},
                        {"role": "assistant", "content": good_think},
                    ]
                },
            }
        )
    ep_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    stats = extract_think_stats_from_episodes(ep_path)
    assert stats.total_episodes == 45
    assert stats.passed_episodes == 25
    assert stats.loop_count == 0
    assert stats.mean_think_chars >= 350.0
    assert evaluate_seed0_gate(stats, Seed0GateConfig()) is True

    # Inject a single unbalanced <think> loop -> gate must fail!
    rows[0]["transcript"]["messages"][1]["content"] = "<think>infinite loop without closing tag"
    ep_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    stats_loop = extract_think_stats_from_episodes(ep_path)
    assert stats_loop.loop_count == 1
    assert evaluate_seed0_gate(stats_loop, Seed0GateConfig()) is False


def test_ministral_prefix_normalization_handles_hf_and_peft_keys() -> None:
    adapter_mods = {
        "model.language_model.layers.0.self_attn.q_proj": ("A", "B"),
        "language_model.layers.1.mlp.down_proj": ("A", "B"),
    }
    assert (
        normalize_ministral_module_key("language_model.model.layers.0.self_attn.q_proj.weight", adapter_mods)
        == "model.language_model.layers.0.self_attn.q_proj"
    )
    assert (
        normalize_ministral_module_key("language_model.model.layers.1.mlp.down_proj.weight", adapter_mods)
        == "language_model.layers.1.mlp.down_proj"
    )
    assert normalize_ministral_module_key("vision_tower.layers.0.weight", adapter_mods) is None


def test_dual_eval_commands_include_reasoning_parser_mistral_and_no_pkill_trap(tmp_path: Path) -> None:
    paths = WorkPaths(tmp_path / "work")
    cmds = build_dual_eval_commands(paths, model_dir=paths.sft_merged, gpu_index=0, port=8000, seed=1, include_general=True)
    vllm_cmd = cmds["vllm_serve"]
    assert cmds["env"] == {"CUDA_VISIBLE_DEVICES": "0"}
    assert "--reasoning-parser" in vllm_cmd
    assert vllm_cmd[vllm_cmd.index("--reasoning-parser") + 1] == "mistral"
    assert "pkill" not in " ".join(vllm_cmd)
    assert str(paths.dev_ul_45) in " ".join(cmds["appworld_eval"])
    assert "general_canary.py" in " ".join(cmds["general_canary"])


def test_run_dual_gpu_eval_phase_a_gates_phase_b_across_both_gpus(tmp_path: Path) -> None:
    paths = WorkPaths(tmp_path / "work")
    ckpts = [paths.checkpoints_dir / f"checkpoint-{s}" for s in (5, 10, 15, 20)]
    invocations: list[tuple[str, int, int, int, bool]] = []

    def passing_eval(ckpt: Path, gpu: int, port: int, seed: int, general: bool) -> EvalGateStats:
        invocations.append((ckpt.name, gpu, port, seed, general))
        passed = 27 if ckpt.name == "checkpoint-20" else 24
        return EvalGateStats(total_episodes=45, passed_episodes=passed, loop_count=0, mean_think_chars=420.0)

    res = run_dual_gpu_eval(paths, ckpts, run_single_eval=passing_eval)
    assert res["phase_a_passed"] is True
    assert res["winner"] == "checkpoint-20"
    assert ("checkpoint-10", 0, 8000, 0, False) in invocations
    assert ("checkpoint-20", 1, 8001, 0, False) in invocations
    assert ("checkpoint-20", 0, 8000, 1, True) in invocations
    assert ("checkpoint-20", 1, 8001, 2, False) in invocations

    # Fast-fail when Seed 0 fails gate (< 24/45): Phase B must not run.
    fail_invocations: list[tuple[str, int, int, int, bool]] = []

    def failing_eval(ckpt: Path, gpu: int, port: int, seed: int, general: bool) -> EvalGateStats:
        fail_invocations.append((ckpt.name, gpu, port, seed, general))
        return EvalGateStats(total_episodes=45, passed_episodes=18, loop_count=0, mean_think_chars=400.0)

    res_fail = run_dual_gpu_eval(paths, ckpts, run_single_eval=failing_eval)
    assert res_fail["phase_a_passed"] is False
    assert res_fail["winner"] is None
    assert all(seed == 0 for _, _, _, seed, _ in fail_invocations)


def test_terminate_process_cleanly_escalates_to_kill_on_timeout() -> None:
    class _StubProc:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def terminate(self) -> None:
            self.calls.append("terminate")

        def wait(self, timeout: float | None = None) -> int:
            self.calls.append(f"wait:{timeout}")
            raise subprocess.TimeoutExpired(cmd=["vllm"], timeout=timeout or 0)

        def kill(self) -> None:
            self.calls.append("kill")

    proc = _StubProc()
    terminate_process_cleanly(proc, timeout_s=15.0)
    assert proc.calls == ["terminate", "wait:15.0", "kill"]


def test_baseten_rate_limit_proxy_retries_429_and_forwards_response() -> None:
    attempts = {"count": 0}

    def fake_upstream(path: str, headers: dict[str, str], body: bytes) -> tuple[int, dict[str, str], bytes]:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return 429, {"Retry-After": "0.01", "Content-Type": "application/json"}, b'{"error":"rate_limited"}'
        return 200, {"Content-Type": "application/json"}, b'{"id":"chatcmpl-ok","usage":{"total_tokens":42}}'

    proxy = BasetenRateLimitProxy(
        api_key="dummy-key-never-logged",
        rpm=120,
        tpm=2_100_000,
        upstream_sender=fake_upstream,
        max_retries=3,
    )
    with proxy:
        req = urllib.request.Request(
            f"{proxy.base_url}/chat/completions",
            data=json.dumps({"model": DEFAULT_USER_SIM_MODEL, "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode())
            assert payload["id"] == "chatcmpl-ok"
    assert attempts["count"] == 2


# ---------------------------------------------------------------------------
# 4. CloudRift REST client schema, filtering, circuit breaker & teardown
# ---------------------------------------------------------------------------


def _sample_instance_types_response() -> dict[str, Any]:
    gb = 1024**3
    return {
        "version": "2025-01-29",
        "data": {
            "instance_types": [
                {
                    "name": "l40s-24c-kn",
                    "brand_short": "L40S",
                    "manufacturer": "NVIDIA",
                    "variants": [
                        {
                            "name": "l40s-24c-kn.2",
                            "cpu_count": 48,
                            "gpu_count": 2,
                            "dram": 200 * gb,
                            "vram": 48 * gb,
                            "disk": 1000 * gb,
                            "cost_per_hour": 130.0,
                            "available_nodes": 2,
                            "available_nodes_per_dc": {"ap-east-tw-kn-2": 2},
                            "volume_types_per_dc": {"ap-east-tw-kn-2": []},
                        }
                    ],
                },
                {
                    "name": "rtxpro6000-11-50-500-1l",
                    "brand_short": "RTX PRO 6000 Max-Q WE",
                    "manufacturer": "NVIDIA",
                    "variants": [
                        {
                            "name": "rtxpro6000-11-50-500-1l.2",
                            "cpu_count": 22,
                            "gpu_count": 2,
                            "dram": 100 * gb,
                            "vram": 96 * gb,
                            "disk": 1000 * gb,
                            "cost_per_hour": 268.0,
                            "available_nodes": 3,
                            "available_nodes_per_dc": {"us-east-1": 3},
                            "volume_types_per_dc": {"us-east-1": ["nvme"]},
                        },
                        {
                            "name": "rtxpro6000-11-50-500-1l.2-soldout",
                            "cpu_count": 22,
                            "gpu_count": 2,
                            "dram": 100 * gb,
                            "vram": 96 * gb,
                            "disk": 1000 * gb,
                            "cost_per_hour": 200.0,
                            "available_nodes": 0,
                            "available_nodes_per_dc": {},
                            "volume_types_per_dc": {},
                        },
                    ],
                },
                {
                    "name": "h200-node",
                    "brand_short": "H200",
                    "manufacturer": "NVIDIA",
                    "variants": [
                        {
                            "name": "h200-node.2",
                            "cpu_count": 64,
                            "gpu_count": 2,
                            "dram": 256 * gb,
                            "vram": 141 * gb,
                            "disk": 1500 * gb,
                            "cost_per_hour": 700.0,
                            "available_nodes": 1,
                            "available_nodes_per_dc": {"eu-nl-1": 1},
                            "volume_types_per_dc": {"eu-nl-1": ["nvme"]},
                        }
                    ],
                },
            ]
        },
    }


def test_cloudrift_find_available_gpus_filters_vram_count_and_live_nodes() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def transport(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        assert headers["X-API-Key"] == "secret-test-key"
        calls.append((url, body))
        return _sample_instance_types_response()

    client = CloudRiftClient(api_key="secret-test-key", transport=transport)
    offers = client.find_available_gpus(min_vram_gb=80, gpu_count=2)
    assert [o.variant_name for o in offers] == ["rtxpro6000-11-50-500-1l.2", "h200-node.2"]
    assert offers[0].cost_per_hour_usd == pytest.approx(2.68)
    assert offers[1].cost_per_hour_usd == pytest.approx(7.00)
    assert "secret-test-key" not in repr(client)

    h200_only = client.find_available_gpus(min_vram_gb=80, gpu_count=2, brands=("H200",))
    assert [o.variant_name for o in h200_only] == ["h200-node.2"]


def test_cloudrift_rent_payload_matches_verified_openapi_schema_and_circuit_breaker() -> None:
    sent: list[tuple[str, dict[str, Any]]] = []

    def transport(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        sent.append((url, body))
        if url.endswith("/instances/rent"):
            return {"version": "2026-08-05", "data": {"instance_ids": ["inst-123"]}}
        raise AssertionError(f"Unexpected url {url}")

    client = CloudRiftClient(api_key="test-key", transport=transport, max_attempts=1)
    instance_id = client.rent_instance(
        instance_type="rtxpro6000-11-50-500-1l.2",
        datacenter="us-east-1",
        ssh_key_id="ssh-key-uuid-1",
        name="halo-cispo-r1",
    )
    assert instance_id == "inst-123"
    url, payload = sent[0]
    assert url.endswith("/api/v1/instances/rent")
    assert payload["version"] == "~upcoming"
    data = payload["data"]
    assert data["selector"] == {
        "ByInstanceTypeAndLocation": {
            "instance_type": "rtxpro6000-11-50-500-1l.2",
            "datacenters": ["us-east-1"],
        }
    }
    assert data["with_public_ip"] is True
    vm_cfg = data["config"]["VirtualMachine"]
    assert vm_cfg["ssh_key"] == {"ById": ["ssh-key-uuid-1"]}
    assert "image_url" in vm_cfg and vm_cfg["image_url"].startswith("https://")

    # Strict max_attempts=1 circuit breaker prevents repeated cold boots!
    with pytest.raises(RuntimeError, match="max_attempts=1"):
        client.rent_instance(instance_type="rtxpro6000-11-50-500-1l.2", ssh_key_id="ssh-key-uuid-1")


def test_cloudrift_terminate_retries_until_disappearance() -> None:
    state = {"term_calls": 0, "list_calls": 0}

    def transport(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        if url.endswith("/instances/terminate"):
            state["term_calls"] += 1
            assert body["data"]["selector"] == {"ById": ["inst-999"]}
            if state["term_calls"] == 1:
                raise RuntimeError("transient 502")
            return {"version": "2026-08-05", "data": {"terminated": [{"id": "inst-999", "status": "Deactivating"}]}}
        if url.endswith("/instances/list"):
            state["list_calls"] += 1
            selector = body["data"]["selector"]
            if "ById" in selector:
                status = "Deactivating" if state["list_calls"] == 1 else "Inactive"
                return {"version": "2026-08-05", "data": {"instances": [{"id": "inst-999", "status": status}]}}
            assert "ByStatus" in selector and "statuses" in selector["ByStatus"]
            return {"version": "2026-08-05", "data": {"instances": []}}
        raise AssertionError(f"Unexpected url {url}")

    client = CloudRiftClient(api_key="test-key", transport=transport)
    client.terminate_instance("inst-999", retries=3, verify_timeout_s=10.0, poll_interval_s=0.01, sleep_fn=lambda _: None)
    assert state["term_calls"] == 2
    assert state["list_calls"] >= 2


def test_run_live_always_terminates_vm_on_train_and_eval_failures(tmp_path: Path) -> None:
    terminated_ids: list[str] = []

    class _StubClient:
        def find_available_gpus(self, **_kwargs: Any) -> list[GpuOffer]:
            return [
                GpuOffer(
                    brand_short="RTX PRO 6000 Max-Q WE",
                    manufacturer="NVIDIA",
                    variant_name="rtxpro6000-11-50-500-1l.2",
                    gpu_count=2,
                    vram_per_gpu_gb=96.0,
                    cpu_count=22,
                    dram_gb=100.0,
                    disk_gb=1000.0,
                    cost_per_hour_usd=2.68,
                    available_nodes=2,
                    available_nodes_per_dc={"us-east-1": 2},
                    volume_types_per_dc={"us-east-1": []},
                )
            ]

        def list_ssh_keys(self) -> list[dict[str, Any]]:
            return [{"id": "key-1", "name": "bhagwat-key"}]

        def rent_instance(self, **_kwargs: Any) -> str:
            return "inst-crash-test"

        def wait_for_ssh(self, instance_id: str, **_kwargs: Any) -> SshTarget:
            return SshTarget(instance_id=instance_id, host="203.0.113.10", port=22, username="ubuntu", status="Active")

        def terminate_instance(self, instance_id: str, **_kwargs: Any) -> None:
            terminated_ids.append(instance_id)

        def terminate_and_verify(self, instance_id: str, **_kwargs: Any) -> list[dict[str, Any]]:
            terminated_ids.append(instance_id)
            return []

        def list_active_instances(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return []

    def failing_remote_executor(_target: SshTarget, _spec: CispoRunSpec) -> dict[str, Any]:
        raise RuntimeError("Simulated eval crash after training crash")

    cost_out = tmp_path / "cost.json"
    with pytest.raises(RuntimeError, match="Simulated eval crash"):
        run_live(
            spec=CispoRunSpec(paths=WorkPaths("/work")),
            client=_StubClient(),  # type: ignore[arg-type]
            remote_executor=failing_remote_executor,
            cost_out=cost_out,
            active_run_path=tmp_path / "active_run.json",
            spawn_reaper=False,
        )

    assert terminated_ids == ["inst-crash-test"]
    report = json.loads(cost_out.read_text(encoding="utf-8"))
    assert report["instance_id"] == "inst-crash-test"
    assert report["terminated"] is True


# ---------------------------------------------------------------------------
# 5. CLI --dry-run end-to-end test ($0, zero network/VM calls)
# ---------------------------------------------------------------------------


def test_cli_dry_run_exits_zero_with_zero_network_calls(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = run_cispo_main(["--dry-run", "--work-dir", str(tmp_path / "work"), "--provider", "cloudrift"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY RUN OK" in out
    assert "flash_attention_2" in out
    assert "ByInstanceTypeAndLocation" in out
    assert _FORBIDDEN_TEST_SPLIT not in out


def test_cli_rejects_jarvislabs_provider() -> None:
    with pytest.raises(SystemExit) as excinfo:
        run_cispo_main(["--dry-run", "--provider", "jarvislabs"])
    assert excinfo.value.code != 0


def test_dry_run_rejects_sub_80gb_min_vram_for_14b_bf16() -> None:
    with pytest.raises(ConfigContractError, match="80"):
        run_dry_run(CispoRunSpec(paths=WorkPaths("/work")), min_vram_gb=48)


# ---------------------------------------------------------------------------
# 6. Phase A TDD: zero-loss opts, 4x L40S topology, Docker images, port-fwd SSH, $10 cap
# ---------------------------------------------------------------------------


def test_cispo_config_enables_chunked_logprobs_length_ordered_and_rejects_packed_for_ministral3() -> None:
    spec = CispoRunSpec(paths=WorkPaths("/work"))
    cfg = build_cispo_config(spec)
    assert cfg["use_chunked_grpo_logprobs"] is True
    assert cfg["length_ordered_microbatches"] is True
    assert "packed_microbatch_tokens" not in cfg
    assert cfg["learning_rate"] == pytest.approx(2.5e-6)
    assert cfg["warmup_steps"] == 1
    assert cfg["max_steps"] == 20
    assert cfg["save_steps"] == 5
    assert cfg["beta"] == pytest.approx(0.01)
    assert cfg["adam_beta2"] == pytest.approx(0.95)
    assert cfg["lora_r"] == 32
    assert cfg["use_rslora"] is True
    assert cfg["drop_degenerate_groups"] is True
    assert cfg["balance_token_mass"] is True

    # packed_microbatch_tokens is refused by Halo for Ministral-3 (llama_4_scaling_beta > 0).
    bad_packed = dict(cfg, packed_microbatch_tokens=16384)
    with pytest.raises(ConfigContractError, match="packed_microbatch_tokens"):
        validate_cispo_config(bad_packed)

    bad_no_chunked = dict(cfg, use_chunked_grpo_logprobs=False)
    with pytest.raises(ConfigContractError, match="use_chunked_grpo_logprobs"):
        validate_cispo_config(bad_no_chunked)


def test_resolve_docker_image_for_gpu_selects_blackwell_or_hopper() -> None:
    assert resolve_docker_image_for_gpu("L40S", "l40s-24c-kn.4") == "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    assert resolve_docker_image_for_gpu("A100 SXM4", "a100-16-210-800-generic.2") == "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    assert resolve_docker_image_for_gpu("RTX PRO 6000 WE", "rtxpro6000-12-100-1500-nr.2") == "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    assert resolve_docker_image_for_gpu("H200", "h200-node.2") == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    assert resolve_docker_image_for_gpu("H100 SXM5", "h100-sxm.2") == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def test_4x_l40s_topology_uses_2rank_fsdp2_tp2_vllm_and_16_gens_per_step(tmp_path: Path) -> None:
    topo = resolve_topology("4x_l40s_48gb")
    assert topo == TOPOLOGY_4X_L40S_48GB
    assert topo.gpu_count == 4
    assert topo.trainer_gpus == "0,1"
    assert topo.vllm_gpus == "2,3"
    assert topo.trainer_world_size == 2
    assert topo.vllm_tp_size == 2
    assert topo.vllm_gpu_memory_utilization == pytest.approx(0.85)

    paths = WorkPaths(tmp_path / "work")
    spec = CispoRunSpec(paths=paths, topology=topo.name)
    cfg = build_cispo_config(spec)
    # 2 trainer ranks * 1 per_device * 8 ga = 16 gens/step (2 prompts x 8 gens), divisible by num_generations=8.
    assert cfg["per_device_train_batch_size"] == 1
    assert cfg["gradient_accumulation_steps"] == 8
    assert (cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]) % cfg["num_generations"] == 0
    assert topo.trainer_world_size * cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] == 16

    cmds = build_remote_stage_commands(paths, topology=topo)
    assert "CUDA_VISIBLE_DEVICES=0,1" in cmds["train_cispo"]
    assert "torchrun --nproc_per_node=2" in cmds["train_cispo"]
    assert "CUDA_VISIBLE_DEVICES=2,3" in cmds["vllm_serve"]
    assert "--tensor-parallel-size 2" in cmds["vllm_serve"]
    assert "--gpu-memory-utilization 0.85" in cmds["vllm_serve"]
    assert "--config-format mistral" in cmds["vllm_serve"]
    assert "--return-tokens-as-token-ids" in cmds["vllm_serve"]
    assert "--logprobs-mode processed_logprobs" in cmds["vllm_serve"]
    assert "--weight-transfer-config" in cmds["vllm_serve"]


def test_cloudrift_port_forwarded_ssh_for_no_public_ip_dc() -> None:
    # Rent payload with with_public_ip=False must request port 22 forwarding.
    payload = CloudRiftClient.build_rent_payload(
        instance_type="l40s-24c-kn.4",
        datacenter="ap-east-tw-kn-2",
        ssh_key_id="key-1",
        with_public_ip=False,
    )
    assert payload["data"]["with_public_ip"] is False
    assert "22" in payload["data"]["config"]["VirtualMachine"]["ports"]

    # Port mappings: both [22, ext] and [ext, 22] orderings resolve to ext port!
    host1, port1 = extract_ssh_endpoint({"host_address": "198.51.100.7", "port_mappings": [[22, 31422], [8000, 31800]]})
    assert (host1, port1) == ("198.51.100.7", 31422)

    host2, port2 = extract_ssh_endpoint({"host_address": "198.51.100.8", "port_mappings": [[41022, 22]]})
    assert (host2, port2) == ("198.51.100.8", 41022)

    # Instructions fallback when host_address is absent on shared-IP VM.
    tmpl = list(b"ssh -p {ssh_port} ubuntu@{ssh_host}")
    host3, port3 = extract_ssh_endpoint(
        {
            "host_address": None,
            "port_mappings": None,
            "instructions": {
                "instructions_template": tmpl,
                "placeholder_values": [["ssh_host", "203.0.113.55"], ["ssh_port", "39022"]],
            },
        }
    )
    assert (host3, port3) == ("203.0.113.55", 39022)

    # wait_for_ssh uses extracted forwarded port instead of hardcoded 22.
    probed: list[tuple[str, int]] = []

    def transport(url: str, _headers: dict[str, str], _body: dict[str, Any]) -> dict[str, Any]:
        assert url.endswith("/instances/list")
        return {
            "version": "~upcoming",
            "data": {
                "instances": [
                    {
                        "id": "inst-nat",
                        "status": "Active",
                        "host_address": "198.51.100.7",
                        "port_mappings": [[31422, 22]],
                        "virtual_machines": [{"login_info": {"Username": {"username": "ubuntu"}}}],
                    }
                ]
            },
        }

    def fake_probe(host: str, port: int, _timeout: float) -> bool:
        probed.append((host, port))
        return True

    client = CloudRiftClient(api_key="test-key", transport=transport)
    target = client.wait_for_ssh("inst-nat", timeout_s=5.0, poll_interval_s=0.01, tcp_probe=fake_probe, sleep_fn=lambda _: None)
    assert target == SshTarget(instance_id="inst-nat", host="198.51.100.7", port=31422, username="ubuntu", status="Active")
    assert probed == [("198.51.100.7", 31422)]

    # Fail fast when a VM is Active+Running+ready=True with no host_address, port_mappings, or instructions.
    def no_inbound_transport(_url: str, _headers: dict[str, str], _body: dict[str, Any]) -> dict[str, Any]:
        return {
            "version": "~upcoming",
            "data": {
                "instances": [
                    {
                        "id": "inst-no-inbound",
                        "status": "Active",
                        "host_address": None,
                        "port_mappings": None,
                        "instructions": None,
                        "virtual_machines": [{"ready": True, "state": "Running"}],
                    }
                ]
            },
        }

    client2 = CloudRiftClient(api_key="test-key", transport=no_inbound_transport)
    with pytest.raises(RuntimeError, match="no inbound SSH endpoint"):
        client2.wait_for_ssh("inst-no-inbound", timeout_s=1.0, poll_interval_s=0.01, sleep_fn=lambda _: None)


def test_watchdog_formula_and_hard_10_dollar_cost_cap() -> None:
    # floor((10.0 / 2.60) * 3600) - 300 = 13846 - 300 = 13546s
    assert compute_watchdog_seconds(max_cost_usd=10.0, hourly_usd=2.60) == 13546
    # floor((10.0 / 2.68) * 3600) - 300 = 13432 - 300 = 13132s
    assert compute_watchdog_seconds(max_cost_usd=10.0, hourly_usd=2.68) == 13132

    # Baseten proxy avoids double /v1/v1 when client base_url ends with /v1.
    proxy = BasetenRateLimitProxy(api_key="dummy-key")
    assert proxy._resolve_upstream_url("/v1/chat/completions") == "https://inference.baseten.co/v1/chat/completions"
    assert proxy._resolve_upstream_url("/chat/completions") == "https://inference.baseten.co/v1/chat/completions"

    with pytest.raises(ConfigContractError, match="10"):
        run_dry_run(CispoRunSpec(paths=WorkPaths("/work")), max_cost_usd=15.0)
    with pytest.raises(ConfigContractError, match="cost"):
        run_dry_run(CispoRunSpec(paths=WorkPaths("/work")), max_cost_usd=0.0)


def test_offer_priority_prefers_2x_rtxpro6000_then_a100_then_h200_and_dry_run_both_profiles(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gb = 1024**3
    h200 = GpuOffer("H200", "NVIDIA", "h200.2", 2, 141.0, 64, 256.0, 1500.0, 7.00, 1, {"eu-1": 1}, {"eu-1": []})
    a100 = GpuOffer("A100 SXM4", "NVIDIA", "a100.2", 2, 80.0, 32, 210.0, 800.0, 2.10, 1, {"us-1": 1}, {"us-1": []})
    rtx6k = GpuOffer("RTX PRO 6000 WE", "NVIDIA", "rtxpro6000.2", 2, 96.0, 24, 100.0, 1500.0, 2.58, 1, {"us-2": 1}, {"us-2": []})
    assert pick_priority_2x_offer([h200, a100, rtx6k]) == rtx6k
    assert pick_priority_2x_offer([h200, a100]) == a100
    assert pick_priority_2x_offer([h200]) == h200
    assert pick_priority_2x_offer([]) is None
    assert gb > 0

    # CLI --dry-run succeeds for BOTH 2x_80gb and 4x_l40s_48gb topologies!
    rc2 = run_cispo_main(["--dry-run", "--topology", "2x_80gb", "--work-dir", str(tmp_path / "w2")])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["status"] == "DRY RUN OK"
    assert out2["topology"] == "2x_80gb"
    assert out2["max_cost_usd"] == pytest.approx(10.0)
    assert out2["docker_trainer_image"] == "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

    rc4 = run_cispo_main(["--dry-run", "--topology", "4x_l40s_48gb", "--work-dir", str(tmp_path / "w4")])
    assert rc4 == 0
    out4 = json.loads(capsys.readouterr().out)
    assert out4["status"] == "DRY RUN OK"
    assert out4["topology"] == "4x_l40s_48gb"
    assert out4["cloudrift_rent_payload"]["data"]["with_public_ip"] is False
    assert "torchrun --nproc_per_node=2" in out4["remote_stages"]["train_cispo"]
    assert "--tensor-parallel-size 2" in out4["remote_stages"]["vllm_serve"]
    assert out4["watchdog_seconds"] == 13546


# ---------------------------------------------------------------------------
# 7. Phase 1 TDD: pub_ip column, cloudinit mode, 4 kill switches, signals & reaper
# ---------------------------------------------------------------------------


def test_availability_report_includes_pub_ip_column_from_public_ips_by_dc() -> None:
    l40s = GpuOffer(
        brand_short="L40S",
        manufacturer="NVIDIA",
        variant_name="l40s-24c-kn.4",
        gpu_count=4,
        vram_per_gpu_gb=48.0,
        cpu_count=96,
        dram_gb=384.0,
        disk_gb=1200.0,
        cost_per_hour_usd=2.60,
        available_nodes=2,
        available_nodes_per_dc={"ap-east-tw-kn-2": 2},
        volume_types_per_dc={"ap-east-tw-kn-2": []},
        ip_availability_per_dc={"ap-east-tw-kn-2": {"public_ips": False}},
    )
    rtx = GpuOffer(
        brand_short="RTX PRO 6000 WE",
        manufacturer="NVIDIA",
        variant_name="rtxpro6000.2",
        gpu_count=2,
        vram_per_gpu_gb=96.0,
        cpu_count=24,
        dram_gb=100.0,
        disk_gb=1500.0,
        cost_per_hour_usd=2.68,
        available_nodes=1,
        available_nodes_per_dc={"us-east-1": 1},
        volume_types_per_dc={"us-east-1": ["nvme"]},
        ip_availability_per_dc={"us-east-1": {"public_ips": True}},
    )
    assert l40s.public_ips_by_dc == {"ap-east-tw-kn-2": False}
    assert rtx.public_ips_by_dc == {"us-east-1": True}

    report = _format_availability_report([l40s, rtx], active_instances=[], ssh_keys=[])
    assert "pub_ip=" in report
    assert "ap-east-tw-kn-2" in report and "False" in report
    assert "us-east-1" in report and "True" in report


def test_execution_mode_auto_always_selects_ssh_and_explicit_cloudinit_stays_available() -> None:
    assert resolve_execution_mode("auto", with_public_ip=False) == "ssh"
    assert resolve_execution_mode("auto", with_public_ip=True) == "ssh"
    assert resolve_execution_mode("cloudinit", with_public_ip=True) == "cloudinit"
    assert resolve_execution_mode("cloudinit", with_public_ip=False) == "cloudinit"
    assert resolve_execution_mode("ssh", with_public_ip=False) == "ssh"
    with pytest.raises(ConfigContractError, match="execution_mode"):
        resolve_execution_mode("bogus", with_public_ip=True)


def test_cloudinit_yaml_valid_under_60kib_and_merges_with_ubuntu_base() -> None:
    ref = CloudInitBundleRef(
        repo_id="livingweights/appworld-ul-evals",
        repo_type="dataset",
        bundle_prefix="v5_from_base/cispo_v5_r64_v2/bundle",
        live_prefix="v5_from_base/cispo_v5_r64_v2/live",
        bundle_sha256="a" * 64,
        yaml_sha256="b" * 64,
        pipeline_sha256="c" * 64,
    )
    user_data = build_cloudinit_user_data(
        run_id="run-test-123",
        secrets_env="HF_TOKEN=dummy_hf\nBASETEN_API_KEY=dummy_bt\n",
        bundle_ref=ref,
        work_dir=WorkPaths("/work").work_dir,
    )
    assert user_data.startswith("#cloud-config\n")
    raw_bytes = user_data.encode("utf-8")
    assert len(raw_bytes) <= CLOUDINIT_MAX_BYTES < 64 * 1024

    parsed = yaml.safe_load(user_data)
    assert isinstance(parsed, dict)
    write_files = {item["path"]: item for item in parsed["write_files"]}
    assert "/root/.halo_secrets.env" in write_files
    assert write_files["/root/.halo_secrets.env"]["permissions"] == "0600"
    assert "/usr/local/bin/halo_cloudinit_entry.sh" in write_files
    assert write_files["/usr/local/bin/halo_cloudinit_entry.sh"]["permissions"] == "0700"

    entry_item = write_files["/usr/local/bin/halo_cloudinit_entry.sh"]
    entry_script = (
        base64.b64decode(entry_item["content"]).decode("utf-8")
        if entry_item.get("encoding") == "b64"
        else entry_item["content"]
    )
    assert "run-test-123" in entry_script
    assert "booted" in entry_script
    assert "status.json" in entry_script
    assert "a" * 64 in entry_script
    assert "trap " in entry_script

    runcmd_str = json.dumps(parsed["runcmd"])
    assert "nohup" in runcmd_str
    assert "/usr/local/bin/halo_cloudinit_entry.sh" in runcmd_str
    assert "/var/log/halo_cloudinit.log" in runcmd_str

    # Must also parse cleanly if concatenated onto CloudRift's ubuntu-base.cloudinit.
    ubuntu_base = (
        "#cloud-config\nmanage_etc_hosts: true\nhostname: vm-1\nusers:\n- name: ubuntu\nruncmd:\n  \n"
    )
    merged = yaml.safe_load(ubuntu_base + "\n" + user_data)
    assert "write_files" in merged and "runcmd" in merged


def test_secret_free_bundle_tarball_rejects_leaked_secrets_and_private_repo_check(tmp_path: Path) -> None:
    proj = tmp_path / "projects" / "appworld_ul"
    proj.mkdir(parents=True)
    (proj / "clean.py").write_text("VALUE = 42\n", encoding="utf-8")
    (proj / ".env.secrets").write_text("HF_TOKEN=should_be_skipped\n", encoding="utf-8")

    tar_bytes, sha = build_secret_free_bundle_tarball(tmp_path, forbidden_values=("super-secret-value-99",))
    assert len(sha) == 64
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        names = tf.getnames()
        assert "projects/appworld_ul/clean.py" in names
        assert not any(".env" in n for n in names)

    # Inject a secret into a tracked source file -> must raise ConfigContractError!
    fake_tok = "hf_" + ("x" * 24)
    (proj / "leak.py").write_text(f'TOKEN = "{fake_tok}"\n', encoding="utf-8")
    with pytest.raises(ConfigContractError, match="secret"):
        build_secret_free_bundle_tarball(tmp_path)

    # upload_cloudinit_bundle_to_hf refuses non-private HF repos!
    class _FakeRepoInfo:
        def __init__(self, private: bool) -> None:
            self.private = private

    class _FakeHfApi:
        def __init__(self, private: bool) -> None:
            self._private = private
            self.uploads: list[tuple[str, str]] = []

        def repo_info(self, repo_id: str, *, repo_type: str = "dataset") -> _FakeRepoInfo:
            return _FakeRepoInfo(self._private)

        def upload_file(self, *, path_or_fileobj: Any, path_in_repo: str, repo_id: str, repo_type: str, commit_message: str) -> None:
            self.uploads.append((repo_id, path_in_repo))

    (proj / "leak.py").unlink()
    with pytest.raises(ConfigContractError, match="private"):
        upload_cloudinit_bundle_to_hf(
            hf_api=_FakeHfApi(private=False),
            repo_root=tmp_path,
            evals_repo="livingweights/appworld-ul-evals",
            bundle_prefix="v5_from_base/cispo_v5_r64_v2/bundle",
            live_prefix="v5_from_base/cispo_v5_r64_v2/live",
            yaml_text="loss_type: cispo\n",
            pipeline_script="#!/usr/bin/env bash\necho ok\n",
        )

    private_api = _FakeHfApi(private=True)
    ref = upload_cloudinit_bundle_to_hf(
        hf_api=private_api,
        repo_root=tmp_path,
        evals_repo="livingweights/appworld-ul-evals",
        bundle_prefix="v5_from_base/cispo_v5_r64_v2/bundle",
        live_prefix="v5_from_base/cispo_v5_r64_v2/live",
        yaml_text="loss_type: cispo\n",
        pipeline_script="#!/usr/bin/env bash\necho ok\n",
    )
    uploaded_paths = [p for _, p in private_api.uploads]
    assert f"{ref.bundle_prefix}/project_bundle.tar.gz" in uploaded_paths
    assert f"{ref.bundle_prefix}/cispo_v5_r64_v2.yaml" in uploaded_paths
    assert f"{ref.bundle_prefix}/host_pipeline.sh" in uploaded_paths


class _FakeCloudInitClient:
    """In-memory CloudRift client for testing cloudinit monitor, kill switches, and max_attempts=1."""

    def __init__(self, *, hourly_usd: float = 2.60) -> None:
        self.hourly_usd = hourly_usd
        self.rent_calls = 0
        self.terminated: list[str] = []
        self.active_ids: set[str] = set()
        self.last_rent_kwargs: dict[str, Any] = {}

    def find_available_gpus(self, **_kwargs: Any) -> list[GpuOffer]:
        return [
            GpuOffer(
                brand_short="L40S",
                manufacturer="NVIDIA",
                variant_name="l40s-24c-kn.4",
                gpu_count=4,
                vram_per_gpu_gb=48.0,
                cpu_count=96,
                dram_gb=384.0,
                disk_gb=1200.0,
                cost_per_hour_usd=self.hourly_usd,
                available_nodes=2,
                available_nodes_per_dc={"ap-east-tw-kn-2": 2},
                volume_types_per_dc={"ap-east-tw-kn-2": []},
                ip_availability_per_dc={"ap-east-tw-kn-2": {"public_ips": False}},
            )
        ]

    def list_ssh_keys(self) -> list[dict[str, Any]]:
        return [{"id": "key-1", "name": "bhagwat-key"}]

    def rent_instance(self, **kwargs: Any) -> str:
        if self.rent_calls >= 1:
            raise RuntimeError("max_attempts=1 circuit breaker tripped")
        self.rent_calls += 1
        self.last_rent_kwargs = kwargs
        iid = f"inst-ci-{self.rent_calls}"
        self.active_ids.add(iid)
        return iid

    def get_instance(self, instance_id: str) -> dict[str, Any] | None:
        if instance_id in self.active_ids:
            return {"id": instance_id, "status": "Active"}
        return {"id": instance_id, "status": "Inactive"}

    def list_active_instances(self, **_kwargs: Any) -> list[dict[str, Any]]:
        return [{"id": iid, "status": "Active"} for iid in sorted(self.active_ids)]

    def terminate_instance(self, instance_id: str, **_kwargs: Any) -> None:
        self.terminated.append(instance_id)
        self.active_ids.discard(instance_id)

    def terminate_and_verify(self, instance_id: str, **_kwargs: Any) -> list[dict[str, Any]]:
        self.terminate_instance(instance_id)
        return self.list_active_instances()


@pytest.mark.parametrize("terminal_stage,expected_rc", [("done", 0), ("failed", 1)])
def test_cloudinit_kill_switch_1_done_and_failed_and_ignores_stale_run_id(
    terminal_stage: str, expected_rc: int
) -> None:
    client = _FakeCloudInitClient()
    iid = client.rent_instance()
    now = [0.0]

    def clock() -> float:
        return now[0]

    def sleep(dt: float) -> None:
        now[0] += dt

    # Poll 1: stale run_id with stage="done" MUST be ignored!
    # Poll 2: matching run_id with stage="booted"
    # Poll 3: matching run_id with stage=terminal_stage
    statuses = iter(
        [
            {"run_id": "old-run-999", "stage": "done", "updated_at": 100.0, "exit_code": 0},
            {"run_id": "cur-run-1", "stage": "booted", "updated_at": 200.0},
            {"run_id": "cur-run-1", "stage": terminal_stage, "updated_at": 260.0, "exit_code": expected_rc},
        ]
    )
    res = monitor_cloudinit_run(
        client=client,  # type: ignore[arg-type]
        instance_id=iid,
        run_id="cur-run-1",
        hourly_usd=2.60,
        max_cost_usd=10.0,
        fetch_status=lambda: next(statuses),
        poll_interval_s=30.0,
        clock_fn=clock,
        sleep_fn=sleep,
    )
    assert res["kill_reason"] == f"stage_{terminal_stage}"
    assert res["train_rc"] == expected_rc
    assert now[0] == pytest.approx(60.0)


def test_cloudinit_kill_switch_2_boot_deadman_480s_ignores_stale_run_id() -> None:
    client = _FakeCloudInitClient()
    iid = client.rent_instance()
    now = [0.0]

    # Always returns a status from an OLD run_id -> must NOT count as booted -> trips 480s deadman!
    res = monitor_cloudinit_run(
        client=client,  # type: ignore[arg-type]
        instance_id=iid,
        run_id="fresh-run-2",
        hourly_usd=2.60,
        max_cost_usd=10.0,
        fetch_status=lambda: {"run_id": "stale-run-0", "stage": "booted", "updated_at": now[0]},
        boot_deadman_s=480.0,
        poll_interval_s=30.0,
        clock_fn=lambda: now[0],
        sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
    )
    assert res["kill_reason"] == "boot_deadman"
    assert now[0] >= 480.0
    assert now[0] <= 510.0


def test_cloudinit_kill_switch_3_stale_heartbeat_900s() -> None:
    client = _FakeCloudInitClient()
    iid = client.rent_instance()
    now = [0.0]

    # Boots at t=30 with updated_at=1000, then updated_at never advances -> trips 900s stale kill switch!
    def fetch() -> dict[str, Any] | None:
        if now[0] < 30.0:
            return None
        return {"run_id": "run-3", "stage": "running_pipeline", "updated_at": 1000.0}

    res = monitor_cloudinit_run(
        client=client,  # type: ignore[arg-type]
        instance_id=iid,
        run_id="run-3",
        hourly_usd=2.60,
        max_cost_usd=10.0,
        fetch_status=fetch,
        stale_heartbeat_s=900.0,
        poll_interval_s=30.0,
        clock_fn=lambda: now[0],
        sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
    )
    assert res["kill_reason"] == "stale_heartbeat"
    assert now[0] >= 930.0
    assert now[0] <= 960.0


def test_cloudinit_kill_switch_4_hard_cost_cap_10_usd() -> None:
    client = _FakeCloudInitClient(hourly_usd=2.60)
    iid = client.rent_instance()
    now = [0.0]

    # Heartbeat keeps advancing cleanly, but wall-clock reaches compute_watchdog_seconds(10.0, 2.60) == 13546s!
    res = monitor_cloudinit_run(
        client=client,  # type: ignore[arg-type]
        instance_id=iid,
        run_id="run-4",
        hourly_usd=2.60,
        max_cost_usd=10.0,
        fetch_status=lambda: {"run_id": "run-4", "stage": "running_pipeline", "updated_at": now[0]},
        poll_interval_s=30.0,
        clock_fn=lambda: now[0],
        sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
    )
    assert res["kill_reason"] == "cost_cap"
    assert now[0] >= 13546.0
    assert now[0] < (10.0 / 2.60) * 3600.0


def test_run_live_cloudinit_terminates_verifies_empty_obeys_max_attempts_1_and_cleans_active_run_json(
    tmp_path: Path,
) -> None:
    client = _FakeCloudInitClient()
    active_run_path = tmp_path / "active_run.json"
    observed_active_run: dict[str, Any] = {}

    def fake_uploader(**_kwargs: Any) -> CloudInitBundleRef:
        return CloudInitBundleRef(
            repo_id="livingweights/appworld-ul-evals",
            repo_type="dataset",
            bundle_prefix="v5_from_base/cispo_v5_r64_v2/bundle",
            live_prefix="v5_from_base/cispo_v5_r64_v2/live",
            bundle_sha256="a" * 64,
            yaml_sha256="b" * 64,
            pipeline_sha256="c" * 64,
        )

    def fake_monitor(**kwargs: Any) -> dict[str, Any]:
        # active_run.json MUST already exist on disk while monitoring!
        assert active_run_path.is_file()
        observed_active_run.update(json.loads(active_run_path.read_text(encoding="utf-8")))
        return {"kill_reason": "stage_failed", "train_rc": 1, "eval_ran": False}

    report = run_live(
        spec=CispoRunSpec(paths=WorkPaths("/work"), topology="4x_l40s_48gb"),
        client=client,  # type: ignore[arg-type]
        execution_mode="cloudinit",
        active_run_path=active_run_path,
        spawn_reaper=False,
        secrets_env_override="HF_TOKEN=dummy_hf\nBASETEN_API_KEY=dummy_bt\n",
        bundle_uploader=fake_uploader,
        cloudinit_monitor=fake_monitor,
        cost_out=tmp_path / "cost.json",
    )
    assert client.rent_calls == 1
    assert client.terminated == ["inst-ci-1"]
    assert client.list_active_instances() == []
    assert report["execution_mode"] == "cloudinit"
    assert report["terminated"] is True
    assert report["kill_reason"] == "stage_failed"
    assert observed_active_run["instance_id"] == "inst-ci-1"
    assert observed_active_run["hourly_usd"] == pytest.approx(2.60)
    assert observed_active_run["max_cost_usd"] == pytest.approx(10.0)
    assert observed_active_run["run_id"]
    assert isinstance(observed_active_run["pid"], int)
    # Removed only after terminate_and_verify succeeds.
    assert not active_run_path.exists()


def test_run_live_sigterm_triggers_terminate_and_verify_and_removes_active_run_json(tmp_path: Path) -> None:
    client = _FakeCloudInitClient()
    active_run_path = tmp_path / "active_run.json"

    def fake_uploader(**_kwargs: Any) -> CloudInitBundleRef:
        return CloudInitBundleRef(
            repo_id="livingweights/appworld-ul-evals",
            repo_type="dataset",
            bundle_prefix="v5/bundle",
            live_prefix="v5/live",
            bundle_sha256="a" * 64,
            yaml_sha256="b" * 64,
            pipeline_sha256="c" * 64,
        )

    def send_sigterm_during_monitor(**_kwargs: Any) -> dict[str, Any]:
        assert active_run_path.is_file()
        os.kill(os.getpid(), signal.SIGTERM)
        return {"kill_reason": "unreachable", "train_rc": 0}

    with pytest.raises(SystemExit) as excinfo:
        run_live(
            spec=CispoRunSpec(paths=WorkPaths("/work"), topology="4x_l40s_48gb"),
            client=client,  # type: ignore[arg-type]
            execution_mode="cloudinit",
            active_run_path=active_run_path,
            spawn_reaper=False,
            secrets_env_override="HF_TOKEN=dummy_hf\nBASETEN_API_KEY=dummy_bt\n",
            bundle_uploader=fake_uploader,
            cloudinit_monitor=send_sigterm_during_monitor,
        )
    assert excinfo.value.code == 143
    assert client.terminated == ["inst-ci-1"]
    assert client.list_active_instances() == []
    assert not active_run_path.exists()


def test_independent_reaper_terminates_on_dead_parent_or_deadline_and_exits_when_cleaned(tmp_path: Path) -> None:
    # Case 1: Parent PID dies (e.g. SIGKILL) -> reaper terminates VM and deletes active_run.json.
    client1 = _FakeCloudInitClient()
    iid1 = client1.rent_instance()
    ar1 = tmp_path / "active_run_1.json"
    ar1.write_text(
        json.dumps(
            {
                "instance_id": iid1,
                "hourly_usd": 2.60,
                "max_cost_usd": 10.0,
                "started_at": 1000.0,
                "run_id": "r-dead-parent",
                "pid": 999999,
            }
        ),
        encoding="utf-8",
    )
    reason1 = run_reaper_loop(
        active_run_path=ar1,
        client=client1,  # type: ignore[arg-type]
        pid_alive_fn=lambda _pid: False,
        clock_fn=lambda: 1010.0,
        sleep_fn=lambda _dt: None,
        fetch_status=lambda: None,
    )
    assert reason1 == "parent_dead"
    assert client1.terminated == [iid1]
    assert client1.list_active_instances() == []
    assert not ar1.exists()

    # Case 2: Parent alive, but hard wall-clock deadline exceeded -> reaper terminates VM!
    client2 = _FakeCloudInitClient()
    iid2 = client2.rent_instance()
    ar2 = tmp_path / "active_run_2.json"
    ar2.write_text(
        json.dumps(
            {
                "instance_id": iid2,
                "hourly_usd": 2.60,
                "max_cost_usd": 10.0,
                "started_at": 1000.0,
                "run_id": "r-deadline",
                "pid": 12345,
            }
        ),
        encoding="utf-8",
    )
    reason2 = run_reaper_loop(
        active_run_path=ar2,
        client=client2,  # type: ignore[arg-type]
        pid_alive_fn=lambda _pid: True,
        clock_fn=lambda: 1000.0 + 13546.0 + 5.0,
        sleep_fn=lambda _dt: None,
        fetch_status=lambda: None,
    )
    assert reason2 == "deadline_exceeded"
    assert client2.terminated == [iid2]
    assert not ar2.exists()

    # Case 3: active_run.json removed by parent -> reaper exits cleanly without terminating!
    client3 = _FakeCloudInitClient()
    ar3 = tmp_path / "active_run_gone.json"
    reason3 = run_reaper_loop(
        active_run_path=ar3,
        client=client3,  # type: ignore[arg-type]
        pid_alive_fn=lambda _pid: True,
        clock_fn=lambda: 1000.0,
        sleep_fn=lambda _dt: None,
        fetch_status=lambda: None,
    )
    assert reason3 == "cleaned_up"
    assert client3.terminated == []

    # Case 4: HF live/status.json reports terminal stage and parent hasn't cleaned up past grace -> reaper terminates!
    client4 = _FakeCloudInitClient()
    iid4 = client4.rent_instance()
    ar4 = tmp_path / "active_run_4.json"
    ar4.write_text(
        json.dumps(
            {
                "instance_id": iid4,
                "hourly_usd": 2.60,
                "max_cost_usd": 10.0,
                "started_at": 1000.0,
                "run_id": "r-hf-term",
                "pid": 12345,
            }
        ),
        encoding="utf-8",
    )
    t = [1010.0]
    reason4 = run_reaper_loop(
        active_run_path=ar4,
        client=client4,  # type: ignore[arg-type]
        poll_interval_s=30.0,
        terminal_grace_s=60.0,
        pid_alive_fn=lambda _pid: True,
        clock_fn=lambda: t[0],
        sleep_fn=lambda dt: t.__setitem__(0, t[0] + dt),
        fetch_status=lambda: {"run_id": "r-hf-term", "stage": "done", "updated_at": 1005.0},
    )
    assert reason4 == "hf_terminal_done"
    assert client4.terminated == [iid4]
    assert not ar4.exists()


def test_cli_dry_run_supports_both_ssh_and_cloudinit_execution_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_ssh = run_cispo_main(
        ["--dry-run", "--topology", "2x_80gb", "--execution-mode", "ssh", "--work-dir", str(tmp_path / "w_ssh")]
    )
    assert rc_ssh == 0
    out_ssh = json.loads(capsys.readouterr().out)
    assert out_ssh["execution_mode"] == "ssh"
    assert "cloudinit_user_data" not in out_ssh["cloudrift_rent_payload"]["data"]["config"]["VirtualMachine"]

    rc_ci = run_cispo_main(
        [
            "--dry-run",
            "--topology",
            "4x_l40s_48gb",
            "--execution-mode",
            "cloudinit",
            "--work-dir",
            str(tmp_path / "w_ci"),
        ]
    )
    assert rc_ci == 0
    out_ci = json.loads(capsys.readouterr().out)
    assert out_ci["execution_mode"] == "cloudinit"
    assert out_ci["cloudinit_valid"] is True
    assert 0 < out_ci["cloudinit_bytes"] <= CLOUDINIT_MAX_BYTES
    vm_cfg = out_ci["cloudrift_rent_payload"]["data"]["config"]["VirtualMachine"]
    assert vm_cfg["cloudinit_user_data"].startswith("#cloud-config\n")


# ---------------------------------------------------------------------------
# 8. Live-SSH port-forwarding fix: mask, wait_for_ssh, scp/ssh, Docker flags
# ---------------------------------------------------------------------------


def test_cloudrift_instances_list_always_passes_connection_hardware_usage_mask() -> None:
    expected_mask = {
        "with_connection_info": True,
        "with_hardware_info": True,
        "with_usage_info": True,
    }
    seen_bodies: list[dict[str, Any]] = []

    def transport(url: str, _headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        assert url.endswith("/instances/list")
        seen_bodies.append(body)
        return {"version": "~upcoming", "data": {"instances": [{"id": "inst-1", "status": "Active"}]}}

    client = CloudRiftClient(api_key="test-key", transport=transport)
    assert client.get_instance("inst-1") is not None
    assert len(client.list_active_instances()) == 1
    assert len(seen_bodies) == 2
    for payload in seen_bodies:
        assert payload["data"]["mask"] == expected_mask


def test_wait_for_ssh_no_public_ip_waits_for_port_mapping_and_vm_ready_before_probing() -> None:
    polls = iter(
        [
            # +3s: host_address populated, port_mappings empty -> must NOT probe port 22!
            {
                "id": "inst-l40s",
                "status": "Active",
                "host_address": "118.163.199.138",
                "port_mappings": [],
                "virtual_machines": [{"ready": False, "state": "Booting", "login_info": {"Username": {"username": "riftuser"}}}],
            },
            # +25s: port_mappings populated, vm not ready yet -> must NOT probe yet!
            {
                "id": "inst-l40s",
                "status": "Active",
                "host_address": "118.163.199.138",
                "port_mappings": [[22, 39122]],
                "virtual_machines": [{"ready": False, "state": "Starting", "login_info": {"Username": {"username": "riftuser"}}}],
            },
            # +41s: port_mappings has port 22 AND virtual_machines[0].ready is True -> probe mapped port!
            {
                "id": "inst-l40s",
                "status": "Active",
                "host_address": "118.163.199.138",
                "port_mappings": [[22, 39122]],
                "virtual_machines": [{"ready": True, "state": "Running", "login_info": {"Username": {"username": "riftuser"}}}],
            },
        ]
    )
    probed: list[tuple[str, int]] = []

    def transport(url: str, _headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        assert url.endswith("/instances/list")
        assert body["data"]["mask"]["with_connection_info"] is True
        return {"version": "~upcoming", "data": {"instances": [next(polls)]}}

    def fake_probe(host: str, port: int, _timeout: float) -> bool:
        probed.append((host, port))
        return True

    client = CloudRiftClient(api_key="test-key", transport=transport)
    target = client.wait_for_ssh(
        "inst-l40s",
        with_public_ip=False,
        timeout_s=10.0,
        poll_interval_s=0.01,
        tcp_probe=fake_probe,
        sleep_fn=lambda _: None,
    )
    assert probed == [("118.163.199.138", 39122)]
    assert target == SshTarget(
        instance_id="inst-l40s",
        host="118.163.199.138",
        port=39122,
        username="riftuser",
        status="Active",
    )


def test_ssh_and_scp_commands_use_forwarded_port_and_username() -> None:
    target = SshTarget(
        instance_id="inst-l40s",
        host="118.163.199.138",
        port=39122,
        username="riftuser",
        status="Active",
    )
    ssh = _ssh_cmd(target, "echo ok")
    assert ssh[ssh.index("-p") + 1] == "39122"
    assert "riftuser@118.163.199.138" in ssh
    assert ssh[-1] == "echo ok"

    scp = _scp_cmd(target, "/tmp/local.yaml", "/work/train_cispo.yaml")
    assert scp[0] == "scp"
    assert scp[scp.index("-P") + 1] == "39122"
    assert "/tmp/local.yaml" in scp
    assert "riftuser@118.163.199.138:/work/train_cispo.yaml" in scp


def test_host_docker_pipeline_script_4x_l40s_has_ipc_shm_expandable_segments_and_vllm_pin() -> None:
    script = build_host_docker_pipeline_script(
        paths=WorkPaths("/work"),
        topology=TOPOLOGY_4X_L40S_48GB,
        trainer_image=resolve_docker_image_for_gpu("L40S", "l40s-24c-kn.4"),
        watchdog_seconds=12850,
    )
    assert "public.ecr.aws/whitecircle/halo:blackwell-1.3.0" in script
    assert "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0" in script
    assert "--gpu-memory-utilization 0.85" in script
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in script
    # Both halo-trainer and halo-vllm containers must have --network=host, --ipc=host, and --shm-size=64g.
    trainer_line = next(line for line in script.splitlines() if "docker run -d --name halo-trainer" in line)
    vllm_line = next(line for line in script.splitlines() if "docker run -d --name halo-vllm " in line)
    for line in (trainer_line, vllm_line):
        assert "--network=host" in line
        assert "--ipc=host" in line
        assert "--shm-size=64g" in line


def test_run_live_auto_on_no_public_ip_4x_l40s_uses_ssh_mode_and_passes_with_public_ip_false(tmp_path: Path) -> None:
    client = _FakeCloudInitClient()
    wait_calls: list[dict[str, Any]] = []

    def fake_wait_for_ssh(instance_id: str, **kwargs: Any) -> SshTarget:
        wait_calls.append({"instance_id": instance_id, **kwargs})
        return SshTarget(instance_id=instance_id, host="118.163.199.138", port=39122, username="riftuser", status="Active")

    client.wait_for_ssh = fake_wait_for_ssh  # type: ignore[attr-defined]
    ran_targets: list[SshTarget] = []

    def fake_exec(target: SshTarget, _spec: CispoRunSpec) -> dict[str, Any]:
        ran_targets.append(target)
        return {"train_rc": 0, "eval_ran": True}

    report = run_live(
        spec=CispoRunSpec(paths=WorkPaths("/work"), topology="4x_l40s_48gb"),
        client=client,  # type: ignore[arg-type]
        execution_mode="auto",
        remote_executor=fake_exec,
        active_run_path=tmp_path / "active_run.json",
        spawn_reaper=False,
    )
    assert report["execution_mode"] == "ssh"
    assert report["with_public_ip"] is False
    assert wait_calls == [{"instance_id": "inst-ci-1", "with_public_ip": False}]
    assert ran_targets == [
        SshTarget(instance_id="inst-ci-1", host="118.163.199.138", port=39122, username="riftuser", status="Active")
    ]
    assert client.terminated == ["inst-ci-1"]
    assert client.list_active_instances() == []


# ---------------------------------------------------------------------------
# 9. Warm-boot volume, Mistral tokenizer-mode, cached image skip, finally logs
# ---------------------------------------------------------------------------


def test_build_rent_payload_with_boot_volume_sets_boot_volume_id_and_omits_image_url() -> None:
    vol_id = "cd055d0e-f5ce-11f1-bb53-cf7eccd7c0c8"
    payload = CloudRiftClient.build_rent_payload(
        instance_type="l40s-24c-kn.4",
        datacenter="ap-east-tw-kn-2",
        ssh_key_id="ssh-key-1",
        with_public_ip=False,
        boot_volume_id=vol_id,
    )
    data = payload["data"]
    assert data["boot_volume_id"] == vol_id
    vm_cfg = data["config"]["VirtualMachine"]
    assert "image_url" not in vm_cfg
    assert vm_cfg["ssh_key"] == {"ById": ["ssh-key-1"]}
    assert vm_cfg["ports"] == ["22"]
    assert "cloudinit_url" in vm_cfg

    volumes_resp = {
        "version": "~upcoming",
        "data": {
            "volumes": [
                {
                    "id": vol_id,
                    "status": "Available",
                    "updated_at": "2026-12-12T01:53:17Z",
                    "backend": {"Qemu": {"instance_type_name": "l40s-24c-kn", "variant_name": "4"}},
                }
            ]
        },
    }
    client = CloudRiftClient(api_key="test-key", transport=lambda _u, _h, _b: volumes_resp)
    assert client.find_available_boot_volume(vol_id) == vol_id
    assert client.find_available_boot_volume() == vol_id
    assert client.find_available_boot_volume("missing-vol") is None


def test_host_docker_pipeline_script_includes_tokenizer_mode_mistral_and_skips_cached_pull() -> None:
    script = build_host_docker_pipeline_script(
        paths=WorkPaths("/work"),
        topology=TOPOLOGY_4X_L40S_48GB,
        trainer_image=resolve_docker_image_for_gpu("L40S", "l40s-24c-kn.4"),
        watchdog_seconds=12000,
    )
    assert script.count("--config-format mistral --tokenizer-mode mistral") == 2
    assert "start_eval_vllm halo-vllm-eval0" in script and "start_eval_vllm halo-vllm-eval1" in script
    assert "--reasoning-parser" not in script
    assert "--tool-call-parser" not in script
    assert "--enable-auto-tool-choice" not in script
    assert 'sudo docker image inspect "$TRAINER_IMAGE"' in script
    assert 'sudo docker image inspect "$VLLM_IMAGE"' in script
    assert "prev_pipeline.log" in script


def test_ssh_remote_executor_fetches_logs_in_finally_on_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    target = SshTarget(
        instance_id="inst-l40s",
        host="118.163.199.138",
        port=39122,
        username="riftuser",
        status="Active",
    )
    log_dir = tmp_path / "logs"
    scp_fetched: list[str] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "scp":
            src = cmd[-2]
            dst = Path(cmd[-1])
            scp_fetched.append(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.endswith("pipeline.log"):
                dst.write_text("line1\nhalo-vllm exited early!\n", encoding="utf-8")
            elif src.endswith("vllm.log"):
                dst.write_text("ValueError: tokenizer error\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        remote_cmd = cmd[-1]
        if "test -f" in remote_cmd and "pipeline.done" in remote_cmd:
            return subprocess.CompletedProcess(cmd, 0, "1\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("projects.appworld_ul.scripts.cloud_runner.run_cispo._read_local_secrets_env", lambda: "HF_TOKEN=x\nBASETEN_API_KEY=y\n")
    monkeypatch.setattr("projects.appworld_ul.scripts.cloud_runner.run_cispo._upload_project_bundle", lambda _t, _w: None)
    monkeypatch.setattr("projects.appworld_ul.scripts.cloud_runner.run_cispo.subprocess.run", fake_run)

    res = _default_ssh_remote_executor(
        target,
        CispoRunSpec(paths=WorkPaths("/work"), topology="4x_l40s_48gb"),
        watchdog_seconds=300,
        poll_interval_s=0.01,
        local_log_dir=log_dir,
    )
    assert res["train_rc"] == 1
    assert any(src.endswith("/work/pipeline.log") for src in scp_fetched)
    assert any(src.endswith("/work/vllm.log") for src in scp_fetched)
    assert any(src.endswith("/work/prev_pipeline.log") for src in scp_fetched)
    stderr = capsys.readouterr().err
    assert "halo-vllm exited early!" in stderr
    assert "ValueError: tokenizer error" in stderr


def test_build_cispo_config_sets_fsdp_reshard_after_forward_only_for_4x_l40s() -> None:
    cfg_4x = build_cispo_config(CispoRunSpec(paths=WorkPaths("/work"), topology=TOPOLOGY_4X_L40S_48GB.name))
    cfg_2x = build_cispo_config(CispoRunSpec(paths=WorkPaths("/work"), topology="2x_80gb"))

    assert cfg_4x.get("fsdp_reshard_after_forward") is True
    assert "fsdp_reshard_after_backward" not in cfg_4x
    assert "fsdp_defer_grad_sync" not in cfg_4x
    assert not cfg_2x.get("fsdp_reshard_after_forward", False)


def test_host_pipeline_script_warm_disk_hygiene_rotates_stale_state_and_preserves_cache(tmp_path: Path) -> None:
    work = tmp_path / "work"
    # Cached warm-disk assets that MUST stay intact.
    for rel, content in (
        ("base_model/shard.safetensors", "base"),
        ("sft_adapter/adapter_config.json", "{}"),
        ("sft_merged/params.json", "{}"),
        ("tasks.jsonl", '{"id": 1}\n'),
        ("dev_ul_45.jsonl", '{"id": 2}\n'),
    ):
        fp = work / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")

    # Stale per-run state from an earlier warm-disk run.
    _write_fake_ckpt(work / "checkpoints" / "checkpoint-5")
    (work / "run.rc").write_text("0\n", encoding="utf-8")
    (work / "pipeline.done").write_text("0\n", encoding="utf-8")
    (work / "master.log").write_text("old master\n", encoding="utf-8")
    (work / "vllm.log").write_text("old vllm\n", encoding="utf-8")
    (work / "proxy.log").write_text("old proxy\n", encoding="utf-8")
    (work / "evals" / "checkpoint-5_seed0").mkdir(parents=True, exist_ok=True)
    (work / "evals" / "checkpoint-5_seed0" / "episodes.jsonl").write_text("{}\n", encoding="utf-8")
    (work / "folded_checkpoint-5").mkdir(parents=True, exist_ok=True)
    (work / "folded_checkpoint-5" / "params.json").write_text("{}\n", encoding="utf-8")

    script = build_host_docker_pipeline_script(
        paths=WorkPaths(work),
        topology=TOPOLOGY_4X_L40S_48GB,
        trainer_image=resolve_docker_image_for_gpu("L40S", "l40s-24c-kn.4"),
        watchdog_seconds=10500,
    )
    # Run the generated preamble up to Docker setup against our real tmp_path warm disk.
    preamble, sep, _ = script.partition("# 1. Ensure Docker")
    assert sep, "Expected '# 1. Ensure Docker' marker in generated host pipeline script"
    # Neutralize EXIT container cleanup trap for local host execution.
    preamble = preamble.replace("trap cleanup_containers EXIT", "")
    res = subprocess.run(["bash", "-c", preamble], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr

    # Fresh empty checkpoints dir + archived prior checkpoints.
    assert (work / "checkpoints").is_dir()
    assert list((work / "checkpoints").iterdir()) == []
    archived_ckpts = sorted(work.glob("prev_checkpoints_*"))
    assert len(archived_ckpts) == 1
    assert (archived_ckpts[0] / "checkpoint-5" / "adapter_model.safetensors").is_file()

    # Stale markers cleared; stale logs rotated; stale evals/folded dirs cleared.
    assert not (work / "run.rc").exists()
    assert not (work / "pipeline.done").exists()
    for name, expected in (("master.log", "old master"), ("vllm.log", "old vllm"), ("proxy.log", "old proxy")):
        assert not (work / name).exists()
        assert expected in (work / f"prev_{name}").read_text(encoding="utf-8")
    assert (work / "evals").is_dir() and list((work / "evals").iterdir()) == []
    assert not (work / "folded_checkpoint-5").exists()

    # Cached warm-disk assets untouched.
    for rel in (
        "base_model/shard.safetensors",
        "sft_adapter/adapter_config.json",
        "sft_merged/params.json",
        "tasks.jsonl",
        "dev_ul_45.jsonl",
    ):
        assert (work / rel).is_file()


def test_build_cispo_config_4x_l40s_emits_row_cap_and_timeouts() -> None:
    cfg_4x = build_cispo_config(CispoRunSpec(paths=WorkPaths("/work"), topology=TOPOLOGY_4X_L40S_48GB.name))
    validate_cispo_config(cfg_4x)

    assert cfg_4x["fsdp_reshard_after_forward"] is True
    assert cfg_4x["train_on_sampled_tokens"] is False
    assert cfg_4x["vllm_importance_sampling_correction"] is False
    assert cfg_4x["enable_prefetch"] is False
    assert cfg_4x["max_train_row_tokens"] == 24576
    assert cfg_4x["request_timeout"] >= 240.0
    assert cfg_4x["episode_timeout"] >= 900.0
    assert cfg_4x["rollout_max_episode_tokens"] == 24576
    assert cfg_4x["use_chunked_grpo_logprobs"] is True
    assert cfg_4x["length_ordered_microbatches"] is True
    assert cfg_4x["gradient_accumulation_steps"] == 8

    # Rejects off-policy prefetch or IS correction when train_on_sampled_tokens is False.
    with pytest.raises(ConfigContractError, match="enable_prefetch"):
        validate_cispo_config(dict(cfg_4x, enable_prefetch=True))
    with pytest.raises(ConfigContractError, match="vllm_importance_sampling_correction"):
        validate_cispo_config(dict(cfg_4x, vllm_importance_sampling_correction=True))

    cfg_2x = build_cispo_config(CispoRunSpec(paths=WorkPaths("/work"), topology="2x_80gb"))
    validate_cispo_config(cfg_2x)
    assert cfg_2x["train_on_sampled_tokens"] is True
    assert cfg_2x["enable_prefetch"] is True
    assert "vllm_importance_sampling_correction" not in cfg_2x
    assert "max_train_row_tokens" not in cfg_2x

    cfg_sft = build_cispo_config(
        CispoRunSpec(paths=WorkPaths("/work"), topology=TOPOLOGY_4X_L40S_48GB.name, loss_type="sft")
    )
    assert "max_train_row_tokens" not in cfg_sft
    assert "request_timeout" not in cfg_sft
    assert "episode_timeout" not in cfg_sft


def test_train_grpo_wrapper_audit_gradient_checkpointing_reports_layer_counts() -> None:
    class _FakeLayer:
        def __init__(self, enabled: bool) -> None:
            self.gradient_checkpointing = enabled

    class _FakeModel:
        def __init__(self, layers: list[_FakeLayer]) -> None:
            self._layers = layers
            self.is_gradient_checkpointing = any(layer.gradient_checkpointing for layer in layers)

        def modules(self):
            return [self, *self._layers]

    active_stats = audit_gradient_checkpointing(_FakeModel([_FakeLayer(True), _FakeLayer(True)]))
    assert active_stats == {"is_gradient_checkpointing": True, "active_layers": 2, "total_layers": 2}

    inactive_stats = audit_gradient_checkpointing(_FakeModel([_FakeLayer(False), _FakeLayer(False)]))
    assert inactive_stats == {"is_gradient_checkpointing": False, "active_layers": 0, "total_layers": 2}


# ---------------------------------------------------------------------------
# 10. --eval-only mode, isolated /work/eval_venv, dual TP=2 parallel eval
# ---------------------------------------------------------------------------


def test_eval_only_host_script_uses_isolated_eval_venv_dual_tp2_no_parsers_and_preserves_checkpoints(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    _write_fake_ckpt(work / "checkpoints" / "checkpoint-15")
    _write_fake_ckpt(work / "checkpoints" / "checkpoint-10")
    (work / "evals" / "old_run").mkdir(parents=True, exist_ok=True)
    (work / "evals" / "old_run" / "summary.json").write_text("{}\n", encoding="utf-8")

    script = build_host_eval_only_pipeline_script(
        paths=WorkPaths(work),
        topology=TOPOLOGY_4X_L40S_48GB,
        trainer_image=resolve_docker_image_for_gpu("L40S", "l40s-24c-kn.4"),
        watchdog_seconds=3800,
        eval_checkpoints=("checkpoint-15", "checkpoint-10"),
    )
    # Isolated /work/eval_venv with requirements-appworld.txt + faker + LFS hydration + pin verification + download data.
    assert "python3 -m venv" in script
    assert "requirements-appworld.txt" in script
    assert "fastapi==0.136.3" in script
    assert "fastapi.Path(embed=True)" in script
    assert "faker openai httpx pyyaml huggingface_hub" in script
    assert "42b5bcf3cd334fee33f0c37c02070a9f5807add5" in script
    assert "88d21fc526c1655bb3eee4adfca78ccac793921e4506f28f734ecdb19af77a62" in script
    assert "7b93343db5efd81b542e68e68150dd5ea5d59d8dcd64137d41bde4027b235dc9" in script
    assert "apps.bundle" in script and "tests.bundle" in script
    assert "media.githubusercontent.com/media/StonyBrookNLP/appworld/" in script
    assert script.index("apps.bundle") < script.index("appworld' install")
    assert script.index("tests.bundle") < script.index("appworld' install")
    assert "verify_appworld_pins" in script
    assert "verify_fully_installed" in script
    assert "appworld' install" in script
    assert "appworld_data/data/datasets/dev.txt" in script or "APPWORLD_DATA/data/datasets/dev.txt" in script
    assert "appworld' download data --root" in script
    assert "AppWorld(task_id=" in script
    assert "experiment_name='_smoke_check'" in script
    assert script.index("experiment_name='_smoke_check'") < script.index("start_eval_vllm halo-vllm-eval0")
    assert "--with-setup" not in script
    assert "uv pip install --system" not in script

    # Dual TP=2 vLLM servers on ports 8000 & 8001, NO reasoning/tool-call parser, smoke curl checks <think>.
    assert "--tensor-parallel-size 2" in script
    assert "--config-format mistral --tokenizer-mode mistral" in script
    assert "--reasoning-parser" not in script
    assert "--tool-call-parser" not in script
    assert "--enable-auto-tool-choice" not in script
    assert "halo-vllm-eval0" in script and "halo-vllm-eval1" in script
    assert "smoke_curl_port 8000" in script and "smoke_curl_port 8001" in script
    assert "<think>" in script
    assert "--policy-max-tokens 4096" in script
    assert "--policy-keep-think-history" in script
    assert "--max-workers 4" in script
    assert "check-gate" in script and "select-winner" in script
    assert "general_canary.py" in script
    assert _FORBIDDEN_TEST_SPLIT not in script

    # Eval-only preamble MUST preserve checkpoints on warm disk while rotating old evals.
    preamble, sep, _ = script.partition("# 1. Ensure Docker")
    assert sep
    preamble = preamble.replace("trap cleanup_containers EXIT", "")
    res = subprocess.run(["bash", "-c", preamble], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert (work / "checkpoints" / "checkpoint-15" / "adapter_model.safetensors").is_file()
    assert (work / "checkpoints" / "checkpoint-10" / "adapter_model.safetensors").is_file()
    assert (work / "evals").is_dir() and list((work / "evals").iterdir()) == []


def test_ensure_checkpoint_local_reuses_archived_and_downloads_missing(tmp_path: Path) -> None:
    work = tmp_path / "work"
    _write_fake_ckpt(work / "prev_checkpoints_100" / "checkpoint-10")
    recovered = ensure_checkpoint_local(work, "checkpoint-10")
    assert recovered == work / "checkpoints" / "checkpoint-10"
    assert (recovered / "adapter_model.safetensors").is_file()

    dl_calls: list[dict[str, Any]] = []

    def fake_snapshot(**kwargs: Any) -> str:
        dl_calls.append(kwargs)
        out = Path(kwargs["local_dir"]) / "v5_from_base/cispo_v5_r64_v2/checkpoint-15"
        _write_fake_ckpt(out)
        return str(kwargs["local_dir"])

    downloaded = ensure_checkpoint_local(work, "checkpoint-15", download_fn=fake_snapshot)
    assert downloaded == work / "checkpoints" / "checkpoint-15"
    assert (downloaded / "adapter_model.safetensors").is_file()
    assert len(dl_calls) == 1
    assert dl_calls[0]["allow_patterns"] == ["v5_from_base/cispo_v5_r64_v2/checkpoint-15/*"]


def test_select_seed0_winner_enforces_24_pass_and_zero_loops(tmp_path: Path) -> None:
    evals = tmp_path / "evals"
    good_msg = "<think>" + ("step " * 40) + "</think>\n```python\nprint(1)\n```"

    def _write_eps(name: str, passed: int, loops: int = 0) -> None:
        d = evals / f"{name}_seed0"
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(45):
            content = "<think>unclosed" if i < loops else good_msg
            rows.append({"score": {"i_tgc": i < passed}, "transcript": {"messages": [{"role": "assistant", "content": content}]}})
        (d / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    _write_eps("checkpoint-15", passed=25, loops=0)
    _write_eps("checkpoint-10", passed=24, loops=0)
    res = select_seed0_winner(evals, ("checkpoint-15", "checkpoint-10"))
    assert res["passed"] is True
    assert res["winner"] == "checkpoint-15"

    # Below 24 or any loop -> stop early (winner is None).
    _write_eps("checkpoint-15", passed=23, loops=0)
    _write_eps("checkpoint-10", passed=26, loops=1)
    res_fail = select_seed0_winner(evals, ("checkpoint-15", "checkpoint-10"))
    assert res_fail["passed"] is False
    assert res_fail["winner"] is None


def test_cli_eval_only_dry_run_exits_zero_with_dual_checkpoints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = run_cispo_main(
        [
            "--dry-run",
            "--topology",
            "4x_l40s_48gb",
            "--eval-only",
            "--eval-checkpoints",
            "checkpoint-15,checkpoint-10",
            "--boot-volume-id",
            "cd055d0e-f5ce-11f1-bb53-cf7eccd7c0c8",
            "--max-cost-usd",
            "3.0",
            "--work-dir",
            str(tmp_path / "work"),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "DRY RUN OK"
    assert payload["eval_only"] is True
    assert payload["eval_checkpoints"] == ["checkpoint-15", "checkpoint-10"]
    assert payload["max_cost_usd"] == 3.0
    assert payload["cloudrift_rent_payload"]["data"]["boot_volume_id"] == "cd055d0e-f5ce-11f1-bb53-cf7eccd7c0c8"
    assert "eval_venv" in payload["eval_pipeline_script"]
    assert "--reasoning-parser" not in payload["eval_pipeline_script"]


# ---------------------------------------------------------------------------
# 11. Bug 2 (65536 eval context, 4 eval workers, unified Stage 8 eval) &
#     Bug 3 (champion rft_v3_8_tgc adapter-chain folding + HF prefix isolation)
# ---------------------------------------------------------------------------


def test_eval_vllm_uses_65536_context_while_training_stays_32768_and_l40s_defaults_to_4_workers(
    tmp_path: Path,
) -> None:
    assert TOPOLOGY_4X_L40S_48GB.vllm_max_model_len == 32768
    assert TOPOLOGY_4X_L40S_48GB.eval_max_model_len == 65536
    assert TOPOLOGY_4X_L40S_48GB.default_eval_workers == 4
    assert TOPOLOGY_2X_80GB.vllm_max_model_len == 32768
    assert TOPOLOGY_2X_80GB.eval_max_model_len == 65536
    assert TOPOLOGY_2X_80GB.default_eval_workers == 8

    work = WorkPaths(tmp_path / "work")
    train_script = build_host_docker_pipeline_script(
        paths=work,
        topology=TOPOLOGY_4X_L40S_48GB,
        trainer_image=resolve_docker_image_for_gpu("L40S", "l40s-24c-kn.4"),
        watchdog_seconds=12800,
    )
    assert "--max-model-len 32768" in train_script
    assert "--max-model-len 65536" in train_script
    assert "--max-workers 4" in train_script

    eval_script_l40s = build_host_eval_only_pipeline_script(
        paths=work,
        topology=TOPOLOGY_4X_L40S_48GB,
        trainer_image=resolve_docker_image_for_gpu("L40S", "l40s-24c-kn.4"),
        watchdog_seconds=3600,
    )
    assert "--max-model-len 65536" in eval_script_l40s
    assert "--max-model-len 32768" not in eval_script_l40s
    assert "--max-workers 4" in eval_script_l40s

    eval_script_2x = build_host_eval_only_pipeline_script(
        paths=work,
        topology=TOPOLOGY_2X_80GB,
        trainer_image=resolve_docker_image_for_gpu("H200", "h200.2"),
        watchdog_seconds=3600,
    )
    assert "--max-model-len 65536" in eval_script_2x
    assert "--max-workers 8" in eval_script_2x

    eval_script_custom = build_host_eval_only_pipeline_script(
        paths=work,
        topology=TOPOLOGY_4X_L40S_48GB,
        trainer_image=resolve_docker_image_for_gpu("L40S", "l40s-24c-kn.4"),
        watchdog_seconds=3600,
        eval_workers=6,
    )
    assert "--max-workers 6" in eval_script_custom


def test_host_docker_pipeline_stage8_reuses_eval_venv_parallel_dual_ckpt_and_seed0_gate(
    tmp_path: Path,
) -> None:
    script = build_host_docker_pipeline_script(
        paths=WorkPaths(tmp_path / "work"),
        topology=TOPOLOGY_4X_L40S_48GB,
        trainer_image=resolve_docker_image_for_gpu("L40S", "l40s-24c-kn.4"),
        watchdog_seconds=12800,
        seed0_min_passed=27,
    )
    assert "EVAL_VENV=" in script
    assert "fastapi==0.136.3" in script
    assert "apps.bundle" in script and "tests.bundle" in script
    assert "experiment_name='_smoke_check'" in script
    assert "start_eval_vllm halo-vllm-eval0" in script
    assert "start_eval_vllm halo-vllm-eval1" in script
    assert "smoke_curl_port 8000" in script
    assert "smoke_curl_port 8001" in script
    assert "select-winner" in script
    assert "--min-passed 27" in script
    assert "general_canary.py" in script
    # Valid bash syntax.
    proc = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_champion_adapter_chain_constant_and_resolver() -> None:
    expected = (
        "v3_3/sft_v3_3",
        "v3_3/grpo_v3_3_r1",
        "v3_3/opsd_v3_3_r1_jsd_ckpt46",
        "v3_3/prorl_v3_4_r1",
        "v3_3/prorl_v3_4_r2",
        "v3_3/prorl_v3_4_r3",
        "v3_3/rft_v3_8_tgc",
    )
    assert tuple(CHAMPION_RFT_V3_8_ADAPTER_CHAIN) == expected
    assert resolve_adapter_chain("rft_v3_8_tgc") == expected
    assert resolve_adapter_chain(",".join(expected)) == expected
    assert resolve_adapter_chain(None) == ()


def test_fold_adapter_chain_sequential_math_frobenius_check_and_cache_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Minimal numpy-backed torch + safetensors shim so real linear algebra runs on macOS without GPU.
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr.astype(np.float32, copy=False)
            self.dtype = np.float32

        def to(self, *, device: Any = None, dtype: Any = None) -> _FakeTensor:
            _ = (device, dtype)
            return _FakeTensor(self.arr.copy())

        def cpu(self) -> _FakeTensor:
            return self

        def __matmul__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self.arr @ other.arr)

        def __mul__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr * rhs)

        def __add__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self.arr + other.arr)

        def item(self) -> float:
            return float(self.arr)

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32  # type: ignore[attr-defined]
    fake_torch.device = lambda name: name  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)  # type: ignore[attr-defined]
    fake_torch.sum = lambda t: _FakeTensor(np.array(float(np.sum(t.arr)), dtype=np.float32))  # type: ignore[attr-defined]

    def _save_file(tensors: dict[str, _FakeTensor], path: str) -> None:
        raw = {k: v.arr.tolist() for k, v in tensors.items()}
        Path(path).write_text(json.dumps(raw), encoding="utf-8")

    def _load_file(path: str, device: str = "cpu") -> dict[str, _FakeTensor]:
        _ = device
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return {k: _FakeTensor(np.array(v, dtype=np.float32)) for k, v in raw.items()}

    fake_st = types.ModuleType("safetensors")
    fake_st_torch = types.ModuleType("safetensors.torch")
    fake_st_torch.load_file = _load_file  # type: ignore[attr-defined]
    fake_st_torch.save_file = _save_file  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "safetensors", fake_st)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_torch)

    base_dir = tmp_path / "base_model"
    base_dir.mkdir(parents=True)
    for fname in (
        "params.json",
        "tekken.json",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "config.json",
    ):
        (base_dir / fname).write_text("{}", encoding="utf-8")
    mod_base_key = "language_model.model.layers.0.self_attn.q_proj.weight"
    mod_peft_stem = "base_model.model.model.language_model.layers.0.self_attn.q_proj"
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {mod_base_key: "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    w0 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    _save_file({mod_base_key: _FakeTensor(w0)}, str(base_dir / "model-00001-of-00001.safetensors"))

    def _make_adapter(name: str, a_mat: np.ndarray, b_mat: np.ndarray) -> Path:
        ad = tmp_path / "adapters" / name
        ad.mkdir(parents=True, exist_ok=True)
        (ad / "adapter_config.json").write_text(
            json.dumps({"r": 4, "lora_alpha": 4, "use_rslora": True}),
            encoding="utf-8",
        )
        _save_file(
            {
                f"{mod_peft_stem}.lora_A.weight": _FakeTensor(a_mat),
                f"{mod_peft_stem}.lora_B.weight": _FakeTensor(b_mat),
            },
            str(ad / "adapter_model.safetensors"),
        )
        return ad

    a1 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    b1 = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.float32)
    a2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    b2 = np.array([[0.25, 0.0], [0.0, 0.25]], dtype=np.float32)
    ad1 = _make_adapter("v3_3/sft_v3_3", a1, b1)
    ad2 = _make_adapter("v3_3/grpo_v3_3_r1", a2, b2)

    out_dir = tmp_path / "champ_rft_v3_8_merged"
    res = fold_adapter_chain(
        base_dir,
        [ad1, ad2],
        out_dir,
        adapter_labels=["v3_3/sft_v3_3", "v3_3/grpo_v3_3_r1"],
        expected_modules=1,
    )
    assert res["matched"] == 1
    assert res["unmatched"] == 0
    assert len(res["links"]) == 2
    assert all(link["matched"] == 1 and link["unmatched"] == 0 and link["delta_frobenius_norm"] > 0.0 for link in res["links"])

    scale = 4.0 / math.sqrt(4.0)
    expected_w = w0 + (b1 @ a1) * scale + (b2 @ a2) * scale
    merged = _load_file(str(out_dir / "model-00001-of-00001.safetensors"))
    np.testing.assert_allclose(merged[mod_base_key].arr, expected_w, rtol=1e-5, atol=1e-5)

    marker = json.loads((out_dir / ".adapter_chain_complete.json").read_text(encoding="utf-8"))
    assert marker["adapter_chain"] == ["v3_3/sft_v3_3", "v3_3/grpo_v3_3_r1"]

    # Zero-delta link must fail verification loudly.
    ad_zero = _make_adapter("v3_3/zero", a1, np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(RuntimeError, match="zero Frobenius norm"):
        fold_adapter_chain(base_dir, [ad1, ad_zero], tmp_path / "bad_out", expected_modules=1)

    # _cmd_fold hits warm-disk cache when marker matches requested chain.
    called: list[int] = []
    monkeypatch.setattr(
        "projects.appworld_ul.scripts.cloud_runner.remote_ops.fold_adapter_chain",
        lambda *a, **kw: called.append(1) or {},
    )
    ns = argparse.Namespace(
        work_dir=tmp_path,
        base_model=base_dir,
        sft_adapter=tmp_path / "unused",
        sft_merged=out_dir,
        adapter_chain="v3_3/sft_v3_3,v3_3/grpo_v3_3_r1",
        adapter_chain_dir=tmp_path / "adapters",
    )
    assert _cmd_fold(ns) == 0
    assert called == []


def test_cli_dry_run_cispo_v5_on_champ_isolates_hf_prefixes_and_sets_champ_merged_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = run_cispo_main(
        [
            "--dry-run",
            "--topology",
            "4x_l40s_48gb",
            "--run-name",
            "cispo_v5_on_champ",
            "--adapter-chain",
            "rft_v3_8_tgc",
            "--max-steps",
            "30",
            "--save-steps",
            "10",
            "--learning-rate",
            "3.0e-6",
            "--warmup-steps",
            "2",
            "--beta",
            "0.02",
            "--seed0-min-passed",
            "27",
            "--max-cost-usd",
            "9.50",
            "--boot-volume-id",
            "cd055d0e-f5ce-11f1-bb53-cf7eccd7c0c8",
            "--work-dir",
            str(tmp_path / "work"),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "DRY RUN OK"
    assert payload["max_cost_usd"] == 9.5
    assert payload["hf_ckpt_prefix"] == "v5_on_champ/cispo_v5_on_champ"
    assert payload["hf_evals_prefix"] == "v5_on_champ/cispo_v5_on_champ"
    assert payload["adapter_chain"] == list(CHAMPION_RFT_V3_8_ADAPTER_CHAIN)
    assert payload["base_merged_dir"] == str(tmp_path / "work" / "champ_rft_v3_8_merged")

    cfg = yaml.safe_load(payload["yaml"])
    assert cfg["model_name_or_path"] == str(tmp_path / "work" / "champ_rft_v3_8_merged")
    assert cfg["beta"] == 0.02
    assert cfg["learning_rate"] == 3.0e-6
    assert cfg["warmup_steps"] == 2
    assert cfg["max_steps"] == 30
    assert cfg["save_steps"] == 10
    assert cfg["train_on_sampled_tokens"] is False
    assert cfg["vllm_importance_sampling_correction"] is False
    assert cfg["enable_prefetch"] is False
    assert cfg["fsdp_reshard_after_forward"] is True
    assert cfg["max_train_row_tokens"] == 24576
    assert cfg["epsilon"] == 0.20
    assert cfg["epsilon_high"] == 5.0

    script = payload["pipeline_script"]
    assert "v5_on_champ/cispo_v5_on_champ" in script
    assert "cispo_v5_r64_v2" not in script
    assert "champ_rft_v3_8_merged" in script
    assert "--adapter-chain" in script
    assert "--max-model-len 32768" in script
    assert "--max-model-len 65536" in script
    assert "--max-workers 4" in script
    assert "--min-passed 27" in script
    proc = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr







# ---------------------------------------------------------------------------
# 12. Eval-only resume of this boot's partial evals, per-eval HF upload, and the
#     locked CloudRift Qwen3.8-27B user-sim phase.
# ---------------------------------------------------------------------------


def _on_champ_eval_only_script(work: Path, *, locked_usersim_phase: bool) -> str:
    return build_host_eval_only_pipeline_script(
        paths=WorkPaths(work),
        topology=TOPOLOGY_4X_L40S_48GB,
        trainer_image=resolve_docker_image_for_gpu("L40S", "l40s-24c-kn.4"),
        watchdog_seconds=3600,
        eval_checkpoints=("checkpoint-20", "checkpoint-10"),
        adapter_chain=CHAMPION_RFT_V3_8_ADAPTER_CHAIN,
        hf_evals_prefix="v5_on_champ/cispo_v5_on_champ",
        locked_usersim_phase=locked_usersim_phase,
    )


def test_read_local_secrets_env_ships_cloudrift_key_for_locked_user_sim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "huggingface.env").write_text("HF_TOKEN=hf_x\n", encoding="utf-8")
    (tmp_path / "baseten.key").write_text("bt_y\n", encoding="utf-8")
    (tmp_path / "cloudrift.key").write_text("cr_z\n", encoding="utf-8")
    monkeypatch.setattr("projects.appworld_ul.scripts.cloud_runner.run_cispo.SECRETS_DIR", tmp_path)
    assert "CLOUDRIFT_API_KEY=cr_z\n" in _read_local_secrets_env()


def test_eval_only_preamble_restores_only_this_boots_partial_seed0_evals(tmp_path: Path) -> None:
    work = tmp_path / "work"
    stale = work / "prev_evals_1000000000" / "checkpoint-10_seed0"
    stale.mkdir(parents=True)
    (stale / "episodes.jsonl").write_text('{"stale": true}\n', encoding="utf-8")
    partial = work / "evals" / "checkpoint-20_seed0"
    partial.mkdir(parents=True)
    (partial / "episodes.jsonl").write_text('{"task_id": "a"}\n', encoding="utf-8")

    script = _on_champ_eval_only_script(work, locked_usersim_phase=False)
    preamble, sep, _ = script.partition("# 1. Ensure Docker")
    assert sep
    res = subprocess.run(
        ["bash", "-c", preamble.replace("trap cleanup_containers EXIT", "")], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr
    assert (work / "evals" / "checkpoint-20_seed0" / "episodes.jsonl").read_text(encoding="utf-8") == '{"task_id": "a"}\n'
    assert not (work / "evals" / "checkpoint-10_seed0").exists()


def test_run_dev_ul_45_resumes_and_uploads_each_eval_to_hf_on_completion(tmp_path: Path) -> None:
    script = _on_champ_eval_only_script(tmp_path / "work", locked_usersim_phase=False)
    assert "--resume" in script
    assert (
        "--evals-dir \"$out_dir\" --hf-evals-prefix v5_on_champ/cispo_v5_on_champ/evals/\"$(basename \"$out_dir\")\" --exact-prefix"
        in script
    )
    assert "rft_v3_8_tgc_locked_seed0" not in script
    proc = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_locked_usersim_phase_evals_base_champion_and_best_ckpt_under_cloudrift_qwen(tmp_path: Path) -> None:
    script = _on_champ_eval_only_script(tmp_path / "work", locked_usersim_phase=True)
    assert "--user-sim-provider cloudrift --user-sim-model Qwen/Qwen3.8-27B-FP8" in script
    assert "--no-user-sim-enable-thinking --no-decision-gate-turns" in script
    assert 'start_eval_vllm halo-vllm-eval0 0,1 8000 "$BASE_MERGED"' in script
    assert 'run_dev_ul_45 8000 0 "$WORK_DIR/evals/rft_v3_8_tgc_locked_seed0" locked' in script
    assert 'run_dev_ul_45 8001 0 "$WORK_DIR/evals/${BEST}_locked_seed0" locked' in script
    proc = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_cli_eval_only_dry_run_passes_locked_usersim_phase(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = [
        "--dry-run", "--topology", "4x_l40s_48gb", "--eval-only", "--eval-checkpoints", "checkpoint-20,checkpoint-10",
        "--adapter-chain", "rft_v3_8_tgc", "--run-name", "cispo_v5_on_champ", "--work-dir", str(tmp_path / "work"),
    ]
    assert run_cispo_main([*argv, "--locked-usersim-phase"]) == 0
    assert "rft_v3_8_tgc_locked_seed0" in json.loads(capsys.readouterr().out)["eval_pipeline_script"]
    assert run_cispo_main(argv) == 0
    assert "rft_v3_8_tgc_locked_seed0" not in json.loads(capsys.readouterr().out)["eval_pipeline_script"]


# ---------------------------------------------------------------------------
# 13. --keep-vm: the cost cap stops the eval, never the VM.
# ---------------------------------------------------------------------------


def test_run_live_keep_vm_skips_teardown_reaper_and_active_run_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    terminated_ids: list[str] = []
    reaper_spawns: list[dict[str, Any]] = []

    class _StubClient:
        def list_ssh_keys(self) -> list[dict[str, Any]]:
            return [{"id": "key-1"}]

        def rent_instance(self, **_kwargs: Any) -> str:
            return "inst-keep"

        def wait_for_ssh(self, instance_id: str, **_kwargs: Any) -> SshTarget:
            return SshTarget(instance_id=instance_id, host="203.0.113.10", port=22, username="ubuntu", status="Active")

        def terminate_and_verify(self, instance_id: str, **_kwargs: Any) -> list[dict[str, Any]]:
            terminated_ids.append(instance_id)
            return []

    offer = GpuOffer(
        brand_short="L40S", manufacturer="NVIDIA", variant_name="l40s-24c-kn.4", gpu_count=4, vram_per_gpu_gb=48.0,
        cpu_count=24, dram_gb=200.0, disk_gb=1000.0, cost_per_hour_usd=2.60, available_nodes=1,
        available_nodes_per_dc={"ap-east-tw-kn-2": 1}, volume_types_per_dc={"ap-east-tw-kn-2": []},
    )
    monkeypatch.setattr(
        "projects.appworld_ul.scripts.cloud_runner.run_cispo.spawn_detached_reaper",
        lambda **kw: reaper_spawns.append(kw),
    )
    cost_out = tmp_path / "cost.json"
    report = run_live(
        spec=CispoRunSpec(paths=WorkPaths("/work"), topology="4x_l40s_48gb"),
        client=_StubClient(),  # type: ignore[arg-type]
        remote_executor=lambda _t, _s: {"train_rc": 0, "eval_ran": True},
        cost_out=cost_out,
        preselected_offer=offer,
        active_run_path=tmp_path / "active_run.json",
        execution_mode="ssh",
        keep_vm=True,
    )
    assert terminated_ids == []
    assert reaper_spawns == []
    assert not (tmp_path / "active_run.json").exists()
    assert report["terminated"] is False and report["kept_vm"] is True
    assert json.loads(cost_out.read_text(encoding="utf-8"))["kept_vm"] is True


def test_ssh_remote_executor_stops_remote_eval_when_watchdog_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote_cmds: list[str] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "ssh":
            remote_cmds.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 1, "", "")

    monkeypatch.setattr("projects.appworld_ul.scripts.cloud_runner.run_cispo._read_local_secrets_env", lambda: "HF_TOKEN=x\n")
    monkeypatch.setattr("projects.appworld_ul.scripts.cloud_runner.run_cispo._upload_project_bundle", lambda _t, _w: None)
    monkeypatch.setattr("projects.appworld_ul.scripts.cloud_runner.run_cispo.subprocess.run", fake_run)

    res = _default_ssh_remote_executor(
        SshTarget(instance_id="i", host="203.0.113.10", port=22, username="u", status="Active"),
        CispoRunSpec(paths=WorkPaths("/work"), topology="4x_l40s_48gb"),
        watchdog_seconds=0,
        local_log_dir=tmp_path / "logs",
    )
    assert res["timed_out"] is True
    stop = [c for c in remote_cmds if "pkill -f run_pipeline.sh" in c]
    assert stop and "docker rm -f halo-vllm halo-vllm-eval0 halo-vllm-eval1 halo-trainer" in stop[0]


def test_cli_seed_flag_reaches_the_training_yaml(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert parse_args([]).seed == 42
    for extra, expected in (([], 42), (["--seed", "7"], 7)):
        rc = run_cispo_main(
            ["--dry-run", "--topology", "4x_l40s_48gb", "--work-dir", str(tmp_path / "work"), *extra]
        )
        assert rc == 0
        assert yaml.safe_load(json.loads(capsys.readouterr().out)["yaml"])["seed"] == expected


def test_fold_adapter_chain_stacks_a_rank_64_sft_link_and_a_rank_32_cispo_link(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    base_dir = tmp_path / "base_model"
    base_dir.mkdir()
    for fname in ("params.json", "tekken.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json", "config.json"):
        (base_dir / fname).write_text("{}", encoding="utf-8")
    key = "language_model.model.layers.0.self_attn.q_proj.weight"
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model-00001-of-00001.safetensors"}}), encoding="utf-8"
    )
    gen = torch.Generator().manual_seed(0)
    w0 = torch.randn(8, 8, generator=gen)
    safetensors_torch.save_file({key: w0}, str(base_dir / "model-00001-of-00001.safetensors"))

    stem = "base_model.model.model.language_model.layers.0.self_attn.q_proj"
    links = {}
    for name, rank in (("v5_from_base/sft_v5_r64", 4), ("v5_from_base/cispo_v5_r64_v3/checkpoint-20", 2)):
        adapter = tmp_path / "adapters" / name
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text(
            json.dumps({"r": rank, "lora_alpha": rank, "use_rslora": True}), encoding="utf-8"
        )
        a, b = torch.randn(rank, 8, generator=gen), torch.randn(8, rank, generator=gen)
        safetensors_torch.save_file(
            {f"{stem}.lora_A.weight": a, f"{stem}.lora_B.weight": b}, str(adapter / "adapter_model.safetensors")
        )
        links[name] = (adapter, (b @ a) * (rank / math.sqrt(rank)))

    out_dir = tmp_path / "merged"
    res = fold_adapter_chain(
        base_dir, [adapter for adapter, _ in links.values()], out_dir, adapter_labels=list(links), expected_modules=1
    )
    assert [link["matched"] for link in res["links"]] == [1, 1]
    merged = safetensors_torch.load_file(str(out_dir / "model-00001-of-00001.safetensors"))[key]
    expected = w0 + sum(delta for _, delta in links.values())
    assert torch.allclose(merged, expected, atol=1e-5)


def test_cli_keep_vm_flag_parses() -> None:
    assert parse_args(["--keep-vm"]).keep_vm is True
    assert parse_args([]).keep_vm is False


def test_eval_venv_install_is_time_boxed_and_retried(tmp_path: Path) -> None:
    script = _on_champ_eval_only_script(tmp_path / "work", locked_usersim_phase=False)
    install = script[script.index("Setting up isolated eval venv") : script.index("Hydrating AppWorld")]
    assert "for _try in 1 2 3; do" in install
    assert "UV_HTTP_TIMEOUT=60 timeout -k 30 600 uv pip install" in install
    assert "timeout -k 30 600 '$EVAL_VENV/bin/pip' install" in install
    assert install.count("&& exit 0") == 2 and "exit 1" in install
    # A half-installed venv made uv hang deterministically; each retry starts from a fresh venv.
    retry = install[install.index("retrying") :]
    assert retry.index("rm -rf '$EVAL_VENV'") < retry.index("python3 -m venv '$EVAL_VENV'") < retry.index("done")
