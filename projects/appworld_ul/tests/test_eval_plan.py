"""Sizing table and override tests for ``scripts/eval_plan.py`` (pure CPU)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from projects.appworld_ul.scripts import eval_plan
from projects.appworld_ul.scripts.eval_plan import Gpu, PlanError, plan_eval

POLICY_GIB = 26.2  # Ministral-3-14B bf16.
PROFILES = {
    "L40S": ("NVIDIA L40S", 45.0),
    "A100-40": ("NVIDIA A100-SXM4-40GB", 39.6),
    "A100-80": ("NVIDIA A100-SXM4-80GB", 79.2),
    "H100": ("NVIDIA H100 80GB HBM3", 79.6),
    "H200": ("NVIDIA H200", 140.4),
    "B200": ("NVIDIA B200", 179.1),
}


def _gpus(profile: str, count: int) -> list[Gpu]:
    name, mem = PROFILES[profile]
    return [Gpu(i, name, mem) for i in range(count)]


# (profile, gpu count) -> (policy GPUs, TP, max_model_len, user-sim GPUs, shared, workers, timeout)
LOCAL_USER_SIM_TABLE = {
    ("L40S", 4): ((0, 1), 2, 131072, (2,), False, 15, 1140),
    ("A100-40", 4): ((0, 1), 2, 131072, (2,), False, 12, 900),
    ("A100-80", 2): ((0,), 1, 131072, (1,), False, 13, 900),
    ("H100", 2): ((0,), 1, 131072, (1,), False, 13, 900),
    ("H100", 8): ((0,), 1, 131072, (1,), False, 13, 900),
    ("H200", 1): ((0,), 1, 131072, (0,), True, 16, 900),
    ("H200", 2): ((0,), 1, 131072, (1,), False, 16, 900),
    ("B200", 1): ((0,), 1, 131072, (0,), True, 16, 900),
    ("B200", 8): ((0,), 1, 131072, (1,), False, 16, 900),
}


@pytest.mark.parametrize(("profile", "count"), list(LOCAL_USER_SIM_TABLE))
def test_sizing_table_with_a_local_user_sim(profile: str, count: int) -> None:
    plan = plan_eval(_gpus(profile, count), policy_weight_gib=POLICY_GIB)
    p_gpus, tp, max_len, u_gpus, shared, workers, timeout = LOCAL_USER_SIM_TABLE[(profile, count)]
    assert (plan.policy_gpus, plan.policy_tp, plan.policy_max_model_len) == (p_gpus, tp, max_len)
    assert (plan.user_sim_gpus, plan.shared_gpu) == (u_gpus, shared)
    assert (plan.workers, plan.episode_timeout_s) == (workers, timeout)


# Hardware that cannot hold the reported 131072-token context runs only with an explicit, shorter POLICY_MAX_MODEL_LEN.
SHORT_CONTEXT_TABLE = {
    ("L40S", 2): ((0,), 1, 65536, (1,), False, 3, 1560),
    ("A100-80", 1): ((0,), 1, 65536, (0,), True, 3, 900),
    ("H100", 1): ((0,), 1, 65536, (0,), True, 3, 900),
}


@pytest.mark.parametrize(("profile", "count"), list(SHORT_CONTEXT_TABLE))
def test_a_shorter_context_than_reported_is_refused_unless_set_explicitly(profile: str, count: int) -> None:
    with pytest.raises(PlanError, match="POLICY_MAX_MODEL_LEN lowers the context"):
        plan_eval(_gpus(profile, count), policy_weight_gib=POLICY_GIB)
    plan = plan_eval(_gpus(profile, count), policy_weight_gib=POLICY_GIB, overrides={"POLICY_MAX_MODEL_LEN": "65536"})
    p_gpus, tp, max_len, u_gpus, shared, workers, timeout = SHORT_CONTEXT_TABLE[(profile, count)]
    assert (plan.policy_gpus, plan.policy_tp, plan.policy_max_model_len) == (p_gpus, tp, max_len)
    assert (plan.user_sim_gpus, plan.shared_gpu) == (u_gpus, shared)
    assert (plan.workers, plan.episode_timeout_s) == (workers, timeout)


def test_a_memory_override_that_shrinks_the_kv_cache_below_the_context_is_refused() -> None:
    with pytest.raises(PlanError, match="below max_model_len 131,072"):
        plan_eval(_gpus("H100", 2), policy_weight_gib=POLICY_GIB, overrides={"POLICY_GPU_MEM_UTIL": "0.5"})


@pytest.mark.parametrize(("profile", "count"), list(LOCAL_USER_SIM_TABLE))
def test_every_plan_leaves_room_for_the_context_and_stays_inside_gpu_memory(profile: str, count: int) -> None:
    plan = plan_eval(_gpus(profile, count), policy_weight_gib=POLICY_GIB)
    assert plan.policy_kv_tokens >= plan.policy_max_model_len
    assert plan.workers * eval_plan.KV_TOKENS_PER_WORKER <= max(plan.policy_kv_tokens, eval_plan.KV_TOKENS_PER_WORKER)
    assert 1 <= plan.workers <= eval_plan.MAX_WORKERS
    if plan.shared_gpu:
        assert plan.policy_gpu_mem_util + plan.user_sim_gpu_mem_util <= eval_plan.SHARED_GPU_MEM_UTIL + 0.002
    else:
        assert not set(plan.policy_gpus) & set(plan.user_sim_gpus)
        assert max(plan.policy_gpu_mem_util, plan.user_sim_gpu_mem_util) <= eval_plan.GPU_MEM_UTIL


def test_48gb_l40s_policy_gpu_gets_few_workers_because_kv_not_compute_is_the_limit() -> None:
    """Measured on 4x L40S: 16 workers hit 83% KV and 27/45 timeouts, 8 workers still queued; KV caps at ~3."""
    plan = plan_eval(_gpus("L40S", 4), policy_weight_gib=POLICY_GIB, overrides={"POLICY_MAX_MODEL_LEN": "65536"})
    assert plan.workers <= 4
    assert plan.episode_timeout_s >= 1500  # 30 turns at the measured ~20 s/turn with headroom


def test_external_user_sim_uses_every_gpu_for_the_policy() -> None:
    plan = plan_eval(_gpus("H100", 1), policy_weight_gib=POLICY_GIB, user_sim_local=False)
    assert (plan.policy_gpus, plan.user_sim_gpus, plan.shared_gpu) == ((0,), (), False)
    assert plan.policy_gpu_mem_util == eval_plan.GPU_MEM_UTIL
    assert plan.policy_max_model_len == 131072
    assert plan.workers == 13  # 278k KV tokens / 20k per worker


def test_policy_that_needs_two_gpus_uses_tensor_parallel() -> None:
    plan = plan_eval(_gpus("A100-40", 2), policy_weight_gib=POLICY_GIB, user_sim_local=False)
    assert (plan.policy_gpus, plan.policy_tp) == ((0, 1), 2)


@pytest.mark.parametrize(
    ("profile", "count", "message"),
    [
        ("L40S", 1, "need more GPU memory"),
        ("A100-40", 1, "need more GPU memory"),
        ("A100-40", 2, "cannot host the policy"),
    ],
)
def test_infeasible_hardware_fails_loudly_with_a_remedy(profile: str, count: int, message: str) -> None:
    with pytest.raises(PlanError, match=message):
        plan_eval(_gpus(profile, count), policy_weight_gib=POLICY_GIB)


def test_no_gpu_is_an_error_unless_both_servers_are_external() -> None:
    with pytest.raises(PlanError, match="no GPU visible"):
        plan_eval([], policy_weight_gib=POLICY_GIB)
    plan = plan_eval([], policy_weight_gib=POLICY_GIB, policy_local=False, user_sim_local=False)
    assert (plan.workers, plan.episode_timeout_s) == (
        eval_plan.EXTERNAL_POLICY_WORKERS,
        eval_plan.MIN_EPISODE_TIMEOUT_S,
    )


def test_overrides_beat_the_plan() -> None:
    overrides = {
        "WORKERS": "7",
        "EPISODE_TIMEOUT_S": "333",
        "POLICY_MAX_MODEL_LEN": "40000",
        "USER_SIM_MAX_NUM_SEQS": "12",
        "POLICY_GPU_MEM_UTIL": "0.8",
        "USER_SIM_GPU_MEM_UTIL": "0.7",
    }
    plan = plan_eval(_gpus("L40S", 2), policy_weight_gib=POLICY_GIB, overrides=overrides)
    assert plan.workers == 7
    assert plan.episode_timeout_s == 333
    assert plan.policy_max_model_len == 40000
    assert plan.user_sim_max_num_seqs == 12
    assert plan.policy_gpu_mem_util == 0.8
    assert plan.user_sim_gpu_mem_util == 0.7


@pytest.mark.parametrize("overrides", [{"WORKERS": "0"}, {"EPISODE_TIMEOUT_S": "-5"}, {"POLICY_GPU_MEM_UTIL": "1.5"}])
def test_invalid_overrides_are_rejected_not_ignored(overrides: dict[str, str]) -> None:
    with pytest.raises(PlanError):
        plan_eval(_gpus("H200", 1), policy_weight_gib=POLICY_GIB, overrides=overrides)


def test_every_decision_is_explained() -> None:
    text = plan_eval(_gpus("H200", 1), policy_weight_gib=POLICY_GIB).describe()
    for needle in ("one GPU hosts both servers", "max_model_len", "workers", "timeout", "per seed"):
        assert needle in text


def test_parsers_read_nvidia_smi_and_spec_strings() -> None:
    gpus = eval_plan.parse_nvidia_smi_csv("0, NVIDIA L40S, 46068\n1, NVIDIA L40S, 46068\n")
    assert [(g.index, g.name) for g in gpus] == [(0, "NVIDIA L40S"), (1, "NVIDIA L40S")]
    assert gpus[0].mem_gib == pytest.approx(44.99, abs=0.01)
    assert eval_plan.parse_gpu_spec("NVIDIA H100 80GB HBM3:79.6")[0].mem_gib == 79.6
    with pytest.raises(PlanError):
        eval_plan.parse_gpu_spec("no-memory-field")


def _cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    script = Path(eval_plan.__file__)
    return subprocess.run(
        [sys.executable, str(script), "plan", "--policy-weight-gib", "26.2", *args],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", **(env or {})},
        check=False,
    )


def test_cli_prints_shell_assignments_and_the_workers_flag_beats_the_env() -> None:
    spec = "NVIDIA H100 80GB HBM3:79.6,NVIDIA H100 80GB HBM3:79.6"
    proc = _cli("--gpu-spec", spec, "--workers", "5", env={"WORKERS": "9"})
    assert proc.returncode == 0, proc.stderr
    assert "PLAN_WORKERS=5" in proc.stdout.splitlines()
    assert _cli("--gpu-spec", spec, env={"WORKERS": "9"}).stdout.count("PLAN_WORKERS=9") == 1
    assert _cli("--gpu-spec", spec, env={"APPWORLD_MAX_WORKERS": "6"}).stdout.count("PLAN_WORKERS=6") == 1


def test_cli_exits_2_with_the_reason_when_hardware_cannot_host_the_run() -> None:
    proc = _cli("--gpu-spec", "NVIDIA L40S:45")
    assert proc.returncode == 2
    assert "need more GPU memory" in proc.stderr
