#!/usr/bin/env python3
"""Hardware-aware vLLM placement and worker sizing for ``reproduce_eval.sh`` (stdlib only, no GPU needed).

``plan_eval`` is a pure function of the visible GPUs and the policy weight size; the CLI prints the plan as
shell assignments (``eval "$(python3 eval_plan.py plan ...)"``) after applying environment overrides.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field

KIB = 1024
GIB = 1024**3

GPU_MEM_UTIL = 0.90
SHARED_GPU_MEM_UTIL = 0.92  # Combined budget when both servers share one GPU.
RUNTIME_OVERHEAD_GIB = 3.0  # CUDA context, activations and graphs per vLLM instance.
POLICY_KV_BYTES_PER_TOKEN = 160 * KIB  # Ministral-3-14B: 46 GiB of KV held 301,632 tokens.
USER_SIM_KV_BYTES_PER_TOKEN = 256 * KIB  # Conservative Qwen3.8-27B-class estimate (64 layers, 8 KV heads, 128 dim).
# The reported runs served 131072 tokens and champion prompts reach ~74k, so a shorter context changes the result:
# only an explicit POLICY_MAX_MODEL_LEN may lower it.
POLICY_MAX_MODEL_LEN = 131072
USER_SIM_LEN_STEPS = (32768, 16384, 8192)  # User-sim prompts average 1.2k tokens.
DEFAULT_USER_SIM_WEIGHT_GIB = 27.0  # Qwen3.8-27B-FP8.
SHARED_USER_SIM_KV_FRACTION = 0.25

# Measured on 4x L40S (policy TP=1, 77k KV tokens): 16 workers ran at 83% KV, 52 s/turn and 27/45 timeouts, 8 workers
# at 20 s/turn. Multi-turn contexts reach 20-40k tokens, so a worker needs about 20k KV tokens or prefixes get evicted.
KV_TOKENS_PER_WORKER = 20000
MIN_WORKERS = 1
MAX_WORKERS = 16  # The headline runs used 16.
EXTERNAL_POLICY_WORKERS = 8

MIN_EPISODE_TIMEOUT_S = 900
MAX_TURNS = 30
TIMEOUT_SAFETY = 3.0  # Episodes must survive turns three times slower than the unqueued estimate.
TURN_OVERHEAD_S = 4.0
TURN_SLOWDOWN = 1.5  # Prefill and batching on top of raw decode (14 s/turn measured unqueued on L40S TP=2).
TOKENS_PER_TURN = 270  # Mean completion length of the champion policy.
TURNS_PER_EPISODE = 16  # Mean policy calls per episode (710 calls over 45 episodes).
LARGEST_SPLIT_TASKS = 60
SEED_TIME_LIMIT_MIN = 120  # The judges allow two hours per seed.

# Memory bandwidth in GB/s keyed by a substring of the nvidia-smi name; the first match wins.
GPU_BANDWIDTH_GBPS: tuple[tuple[str, float], ...] = (
    ("B200", 8000.0),
    ("B300", 8000.0),
    ("H200", 4800.0),
    ("H100", 3350.0),
    ("A100", 2039.0),
    ("L40", 864.0),
    ("A6000", 768.0),
    ("6000 Ada", 960.0),
    ("4090", 1008.0),
    ("A10", 600.0),
    ("L4", 300.0),
)
UNKNOWN_GPU_BANDWIDTH_GBPS = 600.0

OVERRIDE_ENV_NAMES = (
    "WORKERS",
    "EPISODE_TIMEOUT_S",
    "POLICY_MAX_MODEL_LEN",
    "USER_SIM_MAX_NUM_SEQS",
    "POLICY_GPU_MEM_UTIL",
    "USER_SIM_GPU_MEM_UTIL",
)


class PlanError(RuntimeError):
    """The visible hardware cannot host the requested servers."""


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str
    mem_gib: float


@dataclass
class EvalPlan:
    policy_gpus: tuple[int, ...]
    policy_tp: int
    policy_gpu_mem_util: float
    policy_max_model_len: int
    policy_kv_tokens: int
    user_sim_local: bool
    user_sim_gpus: tuple[int, ...]
    user_sim_tp: int
    user_sim_gpu_mem_util: float
    user_sim_max_model_len: int
    user_sim_max_num_seqs: int
    shared_gpu: bool
    workers: int
    episode_timeout_s: int
    reasons: list[str] = field(default_factory=list)

    def to_shell(self) -> str:
        values = {
            "PLAN_POLICY_CUDA_DEVICES": ",".join(str(i) for i in self.policy_gpus),
            "PLAN_POLICY_TP": self.policy_tp,
            "PLAN_POLICY_GPU_MEM_UTIL": self.policy_gpu_mem_util,
            "PLAN_POLICY_MAX_MODEL_LEN": self.policy_max_model_len,
            "PLAN_USER_SIM_CUDA_DEVICES": ",".join(str(i) for i in self.user_sim_gpus),
            "PLAN_USER_SIM_TP": self.user_sim_tp,
            "PLAN_USER_SIM_GPU_MEM_UTIL": self.user_sim_gpu_mem_util,
            "PLAN_USER_SIM_MAX_MODEL_LEN": self.user_sim_max_model_len,
            "PLAN_USER_SIM_MAX_NUM_SEQS": self.user_sim_max_num_seqs,
            "PLAN_SHARED_GPU": int(self.shared_gpu),
            "PLAN_WORKERS": self.workers,
            "PLAN_EPISODE_TIMEOUT_S": self.episode_timeout_s,
        }
        return "\n".join(f"{k}={shlex.quote(str(v))}" for k, v in values.items())

    def describe(self) -> str:
        lines = [
            "policy: GPU(s) {} TP={} gpu_mem_util={} max_model_len={} (~{:,} KV tokens)".format(
                ",".join(map(str, self.policy_gpus)),
                self.policy_tp,
                self.policy_gpu_mem_util,
                self.policy_max_model_len,
                self.policy_kv_tokens,
            )
        ]
        if self.user_sim_local:
            lines.append(
                "user-sim: GPU(s) {} TP={} gpu_mem_util={} max_model_len={} max_num_seqs={}{}".format(
                    ",".join(map(str, self.user_sim_gpus)),
                    self.user_sim_tp,
                    self.user_sim_gpu_mem_util,
                    self.user_sim_max_model_len,
                    self.user_sim_max_num_seqs,
                    " (shares the policy GPU)" if self.shared_gpu else "",
                )
            )
        else:
            lines.append("user-sim: external endpoint (no local server)")
        lines.append(f"workers={self.workers} episode_timeout_s={self.episode_timeout_s}")
        lines.extend("why: " + r for r in self.reasons)
        return "\n".join(lines)


def _kv_tokens(mem_gib: float, util: float, weights_gib: float, tp: int, kv_bytes_per_token: int) -> int:
    per_gpu_kv_gib = util * mem_gib - weights_gib / tp - RUNTIME_OVERHEAD_GIB
    return max(0, int(tp * per_gpu_kv_gib * GIB / kv_bytes_per_token))


def _smallest_tp(gpus: Sequence[Gpu], weights_gib: float, min_tokens: int, kv_bytes_per_token: int) -> int | None:
    if not gpus:
        return None
    mem = min(g.mem_gib for g in gpus)
    for tp in (1, 2, 4, 8):
        if tp > len(gpus):
            return None
        if _kv_tokens(mem, GPU_MEM_UTIL, weights_gib, tp, kv_bytes_per_token) >= min_tokens:
            return tp
    return None


def _largest_len_step(steps: Sequence[int], kv_tokens: int) -> int:
    for step in steps:
        if kv_tokens >= step:
            return step
    raise PlanError(f"KV cache holds {kv_tokens:,} tokens, below the {steps[-1]:,}-token minimum")


def _bandwidth_gbps(gpu: Gpu) -> float:
    if "A100" in gpu.name and gpu.mem_gib < 45:
        return 1555.0
    for key, bw in GPU_BANDWIDTH_GBPS:
        if key.lower() in gpu.name.lower():
            return bw
    return UNKNOWN_GPU_BANDWIDTH_GBPS


def estimate_turn_seconds(gpu: Gpu, policy_weight_gib: float, tp: int) -> float:
    scale = tp * 0.8 if tp > 1 else 1.0
    tokens_per_s = _bandwidth_gbps(gpu) * scale / (policy_weight_gib * (GIB / 1e9))
    return TURN_OVERHEAD_S + TURN_SLOWDOWN * TOKENS_PER_TURN / tokens_per_s


def _positive_int(overrides: Mapping[str, str], name: str) -> int | None:
    raw = overrides.get(name)
    if raw is None or str(raw).strip() == "":
        return None
    value = int(raw)
    if value <= 0:
        raise PlanError(f"{name} must be a positive integer, got {raw!r}")
    return value


def _util_override(overrides: Mapping[str, str], name: str) -> float | None:
    raw = overrides.get(name)
    if raw is None or str(raw).strip() == "":
        return None
    value = float(raw)
    if not 0.05 <= value <= 0.98:
        raise PlanError(f"{name} must be within [0.05, 0.98], got {raw!r}")
    return value


def _plan_external_policy(
    gpus: Sequence[Gpu], user_sim_local: bool, user_sim_weight_gib: float, ov: Mapping[str, str]
) -> EvalPlan:
    reasons = ["policy served by an external endpoint: worker count cannot be sized from local GPUs"]
    user_gpus: tuple[int, ...] = ()
    user_tp, user_len = 0, 0
    user_util = _util_override(ov, "USER_SIM_GPU_MEM_UTIL") or GPU_MEM_UTIL
    if user_sim_local:
        user_tp_fit = _smallest_tp(
            list(gpus), user_sim_weight_gib, USER_SIM_LEN_STEPS[-1], USER_SIM_KV_BYTES_PER_TOKEN
        )
        if user_tp_fit is None:
            raise PlanError(f"the local user-sim ({user_sim_weight_gib:.1f} GiB) does not fit on the visible GPUs")
        user_tp = user_tp_fit
        user_gpus = tuple(g.index for g in gpus[:user_tp])
        mem = min(g.mem_gib for g in gpus[:user_tp])
        user_len = _largest_len_step(
            USER_SIM_LEN_STEPS, _kv_tokens(mem, user_util, user_sim_weight_gib, user_tp, USER_SIM_KV_BYTES_PER_TOKEN)
        )
    workers = _positive_int(ov, "WORKERS") or EXTERNAL_POLICY_WORKERS
    timeout = _positive_int(ov, "EPISODE_TIMEOUT_S") or MIN_EPISODE_TIMEOUT_S
    seqs = _positive_int(ov, "USER_SIM_MAX_NUM_SEQS") or max(4, workers)
    return EvalPlan(
        policy_gpus=(),
        policy_tp=0,
        policy_gpu_mem_util=0.0,
        policy_max_model_len=0,
        policy_kv_tokens=0,
        user_sim_local=user_sim_local,
        user_sim_gpus=user_gpus,
        user_sim_tp=user_tp,
        user_sim_gpu_mem_util=user_util,
        user_sim_max_model_len=user_len,
        user_sim_max_num_seqs=seqs,
        shared_gpu=False,
        workers=workers,
        episode_timeout_s=timeout,
        reasons=reasons,
    )


def plan_eval(
    gpus: Sequence[Gpu],
    *,
    policy_weight_gib: float,
    user_sim_local: bool = True,
    policy_local: bool = True,
    user_sim_weight_gib: float = DEFAULT_USER_SIM_WEIGHT_GIB,
    overrides: Mapping[str, str] | None = None,
) -> EvalPlan:
    """Return the server placement, worker count and episode timeout for the visible ``gpus``.

    ``policy_local=False`` (policy served elsewhere) plans only the local user-sim and keeps default worker sizing.
    """
    ov = dict(overrides or {})
    if not gpus and (policy_local or user_sim_local):
        raise PlanError("no GPU visible: pass --vllm-url (and a user-sim endpoint) or run on a GPU host")
    gpus = list(gpus)
    if not policy_local:
        return _plan_external_policy(gpus, user_sim_local, user_sim_weight_gib, ov)
    reasons: list[str] = []
    max_len_ov = _positive_int(ov, "POLICY_MAX_MODEL_LEN")
    min_policy_tokens = max_len_ov or POLICY_MAX_MODEL_LEN
    shorter_context_hint = (
        "" if max_len_ov else " (POLICY_MAX_MODEL_LEN lowers the context, which is not the reported setup)"
    )
    min_user_tokens = USER_SIM_LEN_STEPS[-1]

    tp_p = _smallest_tp(gpus, policy_weight_gib, min_policy_tokens, POLICY_KV_BYTES_PER_TOKEN)
    if tp_p is None:
        raise PlanError(
            f"policy weights ({policy_weight_gib:.1f} GiB) leave under {min_policy_tokens:,} KV tokens on {len(gpus)}x {gpus[0].name} ({gpus[0].mem_gib:.0f} GiB): need more GPU memory{shorter_context_hint}"
        )
    policy_gpus = tuple(g.index for g in gpus[:tp_p])
    policy_mem = min(g.mem_gib for g in gpus[:tp_p])
    policy_util = GPU_MEM_UTIL
    user_gpus: tuple[int, ...] = ()
    user_tp = 0
    user_util = GPU_MEM_UTIL
    user_len = 0
    shared = False
    reasons.append(f"{len(gpus)} GPU(s) visible; policy fits on TP={tp_p}")

    if user_sim_local:
        rest = gpus[tp_p:]
        tp_u = _smallest_tp(rest, user_sim_weight_gib, min_user_tokens, USER_SIM_KV_BYTES_PER_TOKEN)
        if tp_u is not None:
            user_gpus = tuple(g.index for g in rest[:tp_u])
            user_tp = tp_u
            user_mem = min(g.mem_gib for g in rest[:tp_u])
            user_kv = _kv_tokens(user_mem, user_util, user_sim_weight_gib, tp_u, USER_SIM_KV_BYTES_PER_TOKEN)
            user_len = _largest_len_step(USER_SIM_LEN_STEPS, user_kv)
            reasons.append("user-sim gets its own GPU(s) {}".format(",".join(map(str, user_gpus))))
        elif len(gpus) == 1:
            shared = True
            mem = gpus[0].mem_gib
            budget = SHARED_GPU_MEM_UTIL * mem - policy_weight_gib - user_sim_weight_gib - 2 * RUNTIME_OVERHEAD_GIB
            min_pair = (
                min_policy_tokens * POLICY_KV_BYTES_PER_TOKEN + min_user_tokens * USER_SIM_KV_BYTES_PER_TOKEN
            ) / GIB
            if budget < min_pair:
                raise PlanError(
                    f"policy ({policy_weight_gib:.1f} GiB) and local user-sim ({user_sim_weight_gib:.1f} GiB) do not fit on one {mem:.0f} GiB GPU "
                    f"({max(budget, 0.0):.1f} GiB of KV left, {min_pair:.1f} needed): add a GPU or use a hosted user-sim "
                    f"(--user-sim-provider / --user-sim-base-url){shorter_context_hint}"
                )
            min_user_gib = min_user_tokens * USER_SIM_KV_BYTES_PER_TOKEN / GIB
            user_kv_gib = max(min_user_gib, SHARED_USER_SIM_KV_FRACTION * budget)
            policy_kv_gib = budget - user_kv_gib
            policy_util = round((policy_weight_gib + RUNTIME_OVERHEAD_GIB + policy_kv_gib) / mem, 3)
            user_util = round((user_sim_weight_gib + RUNTIME_OVERHEAD_GIB + user_kv_gib) / mem, 3)
            user_gpus, user_tp = policy_gpus, 1
            user_len = _largest_len_step(USER_SIM_LEN_STEPS, int(user_kv_gib * GIB / USER_SIM_KV_BYTES_PER_TOKEN))
            reasons.append(f"one GPU hosts both servers: KV split {policy_kv_gib:.1f}/{user_kv_gib:.1f} GiB")
        else:
            raise PlanError(
                f"{len(gpus)} GPU(s) cannot host the policy (TP={tp_p}) plus a local user-sim: add GPUs or use a hosted "
                f"user-sim (--user-sim-provider / --user-sim-base-url){shorter_context_hint}"
            )

    util_ov = _util_override(ov, "POLICY_GPU_MEM_UTIL")
    if util_ov is not None:
        policy_util = util_ov
        reasons.append(f"POLICY_GPU_MEM_UTIL override {util_ov}")
    util_ov = _util_override(ov, "USER_SIM_GPU_MEM_UTIL")
    if util_ov is not None and user_sim_local:
        user_util = util_ov
        reasons.append(f"USER_SIM_GPU_MEM_UTIL override {util_ov}")

    kv_tokens = _kv_tokens(policy_mem, policy_util, policy_weight_gib, tp_p, POLICY_KV_BYTES_PER_TOKEN)
    max_len = min_policy_tokens
    if kv_tokens < max_len:
        raise PlanError(
            f"the policy KV cache holds ~{kv_tokens:,} tokens at gpu_mem_util {policy_util}, below max_model_len {max_len:,}{shorter_context_hint}"
        )
    reasons.append(
        f"POLICY_MAX_MODEL_LEN override {max_len}" if max_len_ov else f"max_model_len {max_len}, the reported setup"
    )

    workers_ov = _positive_int(ov, "WORKERS")
    if workers_ov is not None:
        workers = workers_ov
        reasons.append(f"WORKERS override {workers}")
    else:
        workers = max(MIN_WORKERS, min(MAX_WORKERS, kv_tokens // KV_TOKENS_PER_WORKER))
        reasons.append(
            f"workers {workers}: ~{kv_tokens:,} KV tokens / {KV_TOKENS_PER_WORKER:,} tokens per concurrent episode, clamped to [{MIN_WORKERS}, {MAX_WORKERS}]"
        )

    turn_s = estimate_turn_seconds(gpus[0], policy_weight_gib, tp_p)
    timeout_ov = _positive_int(ov, "EPISODE_TIMEOUT_S")
    if timeout_ov is not None:
        timeout = timeout_ov
        reasons.append(f"EPISODE_TIMEOUT_S override {timeout}")
    else:
        timeout = max(MIN_EPISODE_TIMEOUT_S, int(math.ceil(MAX_TURNS * TIMEOUT_SAFETY * turn_s / 60.0)) * 60)
        reasons.append(f"timeout {timeout}s from ~{turn_s:.1f}s/turn on {gpus[0].name}")

    est_min = int(math.ceil(LARGEST_SPLIT_TASKS * TURNS_PER_EPISODE * turn_s / workers / 60.0))
    reasons.append(
        f"estimated ~{est_min} min per seed on the {LARGEST_SPLIT_TASKS}-task split (limit {SEED_TIME_LIMIT_MIN} min)"
    )
    if est_min > SEED_TIME_LIMIT_MIN:
        reasons.append("WARNING: estimate exceeds the per-seed limit; add GPUs or a faster GPU")

    seqs_ov = _positive_int(ov, "USER_SIM_MAX_NUM_SEQS")
    user_seqs = seqs_ov if seqs_ov is not None else max(4, workers)

    return EvalPlan(
        policy_gpus=policy_gpus,
        policy_tp=tp_p,
        policy_gpu_mem_util=round(policy_util, 3),
        policy_max_model_len=max_len,
        policy_kv_tokens=kv_tokens,
        user_sim_local=user_sim_local,
        user_sim_gpus=user_gpus,
        user_sim_tp=user_tp,
        user_sim_gpu_mem_util=round(user_util, 3),
        user_sim_max_model_len=user_len,
        user_sim_max_num_seqs=user_seqs,
        shared_gpu=shared,
        workers=workers,
        episode_timeout_s=timeout,
        reasons=reasons,
    )


def parse_gpu_spec(spec: str) -> list[Gpu]:
    """Parse ``"NVIDIA L40S:45.0,NVIDIA L40S:45.0"`` (name:GiB per GPU) into indexed GPUs."""
    gpus = []
    for idx, item in enumerate(s for s in spec.split(",") if s.strip()):
        name, _, mem = item.rpartition(":")
        if not name or not mem:
            raise PlanError(f"bad GPU spec item {item!r}; expected '<name>:<GiB>'")
        gpus.append(Gpu(idx, name.strip(), float(mem)))
    return gpus


def parse_nvidia_smi_csv(text: str) -> list[Gpu]:
    """Parse ``nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits`` (MiB)."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        gpus.append(Gpu(int(parts[0]), ",".join(parts[1:-1]), float(parts[-1]) / 1024.0))
    return gpus


def detect_gpus(visible_devices: str | None = None, timeout_s: float = 20.0) -> list[Gpu]:
    """Query ``nvidia-smi``; ``visible_devices`` (CUDA_VISIBLE_DEVICES) filters by index."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise PlanError(f"nvidia-smi failed ({exc}): is an NVIDIA driver installed?") from exc
    gpus = parse_nvidia_smi_csv(out)
    if visible_devices:
        wanted = [v.strip() for v in visible_devices.split(",") if v.strip()]
        by_index = {str(g.index): g for g in gpus}
        missing = [w for w in wanted if w not in by_index]
        if missing:
            raise PlanError(f"CUDA_VISIBLE_DEVICES lists unknown GPU(s) {missing}; nvidia-smi sees {sorted(by_index)}")
        gpus = [by_index[w] for w in wanted]
    return gpus


def _collect_overrides(env: Mapping[str, str]) -> dict[str, str]:
    overrides = {name: env[name] for name in OVERRIDE_ENV_NAMES if env.get(name)}
    if "WORKERS" not in overrides and env.get("APPWORLD_MAX_WORKERS"):
        overrides["WORKERS"] = env["APPWORLD_MAX_WORKERS"]
    return overrides


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan", help="print the plan as shell assignments (or text/json)")
    p_plan.add_argument(
        "--gpu-spec", default=os.environ.get("REPRODUCE_EVAL_GPU_SPEC", ""), help="name:GiB,... instead of nvidia-smi"
    )
    p_plan.add_argument("--policy-weight-gib", type=float, required=True)
    p_plan.add_argument("--user-sim-weight-gib", type=float, default=DEFAULT_USER_SIM_WEIGHT_GIB)
    p_plan.add_argument("--user-sim", choices=("local", "external"), default="local")
    p_plan.add_argument("--policy", choices=("local", "external"), default="local")
    p_plan.add_argument("--workers", type=int, default=None, help="beats the WORKERS env override")
    p_plan.add_argument("--format", choices=("shell", "text", "json"), default="shell")
    args = parser.parse_args(argv)

    overrides = _collect_overrides(os.environ)
    if args.workers is not None:
        overrides["WORKERS"] = str(args.workers)
    try:
        needs_gpus = args.policy == "local" or args.user_sim == "local"
        gpus = (
            parse_gpu_spec(args.gpu_spec)
            if args.gpu_spec
            else (detect_gpus(os.environ.get("CUDA_VISIBLE_DEVICES")) if needs_gpus else [])
        )
        plan = plan_eval(
            gpus,
            policy_weight_gib=args.policy_weight_gib,
            user_sim_local=args.user_sim == "local",
            policy_local=args.policy == "local",
            user_sim_weight_gib=args.user_sim_weight_gib,
            overrides=overrides,
        )
    except (PlanError, ValueError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2
    if args.format == "json":
        sys.stdout.write(json.dumps(asdict(plan), indent=2) + "\n")
    elif args.format == "text":
        sys.stdout.write(plan.describe() + "\n")
    else:
        sys.stdout.write(plan.to_shell() + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
