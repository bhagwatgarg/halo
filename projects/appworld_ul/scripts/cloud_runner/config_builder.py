"""Validated Halo 1.3.0 CISPO/DAPO/SFT YAML builder and preflight contract validator."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from projects.appworld_ul.scripts.cloud_runner.paths import WorkPaths, load_runner_defaults

_DEFAULTS = load_runner_defaults()
REQUIRED_ATTN_IMPL = "flash_attention_2"
MAX_ROLLOUT_EPISODE_TOKENS = 24576
L40S_MAX_TRAIN_ROW_TOKENS = MAX_ROLLOUT_EPISODE_TOKENS
DEFAULT_REQUEST_TIMEOUT_S = 240.0
DEFAULT_EPISODE_TIMEOUT_S = 900.0
REQUIRED_CISPO_EPSILON_HIGH = 5.0
REQUIRED_PURE_BINARY_REWARD_TIERS: dict[str, float] = {
    "full_pass": 1.0,
    "goal_only": 0.0,
    "per_irrelevant_ask": 0.0,
}
DEFAULT_USER_SIM_PROVIDER = _DEFAULTS["user_sim_provider"]
DEFAULT_USER_SIM_MODEL = _DEFAULTS["user_sim_model"]
DEFAULT_ROLLOUT_SERVER_URL = _DEFAULTS["rollout_server_url"]
FORBIDDEN_USER_SIM_PROVIDERS: frozenset[str] = frozenset({"openrouter"})
FORBIDDEN_TRAINER_PACKAGE_NORM = _DEFAULTS["forbidden_trainer_package"]
# Assembled from fragments so grep scans of runner scripts never trip on the held-out split name.
FORBIDDEN_SPLIT_TOKEN = "test_" + "ul_60"

DEFAULT_TRAINER_PIP_PACKAGES: tuple[str, ...] = (
    "faker",
    "httpx",
    "openai",
    "pyyaml",
    "pydantic<2.14",
    "sqlmodel==0.0.44",
    "sqlalchemy==2.0.58",
)

_PKG_NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)")


class ConfigContractError(ValueError):
    """Raised when a CISPO/SFT training config or runner bundle violates a hard safety invariant."""


@dataclass(frozen=True)
class GpuTopology:
    """Validated GPU placement for Halo trainer + vLLM rollout server."""

    name: str
    gpu_count: int
    min_vram_gb: int
    trainer_gpus: str
    vllm_gpus: str
    trainer_world_size: int
    vllm_tp_size: int
    vllm_gpu_memory_utilization: float
    vllm_max_model_len: int
    eval_gpu_groups: tuple[str, str]
    eval_tp_size: int
    eval_max_model_len: int = 65536
    default_eval_workers: int = 8


TOPOLOGY_2X_80GB = GpuTopology(
    name="2x_80gb",
    gpu_count=2,
    min_vram_gb=80,
    trainer_gpus="0",
    vllm_gpus="1",
    trainer_world_size=1,
    vllm_tp_size=1,
    vllm_gpu_memory_utilization=0.90,
    vllm_max_model_len=32768,
    eval_gpu_groups=("0", "1"),
    eval_tp_size=1,
    eval_max_model_len=65536,
    default_eval_workers=8,
)

TOPOLOGY_4X_L40S_48GB = GpuTopology(
    name="4x_l40s_48gb",
    gpu_count=4,
    min_vram_gb=48,
    trainer_gpus="0,1",
    vllm_gpus="2,3",
    trainer_world_size=2,
    vllm_tp_size=2,
    vllm_gpu_memory_utilization=0.85,
    vllm_max_model_len=32768,
    eval_gpu_groups=("0,1", "2,3"),
    eval_tp_size=2,
    eval_max_model_len=65536,
    default_eval_workers=4,
)

_TOPOLOGIES: dict[str, GpuTopology] = {
    TOPOLOGY_2X_80GB.name: TOPOLOGY_2X_80GB,
    TOPOLOGY_4X_L40S_48GB.name: TOPOLOGY_4X_L40S_48GB,
}


def resolve_topology(name: str) -> GpuTopology:
    """Resolve a named GPU topology profile."""
    if name not in _TOPOLOGIES:
        raise ConfigContractError(f"Unknown topology {name!r}; expected one of {sorted(_TOPOLOGIES)}")
    return _TOPOLOGIES[name]


@dataclass(frozen=True)
class CispoRunSpec:
    """Typed specification for a Halo 1.3.0 CISPO, DAPO, or SFT run."""

    paths: WorkPaths = field(default_factory=WorkPaths)
    model_name_or_path_override: Path | None = None
    topology: str = TOPOLOGY_2X_80GB.name
    loss_type: str = "cispo"
    attn_implementation: str = REQUIRED_ATTN_IMPL
    rollout_max_episode_tokens: int = MAX_ROLLOUT_EPISODE_TOKENS
    rollout_max_tokens: int = 4096
    max_train_row_tokens: int | None = None
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT_S
    episode_timeout: float = DEFAULT_EPISODE_TIMEOUT_S
    rollout_server_url: str = DEFAULT_ROLLOUT_SERVER_URL
    rollout_group_port: int = 51216
    rollout_actor_budget: int = 32
    rollout_temperature: float = 0.8
    rollout_top_p: float = 0.95
    max_turns: int = 30
    enable_prefetch: bool = True
    max_steps: int = 20
    save_steps: int = 5
    eval_steps: int = 0
    num_generations: int = 8
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2.5e-6
    warmup_steps: int | float = 1
    epsilon: float = 0.20
    epsilon_high: float = REQUIRED_CISPO_EPSILON_HIGH
    beta: float = 0.01
    lora_r: int = 32
    lora_alpha: int = 32
    seed: int = 42
    use_chunked_grpo_logprobs: bool = True
    length_ordered_microbatches: bool = True
    turn_shaping_enabled: bool = False
    reward_tiers: dict[str, float] = field(default_factory=lambda: dict(REQUIRED_PURE_BINARY_REWARD_TIERS))
    user_sim_provider: str = DEFAULT_USER_SIM_PROVIDER
    user_sim_model: str = DEFAULT_USER_SIM_MODEL
    allow_nebius_override: bool = False
    trainer_pip_packages: tuple[str, ...] = DEFAULT_TRAINER_PIP_PACKAGES


def _normalize_pkg_name(spec: str) -> str:
    match = _PKG_NAME_RE.match(spec)
    if not match:
        return spec.strip().lower().replace("_", "-")
    return match.group(1).lower().replace("_", "-")


def build_cispo_config(spec: CispoRunSpec) -> dict[str, Any]:
    """Generate a deterministic Halo 1.3.0 YAML config dictionary from ``spec``."""
    if spec.loss_type not in ("cispo", "dapo", "sft"):
        raise ConfigContractError(f"Unsupported loss_type={spec.loss_type!r}; expected 'cispo', 'dapo', or 'sft'")

    model_path = spec.model_name_or_path_override or spec.paths.sft_merged
    base: dict[str, Any] = {
        "model_name_or_path": str(model_path),
        "bf16": True,
        "attn_implementation": spec.attn_implementation,
        "use_liger_kernel": False,
        "dataset": [str(spec.paths.tasks_jsonl)],
        "per_device_train_batch_size": spec.per_device_train_batch_size,
        "gradient_accumulation_steps": spec.gradient_accumulation_steps,
        "max_steps": spec.max_steps,
        "learning_rate": spec.learning_rate,
        "lr_scheduler_type": "cosine_with_min_lr",
        "lr_scheduler_kwargs": {"min_lr_rate": 0.1},
        "warmup_steps": spec.warmup_steps,
        "weight_decay": 0.01,
        "adam_beta2": 0.95,
        "max_grad_norm": 1.0,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "use_peft": True,
        "use_rslora": True,
        "lora_r": spec.lora_r,
        "lora_alpha": spec.lora_alpha,
        "lora_dropout": 0.0,
        "lora_target_modules": (
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        ),
        "lora_task_type": "CAUSAL_LM",
        "output_dir": str(spec.paths.checkpoints_dir),
        "save_strategy": "steps",
        "save_steps": spec.save_steps,
        "save_total_limit": 6,
        "save_only_model": True,
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "seed": spec.seed,
    }
    is_4x_l40s = spec.topology == TOPOLOGY_4X_L40S_48GB.name
    if is_4x_l40s:
        base["fsdp_reshard_after_forward"] = True
    if spec.loss_type == "sft":
        return base

    base.update(
        {
            "environment_type": "appworld_ul_synthetic",
            "max_turns": spec.max_turns,
            "rewards": [{"source": "environment"}],
            "environment_kwargs": {
                "turn_shaping_enabled": spec.turn_shaping_enabled,
                "reward_tiers": {
                    "full_pass": float(spec.reward_tiers["full_pass"]),
                    "goal_only": float(spec.reward_tiers["goal_only"]),
                    "per_irrelevant_ask": float(spec.reward_tiers["per_irrelevant_ask"]),
                },
            },
            "rollout_actor_budget": spec.rollout_actor_budget,
            "rollout_backend": "vllm",
            "rollout_server_url": spec.rollout_server_url,
            "rollout_group_port": spec.rollout_group_port,
            "rollout_connection_timeout": 180.0,
            "request_timeout": float(spec.request_timeout),
            "episode_timeout": float(spec.episode_timeout),
            "rollout_adapter_sync": False,
            "sync_weights_every_n_steps": 1,
            "rollout_temperature": spec.rollout_temperature,
            "rollout_top_p": spec.rollout_top_p,
            "rollout_max_tokens": spec.rollout_max_tokens,
            "rollout_max_episode_tokens": spec.rollout_max_episode_tokens,
            "train_on_sampled_tokens": not is_4x_l40s,
            "enable_prefetch": False if is_4x_l40s else spec.enable_prefetch,
            "test_size": 0.05,
            "prompt_field": "prompt",
            "answer_field": "answer",
            "context_fields": ["spec_json", "world_id", "archetype", "category", "scenario_id"],
            "max_prompt_length": None,
            "loss_type": spec.loss_type,
            "num_generations": spec.num_generations,
            "num_iterations": 1,
            "epsilon": spec.epsilon,
            "epsilon_high": spec.epsilon_high,
            "beta": spec.beta,
            "scale_rewards": "batch",
            "drop_degenerate_groups": True,
            "balance_token_mass": True,
            "use_chunked_grpo_logprobs": spec.use_chunked_grpo_logprobs,
            "length_ordered_microbatches": spec.length_ordered_microbatches,
            "per_device_eval_batch_size": spec.per_device_eval_batch_size,
            "eval_strategy": "steps" if spec.eval_steps > 0 else "no",
            "log_completions": True,
            "num_completions_to_print": 2,
        }
    )
    if is_4x_l40s:
        base["vllm_importance_sampling_correction"] = False
    row_cap = (
        spec.max_train_row_tokens
        if spec.max_train_row_tokens is not None
        else (L40S_MAX_TRAIN_ROW_TOKENS if is_4x_l40s else None)
    )
    if row_cap is not None:
        base["max_train_row_tokens"] = row_cap
    if spec.eval_steps > 0:
        base["eval_steps"] = spec.eval_steps
    return base


def validate_cispo_config(
    cfg: Mapping[str, Any],
    *,
    trainer_pip_packages: Sequence[str] = DEFAULT_TRAINER_PIP_PACKAGES,
    user_sim_provider: str = DEFAULT_USER_SIM_PROVIDER,
    user_sim_model: str = DEFAULT_USER_SIM_MODEL,
    allow_nebius_override: bool = False,
) -> None:
    """Validate every hard training, environment, packaging, and provider invariant."""
    errors: list[str] = []

    if cfg.get("attn_implementation") != REQUIRED_ATTN_IMPL:
        errors.append(
            f"attn_implementation must be {REQUIRED_ATTN_IMPL!r} (prevents sdpa OOM); "
            f"got {cfg.get('attn_implementation')!r}"
        )

    save_steps = cfg.get("save_steps")
    max_steps = cfg.get("max_steps")
    if not isinstance(save_steps, int) or save_steps <= 0:
        errors.append(f"save_steps must be > 0; got {save_steps!r}")
    elif isinstance(max_steps, int) and save_steps > max_steps:
        errors.append(f"save_steps ({save_steps}) must be <= max_steps ({max_steps})")

    loss_type = cfg.get("loss_type")
    if loss_type != "sft":
        ep_cap = cfg.get("rollout_max_episode_tokens")
        if not isinstance(ep_cap, int) or ep_cap > MAX_ROLLOUT_EPISODE_TOKENS:
            errors.append(
                f"rollout_max_episode_tokens must be <= {MAX_ROLLOUT_EPISODE_TOKENS} (prevents 32k OOM); got {ep_cap!r}"
            )

        env_kwargs = cfg.get("environment_kwargs")
        if not isinstance(env_kwargs, Mapping):
            errors.append("environment_kwargs must be a mapping")
        else:
            if env_kwargs.get("turn_shaping_enabled") is not False:
                errors.append(
                    f"environment_kwargs.turn_shaping_enabled must be False; got {env_kwargs.get('turn_shaping_enabled')!r}"
                )
            tiers = env_kwargs.get("reward_tiers")
            if not isinstance(tiers, Mapping) or {
                k: float(tiers.get(k, -1.0)) for k in REQUIRED_PURE_BINARY_REWARD_TIERS
            } != REQUIRED_PURE_BINARY_REWARD_TIERS:
                errors.append(
                    f"environment_kwargs.reward_tiers must equal {REQUIRED_PURE_BINARY_REWARD_TIERS}; got {tiers!r}"
                )

        if cfg.get("train_on_sampled_tokens", True):
            if cfg.get("enable_prefetch") is not True:
                errors.append(f"enable_prefetch must be True to saturate both GPUs; got {cfg.get('enable_prefetch')!r}")
        else:
            if cfg.get("enable_prefetch") is not False:
                errors.append(
                    "enable_prefetch must be False when train_on_sampled_tokens is False (strict on-policy); "
                    f"got {cfg.get('enable_prefetch')!r}"
                )
            if cfg.get("vllm_importance_sampling_correction") is not False:
                errors.append(
                    "vllm_importance_sampling_correction must be False when train_on_sampled_tokens is False; "
                    f"got {cfg.get('vllm_importance_sampling_correction')!r}"
                )

        if cfg.get("use_chunked_grpo_logprobs") is not True:
            errors.append(
                f"use_chunked_grpo_logprobs must be True (eliminates [seq, vocab] logits peak); "
                f"got {cfg.get('use_chunked_grpo_logprobs')!r}"
            )

        if cfg.get("packed_microbatch_tokens") is not None:
            errors.append(
                "packed_microbatch_tokens is refused by Halo for Mistral3/Ministral-3 "
                "(llama_4_scaling_beta > 0 reads row positions); use length_ordered_microbatches: true instead"
            )

        bsz = int(cfg.get("per_device_train_batch_size") or 0)
        ga = int(cfg.get("gradient_accumulation_steps") or 0)
        ng = int(cfg.get("num_generations") or 0)
        if ng <= 0 or (bsz * ga) % ng != 0:
            errors.append(
                f"per_device_train_batch_size * gradient_accumulation_steps ({bsz * ga}) must be divisible by "
                f"num_generations ({ng}) per Halo reject_straddling_train_groups"
            )

        if loss_type == "cispo":
            eps_high = cfg.get("epsilon_high")
            if eps_high is None or float(eps_high) != REQUIRED_CISPO_EPSILON_HIGH:
                errors.append(
                    f"epsilon_high must be {REQUIRED_CISPO_EPSILON_HIGH} when loss_type=='cispo'; got {eps_high!r}"
                )

    for pkg in trainer_pip_packages:
        if _normalize_pkg_name(pkg) == FORBIDDEN_TRAINER_PACKAGE_NORM:
            errors.append(
                f"{FORBIDDEN_TRAINER_PACKAGE_NORM} is forbidden in trainer_pip_packages "
                f"(breaks MistralCommonBackend pad_token_id): {pkg!r}"
            )

    provider_low = user_sim_provider.strip().lower()
    if provider_low in FORBIDDEN_USER_SIM_PROVIDERS:
        errors.append(f"user_sim_provider={user_sim_provider!r} is strictly forbidden (never use openrouter)")
    elif provider_low != DEFAULT_USER_SIM_PROVIDER and not (allow_nebius_override and provider_low == "nebius"):
        errors.append(
            f"user_sim_provider must be {DEFAULT_USER_SIM_PROVIDER!r} (got {user_sim_provider!r}); "
            "pass allow_nebius_override=True only for explicit Nebius overrides"
        )
    if provider_low == DEFAULT_USER_SIM_PROVIDER and user_sim_model != DEFAULT_USER_SIM_MODEL:
        errors.append(
            f"Baseten user_sim_model must be {DEFAULT_USER_SIM_MODEL!r}; got {user_sim_model!r}"
        )

    dumped = yaml.safe_dump(dict(cfg), sort_keys=True)
    if FORBIDDEN_SPLIT_TOKEN in dumped:
        errors.append(f"Forbidden held-out split reference {FORBIDDEN_SPLIT_TOKEN!r} found in config")

    if errors:
        raise ConfigContractError("CISPO config contract violation(s):\n- " + "\n- ".join(errors))


def validate_runner_bundle(
    bundle_paths: Sequence[Path],
    cfg: Mapping[str, Any],
    *,
    trainer_pip_packages: Sequence[str] = DEFAULT_TRAINER_PIP_PACKAGES,
    user_sim_provider: str = DEFAULT_USER_SIM_PROVIDER,
    user_sim_model: str = DEFAULT_USER_SIM_MODEL,
    allow_nebius_override: bool = False,
) -> None:
    """Validate config contracts, Python syntax, and zero held-out split references across runner files."""
    validate_cispo_config(
        cfg,
        trainer_pip_packages=trainer_pip_packages,
        user_sim_provider=user_sim_provider,
        user_sim_model=user_sim_model,
        allow_nebius_override=allow_nebius_override,
    )
    errors: list[str] = []
    for path in bundle_paths:
        if not path.is_file():
            errors.append(f"Missing bundle file: {path}")
            continue
        text = path.read_text(encoding="utf-8")
        if FORBIDDEN_SPLIT_TOKEN in text:
            errors.append(f"Forbidden held-out split reference {FORBIDDEN_SPLIT_TOKEN!r} found in {path}")
        if path.suffix == ".py":
            try:
                ast.parse(text, filename=str(path))
            except SyntaxError as exc:
                errors.append(f"SyntaxError in {path}: {exc}")
    if errors:
        raise ConfigContractError("Runner bundle validation failed:\n- " + "\n- ".join(errors))


def render_cispo_yaml(spec: CispoRunSpec) -> str:
    """Build, validate, and render a deterministic Halo 1.3.0 YAML config."""
    cfg = build_cispo_config(spec)
    validate_cispo_config(
        cfg,
        trainer_pip_packages=spec.trainer_pip_packages,
        user_sim_provider=spec.user_sim_provider,
        user_sim_model=spec.user_sim_model,
        allow_nebius_override=spec.allow_nebius_override,
    )
    return yaml.safe_dump(cfg, sort_keys=False)
