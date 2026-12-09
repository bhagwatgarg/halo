#!/usr/bin/env python
"""Modal 1x B200 Halo 1.3.0 SFT training, PEFT merge, and 128k Multi-LoRA vLLM eval pipeline for Ministral-3-14B.

Usage (requires ``MODAL_IMAGE_BUILDER_VERSION=2025.06`` and valid Modal auth):
  # 1. Upload local SFT JSONL and YAML config to Modal Volume `halo-runs` (/mnt/halo)
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/appworld_ul/scripts/modal_train_and_eval.py \
      --action upload_data --local-dataset /path/to/sft_train.jsonl \
      --local-config projects/appworld_ul/configs/sft_ministral3_14b_rslora.yaml

  # 2. Pre-cache mistralai/Ministral-3-14B-Instruct-2512-BF16 on CPU ($0 GPU)
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/appworld_ul/scripts/modal_train_and_eval.py::precache_model

  # 3. Launch 1x B200 Halo SFT rsLoRA training
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/appworld_ul/scripts/modal_train_and_eval.py::train_sft \
      --dataset-remote /mnt/halo/datasets/appworld_ul/sft_train.jsonl

  # 4. Merge a specific checkpoint into a standalone BF16 model (+ preserve params.json & Mistral tokenizer)
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/appworld_ul/scripts/modal_train_and_eval.py::merge_checkpoint \
      --adapter-dir /mnt/halo/checkpoints/sft-ministral3-14b-rslora/checkpoint-48 \
      --output-dir /mnt/halo/checkpoints/sft-ministral3-14b-merged-step48

  # 5. Serve 128k BF16 vLLM with optional multi-LoRA checkpoint switching
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal serve projects/appworld_ul/scripts/modal_train_and_eval.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

try:
    import modal
except ImportError:  # pragma: no cover - host unit-test venv without modal installed
    modal = None  # type: ignore[assignment]

VOLUME_NAME = "halo-runs"
# Written beside a merge train_grpo_offline makes, naming the adapter it merged.
MERGED_FROM_FILE = "halo_merged_from.txt"
VOLUME_MOUNT = "/mnt/halo"

_DEFAULT_PROFILE_FALLBACK: dict[str, Any] = {
    "name": "ministral3_14b",
    "model_id": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
    "cached_model_dir": f"{VOLUME_MOUNT}/hf/ministral3-14b-bf16",
    "modal_app_name": "halo-appworld-ul-ministral3-14b",
    "sft_config": "projects/appworld_ul/configs/sft_ministral3_14b_rslora.yaml",
    "grpo_config": "projects/appworld_ul/configs/grpo_ministral3_14b_offline.yaml",
    "sft_output_dir": f"{VOLUME_MOUNT}/checkpoints/sft-ministral3-14b-rslora",
    "vllm_gpu": "H100",
    "vllm_config_format": "mistral",
    "vllm_tokenizer_mode": "mistral",
    "vllm_max_model_len": 131072,
    "vllm_general_max_model_len": 131072,
    "vllm_dev_reasoning_parser": None,
    "vllm_general_tool_call_parser": "mistral",
    "vllm_general_reasoning_parser": None,
    "vllm_extra_args": [],
    "chat_template": None,
    "is_mistral": True,
    "supports_vllm_lora": True,
}
VLLM_TEMPLATES_REMOTE_DIR = "/templates"


def _load_active_profile() -> dict[str, Any]:
    """Load the active model profile from ``configs/model_profiles.yaml`` when the checkout is present."""
    candidates = (
        Path(__file__).resolve().parents[1] / "configs" / "model_profiles.yaml",
        Path("/fork/projects/appworld_ul/configs/model_profiles.yaml"),
    )
    registry_path = next((p for p in candidates if p.is_file()), None)
    if registry_path is None:
        return dict(_DEFAULT_PROFILE_FALLBACK)
    data = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    profiles = data.get("profiles") or {}
    chosen = os.environ.get("APPWORLD_MODEL_PROFILE", "").strip() or str(data.get("default_profile", "ministral3_14b"))
    if chosen not in profiles:
        raise ValueError(f"Unknown APPWORLD_MODEL_PROFILE={chosen!r}; available: {sorted(profiles)}")
    resolved = dict(_DEFAULT_PROFILE_FALLBACK)
    resolved.update(profiles[chosen])
    resolved["name"] = chosen
    return resolved


ACTIVE_PROFILE = _load_active_profile()
APP_NAME = os.environ.get("APPWORLD_MODAL_APP_NAME", "").strip() or str(ACTIVE_PROFILE["modal_app_name"])

HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
HALO_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
WHITEHALO_SPEC = "whitehalo==1.3.0"

DEFAULT_MODEL_ID = str(ACTIVE_PROFILE["model_id"])
DEFAULT_CACHED_MODEL_DIR = str(ACTIVE_PROFILE["cached_model_dir"])
DEFAULT_LOCAL_CONFIG = str(ACTIVE_PROFILE["sft_config"])
DEFAULT_REMOTE_CONFIG = f"{VOLUME_MOUNT}/configs/{Path(DEFAULT_LOCAL_CONFIG).name}"
DEFAULT_REMOTE_DATASET = f"{VOLUME_MOUNT}/datasets/appworld_ul/sft_train.jsonl"
DEFAULT_OUTPUT_DIR = str(ACTIVE_PROFILE["sft_output_dir"])
DEFAULT_IS_MISTRAL = bool(ACTIVE_PROFILE.get("is_mistral", True))

DEFAULT_MAX_LENGTH = 16384
DEFAULT_BUMP_MAX_LENGTH = 24576
# The eval server's context (APPWORLD_VLLM_MAX_MODEL_LEN). A 30-turn dev episode can pass 64k, and vLLM refuses the
# turn that does; Ministral 3 and Nemotron 3.5 take 262144 positions, and 128k avoids mid-episode context overflow.
DEFAULT_VLLM_MAX_MODEL_LEN = int(ACTIVE_PROFILE.get("vllm_max_model_len", 131072))
DEFAULT_VLLM_MAX_LORA_RANK = 64
DEFAULT_VLLM_GPU = str(ACTIVE_PROFILE.get("vllm_gpu", "H100"))
DEFAULT_VLLM_CONFIG_FORMAT = str(ACTIVE_PROFILE.get("vllm_config_format", "mistral"))
DEFAULT_VLLM_TOKENIZER_MODE = str(ACTIVE_PROFILE.get("vllm_tokenizer_mode", "mistral"))
DEFAULT_VLLM_CHAT_TEMPLATE = (
    f"{VLLM_TEMPLATES_REMOTE_DIR}/{Path(str(ACTIVE_PROFILE['chat_template'])).name}"
    if ACTIVE_PROFILE.get("chat_template")
    else None
)
DEFAULT_VLLM_EXTRA_ARGS: tuple[str, ...] = tuple(str(x) for x in (ACTIVE_PROFILE.get("vllm_extra_args") or ()))
DEFAULT_VLLM_DEV_REASONING_PARSER = str(ACTIVE_PROFILE.get("vllm_dev_reasoning_parser") or "") or None

# Training runs this checkout's Halo, not the image's: a judge retraining from the fork mounts the checkout at
# /workspace, so a fresh root here keeps no file the checkout deleted, and its path in the log tells the two apart.
FORK_ROOT = "/fork"
FORK_DIRS: tuple[str, ...] = ("halo", "scripts", "jinja-templates", "projects/appworld_ul")
FORK_IGNORE: tuple[str, ...] = (".venv", ".cache", ".appworld_data", "__pycache__", "*.pyc")

HALO_TRAIN_ENV: dict[str, str] = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": f"{VOLUME_MOUNT}/hf",
    "HF_DATASETS_CACHE": f"{VOLUME_MOUNT}/hf/datasets",
    "TMPDIR": f"{VOLUME_MOUNT}/tmp",
    "HALO_DATA_ROOT": VOLUME_MOUNT,
    "HALO_IN_CONTAINER": "1",
}

MISTRAL_SERVING_PATTERNS: tuple[str, ...] = (
    "params.json",
    "tekken.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
)


def compute_length_percentiles(lengths: Sequence[int]) -> dict[str, int]:
    """Compute exact count, p50, p90, p99, and max over a sequence of integer lengths."""
    if not lengths:
        return {"count": 0, "p50": 0, "p90": 0, "p99": 0, "max": 0}
    ordered = sorted(int(x) for x in lengths)
    n = len(ordered)

    def _pct(p: float) -> int:
        idx = max(0, min(n - 1, math.ceil(p * n) - 1))
        return ordered[idx]

    return {
        "count": n,
        "p50": _pct(0.50),
        "p90": _pct(0.90),
        "p99": _pct(0.99),
        "max": ordered[-1],
    }


def decide_max_length(
    base_max_length: int,
    p99_tokens: int,
    *,
    bump_target: int = DEFAULT_BUMP_MAX_LENGTH,
    hard_cap: int = DEFAULT_BUMP_MAX_LENGTH,
) -> int:
    """Bump ``max_length`` to ``min(hard_cap, bump_target)`` when ``p99_tokens > base_max_length``."""
    base = int(base_max_length)
    cap = max(base, int(hard_cap))
    target = min(cap, max(base, int(bump_target)))
    if int(p99_tokens) > base:
        return target
    return base


def _row_char_length(messages: Sequence[Mapping[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, Mapping):
                    total += len(str(part.get("text", "")))
                else:
                    total += len(str(part))
    return total


def _tokenize_conversation(messages: list[dict[str, Any]], tokenizer: Any | None) -> int:
    if tokenizer is None:
        return max(1, math.ceil(_row_char_length(messages) / 4.0))
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
            if isinstance(rendered, Mapping) and "input_ids" in rendered:
                return len(rendered["input_ids"])
            return len(rendered)
        except Exception:
            pass
    joined = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in messages)
    if hasattr(tokenizer, "encode"):
        return len(tokenizer.encode(joined, add_special_tokens=True))
    return max(1, math.ceil(len(joined) / 4.0))


def inspect_jsonl_lengths(
    jsonl_path: Path | str,
    *,
    conversation_field: str = "messages",
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Scan a conversation JSONL file and report char and token length percentiles (p50/p90/p99/max)."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"SFT dataset JSONL not found: {path}")

    char_lengths: list[int] = []
    token_lengths: list[int] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            if conversation_field not in row:
                raise KeyError(
                    f"{path}:{lineno} missing conversation_field {conversation_field!r} (keys: {sorted(row)})"
                )
            messages = row[conversation_field]
            if not isinstance(messages, list):
                raise ValueError(f"{path}:{lineno} {conversation_field!r} must be a list of messages")
            char_lengths.append(_row_char_length(messages))
            token_lengths.append(_tokenize_conversation(messages, tokenizer))

    return {
        "path": str(path),
        "rows": len(token_lengths),
        "tokenized": tokenizer is not None,
        "char_lengths": compute_length_percentiles(char_lengths),
        "token_lengths": compute_length_percentiles(token_lengths),
    }


def resolve_sft_overrides(
    *,
    packing: bool | None = None,
    per_device_train_batch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
    num_train_epochs: float | None = None,
    max_steps: int | None = None,
    save_strategy: str = "",
    save_steps: int | None = None,
    eval_steps: int | None = None,
    gradient_checkpointing: bool | None = None,
    test_size: float | None = None,
) -> dict[str, Any]:
    """Assemble explicit Halo SFT YAML overrides from optional CLI flags."""
    overrides: dict[str, Any] = {}
    if packing is not None:
        overrides["packing"] = bool(packing)
    if per_device_train_batch_size is not None:
        overrides["per_device_train_batch_size"] = int(per_device_train_batch_size)
    if gradient_accumulation_steps is not None:
        overrides["gradient_accumulation_steps"] = int(gradient_accumulation_steps)
    if num_train_epochs is not None:
        overrides["num_train_epochs"] = float(num_train_epochs)
    if max_steps is not None:
        overrides["max_steps"] = int(max_steps)
    if save_strategy and save_strategy.strip():
        overrides["save_strategy"] = save_strategy.strip()
    if save_steps is not None:
        overrides["save_steps"] = int(save_steps)
        if eval_steps is None:
            overrides["eval_steps"] = int(save_steps)
    if eval_steps is not None:
        overrides["eval_steps"] = int(eval_steps)
    if gradient_checkpointing is not None:
        overrides["gradient_checkpointing"] = bool(gradient_checkpointing)
        if gradient_checkpointing:
            overrides["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if test_size is not None:
        overrides["test_size"] = float(test_size)
        if float(test_size) <= 0.0:
            overrides["eval_strategy"] = "no"
    return overrides


def resolve_train_model_path(
    model_path: str | None,
    cfg_model: str | None,
    *,
    default_cached_dir: str = DEFAULT_CACHED_MODEL_DIR,
    default_model_id: str = DEFAULT_MODEL_ID,
) -> str:
    """Resolve the model path for ``train_sft``, honoring a recipe's non-default ``model_name_or_path``."""
    explicit = (model_path or "").strip()
    if explicit:
        return explicit if explicit != default_cached_dir or Path(explicit).is_dir() else default_model_id
    cfg = (cfg_model or "").strip()
    if cfg and cfg != default_model_id:
        return cfg
    return default_cached_dir if Path(default_cached_dir).is_dir() else (cfg or default_model_id)


def resolve_merge_base_model_dir(
    adapter_dir: Path | str,
    base_model_dir: str | None = None,
    *,
    default_cached_dir: str = DEFAULT_CACHED_MODEL_DIR,
    default_model_id: str = DEFAULT_MODEL_ID,
) -> str:
    """Resolve the base model directory for Mistral serving-file preservation after PEFT merge."""
    adapter_base: str | None = None
    if not (base_model_dir or "").strip():
        cfg_path = Path(adapter_dir) / "adapter_config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg, Mapping):
                raw_base = cfg.get("base_model_name_or_path")
                if isinstance(raw_base, str) and raw_base.strip():
                    adapter_base = raw_base.strip()
    return resolve_train_model_path(
        base_model_dir,
        adapter_base,
        default_cached_dir=default_cached_dir,
        default_model_id=default_model_id,
    )


def build_runtime_sft_yaml(
    base_config_path: Path | str,
    *,
    dataset_paths: Sequence[str],
    output_dir: str,
    model_path: str | None = None,
    max_length: int | None = None,
    learning_rate: float | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load base SFT YAML and produce a concrete runtime dict with explicit ``dataset`` list and overrides."""
    base_path = Path(base_config_path)
    if not base_path.is_file():
        raise FileNotFoundError(f"Base SFT config YAML not found: {base_path}")
    cfg = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {base_path}, got {type(cfg).__name__}")
    resolved = dict(cfg)
    if not dataset_paths:
        raise ValueError("dataset_paths must contain at least one dataset path")
    resolved["dataset"] = [str(p) for p in dataset_paths]
    resolved["output_dir"] = str(output_dir)
    if model_path:
        resolved["model_name_or_path"] = str(model_path)
    if max_length is not None:
        resolved["max_length"] = int(max_length)
    if learning_rate is not None:
        lr_val = float(learning_rate)
        if not math.isfinite(lr_val) or lr_val <= 0:
            raise ValueError(f"learning_rate must be finite and > 0, got {learning_rate!r}")
        resolved["learning_rate"] = lr_val
    if overrides:
        for k, v in overrides.items():
            resolved[str(k)] = v
    return resolved


def write_runtime_sft_yaml(
    base_config_path: Path | str,
    target_path: Path | str,
    *,
    dataset_paths: Sequence[str],
    output_dir: str,
    model_path: str | None = None,
    max_length: int | None = None,
    learning_rate: float | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Path:
    """Materialize a concrete Halo SFT runtime YAML on the shared volume (since ``dataset`` is YAML-only)."""
    payload = build_runtime_sft_yaml(
        base_config_path,
        dataset_paths=dataset_paths,
        output_dir=output_dir,
        model_path=model_path,
        max_length=max_length,
        learning_rate=learning_rate,
        overrides=overrides,
    )
    out = Path(target_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out


def copy_mistral_serving_files(
    base_model_dir: Path | str,
    merged_dir: Path | str,
    *,
    overwrite: bool = True,
) -> list[str]:
    """Copy ``params.json`` and Mistral tokenizer files from the cached base model dir into ``merged_dir``.

    Preserves ``llama_4_scaling`` (logarithmic query scaling past 16,384 positions) and Tekken tokenizer
    files required when serving merged checkpoints with ``vllm serve --config-format mistral``.
    """
    src_root = Path(base_model_dir)
    dst_root = Path(merged_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"Base model directory not found: {src_root}")
    dst_root.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for name in MISTRAL_SERVING_PATTERNS:
        src = src_root / name
        if not src.is_file():
            continue
        dst = dst_root / name
        if dst.exists() and not overwrite:
            continue
        shutil.copy2(src, dst)
        copied.append(name)
    return copied


def parse_hub_dataset_ref(ref: str) -> tuple[str, str, str]:
    """Split ``hf://<org>/<repo>@<revision>/<path in repo>`` into ``(repo, revision, path)``; the revision is required."""
    body = ref.removeprefix("hf://")
    head, _, path = body.partition("/")
    name, _, rest = path.partition("/")
    repo_part, _, revision = f"{head}/{name}".partition("@")
    if "@" not in name or not rest or not revision:
        raise ValueError(f"Hub dataset ref {ref!r} must look like hf://<org>/<repo>@<revision>/<path in repo>.")
    return repo_part, revision, rest


def verify_hub_file(local_path: str, manifest_path: str, repo_file: str) -> str:
    """Check a downloaded file against the sha256 its manifest records; return the sha256."""
    digest = hashlib.sha256(Path(local_path).read_bytes()).hexdigest()
    expected = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["sha256"].get(repo_file)
    if digest != expected:
        raise ValueError(f"{repo_file}: sha256 {digest} does not match its manifest's {expected}.")
    return digest


def parse_lora_modules_spec(spec: str) -> list[tuple[str, str]]:
    """Parse ``name=path`` pairs separated by commas or whitespace for vLLM ``--lora-modules``."""
    raw = (spec or "").strip()
    if not raw:
        return []
    tokens: list[str] = []
    for chunk in raw.replace(",", " ").split():
        cleaned = chunk.strip()
        if cleaned:
            tokens.append(cleaned)
    parsed: list[tuple[str, str]] = []
    seen_names: set[str] = set()
    for token in tokens:
        if "=" not in token:
            raise ValueError(f"Invalid --lora-modules entry {token!r}; expected 'name=/path/to/adapter'")
        name, _, path = token.partition("=")
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"Invalid --lora-modules entry {token!r}; name and path must be non-empty")
        if name in seen_names:
            raise ValueError(f"Duplicate LoRA module name {name!r} in --lora-modules")
        seen_names.add(name)
        parsed.append((name, path))
    return parsed


def build_vllm_serve_command(
    *,
    model_path: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    max_model_len: int = DEFAULT_VLLM_MAX_MODEL_LEN,
    gpu_memory_utilization: float = 0.90,
    enable_prefix_caching: bool = True,
    config_format: str = "mistral",
    tokenizer_mode: str = "mistral",
    lora_modules: Sequence[tuple[str, str]] = (),
    max_loras: int = 8,
    max_lora_rank: int = DEFAULT_VLLM_MAX_LORA_RANK,
    served_model_name: str | None = None,
    tool_call_parser: str | None = None,
    reasoning_parser: str | None = None,
    chat_template: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Assemble the ``vllm serve`` command line for BF16 evaluation (+ optional Multi-LoRA / parsers / template).

    ``tool_call_parser`` turns on auto tool choice, so a request that passes ``tools`` gets ``message.tool_calls``
    back; without it a call stays in the reply text and the tool calls come back empty."""
    cmd = [
        "vllm",
        "serve",
        str(model_path),
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--config-format",
        str(config_format),
        # Explicit because vLLM's auto mode only picks mistral when consolidated*.safetensors exists,
        # which merged HF-sharded checkpoints lack even when params.json and tekken.json are present.
        "--tokenizer-mode",
        str(tokenizer_mode),
        "--max-model-len",
        str(int(max_model_len)),
        "--gpu-memory-utilization",
        f"{float(gpu_memory_utilization):.2f}",
    ]
    if enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    if served_model_name:
        cmd.extend(["--served-model-name", str(served_model_name)])
    if chat_template:
        cmd.extend(["--chat-template", str(chat_template)])
    if tool_call_parser:
        cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", str(tool_call_parser)])
    if reasoning_parser:
        cmd.extend(["--reasoning-parser", str(reasoning_parser)])
    if lora_modules:
        cmd.extend(
            [
                "--enable-lora",
                "--max-loras",
                str(int(max_loras)),
                "--max-lora-rank",
                str(int(max_lora_rank)),
                "--lora-modules",
            ]
        )
        for name, path in lora_modules:
            cmd.append(f"{name}={path}")
    if extra_args:
        cmd.extend(str(arg) for arg in extra_args)
    return cmd


def format_eval_cli_command(
    *,
    base_url: str,
    policy_model: str,
    manifest: str = "dev_ul_45",
    max_workers: int = 30,
    user_sim_provider: str = "nebius",
    output_dir: str = "/tmp/appworld_ul_eval_modal",
    keep_think_history: bool = True,
) -> str:
    """Render the ready-to-run ``run_eval.py`` CLI command targeting a live Modal vLLM URL."""
    clean_url = base_url.rstrip("/")
    if not clean_url.endswith("/v1"):
        clean_url = f"{clean_url}/v1"
    think_flag = "--policy-keep-think-history " if keep_think_history else ""
    return (
        "python projects/appworld_ul/scripts/run_eval.py "
        f"--manifest {manifest} "
        "--policy-provider local_vllm "
        f"--policy-base-url {clean_url} "
        f"--policy-model {policy_model} "
        f"{think_flag}"
        f"--user-sim-provider {user_sim_provider} "
        f"--max-workers {int(max_workers)} "
        f"--output-dir {output_dir}"
    )


def log_halo_origin() -> None:
    """Print where the training interpreter imports Halo from, so a run log shows it used this checkout's code."""
    origin = subprocess.run(
        ["python", "-c", "import halo; print(halo.__file__)"], capture_output=True, text=True, check=True
    ).stdout.strip()
    sys.stdout.write(f"[halo] imported from {origin}\n")
    sys.stdout.flush()
    if not origin.startswith(f"{FORK_ROOT}/"):
        raise RuntimeError(
            f"Halo resolves to {origin}, not this checkout under {FORK_ROOT}; the run would miss its code."
        )


def _merge_adapter_and_preserve_mistral_files(
    *,
    adapter_dir: str,
    output_dir: str,
    base_model_dir: str = "",
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    """Run Halo's ``merge_peft_adapters.py`` and copy Mistral serving metadata into ``output_dir``."""
    os.chdir(FORK_ROOT)
    log_halo_origin()
    merge_cmd = [
        "python",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        str(adapter_dir),
        "--output_dir",
        str(output_dir),
        "--dtype",
        str(dtype),
    ]
    subprocess.run(merge_cmd, check=True)
    resolved_base = resolve_merge_base_model_dir(
        adapter_dir,
        base_model_dir,
        default_cached_dir=DEFAULT_CACHED_MODEL_DIR,
    )
    copied: list[str] = []
    # Only copy Mistral serving metadata for Mistral checkpoints (which carry params.json); copying onto other
    # families would overwrite custom tokenizer_config.json / chat_template.jinja exported by Halo.
    if Path(resolved_base).is_dir() and (Path(resolved_base) / "params.json").is_file():
        copied = copy_mistral_serving_files(resolved_base, output_dir, overwrite=True)
    return {
        "adapter_dir": str(adapter_dir),
        "output_dir": str(output_dir),
        "base_model_dir": resolved_base,
        "copied_mistral_files": copied,
    }


def _ensure_merged_adapter(
    *,
    start_adapter: str,
    merged_dir: str,
    base_model_dir: str = "",
    on_merged: Any = None,
) -> dict[str, Any] | None:
    """Merge ``start_adapter`` into ``merged_dir`` if absent, or verify an existing merge matches it."""
    source = Path(merged_dir) / MERGED_FROM_FILE
    if not (Path(merged_dir) / "config.json").is_file():
        merge = _merge_adapter_and_preserve_mistral_files(
            adapter_dir=start_adapter,
            output_dir=merged_dir,
            base_model_dir=base_model_dir,
        )
        source.write_text(start_adapter + "\n", encoding="utf-8")
        if on_merged is not None:
            on_merged()
        return merge
    if source.is_file():
        recorded = source.read_text(encoding="utf-8").strip()
        if recorded != start_adapter:
            raise ValueError(
                f"{merged_dir} merges {recorded}, not {start_adapter}; "
                "pass a --merged-dir of its own for this adapter"
            )
    return None


COLLECTOR_API_ENV_VARS: tuple[str, ...] = ("NEBIUS_API_KEY", "OPENROUTER_API_KEY", "JARVISLABS_API_KEY")


def validate_collector_env(user_sim_provider: str, env: Mapping[str, str]) -> None:
    """Require user-simulator and decision-gate API keys when collecting with a live provider."""
    if user_sim_provider == "nebius":
        missing = [k for k in ("NEBIUS_API_KEY", "OPENROUTER_API_KEY") if not str(env.get(k, "")).strip()]
        if missing:
            raise ValueError(
                f"Missing required environment variable(s) for user_sim_provider='nebius': {', '.join(missing)}"
            )


def wait_for_vllm_model(
    base_url: str,
    model_name: str,
    *,
    timeout_s: float = 900.0,
    poll_s: float = 10.0,
) -> list[str]:
    """Poll ``{base_url}/models`` until HTTP 200 and verify ``model_name`` is registered."""
    url = base_url.rstrip("/") + "/models"
    deadline = time.monotonic() + float(timeout_s)
    last_exc: Exception | None = None
    while True:
        try:
            req = urllib.request.Request(url, headers={"Authorization": "Bearer EMPTY"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as exc:
            last_exc = exc
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for vLLM /models at {url}: {last_exc}") from exc
            time.sleep(float(poll_s))
            continue

        ids = [str(item["id"]) for item in data.get("data", []) if isinstance(item, Mapping) and "id" in item]
        if model_name not in ids:
            raise RuntimeError(f"Expected model {model_name!r} missing from vLLM /models: {ids}")
        return ids


def find_deployed_app_id(apps: Sequence[Mapping[str, Any]], app_name: str) -> str:
    """Return the active deployed ``app_id`` matching ``app_name``, or empty string."""
    for item in apps:
        if item.get("description") == app_name and item.get("state") == "deployed":
            return str(item.get("app_id") or "")
    return ""


def count_app_containers(
    containers: Sequence[Mapping[str, Any]],
    app_name: str,
    *,
    app_id: str = "",
) -> int:
    """Count distinct active container IDs belonging to ``app_name`` (or ``app_id``)."""
    return len(
        {
            str(c["container_id"])
            for c in containers
            if c.get("container_id") and ((app_id and c.get("app_id") == app_id) or c.get("app_name") == app_name)
        }
    )


def _grpo_collect_pip_packages(checkout_root: Path) -> tuple[str, ...]:
    """Read pinned AppWorld collector packages from ``requirements-appworld.txt`` (single source of truth)."""
    req = checkout_root / "projects/appworld_ul/requirements-appworld.txt"
    if not req.is_file():
        return ()
    skip = {"openai", "pytest", "pytest-xdist", "ruff", "datasets", "transformers", "tokenizers", "jinja2"}
    pkgs: list[str] = []
    for raw in req.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name = line.split("@", 1)[0].split("=", 1)[0].split("<", 1)[0].split(">", 1)[0].strip().lower()
        if name not in skip:
            pkgs.append(line)
    return tuple(pkgs)


if modal is not None:  # pragma: no cover - requires Modal runtime
    app = modal.App(APP_NAME)
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

    train_image = (
        modal.Image.from_registry(HALO_BLACKWELL_IMAGE)
        .entrypoint([])
        # Pins matter on legacy Image Builder; safe no-ops on MODAL_IMAGE_BUILDER_VERSION=2025.06.
        .run_commands(f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' '{WHITEHALO_SPEC}'")
        .env(HALO_TRAIN_ENV)
    )

    # Inside a container this file is /root/modal_train_and_eval.py with no checkout above it; the local dirs are
    # only read at deploy, so there the path is never opened.
    _checkout = Path(__file__).resolve().parents[3] if modal.is_local() else Path(FORK_ROOT)
    fork_image = train_image.env({"PYTHONPATH": FORK_ROOT})
    for _rel in FORK_DIRS:
        fork_image = fork_image.add_local_dir(
            str(_checkout / _rel),
            remote_path=f"{FORK_ROOT}/{_rel}",
            ignore=list(FORK_IGNORE),
        )

    cpu_data_image = train_image.add_local_dir(
        str(Path(__file__).resolve().parents[1]),
        remote_path="/workspace/projects/appworld_ul",
        ignore=[".venv", ".cache", ".appworld_data", "__pycache__", "*.pyc"],
    )

    grpo_collect_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git")
        .pip_install(*_grpo_collect_pip_packages(_checkout))
        .env({"PYTHONPATH": "/workspace", "PYTHONDONTWRITEBYTECODE": "1"})
        .add_local_dir(
            str(_checkout / "projects/appworld_ul"),
            remote_path="/workspace/projects/appworld_ul",
            ignore=list(FORK_IGNORE),
        )
    )

    vllm_image = (
        modal.Image.from_registry(HALO_VLLM_IMAGE)
        .entrypoint([])
        # Required on Image Builder 2025.06 so Modal detects Python and imports cleanly alongside Halo's sitecustomize.
        .run_commands(
            "ln -sf $(command -v python3) /usr/local/bin/python && "
            f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' pyyaml"
        )
        .env(
            {
                "VLLM_SERVER_DEV_MODE": "0",
                "HF_HOME": f"{VOLUME_MOUNT}/hf",
                "TMPDIR": f"{VOLUME_MOUNT}/tmp",
            }
        )
    )
    _templates_local_dir = _checkout / "projects/appworld_ul/configs/templates"
    if _templates_local_dir.is_dir():
        vllm_image = vllm_image.add_local_dir(str(_templates_local_dir), remote_path=VLLM_TEMPLATES_REMOTE_DIR)

    def upload_data(
        local_datasets: Sequence[str],
        local_config: str = "projects/appworld_ul/configs/sft_ministral3_14b_rslora.yaml",
        remote_dataset_dir: str = "/datasets/appworld_ul",
        remote_config_dir: str = "/configs",
        remote_config_name: str | None = None,
    ) -> dict[str, Any]:
        """Upload local SFT JSONL file(s) and SFT YAML config onto the ``halo-runs`` Modal Volume."""
        uploaded_datasets: list[str] = []
        cfg_path = Path(local_config).expanduser().resolve()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Local SFT config not found: {cfg_path}")

        with volume.batch_upload(force=True) as batch:
            for ds in local_datasets:
                ds_path = Path(ds).expanduser().resolve()
                if not ds_path.is_file():
                    raise FileNotFoundError(f"Local dataset JSONL not found: {ds_path}")
                remote_rel = f"{remote_dataset_dir.rstrip('/')}/{ds_path.name}"
                batch.put_file(str(ds_path), remote_rel)
                uploaded_datasets.append(f"{VOLUME_MOUNT}{remote_rel}")

            cfg_name = remote_config_name or cfg_path.name
            remote_cfg_rel = f"{remote_config_dir.rstrip('/')}/{cfg_name}"
            batch.put_file(str(cfg_path), remote_cfg_rel)

        return {
            "volume": VOLUME_NAME,
            "uploaded_datasets": uploaded_datasets,
            "uploaded_config": f"{VOLUME_MOUNT}{remote_cfg_rel}",
        }

    @app.function(
        image=train_image,
        volumes={VOLUME_MOUNT: volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=3600,
    )
    def precache_model(
        model_id: str = DEFAULT_MODEL_ID,
        local_dir: str = DEFAULT_CACHED_MODEL_DIR,
        require_mistral_files: bool = DEFAULT_IS_MISTRAL,
    ) -> dict[str, Any]:
        """Download a base model snapshot on CPU ($0 GPU) and verify serving files."""
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        target = Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=model_id,
            local_dir=str(target),
            local_dir_use_symlinks=False,
        )
        has_params = (target / "params.json").is_file()
        has_config = (target / "config.json").is_file()
        tokenizer_files = [
            name
            for name in (*MISTRAL_SERVING_PATTERNS, "vocab.json")
            if name != "params.json" and (target / name).is_file()
        ]
        if require_mistral_files and not has_params:
            raise FileNotFoundError(f"Missing params.json in downloaded snapshot {target}")
        if not require_mistral_files and not has_config:
            raise FileNotFoundError(f"Missing config.json in downloaded snapshot {target}")
        if not tokenizer_files:
            raise FileNotFoundError(f"Missing tokenizer files in downloaded snapshot {target}")
        volume.commit()
        return {
            "model_id": model_id,
            "local_dir": str(target),
            "config_json": has_config,
            "params_json": has_params,
            "tokenizer_files": tokenizer_files,
        }

    @app.function(
        image=cpu_data_image,
        volumes={VOLUME_MOUNT: volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=1800,
    )
    def format_sft_data(
        input_jsonls: str,
        output_jsonl: str,
        exclude_worlds_from_jsonl: str = "",
        general_replay_dataset: str = "HuggingFaceH4/ultrachat_200k",
        general_replay_split: str = "train_sft",
        general_replay_pool_size: int = 250,
        replay_ratio: float = 0.25,
        max_normal_ratio: float = 0.30,
        conversation_field: str = "messages",
        seed: int = 42,
        summary_out: str = "",
        metadata_out: str = "",
        model_path: str = DEFAULT_CACHED_MODEL_DIR,
    ) -> dict[str, Any]:
        """Run ``projects/appworld_ul/scripts/format_sft.py`` on CPU ($0 GPU) with optional HF replay."""
        volume.reload()
        inputs = [p.strip() for p in input_jsonls.split(",") if p.strip()]
        if not inputs:
            raise ValueError("input_jsonls must contain at least one remote JSONL path")
        excludes = [p.strip() for p in exclude_worlds_from_jsonl.split(",") if p.strip()]

        out_path = Path(output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_summary = Path(summary_out) if summary_out.strip() else out_path.with_suffix(".summary.json")
        resolved_metadata = Path(metadata_out) if metadata_out.strip() else out_path.with_suffix(".metadata.jsonl")

        replay_pool_path: Path | None = None
        if general_replay_dataset.strip() and float(replay_ratio) > 0.0:
            from datasets import load_dataset  # noqa: PLC0415

            total_input_rows = sum(
                sum(1 for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip())
                for p in inputs
                if Path(p).is_file()
            )
            ratio = min(0.95, max(0.0, float(replay_ratio)))
            needed_replay = int(math.ceil((ratio / max(1e-6, 1.0 - ratio)) * max(1, total_input_rows)))
            pool_target = max(int(general_replay_pool_size), needed_replay * 3)

            replay_pool_path = out_path.parent / "general_replay_pool.jsonl"
            ds_iter = load_dataset(
                general_replay_dataset.strip(),
                split=general_replay_split.strip(),
                streaming=True,
            ).shuffle(seed=int(seed), buffer_size=max(1000, pool_target * 2))
            pool_lines: list[str] = []
            for idx, row in enumerate(ds_iter):
                if idx >= pool_target:
                    break
                msgs = row.get("messages") or row.get("conversations")
                if isinstance(msgs, list) and msgs:
                    pool_lines.append(
                        json.dumps(
                            {"id": str(row.get("prompt_id") or f"replay_{idx}"), "messages": msgs},
                            ensure_ascii=False,
                        )
                    )
            replay_pool_path.write_text("\n".join(pool_lines) + ("\n" if pool_lines else ""), encoding="utf-8")

        cmd = [
            "python",
            "/workspace/projects/appworld_ul/scripts/format_sft.py",
            "--input-jsonl",
            *inputs,
            "--output-jsonl",
            str(out_path),
            "--conversation-field",
            str(conversation_field),
            "--max-normal-ratio",
            str(float(max_normal_ratio)),
            "--seed",
            str(int(seed)),
            "--summary-out",
            str(resolved_summary),
            "--metadata-out",
            str(resolved_metadata),
        ]
        if excludes:
            cmd.extend(["--exclude-worlds-from-jsonl", *excludes])
        if replay_pool_path is not None:
            cmd.extend(
                [
                    "--general-replay-jsonl",
                    str(replay_pool_path),
                    "--replay-ratio",
                    str(float(replay_ratio)),
                    "--replay-conversation-field",
                    "messages",
                ]
            )

        os.chdir("/workspace")
        subprocess.run(cmd, check=True)

        summary = json.loads(resolved_summary.read_text(encoding="utf-8"))
        tokenizer = None
        resolved_model = model_path if Path(model_path).is_dir() else DEFAULT_MODEL_ID
        try:
            from transformers import AutoTokenizer  # noqa: PLC0415

            tokenizer = AutoTokenizer.from_pretrained(resolved_model)
        except Exception as exc:
            sys.stdout.write(f"[format_sft_data] Tokenizer load fallback ({exc})\n")

        length_report = inspect_jsonl_lengths(out_path, conversation_field=conversation_field, tokenizer=tokenizer)
        summary["exact_length_report"] = length_report
        summary["general_replay_dataset"] = general_replay_dataset if replay_pool_path is not None else None
        summary["general_replay_split"] = general_replay_split if replay_pool_path is not None else None
        summary["replay_ratio_target"] = float(replay_ratio)
        resolved_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        volume.commit()
        return summary

    @app.function(
        image=fork_image,
        gpu="B200",
        volumes={VOLUME_MOUNT: volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=3600,
    )
    def train_sft(
        dataset_remote: str = DEFAULT_REMOTE_DATASET,
        config_remote: str = DEFAULT_REMOTE_CONFIG,
        output_dir: str = DEFAULT_OUTPUT_DIR,
        model_path: str = "",
        learning_rate: float | None = None,
        max_length: int | None = None,
        packing: bool | None = None,
        per_device_train_batch_size: int | None = None,
        gradient_accumulation_steps: int | None = None,
        num_train_epochs: float | None = None,
        max_steps: int | None = None,
        save_strategy: str = "",
        save_steps: int | None = None,
        eval_steps: int | None = None,
        gradient_checkpointing: bool | None = None,
        test_size: float | None = None,
        bump_max_length: int = DEFAULT_BUMP_MAX_LENGTH,
        hard_max_length_cap: int = DEFAULT_BUMP_MAX_LENGTH,
        merge_checkpoint_name: str = "",
        merged_output_dir: str = "",
    ) -> dict[str, Any]:
        """Run 1x B200 Halo 1.3.0 SFT rsLoRA training with automatic length inspection and optional merge."""
        volume.reload()
        for subdir in ("hf", "hf/datasets", "tmp", "configs", "checkpoints"):
            (Path(VOLUME_MOUNT) / subdir).mkdir(parents=True, exist_ok=True)

        dataset_list = [p.strip() for p in dataset_remote.split(",") if p.strip()]
        base_cfg = yaml.safe_load(Path(config_remote).read_text(encoding="utf-8"))
        resolved_model = resolve_train_model_path(model_path, base_cfg.get("model_name_or_path"))
        conv_field = str(base_cfg.get("conversation_field", "messages"))
        base_max_len = int(base_cfg.get("max_length", DEFAULT_MAX_LENGTH))

        tokenizer = None
        try:
            from transformers import AutoTokenizer  # noqa: PLC0415

            tokenizer = AutoTokenizer.from_pretrained(resolved_model)
            tmpl_spec = base_cfg.get("chat_template")
            if isinstance(tmpl_spec, str) and tmpl_spec.strip():
                tmpl_path = Path(tmpl_spec)
                if not tmpl_path.is_absolute():
                    tmpl_path = Path(FORK_ROOT) / tmpl_path
                if tmpl_path.is_file():
                    tokenizer.chat_template = tmpl_path.read_text(encoding="utf-8")
        except Exception as exc:
            sys.stdout.write(f"[preflight] Falling back to char/4 length estimate (tokenizer load failed: {exc})\n")

        length_reports = [
            inspect_jsonl_lengths(ds_path, conversation_field=conv_field, tokenizer=tokenizer)
            for ds_path in dataset_list
        ]
        max_p99 = max((int(r["token_lengths"]["p99"]) for r in length_reports), default=0)
        if max_length is not None:
            eff_max_len = int(max_length)
        else:
            eff_max_len = decide_max_length(
                base_max_len,
                max_p99,
                bump_target=bump_max_length,
                hard_cap=hard_max_length_cap,
            )
        extra_overrides = resolve_sft_overrides(
            packing=packing,
            per_device_train_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            num_train_epochs=num_train_epochs,
            max_steps=max_steps,
            save_strategy=save_strategy,
            save_steps=save_steps,
            eval_steps=eval_steps,
            gradient_checkpointing=gradient_checkpointing,
            test_size=test_size,
        )
        sys.stdout.write(
            json.dumps(
                {
                    "preflight_lengths": length_reports,
                    "base_max_length": base_max_len,
                    "effective_max_length": eff_max_len,
                    "explicit_max_length": max_length is not None,
                    "overrides": extra_overrides,
                    "model_path": resolved_model,
                },
                indent=2,
            )
            + "\n"
        )

        run_tag = time.strftime("%Y%m%d_%H%M%S")
        runtime_yaml = write_runtime_sft_yaml(
            config_remote,
            f"{VOLUME_MOUNT}/configs/run_{run_tag}.yaml",
            dataset_paths=dataset_list,
            output_dir=output_dir,
            model_path=resolved_model,
            max_length=eff_max_len,
            learning_rate=learning_rate,
            overrides=extra_overrides,
        )

        os.chdir(FORK_ROOT)
        log_halo_origin()
        subprocess.run(["python", "scripts/training/sft.py", str(runtime_yaml)], check=True)
        volume.commit()

        merge_info: dict[str, Any] | None = None
        if merge_checkpoint_name.strip():
            ckpt_dir = Path(output_dir) / merge_checkpoint_name.strip()
            out_merged = merged_output_dir.strip() or f"{output_dir}-merged-{merge_checkpoint_name.strip()}"
            merge_info = _merge_adapter_and_preserve_mistral_files(
                adapter_dir=str(ckpt_dir),
                output_dir=out_merged,
                base_model_dir=resolved_model,
            )
            volume.commit()

        return {
            "runtime_yaml": str(runtime_yaml),
            "output_dir": output_dir,
            "effective_max_length": eff_max_len,
            "length_reports": length_reports,
            "merge_info": merge_info,
        }

    @app.function(
        image=fork_image,
        cpu=4.0,
        memory=16384,
        volumes={VOLUME_MOUNT: volume},
        timeout=900,
    )
    def compose_adapters(
        adapter1_dir: str,
        adapter2_dir: str,
        output_dir: str,
        expected_r: int = 32,
        expected_alpha: float = 32.0,
        run_tests: bool = True,
    ) -> dict[str, Any]:
        """Compose two rank-r rsLoRA adapters on the volume into one rank-2r rsLoRA adapter (CPU only)."""
        volume.reload()
        os.chdir(FORK_ROOT)
        if run_tests:
            subprocess.run(
                ["pytest", "-q", "--noconftest", "projects/appworld_ul/tests/test_compose_rslora_adapters.py"],
                check=True,
            )
        proc = subprocess.run(
            [
                "python",
                "projects/appworld_ul/scripts/compose_rslora_adapters.py",
                "--adapter1",
                adapter1_dir,
                "--adapter2",
                adapter2_dir,
                "--output",
                output_dir,
                "--expected-r",
                str(int(expected_r)),
                "--expected-alpha",
                str(float(expected_alpha)),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        volume.commit()
        return json.loads(proc.stdout)

    @app.function(
        image=fork_image,
        gpu="B200",
        volumes={VOLUME_MOUNT: volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=1800,
    )
    def score_hf_episode_logprobs(
        rows_remote: str,
        merged_model_dir: str,
        grpo_adapter_dir: str,
        composed_adapter_dir: str,
        output_json: str,
        hub_base_dir: str = DEFAULT_CACHED_MODEL_DIR,
        min_tokens: int = 21000,
        max_tokens: int = 24576,
        split_pos: int = 16384,
    ) -> dict[str, Any]:
        """Score a >20k-token AppWorld episode with HF/PEFT on (merged+GRPO) and (Hub base+composed rank-64)."""
        import gc  # noqa: PLC0415

        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415
        from peft import PeftModel  # noqa: PLC0415
        from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

        volume.reload()
        os.chdir(FORK_ROOT)
        log_halo_origin()

        tokenizer = AutoTokenizer.from_pretrained(hub_base_dir)
        picked_task = ""
        picked_ids: list[int] = []
        with Path(rows_remote).open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt = row["prompt"]
                for comp in row["completions"]:
                    enc = tokenizer.apply_chat_template(prompt + comp, tokenize=True)
                    ids = list(enc["input_ids"] if hasattr(enc, "keys") else enc)
                    if len(ids) >= min_tokens:
                        picked_task = str(row.get("task_id", ""))
                        picked_ids = ids[:max_tokens]
                        break
                if picked_ids:
                    break
        if len(picked_ids) < min_tokens:
            raise RuntimeError(f"No episode in {rows_remote} reached {min_tokens} tokens (best={len(picked_ids)})")

        def _score_model(base_path: str, adapter_path: str) -> list[float]:
            from transformers import AutoModelForCausalLM  # noqa: PLC0415

            try:
                base = AutoModelForImageTextToText.from_pretrained(
                    base_path,
                    dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                    device_map="cuda",
                )
            except ValueError:
                base = AutoModelForCausalLM.from_pretrained(
                    base_path,
                    dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                    device_map="cuda",
                )
            model = PeftModel.from_pretrained(base, adapter_path)
            model.eval()
            input_ids = torch.tensor([picked_ids], dtype=torch.long, device="cuda")
            with torch.no_grad():
                logits = model(input_ids=input_ids, use_cache=False).logits[0, :-1]  # [T-1, V]
                targets = input_ids[0, 1:]
                out_logps: list[float] = []
                for start in range(0, logits.size(0), 2048):
                    end = min(start + 2048, logits.size(0))
                    lp = F.log_softmax(logits[start:end].float(), dim=-1)
                    sel = lp.gather(-1, targets[start:end].unsqueeze(-1)).squeeze(-1)
                    out_logps.extend(sel.cpu().tolist())
            del logits, model, base
            gc.collect()
            torch.cuda.empty_cache()
            return out_logps

        hf_merged = _score_model(merged_model_dir, grpo_adapter_dir)
        hf_composed = _score_model(hub_base_dir, composed_adapter_dir)

        diffs_below = [
            abs(a - b)
            for pos, (a, b) in enumerate(zip(hf_merged, hf_composed, strict=True), start=1)
            if pos < split_pos
        ]
        diffs_above = [
            abs(a - b)
            for pos, (a, b) in enumerate(zip(hf_merged, hf_composed, strict=True), start=1)
            if pos >= split_pos
        ]

        payload = {
            "task_id": picked_task,
            "num_tokens": len(picked_ids),
            "split_pos": split_pos,
            "merged_model_dir": merged_model_dir,
            "grpo_adapter_dir": grpo_adapter_dir,
            "hub_base_dir": hub_base_dir,
            "composed_adapter_dir": composed_adapter_dir,
            "token_ids": picked_ids,
            "hf_merged_plus_r1_logps": hf_merged,
            "hf_composed_r1_logps": hf_composed,
        }
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        volume.commit()

        return {
            "task_id": picked_task,
            "num_tokens": len(picked_ids),
            "output_json": str(out_path),
            "hf_composed_vs_merged_below_split_mean": round(sum(diffs_below) / len(diffs_below), 6),
            "hf_composed_vs_merged_above_split_mean": round(sum(diffs_above) / len(diffs_above), 6),
            "hf_composed_vs_merged_max": round(max(diffs_below + diffs_above), 6),
            "count_below": len(diffs_below),
            "count_above": len(diffs_above),
        }

    @app.function(
        image=fork_image,
        gpu="B200",
        volumes={VOLUME_MOUNT: volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=3600,
    )
    def merge_checkpoint(
        adapter_dir: str,
        output_dir: str,
        base_model_dir: str = "",
        dtype: str = "bfloat16",
    ) -> dict[str, Any]:
        """Standalone PEFT merge for any step checkpoint + Mistral ``params.json`` / tokenizer preservation."""
        volume.reload()
        result = _merge_adapter_and_preserve_mistral_files(
            adapter_dir=adapter_dir,
            output_dir=output_dir,
            base_model_dir=base_model_dir,
            dtype=dtype,
        )
        volume.commit()
        return result

    @app.function(
        image=fork_image,
        gpu="B200",
        volumes={VOLUME_MOUNT: volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=4 * 3600,
    )
    def train_grpo_offline(
        dataset_remote: str,
        config_remote: str,
        output_dir: str,
        start_adapter: str = "",
        merged_dir: str = "",
        learning_rate: float | None = None,
        max_steps: int | None = None,
        save_strategy: str = "",
        save_steps: int | None = None,
        base_model_dir: str = "",
    ) -> dict[str, Any]:
        """Offline GRPO on 1x B200 with this checkout's Halo, from a recipe and grouped rows on the volume.

        When ``start_adapter`` is supplied, trains a new adapter on ``start_adapter`` merged into the base at
        ``merged_dir`` (merging it first when that directory holds no model yet). When ``start_adapter`` is empty,
        trains directly from the already-merged model at ``merged_dir``."""
        volume.reload()
        merge = None
        if start_adapter.strip():
            merge = _ensure_merged_adapter(
                start_adapter=start_adapter,
                merged_dir=merged_dir,
                base_model_dir=base_model_dir,
                on_merged=volume.commit,
            )
        elif not merged_dir.strip() or not (Path(merged_dir) / "config.json").is_file():
            raise ValueError(
                f"train_grpo_offline with empty start_adapter requires an existing model at merged_dir={merged_dir!r}"
            )
        overrides: dict[str, Any] = {}
        if max_steps is not None:
            overrides["max_steps"] = int(max_steps)
        if save_strategy.strip():
            overrides["save_strategy"] = save_strategy.strip()
        if save_steps is not None:
            overrides["save_steps"] = int(save_steps)
        run_tag = f"{Path(output_dir).name}_{time.strftime('%Y%m%d_%H%M%S')}"
        runtime_yaml = write_runtime_sft_yaml(
            config_remote,
            f"{VOLUME_MOUNT}/configs/grpo_offline_{run_tag}.yaml",
            dataset_paths=[dataset_remote],
            output_dir=output_dir,
            model_path=merged_dir,
            learning_rate=learning_rate,
            overrides=overrides or None,
        )
        os.chdir(FORK_ROOT)
        log_halo_origin()
        subprocess.run(["python", "scripts/training/grpo/offline.py", str(runtime_yaml)], check=True)
        volume.commit()
        return {"runtime_yaml": str(runtime_yaml), "output_dir": output_dir, "model": merged_dir, "merge": merge}

    @app.function(
        image=fork_image,
        gpu="B200",
        volumes={VOLUME_MOUNT: volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=4 * 3600,
    )
    def train_opsd_offline(
        dataset_remote: str,
        config_remote: str,
        output_dir: str,
        start_adapter: str = "",
        merged_dir: str = "",
        learning_rate: float | None = None,
        max_steps: int | None = None,
        save_strategy: str = "",
        save_steps: int | None = None,
        base_model_dir: str = "",
        max_length: int | None = None,
    ) -> dict[str, Any]:
        """Offline Multi-turn OPSD on 1x B200 with this checkout's Halo ``self_distill.py``.

        When ``start_adapter`` is supplied, merges it into the base at ``merged_dir`` first (reusing an existing
        verified merge); otherwise trains directly from ``merged_dir`` / ``base_model_dir`` / the config's model."""
        volume.reload()
        merge = None
        if start_adapter.strip():
            if not merged_dir.strip():
                raise ValueError("merged_dir is required when start_adapter is set for train_opsd_offline")
            merge = _ensure_merged_adapter(
                start_adapter=start_adapter,
                merged_dir=merged_dir,
                base_model_dir=base_model_dir,
                on_merged=volume.commit,
            )
            resolved_model = merged_dir
        else:
            base_cfg = yaml.safe_load(Path(config_remote).read_text(encoding="utf-8"))
            resolved_model = resolve_train_model_path(
                merged_dir or base_model_dir,
                base_cfg.get("model_name_or_path"),
            )
        overrides: dict[str, Any] = {}
        if max_steps is not None:
            overrides["max_steps"] = int(max_steps)
        if save_strategy.strip():
            overrides["save_strategy"] = save_strategy.strip()
        if save_steps is not None:
            overrides["save_steps"] = int(save_steps)
        run_tag = f"{Path(output_dir).name}_{time.strftime('%Y%m%d_%H%M%S')}"
        runtime_yaml = write_runtime_sft_yaml(
            config_remote,
            f"{VOLUME_MOUNT}/configs/opsd_offline_{run_tag}.yaml",
            dataset_paths=[dataset_remote],
            output_dir=output_dir,
            model_path=resolved_model,
            max_length=max_length,
            learning_rate=learning_rate,
            overrides=overrides or None,
        )
        os.chdir(FORK_ROOT)
        log_halo_origin()
        subprocess.run(["python", "scripts/training/distillation/self_distill.py", str(runtime_yaml)], check=True)
        volume.commit()
        return {"runtime_yaml": str(runtime_yaml), "output_dir": output_dir, "model": resolved_model, "merge": merge}

    _collector_api_env = {k: os.environ[k] for k in COLLECTOR_API_ENV_VARS if os.environ.get(k, "").strip()}

    @app.function(
        image=grpo_collect_image,
        cpu=16.0,
        memory=32768,
        volumes={VOLUME_MOUNT: volume},
        secrets=[
            modal.Secret.from_name("huggingface-secret"),
            *([modal.Secret.from_dict(_collector_api_env)] if _collector_api_env else []),
        ],
        timeout=12 * 3600,
    )
    def collect_grpo_offline(
        tasks_remote: str,
        output_dir: str,
        policy_base_url: str,
        policy_model: str,
        attempts: int = 8,
        max_workers: int = 32,
        budget_cap_usd: float = 1.0,
        user_sim_provider: str = "nebius",
        max_tasks: int | None = None,
        start_adapter: str = "",
        vllm_gpu: str = "",
    ) -> dict[str, Any]:
        """Collect GRPO attempts against ``serve_vllm_eval`` and build ``rows.jsonl`` on the volume."""
        volume.reload()
        validate_collector_env(user_sim_provider, os.environ)
        tasks_path = Path(tasks_remote)
        if not tasks_path.is_file():
            raise FileNotFoundError(f"Tasks JSONL not found on volume: {tasks_remote}")
        if not output_dir.startswith(f"{VOLUME_MOUNT}/"):
            raise ValueError(f"output_dir must start with {VOLUME_MOUNT}/, got {output_dir!r}")

        out_root = Path(output_dir)
        collect_dir = out_root / "collect"
        out_root.mkdir(parents=True, exist_ok=True)
        collect_dir.mkdir(parents=True, exist_ok=True)

        raw_lines = [ln for ln in tasks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if max_tasks is not None:
            raw_lines = raw_lines[: int(max_tasks)]
            effective_tasks = out_root / "tasks_subset.jsonl"
            effective_tasks.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
        else:
            effective_tasks = tasks_path
        expected_tasks = len(raw_lines)
        if expected_tasks == 0:
            raise ValueError(f"No tasks found in {effective_tasks}")

        wait_for_vllm_model(policy_base_url, policy_model, timeout_s=900.0)

        for k in range(1, int(attempts) + 1):
            episodes_path = collect_dir / f"seed_{k - 1}" / f"eval_v2_{policy_model}" / "episodes.jsonl"
            if k < int(attempts) and episodes_path.is_file():
                done_lines = sum(1 for ln in episodes_path.read_text(encoding="utf-8").splitlines() if ln.strip())
                if done_lines >= expected_tasks:
                    sys.stdout.write(
                        f"[collect_grpo_offline] seed_{k - 1} already has {done_lines} episodes; skipping\n"
                    )
                    sys.stdout.flush()
                    continue
            subprocess.run(
                [
                    sys.executable,
                    "/workspace/projects/appworld_ul/scripts/sort_grpo_tasks.py",
                    "--tasks",
                    str(effective_tasks),
                    "--output",
                    str(collect_dir / "kept_tasks.jsonl"),
                    "--eval-root",
                    str(collect_dir),
                    "--policy-base-url",
                    policy_base_url,
                    "--policy-model",
                    policy_model,
                    "--user-sim-provider",
                    user_sim_provider,
                    "--max-workers",
                    str(int(max_workers)),
                    "--budget-cap-usd",
                    str(float(budget_cap_usd)),
                    "--attempts",
                    str(k),
                ],
                check=True,
            )
            sys.stdout.write(f"[collect_grpo_offline] committed through seed_{k - 1} ({k}/{attempts})\n")
            sys.stdout.flush()
            volume.commit()

        rows_proc = subprocess.run(
            [
                sys.executable,
                "/workspace/projects/appworld_ul/scripts/build_offline_grpo_rows.py",
                "--rollouts",
                str(collect_dir / "kept_tasks.rollouts.jsonl"),
                "--tasks",
                str(collect_dir / "kept_tasks.jsonl"),
                "--output",
                str(out_root / "rows.jsonl"),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        rows_summary = json.loads(rows_proc.stdout.strip().splitlines()[-1])
        sort_summary = json.loads((collect_dir / "kept_tasks.summary.json").read_text(encoding="utf-8"))
        metadata: dict[str, Any] = {
            "tasks_remote": str(tasks_remote),
            "effective_tasks": str(effective_tasks),
            "expected_tasks": expected_tasks,
            "output_dir": str(output_dir),
            "policy_model": policy_model,
            "start_adapter": start_adapter,
            "vllm_gpu": vllm_gpu,
            "attempts": int(attempts),
            "max_workers": int(max_workers),
            "budget_cap_usd": float(budget_cap_usd),
            "user_sim_provider": user_sim_provider,
            "sort_summary": sort_summary,
            "rows_summary": rows_summary,
        }
        (out_root / "collection_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        volume.commit()
        return metadata

    _vllm_runtime_env: dict[str, str] = {
        "APPWORLD_VLLM_MODEL": DEFAULT_CACHED_MODEL_DIR,
        "APPWORLD_VLLM_MODEL_ID": DEFAULT_MODEL_ID,
        "APPWORLD_VLLM_CONFIG_FORMAT": DEFAULT_VLLM_CONFIG_FORMAT,
        "APPWORLD_VLLM_TOKENIZER_MODE": DEFAULT_VLLM_TOKENIZER_MODE,
        "APPWORLD_VLLM_MAX_MODEL_LEN": str(DEFAULT_VLLM_MAX_MODEL_LEN),
        **({"APPWORLD_VLLM_CHAT_TEMPLATE": DEFAULT_VLLM_CHAT_TEMPLATE} if DEFAULT_VLLM_CHAT_TEMPLATE else {}),
        **({"APPWORLD_VLLM_EXTRA_ARGS": shlex.join(DEFAULT_VLLM_EXTRA_ARGS)} if DEFAULT_VLLM_EXTRA_ARGS else {}),
        **(
            {"APPWORLD_VLLM_REASONING_PARSER": DEFAULT_VLLM_DEV_REASONING_PARSER}
            if DEFAULT_VLLM_DEV_REASONING_PARSER
            else {}
        ),
    }
    _vllm_runtime_env.update({k: v for k, v in os.environ.items() if k.startswith("APPWORLD_VLLM_")})
    if os.environ.get("APPWORLD_MODEL_PROFILE", "").strip():
        _vllm_runtime_env["APPWORLD_MODEL_PROFILE"] = os.environ["APPWORLD_MODEL_PROFILE"].strip()

    @app.function(
        image=vllm_image,
        gpu=os.environ.get("APPWORLD_VLLM_GPU", DEFAULT_VLLM_GPU),
        max_containers=1,
        volumes={VOLUME_MOUNT: volume},
        secrets=[
            modal.Secret.from_name("huggingface-secret"),
            *([modal.Secret.from_dict(_vllm_runtime_env)] if _vllm_runtime_env else []),
        ],
        timeout=7200,
        scaledown_window=120,
    )
    @modal.concurrent(max_inputs=100)
    @modal.web_server(8000, startup_timeout=900)
    def serve_vllm_eval() -> None:
        """Serve BF16 vLLM for the active model profile at 128k context with optional multi-LoRA switching."""
        volume.reload()
        default_cached = os.environ.get("APPWORLD_VLLM_MODEL", DEFAULT_CACHED_MODEL_DIR).strip() or DEFAULT_CACHED_MODEL_DIR
        fallback_hub_id = os.environ.get("APPWORLD_VLLM_MODEL_ID", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID
        model_path = default_cached
        if not Path(model_path).is_dir() and model_path.startswith(f"{VOLUME_MOUNT}/hf/"):
            model_path = fallback_hub_id
        max_model_len = int(os.environ.get("APPWORLD_VLLM_MAX_MODEL_LEN", str(DEFAULT_VLLM_MAX_MODEL_LEN)))
        max_lora_rank = int(os.environ.get("APPWORLD_VLLM_MAX_LORA_RANK", str(DEFAULT_VLLM_MAX_LORA_RANK)))
        gpu_mem = float(os.environ.get("APPWORLD_VLLM_GPU_MEM_UTIL", "0.90"))
        served_name = os.environ.get("APPWORLD_VLLM_SERVED_NAME", "").strip() or None
        lora_spec = os.environ.get("APPWORLD_VLLM_LORA_MODULES", "")
        lora_modules = parse_lora_modules_spec(lora_spec)
        config_format = (
            os.environ.get("APPWORLD_VLLM_CONFIG_FORMAT", DEFAULT_VLLM_CONFIG_FORMAT).strip()
            or DEFAULT_VLLM_CONFIG_FORMAT
        )
        tokenizer_mode = (
            os.environ.get("APPWORLD_VLLM_TOKENIZER_MODE", DEFAULT_VLLM_TOKENIZER_MODE).strip()
            or DEFAULT_VLLM_TOKENIZER_MODE
        )
        chat_template = os.environ.get("APPWORLD_VLLM_CHAT_TEMPLATE", "").strip() or None
        raw_rp = os.environ.get("APPWORLD_VLLM_REASONING_PARSER", "").strip()
        reasoning_parser = None if not raw_rp or raw_rp.lower() == "none" else raw_rp
        raw_tp = os.environ.get("APPWORLD_VLLM_TOOL_CALL_PARSER", "").strip()
        tool_call_parser = None if not raw_tp or raw_tp.lower() == "none" else raw_tp
        raw_extra = os.environ.get("APPWORLD_VLLM_EXTRA_ARGS", "").strip()
        extra_args = tuple(shlex.split(raw_extra)) if raw_extra else ()

        cmd = build_vllm_serve_command(
            model_path=model_path,
            host="0.0.0.0",
            port=8000,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_mem,
            enable_prefix_caching=True,
            config_format=config_format,
            tokenizer_mode=tokenizer_mode,
            lora_modules=lora_modules,
            max_lora_rank=max_lora_rank,
            served_model_name=served_name,
            tool_call_parser=tool_call_parser,
            reasoning_parser=reasoning_parser,
            chat_template=chat_template,
            extra_args=extra_args,
        )
        sys.stdout.write("[serve_vllm_eval] Launching: " + " ".join(cmd) + "\n")
        sys.stdout.write(
            "[serve_vllm_eval] Run eval against this endpoint:\n  "
            + format_eval_cli_command(
                base_url="<MODAL_VLLM_ENDPOINT_URL>/v1",
                policy_model=lora_modules[0][0] if lora_modules else (served_name or model_path),
            )
            + "\n"
        )
        subprocess.Popen(cmd)

    @app.local_entrypoint()
    def main(
        action: str = "help",
        local_dataset: str = "",
        local_config: str = DEFAULT_LOCAL_CONFIG,
        remote_dataset_dir: str = "/datasets/appworld_ul",
        dataset_remote: str = DEFAULT_REMOTE_DATASET,
        config_remote: str = DEFAULT_REMOTE_CONFIG,
        output_dir: str = DEFAULT_OUTPUT_DIR,
        output_jsonl: str = "",
        exclude_worlds_from_jsonl: str = "",
        general_replay_dataset: str = "HuggingFaceH4/ultrachat_200k",
        general_replay_split: str = "train_sft",
        general_replay_pool_size: int = 250,
        replay_ratio: float = 0.25,
        max_normal_ratio: float = 0.30,
        conversation_field: str = "messages",
        seed: int = 42,
        summary_out: str = "",
        metadata_out: str = "",
        learning_rate: float | None = None,
        max_length: int | None = None,
        packing: bool | None = None,
        per_device_train_batch_size: int | None = None,
        gradient_accumulation_steps: int | None = None,
        num_train_epochs: float | None = None,
        max_steps: int | None = None,
        save_strategy: str = "",
        save_steps: int | None = None,
        eval_steps: int | None = None,
        gradient_checkpointing: bool | None = None,
        test_size: float | None = None,
        adapter_dir: str = "",
        adapter2_dir: str = "",
        merged_output_dir: str = "",
        base_model_dir: str = "",
        model_id: str = "",
        merge_checkpoint_name: str = "",
        base_url: str = "",
        policy_model: str = "ckpt48",
    ) -> None:
        """Local CLI entrypoint dispatching upload, format_sft_data, precache, train, merge, or eval command printout."""
        if action == "upload_data":
            ds_files = [p.strip() for p in local_dataset.split(",") if p.strip()]
            if not ds_files:
                raise ValueError("--local-dataset is required for --action upload_data")
            sys.stdout.write(
                json.dumps(
                    upload_data(ds_files, local_config=local_config, remote_dataset_dir=remote_dataset_dir),
                    indent=2,
                )
                + "\n"
            )
        elif action == "format_sft_data":
            if not dataset_remote or not output_jsonl:
                raise ValueError("--dataset-remote and --output-jsonl are required for --action format_sft_data")
            sys.stdout.write(
                json.dumps(
                    format_sft_data.remote(
                        input_jsonls=dataset_remote,
                        output_jsonl=output_jsonl,
                        exclude_worlds_from_jsonl=exclude_worlds_from_jsonl,
                        general_replay_dataset=general_replay_dataset,
                        general_replay_split=general_replay_split,
                        general_replay_pool_size=general_replay_pool_size,
                        replay_ratio=replay_ratio,
                        max_normal_ratio=max_normal_ratio,
                        conversation_field=conversation_field,
                        seed=seed,
                        summary_out=summary_out,
                        metadata_out=metadata_out,
                    ),
                    indent=2,
                )
                + "\n"
            )
        elif action == "precache_model":
            target_model_id = model_id.strip() or DEFAULT_MODEL_ID
            target_dir = base_model_dir.strip() or DEFAULT_CACHED_MODEL_DIR
            sys.stdout.write(
                json.dumps(
                    precache_model.remote(
                        model_id=target_model_id,
                        local_dir=target_dir,
                        require_mistral_files=DEFAULT_IS_MISTRAL if not model_id.strip() else ("mistral" in target_model_id.lower()),
                    ),
                    indent=2,
                )
                + "\n"
            )
        elif action == "train_sft":
            staged = {}
            if dataset_remote.startswith("hf://"):
                from huggingface_hub import hf_hub_download  # noqa: PLC0415  (only this local step needs it)

                repo, revision, repo_file = parse_hub_dataset_ref(dataset_remote)
                fetch = {"repo_id": repo, "revision": revision, "repo_type": "dataset"}
                local_file = hf_hub_download(filename=repo_file, **fetch)
                manifest = hf_hub_download(filename=f"{Path(repo_file).parent.as_posix()}/manifest.json", **fetch)
                digest = verify_hub_file(local_file, manifest, repo_file)
                remote_rel = f"/datasets/hub/{repo.replace('/', '__')}/{revision}/{Path(repo_file).name}"
                staged[local_file] = remote_rel
                dataset_remote = f"{VOLUME_MOUNT}{remote_rel}"
                sys.stdout.write(f"[data] {repo}@{revision}:{repo_file} sha256 {digest} -> {dataset_remote}\n")
            # The checked-in recipe is the one that trains, so it always replaces the volume's copy.
            cfg_rel = f"/configs/{Path(local_config).name}"
            staged[str(Path(local_config).resolve())] = cfg_rel
            config_remote = f"{VOLUME_MOUNT}{cfg_rel}"
            with volume.batch_upload(force=True) as batch:
                for local_path, rel in staged.items():
                    batch.put_file(local_path, rel)
            sys.stdout.write(
                json.dumps(
                    train_sft.remote(
                        dataset_remote=dataset_remote,
                        config_remote=config_remote,
                        output_dir=output_dir,
                        model_path=base_model_dir,
                        learning_rate=learning_rate,
                        max_length=max_length,
                        packing=packing,
                        per_device_train_batch_size=per_device_train_batch_size,
                        gradient_accumulation_steps=gradient_accumulation_steps,
                        num_train_epochs=num_train_epochs,
                        max_steps=max_steps,
                        save_strategy=save_strategy,
                        save_steps=save_steps,
                        eval_steps=eval_steps,
                        gradient_checkpointing=gradient_checkpointing,
                        test_size=test_size,
                        merge_checkpoint_name=merge_checkpoint_name,
                        merged_output_dir=merged_output_dir,
                    ),
                    indent=2,
                )
                + "\n"
            )
        elif action == "merge_checkpoint":
            if not adapter_dir or not merged_output_dir:
                raise ValueError("--adapter-dir and --merged-output-dir are required for --action merge_checkpoint")
            sys.stdout.write(
                json.dumps(
                    merge_checkpoint.remote(
                        adapter_dir=adapter_dir,
                        output_dir=merged_output_dir,
                        base_model_dir=base_model_dir,
                    ),
                    indent=2,
                )
                + "\n"
            )
        elif action == "compose_adapters":
            if not adapter_dir or not adapter2_dir or not output_dir or output_dir == DEFAULT_OUTPUT_DIR:
                raise ValueError(
                    "--adapter-dir, --adapter2-dir, and --output-dir are required for --action compose_adapters"
                )
            sys.stdout.write(
                json.dumps(
                    compose_adapters.remote(
                        adapter1_dir=adapter_dir,
                        adapter2_dir=adapter2_dir,
                        output_dir=output_dir,
                    ),
                    indent=2,
                )
                + "\n"
            )
        elif action == "score_hf_logprobs":
            if not dataset_remote or not merged_output_dir or not adapter_dir or not adapter2_dir or not output_jsonl:
                raise ValueError(
                    "--dataset-remote, --merged-output-dir, --adapter-dir (GRPO ckpt), --adapter2-dir (composed), "
                    "and --output-jsonl are required for --action score_hf_logprobs"
                )
            sys.stdout.write(
                json.dumps(
                    score_hf_episode_logprobs.remote(
                        rows_remote=dataset_remote,
                        merged_model_dir=merged_output_dir,
                        grpo_adapter_dir=adapter_dir,
                        composed_adapter_dir=adapter2_dir,
                        output_json=output_jsonl,
                    ),
                    indent=2,
                )
                + "\n"
            )
        elif action == "train_grpo_offline":
            if not local_dataset or not output_dir or output_dir == DEFAULT_OUTPUT_DIR:
                raise ValueError(
                    "--local-dataset, --local-config and --output-dir are required for train_grpo_offline"
                )
            if not merged_output_dir:
                raise ValueError(
                    "--merged-output-dir (the standalone starting model or merge target) is required for train_grpo_offline"
                )
            cfg_name = f"{Path(output_dir).name}_{Path(local_config).name}"
            uploaded = upload_data(
                [local_dataset],
                local_config=local_config,
                remote_dataset_dir=remote_dataset_dir,
                remote_config_name=cfg_name,
            )
            sys.stdout.write(
                json.dumps(
                    train_grpo_offline.remote(
                        dataset_remote=uploaded["uploaded_datasets"][0],
                        config_remote=uploaded["uploaded_config"],
                        output_dir=output_dir,
                        start_adapter=adapter_dir,
                        merged_dir=merged_output_dir,
                        learning_rate=learning_rate,
                        max_steps=max_steps,
                        save_strategy=save_strategy,
                        save_steps=save_steps,
                        base_model_dir=base_model_dir,
                    ),
                    indent=2,
                )
                + "\n"
            )
        elif action == "train_opsd_offline":
            if not local_dataset or not output_dir or output_dir == DEFAULT_OUTPUT_DIR:
                raise ValueError(
                    "--local-dataset, --local-config and --output-dir are required for train_opsd_offline"
                )
            if adapter_dir and not merged_output_dir:
                raise ValueError("--merged-output-dir is required when --adapter-dir is set for train_opsd_offline")
            cfg_name = f"{Path(output_dir).name}_{Path(local_config).name}"
            uploaded = upload_data(
                [local_dataset],
                local_config=local_config,
                remote_dataset_dir=remote_dataset_dir,
                remote_config_name=cfg_name,
            )
            sys.stdout.write(
                json.dumps(
                    train_opsd_offline.remote(
                        dataset_remote=uploaded["uploaded_datasets"][0],
                        config_remote=uploaded["uploaded_config"],
                        output_dir=output_dir,
                        start_adapter=adapter_dir,
                        merged_dir=merged_output_dir,
                        learning_rate=learning_rate,
                        max_steps=max_steps,
                        save_strategy=save_strategy,
                        save_steps=save_steps,
                        base_model_dir=base_model_dir,
                        max_length=max_length,
                    ),
                    indent=2,
                )
                + "\n"
            )
        elif action == "print_eval_cmd":
            url = base_url or "<MODAL_VLLM_ENDPOINT_URL>/v1"
            sys.stdout.write(format_eval_cli_command(base_url=url, policy_model=policy_model) + "\n")
        else:
            sys.stdout.write(
                "Actions: upload_data | format_sft_data | precache_model | train_sft | train_grpo_offline | "
                "train_opsd_offline | merge_checkpoint | print_eval_cmd\n"
                "For 128k vLLM serving: MODAL_IMAGE_BUILDER_VERSION=2025.06 modal serve "
                "projects/appworld_ul/scripts/modal_train_and_eval.py\n"
            )
