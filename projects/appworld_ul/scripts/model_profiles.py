#!/usr/bin/env python
"""Model profile loader for multi-model AppWorld-UL training, merging, and vLLM serving."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROFILES_PATH = _REPO_ROOT / "projects/appworld_ul/configs/model_profiles.yaml"
DEFAULT_REMOTE_TEMPLATES_DIR = "/templates"


def _load_registry(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or DEFAULT_PROFILES_PATH
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        raise ValueError(f"Invalid model profiles registry at {path}")
    return data


def list_model_profiles(config_path: Path | None = None) -> list[str]:
    """Return sorted profile names declared in ``model_profiles.yaml``."""
    return sorted(_load_registry(config_path)["profiles"].keys())


def resolve_profile_name(name: str | None = None, *, config_path: Path | None = None) -> str:
    """Resolve explicit name, ``APPWORLD_MODEL_PROFILE`` env var, or the registry's ``default_profile``."""
    registry = _load_registry(config_path)
    chosen = (name or "").strip() or os.environ.get("APPWORLD_MODEL_PROFILE", "").strip()
    if not chosen:
        chosen = str(registry["default_profile"]).strip()
    if chosen not in registry["profiles"]:
        raise ValueError(
            f"Unknown model profile {chosen!r}; available profiles: {sorted(registry['profiles'].keys())}"
        )
    return chosen


def load_model_profile(name: str | None = None, *, config_path: Path | None = None) -> dict[str, Any]:
    """Load one named model profile from ``model_profiles.yaml`` with its ``name`` key populated."""
    registry = _load_registry(config_path)
    chosen = resolve_profile_name(name, config_path=config_path)
    profile = dict(registry["profiles"][chosen])
    profile["name"] = chosen
    return profile


def resolve_vllm_chat_template_path(
    profile: Mapping[str, Any],
    *,
    remote_root: str = DEFAULT_REMOTE_TEMPLATES_DIR,
) -> str | None:
    """Map a profile's repo-relative ``chat_template`` path to its baked-in path inside ``vllm_image``."""
    raw = str(profile.get("chat_template") or "").strip()
    if not raw:
        return None
    return f"{remote_root.rstrip('/')}/{Path(raw).name}"


def build_profile_shell_env(profile: Mapping[str, Any], *, mode: str = "dev") -> dict[str, str]:
    """Derive shell-exportable environment defaults for a model profile and eval/train mode."""
    extra_args = [str(x) for x in (profile.get("vllm_extra_args") or ())]
    is_general = mode == "general"
    max_len = int(
        profile.get("vllm_general_max_model_len")
        if is_general and profile.get("vllm_general_max_model_len") is not None
        else profile.get("vllm_max_model_len", 131072)
    )
    tool_parser = str(profile.get("vllm_general_tool_call_parser") or "") if is_general else ""
    reasoning_parser = str(
        (profile.get("vllm_general_reasoning_parser") if is_general else profile.get("vllm_dev_reasoning_parser"))
        or ""
    )
    chat_template_local = str(profile.get("chat_template") or "")
    chat_template_remote = resolve_vllm_chat_template_path(profile) or ""
    return {
        "APPWORLD_MODEL_PROFILE": str(profile["name"]),
        "PROFILE_MODEL_ID": str(profile["model_id"]),
        "PROFILE_CACHED_MODEL_DIR": str(profile["cached_model_dir"]),
        "PROFILE_MODAL_APP_NAME": str(profile["modal_app_name"]),
        "PROFILE_SFT_CONFIG": str(profile["sft_config"]),
        "PROFILE_GRPO_CONFIG": str(profile["grpo_config"]),
        "PROFILE_SFT_OUTPUT_DIR": str(profile["sft_output_dir"]),
        "PROFILE_VLLM_GPU": str(profile.get("vllm_gpu", "H100")),
        "PROFILE_VLLM_CONFIG_FORMAT": str(profile.get("vllm_config_format", "auto")),
        "PROFILE_VLLM_TOKENIZER_MODE": str(profile.get("vllm_tokenizer_mode", "auto")),
        "PROFILE_VLLM_MAX_MODEL_LEN": str(max_len),
        "PROFILE_VLLM_TOOL_CALL_PARSER": tool_parser,
        "PROFILE_VLLM_REASONING_PARSER": reasoning_parser,
        "PROFILE_VLLM_CHAT_TEMPLATE": chat_template_remote,
        "PROFILE_CHAT_TEMPLATE_LOCAL": chat_template_local,
        "PROFILE_VLLM_EXTRA_ARGS": shlex.join(extra_args) if extra_args else "",
        "PROFILE_IS_MISTRAL": "1" if profile.get("is_mistral") else "0",
        "PROFILE_SUPPORTS_VLLM_LORA": "1" if profile.get("supports_vllm_lora", True) else "0",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve a model profile for AppWorld-UL shell scripts.")
    parser.add_argument("--profile", default=None, help="Profile name (defaults to APPWORLD_MODEL_PROFILE or default).")
    parser.add_argument("--mode", default="dev", choices=("dev", "general", "grpo_sort", "train"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    profile = load_model_profile(args.profile, config_path=args.config)
    if args.as_json:
        sys.stdout.write(json.dumps(profile, indent=2) + "\n")
        return 0
    env_map = build_profile_shell_env(profile, mode=args.mode)
    for key, val in env_map.items():
        sys.stdout.write(f"{key}={shlex.quote(val)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
