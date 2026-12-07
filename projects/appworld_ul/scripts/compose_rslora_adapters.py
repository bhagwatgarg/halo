#!/usr/bin/env python
"""Compose two sequential rsLoRA adapters trained on identical targets into one exact rank-sum rsLoRA adapter.

Given adapter 1 (trained on the Hub base) and adapter 2 (trained on the merge of adapter 1 into that base), where both
have identical ``target_modules``, ``r``, ``lora_alpha``, ``use_rslora=True`` and key sets:
    delta = (alpha / sqrt(r)) * (B1 @ A1 + B2 @ A2)
          = (alpha * sqrt(2) / sqrt(2 * r)) * ([B1 | B2] @ [A1 ; A2])

Writes a new adapter directory without modifying either source adapter.
Usage:
    python projects/appworld_ul/scripts/compose_rslora_adapters.py \
        --adapter1 /path/to/sft/checkpoint-117 \
        --adapter2 /path/to/grpo/checkpoint-156 \
        --output /path/to/composed_r1_full
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import torch
    from safetensors.torch import load_file, save_file
except ImportError:  # host venv without torch/safetensors; pure-Python validation and matrix helpers stay testable
    torch = None  # type: ignore[assignment]
    load_file = None  # type: ignore[assignment]
    save_file = None  # type: ignore[assignment]

_A_SUFFIX = ".lora_A.weight"
_B_SUFFIX = ".lora_B.weight"


def _require_equal_field(cfg1: Mapping[str, Any], cfg2: Mapping[str, Any], field: str) -> Any:
    v1, v2 = cfg1.get(field), cfg2.get(field)
    if v1 != v2:
        raise ValueError(f"Adapters disagree on {field!r}: {v1!r} != {v2!r}")
    return v1


def validate_composable_configs(
    cfg1: Mapping[str, Any],
    cfg2: Mapping[str, Any],
    *,
    expected_r: int | None = None,
    expected_alpha: float | None = None,
) -> tuple[int, float]:
    """Fail loudly unless both PEFT configs are identical plain rsLoRA adapters eligible for exact concatenation."""
    for idx, cfg in ((1, cfg1), (2, cfg2)):
        if cfg.get("peft_type") != "LORA":
            raise ValueError(f"Adapter {idx} peft_type must be 'LORA', got {cfg.get('peft_type')!r}")
        if cfg.get("use_rslora") is not True:
            raise ValueError(f"Adapter {idx} must have use_rslora=True, got {cfg.get('use_rslora')!r}")
        if cfg.get("use_dora"):
            raise ValueError(f"Adapter {idx} uses DoRA, which cannot be composed by linear concatenation")
        if cfg.get("lora_bias"):
            raise ValueError(f"Adapter {idx} uses lora_bias=True, which is unsupported for composition")
        if cfg.get("bias", "none") != "none":
            raise ValueError(f"Adapter {idx} has bias={cfg.get('bias')!r}; only 'none' is supported")
        if cfg.get("fan_in_fan_out"):
            raise ValueError(f"Adapter {idx} has fan_in_fan_out=True, which is unsupported for composition")
        if cfg.get("modules_to_save"):
            raise ValueError(f"Adapter {idx} has modules_to_save={cfg.get('modules_to_save')!r}; unsupported")
        if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
            raise ValueError(f"Adapter {idx} sets rank_pattern/alpha_pattern; uniform rank/alpha is required")

    target_modules = _require_equal_field(cfg1, cfg2, "target_modules")
    if not target_modules:
        raise ValueError("target_modules must be non-empty on both adapters")

    r = _require_equal_field(cfg1, cfg2, "r")
    if not isinstance(r, int) or isinstance(r, bool) or r <= 0:
        raise ValueError(f"Adapter rank r must be a positive integer, got {r!r}")
    if expected_r is not None and r != expected_r:
        raise ValueError(f"Expected adapter rank r={expected_r}, got {r!r}")

    alpha = _require_equal_field(cfg1, cfg2, "lora_alpha")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError(f"Adapter lora_alpha must be a positive finite number, got {alpha!r}")
    if expected_alpha is not None and not math.isclose(float(alpha), float(expected_alpha), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Expected adapter lora_alpha={expected_alpha}, got {alpha!r}")

    return r, float(alpha)


def build_composed_config(
    cfg1: Mapping[str, Any],
    cfg2: Mapping[str, Any],
    *,
    expected_r: int | None = None,
    expected_alpha: float | None = None,
) -> dict[str, Any]:
    """Build the exact rank-2r rsLoRA adapter_config dict with lora_alpha = alpha * sqrt(2)."""
    r, alpha = validate_composable_configs(cfg1, cfg2, expected_r=expected_r, expected_alpha=expected_alpha)
    composed = dict(cfg1)
    composed["r"] = 2 * r
    composed["lora_alpha"] = alpha * math.sqrt(2.0)
    composed["use_rslora"] = True
    composed["lora_dropout"] = 0.0
    composed["inference_mode"] = True
    return composed


def validate_key_sets(keys1: Sequence[str], keys2: Sequence[str]) -> tuple[list[str], list[str]]:
    """Require identical key sets containing only paired ``.lora_A.weight`` and ``.lora_B.weight`` tensors."""
    set1, set2 = set(keys1), set(keys2)
    if set1 != set2:
        only1 = sorted(set1 - set2)
        only2 = sorted(set2 - set1)
        raise ValueError(
            f"Adapter key sets differ: only_in_1={only1[:5]} ({len(only1)}), only_in_2={only2[:5]} ({len(only2)})"
        )
    if not set1:
        raise ValueError("Adapter state dicts are empty")

    a_keys: list[str] = []
    b_keys: list[str] = []
    for key in sorted(set1):
        if key.endswith(_A_SUFFIX):
            a_keys.append(key)
        elif key.endswith(_B_SUFFIX):
            b_keys.append(key)
        else:
            raise ValueError(f"Unsupported adapter tensor key for composition: {key!r}")

    a_prefixes = {k.removesuffix(_A_SUFFIX) for k in a_keys}
    b_prefixes = {k.removesuffix(_B_SUFFIX) for k in b_keys}
    if a_prefixes != b_prefixes:
        raise ValueError(
            f"Unpaired LoRA A/B keys: A_only={sorted(a_prefixes - b_prefixes)[:5]}, "
            f"B_only={sorted(b_prefixes - a_prefixes)[:5]}"
        )
    return a_keys, b_keys


def compose_lora_pair_lists(
    a1: Sequence[Sequence[float]],
    b1: Sequence[Sequence[float]],
    a2: Sequence[Sequence[float]],
    b2: Sequence[Sequence[float]],
    *,
    expected_r: int,
) -> tuple[list[list[float]], list[list[float]]]:
    """Pure-Python exact concatenation ``A = [A1 ; A2]`` (dim 0) and ``B = [B1 | B2]`` (dim 1)."""
    if len(a1) != expected_r or len(a2) != expected_r:
        raise ValueError(f"Expected A row count {expected_r}, got {len(a1)} and {len(a2)}")
    if not a1 or len(a1[0]) != len(a2[0]):
        raise ValueError("A matrices must share identical non-zero input width")
    if len(b1) != len(b2) or not b1:
        raise ValueError("B matrices must share identical non-zero output height")
    if any(len(row) != expected_r for row in b1) or any(len(row) != expected_r for row in b2):
        raise ValueError(f"Expected B column count {expected_r}")

    a_out = [list(row) for row in a1] + [list(row) for row in a2]
    b_out = [list(r1) + list(r2) for r1, r2 in zip(b1, b2, strict=True)]
    return a_out, b_out


def compose_state_dicts(
    sd1: Mapping[str, Any],
    sd2: Mapping[str, Any],
    *,
    expected_r: int,
) -> dict[str, Any]:
    """Concatenate two ``torch.Tensor`` LoRA state dicts along rank dim (A dim=0, B dim=1)."""
    if torch is None:
        raise RuntimeError("torch is required to compose tensor state dicts")
    a_keys, b_keys = validate_key_sets(list(sd1.keys()), list(sd2.keys()))
    composed: dict[str, Any] = {}
    for key in a_keys:
        t1, t2 = sd1[key], sd2[key]
        if t1.shape != t2.shape or t1.ndim != 2 or t1.shape[0] != expected_r:
            raise ValueError(
                f"{key}: expected matching 2D shape ({expected_r}, in), got {tuple(t1.shape)} vs {tuple(t2.shape)}"
            )
        if t1.dtype != t2.dtype:
            raise ValueError(f"{key}: dtype mismatch {t1.dtype} vs {t2.dtype}")
        composed[key] = torch.cat([t1, t2], dim=0).contiguous()
    for key in b_keys:
        t1, t2 = sd1[key], sd2[key]
        if t1.shape != t2.shape or t1.ndim != 2 or t1.shape[1] != expected_r:
            raise ValueError(
                f"{key}: expected matching 2D shape (out, {expected_r}), got {tuple(t1.shape)} vs {tuple(t2.shape)}"
            )
        if t1.dtype != t2.dtype:
            raise ValueError(f"{key}: dtype mismatch {t1.dtype} vs {t2.dtype}")
        composed[key] = torch.cat([t1, t2], dim=1).contiguous()
    return composed


def compose_adapter_dirs(
    adapter1_dir: Path | str,
    adapter2_dir: Path | str,
    output_dir: Path | str,
    *,
    expected_r: int | None = 32,
    expected_alpha: float | None = 32.0,
) -> dict[str, Any]:
    """Compose two safetensors rsLoRA directories into a new directory without modifying either source."""
    if load_file is None or save_file is None or torch is None:
        raise RuntimeError("torch and safetensors are required to compose adapter directories")

    dir1 = Path(adapter1_dir).resolve()
    dir2 = Path(adapter2_dir).resolve()
    out = Path(output_dir).resolve()
    if out in (dir1, dir2):
        raise ValueError(f"Refusing to overwrite source adapter directory: {out}")

    cfg1_path, cfg2_path = dir1 / "adapter_config.json", dir2 / "adapter_config.json"
    w1_path, w2_path = dir1 / "adapter_model.safetensors", dir2 / "adapter_model.safetensors"
    for p in (cfg1_path, cfg2_path, w1_path, w2_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required adapter file: {p}")

    cfg1 = json.loads(cfg1_path.read_text(encoding="utf-8"))
    cfg2 = json.loads(cfg2_path.read_text(encoding="utf-8"))
    composed_cfg = build_composed_config(cfg1, cfg2, expected_r=expected_r, expected_alpha=expected_alpha)
    source_r = int(cfg1["r"])

    sd1 = load_file(str(w1_path), device="cpu")
    sd2 = load_file(str(w2_path), device="cpu")
    composed_sd = compose_state_dicts(sd1, sd2, expected_r=source_r)

    # Exactness self-check on the first A/B pair in fp64 before writing.
    first_a = next(k for k in sorted(composed_sd) if k.endswith(_A_SUFFIX))
    first_b = first_a.removesuffix(_A_SUFFIX) + _B_SUFFIX
    s_src = float(cfg1["lora_alpha"]) / math.sqrt(source_r)
    s_out = float(composed_cfg["lora_alpha"]) / math.sqrt(int(composed_cfg["r"]))
    expected_delta = s_src * (
        sd1[first_b].double() @ sd1[first_a].double() + sd2[first_b].double() @ sd2[first_a].double()
    )
    actual_delta = s_out * (composed_sd[first_b].double() @ composed_sd[first_a].double())
    max_abs_err = float((actual_delta - expected_delta).abs().max().item())
    if max_abs_err > 1e-6:
        raise RuntimeError(f"Composed delta self-check failed on {first_a}: max_abs_err={max_abs_err:.3e}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "adapter_config.json").write_text(json.dumps(composed_cfg, indent=2) + "\n", encoding="utf-8")
    save_file(composed_sd, str(out / "adapter_model.safetensors"))

    return {
        "adapter1": str(dir1),
        "adapter2": str(dir2),
        "output_dir": str(out),
        "base_model_name_or_path": composed_cfg["base_model_name_or_path"],
        "source_r": source_r,
        "composed_r": composed_cfg["r"],
        "composed_lora_alpha": composed_cfg["lora_alpha"],
        "use_rslora": composed_cfg["use_rslora"],
        "num_tensors": len(composed_sd),
        "self_check_layer": first_a.removesuffix(_A_SUFFIX),
        "self_check_max_abs_err": max_abs_err,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter1", type=Path, required=True)
    parser.add_argument("--adapter2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-r", type=int, default=32)
    parser.add_argument("--expected-alpha", type=float, default=32.0)
    args = parser.parse_args(argv)
    summary = compose_adapter_dirs(
        args.adapter1,
        args.adapter2,
        args.output,
        expected_r=args.expected_r,
        expected_alpha=args.expected_alpha,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
