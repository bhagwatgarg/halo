"""CPU unit tests for exact rank-sum rsLoRA adapter composition."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import pytest

from projects.appworld_ul.scripts import compose_rslora_adapters as comp
from projects.appworld_ul.scripts import verify_composed_adapter_fidelity as fidelity


def _base_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "peft_type": "LORA",
        "base_model_name_or_path": "/mnt/halo/hf/ministral3-14b-bf16",
        "target_modules": r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
        "r": 32,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "use_rslora": True,
        "use_dora": False,
        "lora_bias": False,
        "bias": "none",
        "fan_in_fan_out": False,
        "modules_to_save": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "inference_mode": True,
    }
    cfg.update(overrides)
    return cfg


def _matmul(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    out_h, inner, out_w = len(left), len(right), len(right[0])
    return [[sum(left[i][k] * right[k][j] for k in range(inner)) for j in range(out_w)] for i in range(out_h)]


def _rand_mat(rng: random.Random, rows: int, cols: int) -> list[list[float]]:
    return [[rng.uniform(-1.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def test_composed_delta_matches_sum_of_two_scaled_rslora_deltas() -> None:
    rng = random.Random(1234)
    r, alpha, d_out, d_in = 4, 16, 7, 5
    cfg1 = _base_cfg(r=r, lora_alpha=alpha, lora_dropout=0.05)
    cfg2 = _base_cfg(r=r, lora_alpha=alpha, lora_dropout=0.0, base_model_name_or_path="/mnt/halo/checkpoints/merged")

    composed_cfg = comp.build_composed_config(cfg1, cfg2, expected_r=r, expected_alpha=alpha)
    assert composed_cfg["r"] == 2 * r
    assert composed_cfg["use_rslora"] is True
    assert composed_cfg["lora_alpha"] == pytest.approx(alpha * math.sqrt(2.0))
    assert composed_cfg["lora_dropout"] == 0.0
    assert composed_cfg["base_model_name_or_path"] == cfg1["base_model_name_or_path"]

    a1, b1 = _rand_mat(rng, r, d_in), _rand_mat(rng, d_out, r)
    a2, b2 = _rand_mat(rng, r, d_in), _rand_mat(rng, d_out, r)
    a_comp, b_comp = comp.compose_lora_pair_lists(a1, b1, a2, b2, expected_r=r)

    s_src = alpha / math.sqrt(r)
    s_comp = composed_cfg["lora_alpha"] / math.sqrt(composed_cfg["r"])
    d1 = _matmul(b1, a1)
    d2 = _matmul(b2, a2)
    d_comp = _matmul(b_comp, a_comp)

    for i in range(d_out):
        for j in range(d_in):
            expected = s_src * d1[i][j] + s_src * d2[i][j]
            actual = s_comp * d_comp[i][j]
            assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_validate_composable_configs_rejects_mismatches_loudly() -> None:
    c1 = _base_cfg()
    assert comp.validate_composable_configs(c1, _base_cfg(lora_dropout=0.0), expected_r=32, expected_alpha=32) == (
        32,
        32.0,
    )

    with pytest.raises(ValueError, match="target_modules"):
        comp.validate_composable_configs(c1, _base_cfg(target_modules=["q_proj"]))
    with pytest.raises(ValueError, match="'r'"):
        comp.validate_composable_configs(c1, _base_cfg(r=16))
    with pytest.raises(ValueError, match="Expected adapter rank"):
        comp.validate_composable_configs(_base_cfg(r=16), _base_cfg(r=16), expected_r=32)
    with pytest.raises(ValueError, match="'lora_alpha'"):
        comp.validate_composable_configs(c1, _base_cfg(lora_alpha=64))
    with pytest.raises(ValueError, match="Expected adapter lora_alpha"):
        comp.validate_composable_configs(_base_cfg(lora_alpha=64), _base_cfg(lora_alpha=64), expected_alpha=32)
    with pytest.raises(ValueError, match="use_rslora"):
        comp.validate_composable_configs(c1, _base_cfg(use_rslora=False))
    with pytest.raises(ValueError, match="DoRA"):
        comp.validate_composable_configs(c1, _base_cfg(use_dora=True))
    with pytest.raises(ValueError, match="modules_to_save"):
        comp.validate_composable_configs(c1, _base_cfg(modules_to_save=["lm_head"]))


def test_validate_key_sets_rejects_mismatched_or_unexpected_keys() -> None:
    keys = ["layer.0.q_proj.lora_A.weight", "layer.0.q_proj.lora_B.weight"]
    a_keys, b_keys = comp.validate_key_sets(keys, list(reversed(keys)))
    assert a_keys == ["layer.0.q_proj.lora_A.weight"]
    assert b_keys == ["layer.0.q_proj.lora_B.weight"]

    with pytest.raises(ValueError, match="key sets differ"):
        comp.validate_key_sets(keys, [*keys, "layer.1.q_proj.lora_A.weight"])
    with pytest.raises(ValueError, match="Unsupported adapter tensor key"):
        comp.validate_key_sets([*keys, "layer.0.q_proj.bias"], [*keys, "layer.0.q_proj.bias"])
    with pytest.raises(ValueError, match="Unpaired LoRA A/B keys"):
        comp.validate_key_sets(["layer.0.q_proj.lora_A.weight"], ["layer.0.q_proj.lora_A.weight"])


@pytest.mark.skipif(comp.torch is None or comp.save_file is None, reason="requires torch and safetensors")
def test_compose_adapter_dirs_roundtrip_exact_delta_and_preserves_sources(tmp_path: Path) -> None:
    torch = comp.torch
    save_file = comp.save_file
    load_file = comp.load_file

    r, alpha = 4, 8
    gen = torch.Generator().manual_seed(99)
    sd1 = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(
            (r, 6), generator=gen
        ),
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(
            (10, r), generator=gen
        ),
    }
    sd2 = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(
            (r, 6), generator=gen
        ),
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(
            (10, r), generator=gen
        ),
    }
    d1, d2, out = tmp_path / "a1", tmp_path / "a2", tmp_path / "composed"
    for d, sd, dropout in ((d1, sd1, 0.05), (d2, sd2, 0.0)):
        d.mkdir()
        (d / "adapter_config.json").write_text(
            json.dumps(_base_cfg(r=r, lora_alpha=alpha, lora_dropout=dropout)), encoding="utf-8"
        )
        save_file(sd, str(d / "adapter_model.safetensors"))

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        comp.compose_adapter_dirs(d1, d2, d1, expected_r=r, expected_alpha=alpha)

    summary = comp.compose_adapter_dirs(d1, d2, out, expected_r=r, expected_alpha=alpha)
    assert summary["composed_r"] == 8
    assert summary["self_check_max_abs_err"] < 1e-6

    out_cfg = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
    out_sd = load_file(str(out / "adapter_model.safetensors"), device="cpu")
    a_k = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"
    b_k = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight"
    expected = (alpha / math.sqrt(r)) * (sd1[b_k] @ sd1[a_k] + sd2[b_k] @ sd2[a_k])
    actual = (out_cfg["lora_alpha"] / math.sqrt(out_cfg["r"])) * (out_sd[b_k] @ out_sd[a_k])
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_fidelity_gap_summary_and_gate_catch_above_16k_drift() -> None:
    ref = [None, -0.5, -0.5, -0.5, -0.5]
    good = [None, -0.51, -0.49, -0.51, -0.49]
    rep_good = fidelity.summarize_logprob_gaps(ref, good, split_pos=3)
    assert rep_good["below_split"]["mean"] == pytest.approx(0.01)
    assert rep_good["above_split"]["mean"] == pytest.approx(0.01)
    ok, reasons = fidelity.check_fidelity_gate(rep_good, max_mean_gap=0.03, max_above_minus_below=0.015)
    assert ok and not reasons

    drifted = [None, -0.51, -0.49, -0.56, -0.57]
    rep_bad = fidelity.summarize_logprob_gaps(ref, drifted, split_pos=3)
    assert rep_bad["above_split"]["mean"] == pytest.approx(0.065)
    ok_bad, reasons_bad = fidelity.check_fidelity_gate(rep_bad, max_mean_gap=0.03, max_above_minus_below=0.015)
    assert not ok_bad and any("above_3" in r for r in reasons_bad) and any("drift" in r for r in reasons_bad)
