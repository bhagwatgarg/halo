"""TDD tests for Patch Set B: RFT recovery/per-turn audit, Step-SMPO length guard, eval scripts, providers.yaml."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from projects.appworld_ul.scripts import run_eval

REPO_ROOT = Path(__file__).resolve().parents[3]


class _StubTokenizer:
    """Minimal word/4-char tokenizer stub for CPU-only unit tests (no HF download)."""

    def apply_chat_template(
        self, messages: list[dict[str, Any]], *, tokenize: bool = False, add_generation_prompt: bool = False
    ) -> str:
        del tokenize, add_generation_prompt
        return "\n".join(f"{m['role']}: {m.get('content', '')}" for m in messages)

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
        del add_special_tokens
        n = max(1, len(text) // 4) if text else 0
        return {"input_ids": list(range(n))}


def _import_with_optional_stubs(module_name: str, *, needs_torch_stub: bool = False) -> Any:
    injected: list[str] = []
    if needs_torch_stub and "torch" not in sys.modules:
        try:
            importlib.import_module("torch")
        except ModuleNotFoundError:
            torch_stub = types.ModuleType("torch")
            torch_stub.Tensor = object  # type: ignore[attr-defined]
            sys.modules["torch"] = torch_stub
            injected.append("torch")
            st_stub = types.ModuleType("safetensors.torch")
            st_stub.load_file = None  # type: ignore[attr-defined]
            st_stub.save_file = None  # type: ignore[attr-defined]
            sys.modules["safetensors.torch"] = st_stub
            injected.append("safetensors.torch")
    try:
        return importlib.import_module(module_name)
    finally:
        for dep in injected:
            sys.modules.pop(dep, None)


def _build_conv(observations: list[str], *, think_chars: int = 300, code_turns: list[str] | None = None) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": "System prompt."},
        {"role": "user", "content": "Complete the workflow."},
    ]
    n_turns = len(observations) + 1
    for i in range(n_turns):
        code = code_turns[i] if (code_turns and i < len(code_turns)) else "print('ok')"
        msgs.append({"role": "assistant", "content": f"<think>{'a' * think_chars}</think>\n```python\n{code}\n```"})
        if i < len(observations):
            msgs.append({"role": "user", "content": f"Observation: {observations[i]}"})
    return msgs


def test_rft_mix_raised_caps_and_hard_auth_guards() -> None:
    rft = _import_with_optional_stubs("projects.appworld_ul.scripts.champion_recipe.build_rft_v38_mix")
    tok = _StubTokenizer()
    assert rft.MAX_TOTAL_TOKENS == 32768
    assert rft.DEFAULT_MAX_TURNS == 26

    # 22-turn clean trace (~25k tokens) must PASS under new 26-turn / 32768-tok limits
    long_msgs = _build_conv(["ok " + ("x" * 4000) for _ in range(21)], think_chars=300)
    ok, reasons, meta = rft.check_trace_hygiene(long_msgs, tok)
    assert ok is True, f"Expected 22-turn 25k-tok trace to pass, got {reasons}"
    assert meta["n_turns"] == 22

    # 401 Unauthorized must STILL be rejected even in recovery mode
    msgs_401 = _build_conv(["HTTP 401 Unauthorized", "ok"])
    ok_401, reasons_401, _ = rft.check_trace_hygiene(msgs_401, tok, allow_recovery=True)
    assert ok_401 is False and "http_401" in reasons_401

    # Hardcoded JWT and page_limit > 20 must STILL be rejected
    msgs_pl = _build_conv(["ok"], code_turns=["apis.x.list(page_limit=50)", "print(1)"])
    ok_pl, reasons_pl, _ = rft.check_trace_hygiene(msgs_pl, tok, allow_recovery=True)
    assert ok_pl is False and "page_limit_gt_20" in reasons_pl


def test_rft_mix_per_turn_recovery_audit_and_masking_metadata() -> None:
    rft = _import_with_optional_stubs("projects.appworld_ul.scripts.champion_recipe.build_rft_v38_mix")
    tok = _StubTokenizer()

    # Turn 0 hits 422 schema error -> Turn 1 inspects show_api_doc -> clean; Turn 2 hits KeyError -> Turn 3 recovers
    msgs = _build_conv(
        [
            "HTTP 422 Unprocessable Entity: ERR_EXTRA_PARAM",
            "API doc: allowed params ['limit']",
            "Traceback (most recent call last):\nKeyError: 'total'",
            "ok",
        ],
        code_turns=[
            "apis.x.list(bad=1)",
            "print(apis.api_docs.show_api_doc('x', 'list'))",
            "print(row['total'])",
            "print(row.get('amount'))",
            "apis.supervisor.complete_task(status='success')",
        ],
    )
    # Strict mode rejects 422 / >1 error
    ok_strict, reasons_strict, _ = rft.check_trace_hygiene(msgs, tok, allow_recovery=False)
    assert ok_strict is False

    # Recovery mode accepts and records exact per-turn audit & masked_assistant_turn_indices
    ok_rec, reasons_rec, meta = rft.check_trace_hygiene(msgs, tok, allow_recovery=True)
    assert ok_rec is True, f"Unexpected reject in recovery mode: {reasons_rec}"
    assert meta["turn_error_indices"] == [0, 2]
    assert meta["recovery_turn_indices"] == [1, 3]
    assert meta["masked_assistant_turn_indices"] == [0, 2]
    assert len(meta["per_turn_audit"]) == 5
    assert meta["per_turn_audit"][0]["status"] == "http_422_error"
    assert meta["per_turn_audit"][1]["status"] == "recovered"
    assert meta["per_turn_audit"][2]["status"] == "repl_error"
    assert meta["per_turn_audit"][3]["status"] == "recovered"

    # Consecutive unrecovered errors (turn 0 errors AND turn 1 errors) must be rejected even in recovery mode
    bad_msgs = _build_conv(
        [
            "Traceback (most recent call last):\nKeyError: 'a'",
            "Traceback (most recent call last):\nKeyError: 'b'",
            "ok",
        ]
    )
    ok_bad, reasons_bad, _ = rft.check_trace_hygiene(bad_msgs, tok, allow_recovery=True)
    assert ok_bad is False and "unrecovered_error_turn" in reasons_bad


def test_step_smpo_raised_bounds_and_prompt_budget_assertion() -> None:
    pairs_mod = _import_with_optional_stubs("projects.appworld_ul.scripts.champion_recipe.build_step_smpo_pairs")
    train_mod = _import_with_optional_stubs(
        "projects.appworld_ul.scripts.champion_recipe.train_step_smpo_v312", needs_torch_stub=True
    )

    assert pairs_mod.MAX_PREFIX_CHARS == 95_000
    assert pairs_mod.MAX_PROMPT_TOKENS == 28672
    assert pairs_mod.MAX_COMPLETION_TOKENS == 4096

    # Prompt budget guard passes within budget and raises when prompt exceeds max_prompt_length
    ok_prompt = [{"role": "system", "content": "sys"}, {"role": "user", "content": "a" * 1000}]
    pairs_mod.assert_prompt_within_token_budget(ok_prompt, max_prompt_tokens=28672, tokenizer=_StubTokenizer())

    huge_prompt = [{"role": "system", "content": "sys"}, {"role": "user", "content": "a" * 130_000}]
    with pytest.raises(ValueError, match="exceeds max_prompt_length"):
        pairs_mod.assert_prompt_within_token_budget(huge_prompt, max_prompt_tokens=28672, tokenizer=_StubTokenizer())

    cfg = yaml.safe_load(
        train_mod.build_step_smpo_yaml(
            local_rft_dir=Path("/tmp/rft"),
            local_pairs=Path("/tmp/pairs.jsonl"),
            local_out=Path("/tmp/out"),
        )
    )
    assert cfg["max_length"] == 32768
    assert cfg["max_prompt_length"] == 28672
    assert cfg["max_completion_length"] == 4096


def test_eval_scripts_4096_and_local_vllm_keep_think_warning(caplog: pytest.LogCaptureFixture) -> None:
    sweep_src = (REPO_ROOT / "projects/appworld_ul/scripts/run_modal_eval_sweep.sh").read_text(encoding="utf-8")
    judge_src = (REPO_ROOT / "projects/appworld_ul/scripts/eval_judge.sh").read_text(encoding="utf-8")
    assert 'POLICY_MAX_TOKENS="4096"' in sweep_src
    assert "--policy-max-tokens 4096" in judge_src

    warn_msg = run_eval.warn_if_local_vllm_omits_think_history(
        policy_provider="local_vllm", policy_keep_think_history=False
    )
    assert warn_msg is not None and "--policy-keep-think-history" in warn_msg

    assert run_eval.warn_if_local_vllm_omits_think_history(policy_provider="local_vllm", policy_keep_think_history=True) is None
    assert run_eval.warn_if_local_vllm_omits_think_history(policy_provider="openai", policy_keep_think_history=False) is None


def test_providers_yaml_baseten_live_models() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "projects/appworld_ul/configs/providers.yaml").read_text(encoding="utf-8"))
    baseten = cfg["providers"]["baseten"]
    avail = set(baseten["available_models"])
    for role, model_id in baseten["models"].items():
        assert model_id in avail, f"baseten.models.{role}={model_id!r} not in available_models"
        assert "V3.1" not in model_id and "Qwen3-32B" not in model_id
    v4_pro_pricing = baseten["pricing_usd_per_1m"]["deepseek-ai/DeepSeek-V4-Pro-0813"]
    assert "cached_input" in v4_pro_pricing and float(v4_pro_pricing["cached_input"]) > 0.0
