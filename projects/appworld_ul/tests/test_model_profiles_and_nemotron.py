"""Unit tests for multi-model profiles, Nemotron 3.5 Lightning configs/template/parsing, and gated-decay GRPO rescoring."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

import jinja2
import pytest
import yaml

from projects.appworld_ul.llm.client import ChatResult
from projects.appworld_ul.scaffold.runner import OpenAICompatiblePolicyBackend
from projects.appworld_ul.scripts import modal_cpu_eval as mce
from projects.appworld_ul.scripts import modal_train_and_eval as mte
from projects.appworld_ul.scripts import model_profiles as mp
from projects.appworld_ul.scripts import rescore_gated, run_eval
from projects.appworld_ul.tests.test_sft_modal_pipeline import (
    _HF_TRAINING_ARGS_FIELDS,
    _TRL_MODEL_CONFIG_FIELDS,
    _TRL_SFT_CONFIG_FIELDS,
    _halo_config_fields,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIGS_DIR = _REPO_ROOT / "projects" / "appworld_ul" / "configs"
_SCRIPTS_DIR = _REPO_ROOT / "projects" / "appworld_ul" / "scripts"


def test_model_profiles_resolution_and_shell_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(mp.list_model_profiles()) >= {"ministral3_14b", "nemotron_3_5_lightning"}

    monkeypatch.delenv("APPWORLD_MODEL_PROFILE", raising=False)
    assert mp.resolve_profile_name() == "ministral3_14b"
    default_prof = mp.load_model_profile()
    assert default_prof["modal_app_name"] == "halo-appworld-ul-ministral3-14b"
    assert default_prof["is_mistral"] is True
    assert mp.resolve_vllm_chat_template_path(default_prof) is None

    monkeypatch.setenv("APPWORLD_MODEL_PROFILE", "nemotron_3_5_lightning")
    assert mp.resolve_profile_name() == "nemotron_3_5_lightning"
    nemo = mp.load_model_profile()
    assert nemo["model_id"] == "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
    assert nemo["modal_app_name"] == "halo-appworld-ul-nemotron-lightning"
    assert nemo["vllm_gpu"] == "B200"
    assert nemo["is_mistral"] is False
    assert nemo["supports_vllm_lora"] is False
    assert mp.resolve_vllm_chat_template_path(nemo) == "/templates/nemotron-3.5-preserve-thinking.jinja"

    dev_env = mp.build_profile_shell_env(nemo, mode="dev")
    assert dev_env["PROFILE_VLLM_CONFIG_FORMAT"] == "auto"
    assert dev_env["PROFILE_VLLM_TOKENIZER_MODE"] == "auto"
    assert dev_env["PROFILE_VLLM_REASONING_PARSER"] == "nemotron_v3"
    assert dev_env["PROFILE_VLLM_TOOL_CALL_PARSER"] == ""
    assert dev_env["PROFILE_VLLM_CHAT_TEMPLATE"] == "/templates/nemotron-3.5-preserve-thinking.jinja"
    assert dev_env["PROFILE_VLLM_EXTRA_ARGS"] == "--mamba-ssm-cache-dtype float32"

    gen_env = mp.build_profile_shell_env(nemo, mode="general")
    assert gen_env["PROFILE_VLLM_TOOL_CALL_PARSER"] == "qwen3_coder"
    assert gen_env["PROFILE_VLLM_REASONING_PARSER"] == "nemotron_v3"

    with pytest.raises(ValueError, match="Unknown model profile"):
        mp.resolve_profile_name("nonexistent_model")


def test_nemotron_and_compiled_gated_configs_schema_and_invariants() -> None:
    dc_fields = _halo_config_fields()
    sft_allowed = (
        dc_fields["SFTScriptArguments"]
        | dc_fields["ModelArguments"]
        | dc_fields["ParallelismArguments"]
        | _HF_TRAINING_ARGS_FIELDS
        | _TRL_MODEL_CONFIG_FIELDS
        | _TRL_SFT_CONFIG_FIELDS
    )
    grpo_allowed = (
        dc_fields["OfflineGRPOScriptArguments"]
        | dc_fields["OfflineGRPOConfig"]
        | dc_fields["ModelArguments"]
        | dc_fields["ParallelismArguments"]
        | _HF_TRAINING_ARGS_FIELDS
        | _TRL_MODEL_CONFIG_FIELDS
        | {"use_liger_kernel"}
    )

    sft_cfg = yaml.safe_load((_CONFIGS_DIR / "sft_nemotron_3_5_lightning_v3_1.yaml").read_text(encoding="utf-8"))
    assert not (set(sft_cfg) - sft_allowed), f"Undeclared SFT keys: {sorted(set(sft_cfg) - sft_allowed)}"
    assert sft_cfg["expert_parallel_size"] == 1
    assert sft_cfg["use_grouped_gemm"] is True
    assert sft_cfg["moe_balancing"] == "bias_update"
    assert sft_cfg["pad_token"] == "<unk>"
    assert sft_cfg["assistant_message_template"] == "<|im_start|>assistant\n"
    assert sft_cfg["force_chat_template"] is True
    assert (_REPO_ROOT / sft_cfg["chat_template"]).is_file()
    assert sft_cfg["use_peft"] is True
    assert sft_cfg["use_rslora"] is True
    assert sft_cfg["merge_expert_lora_on_save"] is True
    assert {"up_proj", "down_proj", "in_proj", "out_proj", "q_proj"} <= set(sft_cfg["lora_target_modules"])
    assert "conv1d" not in set(sft_cfg["lora_target_modules"])
    assert sft_cfg["gradient_checkpointing_kwargs"] == {"use_reentrant": True}

    grpo_nemo = yaml.safe_load(
        (_CONFIGS_DIR / "grpo_nemotron_3_5_lightning_compiled_gated.yaml").read_text(encoding="utf-8")
    )
    assert not (set(grpo_nemo) - grpo_allowed), f"Undeclared GRPO keys: {sorted(set(grpo_nemo) - grpo_allowed)}"
    assert grpo_nemo["moe_balancing"] == "none"
    assert grpo_nemo["pad_token"] == "<unk>"
    assert grpo_nemo["assistant_message_template"] == "<|im_start|>assistant\n"
    assert grpo_nemo["loss_type"] == "dapo"
    assert grpo_nemo["advantage_method"] == "z_norm"
    assert grpo_nemo["policy_gradient_formulation"] == "prob_weighted"
    assert grpo_nemo["kl_beta"] == pytest.approx(0.04)
    assert grpo_nemo["use_chunked_grpo_logprobs"] is True
    # Attention + Mamba projections only so merge_peft_adapters.py succeeds cleanly and KL uses adapter-disabled ref.
    assert set(grpo_nemo["lora_target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"}
    assert grpo_nemo["gradient_checkpointing_kwargs"] == {"use_reentrant": True}

    grpo_min = yaml.safe_load((_CONFIGS_DIR / "grpo_v3_1_compiled_gated.yaml").read_text(encoding="utf-8"))
    assert not (set(grpo_min) - grpo_allowed), f"Undeclared Ministral GRPO keys: {sorted(set(grpo_min) - grpo_allowed)}"
    assert grpo_min["kl_beta"] == pytest.approx(0.04)
    assert grpo_min["loss_type"] == "dapo"
    assert grpo_min["advantage_method"] == "z_norm"


def test_nemotron_preserve_thinking_jinja_template() -> None:
    tmpl_path = _CONFIGS_DIR / "templates" / "nemotron-3.5-preserve-thinking.jinja"
    env = jinja2.Environment(autoescape=False)
    env.filters["tojson"] = json.dumps
    template = env.from_string(tmpl_path.read_text(encoding="utf-8"))

    messages = [
        {"role": "system", "content": "You are a code agent."},
        {"role": "user", "content": "Solve task A."},
        {"role": "assistant", "content": "<think>\nFirst step reasoning\n</think>\n```python\nprint(1)\n```"},
        {"role": "user", "content": "Output: 1"},
        {"role": "assistant", "content": "<think>\nSecond step reasoning\n</think>\n```python\nprint(2)\n```"},
    ]
    rendered_preserve = template.render(messages=messages, add_generation_prompt=False)
    assert "<think>\nFirst step reasoning\n</think>" in rendered_preserve
    assert "<think>\nSecond step reasoning\n</think>" in rendered_preserve
    assert rendered_preserve.count("<|im_start|>assistant\n") == 2

    # Explicit truncate_history_thinking=True still drops historical thinking before the last user message.
    rendered_trunc = template.render(messages=messages, add_generation_prompt=False, truncate_history_thinking=True)
    assert "First step reasoning" not in rendered_trunc
    assert "Second step reasoning" in rendered_trunc

    # Plain non-thinking assistant messages get <think></think> prefix; generation prompt opens <think>\n.
    plain_msgs = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "Next"},
    ]
    rendered_plain = template.render(messages=plain_msgs, add_generation_prompt=True)
    assert "<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n" in rendered_plain
    assert rendered_plain.endswith("<|im_start|>assistant\n<think>\n")


def test_build_vllm_serve_command_with_template_and_extra_args() -> None:
    cmd = mte.build_vllm_serve_command(
        model_path="/mnt/halo/hf/nemotron-3.5-lightning-30b-a3b-bf16",
        config_format="auto",
        tokenizer_mode="auto",
        max_model_len=131072,
        served_model_name="base",
        chat_template="/templates/nemotron-3.5-preserve-thinking.jinja",
        reasoning_parser="nemotron_v3",
        tool_call_parser="qwen3_coder",
        extra_args=("--mamba-ssm-cache-dtype", "float32"),
    )
    assert "--config-format" in cmd and cmd[cmd.index("--config-format") + 1] == "auto"
    assert "--tokenizer-mode" in cmd and cmd[cmd.index("--tokenizer-mode") + 1] == "auto"
    assert "--chat-template" in cmd and cmd[cmd.index("--chat-template") + 1] == "/templates/nemotron-3.5-preserve-thinking.jinja"
    assert "--reasoning-parser" in cmd and cmd[cmd.index("--reasoning-parser") + 1] == "nemotron_v3"
    assert "--enable-auto-tool-choice" in cmd
    assert "--tool-call-parser" in cmd and cmd[cmd.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert cmd[-2:] == ["--mamba-ssm-cache-dtype", "float32"]


def test_client_strips_im_end_and_runner_reassembles_nemotron_reasoning(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. ChatClient strips trailing <|im_end|> when skip_special_tokens=False on stop, preserves on length.
    responses = [
        {
            "choices": [{"message": {"content": "```python\nx = 1\n```<|im_end|>", "reasoning_content": "plan"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
        {
            "choices": [{"message": {"content": "", "reasoning_content": "cut off reasoning"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4096},
        },
    ]

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return json.dumps(self._payload).encode("utf-8")

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        return _FakeResp(responses.pop(0))

    monkeypatch.setattr("projects.appworld_ul.llm.client.urllib.request.urlopen", _fake_urlopen)
    backend = OpenAICompatiblePolicyBackend(
        base_url="http://127.0.0.1:8000/v1", model="base", keep_think_history=True
    )
    backend._client.request_extra = {"skip_special_tokens": False}
    assert backend._client.enable_thinking is None

    turn1 = backend.generate([{"role": "user", "content": "hi"}])
    assert turn1 == "<think>\nplan\n</think>\n```python\nx = 1\n```"
    assert "<|im_end|>" not in turn1

    turn2 = backend.generate([{"role": "user", "content": "hi"}])
    assert turn2 == "<think>\ncut off reasoning"

    # 2. When enable_thinking is explicitly False, runner does not re-wrap reasoning_content.
    class _StubClient:
        enable_thinking = False

        def complete(self, *args: Any, **kwargs: Any) -> ChatResult:
            return ChatResult(content="plain answer", reasoning_content="hidden", finish_reason="stop")

    disabled_backend = OpenAICompatiblePolicyBackend(
        base_url="http://127.0.0.1:8000/v1", model="base", enable_thinking=False, keep_think_history=True
    )
    disabled_backend._client = _StubClient()  # type: ignore[assignment]
    assert disabled_backend.generate([{"role": "user", "content": "hi"}]) == "plain answer"


def test_merge_skips_mistral_copy_for_non_mistral_and_sft_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nemo_base = tmp_path / "nemo_base"
    nemo_base.mkdir()
    (nemo_base / "config.json").write_text(json.dumps({"model_type": "nemotron_h"}), encoding="utf-8")
    (nemo_base / "chat_template.jinja").write_text("base-default-template", encoding="utf-8")

    adapter_dir = tmp_path / "grpo_adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(nemo_base)}),
        encoding="utf-8",
    )
    merged_out = tmp_path / "merged_nemo"

    def _fake_merge(cmd: list[str], check: bool = True) -> None:
        merged_out.mkdir(parents=True, exist_ok=True)
        (merged_out / "chat_template.jinja").write_text("custom-preserve-template", encoding="utf-8")

    monkeypatch.setattr(mte.os, "chdir", lambda _: None)
    monkeypatch.setattr(mte, "log_halo_origin", lambda: None)
    monkeypatch.setattr(mte.subprocess, "run", _fake_merge)

    res = mte._merge_adapter_and_preserve_mistral_files(adapter_dir=str(adapter_dir), output_dir=str(merged_out))
    assert res["copied_mistral_files"] == []
    assert (merged_out / "chat_template.jinja").read_text(encoding="utf-8") == "custom-preserve-template"

    overrides = mte.resolve_sft_overrides(max_steps=10, save_strategy="steps", save_steps=10, test_size=0.0)
    assert overrides == {
        "max_steps": 10,
        "save_strategy": "steps",
        "save_steps": 10,
        "eval_steps": 10,
        "test_size": 0.0,
        "eval_strategy": "no",
    }


def test_rescore_gated_decay_formula_and_stratified_filtering() -> None:
    clean_turn = {"role": "assistant", "content": "<think>\nok\n</think>\n```python\nx = 1\n```"}
    bad_hygiene_turn = {"role": "assistant", "content": "<think>\nunclosed"}

    # Strict zero on failure or error.
    assert rescore_gated.score_gated_decay({"full_pass": False, "messages": [clean_turn]}) == 0.0
    assert rescore_gated.score_gated_decay({"full_pass": True, "error": "timeout", "messages": [clean_turn]}) == 0.0

    # Clean pass within 14 turns, 0 irrelevant asks -> 1.0.
    assert rescore_gated.score_gated_decay({"full_pass": True, "messages": [clean_turn] * 14}) == 1.0

    # Penalties: 2 irrelevant asks (-0.20), 17 assistant turns (-0.06), hygiene fail (-0.10) -> 0.64.
    penalized = {
        "full_pass": True,
        "grade": {"episode_score": {"num_irrelevant_asks": 2}},
        "messages": [clean_turn] * 16 + [bad_hygiene_turn],
    }
    assert rescore_gated.score_gated_decay(penalized) == pytest.approx(0.64)

    # Pass floor clamped at 0.50.
    heavy_penalty = {
        "full_pass": True,
        "grade": {"episode_score": {"num_irrelevant_asks": 10}},
        "messages": [clean_turn] * 25,
    }
    assert rescore_gated.score_gated_decay(heavy_penalty) == pytest.approx(0.50)

    # Filtering: drops infeasible & zero-variance, keeps 8/8 with turn variance, caps compositional deterministically.
    tasks = [
        {"task_id": "inf_1", "category": "infeasible"},
        {"task_id": "norm_degen", "category": "normal"},
        {"task_id": "norm_allpass_var", "category": "normal"},
        {"task_id": "comp_1", "category": "compositional"},
        {"task_id": "comp_2", "category": "compositional"},
        {"task_id": "comp_3", "category": "compositional"},
    ]
    rollouts = [
        {"task_id": "inf_1", "full_pass": True, "messages": [clean_turn]},
        {"task_id": "inf_1", "full_pass": False, "messages": [clean_turn]},
        {"task_id": "norm_degen", "full_pass": True, "messages": [clean_turn]},
        {"task_id": "norm_degen", "full_pass": True, "messages": [clean_turn]},
        {"task_id": "norm_allpass_var", "full_pass": True, "messages": [clean_turn] * 10},
        {"task_id": "norm_allpass_var", "full_pass": True, "messages": [clean_turn] * 18},
        {"task_id": "comp_1", "full_pass": True, "messages": [clean_turn]},
        {"task_id": "comp_1", "full_pass": False, "messages": [clean_turn]},
        {"task_id": "comp_2", "full_pass": True, "messages": [clean_turn]},
        {"task_id": "comp_2", "full_pass": False, "messages": [clean_turn]},
        {"task_id": "comp_3", "full_pass": True, "messages": [clean_turn]},
        {"task_id": "comp_3", "full_pass": True, "messages": [clean_turn] * 18},
    ]
    kept_tasks, kept_rollouts, summary = rescore_gated.rescore_and_filter(
        rollouts, tasks, compositional_cap=2, seed=42
    )
    kept_ids = {t["task_id"] for t in kept_tasks}
    assert "inf_1" not in kept_ids
    assert "norm_degen" not in kept_ids
    assert "norm_allpass_var" in kept_ids
    assert sum(1 for t in kept_tasks if t["category"] == "compositional") == 2
    assert summary["kept_tasks"] == 3
    assert len(kept_rollouts) == 6
    assert summary["dropped_tasks"] == {"compositional_cap": 1, "degenerate": 1, "excluded:infeasible": 1}


def test_run_modal_eval_sweep_nemotron_profile_exports(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    env_dump = tmp_path / "env_dump.txt"
    fake_uvx = fake_bin / "uvx"
    fake_uvx.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == *deploy* ]]; then\n'
        f'  printf "APP=%s\\nGPU=%s\\nFMT=%s\\nTOK=%s\\nRP=%s\\nTP=%s\\nTMPL=%s\\nEXTRA=%s\\n" '
        '"${APPWORLD_MODAL_APP_NAME:-}" "${APPWORLD_VLLM_GPU:-}" "${APPWORLD_VLLM_CONFIG_FORMAT:-}" '
        '"${APPWORLD_VLLM_TOKENIZER_MODE:-}" "${APPWORLD_VLLM_REASONING_PARSER:-}" '
        f'"${{APPWORLD_VLLM_TOOL_CALL_PARSER:-}}" "${{APPWORLD_VLLM_CHAT_TEMPLATE:-}}" "${{APPWORLD_VLLM_EXTRA_ARGS:-}}" > {env_dump}\n'
        "  exit 17\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_uvx.chmod(fake_uvx.stat().st_mode | stat.S_IEXEC)

    env = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(tmp_path),
        "MODAL_TOKEN_ID": "test_id",
        "MODAL_TOKEN_SECRET": "test_secret",
    }
    proc = subprocess.run(
        [
            "bash",
            str(_SCRIPTS_DIR / "run_modal_eval_sweep.sh"),
            "--profile",
            "nemotron_3_5_lightning",
            "--mode",
            "general",
            "--models",
            "base",
            "--output-root",
            str(tmp_path / "out_gen"),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 17, proc.stderr
    assert env_dump.read_text(encoding="utf-8") == (
        "APP=halo-appworld-ul-nemotron-lightning\n"
        "GPU=B200\n"
        "FMT=auto\n"
        "TOK=auto\n"
        "RP=nemotron_v3\n"
        "TP=qwen3_coder\n"
        "TMPL=/templates/nemotron-3.5-preserve-thinking.jinja\n"
        "EXTRA=--mamba-ssm-cache-dtype float32\n"
    )


def test_policy_thinking_budget_reaches_vllm_payload_and_eval_command() -> None:
    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": "```python\nprint(1)\n```"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
            ).encode()

    sent: list[dict[str, Any]] = []

    def _capture(req: urllib.request.Request, timeout: float = 30.0) -> _FakeResp:
        del timeout
        sent.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    capped = OpenAICompatiblePolicyBackend(base_url="http://127.0.0.1:9/v1", model="base", thinking_token_budget=2500)
    uncapped = OpenAICompatiblePolicyBackend(base_url="http://127.0.0.1:9/v1", model="base")
    with patch("urllib.request.urlopen", side_effect=_capture):
        capped.generate([{"role": "user", "content": "hi"}])
        uncapped.generate([{"role": "user", "content": "hi"}])
    assert sent[0]["thinking_token_budget"] == 2500
    assert "thinking_token_budget" not in sent[1]

    assert run_eval.parse_args(["--policy-thinking-budget", "2500"]).policy_thinking_budget == 2500
    assert run_eval.parse_args([]).policy_thinking_budget is None

    common = {"base_url": "http://x/v1", "model": "base", "overlay_jsonl": "o.jsonl", "remote_output_dir": "/out"}
    with_budget = mce.build_eval_command(**common, policy_thinking_budget=2500)
    assert with_budget[with_budget.index("--policy-thinking-budget") + 1] == "2500"
    assert "--policy-thinking-budget" not in mce.build_eval_command(**common)
