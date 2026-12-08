"""Unit tests for Ministral-3 Halo SFT/GRPO YAML configs, Modal pipeline helpers, and --policy-base-url eval wiring."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import pickle
import py_compile
import re
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from projects.appworld_ul.eval.evaluator import evaluate_suite
from projects.appworld_ul.llm.client import ChatClient, ChatResult
from projects.appworld_ul.scaffold import protocol
from projects.appworld_ul.scaffold.repl import (
    CompletionRecord,
    EnvironmentEvalResult,
    EpisodeTrace,
    ExecutionResult,
)
from projects.appworld_ul.scaffold.runner import OpenAICompatiblePolicyBackend, run_episode
from projects.appworld_ul.scripts import modal_train_and_eval as mte
from projects.appworld_ul.scripts import run_eval
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIGS_DIR = _REPO_ROOT / "projects" / "appworld_ul" / "configs"
_HALO_CONFIGS_DIR = _REPO_ROOT / "halo" / "configs"

# Standard upstream HuggingFace TrainingArguments + TRL ModelConfig / SFTConfig / GRPOConfig fields
# that Halo scripts compose with Halo's own dataclasses under halo/configs/.
_HF_TRAINING_ARGS_FIELDS: frozenset[str] = frozenset(
    {
        "output_dir",
        "bf16",
        "fp16",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "weight_decay",
        "adam_beta2",
        "max_grad_norm",
        "num_train_epochs",
        "max_steps",
        "lr_scheduler_type",
        "lr_scheduler_kwargs",
        "warmup_steps",
        "logging_steps",
        "logging_first_step",
        "logging_nan_inf_filter",
        "eval_strategy",
        "eval_steps",
        "save_strategy",
        "save_steps",
        "save_total_limit",
        "save_only_model",
        "report_to",
        "seed",
        "data_seed",
        "gradient_checkpointing",
        "gradient_checkpointing_kwargs",
        "dataloader_num_workers",
        "dataloader_drop_last",
        "dataloader_pin_memory",
        "remove_unused_columns",
        "optim",
        "resume_from_checkpoint",
        "run_name",
        "push_to_hub",
        "hub_model_id",
        "accelerator_config",
    }
)

_TRL_MODEL_CONFIG_FIELDS: frozenset[str] = frozenset(
    {
        "model_name_or_path",
        "model_revision",
        "dtype",
        "attn_implementation",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "lora_target_modules",
        "lora_modules_to_save",
        "lora_task_type",
        "use_rslora",
        "use_dora",
        "load_in_4bit",
        "load_in_8bit",
    }
)

_TRL_SFT_CONFIG_FIELDS: frozenset[str] = frozenset(
    {
        "max_length",
        "packing",
        "packing_strategy",
        "eval_packing",
        "padding_free",
        "pad_to_multiple_of",
        "use_liger_kernel",
        "loss_type",
    }
)

_TRL_GRPO_CONFIG_FIELDS: frozenset[str] = frozenset(
    {
        "num_generations",
        "num_generations_eval",
        "max_completion_length",
        "beta",
        "use_bias_correction_kl",
        "temperature",
        "num_iterations",
        "epsilon",
        "epsilon_high",
        "loss_type",
        "scale_rewards",
        "mask_truncated_completions",
        "use_vllm",
        "vllm_mode",
        "use_liger_kernel",
        "log_completions",
        "num_completions_to_print",
    }
)


def _extract_dataclass_fields_from_ast(py_files: list[Path]) -> dict[str, set[str]]:
    """Parse ``halo/configs/*.py`` via AST and collect declared init fields per dataclass (with inheritance)."""
    direct_fields: dict[str, set[str]] = {}
    bases_map: dict[str, list[str]] = {}

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            cls_fields: set[str] = set()
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    # Skip ClassVar and init=False fields.
                    ann_src = ast.unparse(stmt.annotation)
                    if "ClassVar" in ann_src:
                        continue
                    if isinstance(stmt.value, ast.Call):
                        init_false = any(
                            kw.arg == "init" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                            for kw in stmt.value.keywords
                        )
                        if init_false:
                            continue
                    cls_fields.add(stmt.target.id)
            direct_fields[node.name] = cls_fields
            bases_map[node.name] = [b.id for b in node.bases if isinstance(b, ast.Name)]

    resolved: dict[str, set[str]] = {}

    def _resolve(name: str, seen: set[str]) -> set[str]:
        if name in resolved:
            return resolved[name]
        if name in seen:
            return set()
        seen.add(name)
        acc = set(direct_fields.get(name, set()))
        for base in bases_map.get(name, []):
            acc |= _resolve(base, seen)
        resolved[name] = acc
        return acc

    for cls_name in direct_fields:
        _resolve(cls_name, set())
    return resolved


def _halo_config_fields() -> dict[str, set[str]]:
    return _extract_dataclass_fields_from_ast(sorted(_HALO_CONFIGS_DIR.glob("*.py")))


def test_sft_ministral3_14b_rslora_config_schema_and_invariants() -> None:
    cfg_path = _CONFIGS_DIR / "sft_ministral3_14b_rslora.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)

    dc_fields = _halo_config_fields()
    allowed = (
        dc_fields["SFTScriptArguments"]
        | dc_fields["ModelArguments"]
        | dc_fields["ParallelismArguments"]
        | _HF_TRAINING_ARGS_FIELDS
        | _TRL_MODEL_CONFIG_FIELDS
        | _TRL_SFT_CONFIG_FIELDS
    )
    unknown = set(cfg) - allowed
    assert not unknown, f"Undeclared SFT YAML keys: {sorted(unknown)}"

    assert cfg["model_name_or_path"] == "mistralai/Ministral-3-14B-Instruct-2512-BF16"
    assert cfg["bf16"] is True
    assert cfg["use_liger_kernel"] is False
    assert cfg["conversation_field"] == "messages"
    assert cfg["train_on_completions_only"] is True
    assert cfg["train_on_last_assistant_only"] is False
    assert cfg["assistant_message_template"] == "[/INST]"
    assert cfg["use_peft"] is True
    assert cfg["use_rslora"] is True
    assert cfg["lora_r"] == 32
    assert cfg["lora_alpha"] == 32
    assert cfg["lora_dropout"] == pytest.approx(0.05)

    # Regex MUST be a bare string (never a list) and match ONLY language_model layers.
    pattern = cfg["lora_target_modules"]
    assert isinstance(pattern, str)
    assert re.fullmatch(pattern, "model.language_model.layers.0.self_attn.q_proj")
    assert re.fullmatch(pattern, "model.language_model.layers.39.mlp.down_proj")
    assert not re.fullmatch(pattern, "model.vision_tower.transformer.layers.0.attention.q_proj")
    assert not re.fullmatch(pattern, "model.multi_modal_projector.linear_1")
    assert not re.fullmatch(pattern, "model.language_model.embed_tokens")
    assert not re.fullmatch(pattern, "lm_head")

    assert cfg["learning_rate"] == pytest.approx(5.0e-5)
    assert cfg["lr_scheduler_type"] == "cosine_with_min_lr"
    assert cfg["lr_scheduler_kwargs"] == {"min_lr_rate": 0.1}
    assert cfg["warmup_steps"] == pytest.approx(0.05)
    assert cfg["weight_decay"] == pytest.approx(0.01)
    assert cfg["adam_beta2"] == pytest.approx(0.95)
    assert cfg["max_grad_norm"] == pytest.approx(1.0)
    # Training's length is the one the mix filters to, so no training row is truncated.
    mix_cfg = yaml.safe_load((_CONFIGS_DIR / "sft_runs.yaml").read_text(encoding="utf-8"))
    assert cfg["max_length"] == mix_cfg["length_limit"]["max_tokens"]
    assert cfg["packing"] is False
    assert cfg["eval_packing"] is False
    assert cfg["gradient_checkpointing"] is True
    assert cfg["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert cfg["per_device_train_batch_size"] == 1
    assert cfg["gradient_accumulation_steps"] == 2
    assert cfg["num_train_epochs"] == pytest.approx(2.0)
    assert cfg["eval_strategy"] == cfg["save_strategy"] == "epoch"
    assert cfg["save_total_limit"] == 2
    assert cfg["save_only_model"] is True
    assert cfg["report_to"] == "none"


def test_grpo_ministral3_14b_env_config_schema_and_invariants() -> None:
    cfg_path = _CONFIGS_DIR / "grpo_ministral3_14b_env.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)

    dc_fields = _halo_config_fields()
    allowed = (
        dc_fields["EnvironmentalGRPOScriptArguments"]
        | dc_fields["EnvironmentConfig"]
        | dc_fields["AsyncRolloutConfig"]
        | dc_fields["ModelArguments"]
        | dc_fields["ParallelismArguments"]
        | _HF_TRAINING_ARGS_FIELDS
        | _TRL_MODEL_CONFIG_FIELDS
        | _TRL_GRPO_CONFIG_FIELDS
    )
    unknown = set(cfg) - allowed
    assert not unknown, f"Undeclared Environmental GRPO YAML keys: {sorted(unknown)}"

    assert cfg["bf16"] is True
    assert cfg["use_liger_kernel"] is False
    assert cfg["environment_type"] == "appworld_ul_synthetic"
    assert cfg["max_turns"] == 30
    assert cfg["rollout_adapter_sync"] is False  # dense mistral3 refuses adapter sync
    assert cfg["loss_type"] == "dapo"
    assert cfg["epsilon"] == pytest.approx(0.20)
    assert cfg["epsilon_high"] == pytest.approx(0.28)
    assert cfg["beta"] == pytest.approx(0.01)
    # TRL refuses a global batch (3 trainer GPUs) that does not divide by num_generations.
    trainer_gpus = 3
    for per_device in (
        cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"],
        cfg["per_device_eval_batch_size"],
    ):
        assert per_device * trainer_gpus % cfg["num_generations"] == 0
    # Trainer and server start from one full checkpoint: a LoRA adapter folder can be neither.
    assert "/runs/" not in cfg["model_name_or_path"] and "checkpoint-" not in cfg["model_name_or_path"]
    assert set(cfg["environment_kwargs"]["reward_tiers"]) == {"full_pass", "goal_only", "per_irrelevant_ask"}
    assert cfg["balance_token_mass"] is True
    assert cfg["use_chunked_grpo_logprobs"] is True
    assert cfg["learning_rate"] == pytest.approx(1.5e-6)
    assert cfg["adam_beta2"] == pytest.approx(0.95)
    assert cfg["lora_r"] == 32
    assert cfg["lora_alpha"] == 32
    assert isinstance(cfg["lora_target_modules"], str)
    assert "max_model_len" not in cfg  # vLLM server CLI flag, never a Halo YAML key


def test_grpo_ministral3_14b_offline_config_schema_and_invariants() -> None:
    cfg_path = _CONFIGS_DIR / "grpo_ministral3_14b_offline.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)

    dc_fields = _halo_config_fields()
    allowed = (
        dc_fields["OfflineGRPOScriptArguments"]
        | dc_fields["OfflineGRPOConfig"]
        | dc_fields["ModelArguments"]
        | dc_fields["ParallelismArguments"]
        | _HF_TRAINING_ARGS_FIELDS
        | _TRL_MODEL_CONFIG_FIELDS
        | {"use_liger_kernel"}
    )
    unknown = set(cfg) - allowed
    assert not unknown, f"Undeclared Offline GRPO YAML keys: {sorted(unknown)}"

    assert cfg["bf16"] is True
    assert cfg["use_liger_kernel"] is False
    # Only the agent's turns take loss; the observations and the simulated user's replies stay context.
    assert cfg["assistant_message_template"] == "[/INST]"
    assert cfg["model_name_or_path"].endswith("-merged") and cfg["use_peft"] is True
    assert cfg["loss_type"] == "dapo"
    assert cfg["use_chunked_grpo_logprobs"] is True
    assert cfg["adam_beta2"] == pytest.approx(0.95)
    assert cfg["lora_r"] == 32
    assert cfg["lora_alpha"] == 32
    assert cfg["max_prompt_length"] > 0
    assert cfg["max_completion_length"] > 0
    assert "max_length" not in cfg  # OfflineGRPOConfig.max_length is init=False


def test_run_eval_policy_base_url_sequential_and_parallel_propagation(tmp_path: Path) -> None:
    modal_url = "https://example-ws--halo-appworld-ul-ministral3-14b-serve-vllm-eval.modal.run/v1"
    args = run_eval.parse_args(
        [
            "--policy-provider",
            "local_vllm",
            "--policy-base-url",
            modal_url,
            "--policy-model",
            "ckpt48",
            "--max-workers",
            "30",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert args.policy_base_url == modal_url
    assert args.policy_model == "ckpt48"
    assert args.max_workers == 30

    policy_cfg, user_cfg, budget = run_eval._resolve_live_endpoints(args)
    assert policy_cfg is not None
    assert policy_cfg.provider == "local_vllm"
    assert policy_cfg.base_url == modal_url
    assert policy_cfg.model == "ckpt48"
    assert policy_cfg.keyless is True
    assert user_cfg is None
    assert budget is None

    # Sequential client construction should require no API key and hit the Modal URL.
    client = run_eval._build_policy_client(args, policy_cfg, budget)
    assert client.base_url == modal_url
    assert client.model == "ckpt48"
    assert client.api_key == "EMPTY"

    # Also works when --policy-base-url is supplied without repeating --policy-provider.
    args_url_only = run_eval.parse_args(["--policy-base-url", modal_url, "--policy-model", "ckpt24"])
    p_cfg_only, _, _ = run_eval._resolve_live_endpoints(args_url_only)
    assert p_cfg_only is not None
    assert p_cfg_only.provider == "local_vllm"
    assert p_cfg_only.base_url == modal_url
    assert p_cfg_only.keyless is True

    # ProcessPoolExecutor worker payloads must propagate policy_base_url & pickle cleanly.
    spec = PerturbedTaskSpec(
        task_id="t1",
        base_task_id="t1",
        split="dev",
        category="underspecified_clear",
        sub_categories=(),
        scenario_id="s1",
        original_instruction="orig",
        perturbed_instruction="pert",
        knowledge_set=(),
        confirmation_rules=(),
    )
    payloads = run_eval._build_worker_payloads(
        args,
        [spec],
        compiled_tasks=[],
        data_root=tmp_path,
        policy_cfg=policy_cfg,
        user_cfg=user_cfg,
        budget=budget,
        run_tag="testtag1",
    )
    assert len(payloads) == 1
    p = payloads[0]
    assert p.policy_provider == "local_vllm"
    assert p.policy_base_url == modal_url
    assert p.policy_model == "ckpt48"
    assert p.policy_keyless is True
    roundtripped = pickle.loads(pickle.dumps(p))
    assert roundtripped.policy_base_url == modal_url
    assert roundtripped.policy_model == "ckpt48"


def test_modal_train_and_eval_compiles_and_length_bump_logic(tmp_path: Path) -> None:
    script_path = _REPO_ROOT / "projects" / "appworld_ul" / "scripts" / "modal_train_and_eval.py"
    py_compile.compile(str(script_path), doraise=True)

    pct = mte.compute_length_percentiles([1000, 2000, 4000, 8000, 20000])
    assert pct == {"count": 5, "p50": 4000, "p90": 20000, "p99": 20000, "max": 20000}

    assert mte.decide_max_length(16384, 15000) == 16384
    assert mte.decide_max_length(16384, 16384) == 16384
    assert mte.decide_max_length(16384, 18500) == 24576
    assert mte.decide_max_length(16384, 30000, bump_target=32768, hard_cap=24576) == 24576

    # Inspect JSONL lengths with a mock tokenizer.
    class _FakeTokenizer:
        def apply_chat_template(self, messages: list[dict[str, Any]], **_: Any) -> list[int]:
            return list(range(sum(len(str(m.get("content", ""))) for m in messages)))

    jsonl_path = tmp_path / "train.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "a" * 100}, {"role": "assistant", "content": "b" * 200}]},
        {"messages": [{"role": "user", "content": "c" * 500}, {"role": "assistant", "content": "d" * 1000}]},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rep_tok = mte.inspect_jsonl_lengths(jsonl_path, tokenizer=_FakeTokenizer())
    assert rep_tok["rows"] == 2
    assert rep_tok["tokenized"] is True
    assert rep_tok["token_lengths"]["p50"] == 300
    assert rep_tok["token_lengths"]["max"] == 1500

    rep_fallback = mte.inspect_jsonl_lengths(jsonl_path, tokenizer=None)
    assert rep_fallback["tokenized"] is False
    assert rep_fallback["char_lengths"]["max"] == 1500


def test_modal_runtime_yaml_mistral_copy_and_vllm_cli(tmp_path: Path) -> None:
    base_yaml = _CONFIGS_DIR / "sft_ministral3_14b_rslora.yaml"
    out_yaml = tmp_path / "run_test.yaml"
    written = mte.write_runtime_sft_yaml(
        base_yaml,
        out_yaml,
        dataset_paths=["/mnt/halo/datasets/appworld_ul/v83.jsonl"],
        output_dir="/mnt/halo/checkpoints/run1",
        model_path="/mnt/halo/hf/ministral3-14b-bf16",
        max_length=24576,
        learning_rate=3.0e-5,
    )
    loaded = yaml.safe_load(written.read_text(encoding="utf-8"))
    assert loaded["dataset"] == ["/mnt/halo/datasets/appworld_ul/v83.jsonl"]
    assert loaded["output_dir"] == "/mnt/halo/checkpoints/run1"
    assert loaded["model_name_or_path"] == "/mnt/halo/hf/ministral3-14b-bf16"
    assert loaded["max_length"] == 24576
    assert loaded["learning_rate"] == pytest.approx(3.0e-5)
    assert loaded["use_rslora"] is True

    with pytest.raises(ValueError, match="learning_rate"):
        mte.build_runtime_sft_yaml(
            base_yaml,
            dataset_paths=["/mnt/halo/datasets/appworld_ul/v83.jsonl"],
            output_dir="/mnt/halo/checkpoints/run1",
            learning_rate=0.0,
        )

    # Explicit pilot CLI overrides (packing=False, max_length=20480, save_steps=26, gradient_checkpointing=True).
    overrides = mte.resolve_sft_overrides(
        packing=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        num_train_epochs=2.0,
        save_steps=26,
        gradient_checkpointing=True,
    )
    assert overrides == {
        "packing": False,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "num_train_epochs": 2.0,
        "save_steps": 26,
        "eval_steps": 26,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
    }
    pilot_cfg = mte.build_runtime_sft_yaml(
        base_yaml,
        dataset_paths=["/mnt/halo/data/pilot_sft_v83/sft_pilot.jsonl"],
        output_dir="/mnt/halo/runs/pilot_a",
        max_length=20480,
        learning_rate=5.0e-5,
        overrides=overrides,
    )
    assert pilot_cfg["max_length"] == 20480
    assert pilot_cfg["packing"] is False
    assert pilot_cfg["save_steps"] == 26
    assert pilot_cfg["eval_steps"] == 26
    assert pilot_cfg["gradient_checkpointing"] is True

    # params.json + Mistral tokenizer preservation check.
    base_dir = tmp_path / "base_model"
    merged_dir = tmp_path / "merged_model"
    base_dir.mkdir()
    merged_dir.mkdir()
    (base_dir / "params.json").write_text('{"llama_4_scaling_beta": 0.1}', encoding="utf-8")
    (base_dir / "tekken.json").write_text("{}", encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (base_dir / "unrelated_weights.safetensors").write_text("ignore", encoding="utf-8")

    copied = mte.copy_mistral_serving_files(base_dir, merged_dir)
    assert set(copied) == {"params.json", "tekken.json", "tokenizer_config.json"}
    assert (merged_dir / "params.json").is_file()
    assert (merged_dir / "tekken.json").is_file()
    assert not (merged_dir / "unrelated_weights.safetensors").exists()

    # vLLM Multi-LoRA + 64k CLI assembly.
    loras = mte.parse_lora_modules_spec("ckpt24=/mnt/halo/c/checkpoint-24, ckpt48=/mnt/halo/c/checkpoint-48")
    assert loras == [("ckpt24", "/mnt/halo/c/checkpoint-24"), ("ckpt48", "/mnt/halo/c/checkpoint-48")]
    cmd = mte.build_vllm_serve_command(
        model_path="/mnt/halo/hf/ministral3-14b-bf16",
        max_model_len=65536,
        lora_modules=loras,
        max_lora_rank=64,
    )
    assert cmd[:3] == ["vllm", "serve", "/mnt/halo/hf/ministral3-14b-bf16"]
    assert "--config-format" in cmd and cmd[cmd.index("--config-format") + 1] == "mistral"
    assert "--max-model-len" in cmd and cmd[cmd.index("--max-model-len") + 1] == "65536"
    assert "--enable-prefix-caching" in cmd
    assert "--gpu-memory-utilization" in cmd and cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.90"
    assert "--enable-lora" in cmd
    assert "--max-loras" in cmd and cmd[cmd.index("--max-loras") + 1] == "8"
    assert "--max-lora-rank" in cmd and cmd[cmd.index("--max-lora-rank") + 1] == "64"
    lora_idx = cmd.index("--lora-modules")
    assert cmd[lora_idx + 1 : lora_idx + 3] == [
        "ckpt24=/mnt/halo/c/checkpoint-24",
        "ckpt48=/mnt/halo/c/checkpoint-48",
    ]

    # Standalone merged checkpoint (no LoRA flags).
    merged_cmd = mte.build_vllm_serve_command(model_path="/mnt/halo/checkpoints/merged")
    # A 30-turn dev episode passes 64k: the default context must hold it, within the model's 262144 positions.
    assert merged_cmd[merged_cmd.index("--max-model-len") + 1] == "131072"
    assert "--enable-lora" not in merged_cmd
    assert "--config-format" in merged_cmd
    # The AppWorld agent writes code, so its server parses no tool calls; BFCL needs message.tool_calls filled.
    assert "--enable-auto-tool-choice" not in cmd and "--tool-call-parser" not in cmd
    tool_cmd = mte.build_vllm_serve_command(
        model_path="/mnt/halo/hf/m", lora_modules=loras, tool_call_parser="mistral"
    )
    assert "--enable-auto-tool-choice" in tool_cmd
    assert tool_cmd[tool_cmd.index("--tool-call-parser") + 1] == "mistral"
    assert tool_cmd[tool_cmd.index("--lora-modules") + 1] == "ckpt24=/mnt/halo/c/checkpoint-24"

    eval_cmd = mte.format_eval_cli_command(
        base_url="https://demo.modal.run",
        policy_model="ckpt48",
        max_workers=30,
    )
    assert "--manifest dev_ul_45" in eval_cmd
    assert "--policy-provider local_vllm" in eval_cmd
    assert "--policy-base-url https://demo.modal.run/v1" in eval_cmd
    assert "--policy-model ckpt48" in eval_cmd
    assert "--policy-keep-think-history" in eval_cmd
    assert "--max-workers 30" in eval_cmd

    eval_cmd_no_think = mte.format_eval_cli_command(
        base_url="https://demo.modal.run",
        policy_model="base",
        keep_think_history=False,
    )
    assert eval_cmd_no_think
    assert "--policy-keep-think-history" not in eval_cmd_no_think

    # Verify strict 1-container concurrency guard and 2-hr timeout on serve_vllm_eval.
    src = (_REPO_ROOT / "projects" / "appworld_ul" / "scripts" / "modal_train_and_eval.py").read_text(encoding="utf-8")
    assert "max_containers=1" in src
    assert "@modal.concurrent(max_inputs=100)" in src
    assert "scaledown_window=120" in src
    assert "timeout=7200" in src


def test_policy_keep_think_history_runner_and_eval_propagation(tmp_path: Path) -> None:
    captured: list[list[dict[str, str]]] = []

    class _StubClient:
        enable_thinking = None

        def complete(self, messages: list[dict[str, str]], **_: Any) -> ChatResult:
            captured.append(messages)
            return ChatResult(content="```python\nprint(1)\n```")

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "<think>\nplan step 1\n</think>\n```python\nprint(0)\n```"},
        {"role": "user", "content": "0"},
    ]

    # Default keep_think_history=False strips prior <think>...</think> blocks.
    policy_strip = OpenAICompatiblePolicyBackend(provider="local_vllm", model="m", keep_think_history=False)
    policy_strip._client = _StubClient()  # type: ignore[assignment]
    policy_strip.generate(messages)
    assert "<think>" not in captured[-1][2]["content"]
    assert "print(0)" in captured[-1][2]["content"]

    # keep_think_history=True preserves prior <think>...</think> blocks verbatim.
    policy_keep = OpenAICompatiblePolicyBackend(provider="local_vllm", model="m", keep_think_history=True)
    policy_keep._client = _StubClient()  # type: ignore[assignment]
    policy_keep.generate(messages)
    assert captured[-1][2]["content"] == messages[2]["content"]
    assert "<think>\nplan step 1\n</think>" in captured[-1][2]["content"]

    # run_eval.py CLI flag threads into sequential client and parallel worker payloads.
    args = run_eval.parse_args(
        [
            "--policy-provider",
            "local_vllm",
            "--policy-base-url",
            "https://demo.modal.run/v1",
            "--policy-model",
            "ckpt48",
            "--policy-keep-think-history",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert args.policy_keep_think_history is True
    policy_cfg, user_cfg, budget = run_eval._resolve_live_endpoints(args)
    assert policy_cfg is not None
    client = run_eval._build_policy_client(args, policy_cfg, budget)
    assert client.keep_think_history is True

    spec = PerturbedTaskSpec(
        task_id="t2",
        base_task_id="t2",
        split="dev",
        category="underspecified_clear",
        sub_categories=(),
        scenario_id="s2",
        original_instruction="orig",
        perturbed_instruction="pert",
        knowledge_set=(),
        confirmation_rules=(),
    )
    payloads = run_eval._build_worker_payloads(
        args,
        [spec],
        compiled_tasks=[],
        data_root=tmp_path,
        policy_cfg=policy_cfg,
        user_cfg=user_cfg,
        budget=budget,
        run_tag="thinktag",
    )
    assert payloads[0].policy_keep_think_history is True
    assert pickle.loads(pickle.dumps(payloads[0])).policy_keep_think_history is True


def test_runner_truncated_no_code_loop_breaker_and_reset() -> None:
    class _DummyWorld:
        task_id = "t_loop"
        scenario_id = "s_loop"
        instruction = "Do a thing."
        app_descriptions = {}
        supervisor_profile = {}

        def __init__(self) -> None:
            self.trace = EpisodeTrace()
            self.exec_calls = 0

        def execute(self, code: str) -> ExecutionResult:
            self.exec_calls += 1
            if "complete_task" in code:
                self.trace.completion = CompletionRecord(seq=1, turn=1, status="success", explanation="done")
                return ExecutionResult(stdout="done", error=None, completed=True, completion=self.trace.completion)
            return ExecutionResult(stdout="ok", error=None, completed=False, completion=None)

        def evaluate_environment(self) -> EnvironmentEvalResult:
            ok = self.trace.completion is not None
            return EnvironmentEvalResult(passed=ok, num_passed=int(ok), num_total=1)

        def close(self) -> None:
            pass

    class _ScriptedFRPolicy:
        def __init__(self, turns: list[tuple[str, str]]) -> None:
            self._turns = turns
            self._idx = 0
            self.last_finish_reason = ""

        def generate(self, messages: list[dict[str, str]]) -> str:
            text, fr = self._turns[self._idx]
            self._idx += 1
            self.last_finish_reason = fr
            return text

    # Case 1: 3 consecutive truncated turns with zero code blocks -> aborts on turn 3.
    w1 = _DummyWorld()
    p1 = _ScriptedFRPolicy(
        [
            ("<think>stuck 1", "length"),
            ("<think>stuck 2", "length"),
            ("<think>stuck 3", "length"),
            ("```python\napis.supervisor.complete_task(status='success')\n```", "stop"),
        ]
    )
    t1 = run_episode(w1, p1, max_turns=10, max_consecutive_truncated_no_code=3)
    assert t1.turns_used == 3
    assert t1.truncated is True
    assert t1.truncated_loop_abort is True
    assert t1.completed is False

    # Case 2: 2 truncated zero-code turns, then a valid code turn resets counter, then finishes cleanly.
    w2 = _DummyWorld()
    p2 = _ScriptedFRPolicy(
        [
            ("<think>trunc 1", "length"),
            ("<think>trunc 2", "length"),
            ("```python\nprint(1)\n```", "stop"),
            ("<think>trunc 3", "length"),
            ("<think>trunc 4", "length"),
            ("```python\napis.supervisor.complete_task(status='success')\n```", "stop"),
        ]
    )
    t2 = run_episode(w2, p2, max_turns=10, max_consecutive_truncated_no_code=3)
    assert t2.completed is True
    assert t2.truncated_loop_abort is False
    assert w2.exec_calls == 2


def test_evaluator_exception_isolation_incremental_flush_and_resume(tmp_path: Path) -> None:
    def _make_spec(tid: str) -> PerturbedTaskSpec:
        return PerturbedTaskSpec(
            task_id=tid,
            base_task_id=tid,
            split="dev",
            category="normal",
            sub_categories=(),
            scenario_id=f"sc_{tid}",
            original_instruction="orig",
            perturbed_instruction="pert",
            knowledge_set=(),
            confirmation_rules=(),
        )

    class _MiniWorld:
        app_descriptions = {}
        supervisor_profile = {}

        def __init__(self, spec: PerturbedTaskSpec) -> None:
            self.task_id = spec.task_id
            self.scenario_id = spec.scenario_id
            self.instruction = spec.perturbed_instruction
            self.trace = EpisodeTrace()

        def execute(self, code: str) -> ExecutionResult:
            self.trace.completion = CompletionRecord(seq=1, turn=1, status="success", explanation="ok")
            return ExecutionResult(stdout="ok", error=None, completed=True, completion=self.trace.completion)

        def evaluate_environment(self) -> EnvironmentEvalResult:
            ok = self.trace.completion is not None
            return EnvironmentEvalResult(passed=ok, num_passed=int(ok), num_total=1)

        def close(self) -> None:
            pass

    calls: list[str] = []

    class _FlakyPolicy:
        def __init__(self, tid: str, fail_tid: str | None) -> None:
            self._tid = tid
            self._fail_tid = fail_tid

        def generate(self, messages: list[dict[str, str]]) -> str:
            calls.append(self._tid)
            if self._tid == self._fail_tid:
                raise RuntimeError("policy endpoint HTTP 400: context length exceeded")
            return "```python\napis.supervisor.complete_task(status='success')\n```"

    s1, s2, s3 = _make_spec("t1"), _make_spec("t2"), _make_spec("t3")
    items = [(s, lambda sp=s: _MiniWorld(sp)) for s in (s1, s2, s3)]

    # Run 1: t2 raises HTTP 400; t1 and t3 still succeed and episodes.jsonl has all 3 records flushed.
    rep1 = evaluate_suite(
        items,
        lambda sp: _FlakyPolicy(sp.task_id, fail_tid="t2"),
        max_turns=4,
        output_dir=tmp_path,
        max_workers=2,
    )
    assert rep1["metrics"]["num_episodes"] == 3
    assert rep1["metrics"]["errored_episodes"] == 1
    assert rep1["metrics"]["truncated_loop_aborts"] == 0
    assert rep1["metrics"]["tgc"] == pytest.approx(2.0 / 3.0)
    ep_lines = [
        json.loads(ln) for ln in (tmp_path / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(ep_lines) == 3

    # Run 2 with resume=True: skips completed non-error t1 & t3, re-runs only failed t2.
    calls.clear()
    rep2 = evaluate_suite(
        items,
        lambda sp: _FlakyPolicy(sp.task_id, fail_tid=None),
        max_turns=4,
        output_dir=tmp_path,
        max_workers=2,
        resume=True,
    )
    assert calls == ["t2"]
    assert rep2["metrics"]["num_episodes"] == 3
    assert rep2["metrics"]["errored_episodes"] == 0
    assert rep2["metrics"]["tgc"] == pytest.approx(1.0)


def test_run_eval_hardening_cli_flags_and_payload_propagation(tmp_path: Path) -> None:
    args = run_eval.parse_args(
        [
            "--policy-provider",
            "local_vllm",
            "--policy-base-url",
            "https://demo.modal.run/v1",
            "--policy-model",
            "armA_ep1",
            "--policy-temperature",
            "0.6",
            "--policy-top-p",
            "0.95",
            "--policy-max-tokens",
            "2048",
            "--policy-keep-think-history",
            "--seed",
            "42",
            "--limit",
            "5",
            "--max-consecutive-truncated-no-code",
            "3",
            "--episode-timeout-s",
            "600",
            "--resume",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert args.policy_temperature == pytest.approx(0.6)
    assert args.policy_top_p == pytest.approx(0.95)
    assert args.policy_max_tokens == 2048
    assert args.seed == 42
    assert args.limit == 5
    assert args.max_consecutive_truncated_no_code == 3
    assert args.episode_timeout_s == pytest.approx(600.0)
    assert args.resume is True

    policy_cfg, user_cfg, budget = run_eval._resolve_live_endpoints(args)
    assert policy_cfg is not None
    client = run_eval._build_policy_client(args, policy_cfg, budget)
    assert client.temperature == pytest.approx(0.6)
    assert client.top_p == pytest.approx(0.95)
    assert client.seed == 42
    assert client.max_tokens == 2048

    spec = PerturbedTaskSpec(
        task_id="t_cli",
        base_task_id="t_cli",
        split="dev",
        category="normal",
        sub_categories=(),
        scenario_id="s_cli",
        original_instruction="orig",
        perturbed_instruction="pert",
        knowledge_set=(),
        confirmation_rules=(),
    )
    payloads = run_eval._build_worker_payloads(
        args,
        [spec],
        compiled_tasks=[],
        data_root=tmp_path,
        policy_cfg=policy_cfg,
        user_cfg=user_cfg,
        budget=budget,
        run_tag="hardening",
    )
    p = pickle.loads(pickle.dumps(payloads[0]))
    assert p.policy_temperature == pytest.approx(0.6)
    assert p.policy_top_p == pytest.approx(0.95)
    assert p.policy_max_tokens == 2048
    assert p.seed == 42
    assert p.max_consecutive_truncated_no_code == 3
    assert p.episode_timeout_s == pytest.approx(600.0)


def test_hub_dataset_refs_must_pin_a_revision() -> None:
    assert mte.parse_hub_dataset_ref("hf://org/repo@abc123/data/sft/train.jsonl") == (
        "org/repo",
        "abc123",
        "data/sft/train.jsonl",
    )
    for bad in ("hf://org/repo/data/sft/train.jsonl", "hf://org/repo@abc123", "hf://org/repo@/data/x.jsonl"):
        with pytest.raises(ValueError, match="revision"):
            mte.parse_hub_dataset_ref(bad)


def test_a_hub_file_must_match_its_manifest(tmp_path: Path) -> None:
    data = tmp_path / "train.jsonl"
    data.write_text('{"messages": []}\n')
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"sha256": {"data/sft/train.jsonl": hashlib.sha256(data.read_bytes()).hexdigest()}})
    )
    assert mte.verify_hub_file(str(data), str(manifest), "data/sft/train.jsonl")
    data.write_text('{"messages": [1]}\n')
    with pytest.raises(ValueError, match="does not match"):
        mte.verify_hub_file(str(data), str(manifest), "data/sft/train.jsonl")


def test_protocol_think_helpers_handle_angle_ci_and_bracket_cs() -> None:
    assert protocol.strip_think_blocks("<THINK>upper</think>\nhi") == "hi"
    assert protocol.strip_think_blocks("[THINK]reason[/THINK]\nhi") == "hi"
    assert protocol.strip_think_blocks("[THINK]unclosed") == ""
    assert protocol.strip_think_blocks("[think]keep lowercase[/think]") == "[think]keep lowercase[/think]"
    assert protocol.extract_think_blocks("<Think>a</THINK> x [THINK]b[/THINK]") == ["a", "b"]
    assert protocol.extract_code_block("[THINK]```python\nfake()\n```[/THINK]\n```python\nreal()\n```") == "real()"
    assert protocol.has_unbalanced_think_tags("<think>ok</think>") is False
    assert protocol.has_unbalanced_think_tags("[THINK]ok[/THINK]") is False
    assert protocol.has_unbalanced_think_tags("[think]not a tag") is False
    assert protocol.has_unbalanced_think_tags("<think>unclosed") is True
    assert protocol.has_unbalanced_think_tags("[THINK]unclosed") is True
    assert protocol.has_unbalanced_think_tags("extra</think>") is True
    assert protocol.has_unbalanced_think_tags("extra[/THINK]") is True


def test_runner_length_truncation_leaves_think_unclosed_and_guards_empty_stripped_turn() -> None:
    captured: list[list[dict[str, str]]] = []

    class _StubClient:
        enable_thinking = True

        def __init__(self, result: ChatResult) -> None:
            self._result = result

        def complete(self, messages: list[dict[str, str]], **_: Any) -> ChatResult:
            captured.append(messages)
            return self._result

    # 1. finish_reason=="length" with empty visible content must NOT synthesize </think>.
    trunc_policy = OpenAICompatiblePolicyBackend(provider="local_vllm", model="m", enable_thinking=True)
    trunc_policy._client = _StubClient(  # type: ignore[assignment]
        ChatResult(content="", reasoning_content="still reasoning", finish_reason="length")
    )
    out = trunc_policy.generate([{"role": "user", "content": "go"}])
    assert out == "<think>\nstill reasoning"
    assert "</think>" not in out

    # 2. keep_think_history=False must never send content="" after stripping a think-only turn (angle or bracket).
    strip_policy = OpenAICompatiblePolicyBackend(provider="local_vllm", model="m", keep_think_history=False)
    strip_policy._client = _StubClient(ChatResult(content="```python\nprint(1)\n```", finish_reason="stop"))  # type: ignore[assignment]
    for think_only in ("<think>truncated", "<think>only thought</think>", "[THINK]only thought[/THINK]"):
        strip_policy.generate(
            [
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": think_only},
                {"role": "user", "content": "Observation:\nNo valid code"},
            ]
        )
        sent_asst = captured[-1][1]["content"]
        assert sent_asst.strip() != "", think_only
        assert "<think>" not in sent_asst and "[THINK]" not in sent_asst, think_only


def test_vllm_reasoning_parser_and_eval_sweep_script_flags(tmp_path: Path) -> None:
    cmd_none = mte.build_vllm_serve_command(model_path="/mnt/halo/hf/m")
    assert "--reasoning-parser" not in cmd_none
    cmd_rp = mte.build_vllm_serve_command(model_path="/mnt/halo/hf/m", reasoning_parser="mistral")
    assert cmd_rp[cmd_rp.index("--reasoning-parser") + 1] == "mistral"

    src = (_REPO_ROOT / "projects/appworld_ul/scripts/modal_train_and_eval.py").read_text(encoding="utf-8")
    assert "APPWORLD_VLLM_REASONING_PARSER" in src

    sweep = _REPO_ROOT / "projects/appworld_ul/scripts/run_modal_eval_sweep.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    env_dump = tmp_path / "modal_env.txt"
    fake_uvx = fake_bin / "uvx"
    fake_uvx.write_text(
        "#!/usr/bin/env bash\n"
        f"if [[ \"$*\" == *deploy* ]]; then\n"
        f"  printf 'RP=%s\\nLORA=%s\\n' \"${{APPWORLD_VLLM_REASONING_PARSER-<unset>}}\" \"${{APPWORLD_VLLM_LORA_MODULES-<unset>}}\" > {env_dump}\n"
        "  exit 17\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    fake_uvx.chmod(fake_uvx.stat().st_mode | stat.S_IEXEC)

    base_env = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(tmp_path),
        "MODAL_TOKEN_ID": "test_id",
        "MODAL_TOKEN_SECRET": "test_secret",
        "APPWORLD_VLLM_REASONING_PARSER": "mistral",
    }

    # Non-base model without --lora-modules is still rejected with exit 2.
    bad_non_base = subprocess.run(
        ["bash", str(sweep), "--mode", "general", "--models", "ckpt1"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_non_base.returncode == 2

    # --models base without --lora-modules passes validation; --mode general exports APPWORLD_VLLM_REASONING_PARSER.
    ok_general = subprocess.run(
        [
            "bash",
            str(sweep),
            "--mode",
            "general",
            "--models",
            "base",
            "--policy-max-tokens",
            "4096",
            "--output-root",
            str(tmp_path / "out_gen"),
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_general.returncode == 17, ok_general.stderr
    assert env_dump.read_text(encoding="utf-8") == "RP=mistral\nLORA=\n"

    # --mode dev and --mode grpo_sort unset APPWORLD_VLLM_REASONING_PARSER.
    for mode, extra in (("dev", ["--overlay-jsonl", "x.jsonl"]), ("grpo_sort", ["--tasks-jsonl", "t.jsonl"])):
        env_dump.unlink()
        proc = subprocess.run(
            [
                "bash",
                str(sweep),
                "--mode",
                mode,
                "--models",
                "base",
                "--policy-max-tokens",
                "4096",
                "--output-root",
                str(tmp_path / f"out_{mode}"),
                *extra,
            ],
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 17, (mode, proc.stderr)
        assert env_dump.read_text(encoding="utf-8") == "RP=<unset>\nLORA=\n", mode

    # Verify --policy-max-tokens defaults to 2048 and wires into run_eval invocations.
    sweep_src = sweep.read_text(encoding="utf-8")
    assert 'POLICY_MAX_TOKENS="2048"' in sweep_src
    assert '--policy-max-tokens "${POLICY_MAX_TOKENS}"' in sweep_src
    assert "--policy-max-tokens 2048" not in sweep_src


def test_sft_v3_1_reasoning_config_and_model_resolution(tmp_path: Path) -> None:
    cfg_path = _CONFIGS_DIR / "sft_v3_1_reasoning.yaml"
    base_path = _CONFIGS_DIR / "sft_v3_a.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))

    dc_fields = _halo_config_fields()
    allowed = (
        dc_fields["SFTScriptArguments"]
        | dc_fields["ModelArguments"]
        | dc_fields["ParallelismArguments"]
        | _HF_TRAINING_ARGS_FIELDS
        | _TRL_MODEL_CONFIG_FIELDS
        | _TRL_SFT_CONFIG_FIELDS
    )
    assert not (set(cfg) - allowed), f"Undeclared SFT YAML keys: {sorted(set(cfg) - allowed)}"

    assert cfg["model_name_or_path"] == "/mnt/halo/hf/ministral3-14b-reasoning"
    assert cfg["dataset"] == ["/mnt/halo/datasets/appworld_ul/sft_v3_1_reasoning/train.jsonl"]
    assert cfg["output_dir"] == "/mnt/halo/checkpoints/appworld-v3-1-reasoning-a"
    for key in set(base) - {"model_name_or_path", "dataset", "output_dir"}:
        assert cfg[key] == base[key], f"Unexpected diff on key {key!r}"

    # train_sft must honor config's non-default model_name_or_path instead of overwriting with Instruct cache.
    fake_cache = tmp_path / "cached_instruct"
    fake_cache.mkdir()
    assert (
        mte.resolve_train_model_path("", cfg["model_name_or_path"], default_cached_dir=str(fake_cache))
        == "/mnt/halo/hf/ministral3-14b-reasoning"
    )
    assert (
        mte.resolve_train_model_path("", mte.DEFAULT_MODEL_ID, default_cached_dir=str(fake_cache))
        == str(fake_cache)
    )
    assert (
        mte.resolve_train_model_path("/mnt/halo/hf/custom", cfg["model_name_or_path"], default_cached_dir=str(fake_cache))
        == "/mnt/halo/hf/custom"
    )


def test_local_vllm_policy_preserves_reasoning_bracket_tags_and_strips_eos(monkeypatch: pytest.MonkeyPatch) -> None:
    sent_payloads: list[dict[str, Any]] = []
    scripted_responses: list[dict[str, Any]] = [
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "[THINK]check profile[/THINK]\nInspecting.\n```python\nprint(1)\n```</s>",
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 12},
        },
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "<think>instruct plan</think>\nRunning.\n```python\nprint(2)\n```</s>",
                    },
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        },
        {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": "[THINK]still reasoning...\n```python\nfake()\n```",
                    },
                }
            ],
            "usage": {"prompt_tokens": 30, "completion_tokens": 2048},
        },
    ]

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_: Any) -> bool:
            return False

    def _fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeResp:
        del timeout
        sent_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp(scripted_responses[len(sent_payloads) - 1])

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    policy = OpenAICompatiblePolicyBackend(
        provider="local_vllm",
        base_url="http://127.0.0.1:9/v1",
        model="base",
        keep_think_history=True,
    )
    user_sim = ChatClient(role="user_sim", provider="local_vllm", base_url="http://127.0.0.1:9/v1", model="u")
    assert "skip_special_tokens" not in user_sim.request_extra

    # 1. Balanced Reasoning-2512 [THINK]...[/THINK] preserved verbatim with trailing </s> stripped.
    turn1 = policy.generate([{"role": "user", "content": "start"}])
    assert sent_payloads[0].get("skip_special_tokens") is False
    assert turn1 == "[THINK]check profile[/THINK]\nInspecting.\n```python\nprint(1)\n```"
    assert protocol.has_unbalanced_think_tags(turn1) is False
    assert protocol.extract_code_block(turn1) == "print(1)"

    # 2. Instruct-2512 <think>...</think> preserved with trailing </s> stripped; turn 1 history keeps [THINK] intact.
    turn2 = policy.generate(
        [
            {"role": "user", "content": "start"},
            {"role": "assistant", "content": turn1},
            {"role": "user", "content": "Observation:\n1"},
        ]
    )
    assert sent_payloads[1]["messages"][1]["content"] == turn1
    assert "</s>" not in sent_payloads[1]["messages"][1]["content"]
    assert turn2 == "<think>instruct plan</think>\nRunning.\n```python\nprint(2)\n```"
    assert protocol.extract_code_block(turn2) == "print(2)"

    # 3. Truncated mid-thinking (finish_reason='length') stays unclosed and triggers runner loop abort.
    turn3 = policy.generate([{"role": "user", "content": "hard"}])
    assert turn3 == "[THINK]still reasoning...\n```python\nfake()\n```"
    assert "[/THINK]" not in turn3
    assert protocol.has_unbalanced_think_tags(turn3) is True
    assert protocol.extract_code_block(turn3) is None
    assert policy.last_finish_reason == "length"

    # End-to-end runner abort on 3 consecutive truncated unclosed [THINK] turns with zero execute() calls.
    scripted_responses.extend([scripted_responses[2]] * 3)

    class _NoExecWorld:
        task_id = "t_bracket_trunc"
        scenario_id = "s_bracket_trunc"
        instruction = "Do a hard task."
        app_descriptions: dict[str, str] = {}
        supervisor_profile: dict[str, Any] = {}

        def __init__(self) -> None:
            self.trace = EpisodeTrace()
            self.exec_calls = 0

        def execute(self, code: str) -> ExecutionResult:
            self.exec_calls += 1
            return ExecutionResult(stdout=code, error=None, completed=False, completion=None)

        def evaluate_environment(self) -> EnvironmentEvalResult:
            return EnvironmentEvalResult(passed=False, num_passed=0, num_total=1)

    world = _NoExecWorld()
    transcript = run_episode(world, policy, max_turns=6, max_consecutive_truncated_no_code=3)
    assert transcript.turns_used == 3
    assert transcript.truncated is True
    assert transcript.truncated_loop_abort is True
    assert transcript.completed is False
    assert world.exec_calls == 0


def test_merge_base_model_resolution_preserves_reasoning_and_instruct_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instruct_dir = tmp_path / "ministral3-14b-bf16"
    reasoning_dir = tmp_path / "ministral3-14b-reasoning"
    for d, tag in ((instruct_dir, "instruct"), (reasoning_dir, "reasoning")):
        d.mkdir()
        (d / "params.json").write_text(json.dumps({"variant": tag}), encoding="utf-8")
        (d / "tekken.json").write_text(json.dumps({"variant": tag}), encoding="utf-8")
        (d / "chat_template.jinja").write_text(f"{{# {tag} #}}", encoding="utf-8")

    reasoning_adapter = tmp_path / "reasoning_adapter"
    reasoning_adapter.mkdir()
    (reasoning_adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(reasoning_dir)}),
        encoding="utf-8",
    )

    # 1. Reasoning adapter resolves to Reasoning base dir, never the Instruct default cache.
    assert (
        mte.resolve_merge_base_model_dir(reasoning_adapter, default_cached_dir=str(instruct_dir))
        == str(reasoning_dir)
    )

    # 2. Reasoning Hub ID in adapter_config.json does NOT fall back to the Instruct default cache.
    reasoning_hub_adapter = tmp_path / "reasoning_hub_adapter"
    reasoning_hub_adapter.mkdir()
    (reasoning_hub_adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "mistralai/Ministral-3-14B-Reasoning-2512"}),
        encoding="utf-8",
    )
    assert (
        mte.resolve_merge_base_model_dir(reasoning_hub_adapter, default_cached_dir=str(instruct_dir))
        == "mistralai/Ministral-3-14B-Reasoning-2512"
    )

    # 3. Explicit base_model_dir override wins.
    assert (
        mte.resolve_merge_base_model_dir(
            reasoning_hub_adapter, base_model_dir=str(reasoning_dir), default_cached_dir=str(instruct_dir)
        )
        == str(reasoning_dir)
    )

    # 4. Instruct adapter (Hub ID or missing adapter_config.json) preserves Instruct cached dir default.
    instruct_adapter = tmp_path / "instruct_adapter"
    instruct_adapter.mkdir()
    (instruct_adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": mte.DEFAULT_MODEL_ID}),
        encoding="utf-8",
    )
    assert (
        mte.resolve_merge_base_model_dir(instruct_adapter, default_cached_dir=str(instruct_dir))
        == str(instruct_dir)
    )
    empty_adapter = tmp_path / "empty_adapter"
    empty_adapter.mkdir()
    assert mte.resolve_merge_base_model_dir(empty_adapter, default_cached_dir=str(instruct_dir)) == str(instruct_dir)

    # 5. _merge_adapter_and_preserve_mistral_files copies Reasoning serving files (never Instruct) without clobbering.
    merged_out = tmp_path / "merged_reasoning"
    monkeypatch.setattr(mte, "DEFAULT_CACHED_MODEL_DIR", str(instruct_dir))
    monkeypatch.setattr(mte.os, "chdir", lambda _: None)
    monkeypatch.setattr(mte, "log_halo_origin", lambda: None)
    monkeypatch.setattr(mte.subprocess, "run", lambda cmd, check=True: merged_out.mkdir(parents=True, exist_ok=True))

    res = mte._merge_adapter_and_preserve_mistral_files(
        adapter_dir=str(reasoning_adapter),
        output_dir=str(merged_out),
    )
    assert res["base_model_dir"] == str(reasoning_dir)
    assert json.loads((merged_out / "params.json").read_text(encoding="utf-8")) == {"variant": "reasoning"}
    assert json.loads((merged_out / "tekken.json").read_text(encoding="utf-8")) == {"variant": "reasoning"}
    assert (merged_out / "chat_template.jinja").read_text(encoding="utf-8") == "{# reasoning #}"

    # 6. Modal entrypoints no longer hardcode DEFAULT_CACHED_MODEL_DIR as merge_checkpoint's default.
    src = (_REPO_ROOT / "projects/appworld_ul/scripts/modal_train_and_eval.py").read_text(encoding="utf-8")
    assert "base_model_dir: str = DEFAULT_CACHED_MODEL_DIR" not in src
    assert "base_model_dir=base_model_dir" in src


def test_grpo_v3_1_instruct_r1_config_schema_and_invariants() -> None:
    cfg_path = _CONFIGS_DIR / "grpo_v3_1_instruct_r1.yaml"
    base_path = _CONFIGS_DIR / "grpo_ministral3_14b_offline.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)

    dc_fields = _halo_config_fields()
    allowed = (
        dc_fields["OfflineGRPOScriptArguments"]
        | dc_fields["OfflineGRPOConfig"]
        | dc_fields["ModelArguments"]
        | dc_fields["ParallelismArguments"]
        | _HF_TRAINING_ARGS_FIELDS
        | _TRL_MODEL_CONFIG_FIELDS
        | {"use_liger_kernel"}
    )
    unknown = set(cfg) - allowed
    assert not unknown, f"Undeclared Offline GRPO YAML keys: {sorted(unknown)}"

    assert cfg["model_name_or_path"] == "/mnt/halo/checkpoints/appworld-v3-1-instruct-a-105-merged"
    assert cfg["kl_beta"] == pytest.approx(0.02)
    for key in set(base) - {"model_name_or_path", "kl_beta", "output_dir"}:
        assert cfg[key] == base[key], f"Unexpected diff on key {key!r}"


def test_modal_app_name_override_and_scoped_container_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib  # noqa: PLC0415

    try:
        with monkeypatch.context() as mp:
            mp.delenv("APPWORLD_MODAL_APP_NAME", raising=False)
            assert importlib.reload(mte).APP_NAME == "halo-appworld-ul-ministral3-14b"

            mp.setenv("APPWORLD_MODAL_APP_NAME", "")
            assert importlib.reload(mte).APP_NAME == "halo-appworld-ul-ministral3-14b"

            mp.setenv("APPWORLD_MODAL_APP_NAME", "halo-appworld-ul-shard-0")
            assert importlib.reload(mte).APP_NAME == "halo-appworld-ul-shard-0"
    finally:
        importlib.reload(mte)

    apps = [
        {"app_id": "ap-other", "description": "halo-appworld-ul-shard-1", "state": "deployed"},
        {"app_id": "ap-stopped", "description": "halo-appworld-ul-shard-0", "state": "stopped"},
        {"app_id": "ap-mine", "description": "halo-appworld-ul-shard-0", "state": "deployed"},
    ]
    assert mte.find_deployed_app_id(apps, "halo-appworld-ul-shard-0") == "ap-mine"
    assert mte.find_deployed_app_id(apps, "halo-appworld-ul-missing") == ""

    containers = [
        {"container_id": "ta-1", "app_id": "ap-other", "app_name": "halo-appworld-ul-shard-1"},
        {"container_id": "ta-2", "app_id": "ap-other2", "app_name": "halo-appworld-ul-shard-2"},
        {"container_id": "ta-3", "app_id": "ap-mine", "app_name": "halo-appworld-ul-shard-0"},
    ]
    assert mte.count_app_containers(containers, "halo-appworld-ul-shard-0", app_id="ap-mine") == 1
    assert (
        mte.count_app_containers(
            [*containers, {"container_id": "ta-4", "app_id": "ap-mine", "app_name": "halo-appworld-ul-shard-0"}],
            "halo-appworld-ul-shard-0",
            app_id="ap-mine",
        )
        == 2
    )

    scripts_dir = _REPO_ROOT / "projects/appworld_ul/scripts"
    for name in ("run_modal_eval_sweep.sh", "train_grpo_offline.sh", "train_sft_modal.sh", "merge_sft_modal.sh"):
        text = (scripts_dir / name).read_text(encoding="utf-8")
        assert 'APP_NAME="${APPWORLD_MODAL_APP_NAME:-halo-appworld-ul-ministral3-14b}"' in text, name

    # Real shell invocation of run_modal_eval_sweep.sh honors APPWORLD_MODAL_APP_NAME in teardown.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    stop_log = tmp_path / "stop_calls.txt"
    fake_uvx = fake_bin / "uvx"
    fake_uvx.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == *deploy* ]]; then exit 17; fi\n'
        f'if [[ "$*" == *"app stop"* ]]; then printf "%s\\n" "$*" >> {stop_log}; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fake_uvx.chmod(fake_uvx.stat().st_mode | stat.S_IEXEC)

    env = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(tmp_path),
        "MODAL_TOKEN_ID": "test_id",
        "MODAL_TOKEN_SECRET": "test_secret",
        "APPWORLD_MODAL_APP_NAME": "halo-appworld-ul-shard-2",
    }
    proc = subprocess.run(
        [
            "bash",
            str(scripts_dir / "run_modal_eval_sweep.sh"),
            "--mode",
            "grpo_sort",
            "--models",
            "base",
            "--tasks-jsonl",
            "t.jsonl",
            "--output-root",
            str(tmp_path / "out"),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 17, proc.stderr
    assert "halo-appworld-ul-shard-2" in stop_log.read_text(encoding="utf-8")


def test_vllm_serve_command_passes_mistral_tokenizer_mode_for_merged_checkpoints() -> None:
    # Merged checkpoints have HF-sharded weights (no consolidated*.safetensors), so vLLM's auto tokenizer mode
    # falls back to HF and PixtralForConditionalGeneration fails unless --tokenizer-mode mistral is explicit.
    cmd = mte.build_vllm_serve_command(
        model_path="/mnt/halo/checkpoints/appworld-v3-1-instruct-a-105-merged",
        served_model_name="base",
    )
    assert cmd[cmd.index("--config-format") + 1] == "mistral"
    assert cmd[cmd.index("--tokenizer-mode") + 1] == "mistral"
    assert cmd[cmd.index("--served-model-name") + 1] == "base"

    override_cmd = mte.build_vllm_serve_command(
        model_path="/mnt/halo/checkpoints/appworld-v3-1-instruct-a-105-merged",
        config_format="hf",
        tokenizer_mode="hf",
    )
    assert override_cmd[override_cmd.index("--config-format") + 1] == "hf"
    assert override_cmd[override_cmd.index("--tokenizer-mode") + 1] == "hf"
