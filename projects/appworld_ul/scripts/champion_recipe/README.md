# AppWorld-UL Champion Recipe Scripts (`rft_v3_8_tgc`)

Packaged entry points for the data and rollout steps of the champion post-training pipeline.

To retrain the champion from the published rows, run `bash projects/appworld_ul/scripts/champion_recipe/train_chain.sh WORK_DIR --report_to=none` in the Halo image: it trains each stage from its own config in `projects/appworld_ul/configs/champion/` and folds each adapter into the next stage's base with `merge_utils.py`. `prorl_train_round.py` drives a fresh ProRL round; its defaults are not the champion's settings.

## Where each training file came from

| Stage | File in `livingweights/appworld-ul-halo-train` | Builder | Commit |
|---|---|---|---|
| 1 SFT | `v3_2_v3_3/sft_v3_3_train_mix/train.jsonl` | `projects/appworld_ul/scripts/build_train_mix.py --from-train-jsonl` over the synthetic episodes of `build_sft_data.sh` and the public replay | `46888cdd`, read from a temporary folder that was not kept |
| 2 Offline GRPO | `v3_2_v3_3/grpo_v3_3_r1/rows.jsonl` | `projects/appworld_ul/scripts/build_offline_grpo_rows.py` over the Stage 1 model's rollouts | `ef03c959` |
| 3 Self-distillation | `v3_2_v3_3/opsd_v3_3_r1/rows.jsonl` | `projects/appworld_ul/scripts/build_offline_opsd_rows.py` over the Stage 2 model's failed rollouts | `ef03c959` |
| 4 ProRL rounds 1-3 | `v3_2_v3_3/prorl_v3_4/round_{1,2,3}/rows.jsonl` | `build_round_shards.py`, then `prorl_rollout_round.py` (rollouts and the think-gate rescoring) in `scripts/champion_recipe/` | Not recorded: the rows were built on Dec 9 and the scripts were first committed at `18060c73` (Dec 11) |
| 5 Teacher RFT | `v3_2_v3_3/rft_v3_8_tgc_mix.jsonl` | `rft_v38_teacher_rollout.py`, then `build_rft_v38_mix.py` in `scripts/champion_recipe/` | Not recorded: the file was built on Dec 10 and the scripts were first committed at `18060c73` (Dec 11) |

The published files are the exact training data, and `train_chain.sh` trains on them. `build_dataset_all.sh` regenerates the pipeline (the earlier v3 mix), not those bytes. The Stage 1 mix cannot be rebuilt byte for byte, because its input was a temporary folder that was not kept. The builders draw from LLM providers and sample rollouts, so a rerun of any stage makes new rows, not the same file.

## Index of Requested Components

| # | Component | Script(s) | Exact Entry Point |
|---|---|---|---|
| **1 & 4** | **ProRL Pass@8 Rollout Driver + Hard `<think>` Gate + Training** | `prorl_rollout_round.py`, `rescore_prorl_think_gate.py`, `prorl_train_round.py`, `build_round_shards.py`, `merge_utils.py` | `python3 projects/appworld_ul/scripts/champion_recipe/prorl_rollout_round.py --round {1,2,3} --workers 24`<br>`python3 projects/appworld_ul/scripts/champion_recipe/rescore_prorl_think_gate.py --tasks <tasks.jsonl> --rollouts <rollouts.jsonl> --out-dir <out>`<br>`python3 projects/appworld_ul/scripts/champion_recipe/prorl_train_round.py --round {1,2,3}`<br>`python3 projects/appworld_ul/scripts/champion_recipe/build_round_shards.py --out-dir <out>` |
| **2** | **Targeted Teacher-RFT Mix Builder + Teacher Rollout Driver** | `build_rft_v38_mix.py`, `rft_v38_teacher_rollout.py` | `python3 projects/appworld_ul/scripts/champion_recipe/rft_v38_teacher_rollout.py`<br>`python3 projects/appworld_ul/scripts/champion_recipe/build_rft_v38_mix.py --work-dir <dir> --tokenizer <hf_id_or_path>` |
| **3** | **Turn-Level Shared-Prefix Step-SMPO Pair Builder + Trainer** (a later experiment; the submitted model does not use it) | `build_step_smpo_pairs.py`, `train_step_smpo_v312.py` | `python3 projects/appworld_ul/scripts/champion_recipe/build_step_smpo_pairs.py --raw-dir <rollouts_dir> --out-dir <out>`<br>`python3 projects/appworld_ul/scripts/champion_recipe/train_step_smpo_v312.py` |
| **5** | **General Eval Driver (BFCL+GSM8K+MMLU+IFEval + UltraChat NLL/PPL)** | `eval_general_driver.py` | `python3 projects/appworld_ul/scripts/champion_recipe/eval_general_driver.py --ckpt-dir <merged_model> --out-dir <out> --served-model <name>` |

## Exact Hard `<think>` Gate & Ratio-Balancing Line Numbers

- **Standalone offline rescorer (`rescore_prorl_think_gate.py`):**
  - Lines `149–161`: hard `<think>` gate — any rollout with `unbal_think_turns > 0` OR `max_turn_think_chars > 5000` is demoted to `reward = 0.0`.
  - Lines `172–184`: concise-`<think>` / error-aware penalty formula clamped to `[0.35, 1.00]`.
  - Lines `62–63`, `395–437`: greedy subset balancer enforcing `pos_neg_turn_avg_think_ratio <= 0.80`, `pos_neg_ep_avg_think_ratio <= 0.80`, and `fail_pass_char_ratio <= 1.45` (plus `pos_adv_unbal_think_turns == 0`).
- **Inline live rollout rescorer (`prorl_rollout_round.py`):**
  - Lines `290–303`: same hard `<think>` gate (`unbal_think_turns == 0 and max_turn_think_chars <= 5000`, else `0.0`).
  - Lines `76–77`, `622–657`: iterative outlier trimming and hard guardrail assertions (`<= 0.80` pos/neg think ratios, `<= 1.45` fail/pass char ratio).

## Exact 2-Command General Eval (Against Any Running vLLM Server)

Serve the merged checkpoint on `127.0.0.1:8000` (with `--enable-auto-tool-choice --tool-call-parser <family-parser>` enabled for BFCL tool-calling), then run:

```bash
# 1. BFCL + GSM8K + MMLU + IFEval (seed 42, 16 workers)
python projects/appworld_ul/scripts/general_canary.py run \
  --provider local_vllm --base-url http://127.0.0.1:8000/v1 \
  --model <served-name> --seed 42 --workers 16 --output-dir <out>/general

# 2. Held-out UltraChat test_sft NLL / Perplexity (seed 42)
python projects/appworld_ul/scripts/chat_loss_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --models <served-name> --seed 42 --output <out>/chat_loss.json
```

## Portability Notes (Porting to Nemotron / Qwen / Llama)

- All bucket/work/tokenizer paths and the adapters repo accept environment overrides (`HALO_WORK_DIR`, `HALO_BUCKET_ROOT`, `HALO_BASE_MODEL_DIR`, `HALO_TOKENIZER`, `HALO_ADAPTERS_REPO`) or CLI flags. The training-data and eval repos, with the revisions the code reads, are pinned in `projects/appworld_ul/hub_repos.py`.
- Remove Ministral-specific vLLM flags (`--config-format mistral --tokenizer-mode mistral`) and update `lora_target_modules`, `assistant_message_template`, and `MISTRAL_SERVING_FILES` / `280`-module assertions when targeting non-Ministral architectures.
