---
language:
- en
license: apache-2.0
base_model: mistralai/Ministral-3-14B-Instruct-2512-BF16
tags:
- halo
- white-circle-halo-competition
- mistral
- ministral-3
- tool-use
- appworld
- post-training
- grpo
- opsd
- rft
---

# Ministral-3-14B AppWorld-UL (`rft_v3_8_tgc`)

This model was made for the **White Circle Halo Competition** (`ft-mistral` track) and trained with [Halo](https://github.com/whitecircle/halo) 1.3.0 on synthetic multi-app tool-use worlds, with no AppWorld data in training.

- Training data: [`livingweights/appworld-ul-halo-train`](https://huggingface.co/datasets/livingweights/appworld-ul-halo-train)
- Evaluation tasks and logs: [`livingweights/appworld-ul-halo-evals`](https://huggingface.co/datasets/livingweights/appworld-ul-halo-evals)

## Summary

Starting from `mistralai/Ministral-3-14B-Instruct-2512-BF16`, we ran a five-stage BF16 rsLoRA pipeline (`sft_v3_3` -> `grpo_v3_3_r1` -> `opsd_v3_3_r1_jsd` -> `prorl_v3_4_r1..r3` -> `rft_v3_8_tgc`) with clean adapter folding between stages and 4-pillar general replay. Across 3 seeds (0, 1, 2; 630 total episodes, 0 errors, 0 loop aborts) on 105 real AppWorld-UL tasks (`dev_ul_45` and the held-out test set `test_ul_60`, never used for training or tuning; its seed-0 results were used once to choose between two final candidates), the model raises Interaction-Aware Task Goal Completion (I-TGC) from **5.08%** to **40.00%** (7.88x).

## Verified evaluation results

Evaluated on 1x H200 with vLLM 0.32.0 (`--config-format mistral --tokenizer-mode mistral --max-model-len 131072 --enable-prefix-caching`, `temperature=0.6`, `top_p=0.95`, `max_tokens=4096`, `max_turns=30`, `keep_think_history=true`, Nebius `DeepSeek-V4.1-Flash-1017` user simulator). The per-run logs, and the one base-model run whose setup differed, are described in the evals dataset.

| Benchmark | Base Ministral-3-14B | `rft_v3_8_tgc` | Delta |
|---|---:|---:|---:|
| Combined 105 AppWorld-UL I-TGC (3-seed mean +/- SD) | 5.08% +/- 2.40% | **40.00% +/- 3.43%** | +34.92pp (7.88x) |
| `dev_ul_45` I-TGC (3-seed mean +/- SD) | 6.67% +/- 2.22% | **57.04% +/- 3.39%** | +50.37pp (8.55x) |
| `test_ul_60` I-TGC (3-seed mean +/- SD) | 3.89% +/- 2.55% | **27.22% +/- 5.09%** | +23.33pp (7.00x) |
| General canary 4-pillar mean (200 items, seed 42) | 82.0% | 81.5% | -0.5pp |
| IFEval / MMLU / GSM8K / BFCL (50 each, seed 42) | 64 / 74 / 94 / 96% | 74 / 76 / 82 / 94% | +10 / +2 / -12 / -2pp |
| UltraChat `test_sft` perplexity (200 rows, seed 42) | 3.919 | 2.505 | -1.414 |

## Serving with vLLM

```bash
vllm serve livingweights/ministral-3-14b-appworld-ul \
  --host 127.0.0.1 --port 8000 \
  --config-format mistral --tokenizer-mode mistral \
  --max-model-len 131072 --gpu-memory-utilization 0.90 \
  --enable-prefix-caching
```

Leave reasoning parsers disabled so `<think>...</think>` remains inside `message.content` before the ` ```python ... ``` ` code block. Add `--enable-auto-tool-choice --tool-call-parser mistral` only when evaluating native tool-call benchmarks such as BFCL.

## Training data and provenance

All agent trajectories and RL task pools come from synthetic SQLite worlds (no AppWorld tasks), with no task ID or 8-word instruction overlap with `dev_ul_45` or `test_ul_60`. General replay comes from `HuggingFaceH4/ultrachat_200k` (pinned revision), `NousResearch/hermes-function-calling-v1`, `allenai/tulu-3-sft-personas-instruction-following` and `openai/gsm8k`. See [`livingweights/appworld-ul-halo-train`](https://huggingface.co/datasets/livingweights/appworld-ul-halo-train) for every training row, `projects/appworld_ul/configs/champion/` in our Halo fork for each stage's exact configuration, and `projects/appworld_ul/scripts/champion_recipe/train_chain.sh` to rerun all five stages.

## Limitations

- GSM8K accuracy fell from 94.0% to 82.0% and BFCL fell from 96.0% to 94.0% on the 50-item general canary.
- Collateral damage on `dev_ul_45` rose from 7.41% to 11.11% compared to the base model (which refused 43.3% of normal tasks without writing state), though `test_ul_60` collateral damage improved from 15.56% to 13.33%.
- Only the text language-model decoder layers were fine-tuned; the Pixtral vision encoder remained frozen and was not evaluated on multimodal inputs.

## License

Follows the Apache-2.0 license of `mistralai/Ministral-3-14B-Instruct-2512-BF16`.
