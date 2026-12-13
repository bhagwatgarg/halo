---
language:
- en
license: apache-2.0
task_categories:
- text-generation
tags:
- halo
- white-circle-halo-competition
- synthetic-data
- tool-use
- appworld-ul
- multi-turn-rl
---

# AppWorld-UL Pure-Synthetic Training Dataset (`livingweights/appworld-ul-train`)

This dataset was created for the **White Circle Halo Competition** (`ft-mistral` track) to post-train `mistralai/Ministral-3-14B-Instruct-2512-BF16` with **Halo 1.3.0** for interactive multi-app tool use under uncertainty.

## Zero-overlap guarantee

The seven files that train the released model (the Stage 1 to 5 rows below) contain **no AppWorld tasks** and **zero overlap** with the held-out `dev_ul_45` and `test_ul_60` evaluation splits (`livingweights/appworld-ul-evals`). Every multi-app world, SQLite schema, REST API, user knowledge set, and confirmation rule was generated from scratch by our clean-room synthetic compiler (`projects/appworld_ul/compiler/` and `projects/appworld_ul/datagen/`). `audit_zero_overlap` in `projects/appworld_ul/scripts/publish_submission_hf.py` finds no shared task or scenario IDs, no 8-word instruction n-gram overlap and no AppWorld canary strings across those files' 5,696 rows. The ablation files were not audited this way.

## Contents (5-stage champion pipeline `rft_v3_8_tgc`)

| Stage | Path in repo | Rows / Tasks | Description |
|---|---|---:|---|
| Stage 1 SFT | `v3_2_v3_3/sft_v3_3_train_mix/train.jsonl` | 3,997 rows | 535 Platinum synthetic traces (61.6% assistant tokens) + 3,462 4-pillar general replay rows (38.4% assistant tokens) |
| Stage 2 GRPO | `v3_2_v3_3/grpo_v3_3_tasks/all_300.jsonl` & `grpo_v3_3_r1/rows.jsonl` | 300 tasks / 168 groups | Unseen synthetic tasks and Pass@8 on-policy rollouts filtered by the hard `<think>` conciseness gate |
| Stage 3 OPSD | `v3_2_v3_3/opsd_v3_3_r1/opsd_tasks.jsonl` & `rows.jsonl` | 216 tasks / 365 failures | Leak-free failure-only self-distillation rows (including all 58 `0/8` Stage 2 hard failures) |
| Stage 4 ProRL | `v3_2_v3_3/prorl_v3_4/tasks/round_{1,2,3}.jsonl` & `round_{1,2,3}/rows.jsonl` | 3 x 60 tasks | Three disjoint 6-behavior balanced synthetic shards and on-policy Pass@8 rollouts |
| Stage 5 RFT | `v3_2_v3_3/rft_v3_8_tgc_mix.jsonl` | 1,071 rows | 81 spotless Platinum `DeepSeek-V4.1-Flash-1017` recoveries on `0/8` hard failures (57.4% tokens) + 990 general replay rows (42.6% tokens) |

Additional ablation datasets (`sft_v4_mix.jsonl`, `step_smpo_v3_12_pairs.jsonl`, `v5_from_base/`) are included for reproducibility.

## Synthetic generation models and third-party replay sources

- **Synthetic compiler and teacher rollouts:** `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius Token Factory), `liquid/d1.3-ultra` (OpenRouter DecisionGate), plus `deepseek-ai/DeepSeek-V4-Pro-0813` and `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast` (Baseten) for `v5` ablations.
- **API idiom grounding:** 25 public enterprise API docs and policy runbooks scraped with Firecrawl into `projects/appworld_ul/configs/domain_blueprints_v1.json`.
- **General replay sources:**
  - `HuggingFaceH4/ultrachat_200k` (MIT License, pinned revision `8049631c405ae6576f93f445c6b8166f76f5505a`)
  - `NousResearch/hermes-function-calling-v1` (Apache-2.0)
  - `allenai/tulu-3-sft-personas-instruction-following`
  - `openai/gsm8k` (MIT License)

## Usage notes

Models other than `Ministral-3-14B` can reuse the Stage 1 SFT mix, Stage 5 RFT mix, and all compiled task pools directly, but should collect fresh on-policy rollouts for Stages 2, 3, and 4 rather than reusing Ministral-3's on-policy GRPO/OPSD trajectories.
