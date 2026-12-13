---
license: apache-2.0
language:
- en
task_categories:
- text-generation
tags:
- white-circle-halo-competition
- halo
- synthetic
- tool-use
- multi-turn
- appworld-ul
pretty_name: AppWorld-UL Halo training data
size_categories:
- 1K<n<10K
---

# AppWorld-UL Halo training data

This dataset was made for the **White Circle Halo Competition** (`ft-mistral` track). It holds every row that trains [`livingweights/ministral-3-14b-appworld-ul`](https://huggingface.co/livingweights/ministral-3-14b-appworld-ul) from `mistralai/Ministral-3-14B-Instruct-2512-BF16`. Each stage was trained with [Halo](https://github.com/whitecircle/halo) (the competition fork of Halo 1.3.0) as BF16 rsLoRA, and each adapter was folded into the model the next stage starts from.

The repository holds exactly the seven files the training command reads and nothing else:

```bash
bash projects/appworld_ul/scripts/champion_recipe/train_chain.sh WORK_DIR --report_to=none
```

The command downloads these files at a pinned revision of this repository, with the same relative paths, and trains the stage configs in `projects/appworld_ul/configs/champion/`.

## Files

| Stage | File | Rows | Halo trainer | What it is | Rows written by |
|---|---|---:|---|---|---|
| 1 SFT | `v3_2_v3_3/sft_v3_3_train_mix/train.jsonl` | 3,997 | `scripts/training/sft.py` | 535 synthetic multi-turn tool-use episodes plus 3,462 general replay rows (1,583 GSM8K, 1,070 UltraChat, 493 Tulu-3 instruction following, 316 Hermes function calling) | Synthetic episodes: DeepSeek-V4.1-Flash-1017 teacher and user simulator; replay: the public sources below |
| 2 Offline GRPO | `v3_2_v3_3/grpo_v3_3_r1/rows.jsonl` | 168 | `scripts/training/grpo/offline.py` | Groups of 8 on-policy attempts per synthetic task, with their rewards, keeping groups with mixed outcomes | The Stage 1 model (policy), DeepSeek-V4.1-Flash-1017 (user simulator) |
| 3 Self-distillation | `v3_2_v3_3/opsd_v3_3_r1/rows.jsonl` | 365 | `scripts/training/distillation/self_distill.py` | The Stage 2 model's own failed attempts on synthetic tasks, distilled from a copy of the model that sees privileged guidance | The Stage 2 model, DeepSeek-V4.1-Flash-1017 (user simulator) |
| 4 ProRL round 1 | `v3_2_v3_3/prorl_v3_4/round_1/rows.jsonl` | 24 | `scripts/training/grpo/offline.py` | Groups of 8 on-policy attempts on a disjoint shard of synthetic tasks | The Stage 3 model, DeepSeek-V4.1-Flash-1017 (user simulator) |
| 4 ProRL round 2 | `v3_2_v3_3/prorl_v3_4/round_2/rows.jsonl` | 37 | `scripts/training/grpo/offline.py` | The same, on the next shard | The round 1 model, DeepSeek-V4.1-Flash-1017 (user simulator) |
| 4 ProRL round 3 | `v3_2_v3_3/prorl_v3_4/round_3/rows.jsonl` | 34 | `scripts/training/grpo/offline.py` | The same, on the last shard | The round 2 model, DeepSeek-V4.1-Flash-1017 (user simulator) |
| 5 Teacher RFT | `v3_2_v3_3/rft_v3_8_tgc_mix.jsonl` | 1,071 | `scripts/training/sft.py` | 81 teacher episodes on synthetic tasks the Stage 4 model failed 8 of 8 times, plus 990 general replay rows (524 GSM8K, 246 UltraChat, 101 Tulu-3, 119 Hermes) | Episodes: DeepSeek-V4.1-Flash-1017 teacher and user simulator; replay: the public sources below |

SFT rows carry `messages`, `source`, `category`, `task_id`, `world_id` and `tools` (the tool declarations of a function-calling row). Offline GRPO rows carry `prompt`, `completions`, `rewards` and `task_id`. Self-distillation rows carry the failed attempt's `messages`, its `reward` and `answer`, the guidance the teacher copy of the model reads in its first turn and the student does not.

## Builders

The builders are in the submission's fork:

| Stage | File | Builder | Commit |
|---|---|---|---|
| 1 SFT | `v3_2_v3_3/sft_v3_3_train_mix/train.jsonl` | `projects/appworld_ul/scripts/build_train_mix.py --from-train-jsonl` over the synthetic episodes of `build_sft_data.sh` and the public replay | `46888cdd`, read from a temporary folder that was not kept |
| 2 Offline GRPO | `v3_2_v3_3/grpo_v3_3_r1/rows.jsonl` | `projects/appworld_ul/scripts/build_offline_grpo_rows.py` over the Stage 1 model's rollouts | `ef03c959` |
| 3 Self-distillation | `v3_2_v3_3/opsd_v3_3_r1/rows.jsonl` | `projects/appworld_ul/scripts/build_offline_opsd_rows.py` over the Stage 2 model's failed rollouts | `ef03c959` |
| 4 ProRL rounds 1-3 | `v3_2_v3_3/prorl_v3_4/round_{1,2,3}/rows.jsonl` | `build_round_shards.py`, then `prorl_rollout_round.py` (rollouts and the think-gate rescoring) in `scripts/champion_recipe/` | Not recorded: the rows were built on Dec 9 and the scripts were first committed at `18060c73` (Dec 11) |
| 5 Teacher RFT | `v3_2_v3_3/rft_v3_8_tgc_mix.jsonl` | `rft_v38_teacher_rollout.py`, then `build_rft_v38_mix.py` in `scripts/champion_recipe/` | Not recorded: the file was built on Dec 10 and the scripts were first committed at `18060c73` (Dec 11) |

The published files are the exact training data, and `train_chain.sh` trains on them. `build_dataset_all.sh` regenerates the pipeline (the earlier v3 mix), not those bytes. The Stage 1 mix cannot be rebuilt byte for byte, because its input was a temporary folder that was not kept. The builders draw from LLM providers and sample rollouts, so a rerun of any stage makes new rows, not the same file.

## How the data was made

All agent data is synthetic. A clean-room compiler (`projects/appworld_ul/compiler/` and `projects/appworld_ul/datagen/` in the submission's fork) generates multi-app SQLite worlds, their REST APIs, a user with private knowledge and the tasks, and a checker grades each episode on the database state it leaves. No AppWorld task, world or database is in this dataset. AppWorld itself is used only for evaluation, in [`livingweights/appworld-ul-halo-evals`](https://huggingface.co/datasets/livingweights/appworld-ul-halo-evals).

Generator models:

- `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius Token Factory: compiled the worlds and tasks, wrote the teacher episodes of Stages 1 and 5 and played the user in every rollout.
- `liquid/d1.3-ultra` on OpenRouter: the decision gate that checked simulated user replies for disclosures the user should not make, during Stage 1 data generation.
- The policy checkpoints of Stages 1 to 4 (Ministral-3-14B fine-tunes): the on-policy attempts of Stages 2 to 4.

Firecrawl fetched 22 public API documents and 3 policy runbooks that seed the compiler's domain blueprints; no fetched text is in the rows.

## Overlap with the evaluation

The training rows share no task ID, scenario ID or 8-word instruction run with the `dev_ul_45` and `test_ul_60` evaluation splits, and contain no AppWorld canary string. `test_ul_60` was never used for training or tuning; its seed-0 results were used once to choose between two final candidates.

## Licenses

The synthetic rows are released under Apache-2.0. Replay rows keep the license of their source:

| Source | License |
|---|---|
| [`HuggingFaceH4/ultrachat_200k`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (`train_sft`) | MIT |
| [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | Apache-2.0 |
| [`allenai/tulu-3-sft-personas-instruction-following`](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) | ODC-BY-1.0 |
| [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) (`main`, train split) | MIT |
