---
license: apache-2.0
language:
- en
tags:
- white-circle-halo-competition
- halo
- evaluation
- tool-use
- appworld-ul
pretty_name: AppWorld-UL Halo evaluation data and results
---

# AppWorld-UL Halo evaluation data and results

This dataset was made for the **White Circle Halo Competition** (`ft-mistral` track). It holds the evaluation tasks that score [`livingweights/ministral-3-14b-appworld-ul`](https://huggingface.co/livingweights/ministral-3-14b-appworld-ul), a Ministral-3-14B post-trained with [Halo](https://github.com/whitecircle/halo), and the logs behind every number the submission reports. The training data is in [`livingweights/appworld-ul-halo-train`](https://huggingface.co/datasets/livingweights/appworld-ul-halo-train); none of it comes from AppWorld.

## Evaluation tasks

| File | Tasks | sha256 |
|---|---:|---|
| `v3_2_v3_3/dev_ul_45.jsonl` | 45 tasks in 37 scenarios | `2927799d9157fadfcccbd5a76accd8131a08f0401fd9330a8ec43f5ab4fd0beb` |
| `v3_2_v3_3/test_ul_60.jsonl` | 60 tasks in 60 scenarios | `e52f91526a47b2a18f60a6bf18b1f3eb7c6e1962615994a9404344cfcaa35b31` |

Each row turns one real AppWorld task ([StonyBrookNLP/appworld](https://github.com/StonyBrookNLP/appworld) 0.2.0.dev0, commit `42b5bcf3cd334fee33f0c37c02070a9f5807add5`) into an interaction task: the instruction leaves out details the simulated user knows (`underspecified`), states something the environment makes impossible (`infeasible`), needs the user's confirmation before a destructive write (`confirmation`), combines these (`compositional`), or needs none of it (`normal`). A row holds the base task ID, the perturbed instruction, the user's private knowledge, the confirmation rules, prohibited questions and an AppWorld canary string. `dev_ul_45` was used to develop and tune the method. `test_ul_60` is the held-out test set, never used for training or tuning; its seed-0 results were used once to choose between two final candidates.

The submission's `reproduce_eval.sh` downloads these two files at a pinned revision of this repository and scores a served model on them: interaction-aware task goal completion (I-TGC) counts a task only when the database ends in the goal state and the agent asked for what it needed, confirmed before destructive writes and reported infeasible requests.

## Results

Every run used one H200, the policy served by vLLM 0.32.0 (`--config-format mistral --tokenizer-mode mistral --max-model-len 131072`), temperature 0.6, top-p 0.95, 4,096 tokens per turn, at most 30 turns and 16 parallel episodes, with `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius Token Factory (thinking on) as the simulated user. The decision gate that checks simulated replies was off, except in the base model's `dev_ul_45` seed 0 run, which came from an earlier job (Dec 6) with the gate on (`liquid/d1.3-ultra`, 114 checks, 37 retried replies; its `decision_traces.jsonl` is in the folder) and whose server log was not kept.

| Folder | What it holds |
|---|---|
| `results/rft_v3_8_tgc/<split>_seed<0,1,2>/` | The submitted model on both splits, 3 seeds: `episodes.jsonl` (full conversations and per-task scores), `eval_report.json` (metrics), `usersim_traces.jsonl`, `eval_run.log`; seed 0 also has its own `vllm.log` |
| `results/rft_v3_8_tgc/job_seeds_1_2/` | The server log, smoke test and weight check of the job that ran seeds 1 and 2 |
| `results/rft_v3_8_tgc/summary_3seed.json` | The 3-seed summary written by `projects/appworld_ul/scripts/eval_health.py summarize` |
| `results/base_ministral_3_14b/...` | The same for the base model, `mistralai/Ministral-3-14B-Instruct-2512-BF16` |
| `results/frontier/gpt_5_5/<split>_seed0/` | GPT-5.5 through the same harness, seed 0, the reference the writeup quotes |
| `general/rft_v3_8_tgc/`, `general/base_ministral_3_14b/` | The 200-item general check (IFEval, MMLU, GSM8K and BFCL, 50 each, seed 42: `canary_summary.json`, `canary_results.jsonl`) and UltraChat `test_sft` perplexity over 200 rows (`chat_loss.json`). The base model's `chat_loss.json` also lists checkpoints from an earlier experiment scored in the same job; only its `base` entry is reported |

| Metric (3-seed mean) | Base | Submitted model |
|---|---:|---:|
| Combined 105 tasks I-TGC | 5.08% | 40.00% |
| `dev_ul_45` I-TGC | 6.67% | 57.04% |
| `test_ul_60` I-TGC | 3.89% | 27.22% |

The 630 episodes of base and submitted model have no errors and no loop aborts.

## License

The task rows and logs are released under Apache-2.0. The rows are derived from AppWorld tasks; see the AppWorld repository for the terms of its data.
