# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- Best-use tracks: `nebius`, `modal`, `baseten`, `openrouter`, `firecrawl`
- Team lead: `@bhagwatgarg`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Base `Ministral-3-14B-Instruct-2512-BF16` solves 5.08% of multi-app tool-use tasks when instructions omit parameters, require confirmation before destructive writes, or state infeasible assumptions. We built a pure-synthetic SQLite world compiler under `projects/appworld_ul/` with zero AppWorld training tasks. We also added two options to Halo 1.3.0: `OfflineGRPOConfig.assistant_message_template` computes multi-turn offline GRPO loss on assistant turns alone, and `SelfDistillScriptArguments.{hint_turn, mask_think_tokens, sft_loss_coef}` runs Turn-1 privileged-hint Generalized JSD self-distillation with `<think>` tokens masked out. Training through five Halo stages (`sft_v3_3` -> `grpo_v3_3_r1` -> `opsd_v3_3_r1_jsd` -> `prorl_v3_4_r1..r3` -> `rft_v3_8_tgc`) lifts 3-seed Interaction-Aware Task Goal Completion from 5.08% to 40.00% on 105 real AppWorld-UL tasks. That 7.88x lift matches `gpt-5.5` at 39.05% single seed.

## Result

Combined 105-task I-TGC rose from 5.08% with SD 2.40% to 40.00% with SD 3.43%, a +34.92pp gain across 3 seeds. Every run used 1x H200 with vLLM (`temp=0.6`, `top_p=0.95`, `max_tokens=4096`, `max_turns=30`, seeds 0, 1, and 2) and the Nebius `DeepSeek-V4.1-Flash-1017` user simulator, producing 0 errors and 0 loop aborts across 630 episodes. General canary and UltraChat perplexity ran at seed 42.

- Combined 105 tasks I-TGC, 3-seed mean: 5.08% -> 40.00%; TGC: 8.25% -> 44.13%
- `dev_ul_45` I-TGC, 3-seed mean: 6.67% -> 57.04%; TGC: 10.37% -> 60.00%; I-SGC: 7.21% -> 62.16%
- `dev_ul_45` collateral damage, 3-seed mean, lower is better, slowdown: 7.41% -> 11.11%
- Blind `test_ul_60` I-TGC, 3-seed mean: 3.89% -> 27.22%; TGC: 6.67% -> 32.22%; collateral: 15.56% -> 13.33%
- General canary mean across 200 items, slowdown: 82.0% -> 81.5% (IFEval 64.0% -> 74.0%, MMLU 74.0% -> 76.0%, GSM8K 94.0% -> 82.0%, BFCL 96.0% -> 94.0%)
- UltraChat `test_sft` perplexity across 200 rows, lower is better: 3.919 -> 2.505

## How to reproduce

```bash
bash projects/appworld_ul/scripts/reproduce_eval.sh --model livingweights/ministral-3-14b-appworld-ul --seeds 0,1,2 --splits dev_ul_45,test_ul_60 --output-dir /tmp/appworld_ul_repro --report_to=none
```

This command needs 1x H200 and takes about 25 minutes for 3 seeds across both splits. Run it with `--model mistralai/Ministral-3-14B-Instruct-2512-BF16` for the base model. Retraining Stages 2 to 4 requires this fork's `halo/` additions (`OfflineGRPOConfig.assistant_message_template` and `SelfDistillScriptArguments.{hint_turn, mask_think_tokens, sft_loss_coef}`), because stock Halo refuses those keys at load.

## What it builds on

- AppWorld 0.2.0.dev0 (`StonyBrookNLP/appworld`, commit `42b5bcf3cd334fee33f0c37c02070a9f5807add5`)
- `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- `HuggingFaceH4/ultrachat_200k` at revision `8049631c405ae6576f93f445c6b8166f76f5505a` and `NousResearch/hermes-function-calling-v1`

## Limits

GSM8K accuracy dropped from 94.0% to 82.0% and BFCL dipped from 96.0% to 94.0% on the 50-item general canary. Collateral damage on `dev_ul_45` rose from 7.41% to 11.11% because the base model aborted 43.3% of normal tasks before writing state. Exact headline numbers use `--user-sim-provider nebius` with Nebius `DeepSeek-V4.1-Flash-1017` as the user simulator; by default with zero API keys, `reproduce_eval.sh` launches a fixed local `Qwen/Qwen3.8-27B-FP8` user-sim server on port 8001 with `--no-decision-gate-turns` so base and candidate are judged identically.

## Acknowledgment

- Rules read and accepted by: bhagwatgarg, 2026-12-07; @lockedin25, 2026-12-06
