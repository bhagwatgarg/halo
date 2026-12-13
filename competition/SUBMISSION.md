# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- Category (optimization tracks): none, this is a post-training track
- Reference row (optimization tracks): none
- Best-use tracks: `nebius`, `modal`, `baseten`, `openrouter`, `firecrawl`
- Team lead: `@bhagwatgarg`
- Branch of the public fork that holds the final code: `final-submission-ft-mistral`

## What changed and why

Base `Ministral-3-14B-Instruct-2512-BF16` solves 5.08% of multi-app tool-use tasks when instructions omit parameters, require confirmation before destructive writes, or state infeasible assumptions. We built a pure-synthetic SQLite world compiler under `projects/appworld_ul/` with zero AppWorld training tasks. We also added two options to Halo 1.3.0: `OfflineGRPOConfig.assistant_message_template` computes multi-turn offline GRPO loss on assistant turns alone, and `SelfDistillScriptArguments.{hint_turn, mask_think_tokens, sft_loss_coef}` runs Turn-1 privileged-hint Generalized JSD self-distillation with `<think>` tokens masked out. Training through five Halo stages (`sft_v3_3` -> `grpo_v3_3_r1` -> `opsd_v3_3_r1_jsd` -> `prorl_v3_4_r1..r3` -> `rft_v3_8_tgc`) lifts 3-seed Interaction-Aware Task Goal Completion from 5.08% to 40.00% (7.88x) on 105 real AppWorld-UL tasks: `dev_ul_45` and the held-out test set (test_ul_60), never used for training or tuning; its seed-0 results were used once to choose between two final candidates.

## Result

Combined 105-task I-TGC rose from 5.08% to 40.00%, the mean of 3 seeds. The runs used 1x H200 with vLLM (`temp=0.6`, `top_p=0.95`, `max_tokens=4096`, `max_turns=30`, seeds 0, 1, and 2) and the Nebius `DeepSeek-V4.1-Flash-1017` user simulator, producing 0 errors and 0 loop aborts across 630 episodes. One run differs: the base model's `dev_ul_45` seed 0 was scored earlier with the OpenRouter `liquid/d1.3-ultra` user-reply gate on, on hardware that was not recorded. Every scored run's logs are in [`livingweights/appworld-ul-halo-evals`](https://huggingface.co/datasets/livingweights/appworld-ul-halo-evals), and the score summaries are under `competition/artifacts/`. General canary and UltraChat perplexity ran at seed 42.

- Combined 105 tasks I-TGC, 3-seed mean: 5.08% -> 40.00%; TGC: 8.25% -> 44.13%
- `dev_ul_45` I-TGC, 3-seed mean: 6.67% -> 57.04%; TGC: 10.37% -> 60.00%; I-SGC: 7.21% -> 62.16%
- `dev_ul_45` collateral damage, 3-seed mean, lower is better, slowdown: 7.41% -> 11.11%
- Held-out `test_ul_60` I-TGC, 3-seed mean: 3.89% -> 27.22%; TGC: 6.67% -> 32.22%; collateral: 15.56% -> 13.33%
- General canary mean across 200 items, slowdown: 82.0% -> 81.5% (IFEval 64.0% -> 74.0%, MMLU 74.0% -> 76.0%, GSM8K 94.0% -> 82.0%, BFCL 96.0% -> 94.0%)
- UltraChat `test_sft` perplexity across 200 rows, lower is better: 3.919 -> 2.505

## How to reproduce

Serve the model on 1x H200 in the upstream vLLM image, then score it from the Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) with your own `NEBIUS_API_KEY` for the user simulator:

```bash
docker run --gpus all --ipc=host --network host vllm/vllm-openai@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34 livingweights/ministral-3-14b-appworld-ul --revision 20de203b1127e7fc07c79704590772eb4d62e9d5 --config-format mistral --tokenizer-mode mistral --max-model-len 131072 --gpu-memory-utilization 0.90 --enable-prefix-caching --port 8000
bash projects/appworld_ul/scripts/reproduce_eval.sh --model livingweights/ministral-3-14b-appworld-ul --vllm-url http://127.0.0.1:8000/v1 --user-sim-provider nebius --max-workers 16 --seeds 0,1,2 --splits dev_ul_45,test_ul_60 --output-dir /tmp/appworld_ul_eval --report_to=none
```

For the base model, serve and pass `mistralai/Ministral-3-14B-Instruct-2512-BF16` instead. Scoring takes about an hour for 3 seeds across both splits, plus about 5 minutes to install AppWorld on first use. The eval splits download from `livingweights/appworld-ul-halo-evals` and the training data from [`livingweights/appworld-ul-halo-train`](https://huggingface.co/datasets/livingweights/appworld-ul-halo-train), each at the revision `projects/appworld_ul/hub_repos.py` pins. The published training files are the exact data the model trained on; `projects/appworld_ul/scripts/champion_recipe/README.md` lists each file's builder and commit. The Stage 1 SFT mix cannot be rebuilt byte for byte. If Nebius is down, `--user-sim-provider baseten` with `BASETEN_API_KEY` serves the same user-simulator model from Baseten; you switch to it by hand, and the reported numbers use Nebius. `bash projects/appworld_ul/scripts/champion_recipe/train_chain.sh /tmp/appworld_ul_chain --report_to=none` retrains all five stages from `projects/appworld_ul/configs/champion/`. Stages 2 to 4 need this fork's `halo/` additions (`OfflineGRPOConfig.assistant_message_template` and `SelfDistillScriptArguments.{hint_turn, mask_think_tokens, sft_loss_coef}`), because stock Halo refuses those keys at load.

## What it builds on

- AppWorld 0.2.0.dev0 (`StonyBrookNLP/appworld`, commit `42b5bcf3cd334fee33f0c37c02070a9f5807add5`)
- `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- `HuggingFaceH4/ultrachat_200k` at revision `8049631c405ae6576f93f445c6b8166f76f5505a` and `NousResearch/hermes-function-calling-v1`

## Limits

GSM8K accuracy dropped from 94.0% to 82.0% and BFCL dipped from 96.0% to 94.0% on the 50-item general canary. Collateral damage on `dev_ul_45` rose from 7.41% to 11.11% because the base model aborted 43.3% of normal tasks before writing state. The reported numbers use Nebius `DeepSeek-V4.1-Flash-1017` as the user simulator, so scoring needs `NEBIUS_API_KEY`. Without keys, `--user-sim-provider local_vllm` serves a fixed local `Qwen/Qwen3.8-27B-FP8` user simulator instead; it judges base and candidate alike but is not the reported setup.

## Acknowledgment

- Rules read and accepted by: @bhagwatgarg, 2026-12-07; @lockedin25, 2026-12-06
