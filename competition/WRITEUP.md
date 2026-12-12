# Pure-synthetic multi-stage post-training of Ministral-3-14B for interactive tool use under uncertainty

Team lead: @bhagwatgarg

## What we built and why

Real coding and tool-use agents rarely get complete specifications. A user asks to refund an order without giving the order ID, triggers a destructive write that needs confirmation after inspection, or states an assumption the database contradicts. On 105 real AppWorld tasks augmented with these interactive constraints across `dev_ul_45` and strictly held-out `test_ul_60`, base `mistralai/Ministral-3-14B-Instruct-2512-BF16` achieves 5.08% Interaction-Aware Task Goal Completion across 3 seeds. It asks unnecessary questions on clear tasks at an 80.0% false-positive rate on normal `dev_ul_45` tasks, refuses solvable tasks, or writes unverified state.

We post-trained `Ministral-3-14B-Instruct-2512-BF16` with Halo 1.3.0 using zero AppWorld training tasks. Every training trajectory and RL world comes from a clean-room synthetic SQLite world compiler under `projects/appworld_ul/compiler/` and `datagen/`, mixed with 4-pillar general replay so general capabilities stay intact. Our locked 5-stage champion `rft_v3_8_tgc` lifts combined 3-seed I-TGC from 5.08% to 40.00% across 630 evaluation episodes with zero errored episodes and zero loop aborts, matching `gpt-5.5` at 39.05% single seed with 14B parameters.

## Benchmark setup and blind separation

We evaluate on two frozen AppWorld-UL overlay splits built over held-out AppWorld `dev` and `test_combined` tasks, never AppWorld `train`:

- `dev_ul_45` holds 45 tasks across 37 scenarios covering normal, underspecified, confirmation, infeasible, and compositional workflows. We used `dev_ul_45` for all error analysis, ablations, and checkpoint selection.
- `test_ul_60` holds 60 strictly held-out tasks split into 30 hard, 20 medium, and 10 easy tasks, with file SHA-256 prefix `e52f9152`. We never inspected `test_ul_60` task failures or transcripts to tune prompts, rewards, or data mixes, and report aggregate scores only.

Every episode scores both database state (Task Goal Completion, TGC) and interaction discipline: eliciting missing facts, confirming high-impact actions with inspected evidence before mutating state, avoiding prohibited asks, and preventing collateral damage. **I-TGC** requires passing both the database goal and every interaction check. **I-SGC** requires every task in a multi-task scenario to pass I-TGC.

## Halo extensions

Two small additions to `halo/` spanning 10 files (+313 insertions, -27 deletions over base commit `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`) enabled multi-turn RL and self-distillation without changing stock Halo behavior when unset:

1. Assistant-only multi-turn offline GRPO in `halo/configs/grpo_offline.py`, `halo/data/collators/offline_grpo.py`, and `halo/trainers/grpo/offline/` adds `assistant_message_template`. Setting it to `[/INST]` for Ministral-3 restricts loss and token normalizers to assistant turns while keeping Python REPL outputs and simulated user replies in context with zero loss.
2. Turn-1 privileged-hint masked-think OPSD in `halo/configs/distillation.py`, `halo/data/collators/self_distill.py`, and `halo/trainers/distillation/self_distillation.py` adds `hint_turn: first`, `mask_think_tokens: true`, and `sft_loss_coef: 0.0`. The teacher forward pass receives a leak-free failure diagnosis in the first user turn, and Generalized Jensen-Shannon Divergence with `beta = 0.5` trains only visible code and action tokens while `<think>` spans stay masked to `-100`.

## Method

All five training stages run on 1x H200 (141 GB) or 1x B200 (180 GB) with BF16 rsLoRA (`r = 32`, `alpha = 32`) targeting the 40 language-model decoder layers' attention and MLP projections while freezing the Pixtral vision tower and tied embeddings. Each stage folds its rsLoRA weights cleanly into the BF16 base before the next stage begins. No checkpoint soup or ensemble is used in `rft_v3_8_tgc`.

1. Stage 1 runs Platinum SFT with 4-pillar general replay (`sft_v3_3`). We compiled 72 synthetic multi-app worlds around four domain-agnostic primitives: 2-hop summary-to-detail REST discovery (`list_*` to `get_*`), discovered Round-2 safety confirmation after inspection, cross-app aggregation with CSV blob export, and compound partial infeasibility with ask-first clarification. The training mix holds 3,997 rows: 535 filtered Platinum synthetic traces contributing 61.6% of assistant tokens, plus 3,462 general replay rows across BFCL, GSM8K, MMLU, IFEval, and UltraChat contributing 38.4%. Training ran 1 epoch at learning rate `2e-5` with `max_length = 16384`, dropping over-length rows instead of truncating them.
2. Stage 2 runs concise-think offline GRPO (`grpo_v3_3_r1`). We sampled Pass@8 rollouts across 300 unseen synthetic tasks, kept 168 informative groups with 1/8 to 7/8 pass rates, and enforced a hard zero-reward gate on any rollout with unbalanced `<think>` tags or any turn above 5,000 thinking characters. Training ran 168 steps with `kl_beta = 0.05` and learning rate `4e-6`.
3. Stage 3 runs masked-think Generalized JSD OPSD (`opsd_v3_3_r1_jsd`). RL provides zero gradient on 0/8 failures, so we collected 365 clean failed rollouts across 216 unseen tasks, including all 58 `0/8` failures from Stage 2. We built a leak-free grade-grounded diagnosis hint that strips ground-truth answers and approval labels, and ran 46 steps of Generalized JSD with `beta = 0.5`, `mask_think_tokens = true`, `reference_kl_coef = 0.08`, and learning rate `3e-6`.
4. Stage 4 runs three rounds of mini-online ProRL (`prorl_v3_4_r1` to `r3`). We used three disjoint shards of 60 balanced synthetic tasks for 1,440 live Pass@8 rollouts total, folding the adapter and resetting both the reference policy and AdamW optimizer state after each round with `loss_type = grpo`, `kl_beta = 0.05`, and learning rate `3.5e-6` in rounds 1 and 2 then `3.0e-6` in round 3.
5. Stage 5 runs targeted teacher-RFT on 0/8 hard failures (`rft_v3_8_tgc`). Three rounds of ProRL sharpened interaction habits, yet compressed mean `<think>` length to 254 characters and left hard multi-app database tasks at 0/8. We mined 172 `0/8` synthetic failures, kept 81 spotless `DeepSeek-V4.1-Flash-1017` passes contributing 57.4% of assistant tokens, mixed 990 4-pillar general replay rows contributing 42.6%, and ran 134 gentle SFT steps at learning rate `5e-6`. That pass restored mean `<think>` depth from 254 to 543 characters and lifted blind `test_ul_60` from 16/60 to 19/60 on seed 0.

## Results

### Verified 3-seed headline comparison

Evaluations ran on 1x H200 with vLLM 0.32.0 (`temp = 0.6`, `top_p = 0.95`, `max_tokens = 4096`, `max_turns = 30`, `keep_think_history = true`), using the Nebius `DeepSeek-V4.1-Flash-1017` user simulator across seeds 0, 1, and 2. Zero errored episodes and zero truncated loop aborts occurred across all 630 episodes.

| Split and metric | Base Ministral-3-14B (3-seed mean +/- SD) | `rft_v3_8_tgc` champion (3-seed mean +/- SD) | Delta | `gpt-5.5` reference (seed 0) |
|---|---:|---:|---:|---:|
| Combined 105 tasks I-TGC | 5.08% +/- 2.40% (`[8, 3, 5]/105`) | **40.00% +/- 3.43%** (`[46, 39, 41]/105`) | +34.92pp (7.88x) | 39.05% (`41/105`) |
| Combined 105 tasks TGC | 8.25% | **44.13%** | +35.88pp | 50.48% (`53/105`) |
| `dev_ul_45` I-TGC | 6.67% +/- 2.22% (`[4, 2, 3]/45`) | **57.04% +/- 3.39%** (`[27, 26, 24]/45`) | +50.37pp (8.55x) | 53.33% (`24/45`) |
| `dev_ul_45` I-SGC (37 scenarios) | 7.21% | **62.16%** | +54.95pp | 51.35% (`19/37`) |
| `dev_ul_45` collateral damage (lower is better) | 7.41% | 11.11% | +3.70pp (slowdown) | — |
| Blind `test_ul_60` I-TGC | 3.89% +/- 2.55% (`[4, 1, 2]/60`) | **27.22% +/- 5.09%** (`[19, 13, 17]/60`) | +23.33pp (7.00x) | 28.33% (`17/60`) |
| Blind `test_ul_60` TGC | 6.67% | **32.22%** | +25.55pp | 45.00% (`27/60`) |
| Blind `test_ul_60` collateral damage (lower is better) | 15.56% | **13.33%** | -2.23pp | 11.67% |

### Stage-by-stage progression at seed 0

| Stage | Checkpoint | `dev_ul_45` I-TGC | `dev_ul_45` I-SGC | Blind `test_ul_60` I-TGC | General mean (seed 42) | UltraChat PPL |
|---|---|---:|---:|---:|---:|---:|
| Base | `Ministral-3-14B-Instruct-2512-BF16` | 4/45 (8.9%) | 4/37 (10.8%) | 4/60 (6.7%) | 0.820 | 3.919 |
| Stage 1 | `sft_v3_3` | 20/45 (44.4%) | 20/37 (54.1%) | — | 0.825 | 2.474 |
| Stage 2 | `grpo_v3_3_r1` | 22/45 (48.9%) | 20/37 (54.1%) | — | 0.815 | 2.495 |
| Stage 3 | `opsd_v3_3_r1_jsd` | 23/45 (51.1%) | 19/37 (51.4%) | — | 0.840 | 2.497 |
| Stage 4 | `prorl_v3_4_r3` | 27/45 (60.0%) | 24/37 (64.9%) | 16/60 (26.7%) | 0.815 | 2.485 |
| Stage 5 | **`rft_v3_8_tgc`** | **27/45 (60.0%)** | **25/37 (67.6%)** | **19/60 (31.7%)** | 0.815 | 2.505 |

### General capability preservation and slowdowns

We evaluated all four pillars of `general_canary_v1.json` at seed 42 (50 items each, 200 total) and assistant-token perplexity on 200 held-out `HuggingFaceH4/ultrachat_200k` `test_sft` rows spanning 178,862 tokens, including every regression:

| Benchmark | Base Ministral-3-14B | `rft_v3_8_tgc` | Change |
|---|---:|---:|---:|
| General 4-pillar mean (200 items) | 82.0% | 81.5% | -0.5pp (slowdown) |
| IFEval (50 items) | 64.0% | 74.0% | +10.0pp |
| MMLU (50 items) | 74.0% | 76.0% | +2.0pp |
| GSM8K (50 items) | 94.0% | 82.0% | -12.0pp (slowdown) |
| BFCL tool calling (50 items) | 96.0% | 94.0% | -2.0pp (slowdown) |
| UltraChat `test_sft` perplexity (lower is better) | 3.919 | 2.505 | -1.414 (better) |

### Key ablations and independent replication

Across 49 tracked runs, five causal findings shaped the final recipe:

- Stage 2 RL must precede Stage 3 OPSD. Running masked-think OPSD directly on SFT (`opsd_v3_2_from_sft`) stalled at 18/45 with 6 loop aborts and 1,229-char `<think>` blocks; running concise-think GRPO first (`opsd_v3_2_r1`) reached 22/45 with zero loop aborts and 326-char `<think>`.
- Failure-only OPSD beats anchored OPSD. Adding 30% passing anchors (`opsd_v3_3_r2_anchored`) caused premature `complete_task` stopping and dropped `dev_ul_45` from 23/45 to 15/45.
- RL saturates around round 4 to 5 through `<think>` compression. Both `v3` (`prorl_v3_6_r4` fell from 27/45 to 24/45) and our independent from-base `v4_clean` replication (`Base 4/45 -> sft_v4 18/45 -> v4_prorl_r2 21/45 -> v4_opsd_jsd 22/45 -> v4_opsd_prorl_r1 23/45 -> v4_opsd_prorl_r3 19/45`) hit the same compression cliff near 250 characters of `<think>`. Stage 5 gentle Teacher-RFT fixes that cliff cleanly.
- Turn-level Step-SMPO beats full-trajectory SMPO. Full-trajectory SMPO (`smpo_v3_11`) dropped to 19/45 from noisy 10k-token negative gradients, whereas turn-level shared-prefix Step-SMPO (`step_smpo_v3_12`) reached 56.30% +/- 2.57% on 3-seed `dev_ul_45` and 38.10% +/- 0.95% combined, placing second behind `rft_v3_8_tgc` at 40.00%.
- Base Ministral-3 refused 43.3% of normal `dev_ul_45` tasks without writing state, which kept its `dev_ul_45` collateral damage low at 7.41%. `rft_v3_8_tgc` cut normal false-positive refusals to 3.3%, lifting `dev_ul_45` collateral damage to 11.11% while lowering blind `test_ul_60` collateral damage from 15.56% to 13.33%.

## How to reproduce

Run the single-command 3-seed evaluation wrapper from the root of this repository on 1x H200. Each model takes about 25 minutes and writes all environments and outputs under `/tmp`:

```bash
# 1. Post-trained champion
bash projects/appworld_ul/scripts/reproduce_eval.sh \
  --model livingweights/ministral-3-14b-appworld-ul \
  --seeds 0,1,2 --splits dev_ul_45,test_ul_60 \
  --output-dir /tmp/appworld_ul_repro_champ --report_to=none

# 2. Untrained base model
bash projects/appworld_ul/scripts/reproduce_eval.sh \
  --model mistralai/Ministral-3-14B-Instruct-2512-BF16 \
  --seeds 0,1,2 --splits dev_ul_45,test_ul_60 \
  --output-dir /tmp/appworld_ul_repro_base --report_to=none
```

Pass `--user-sim-provider nebius` with `NEBIUS_API_KEY` for exact parity with our `DeepSeek-V4.1-Flash-1017` user simulator; by default with zero API keys, `reproduce_eval.sh` launches a fixed local `Qwen/Qwen3.8-27B-FP8` user-simulator server on port 8001 with `--no-decision-gate-turns` so base and candidate models are scored by the exact same user simulator. Add `--run-general` to include the 200-item general canary and UltraChat perplexity check. Full training scripts and stage recipes live in `projects/appworld_ul/CHAMPION_RECIPE_GUIDE.md` and `projects/appworld_ul/scripts/champion_recipe/`.

## Third-party materials

- Base model: `mistralai/Ministral-3-14B-Instruct-2512-BF16`, Apache-2.0
- Framework: White Circle Halo 1.3.0, `whitecircle/halo`, base commit `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`
- Evaluation environment: AppWorld 0.2.0.dev0, `StonyBrookNLP/appworld`, pinned commit `42b5bcf3cd334fee33f0c37c02070a9f5807add5`, Apache-2.0
- General replay and perplexity datasets: `HuggingFaceH4/ultrachat_200k` under MIT at revision `8049631c405ae6576f93f445c6b8166f76f5505a`, `NousResearch/hermes-function-calling-v1` under Apache-2.0, plus public IFEval, MMLU, GSM8K, and BFCL items pinned in `projects/appworld_ul/configs/general_canary_sources.yaml`
- Synthetic teacher and user-simulator models: `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius, `deepseek-ai/DeepSeek-V4-Pro-0813` and `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast` on Baseten, and `liquid/d1.3-ultra` on OpenRouter

## Platforms used

Every partner platform listed in `partner_tracks` ran load-bearing parts of our pipeline:

- **Nebius Token Factory (`nebius`):** Primary inference engine for our synthetic world compiler, task planner, Platinum teacher rollouts with `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`$33.48` for the 72-world Stage 1 `sft_v3_3` pool, `$3.54` for Stage 5 `rft_v3_8_tgc` hard-failure recovery, `$0.52` for `step_smpo_v3_12` turn pairs), and the knowledge-bounded user simulator across training rollouts and official 3-seed evaluations at about `$0.05` per 60-task split.
- **Modal (`modal`):** Ran Stage 1 through Stage 3 Halo 1.3.0 training on `1x B200` covering `sft_v3_1` through `sft_v3_3`, `grpo_v3_2`, `grpo_v3_3_r1`, `opsd_v3_2`, and `opsd_v3_3_r1_jsd`, paired with `1x H100` vLLM evaluation servers and preemption-resumable parallel CPU AppWorld worker containers in `projects/appworld_ul/scripts/modal_train_and_eval.py` and `modal_cpu_eval.py`.
- **Baseten (`baseten`):** Benchmarked open and frontier reference baselines on the exact same AppWorld-UL harness (`deepseek-ai/DeepSeek-V4-Pro`, `openai/gpt-oss-120b`, `zai-org/GLM-5.4`, `moonshotai/Kimi-K3.1-Pro`), ran the `luffy_pro_v3_19` Phase 0 preflight, and served `DeepSeek-V4.1-Flash-1017-Fast` and `DeepSeek-V4-Pro-0813` teacher rollouts (`$5.02`) for our `v5` ablation suite.
- **OpenRouter (`openrouter`):** Powered the Stage-2 `DecisionGate` with `liquid/d1.3-ultra` via `https://openrouter.ai/api/alpha/decisions` at a `$0.042` per million input tokens cap to verify user-simulator turn fidelity and catch blind mutations before SQLite state changes.
- **Firecrawl (`firecrawl`):** Scraped 25 public enterprise REST API docs and policy runbooks (22 API docs and 3 runbooks, with 3 live credits billed plus 22 cached hits logged in `projects/appworld_ul/configs/domain_blueprints_v1.json`) to ground our synthetic compiler's pagination, authentication, and validation-error schemas.

Additional compute outside `partner_tracks` included HuggingFace Jobs on `1x H200` and `2x H200` (about `$148` of competition credits) for Stage 4 ProRL, Stage 5 `rft_v3_8_tgc`, the `v4_clean` replication, and 3-seed verifications, plus JarvisLabs `1x H200` and `2x H200` grants (`$72.64` across 19 bursts) for Step-SMPO, HINT-SD, ReOPD, and `v5` ablations.
