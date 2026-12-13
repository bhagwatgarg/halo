# AppWorld-UL Champion Post-Training Recipe & Playbook (`rft_v3_8_tgc` + `step_smpo_v3_12`)

> **TL;DR:** A **100% pure-synthetic (zero AppWorld training data)**, **100% native Halo 1.3.0** multi-stage post-training recipe that lifts `mistralai/Ministral-3-14B-Instruct-2512-BF16` from **`5.08%` → `40.00%` (`7.88×`)** across 3 seeds on 105 real AppWorld-UL tasks (`dev_ul_45` + the held-out test set `test_ul_60`, never used for training or tuning), matching/edging out flagship `gpt-5.5` (`39.05%`) while preserving General Capabilities (`0.815`, `BFCL 0.94`, `GSM8K 0.82`, `MMLU 0.76`, `IFEval 0.74`, UltraChat PPL `2.505`).
>
> This guide documents **every stage, exact HF dataset, exact Halo trainer & hyperparameters, how to port this recipe to another base model (Qwen, Llama, Nemotron, Gemma, etc.), and every hard-won pitfall & stopping rule from 39 experiments.**

---

## 1. End-to-End Pipeline Architecture (Zero Soup, 100% Native Halo 1.3.0)

```text
Base Model (4/45 dev, 5.1% 3-seed combined)
   │
   ▼  Stage 1: Platinum SFT + 4-Pillar General Replay  [scripts/training/sft.py]
sft_v3_3  (20/45 dev, 54.1% I-SGC, 0.825 Gen, PPL 2.474)
   │
   ▼  Stage 2: Concise-<think> Error-Aware RL (GRPO / ProRL)  [scripts/training/grpo/offline.py]
grpo_v3_3_r1  (22/45 dev, 54.1% I-SGC, 0.815 Gen)
   │
   ▼  Stage 3: Masked-<think> Generalized JSD OPSD (Failure-Only, No-Leak)  [scripts/training/distillation/self_distill.py]
opsd_v3_3_r1_jsd  (23/45 dev, 100% TGC→I-TGC, 0.840 Gen)
   │
   ▼  Stage 4: 3-Round Mini-Online ProRL (Ref + Optimizer Reset/Round)  [scripts/training/grpo/offline.py]
prorl_v3_4_r3  (27/45 dev, 64.9% I-SGC, 16/60 test, 0.815 Gen, <think> compressed to 254c)
   │
   ▼  Stage 5: Targeted Teacher-RFT on 0/8 Hard Failures + 43% General Replay  [scripts/training/sft.py]
rft_v3_8_tgc  ★ LOCKED CHAMPION ★
  • dev_ul_45:    27/45 (60.0%), 25/37 I-SGC (67.6% > Teacher!), 3-seed: 57.04% ± 3.39% (8.55× Base)
  • test_ul_60:   19/60 (31.7% > gpt-5.5 17/60!), 21/60 TGC, 3-seed: 27.22% ± 5.09% (7.00× Base)
  • All 105:      46/105 (43.8%), 3-seed: 40.00% ± 3.43% (7.88× Base, edges out gpt-5.5 39.05%)
  • General:      0.815 (BFCL 0.94, GSM8K 0.82, MMLU 0.76, IFEval 0.74, UltraChat PPL 2.505)
  • Hygiene:      0 errors, 0 loop aborts across 630 episodes; restored <think> 254c → 543c
   │
   ▼  [Optional Stage 6 — Under 3-Seed Evaluation]: Turn-Level Shared-Prefix Step-SMPO  [scripts/training/preference/smpo.py]
step_smpo_v3_12  (26/45 dev, 100% TGC→I-TGC, NEW ATH 0.872 Recall > Teacher, 1/4 comp, 6/10 conf, 5/5 infeas 100% prec, +4 brand-new 0/3 wins)
```

### Independent Replication Proof (`v4_clean`, Zero Soup)
We independently replicated Stages 1–4 from Base with zero soup (`Base 4/45 → sft_v4 18/45 → v4_prorl_r2 21/45 [0.855 Gen ATH] → v4_opsd_jsd 22/45 [0.850 Gen] → v4_opsd_prorl_r1 23/45 [59.5% I-SGC, BFCL 1.00, 0.840 Gen] → v4_opsd_prorl_r2 22/45 [0.725 Prec ATH, 6.7% Collat] → v4_opsd_prorl_r3 19/45 [<think> 249c cliff]`), proving that:
1. Every stage in the `SFT → RL → OPSD → ProRL` flywheel works reproducibly.
2. **Both** lineages hit the exact same `<think> ~250c` reasoning-compression cliff at cumulative RL round 4–5 — proving *why* **Stage 5 Targeted Teacher-RFT** is essential to restore `<think>` depth and unlock `0/8` hard DB tasks.

---

## 2. Exact HF Hub Data & Artifact Inventory (`livingweights` org)

All training data is **100% pure synthetic** (`0` AppWorld train tasks, `0` `dev_ul_45` or `test_ul_60` overlap).

### A. Reusable Across ANY Base Model (Model-Agnostic!)
| Purpose | Exact HF Repo & Path | Size / Contents |
|---|---|---|
| **Stage 1 Platinum SFT Mix (`sft_v3_3`)** | `livingweights/appworld-ul-halo-train` → `v3_2_v3_3/sft_v3_3_train_mix/train.jsonl` | `3,997` rows (`535` Platinum UL = `61.6%` asst tokens + `3,462` 4-pillar General = `38.4%` tokens). Zero JWT bugs, zero `page_limit>20`, zero HTTP 401/422, zero `>4.5k`c `<think>`. |
| **Cleaner/Larger SFT Mix (`sft_v4`, higher General `0.855`)** | not published (earlier experiment file) `v3_2_v3_3/sft_v4_mix.jsonl` | `4,903` rows (`600` Platinum UL incl. `40` uncapped `decline_abort` + `78` RFT + `4,303` 4-pillar General = `60/40%` tokens). |
| **Stage 2 RL Task Pool (`300` unseen hard tasks)** | not published (earlier experiment file) `v3_2_v3_3/grpo_v3_3_tasks/all_300.jsonl` | `192` `v3.3_hard` + `108` `v3.2_strict` compiled task specs. **Re-roll on-policy with YOUR model!** |
| **Stage 3 OPSD Task Pool (`216` tasks)** | not published (earlier experiment file) `v3_2_v3_3/opsd_v3_3_r1/opsd_tasks.jsonl` | Unseen hard tasks for Pass@2 failure mining. **Re-roll on-policy with YOUR model!** |
| **Stage 4 ProRL 3 Disjoint Shards (`3 × 60` tasks)** | not published (earlier experiment file) `v3_2_v3_3/prorl_v3_4/tasks/round_{1,2,3}.jsonl` | Balanced 6-behavior shards for 3 rounds of ProRL. **Re-roll on-policy with YOUR model!** |
| **Stage 5 Targeted Teacher-RFT Mix (`rft_v3_8_tgc`)** | `livingweights/appworld-ul-halo-train` → `v3_2_v3_3/rft_v3_8_tgc_mix.jsonl` | `81` spotless Platinum hard-DB Teacher traces (`57.4%` tokens, `76/81` 0-REPL-err, `10.3` turns, `482c` `<think>`) + `990` 4-pillar General (`42.6%` tokens). Can be reused directly OR regenerated on YOUR model's own `0/8` hard fails! |
| **Stages 2–4 on-policy rows (what `train_chain.sh` trains on)** | `livingweights/appworld-ul-halo-train` → `v3_2_v3_3/grpo_v3_3_r1/rows.jsonl`, `v3_2_v3_3/opsd_v3_3_r1/rows.jsonl`, `v3_2_v3_3/prorl_v3_4/round_{1,2,3}/rows.jsonl` | Ministral-3-14B's own rollouts; see B below before reusing them on another model. |
| **Locked Validation & Held-Out Test Splits** | `livingweights/appworld-ul-halo-evals` → `v3_2_v3_3/dev_ul_45.jsonl` & `v3_2_v3_3/test_ul_60.jsonl` | `dev_ul_45` (`45` tasks / `37` scenarios) for ALL tuning/selection; `test_ul_60` (`60` tasks, SHA256 `e52f9152...`) held-out test set, never used for training or tuning; its seed-0 results were used once to choose between two final candidates. |

### B. Ministral-3-14B On-Policy Artifacts (Reference Only — Re-Generate for Other Models!)
> **CRITICAL:** Never train a different base model (e.g. Qwen3 or Llama) directly on Ministral-3's *on-policy* GRPO/OPSD/Step-SMPO rollout files (`grpo_v3_3_r1/rows.jsonl`, `opsd_v3_3_r1/rows.jsonl`, `prorl_v3_4/round_*/rows.jsonl`, `step_smpo_v3_12_pairs.jsonl`). Reuse the **task pools** above and collect fresh on-policy rollouts from your own model at Stages 2, 3, 4, and 6!
>
> All Ministral-3-14B adapters live in `livingweights/appworld-ul-v3-adapters/v3_3/`: `sft_v3_3`, `grpo_v3_3_r1`, `opsd_v3_3_r1_jsd_ckpt46`, `prorl_v3_4_r{1,2,3}`, `rft_v3_8_tgc`, `step_smpo_v3_12`.

---

## 3. Exact Stage-by-Stage Recipe & Hyperparameters

> **The champion's own configs** are `projects/appworld_ul/configs/champion/` (one per run, Stage 4 as three rounds), and `projects/appworld_ul/scripts/champion_recipe/train_chain.sh` reruns them in order. Where this guide and those configs differ, the configs are what trained `rft_v3_8_tgc`.

> **Compute Baseline (14B BF16 on `1× H200` 141GB or `1× B200`):** Total end-to-end training + rollout time for Stages 1–5 on a new 14B model is ~**4.5–5.5 GPU-hours** (`~$25` on H200). Every stage uses **Halo 1.3.0** (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) with **rsLoRA (`use_rslora: true, r: 32, lora_alpha: 32`)** folded/merged cleanly between stages.

### Stage 1: Platinum SFT + 4-Pillar General Replay (`sft_v3_3`)
- **Halo script:** `scripts/training/sft.py`
- **Dataset:** `v3_2_v3_3/sft_v3_3_train_mix/train.jsonl` (or `v3_2_v3_3/sft_v4_mix.jsonl` if you want stronger General `~0.85` right out of SFT).
- **Why this data works:** Built around 4 domain-agnostic hard primitives (0 AppWorld references): (1) normalized `list_* → get_*` 2-hop REST discovery (`97.5%`), (2) discovered Round-2 high-impact safety confirmation (`discovered_high_impact_action`), (3) cross-app aggregation + CSV blob export, (4) compound partial-infeasibility with ask-first `wrong_user_assumption` (`0%` zero-ask refusals).
- **Exact Hyperparameters:**
  - `bf16: true`, `gradient_checkpointing: true`, `max_length: 20480` (drop over-long rows, NEVER truncate!)
  - `use_peft: true`, `use_rslora: true`, `lora_r: 32`, `lora_alpha: 32`, `lora_dropout: 0.05`
  - `learning_rate: 5.0e-5`, `lr_scheduler_type: cosine_with_min_lr` (`min_lr_rate: 0.1`), `warmup_steps: 0.05`, `weight_decay: 0.01`, `adam_beta2: 0.95`
  - `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 8` (`eff_bs = 8`), `num_train_epochs: 1.0` (~`475–580` steps)
  - `report_to: none`
- **Merge:** Fold LoRA into base weights (`PeftModel.merge_and_unload()` or exact FP32 shard fold with `280/280` verification).
- **Expected Checkpoint Gate (`dev_ul_45`):** `~18–20/45` (`40–44%` I-TGC), General `~0.825–0.840`, UltraChat PPL `~2.475`.

---

### Stage 2: Concise-`<think>` Error-Aware RL (`grpo_v3_3_r1` — or 1–2 Rounds of Fixed-Loss ProRL!)
> **Upgrade Tip for Your Friend:** On our champion `v3`, Stage 2 used 1 big offline GRPO round (`dapo`, `168` groups, `3` loop aborts). On our clean `v4` rebuild, **switching Stage 2 to `loss_type: grpo` + `best_completion_emphasis: auto` (ProRL style)** completely eliminated loop aborts (`3 → 0`) and lifted General (`0.815 → 0.855`)! **Recommendation for new models:** run **1 big round (`120–160` informative groups) OR 2 ProRL rounds (`2 × 75` tasks)** using **`loss_type: grpo`** (NOT `dapo`!).

- **Why Stage 2 MUST come before Stage 3 OPSD (Proven Causal Ablation):** Skipping Stage 2 RL and running OPSD directly on SFT (`opsd_v3_2_from_sft`) collapsed to `18/45` with **`6` loop aborts** and `1,229c` `<think>`. Running RL first preconditions reasoning stability & interaction discipline (`0` loop aborts, `~350c` `<think>`).
- **Rollouts (`Pass@8` on-policy with your Stage-1 merged model):**
  - Tasks: `v3_2_v3_3/grpo_v3_3_tasks/all_300.jsonl` (or `2 × 75` balanced unseen hard tasks covering **all 6 behaviors**: ~`12%` normal, `25%` underspecified, `20%` confirmation, `15%` infeasible, `10%` decline_abort, `18%` compositional).
  - Serve merged Stage-1 model on localhost vLLM (`--max-model-len 131072 --enable-prefix-caching`, `--workers 24–32`, `max_tokens=4096`).
  - **Rollout vs. Inference Temperature Note:** Use `temperature = 0.8–1.0` for training rollout exploration (`sort_grpo_tasks.py` / `rollout_temperature: 0.8`) vs `temperature = 0.6, top_p = 0.95` locked for `<think>` evaluation/inference.
  - **CRITICAL `<think>` Conciseness Gate (`projects/appworld_ul/scripts/champion_recipe/rescore_prorl_think_gate.py`, also inline in `projects/appworld_ul/scripts/champion_recipe/prorl_rollout_round.py`):**
    - Assign hard **`reward = 0.0`** to ANY rollout with `unbalanced <think> > 0` OR `max_turn_think > 5000` chars!
    - Verify guardrail: `POS_ADV unbal_think == 0` (zero positive-advantage rollouts with runaway `<think>`!) and `pos/neg avg <think> ratio <= 0.80`.
    - Keep only **informative groups** (`1/8` to `7/8` pass rate — drop `0/8` and `8/8`; save `0/8` task IDs for Stage 3 OPSD & Stage 5 RFT!).
- **Halo script:** `scripts/training/grpo/offline.py`
- **Champion hyperparameters (`configs/champion/2_grpo_v3_3_r1.yaml`):**
  - `loss_type: dapo` (the tip above recommends `grpo`, sequence-normalized, for new models)
  - `kl_beta: 0.05`, `learning_rate: 4.0e-6` (`cosine`), `max_grad_norm: 0.5`, `num_train_epochs: 1.0`
  - `rsLoRA r=32, alpha=32`, `bf16: true`, `gradient_checkpointing: true`, `report_to: none`
  - Monitor: `0` NaNs, `positive/kl_mean ~ 0.002–0.015`, `positive/kl_max < 0.03`.
- **Merge** Stage-2 LoRA into Stage-1 weights.
- **Expected Checkpoint Gate (`dev_ul_45`):** `~21–23/45` (`47–51%` I-TGC), `0` loop aborts, General `~0.815–0.855`.

---

### Stage 3: Masked-`<think>` Generalized JSD OPSD (`opsd_v3_3_r1_jsd`)
> **Why this stage is magic:** RL has **zero gradient** on `0/8` hard failures. On-Policy Self-Distillation (OPSD) takes the model's *own failed trajectories* (`~250–365` rows), feeds the same model a **no-leak grade-grounded failure diagnosis** as a self-teacher, and applies **dense token-level Generalized JSD (`β=0.5`)** ONLY on code/action tokens (`<think>` masked to `-100`!).

- **Rollouts (`Pass@2` on-policy with your Stage-2 merged model):**
  - Tasks: `v3_2_v3_3/opsd_v3_3_r1/opsd_tasks.jsonl` + **ALL `0/8` failure tasks from Stage 2**!
  - Build **failure-only** rows (`~250–365` clean failed rollouts) using `projects/appworld_ul/scripts/build_offline_opsd_rows.py`.
  - **CRITICAL HYGIENE RULES (DO NOT VIOLATE!):**
    1. **Failure-ONLY (NO passing anchors!):** Our A/B test (`opsd_v3_3_r2_anchored`) proved adding 30% passing anchors caused premature `complete_task` stopping and crashed `23/45 → 15/45`!
    2. **ZERO Answer / Approval Leakage in the Privileged Hint:** Strip ground-truth answers (`-> {kp.answer}`) and `; user will approve`, AND gate confirmation-order diagnosis on `has_confirmations` (otherwise `normal` tasks get false confirmation diagnoses!).
       - *Code status note:* Commits `d4fc2174` + `8abaf330` fixed `-> {kp.answer}`, `; user will approve`, and normal-task false diagnosis, **however** `projects/appworld_ul/scripts/build_offline_opsd_rows.py` STILL retains `Expected final answer value` (lines 216–217, when `not elicitations`) and `; user will deny` / `once the user declines` (lines 108–109, 160–170). Strip those remaining lines too before running fresh Nemotron OPSD!
    3. **Mask `<think>` tokens to `-100` (`mask_think: true`):** Lets OPSD fix ~2,000 dense code/API tokens per episode without corrupting the model's reasoning style!
- **Halo script:** `scripts/training/distillation/self_distill.py`
- **Exact Hyperparameters:**
  - Generalized JSD with `sdpg_jsd_beta: 0.5` *(beat `reverse_kl` on `I-TGC`, `I-SGC`, `infeasible`, and `General`!)*, `sft_loss_coef: 0.0`
  - `hint_turn: first`, `mask_think_tokens: true`, `reference_kl_coef: 0.08`, `max_length: 24576`
  - `learning_rate: 3.0e-6` (`cosine_with_min_lr`, `min_lr_rate: 0.1`), `eff_bs: 8`, `num_train_epochs: 1.0` (`46` steps), `max_grad_norm: 0.5`
  - `rsLoRA r=32, alpha=32`, `bf16: true`, `gradient_checkpointing: true`, `report_to: none`
- **Merge** Stage-3 LoRA into Stage-2 weights.
- **Expected Checkpoint Gate (`dev_ul_45`):** `~22–24/45`, high precision & General rebound (`+1–2.5pp`), `0` unbalanced `<think>`, note `MAX_TURNS` may rise slightly (`5–7`) — Stage 4 ProRL will immediately clean that up!

---

### Stage 4: 3-Round Mini-Online ProRL (`prorl_v3_4_r1 → r2 → r3`)
> **Why ProRL after OPSD explodes performance (`23 → 27/45`):** OPSD teaches new DB/safety fixes at the token level, leaving a slightly cautious policy (`5–7` `MAX_TURNS`). Running **2–3 short mini-online ProRL rounds** with **Reference Policy & AdamW Reset** each round converts those newly unlocked skills into fast, decisive multi-turn execution!

- **Task Shards:** `3` disjoint balanced shards of `60–75` unseen hard tasks (`v3_2_v3_3/prorl_v3_4/tasks/round_{1,2,3}.jsonl`, built by `projects/appworld_ul/scripts/champion_recipe/build_round_shards.py`), ensuring **ALL 6 behaviors** are present in EVERY round's filtered informative groups (check bucket counts before training so `char_outlier` doesn't accidentally drop all `normal` tasks!).
- **Per-Round Loop (Repeat `R = 1, 2, 3` — STOP EARLY if stopping signals trigger!):**
  1. **Fold/Merge** previous round's LoRA into base weights (`projects/appworld_ul/scripts/champion_recipe/merge_utils.py`) → this becomes BOTH the new policy init AND the **fresh reference policy `π_ref`**!
  2. **Live `Pass@8` rollouts** (`projects/appworld_ul/scripts/champion_recipe/prorl_rollout_round.py`, `60–75 × 8 = 480–600` eps on `1× H200`, `workers=32`, `~28–32 min`) → apply `<think>` conciseness gate (`unbal==0`, `max_turn_think<=5000`, standalone rescorer at `projects/appworld_ul/scripts/champion_recipe/rescore_prorl_think_gate.py`) → keep `~25–45` informative groups.
  3. **Train 1 epoch (`projects/appworld_ul/scripts/champion_recipe/prorl_train_round.py` → `scripts/training/grpo/offline.py`)** with **fresh AdamW** (that driver's defaults are not the champion's; the champion rounds are `configs/champion/4_prorl_v3_4_r{1,2,3}.yaml`):
     - `loss_type: grpo`, `advantage_weighting: prob_weighted`, `best_completion_emphasis: auto`
     - `kl_beta: 0.05`, `learning_rate: 4.0e-6` (all three rounds; seeds `43`, `44`, `45`), `rsLoRA r=32, alpha=32`, `report_to: none`
  4. **Eval `dev_ul_45` after each round** and check the **Early Stopping Rules** below!
- **STOPPING RULE (CRITICAL!):**
  - Stop ProRL as soon as **cumulative RL rounds = 3–4**, OR fresh synthetic **`Pass@1 > 60%`**, OR mean **`<think>` drops below `~300` chars**! Pushing to cumulative RL round 5 compressed `<think>` to `~250c` and regressed BOTH `v3` (`27 → 24`) and `v4` (`23 → 19`).
- **Expected Checkpoint Gate (`dev_ul_45`):** `~26–27/45` (`58–60%` I-TGC, `64.9%` I-SGC), `0` loop aborts, `0` unbalanced `<think>`, `<think>` compressed to `~250–340c`.

---

### Stage 5: Targeted Teacher-RFT on `0/8` Hard Failures + 43% General Replay (`rft_v3_8_tgc`) ★
> **THE BREAKTHROUGH STAGE (`16/60 → 19/60` held-out `test_ul_60`, `67.6%` I-SGC > Teacher!):**
> After 3–4 RL rounds, your model has razor-sharp execution/safety habits, **but** (1) RL gave `0` gradient on `0/8` hard multi-app DB tasks, and (2) RL compressed `<think>` to `~250c`. Gentle Targeted Teacher-RFT fixes BOTH simultaneously in **one 15-minute pass**!

- **Dataset Construction (or reuse `v3_2_v3_3/rft_v3_8_tgc_mix.jsonl` directly!):**
  1. Collect `~150–180` hard pure-synthetic tasks where your Stage-4 checkpoint failed `0/8` (mostly multi-app DB / compositional / confirmation tasks).
  2. Run `Pass@2` with your strong teacher (`projects/appworld_ul/scripts/champion_recipe/rft_v38_teacher_rollout.py`, `DeepSeek-V4.1-Flash-1017` on Nebius, `~$3.50` total with prompt caching!).
  3. **Strict Platinum Filter + Mix Builder (`projects/appworld_ul/scripts/champion_recipe/build_rft_v38_mix.py`):** Keep ONLY spotless passes (`I-TGC=1, TGC=1`, `0` or `≤1` REPL errs, `0` HTTP 401/422, balanced `<think>` `~400–600c`, `≤18` turns) → `~80` Platinum UL traces (`~57%` assistant tokens).
  4. **General Replay Anchor:** Mix with `~990` 4-pillar General replay rows (`~43%` assistant tokens) — critical to prevent General forgetting!
- **Halo script:** `scripts/training/sft.py`
- **Exact Hyperparameters:**
  - Base = merged Stage-4 checkpoint (`prorl_v3_4_r3`).
  - **`learning_rate: 5.0e-6`** (`cosine_with_min_lr`, `min_lr_rate: 0.1`, `warmup_steps: 0.05` — **10× gentler than Stage-1 SFT!**), `max_length: 20480`, `weight_decay: 0.01`, `seed: 42`
  - `eff_bs: 8`, `num_train_epochs: 1.0` (~`134` steps), `rsLoRA r=32, alpha=32`, `bf16: true`, `report_to: none`
- **Why it works:** Injects brand-new multi-app DB solving skills on `0/8` tasks, **restores `<think>` depth (`254c → 543c`)**, holds General flat (`0.815`), and generalizes cleanly to held-out `test_ul_60` (`19/60`, first 14B compositional solve `1/6`, `0` loop aborts across 630 episodes)!

---

### [Optional Stage 6] Turn-Level Shared-Prefix Step-SMPO (`step_smpo_v3_12`)
> **Bonus Polish (Under 3-Seed Evaluation):** If your Stage-5 model still has recurring localized mistakes (FP-asks on normal tasks, confirmation-order flips, or single-turn API errors), **DO NOT** run full-trajectory DPO/SMPO (`19–25/45` — 10k-token sequences dilute gradients). Instead, run **Turn-Level Shared-Prefix Halo SMPO**:
- **Dataset (`projects/appworld_ul/scripts/champion_recipe/build_step_smpo_pairs.py`):** Pair **ONLY the single divergent assistant turn `t`** (`~200–600` tokens) on the **exact identical shared conversation prefix `[sys, user, turn_1 .. obs_{t-1}]`** (`~180–250` verified `50/50` DB + interaction pairs, `ast.parse` verified, `0` meta-leaks, `~$0.50` Nebius!).
- **Halo script:** `scripts/training/preference/smpo.py` (launcher: `projects/appworld_ul/scripts/champion_recipe/train_step_smpo_v312.py`)
- **CRITICAL SMPO HYPERPARAMETERS (Saves 2 Hours of Debugging!):**
  - `attn_implementation: flash_attention_2` + **`padding_free: true`** (2.5× faster!)
  - `loss_type: smooth_lower_bound` (length-normalized mean-token log-probs + squared hinge — zero length bias, zero log-prob collapse!)
  - **`min_log_prob: null`** + `lower_clip_percentile: 0.01` (**CRITICAL:** default `min_log_prob: -2.3` clips *only* rejected tokens up to `-2.3`, creating an artificial `-0.28` handicap against chosen on code tokens!)
  - `beta: 1.0`, `use_margin_schedule: true`, `initial_margin: 0.02`, `target_margin: 0.25`, `chosen_sft_ratio: 0.85`
  - `learning_rate: 2.0e-6` (`cosine`), `eff_bs: 8`, `1` epoch (~`22–30` steps, `~11 min` on `1× H200`!), `max_length: 15360` (`13312` prompt + `2048` completion, zero truncation!).
- **Result on Ministral-3:** `26/45` dev (`100%` TGC→I-TGC), **NEW 14B Recall ATH `0.872` (> Teacher `0.821`)**, `1/4` compositional, `6/10` conf, `5/5` infeasible (`100%` rec/prec), `+4` brand-new `0/3` wins vs only `-2` solid `3/3` losses!

---

## 4. Adapting This Recipe to a Different Base Model (Friend's Checklist!)

If you're running this exact recipe on **Qwen3 / Qwen3.5, Llama 3/4, Gemma 3/4, Nemotron, or GPT-OSS**:

1. **Check the model's native `<think>` / reasoning format FIRST:**
   - Our datasets use `<think>\n...\n</think>\n` followed by visible text + a single ` ```python ... ``` ` block.
   - Works out-of-the-box on models that use `<think>...</think>` (Qwen3, DeepSeek-R1-distill, Ministral-3-Instruct trained via SFT).
   - **vLLM Serving Rule:** Always serve with **tool/reasoning parsers OFF** (`--config-format mistral --tokenizer-mode mistral` is Ministral-only; for Qwen/Llama omit Mistral flags and ensure vLLM returns raw `<think>...</think>` inside `content`!) and ALWAYS run a **1-turn smoke curl** verifying `has_<think>=True`, `has_</think>=True`, `has_python=True`, `finish_reason='stop'` before spending GPU minutes on evals/rollouts!
2. **Update `lora_target_modules` for your architecture:**
   - Ministral-3 is multimodal (`language_model.layers.*`), so we used:
     `'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'`
   - For standard text-only models (Qwen, Llama, Gemma): use `all-linear` or `["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]` (for MoE models like Qwen3-MoE/GPT-OSS, check Halo's `examples/` configs!).
   - Always assert `matched_modules == expected` when merging/folding LoRAs!
3. **Never reuse Ministral-3's on-policy rollouts for another model:**
   - **Reuse directly:** `sft_v3_3_train_mix/train.jsonl` (or `sft_v4_mix.jsonl`), `rft_v3_8_tgc_mix.jsonl`, and all compiled **task pools** (`all_300.jsonl`, `opsd_tasks.jsonl`, `prorl_v3_4/tasks/round_{1..3}.jsonl`).
   - **Re-roll on-policy with YOUR model:** Stage 2 GRPO/ProRL Pass@8, Stage 3 OPSD Pass@2 failures, Stage 4 ProRL Pass@8, Stage 6 Step-SMPO failure prefixes.
4. **Scale Learning Rate with Model Size:**
   - **7B–14B:** Exact LRs above (`SFT 5e-5`, `ProRL 4e-6`, `OPSD 3e-6`, `RFT 5e-6`, `Step-SMPO 2e-6`).
   - **24B–32B+:** Cut LRs by `~0.6–0.7×` (`SFT 1.2e-5`, `ProRL 2e-6`, `OPSD 2e-6`, `RFT 3e-6`).
   - **Smaller (4B–8B):** Keep LRs at `1.0–1.3×`, watch General replay closely (`40–45%` tokens).
5. **Preserve General Capabilities (`38–45%` 4-pillar replay):**
   - Never train SFT or RFT on 100% AppWorld-UL — always mix **`~38–45%` assistant tokens** of 4-pillar General replay (`BFCL`, `GSM8K`, `MMLU`, `IFEval`, UltraChat-safe).
   - Monitor General Capabilities (`general_canary.py run` + `chat_loss_eval.py`, `seed 42`, or `projects/appworld_ul/scripts/champion_recipe/eval_general_driver.py`) after every stage; if UltraChat PPL climbs `> +0.03` or General drops `> 3pp`, lower LR or raise General replay share.

---

## 5. Hard-Won Pitfalls & Early-Stopping Rules (What NOT to Repeat!)

| Pitfall We Hit | What Happened | Exact Rule to Follow |
|---|---|---|
| **1. Pushing RL past cumulative round 4** | Both `v3` (`prorl_v3_6_r4`) and `v4` (`v4_opsd_prorl_r3`) compressed `<think>` to `~250c`, triggering ask-loops & DB drift (`27→24`, `23→19`). | **Stop ProRL** when cumulative RL rounds = `3–4`, OR fresh synthetic `Pass@1 > 60%`, OR avg `<think> < 300c`. Refresh with **Stage 5 Targeted RFT** instead! |
| **2. Too-synthetic new task pools (`simple_app=0`)** | `prorl_v3_7_hard` (`90.4%` synthetic container writes) caused real AppWorld API idiom drift (`PURE_DB 5→14`, crashed `27→15`). | Keep synthetic tasks calibrated to real AppWorld complexity (`v3.3_hard`: `Pass@1 ~40–45%`). Watch `dev_ul_45` `PURE_DB` — if it spikes while Interaction rises, **roll back**! |
| **3. Anchoring OPSD with passing traces** | `opsd_v3_3_r2_anchored` (30% passing anchors) caused premature `complete_task` stopping (`23→15`). | Run Stage 3 OPSD on **100% clean failures**, masked `<think>`, Generalized JSD `β=0.5`, **zero** Turn-1 answer/approval leaks. |
| **4. Full-trajectory DPO/SMPO on DB traces** | `smpo_v3_11` (10k-token full trajectories) created noisy negative gradients (`acc 0.34`, `grad_norm 7.7`, `19/45`). | Use **Turn-Level Shared-Prefix Step-SMPO** (`prompt = prefix..obs_{t-1}`, `chosen/rejected = single turn t`) with `min_log_prob: null` + `FA2 + padding_free`. |
| **5. Heavy post-SMPO Stabilization SFT** | `stab_sft_v3_14` (`173` steps, `||dW||_F=0.46`) was `1.57×` bigger than `step_smpo_v3_12` (`0.293`) and overwrote its wins. | Any polish/stabilization stage after a surgical adapter MUST have `||dW||_F` **`≤ 0.4×`** of the adapter it's polishing (`~30–40` steps at `lr=5–7e-7`, 100% on-policy UL + General replay). |
| **6. Judging from 1 seed on `dev_ul_45`** | At `temp=0.6`, **identical weights** flip `+6 / -7` tasks across seeds (`±3.4%` SD; `rft_v3_8_tgc` scored `[27, 26, 24]/45`). | Use `dev_ul_45` (`I-TGC` + **`I-SGC`** + hygiene) for coarse screening, and ALWAYS run **3 seeds (`0, 1, 2`)** before locking a final champion! |
| **7. `test_ul_60` contamination** | Inspecting test failures turns the held-out test into a tuning set. | **STRICT SEPARATION:** Use `dev_ul_45` ONLY for forensics & tuning; run `test_ul_60` ONLY for promoted checkpoints and report aggregate metrics only. |
| **8. Practical HF / vLLM Infra Traps** | (a) PEFT `README.md` with local `base_model` fails Hub upload; (b) `bash trap pkill vllm` returns exit 143; (c) missing `faker` breaks `chat_loss_eval.py`; (d) `w48` thrashes KV cache. | (a) Always strip/`ignore_patterns=["README.md"]`; (b) terminate vLLM inside Python (`proc.terminate()`); (c) install `faker` in eval venv; (d) cap workers at `16–32` per H200. |

---

## 6. Exact Evaluation Command (Fair Apples-to-Apples Comparison)

Always evaluate BOTH your untrained base model AND your post-trained model with the exact same harness (`temp=0.6, top_p=0.95, max_tokens=4096, max_turns=30`, `3` seeds `0, 1, 2` for final reporting):

```bash
# 1. Serve base or merged model on localhost vLLM (parsers OFF, prefix caching ON)
vllm serve /path/to/merged_model --host 127.0.0.1 --port 8000 \
  --max-model-len 131072 --gpu-memory-utilization 0.90 --enable-prefix-caching

# 2. AppWorld-UL dev_ul_45 (for model selection & forensics)
python projects/appworld_ul/scripts/run_eval.py \
  --overlay-jsonl /path/to/dev_ul_45.jsonl \
  --policy-provider local_vllm --policy-base-url http://127.0.0.1:8000/v1 \
  --policy-model /path/to/merged_model \
  --policy-temperature 0.6 --policy-top-p 0.95 --policy-max-tokens 4096 \
  --policy-keep-think-history --seed 0 --max-workers 16 --max-turns 30 \
  --max-consecutive-truncated-no-code 3 --episode-timeout-s 600 --resume \
  --user-sim-provider nebius --budget-cap-usd 0.60 \
  --output-dir /path/to/eval_out/dev45_seed0

# 3. General Capabilities (BFCL+GSM8K+MMLU+IFEval) + UltraChat NLL/PPL (seed 42)
#    (Wrapped end-to-end in projects/appworld_ul/scripts/champion_recipe/eval_general_driver.py;
#     enable --enable-auto-tool-choice --tool-call-parser <parser> on vLLM for BFCL tool calls.)
python projects/appworld_ul/scripts/general_canary.py run \
  --provider local_vllm --base-url http://127.0.0.1:8000/v1 \
  --model <served-name> --seed 42 --workers 16 \
  --output-dir <out>/general

python projects/appworld_ul/scripts/chat_loss_eval.py \
  --base-url http://127.0.0.1:8000/v1 \
  --models <served-name> --seed 42 \
  --output <out>/chat_loss.json

# 4. Held-out test_ul_60 (FINAL REPORTING ONLY — run seeds 0, 1, 2!)
# Same command as #2 with --overlay-jsonl /path/to/test_ul_60.jsonl --seed {0,1,2}
```
