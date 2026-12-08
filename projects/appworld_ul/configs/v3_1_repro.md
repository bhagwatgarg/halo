# AppWorld-UL v3.1 Reproducibility Note

This note records the exact data-build command for `sft_v3_1_instruct`, the gated-decay rescoring and filtering command for `grpo_v3_1_compiled_gated`, and the index of v3.1 GRPO and OPSD configs tracked in `projects/appworld_ul/configs/`.

## 1. `sft_v3_1_instruct` Dataset Build (`build_train_mix.py`)

`sft_v3_1_instruct` filters and rewrites the 979-row v3 combined SFT mix (`636` `appworld_ul` + `196` `HuggingFaceH4/ultrachat_200k` + `147` `NousResearch/hermes-function-calling-v1`, sha256 `ab057d073723cacc84b39687f1ad961ce2015c88155420b16d10755c7cc458f7`) into the 883-row `sft_v3_1_instruct` mix trained with `sft_v3_a.yaml` (105 steps, `838` train / `45` eval, checkpoint `/mnt/halo/checkpoints/appworld-v3-1-instruct-a/checkpoint-105`, merged to `/mnt/halo/checkpoints/appworld-v3-1-instruct-a-105-merged`).

Exact command:

```bash
python projects/appworld_ul/scripts/build_train_mix.py \
  --from-train-jsonl /path/to/v3_train.jsonl \
  --out /path/to/sft_v3_1_instruct/train.jsonl \
  --tokenizer mistralai/Ministral-3-14B-Instruct-2512-BF16 \
  --think-format angle \
  --max-tokens 20480 \
  --max-turn-tokens 2048 \
  --max-category-ratio compositional=0.15 \
  --ultrachat-max-tokens 0
```

Stage counts and verified artifacts:

- Input: `979` rows (`636` UL, `196` UltraChat, `147` Hermes FC)
- UL hygiene (`normalize_conversation`, max 1 code block per turn): `636 -> 632` (`-4` `ul:empty_visible_assistant_turn`)
- Length + turn cap (`--max-tokens 20480 --max-turn-tokens 2048`): `632 -> 604` (`-28` rows with an assistant turn > 2,048 tokens; max retained UL assistant turn: `2,038` tokens)
- Compositional cap (`compositional=0.15`, seed `42` from `sft_runs.yaml`): `604 -> 540` (`-64` compositional rows; final UL mix: `150` normal, `120` confirmation, `107` underspecified, `82` infeasible, `81` compositional)
- Final output: `883` rows (`540` UL / `77.16%` trained tokens, `196` UltraChat / `16.82%`, `147` Hermes FC / `6.02%`; max rendered row length `14,985` tokens; eval overlap `0`)
- Original `sft_v3_1_instruct/train.jsonl` sha256: `b344ef32d1158a9579674a60f7d56b2d647812468712e9005d1ec9cd6c3a4585`

Reproducibility notes for current `HEAD`:

- `--ultrachat-max-tokens 0` is required on current `HEAD` (after `f5e91d9a`, `--ultrachat-max-tokens` defaults to `1024`, whereas `sft_v3_1_instruct` retained all `196` UltraChat rows without a 1,024-token cap).
- `--compositional-ratio-cap 0.15` is an equivalent alias for `--max-category-ratio compositional=0.15`.
- After `f3b3a406`, `format_sft._cap_category_ratios` prioritizes `causal_two_round` over `multi_gap` when trimming `compositional` rows. Running on `HEAD` produces identical stage counts (`883` rows, `540` UL / `196` UltraChat / `147` Hermes FC) and pillar token shares (`77.16% / 16.82% / 6.02%`), while byte-for-byte sha256 `b344ef32...` corresponds to pre-`f3b3a406` compositional trimming.

## 2. `grpo_v3_1_compiled_gated` Rescoring & Filtering (`rescore_and_filter.py`)

`projects/appworld_ul/scripts/rescore_and_filter.py` applies gated-decay rescoring and deterministic category filtering to the `2,256` compiled on-policy rollouts collected from `appworld-v3-1-instruct-a-105-merged` (`282` tasks × `8` attempts).

Reward formula per rollout:

- Non-passing (`not full_pass`, `not grade.i_tgc`, or truthy `error`): `0.0`
- Passing: `round(max(0.50, min(1.00, 1.0 - 0.10 * num_irrelevant_asks - 0.02 * max(0, num_assistant_turns - 14) - (0.10 if hygiene_fault else 0.0))), 6)`
  - `hygiene_fault` is true if any assistant turn has unbalanced `<think>` tags, zero fenced code blocks, or `len(content) >= 14000`.

Filtering rules:

- Drop degenerate groups (`pstdev(rewards) <= 1e-6`), while keeping `8/8`-passing groups that gain reward variance from gated-decay penalties.
- Exclude `infeasible` tasks by default (`--allowed-categories underspecified normal confirmation compositional`).
- Deterministically cap non-degenerate `compositional` tasks at `22`, stratified by `solve_count` using largest-remainder quotas and `--seed 42`.

Exact command:

```bash
python projects/appworld_ul/scripts/rescore_and_filter.py \
  --rollouts /path/to/grpo_v3_1_instruct_r1/merged/kept_tasks.rollouts.jsonl \
  --tasks /path/to/grpo_v3_1_tasks/tasks.jsonl \
  --out-dir /path/to/grpo_v3_1_compiled_gated \
  --compositional-cap 22 \
  --seed 42 \
  --expected-rollouts 2256
```

Verified output (`grpo_v3_1_compiled_gated`):

- Kept: `94` tasks (`27` underspecified, `23` confirmation, `22` normal, `22` compositional) and `752` rollouts (`469` pass, mean `0.9815`; `283` fail, `0.0000`; `0` duplicates; `0` degenerate groups)
- `kept_tasks.jsonl` sha256: `dd46616ba6e61fb17b30997cfe22704775935b76ab352bc851275a1e0df425b9`
- `kept_tasks.rollouts.jsonl` sha256: `ded36cb06c1a4a3518519d938bda0899452e848e73668f775919d63bba3d7cd1`

## 3. v3.1 GRPO & OPSD Config Index

All configs live directly in `projects/appworld_ul/configs/` (1x B200, Ministral-3-14B BF16 rsLoRA `r=32`, `alpha=32`, language-model projections only, `grad_accum=8`, `seed=42`).

| Config | Method | Base Checkpoint | Objective / Advantage | `kl_beta` | LR | Scheduler | Epochs | Save |
|---|---|---|---|---:|---:|---|---:|---|
| `grpo_v3_1_instruct_r1.yaml` | Offline GRPO | `appworld-v3-1-instruct-a-105-merged` | DAPO / `quantile_uniform` | `0.02` | `1.0e-5` | `constant_with_warmup` | `1.0` | steps (`78`) |
| `grpo_v3_1_instruct_r2.yaml` | Offline GRPO | `appworld-v3-1-instruct-a-105-merged` | DAPO / `z_norm` | `0.04` | `5.0e-6` | `constant_with_warmup` | `1.0` | epoch |
| `grpo_v3_1_compiled_gated.yaml` | Offline GRPO | `appworld-v3-1-instruct-a-105-merged` | DAPO / `z_norm` | `0.04` | `5.0e-6` | `constant_with_warmup` | `1.0` | epoch |
| `grpo_v3_1_compiled_gated_2ep.yaml` | Offline GRPO | `appworld-v3-1-instruct-a-105-merged` | DAPO / `z_norm` | `0.04` | `5.0e-6` | `cosine` | `2.0` | steps (`94`) |
| `grpo_v3_1_real_only_gated.yaml` | Offline GRPO | `appworld-v3-1-instruct-a-105-merged` | DAPO / `z_norm` | `0.04` | `5.0e-6` | `constant_with_warmup` | `1.0` | epoch |
| `grpo_v3_1_hybrid_gated.yaml` | Offline GRPO | `appworld-v3-1-instruct-a-105-merged` | DAPO / `z_norm` | `0.04` | `5.0e-6` | `constant_with_warmup` | `1.0` | epoch |
| `grpo_v3_1_strict_pooled_gated.yaml` | Offline GRPO | `appworld-v3-1-instruct-a-105-merged` | DAPO / `z_norm` | `0.04` | `5.0e-6` | `cosine` | `1.0` | steps (`110`) |
| `grpo_v3_1_strict_clean_v2.yaml` | Offline GRPO | `appworld-v3-1-instruct-a-105-merged` | DAPO / `z_norm` | `0.05` | `4.0e-6` | `cosine` | `1.0` | steps (`83`) |
| `grpo_v3_1_strict_clean_v3.yaml` | Offline GRPO | `appworld-v3-1-instruct-a-105-merged` | DAPO / `z_norm` | `0.05` | `4.0e-6` | `cosine` | `1.0` | steps (`84`) |
| `opsd_v3_1_instruct.yaml` | Offline OPSD | `appworld-v3-1-instruct-a-105-merged` | `reverse_kl`, `hint_turn: first`, `sft_loss_coef: 0.0` | `0.0` | `5.0e-6` | `cosine_with_min_lr` | `1.0` | steps (`50`) |
| `opsd_v3_1_compiled_gated_r1.yaml` | Offline OPSD | `grpo-v3-1-compiled-gated-94-merged` | `reverse_kl`, `hint_turn: first`, `sft_loss_coef: 0.0` | `0.0` | `3.0e-6` | `cosine_with_min_lr` | `1.0` | steps (`13`) |
