# AppWorld-UL: Interactive Tool-Use Under Uncertainty & Compiler v2

Clean-room synthetic SQLite world/task compiler (`compiler/`), knowledge-bounded user simulator (`user_sim/`), Halo 1.3.0 `EnvironmentBase` adapter (`halo_env.py`), and strictly held-out AppWorld `dev` overlay evaluator (`appworld_ul/`).

## Provider & Secret Setup

All provider endpoints, role-mapped models, decoding defaults, and reference USD/1M token rates live in `projects/appworld_ul/configs/providers.yaml` (overrideable via `HALO_PROVIDER_CONFIG`, `HALO_LLM_PROVIDER`, and `HALO_LLM_MODEL`).

Secrets are resolved in portable precedence order (never committed or logged):
1. Explicit CLI/function argument (`--api-key`, `api_key=...`)
2. Standard environment variable (e.g., `NEBIUS_API_KEY`, `FIRECRAWL_API_KEY`)
3. Local gitignored `.env` file (see `projects/appworld_ul/.env.example`)
4. Optional `--secrets-dir <dir[:dir2]>` or `$HALO_SECRETS_DIR/<secret_file>` (`.key`, `.env`, or `.toml`; supports colon- or comma-separated multi-directory search paths)

`nebius` is configured with `jarvislabs` (`https://models.jarvislabs.net/v1`) as an automatic HTTP 401/402/403/429/billing failover provider in `configs/providers.yaml`. The evaluation runner (`scripts/run_eval.py`) defaults to the keyless `local_vllm` profile (`http://127.0.0.1:8000/v1` and `http://127.0.0.1:8001/v1`) or deterministic offline `mock` mode so judging requires zero paid API keys.

## Building the datasets

The whole SFT training set, the dataset on the Hub, comes from one command:

```bash
PYTHON=projects/appworld_ul/.venv/bin/python bash projects/appworld_ul/scripts/build_dataset_all.sh --dry-run  # plan and cost
PYTHON=projects/appworld_ul/.venv/bin/python bash projects/appworld_ul/scripts/build_dataset_all.sh
```

## Teammate dataset access

Check out the `work` branch, then load a pinned private-dataset revision:

```python
from datasets import load_dataset
sft = load_dataset("livingweights/appworld-ul-train", "sft", revision="<revision>")
grpo = load_dataset("livingweights/appworld-ul-train", "grpo", revision="<revision>")
```

The answer-format SFT revision regrades answers exactly as AppWorld does (commit `9ab75e09`) and reruns teacher conversations on the same worlds and tasks. The GRPO revision has 282 tasks from fresh worlds with seeds 900000+, generated without a teacher and graded by the deterministic checker. Rebuilding requires each teammate's own Hugging Face token plus `nebius.key` and `openrouter.key` in `~/.config/secrets/halo`; loading the private dataset also requires Hugging Face access.

It reads `configs/sft_runs.yaml`, which lists every build run with its folder, commit, seed, worlds and cost cap, plus the replay and length settings. It runs three steps:
- It runs `build_sft_data.sh` for each listed run whose folder holds no rollout yet; a built run is kept and costs nothing.
- It runs `build_train_mix.sh` once over all the runs.
- It runs `review_dataset.py`, which writes a review page beside the mix.

Nothing is merged or edited by hand.

| Command | What it does | Output |
|---|---|---|
| `scripts/build_sft_data.sh` | Generates worlds and tasks, runs the blind teacher with thinking on (two tries per task), keeps the clean episodes, exports Halo SFT rows. | `sft_exports/ministral3_sft_ul.jsonl` |
| `scripts/build_train_mix.sh` | Takes each run's clean episodes under today's pass and hygiene rules, never a review-flagged row, and refuses runs that share a world or seed. It drops rows longer than training's `max_length` (`--max-tokens`, 20480), counted with the model's own tokenizer and chat template. It adds UltraChat and pinned Hermes native function-calling replay at fixed seeds, with default row shares of 65% synthetic, 20% UltraChat and 15% function-calling, and fails if any row shares an id or an 8-word run with the dev or test eval sets. | `.cache/train_mix/`: `data/sft/train.jsonl`, `data/sft/manifest.json`, `README.md` |
| `scripts/review_dataset.py` | One HTML page of the mix's distributions and 23 seeded sample conversations. | `.cache/train_mix.review.html` |
| `scripts/build_grpo_tasks.sh` | Generates fresh worlds and tasks, with no teacher. The GRPO run grades them with the database-state checker. | `grpo_tasks.jsonl` |

**The mix folder is the training-data Hub repo.** Its `sft` config, `load_dataset(repo, "sft")`, is the SFT mix; a `grpo` config will sit beside it.
- Each row has `messages`, `source`, `task_id`, `world_id` and `category`. Native function-calling rows also have `tools`, assistant `tool_calls` and `tool_call_id` on tool messages. `source` is `appworld_ul`, `HuggingFaceH4/ultrachat_200k` or `NousResearch/hermes-function-calling-v1`.
- `README.md` is the dataset card: how the rows were made, each run's generator commit and hash, the models, the task types, the UltraChat credit with its MIT license and revision, the Hermes Function-Calling V1 credit with its Apache-2.0 license and revision, and the rebuild command.
- `data/sft/manifest.json` records:
  - each run's commit, generator hash and seed;
  - the row count at every stage: episodes, passing, clean, within the length, deduplicated, after caps, replay, final;
  - the rows the length rule dropped, and how many clean rows exceed 16k, 20k, 24k and 32k tokens;
  - each row's token count and the replay's share of the tokens;
  - every output file's sha256.
- The mix step costs $0. It needs `datasets`, `transformers` and `jinja2`, which are in the Halo image and pinned in `requirements-appworld.txt`.
- Train with the same `max_length` as `--max-tokens`. The Modal driver keeps the recipe's 16384 unless the data's p99 is longer, and would then truncate rows between 16384 and 20480 tokens.

**Setup.** Run `bash projects/appworld_ul/setup_appworld.sh` once. It creates `projects/appworld_ul/.venv` and fetches the AppWorld data. Point `PYTHON` at that interpreter.

**Keys.** The build needs two keys and stops before spending anything if either is missing:
- `NEBIUS_API_KEY`, for the generator and the teacher.
- `OPENROUTER_API_KEY`, for the decision gate. Without it the gate would switch itself off and change the data, so the build refuses to run.

Each key can be set as an environment variable or put in `--secrets-dir` as `nebius.key` and `openrouter.key`. The models come from `configs/providers.yaml`, and the build records them in `provenance.json`.

```bash
PYTHON=projects/appworld_ul/.venv/bin/python \
  bash projects/appworld_ul/scripts/build_sft_data.sh --out out/sft --num-worlds 60 --seed 30000 --max-cost-usd 25
PYTHON=projects/appworld_ul/.venv/bin/python \
  bash projects/appworld_ul/scripts/build_grpo_tasks.sh --out out/grpo --num-worlds 60 --seed 900000 --max-cost-usd 15 \
  --exclude-worlds-from out/sft/gen/train.jsonl
```

**Seeds.** World `w` uses seed `seed + 101·w`. Keep the SFT and GRPO seed ranges apart, for example SFT below 500000 and GRPO from 900000. `--exclude-worlds-from` drops any world already used elsewhere. By default the SFT build excludes the frozen dev and test eval files when they are present.

**Cost and time per world of 10 tasks**, measured on batch 4 and on later runs:

| Stage | Cost | Time |
|---|---|---|
| Generation | about $0.20 | about 6 min for up to 8 worlds at once (8 worlds and 8 task slots in parallel) |
| Teacher rollout (SFT only) | about $0.13 | batch 4 took 25 min for 100 tasks at 8 episodes at once; the default is now 24 |
| Whole SFT build | about $0.35 per world, or $0.066 per clean row | |

- About 1 world in 8 fails to build and is skipped.
- About 78% of task slots are accepted, and the teacher keeps about 56% of tasks as clean rows.

**Guards.**
- `--max-cost-usd` is a hard cap for the whole build. The SFT build gives generation 60% of it (`--gen-share`) and the rollout whatever is left. Each running call holds its worst-case cost, so parallel calls cannot overshoot the cap together.
- A stage that writes nothing for 10 minutes (`--stall-minutes`), or runs past 6 hours (`--stage-timeout-hours`), is stopped together with its processes.
- A rerun with the same `--out` resumes. It refuses a folder built with a different generator, seed, world count or tasks per world.

**Output.**
- `summary.json` records each stage's acceptance, cost and time, and the run prints the same summary.
- `provenance.json` records the git commit, a hash of the generator's code and config, and the models.

## Training and scoring the SFT model

Training uses the checked-in recipe `configs/sft_ministral3_14b_rslora.yaml`: rsLoRA r=32, lr 5e-5, 2 epochs, seed 42, max_length 20480, with a checkpoint each epoch. It runs on Modal 1x B200 from the training-data repo at a pinned revision:

```bash
bash projects/appworld_ul/scripts/train_sft_modal.sh \
  --dataset hf://<org>/<repo>@<revision>/data/sft/train.jsonl --output-dir /mnt/halo/runs/<name>
```

The local step downloads the file and its manifest at that revision, refuses a file whose sha256 differs from the manifest's, and uploads both the data and the recipe before training. It needs Modal credentials (`MODAL_TOML`, by default `~/.config/secrets/halo/modal.toml`) and `HF_TOKEN` for a private repo.

`run_modal_eval_sweep.sh` serves the checkpoints as LoRA adapters on one B200 and scores them:
- `--mode dev` runs the judge-style dev_ul_45 eval.
- `--mode general` runs the general-abilities check, and then `chat_loss_eval.py`, which measures assistant-token loss on 200 held-out UltraChat test rows at the replay's pinned revision.

Each call stops its Modal app on exit.

## Common Workflows

```bash
# 1. Offline pytest suite (requires zero external API keys). pytest-xdist runs it in about 1.5 minutes instead of 5;
#    --dist loadfile keeps each file's real-AppWorld tests in one worker.
pytest -q -n auto --dist loadfile projects/appworld_ul/tests

# 2. Ground enterprise domain blueprints with Firecrawl (cached locally under .cache/firecrawl/)
python projects/appworld_ul/scripts/crawl_domain_blueprints.py \
  --secrets-dir /path/to/secrets \
  --max-credits 150 \
  --max-urls 25

# 3. Validate live Nebius compiler + UserSim pipeline with hard budget caps
python projects/appworld_ul/scripts/validate_live_pipeline.py \
  --secrets-dir /path/to/secrets \
  --max-calls 80 \
  --max-total-tokens 400000 \
  --max-cost-usd 2.00

# 4. Offline reference compiled samples (Arrow-safe JSONL)
python projects/appworld_ul/scripts/inspect_compiled_samples.py \
  --out /tmp/compiler_v2_smoke.jsonl
```

## Architecture & Parity Highlights (v7.3)

### Real AppWorld Runtime & Acceptance-Eval Parity
- **API discovery & supervisor parity:** Exposes `apis.api_docs.search_api_docs(query, page_index, page_limit)` (BM25/token search over shuffled app docs) alongside `show_app_descriptions`, `show_api_descriptions`, and `show_api_doc`, plus `apis.supervisor.show_addresses()`, `show_payment_cards()`, `show_profile()`, and `show_account_passwords()` matching real AppWorld credential and profile schemas (`first_name`, `last_name`, `email`, `phone_number`, `birthday`, `sex`; `account_name`, `password`).
- **Strict execution sandbox:** Frozen `datetime` anchored to `world_now`, `raise_on_extra_parameters` validation on every endpoint call, keyword-only API dispatch, and `max_api_calls_per_interaction=1000` matching AppWorld's runtime limits.

### Escalating System-Prompt Retries (Zero-Leak)
- Every generation stage (`WorldGen`, `TaskPlanner`, `Call A` prompt authoring, `UserSim` Stage-2) retries validation or gate failures with escalating sampling temperatures and a temporary `[RETRY CORRECTION]` / `[RETRY REMINDER]` system-prompt block naming the exact failure reasons.
- During rollouts, Level-A single-turn rewinds (`--decision-gate-agent-turns`, `--max-turn-rewinds 2`, `reject_threshold=0.45`) catch blind mutations, silent-skip completions, and unprinted inspections *before* SQLite state changes occur, while Level-B steered retries (`--steering-retries 1`) inject generic, secret-free reminders that are stripped cleanly from saved transcripts and filtered against meta-leaks.

### Distribution-Guaranteed Diversity
- `DiversityBalancer` (`datagen/balancer.py`) tracks live running counts across the batch (and resumes cleanly from `--resume` checkpoints) to pick under-represented options by deficit across:
  - **Domain categories & settings:** weighted across all 8 domain categories with `personal: 65% / work: 35%`, prioritizing everyday personal multi-app workflows (`>= 70%` of personal worlds have `>= 2` native apps; target `>= 35%` multi-app personal tasks + `supervisor` address/card/profile lookups).
  - **Workflow shapes & action verbs:** balanced across all 8 archetypes (`W1..W8`, including `W6_container_lifecycle` and `W7_prose_extraction_action`) and all 6 mutate endpoint kinds (`update`, `state_transition`, `create`, `delete`, `collection_membership`, `blob_store`).
  - **Complication quotas & batch preservation:** balanced across `underspecified`, `compositional`, `infeasible`, `confirmation`, and `normal` (including batch-safe multi-step compositional bundles), defaulting to `6` tasks/world with `$0` 4-sandbox `ProofGate` pre-checks before LLM authoring.
- `diversity_audit.json` exports both `acceptance_funnel` and target-vs-actual `distribution_coverage`.

## Reproducible End-to-End CLI Invocations

```bash
# 1. Generate synthetic worlds & tasks (6 tasks/world default, balanced diversity, $0 ProofGate)
python projects/appworld_ul/scripts/generate.py \
  --num-worlds 4 \
  --tasks-per-world 6 \
  --seed 5050 \
  --max-cost-usd 0.11 \
  --secrets-dir "$HOME/.config/secrets/halo" \
  --output-dir projects/appworld_ul/.cache/v7_smoke/gen_v73 \
  --reset-ledger

# 2. Run Thinking-ON steered rollouts with Level-A per-turn DecisionGate + Level-B steered retries
python projects/appworld_ul/scripts/rollout.py \
  --dataset-jsonl projects/appworld_ul/.cache/v7_smoke/gen_v73/train.jsonl \
  --max-tasks 6 \
  --policy-provider nebius \
  --policy-model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --enable-thinking \
  --policy-max-tokens 3072 \
  --decision-gate-agent-turns \
  --steering-retries 1 \
  --max-turn-rewinds 2 \
  --max-cost-usd 0.09 \
  --secrets-dir "$HOME/.config/secrets/halo" \
  --output-dir projects/appworld_ul/.cache/v7_smoke/rollout_v73 \
  --reset-ledger

# 3. Export SFT-ready multi-turn trajectories (preserving <think> blocks)
python projects/appworld_ul/scripts/format_sft.py \
  --input-jsonl projects/appworld_ul/.cache/v7_smoke/rollout_v73/sft_filtered.jsonl \
  --output-jsonl projects/appworld_ul/.cache/v7_smoke/rollout_v73/sft_train.jsonl

# 4. Run held-out AppWorld-UL evaluation (keyless local_vllm or mock)
python projects/appworld_ul/scripts/run_eval.py \
  --mode mock \
  --max-tasks 5 \
  --output-dir /tmp/appworld_ul_eval_smoke
```
