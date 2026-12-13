# AppWorld-UL: Interactive Tool-Use Under Uncertainty & Compiler v2

Clean-room synthetic SQLite world/task compiler (`compiler/`), knowledge-bounded user simulator (`user_sim/`), Halo 1.3.0 `EnvironmentBase` adapter (`halo_env.py`), and an AppWorld `dev` overlay evaluator on held-out splits (`appworld_ul/`).

## Provider & Secret Setup

All provider endpoints, role-mapped models, decoding defaults, and reference USD/1M token rates live in `projects/appworld_ul/configs/providers.yaml` (overrideable via `HALO_PROVIDER_CONFIG`, `HALO_LLM_PROVIDER`, and `HALO_LLM_MODEL`).

Secrets are resolved in portable precedence order (never committed or logged):
1. Explicit CLI/function argument (`--api-key`, `api_key=...`)
2. Standard environment variable (e.g., `NEBIUS_API_KEY`, `FIRECRAWL_API_KEY`)
3. Local gitignored `.env` file (see `projects/appworld_ul/.env.example`)
4. Optional `--secrets-dir <dir[:dir2]>` or `$HALO_SECRETS_DIR/<secret_file>` (`.key`, `.env`, or `.toml`; supports colon- or comma-separated multi-directory search paths)

`nebius` is configured with `jarvislabs` (`https://models.jarvislabs.net/v1`) as an automatic HTTP 401/402/403/429/billing failover provider in `configs/providers.yaml`. The evaluation runner (`scripts/run_eval.py`) defaults to the keyless `local_vllm` profile (`http://127.0.0.1:8000/v1` and `http://127.0.0.1:8001/v1`) or deterministic offline `mock` mode so judging requires zero paid API keys.

## Building the datasets

Each SFT training set is a named mix in `configs/sft_runs.yaml`, and one command rebuilds it:

```bash
PYTHON=projects/appworld_ul/.venv/bin/python bash projects/appworld_ul/scripts/build_dataset_all.sh --mix v3 --dry-run  # plan and cost
PYTHON=projects/appworld_ul/.venv/bin/python bash projects/appworld_ul/scripts/build_dataset_all.sh --mix v3
```

The config lists every build run with its folder, commit, seed, worlds and cost cap, the replay sources at pinned revisions, and the length settings. Each mix names its runs and its row shares, so a published revision rebuilds byte for byte:

| Mix | Revision of the earlier, unpublished experiment dataset | Synthetic runs | UltraChat | Function calling |
|---|---|---|---|---|
| `hub_a785c784` | `a785c7844a941b68fa8f864590c3ab01bdffbb7f` | `sft_final_7b969fe4`, `batch4` | 25% | none |
| `hub_28550d17` | `28550d1778cc96989e68e2261c64c1ffb25723f3` | the answer-format reruns of both | 25% | none |
| `v3` (default) | `2130d5885bf9ba2109ab660ed5b9ac5719321674` | the answer-format reruns of both, plus `sft_question_60000` | 20% | 15% |

The answer-format runs rerun the teacher on the worlds and tasks of the two first runs under exact answer grading (commit `9ab75e09`), keeping the tasks whose answer key today's generator accepts (`build_sft_data.sh --from-tasks`). The `grpo` config of revision `28550d17` holds 282 tasks from fresh worlds with seeds 900000+, generated without a teacher and graded by the deterministic checker.

The v3 mix adds 324 clean episodes from seed 60000 at generator commit `db775d44`; one exceeds 20480 tokens. Its 979 rows comprise 636 synthetic episodes, 196 UltraChat chats and 147 Hermes function-calling chats. UltraChat contributes 7.05% of rendered tokens and Hermes 6.03%. The old named mixes retain their published training-file bytes.

The command runs three steps:
- It runs `build_sft_data.sh` for each run the mix holds whose folder holds no rollout yet, and for the runs those rerun; a built run is kept and costs nothing.
- It runs `build_train_mix.sh --mix NAME` over the mix's runs.
- It runs `review_dataset.py`, which writes a review page beside the mix.

Nothing is merged or edited by hand. These v3 mixes are earlier experiments; the submitted model's stage files live in `livingweights/appworld-ul-halo-train` at the revision pinned in `hub_repos.py`, which `scripts/champion_recipe/train_chain.sh` downloads.

| Command | What it does | Output |
|---|---|---|
| `scripts/build_sft_data.sh` | Generates worlds and tasks, runs the blind teacher with thinking on (two tries per task), keeps the clean episodes, exports Halo SFT rows. With `--from-tasks RUN_DIR` it skips generation and reruns the teacher on that run's tasks. | `sft_exports/ministral3_sft_ul.jsonl` |
| `scripts/build_train_mix.sh` | Takes each run's clean episodes under today's pass and hygiene rules, never a review-flagged row, and refuses runs that share a world or seed. It drops rows longer than training's `max_length` (`--max-tokens`, 20480), counted with the model's own tokenizer and chat template. It adds the mix's shares of pinned UltraChat and Hermes function-calling replay at fixed seeds, and fails if any row shares an id or an 8-word run with the dev or test eval sets. | `.cache/mixes/<mix>/`: `data/sft/train.jsonl`, `data/sft/manifest.json`, `README.md` |
| `scripts/review_dataset.py` | One HTML page of the mix's distributions and seeded sample conversations from each source. | `.cache/mixes/<mix>.review.html` |
| `scripts/build_grpo_tasks.sh` | Generates fresh worlds and tasks, with no teacher. The GRPO run grades them with the database-state checker. | `grpo_tasks.jsonl` |

**The mix folder is the training-data Hub repo.** Its `sft` config, `load_dataset(repo, "sft")`, is the SFT mix; a `grpo` config will sit beside it.
- Each row has `messages`, `source`, `task_id`, `world_id` and `category`. `source` is `appworld_ul`, `HuggingFaceH4/ultrachat_200k` or `NousResearch/hermes-function-calling-v1`.
- A function-calling row also has `tools`, the declarations as a JSON string, assistant `tool_calls`, and one `tool` message per result. The Hermes system prompt, which teaches its own XML call format, is dropped, so Ministral's template renders the calls natively. Train it with `tools_field: tools`, as the SFT recipe sets. Rows without `tools` render as before.
- `README.md` is the dataset card: how the rows were made, each run's generator commit and hash, the models, the task types, each replay source's credit with its license and revision, and the rebuild command.
- `data/sft/manifest.json` records:
  - each run's commit, generator hash and seed;
  - the mix's name and shares;
  - the row count at every stage: episodes, passing, clean, within the length, deduplicated, after caps, replay, function calling, final;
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

`run_modal_eval_sweep.sh` serves the checkpoints as LoRA adapters on one GPU and scores them:
- `--mode dev` runs the judge-style dev_ul_45 eval into `<output-root>/eval_v2_<model>`. `--seeds 0,1,2,3` repeats it once per seed into `<output-root>/seed_<n>/eval_v2_<model>`, and `summarize_pass4.py <output-root> --model <model>` reports pass@1 and pass@k from those.
- `--mode general` runs the general-abilities check, and then `chat_loss_eval.py`, which measures assistant-token loss on 200 held-out UltraChat test rows at the replay's pinned revision. Its server parses tool calls (`APPWORLD_VLLM_TOOL_CALL_PARSER`, default `mistral`, Ministral 3's format), since BFCL scores `message.tool_calls`; the dev and sort servers run without a parser.

Each call stops its Modal app on exit. `gpu_guard.py --budget-usd USD --usd-per-hour RATE PHASE COMMAND...` runs any of these Modal stages under one cumulative GPU budget, one container at a time, and stops the app when the stage ends.

### Cheap evals

- The submission's eval splits and its scored runs live in `livingweights/appworld-ul-halo-evals`, pinned in `hub_repos.py`. A model, seed and setting already scored is not rerun.
- One vLLM server holds all the adapters at once: `run_modal_eval_sweep.sh --lora-modules "a=/mnt/halo/runs/.../checkpoint-N,b=..." --models a,b` serves them together and scores each in turn. The list reaches the server as `APPWORLD_VLLM_LORA_MODULES`.
- `APPWORLD_VLLM_GPU` picks the server's Modal GPU, by default `H100`: the 14B model, its adapters and the 128k context (`APPWORLD_VLLM_MAX_MODEL_LEN`, default 131072) fit in 80 GB, and an eval mostly waits on the local AppWorld workers. Training stays on B200. Give `gpu_guard.py` the matching `--usd-per-hour`.
- `--seed` (default 42) runs one pass. Ask for `--seeds 0,1,2` only to compare models closer than the seed-to-seed spread.
- `--resume` keeps the episodes an eval directory already holds without an error and runs only the rest, with the same seed. Copy a finished `seed_<n>/eval_v2_<model>` under `--output-root` to rerun just its errored episodes, such as turns a smaller context refused.
- To score several models against one running server (`modal deploy projects/appworld_ul/scripts/modal_train_and_eval.py` with `APPWORLD_VLLM_LORA_MODULES` set), point `run_eval.py --policy-provider local_vllm --policy-base-url <endpoint>/v1` at it once per adapter, `--policy-model <adapter name>`. `modal run projects/appworld_ul/scripts/modal_train_and_eval.py --action print_eval_cmd --base-url <endpoint> --policy-model <name>` prints that command. Stop the app when the last model is scored.

## GRPO

`configs/grpo_ministral3_14b_env.yaml` trains from the answer-format SFT checkpoint merged into the base, since dense Ministral takes a full-weight sync and the trainer and vLLM must start from one full model; its header gives the merge, serve and launch commands. Its `environment_kwargs.reward_tiers` set the episode reward: `full_pass` (1.0) for I-TGC, `goal_only` (0.3) for a verified database goal with a missed or unneeded question, 0 for a wrong goal, collateral damage or acting before confirming, less `per_irrelevant_ask` (0.02) per unneeded question, floored at 0. A blind infeasibility report scores 0: the goal counts only after the agent inspected the apps or asked what it needed. Per-step penalties (-0.02 per failed cell, -0.05 per turn without code) add on top as turn shaping.

`sort_grpo_tasks.py` keeps the tasks a served policy solves on some but not all of k attempts, sampled with the recipe's settings and the run's user simulator, since a group that always or never solves carries no advantage.

### Offline GRPO

One command runs a round from a chosen SFT adapter and writes everything outside the repo:

```bash
bash projects/appworld_ul/scripts/train_grpo_offline.sh --tasks <grpo_tasks.jsonl> --out <dir outside the repo> \
  --output-dir /mnt/halo/runs/<name> --start-adapter <name>=/mnt/halo/runs/<sft run>/checkpoint-<n> --attempts 8
```

- `--start-adapter` names the SFT adapter GRPO starts from (default `v3_a=/mnt/halo/checkpoints/appworld-v3-a/checkpoint-117`).
- It collects `--attempts` attempts per task (default 8, one seed each) from that adapter with the GRPO recipe's sampling, through `run_modal_eval_sweep.sh --mode grpo_sort`. The server's GPU follows `APPWORLD_VLLM_GPU`.
- `sort_grpo_tasks.py` keeps the tasks solved on some but not all attempts. The kept set depends on the adapter, so give `--tasks` the full GRPO task set (`build_grpo_tasks.sh` output) for a new adapter. `--reuse-attempts <sort dir>` starts from the `seed_<n>` attempts an earlier sort of the same adapter left and samples only the seeds it lacks. `--rollouts <kept_tasks.rollouts.jsonl>` skips collection, and `--tasks` is then the kept set.
- `build_offline_grpo_rows.py` makes one row per kept task: the prompt, every attempt's reply trimmed to its last assistant turn, and its reward (binarized at `--binarize-at 0.9` by default for `advantage_method: quantile_uniform`; pass `--binarize-at none` for raw tiered rewards).
- On Modal 1x B200 it merges the adapter into the base at `--merged-dir` (default `/mnt/halo/checkpoints/<sft run>-<n>-merged`), unless that directory already holds the merge, and trains `configs/grpo_ministral3_14b_offline.yaml`, a new rsLoRA, from it. A merge this stage made names its adapter in `halo_merged_from.txt`, and a different adapter is refused. Serve the trained adapter on that merge (`run_modal_eval_sweep.sh --base-model <merged dir>`).
- The recipe sets `assistant_message_template`, so only the agent's turns take loss. The observations and the simulated user's replies stay in context. Training logs once how many completion tokens train.

**Retrain from the fork checkout.** `assistant_message_template` exists only in this fork's `halo/`. An unmodified Halo refuses the key when it loads the recipe, so a retrain on stock Halo fails loudly rather than training every token. The Modal driver ships the checkout's `halo/`, `scripts/`, `jinja-templates/` and this project to `/fork` and points `PYTHONPATH` there. Each training run logs `[halo] imported from /fork/halo/__init__.py` and stops if Halo resolves anywhere else. A local `whitehalo` run mounts the checkout at `/workspace`, so it runs the same code.

## Common Workflows

```bash
# 1. Offline pytest suite (requires zero external API keys): the project tests and Halo's CPU conventions in the stock
#    Halo image, with the venv setup_appworld.sh builds on Halo's uv.lock. --dist loadfile keeps each file's
#    real-AppWorld tests in one worker; PYTEST_WORKERS (default 4) sets the worker count.
bash projects/appworld_ul/scripts/run_tests_in_image.sh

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
