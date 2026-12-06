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
