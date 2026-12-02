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
# 1. Offline pytest suite (requires zero external API keys)
pytest -q projects/appworld_ul/tests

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
