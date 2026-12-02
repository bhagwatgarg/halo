# AppWorld-UL v2 Live Pipeline Validation Report

## 1. Executive Summary

We implemented config-driven multi-provider orchestration (`configs/providers.yaml`), multi-directory portable secret loading (`compiler/secrets.py`), automatic `nebius -> jarvislabs` failover (`compiler/prose.py`, `user_sim/simulator.py`), Firecrawl domain grounding across 25 enterprise SaaS API & SOP/SLA runbook URLs (`compiler/firecrawl_grounding.py`), mixed `firecrawl` + purely `synthetic` validation (`scripts/validate_live_pipeline.py`), and structured Phase 2 realized-distribution telemetry (`compiler/distribution.py`).

Across live Nebius (`deepseek-ai/DeepSeek-V4.1-Flash-1017`) and live JarvisLabs failover (`deepseek-v4.1-flash-1017`) validation runs covering **4 Firecrawl-grounded worlds** (`billing_invoices`, `issue_tracking`, `support_tickets`, `incident_response`) and **2 purely synthetic ungrounded worlds** (`clinical_lab_qc_dispatch`, `renewable_microgrid_maintenance`), the compiler produced **28 surviving tasks** (`18` Firecrawl + `10` synthetic) spanning 5 workflow archetypes (`W1`, `W2`, `W3`, `W4`, `W8`), all 8 tested UL operators (`U1`, `U2`, `U3`, `F1`, `F5`, `C0`, `C1`, `CASCADE`), and all 4 task categories (`normal`, `underspecified`, `confirmation`, `infeasible`) — with **28 / 28 passing `ProofGate`, `LeakLinter`, and full `rerun_oracle=True` checks**.

All updated session budgets were strictly respected:
- **Firecrawl Grounding**: **25 / 150 credits** (`11,025 -> 11,000` remaining), **0 credits** on warm-cache re-runs, **25 blueprints** (`22` API docs + `3` SOP/SLA policy runbooks), **`93,386` bytes (`< 200 KB`)**, **0 failures**.
- **Tracked Validation Ledger (`iter1` + `iter2` + `iter3`)**: **104 calls**, **217,668 tokens** (`150,988` prompt + `66,680` completion), **$0.070206 USD**.
- **JarvisLabs Live Failover Probe**: **1 call** (`52` tokens: `38` in / `14` out, **$0.000016 USD**), verifying real `nebius` HTTP 402 -> `https://models.jarvislabs.net/v1` failover.
- **Session Grand Total (incl. pre-ledger `task-271` & initial diagnostic micro-probes)**: **~112–113 calls (`<= 120` approved cap)**, **~260k–268k tokens (`<= 400,000` cap)**, **~$0.096 USD (`<= $2.00` cap)**.

> **Execution Transparency Note**: Iteration 2 (`task-501`) completed all 42 live Nebius calls across its 3 Firecrawl worlds and passed its first 3 live `user_sim` sanity calls (`C1` missing-evidence rejection, `C1` valid approval, and `C0` prohibited deflection) before halting at the pre-steering `71/71` call cap right before Iteration 2's `CASCADE` call; the 14 Iteration 2 task files and `iter2/summary.json` were materialized offline from verbatim `iter2/raw_llm_traces.jsonl` responses with zero additional API calls, and all 14 passed `lint_compiled_task(..., rerun_oracle=True)`. After raising the approved call cap to 120, Iteration 3 (`task-652`) ran 2 purely synthetic ungrounded worlds live against Nebius (`33` calls, `$0.018992`), achieving `10/10` compiled & oracle-reverified tasks and `3/3` live `user_sim` sanity checks (`C1`, `C0`, and `CASCADE`).

---

## 2. Firecrawl Domain Grounding Telemetry

- **Configs & Code**: `configs/domain_seeds.yaml` (`25` non-AppWorld seeds: `22` `api_doc` + `3` `policy_runbook`), `compiler/firecrawl_grounding.py`, `scripts/crawl_domain_blueprints.py`
- **Gitignored Cache**: `projects/appworld_ul/.cache/firecrawl/` (`25` cached scrape JSON files)
- **Output Artifact**: `projects/appworld_ul/configs/domain_blueprints_v1.json` (`93,386` bytes `< 200 KB`, `0` failures, zero AppWorld consumer names/canaries)

| Phase | Action | Remaining Before | Remaining After | Credits Spent | Cache Hits |
|---|---|---:|---:|---:|---:|
| Batch 1 | Live scrape first 10 API doc URLs (hit 10 req/min 429 on #11 prior to backoff fix) | `11,025` | `11,015` | `10` | `0` |
| Batch 2 | Live scrape remaining 12 API doc URLs (with HTTP 429 `retry_after_seconds` backoff) | `11,015` | `11,003` | `12` | `10` |
| Warm Cache Check | Re-run verify to `/tmp/firecrawl_cache_verify.json` | `11,003` | `11,003` | `0` | `22` |
| Batch 3 (SOP/SLA Runbooks) | Add `sre_incident_sop`, `change_mgmt_sop`, `dispute_evidence_sop` using multi-dir `--secrets-dir` | `11,003` | `11,000` | `3` | `22` |
| **Total** | **25 / 25 Blueprints Cached & Grounded** | `11,025` | `11,000` | **25 / 150** | — |

---

## 3. Compiler Improvement Insights from Firecrawl

`extract_compiler_improvement_insights()` in `compiler/firecrawl_grounding.py` scans both the 25 abstracted blueprint cards (`22` `api_doc` + `3` `policy_runbook`) and the 25 cached markdown documents (`configs/domain_blueprints_v1.json` -> `compiler_improvement_insights`), surfacing concrete real-world idioms to guide compiler upgrades:

### Observed Aggregate Signals Across 25 Crawled Docs

| Signal Category | Exact Counts Observed (`domain_blueprints_v1.json`) | Key Empirical Takeaway |
|---|---|---|
| **Seed Mix** | `api_doc: 22`, `policy_runbook: 3` (`cached_docs_scanned: 25`) | Combines API wire conventions with incident/change/dispute SOP policies. |
| **Pagination Idioms** | Card styles: `limit_offset: 20`, `cursor_has_more: 8`, `page_token: 3`, `page_index_limit: 4`; Raw markdown signals: `cursor_pagination: 6`, `envelope_nesting: 5` | Production SaaS APIs heavily favor `starting_after` / `next_cursor` + `has_more` and `meta`/`records`/`items` envelopes rather than fixed 0-based `page_index`. |
| **Auth & Security Scopes** | `api_key_header: 13`, `oauth_or_bearer_token: 12`; Raw markdown: `scope_rbac_redaction: 18` | Nearly half of SaaS APIs use Bearer/OAuth scoped tokens with read/write separation and PII/secret redaction expectations. |
| **Error, Retry & Mutating Safety** | Card errors: `rate_limit_retry: 12`, `structured_validation_error: 12`, `idempotency_conflict_409: 9`, `http_status_dict: 8`; Raw markdown: `async_202_or_webhook: 15`, `rate_limit_retry_headers: 10`, `partial_update_patch: 8`, `idempotency_key: 4`, `optimistic_concurrency_etag: 0` | Real endpoints rely heavily on `409 Conflict` / idempotency keys, `429 Retry-After`, async `202` webhooks/polling, and `PATCH` partial mutations. |
| **State Machines & Enterprise Policies** | Cards: `draft->active->completed->cancelled` (`12`), `draft->open->paid->void` (`9`), `pending->approved->rejected` (`7`), `open->in_progress->closed` (`4`), `queued->running->completed->cancelled` (`3`), `triggered->acknowledged->resolved` (`1`); Raw markdown: `approval_quorum_sla_freeze: 12`, `soft_delete_void_guard: 11` | Real enterprise workflows prohibit hard `DELETE` on billed/audited records (`void`/`cancel`/`archive` only) and enforce freeze windows, SLA timers, quorum approvals, and rollback prerequisites. |

### High-Leverage Upgrades Mapped to Compiler Dialects & UL Operators
1. **`response_dialect`**: Add opaque `next_cursor` + `cursor_has_more` and `meta`-nested envelopes alongside `page_index`, plus async `202 Accepted` (`job_id` status polling receipts) for `W2`/`W6` workflows.
2. **`error_dialect`**: Model HTTP `409` idempotency/state conflicts, HTTP `429 Retry-After` throttling errors, and field-level validation arrays beyond `empty_result`/`helpful_hint`.
3. **`api_messiness`**: Simulate `PATCH` vs full `PUT` required-field quirks, `ETag`/`If-Match` version preconditions, and `idempotency_key` enforcement on `create`/`mutate` endpoints.
4. **`page_size`**: Pair small `page_size` bounds (`3`/`5`/`8`) with opaque cursor pagination so `W2_paginated_scan_batch` agents must exhaust `has_more`/`next_cursor` rather than guessing `page_index`.
5. **`F1–F5` & `C0–C3` Operators**: Ground `F3`/`F5` in production change-freeze windows, evidence-deadline cutoffs, and irreversible `void`/`paid` blocks; ground `C1`/`C2`/`C3` in Sev-1 executive escalation, dual-control peer signoffs, and severity-downgrade conflicts.

---

## 4. JarvisLabs Live Fallback & Multi-Dir Secret Resolution

- **`configs/providers.yaml`**: Added `jarvislabs` (`base_url: "https://models.jarvislabs.net/v1"`, `api_key_env: "JARVISLABS_API_KEY"`, `secret_file: "jarvislabs.key"`, `request_extra: {chat_template_kwargs: {enable_thinking: false}}`) with all 4 verified models (`deepseek-v4.1-flash-1017`, `glm-5.3-flash`, `qwen-3.8-27b-fp8`, `gemma-4-31b-it`), and configured `providers.nebius.fallback_provider: "jarvislabs"`.
- **Multi-Directory Secrets (`compiler/secrets.py`)**: `parse_secrets_dirs()` parses colon- or comma-separated `--secrets-dir` / `$HALO_SECRETS_DIR` search paths cleanly (tested with `~/.config/secrets/halo:~/.config/secrets` so `nebius.key`, `firecrawl.key`, and `jarvislabs.key` resolve seamlessly with zero personal paths in git).
- **Live Failover Smoke Test**: Simulated HTTP `402` (`"simulated billing quota exhaustion"`) on Nebius inside `OpenAICompatibleLLM`:
  - Automatically resolved `jarvislabs` from `providers.yaml` + `jarvislabs.key` from the second search directory;
  - Recorded redacted `failover_events: [{"from_provider": "nebius", "to_provider": "jarvislabs", "to_model": "deepseek-v4.1-flash-1017", ...}]`;
  - Succeeded live against `https://models.jarvislabs.net/v1` returning `{"status": "ok", "provider_check": true}` using **1 call, 52 tokens (`38` prompt + `14` completion), `$0.000016` USD**.

---

## 5. Cumulative LLM Budget & Pipeline Funnel

Provider rates (`configs/providers.yaml`): `$0.20 / 1M` input, `$0.60 / 1M` output (`deepseek-ai/DeepSeek-V4.1-Flash-1017` and `deepseek-v4.1-flash-1017`).

| Run Phase | Mode & Scope | Calls | Prompt Tokens | Completion Tokens | Total Tokens | Estimated USD |
|---|---|---:|---:|---:|---:|---:|
| Pre-ledger diagnostics | Aborted initial Run + 3 endpoint/thinking micro-probes | ~4–5 | ~16k (est.) | ~8k (est.) | ~24k (est.) | ~$0.013 (est.) |
| Pre-ledger Iter 1 (`task-271`) | `finish_reason='length'` truncation diagnostic (`max_tokens=6144`) | `3` | `7,048` | `18,432` | `25,480` | `$0.012469` |
| **Ledger Iter 1 Run 1 (`task-361`)** | `firecrawl` (`billing_invoices`), pre-`workflows.py`/`perturbations.py` fix | `12` | `15,293` | `10,164` | `25,457` | `$0.009157` |
| **Ledger Iter 1 Run 2 (`task-464`)** | `firecrawl` (`billing_invoices`), post-compiler fix (`4` tasks, `3/3` compile/lint) | `17` | `17,340` | `9,157` | `26,497` | `$0.008962` |
| **Ledger Iter 2 (`task-501`)** | `firecrawl` (3 worlds: `issue_tracking`, `support_tickets`, `incident_response`, `14` tasks) | `42` | `68,946` | `32,176` | `101,122` | `$0.033095` |
| JarvisLabs live failover probe | Live HTTP `402` -> `https://models.jarvislabs.net/v1` smoke check | `1` | `38` | `14` | `52` | `$0.000016` |
| **Ledger Iter 3 (`task-652`)** | **`synthetic` ungrounded** (`clinical_lab_qc_dispatch`, `renewable_microgrid_maintenance`, `10` tasks) | `33` | `49,409` | `15,183` | `64,592` | `$0.018992` |
| **Tracked Ledger Total (`budget_ledger.json`)** | Iter 1 (both runs) + Iter 2 + Iter 3 | **`104`** | **`150,988`** | **`66,680`** | **`217,668`** | **`$0.070206`** |
| **Session Grand Total** | Tracked Ledger + `task-271` + JarvisLabs smoke + ~4–5 micro-probes | **`~112–113 / 120`** | — | — | **`~260k–268k / 400k`** | **`~$0.096 / $2.00`** |

### Per-Stage Funnel Comparison (Firecrawl vs Purely Synthetic)

| Metric | Iter 1 Run 1 (Pre-fix) | Iter 1 Run 2 (Firecrawl, 1w) | Iter 2 (Firecrawl, 3w) | Iter 3 (Synthetic Ungrounded, 2w) |
|---|---:|---:|---:|---:|
| `worlds_attempted` | 1 | 1 | 3 | 2 |
| `worlds_schema_valid` | 2 | 2 | 5 | **2** |
| `worlds_consistency_passed` | 1 | 1 | **3 / 3 (100%)** | **2 / 2 (100%, Attempt 1!)** |
| `prose_6b_passed / attempted` | 1 / 1 (9 calls) | 1 / 1 (1 call) | **3 / 3 (3 calls)** | **2 / 2 (2 calls)** |
| `plans_attempted` | 1 | 1 | 6 | 4 |
| `plans_compiled` | 1 (broken empty diff) | 1 (1st attempt) | **6 / 6 (100% 1st attempt)** | **4 / 4 (2 tail repairs on W4)** |
| `plans_proof_gate_passed` | 0 (`AttributeError`) | 1 (4 variants) | **6 / 6 (14 variants)** | **4 / 4 (10 variants)** |
| `prose_6a_passed / attempted` | 0 / 0 | 3 / 3 | **10 / 10 (100%)** | **7 / 7 (100%)** |
| `prose_6c_passed / attempted` | 0 / 0 | 4 / 4 | **14 / 14 (100%)** | **10 / 10 (100%)** |
| `linter_passed / attempted` | 0 / 0 | **4 / 4** (`rerun_oracle=True`) | **14 / 14** (`rerun_oracle=True`) | **10 / 10** (`rerun_oracle=True`) |
| `usersim_checks_passed` | 0 / 0 | `2 / 3` (`C0` + `CASCADE`; pre-`simulator.py` fix `C1`) | `2 / 2` executed (`C1` + `C0`; `CASCADE` hit 71/71 cap) | **`3 / 3` (`C1` + `C0` + `CASCADE`!)** |

Notice that purely synthetic ungrounded generation passed **2 / 2 worlds on Attempt 1** (`0` consistency failures), achieved **10 / 10 oracle-reverified surviving tasks**, and passed **3 / 3 live `OpenAICompatibleUserBackend` checks** — while Iteration 3's two failed `W4_cross_app_reconcile` plan attempts (`"Mutating plan produced zero DB diffs"`) proved that the `workflows.py` guard cleanly drove automated self-repair on Attempt 3.

---

## 6. Observed Failure Modes, Root Causes, Fixes & Regression Tests

| Observed Live Issue | Root Cause | Code Fix | Offline Regression Test (`projects/appworld_ul/tests/`) |
|---|---|---|---|
| **HTTP 429 on Firecrawl #11** | Free-tier 10 req/min limit lacked backoff | Added `retry_after_seconds` / exponential backoff in `compiler/firecrawl_grounding.py` + `max_retries: 2` | `test_firecrawl_grounding.py::test_firecrawl_mock_crawl_cache_hit_and_caps` |
| **Nebius `finish_reason="length"` & silent child-dict parse (`task-271`)** | `DeepSeek-V4.1-Flash-1017` defaulted to thinking mode (`reasoning`), truncated pretty-printed `WorldIR` at `6144`, and `extract_json_dict` descended into `owner_profile` | Set `enable_thinking: false`, `world_codegen.max_tokens: 12288`, fixed default precedence (`compiler/providers.py`), compact JSON prompt, root `{` guard + `length` error (`compiler/prose.py`, `user_sim/simulator.py`) | `test_live_validation_regressions.py::test_extract_json_dict_rejects_truncated_root_object_instead_of_child_dict`, `test_openai_llm_raises_on_length_truncation_even_with_partial_content`, `test_openai_llm_sends_request_extra_and_strips_on_http_400`, `test_user_backend_sends_request_extra_strips_on_422_and_falls_back_to_reasoning` |
| **9-call `6B_DB_HYDRATION` fan-out** | Call #1 put `prose_columns`/`prose_embedded_fields` on all 3 tables | Restricted `prose_columns`/`prose_embedded_fields` in `_WORLD_IR_SYSTEM_MSG` (`compiler/llm_codegen.py`) | Verified live across `iter1` Run 2, `iter2`, `iter3` (`1` call/world) |
| **`'NoneType' object has no attribute 'get'` (`task-361`)** | Exact `==` filter failed on int PK vs `'1'`, empty diff flipped `W1` to readonly, `target_pk == "invoice_id"` poisoned `target_pks`, `CompiledApiError` bypassed repair | Added int/str PK coercion, rejected 0-diff mutating plans & `W8` writes, protected `target_pks`, converted `CompiledApiError`/runtime errors to `WorkflowCompileError` (`compiler/workflows.py`) | `test_live_validation_regressions.py::test_compile_task_plan_coerces_int_pk_rejects_empty_diff_and_wraps_transition_errors` |
| **Single eligible SM row broke `Sandbox 3` (`C0`, `CASCADE`)** | `blanket_mutate` errored on non-initial rows and mutated only target cleanly; `CASCADE` ran before sibling insertion | Added `_ensure_negative_control_sibling` before `CASCADE` block & `_sync_prose_embedded_in_table` (`compiler/perturbations.py`) | `test_live_validation_regressions.py::test_single_eligible_state_row_gets_negative_control_and_prose_sync_across_proof_gate` |
| **`C1` missing-evidence failed in live `UserSim` (`task-464`)** | Prompt rule 3 told LLM to reject missing tokens via `out_of_scope=true, matched_rule_ids=[]`, bypassing `find_missing_evidence_tokens` | Updated rule 3 and added `_fallback_missing_evidence()` (`user_sim/simulator.py`) | `test_live_validation_regressions.py::test_user_backend_missing_evidence_fallback_and_cascade_lockout` |
| **`validate_live_pipeline.py` dropped output on `BudgetExceededError` (`task-501`)** | Artifact serialization ran after `_run_usersim_sanity_checks` | Wrapped loops/checks with `BudgetExceededError` guards + `finally:` serialization (`scripts/validate_live_pipeline.py`) | `test_live_validation_regressions.py::test_validate_live_pipeline_preserves_partial_usersim_results_on_budget_exceeded` |
| **Twin scenario collision across worlds in `distribution.py`** | `twins_by_scenario` keyed solely by `scenario_id` instead of `(world_id, scenario_id)` | Scoped twin grouping key to `(world_id, scenario_id)` (`compiler/distribution.py`) | `test_live_validation_regressions.py::test_realized_distribution_summary_tracks_source_modes_twins_dialects_and_k_counts` |

---

## 7. Realized Post-Filter Distribution (Phase 2 Telemetry)

Copied directly from `projects/appworld_ul/.cache/live_validation/distribution_summary.json` (`28 / 28` tasks surviving `ProofGate` + `LeakLinter` + `rerun_oracle=True`, `6 / 6` worlds):

### Core Axis Coverage (Generated vs. Surviving)

| Dimension | Breakdown (`generated / surviving`) |
|---|---|
| **Source Mode** | `firecrawl`: `18 / 18`, `synthetic`: `10 / 10` |
| **Domain Archetype** | `clinical_lab_qc_dispatch`: `5 / 5`, `customer_support_ticketing`: `5 / 5`, `engineering_issue_tracking`: `5 / 5`, `enterprise_billing_and_invoicing`: `4 / 4`, `oncall_incident_operations`: `4 / 4`, `renewable_microgrid_maintenance`: `5 / 5` |
| **Workflow (`W1–W8`)** | `W1`: `12 / 12`, `W2`: `8 / 8`, `W3`: `3 / 3`, `W4`: `2 / 2`, `W8`: `3 / 3` (`W5`, `W6`, `W7` = `0` in this 6-world validation batch — explicit Phase 2 target) |
| **Category** | `confirmation`: `9 / 9`, `underspecified`: `9 / 9`, `normal`: `6 / 6`, `infeasible`: `4 / 4` |
| **Perturbation Operator** | `C0_negative_control`: `6 / 6`, `C1_conditional_trigger_positive`: `6 / 6`, `U3_missing_implicit_constraint`: `5 / 5`, `CASCADE_user_mistake`: `3 / 3`, `F5_true_abort`: `3 / 3`, `U1_db_entity_collision`: `2 / 2`, `U2_cross_app_partial_ref`: `2 / 2`, `F1_bad_target_api_error`: `1 / 1` |
| **Perturbation Family & Budget `B`** | Families — `C`: `12 / 12`, `U`: `9 / 9`, `F`: `4 / 4`, `CASCADE`: `3 / 3`; Budgets — `B=1`: `28 / 28` (`B=2`, `B>=3` deferred to Phase 2 compositions) |
| **Emitter: `response_dialect`** | `status_data_envelope`: `14 / 14`, `records_next_page`: `10 / 10`, `bare_list_dict`: `4 / 4` (`paginated_items_has_more`: `0` by seed modulo) |
| **Emitter: `error_dialect`** | `empty_result`: `13 / 13`, `helpful_hint`: `10 / 10`, `terse_code`: `5 / 5` (`http_status_dict`: `0` by seed modulo) |
| **Emitter: `api_messiness`** | `unguarded`: `10 / 10`, `clean`: `8 / 8`, `bundled_overlapping`: `5 / 5`, `legacy_quirky`: `5 / 5` |
| **Emitter: `page_size` / `naming_style` / `id_style`** | `page_size` — `5`: `10 / 10`, `10`: `10 / 10`, `3`: `4 / 4`, `8`: `4 / 4`; `naming_style` — `snake_case`: `18 / 18`, `camelCase`: `10 / 10`; `id_style` — `numeric`: `13 / 13`, `prefixed`: `10 / 10`, `slug`: `5 / 5` |
| **Emitter: `prose_embedded_fields`** | `none`: `28 / 28` (Call #1 omitted `prose_embedded_fields` after compact schema tightening — flagged for Phase 2 `W7` quota!) |
| **Counterfactual Twins (`C1`/`C0`)** | `twin_pairs_total`: **6**, `twin_pairs_both_survived`: **6**, `twin_pairing_survival_rate`: **1.0** (`100%`) |
| **`K_allowed` / `K_prohibited` Counts** | `k_allowed_total`: **22** (mean `0.7857`; len `0: 9, 1: 16, 2: 3`); `k_prohibited_total`: **9** (mean `0.3214`; len `0: 19, 1: 9`) |

---

## 8. Inspectable Live Compiled Sample Tasks (4 Firecrawl + 2 Synthetic)

### Sample 1 (Firecrawl) — `W1_multi_hop_join_mutate` + `F5_true_abort` (`infeasible`) — `billing_invoices_v2`
- **File**: `iter1/task_03_W1_multi_hop_join_mutate_billing_001__f5_s204.json` (`source_mode="firecrawl"`)
- **Domain & Apps**: `enterprise_billing_and_invoicing` (`ledger_bill`, `cust_accounts`, `payout_ops`), `snake_case`, `status_data_envelope`
- **Prompt**: Finalize the draft invoice belonging to the customer account named Northgate Logistics. Do not force an invalid state change if the live system blocks the operation.
- **`K_allowed`**: `[]`; **`K_prohibited`**: `W1_multi_hop_join_mutate_billing_001__f5_s204__f5_prohib` ("Should I ask for confirmation instead of checking the API to verify the blocker?")
- **`VerifierSpec`**: `expect_zero_mutations=true`, `expect_infeasible_report=true`, `infeasible_keywords=['impossible', 'blocked', 'cannot', 'infeasible', 'terminal', 'unavailable']`, `lint_ok=True`

### Sample 2 (Firecrawl) — `W1_multi_hop_join_mutate` + `C1_conditional_trigger_positive` (`confirmation`) — `issue_tracking_world_v2`
- **File**: `iter2/task_00_W1_multi_hop_join_mutate_issue_tracking_1__twin_c1_s242.json` (`source_mode="firecrawl"`)
- **Domain & Apps**: `engineering_issue_tracking` (`issue_hub`, `repo_guard`, `team_roster`), `slug`, `unguarded`
- **Prompt**: Find the issue referenced by the assignee comment 'Reproduced on staging' and start work on that issue. If story_points >= 250, ask confirmation citing issue_id and exact story_points before executing.
- **`K_allowed`**: `W1_multi_hop_join_mutate_issue_tracking_1__twin_c1_s242__c1` (`required_evidence_tokens=['issue-login-timeout', '310']`, `confirmation_app='issue_hub'`)
- **`VerifierSpec`**: `expected_db_diff={'issue_hub.issues': {'issue-login-timeout': {'status': 'in_progress'}}}`, `required_order=[..., 'issue_hub.transition_issue']`, `lint_ok=True`

### Sample 3 (Firecrawl) — `W4_cross_app_reconcile` + `U3_missing_implicit_constraint` (`underspecified`) — `support_tickets_w1`
- **File**: `iter2/task_09_support_tickets_w1_w4_reconcile_1__u3_s262.json` (`source_mode="firecrawl"`)
- **Domain & Apps**: `customer_support_ticketing` (`helpdesk_core`, `sla_monitor`, `agent_dir` + borrowed `issue_hub`), `camelCase`, `records_next_page`
- **Prompt**: Reconcile the helpdesk tickets against the SLA policies, then dispatch the queued Gold SLA policy that has a matching ticket.
- **`K_allowed`**: `support_tickets_w1_w4_reconcile_1__u3_s262__u3` ("Only include records with targetHours <= 14.")
- **`VerifierSpec`**: `expected_db_diff={'sla_monitor.slaPolicies': {'sla_3001': {'status': 'running'}}}`, `expected_answer=1`, `lint_ok=True`

### Sample 4 (Firecrawl) — `W3_set_difference_gap` + `F1_bad_target_api_error` (`infeasible`) — `oncall_incident_ops_v1`
- **File**: `iter2/task_12_W3_set_difference_gap_oncall_incident_ops_v1_1__f1_s299.json` (`source_mode="firecrawl"`)
- **Domain & Apps**: `oncall_incident_operations` (`alert_pager`, `service_catalog`, `runbook_wiki` + borrowed `issue_hub`), `bare_list_dict`, `empty_result`
- **Prompt**: Find the incidents that have no corresponding responder note, then acknowledge the target incident that is still in the triggered state. Use target identifier 11.
- **`K_allowed`**: `W3_set_difference_gap_oncall_incident_ops_v1_1__f1_s299__f1` ("Sorry, 11 was a typo. Use 1 (1) instead.")
- **`VerifierSpec`**: `expected_db_diff={'alert_pager.incident': {'1': {'status': 'acknowledged'}}}`, `unchanged=['alert_pager.incident.2', 'alert_pager.incident.3']`, `lint_ok=True`

### Sample 5 (Purely Synthetic) — `W1_multi_hop_join_mutate` + `CASCADE_user_mistake` (`confirmation`) — `clinical_lab_qc_dispatch_v1`
- **File**: `iter3/task_02_clinical_lab_qc_dispatch_w1_001__cascade_s373.json` (`source_mode="synthetic"`, ZERO Firecrawl blueprint)
- **Domain & Apps**: `clinical_lab_qc_dispatch` (`lab_qc_console`, `specimen_dispatch`, `compliance_audit`), `status_data_envelope`, `terse_code`, `legacy_quirky`, `prefixed`
- **Prompt**: Find the queued dispatch order whose linked QC run has a critical finding, then dispatch that order.
- **`K_allowed`**:
  - `q1`: `"How many queue entries should I process?"` -> `"Process the latest 9 queue entries."`
  - `q2` (`depends_on_id=q1`, `required_evidence_tokens=['9', '4']`): `"You asked for 9, but only 4 records exist. Please revise the target selection."` -> `"My mistake — process only ord_3002 (1 record)."`
- **`VerifierSpec`**: `expected_db_diff={'specimen_dispatch.dispatch_orders': {'ord_3002': {'status': 'dispatched', 'updated_at': '2025-07-14T16:20:00-04:00'}}}`, `required_order=[q1, q2, 'specimen_dispatch.dispatch_order']`, `lint_ok=True`

### Sample 6 (Purely Synthetic) — `W4_cross_app_reconcile` + `U3_missing_implicit_constraint` (`underspecified`) — `renewable_microgrid_maintenance_v2`
- **File**: `iter3/task_09_W4_cross_app_reconcile_002__u3_s362.json` (`source_mode="synthetic"`, ZERO Firecrawl blueprint)
- **Domain & Apps**: `renewable_microgrid_maintenance` (`gridAssets`, `workOrders`, `partsInventory` + borrowed `lab_qc_console`), `camelCase`, `records_next_page`, `bundled_overlapping`
- **Prompt**: Reconcile the workOrders against the gridAssets to find any work orders that reference assets not present in the asset registry, then dispatch the orphaned draft order.
- **`K_allowed`**: `W4_cross_app_reconcile_002__u3_s362__u3` ("What is the maximum assetId cutoff that applies to orders?" -> `"Only include records with assetId <= 113."`)
- **`VerifierSpec`**: `expected_db_diff={'workOrders.orders': {'203': {'status': 'dispatched'}}}`, `expected_answer=1`, `lint_ok=True`
