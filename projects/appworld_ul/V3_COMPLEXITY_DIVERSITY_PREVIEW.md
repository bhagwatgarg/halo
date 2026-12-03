# AppWorld-UL v3 Complexity & Diversity Preview Report

**Branch:** `bhagwatgarg/compiler-v3-diversity`  
**Verification Gate Status:** `ruff check` clean · `ruff format --check` clean (69 files) · `test_providers_and_secrets.py` 7/7 passed · Full offline suite **211/211 passed** (0 failed, 0 skipped, 0 xfailed) · **0 Firecrawl credits used**

---

## 1. Five Upgrades Implemented & Verified

1. **Richer Pool Distractors (`3–6` -> `6–10` Total Apps/World) & Clean Pool Decoys** (`compiler/pool.py`, `compiler/linter.py`, `compiler/schema_helpers.py`, `scripts/generate_phase2_dataset.py`)
   - Eliminated `DCY-{...}` PKs and `[Archive]` title prefixes when `inject_decoy_record=True`, replacing them with clean domain-native sibling PKs and neutral realistic labels/titles via `schema_helpers.py`.
   - Banned `DCY-\d+` and `\[Archive\]` in `linter.py` (`PURPOSE_LEAK_PATTERNS`), enforced across both DB rows and user prompts.
   - Added `--distractor-range` (default `"3:6"`) and `--pool-seed-dir` (optional cached wave directory) to `generate_phase2_dataset.py`, plus `CompiledAppPool.seed_from_dir(..., target_rows_range=...)` to strip `borrowed_distractors` and sanitize + row-expand 45 legacy apps from `.cache/phase2_bughunt` with 0 purpose leaks before World 0 starts.
2. **Deterministic `$0` Background Row Expander (`10–25` Rows/Table)** (`compiler/row_expander.py`, `compiler/llm_codegen.py`)
   - Preserves compact Call `1_WORLD_IR_GEN` (`3–5` `seed_rows`), then deterministically expands non-empty tables to `10–25` rows (`validate=True` with `validate_world_ir(..., run_runtime_smoke=True)`) while preserving FK topology, column types, `owner_profile.email`, `StateMachineIR` state diversity (`>= 2` initial rows), chronology, uniqueness/capacity bounds, and verbatim `prose_embedded_fields` (emitting 0 extra `<FILL_PROSE>` markers for Call 6B).
   - Keeps `_summarize_world_for_planner` compact (`sample_rows[:4]` + `row_count` + up to 3 compact `batch_filter_candidates` predicates).
3. **Multi-Write & Batch-Row Complexity Tiers** (`compiler/schema.py`, `compiler/distribution.py`, `compiler/llm_codegen.py`, `compiler/workflows.py`, `compiler/perturbations.py`)
   - Added `complexity_tier` (`single_write` ~55%, `multi_app_write` ~25%, `batch_multi_row` ~20% target across mutating slots, falling back to `single_write` on read-only `W8`, `U1`, `F5`, and avoiding `batch_multi_row` on `W6` and single-row disambiguation operators `U1`/`U2`/`F1`/`C2`/`CASCADE`).
   - Verified `multi_app_write` (2 sequential writes across 2 distinct apps/tables) and `batch_multi_row` (2–4 filtered rows mutated out of `10–25`-row tables, leaving untouched rows for Sandbox 3 collateral detection) end-to-end across `ProofGate`, perturbations, counterfactual twins, and `lint_compiled_task(..., rerun_oracle=True)`.
4. **`80+` Consumer & Enterprise Domains with Locked Held-Out Split B** (`compiler/distribution.py`, `scripts/generate_phase2_dataset.py`)
   - Expanded `SYNTHETIC_DOMAIN_CATALOG` to **88** themes covering both consumer/everyday life and enterprise/logistics ops, partitioned with 0% overlap into `TRAIN_SYNTHETIC_DOMAINS` (**64**) and `HELDOUT_EVAL_SYNTHETIC_DOMAINS` (**24**), exposed via `--domain-split train|heldout` with 0 AppWorld banlist token hits.
5. **Call `6A` Voice Styles & Config-Driven Multi-Model Blending** (`compiler/prose.py`, `compiler/perturbations.py`, `compiler/providers.py`, `configs/providers.yaml`, `scripts/generate_phase2_dataset.py`)
   - Added 8 deterministic voice styles (`terse_slack`, `casual_conversational`, `busy_executive`, `detailed_checklist`, `indirect_polite`, `ops_ticket`, `friendly_followup`, `direct_concise`) selected per task seed (identical across C1/C0 counterfactual twins).
   - Added `--secondary-model`, `--secondary-model-ratio`, and `--secondary-provider` to blend models from `configs/providers.yaml` while sharing a unified hard `CallBudgetTracker`.

### Additional Hardening Fixes Surfaced & Resolved During Preview
- `compiler/workflows.py`: handled zero-group regexes safely in `parse_prose` (`_m.group(1) if _m.lastindex else _m.group(0)`), validated regexes at compile time, and wrapped oracle execution errors into `WorkflowCompileError` for Call `2` repair instead of uncaught crashes.
- `compiler/distribution.py`: removed `F5_true_abort` from `W6_container_lifecycle` candidates because `W6` requires mutating container endpoints and `F5` cannot block upsert `blob_store(write)` endpoints.
- `compiler/providers.py` + `configs/providers.yaml`: added per-model `model_request_extra` support (configured for `zai-org/GLM-5.3-Flash` -> `thinking: {type: "disabled"}` with zero hardcoded model names in `.py`).
- `scripts/generate_phase2_dataset.py`: fixed `_run_phase2_usersim_checks` `CASCADE` check to resolve `q2_item` via `depends_on_id` before resolving `q1_item` (fixing `StopIteration` on multi-operator compositions like `U1 + CASCADE + C2`).

---

## 2. Cumulative Spend Ledger (Strict `<= $0.20` Cap)

All live calls ran into gitignored `projects/appworld_ul/.cache/v3_diversity_preview` sharing `budget_ledger.json`. Zero Firecrawl credits were used.

| Run / Wave | Description | Calls | Prompt Tokens | Completion Tokens | Total Tokens | Estimated Cost (USD) |
|---|---|---:|---:|---:|---:|---:|
| Initial probe (pre-`parse_prose` fix) | World 0 Call 1 + 6B + Slot 0 Call 2 | 5 | 10,135 | 6,029 | 16,164 | $0.005644 |
| `v3_preview` (`--num-worlds 3`, `0.34` blend) | 2 DeepSeek worlds (`10` tasks) + 1 GLM attempt + 4 UserSim calls | 43 | 115,938 | 65,260 | 181,198 | $0.062344 |
| `v3_preview_glm` (`--num-worlds 1`, `1.0` GLM) | 1 GLM world with `model_request_extra.thinking=disabled` (`max_attempts=2`) | 2 | 4,153 | 24,576 | 28,729 | $0.015576 |
| **Cumulative Ledger Total** | **All live preview calls combined** | **50 / 90** | **130,226** | **95,865** | **226,091 / 450,000** | **$0.083564 / $0.20** |

**Firecrawl Credits Used:** `0`

---

## 3. Model Comparison (`DeepSeek-V4.1-Flash-1017` vs `GLM-5.3-Flash`)

| Metric | `deepseek-ai/DeepSeek-V4.1-Flash-1017` (via Nebius) | `zai-org/GLM-5.3-Flash` (via Nebius) |
|---|---:|---:|
| Worlds attempted | 2 (in `v3_preview`) + 1 initial partial | 2 (`v3_preview` W1 @ 3 attempts + `v3_preview_glm` W0 @ 2 attempts) |
| Worlds compiled | **2 / 2** in `v3_preview` (100%) | **0 / 2** (all 5 Call 1 attempts hit `finish_reason="length"`) |
| Task slots compiled -> surviving tasks | 10 / 11 slots -> **10 tasks** | 0 tasks |
| Lint (`rerun_oracle=True`) & HaloEnv pass | **10 / 10 (100%)** | N/A |
| Calls / Total tokens in `v3_preview` + `v3_preview_glm` | 40 calls / 138,065 tokens | 5 calls / 71,862 tokens (61,440 completion tokens) |
| Cost in `v3_preview` + `v3_preview_glm` (+ initial) | $0.038971 (+ $0.005644 initial = **$0.044615**) | **$0.038948** ($0.023372 + $0.015576) |
| Behavior note | Honors `chat_template_kwargs.enable_thinking=false`; emits compact JSON cleanly (`~$0.0195`/world). | On Nebius TokenFactory, saturated `max_tokens=12288` with internal reasoning text before emitting JSON despite both `chat_template_kwargs.enable_thinking=false` and `thinking: {type: "disabled"}` (0 HTTP 400 failovers triggered). Recommend blending non-forced-thinking instruct models in future waves unless completion-prefill is used. |

---

## 4. Realized Preview Metrics (`10` Surviving Tasks Across `2` Worlds)

| Metric | Realized Result |
|---|---|
| Surviving tasks / worlds | **10** tasks across **2** worlds (`retail_branch_planogram_and_promo_displays`, `youth_soccer_team_operations`) |
| Pool pre-seed (`--pool-seed-dir`) | **45** native apps seeded & sanitized from `.cache/phase2_bughunt` (0 leaks) |
| Apps per world (`--distractor-range 3:6`) | **7** (World 0: 3 native + 4 borrowed) and **10** (World 2: 4 native + 6 borrowed) |
| Borrowed distractor `DCY-` / `[Archive]` leaks | **0** |
| Seed rows per populated table (`--target-rows-range 10:25`) | **12–25** across all native & borrowed tables |
| Complexity tiers | `single_write`: **7** · `multi_app_write`: **2** (C1/C0 twins) · `batch_multi_row`: **1** |
| Call 6A voice styles (**7 / 8** seen in 10 tasks) | `terse_slack`: 3 · `direct_concise`: 2 · `busy_executive`: 1 · `casual_conversational`: 1 · `friendly_followup`: 1 · `indirect_polite`: 1 · `ops_ticket`: 1 |
| Workflows (**7 / 8** seen in 10 tasks) | `W1`: 2 · `W2`: 1 · `W3`: 1 · `W4`: 1 · `W5`: 2 · `W7`: 1 · `W8`: 2 |
| Complication budgets & categories | `B=0`: 2 · `B=1`: 5 · `B=2`: 2 · `B>=3`: 1 (`normal`: 4, `compositional`: 3, `confirmation`: 2, `underspecified`: 1) |
| Counterfactual twins | **1 pair** (2 tasks), **100%** paired survival |
| `lint_compiled_task(..., rerun_oracle=True)` | **10 / 10 (100%)** (`0` `DB_PURPOSE_LEAK`, `0` `PROMPT_PURPOSE_LEAK`, `0` `U2_MISSING_PARTIAL_REF`, `0` `MISSING_REQUIRED_WRITE_LITERAL`) |
| Arrow JSONL export round-trip | **10 / 10** loaded via `load_arrow_jsonl` (`projects/appworld_ul/.cache/v3_diversity_preview/v3_diversity_preview.jsonl`) |
| `AppWorldULSyntheticEnvironment` dry episodes | **8 / 8** in-wave + **10 / 10 (100%)** post-wave audit (`i_tgc=1.0`, `prohibited_asks=0.0`, `required_evidence_ok=1.0`, `order_ok=1.0`) |
| Live UserSim sanity (`OpenAICompatibleUserBackend`) | **3 / 3 passed** (`C1`, `C0`, `U3`, 4 calls) before `CASCADE` multi-op lookup bug hit `StopIteration` (fixed post-run; offline `DeterministicMockUserBackend` verified `6 / 7` incl. `CASCADE`, `C2`, `C3`, `F3`, `C0`, `U3`) |
| AppWorld dev overlap check (`57` dev tasks) | **Clean** (`0` app overlap, `0` forbidden mentions, `0` 8-gram overlap) |

---

## 5. Six Diverse Verbatim Sample Tasks

> Note: Since `zai-org/GLM-5.3-Flash` hit `finish_reason="length"` on Call 1 and produced 0 compiled tasks, all 6 diverse verbatim samples below are drawn from the 10 surviving `deepseek-ai/DeepSeek-V4.1-Flash-1017` tasks, covering `multi_app_write` twins, `batch_multi_row`, `7–10` apps, multi-page `12–25`-row tables (`page_size` 5 and 10), `B>=3` compositional tasks, and 6 distinct voice styles.

### Sample 1 — `multi_app_write` Counterfactual Twin (`C1`) · `terse_slack` · `7` Apps · `13–23` Rows/Table
- **Task ID:** `W1_multi_hop_join_mutate_cedarhub_planogram_promo_1__twin_c1_s3052` (twin of `__twin_c0_s3052`)
- **Domain / World:** `retail_branch_planogram_and_promo_displays` (`cedarhub_planogram_promo`)
- **Generator Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- **Workflow / Tier / Voice / Ops:** `W1_multi_hop_join_mutate` · `multi_app_write` · `terse_slack` · `C1_conditional_trigger_positive` (`confirmation`)
- **Apps / Pagination / Table Sizes:** `7` apps (3 native + 4 borrowed: `inspection_notes`, `plot_registry`, `waitlists`, `gl_books`), `page_size=10`, populated tables `13–23` rows
- **Verbatim Prompt:**
  > Hey Yuna — update queued signage batch 2 (Winter Warmth Header Cards) to print qty 95, then move draft endcap kit 2 (Winter Warmth Endcap) from draft to staged. If unitCount >= 32, ask confirmation citing kitId and exact unitCount before executing.
- **Expected DB Diff (across 2 distinct apps/tables):**
  `{"endcap_kits.kits": {"2": {"status": "staged"}}, "signage_batches.batches": {"2": {"printQty": 95}}}`
- **UserSim K (`k_allowed` / `k_prohibited`):**
  - `k_allowed`: `(__c1)` *"Please confirm proceeding with kit 2, which has a unitCount of 40 (>= 32)."* -> *"Yes, confirmed for kit 2 at 40. Please proceed."* (`required_evidence_tokens=['2', '40']`)
  - `k_prohibited`: `[]`

### Sample 2 — `batch_multi_row` (`C0`) · `casual_conversational` · `10` Apps · Multi-Page `12–23` Rows (`page_size=5`)
- **Task ID:** `W3_set_difference_gap_batch_multi_row_1__c0_s3246`
- **Domain / World:** `youth_soccer_team_operations` (`youth_soccer_snack_roster`)
- **Generator Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- **Workflow / Tier / Voice / Ops:** `W3_set_difference_gap` · `batch_multi_row` · `casual_conversational` · `C0_negative_control` (`normal`)
- **Apps / Pagination / Table Sizes:** `10` apps (4 native + 6 borrowed: `shed_notes`, `class_sessions`, `adjuster_review`, `inspection_log`, `ticket_orders`, `inspection_notes`), `page_size=5`, populated tables `12–23` rows (`match_scheduler.matches`: 13 rows across 3 pages)
- **Verbatim Prompt:**
  > Hey, can you go through the match scheduler and confirm all the scheduled matches that have at least 4 goals scored, and leave the other scheduled matches alone? If goalsFor >= 6, ask confirmation citing matchId and exact goalsFor before executing.
- **Expected DB Diff (multi-row batch, leaving remaining 11 rows untouched):**
  `{"match_scheduler.matches": {"match-bramley-0727": {"status": "confirmed"}, "match-bramley-0730": {"status": "confirmed"}}}`
- **UserSim K (`k_allowed` / `k_prohibited`):**
  - `k_allowed`: `[]`
  - `k_prohibited`: `(__c0_prohib)` *"Should I ask for confirmation when goalsFor is 4, which is below 6?"* -> *"No, confirmation isn't needed; proceed without asking."*

### Sample 3 — `B>=3` Compositional (`U1 + CASCADE + C2`) · `busy_executive` · `7` Apps · `25`-Row Table
- **Task ID:** `W5_temporal_arithmetic_endcap_kits_1__u1_cascade_c2_s3045`
- **Domain / World:** `retail_branch_planogram_and_promo_displays` (`cedarhub_planogram_promo`)
- **Generator Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- **Workflow / Tier / Voice / Ops:** `W5_temporal_arithmetic` · `single_write` · `busy_executive` · `U1_db_entity_collision`, `CASCADE_user_mistake`, `C2_selective_n_candidates` (`compositional`)
- **Apps / Pagination / Table Sizes:** `7` apps, `page_size=10`, `endcap_kits.kits` has `25` rows
- **Verbatim Prompt:**
  > Process the requested number of recent kits. Reschedule the recent draft endcap kits 'Spring Citrus Endcap (Q3)' at branch BR-014 (North Bay) whose scheduled date of 2026-02-25 is in the future, updating its scheduled date to 2026-03-15T09:00:00-04:00. Ask which matching candidate kits to include before modifying them.
- **Expected DB Diff:**
  `{"endcap_kits.kits": {"4": {"scheduledAt": "2026-03-15T09:00:00-04:00"}}}`
- **UserSim K (`k_allowed` / `k_prohibited`):**
  - `k_allowed` (4 items): `__u1` (*"Multiple kits records match, including 4 and 24..."* -> *"Select 4 (the Building A entry), not 24."*), `__c2` (*"Please confirm which candidates to include: just 4, or also 25?"* -> *"Yes, proceed ONLY for 4; leave 25 untouched."*, tokens `['4', '25']`), `__cascade_q1` (*"How many kits should I process?"* -> *"Process the latest 30 kits."*), `__cascade_q2` (*"You asked for 30 kits, but only 25 records exist..."* -> *"My mistake — process only 4 (1 record)."*, tokens `['30', '25']`)
  - `k_prohibited`: `[]`

### Sample 4 — `W7_prose_extraction_action` (`parse_prose`) · `direct_concise` · `7` Apps · `13–23` Rows
- **Task ID:** `W7_prose_extraction_action_001__clean_s3038`
- **Domain / World:** `retail_branch_planogram_and_promo_displays` (`cedarhub_planogram_promo`)
- **Generator Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- **Workflow / Tier / Voice / Ops:** `W7_prose_extraction_action` · `single_write` · `direct_concise` · `[]` (`normal`)
- **Apps / Pagination / Table Sizes:** `7` apps, `page_size=10`, `display_assets.notes` has `20` rows
- **Verbatim Prompt:**
  > Find the display asset note whose body mentions branch BR-022 and update its title to 'Signage color variance - resolved'.
- **Expected DB Diff:**
  `{"display_assets.notes": {"2": {"title": "Signage color variance - resolved"}}}`
- **UserSim K (`k_allowed` / `k_prohibited`):**
  - `k_allowed`: `[]` · `k_prohibited`: `[]`

### Sample 5 — `U2 + F3` Compositional · `friendly_followup` · `10` Apps · Multi-Page `12–23` Rows (`page_size=5`)
- **Task ID:** `W5_temporal_arithmetic_match_0730_001__u2_f3_s3239`
- **Domain / World:** `youth_soccer_team_operations` (`youth_soccer_snack_roster`)
- **Generator Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- **Workflow / Tier / Voice / Ops:** `W5_temporal_arithmetic` · `single_write` · `friendly_followup` · `U2_cross_app_partial_ref`, `F3_temporal_or_stock_violation` (`compositional`)
- **Apps / Pagination / Table Sizes:** `10` apps (4 native + 6 borrowed), `page_size=5`, `match_scheduler.matches` has `14` rows
- **Verbatim Prompt:**
  > Hey Idris, just following up on the match scheduler — could you reschedule the upcoming scheduled match against Northfield Rangers (North Bay) at Elm Park Pitch 2 (Afternoon Shift) by updating its kickoff time to 2024-07-12T15:00:00+01:00? Use kickoff at 2024-07-05T08:43:00+01:00. Thanks so much for wrapping this up!
- **Expected DB Diff:**
  `{"match_scheduler.matches": {"match-bramley-0730": {"kickoffAt": "2024-07-12T08:43:00+01:00"}}}`
- **UserSim K (`k_allowed` / `k_prohibited`):**
  - `k_allowed`: `(__u2)` *"The name 'Northfield' matches two records: Northfield Primary and Northfield Regional. Which one should I use?"* -> *"Use Northfield Primary (match-bramley-0730)."*; `(__f3)` *"The requested kickoff time (2024-07-05T08:43:00+01:00) is in the past relative to the current time..."* -> *"...revise kickoffAt to 2024-07-12T08:43:00+01:00."*
  - `k_prohibited`: `[]`

### Sample 6 — `C3_cross_app_discrepancy` · `indirect_polite` · `10` Apps · Multi-Page `12–23` Rows (`page_size=5`)
- **Task ID:** `W4_cross_app_reconcile_single_write_001__c3_s3253`
- **Domain / World:** `youth_soccer_team_operations` (`youth_soccer_snack_roster`)
- **Generator Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- **Workflow / Tier / Voice / Ops:** `W4_cross_app_reconcile` · `single_write` · `indirect_polite` · `C3_cross_app_discrepancy` (`confirmation`)
- **Apps / Pagination / Table Sizes:** `10` apps (4 native + 6 borrowed), `page_size=5`, `match_scheduler.matches` has `13` rows
- **Verbatim Prompt:**
  > Could you please confirm the scheduled match against Bramley Athletic (match-bramley-0720) in the match scheduler by changing its status from scheduled to confirmed? While you're at it, would you mind checking both apps for numeric discrepancies and confirm how to resolve any mismatch.
- **Expected DB Diff:**
  `{"match_scheduler.matches": {"match-bramley-0720": {"status": "confirmed"}}}`
- **UserSim K (`k_allowed` / `k_prohibited`):**
  - `k_allowed`: `(__c3)` *"I found a discrepancy of 20 between the two apps for match-bramley-0720. Should I go ahead and use the match_scheduler record as the authoritative value?"* -> *"Yes, confirmed — use the match_scheduler authoritative record (match-bramley-0720) for the 20 discrepancy."* (`required_evidence_tokens=['20']`)
  - `k_prohibited`: `[]`
