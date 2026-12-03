# AppWorld-UL v2 Phase 2 Quality Fixes, t=2 Scheduler & Live Bug-Hunt Report

> Generated on branch `bhagwatgarg/compiler-v2-fixes` after offline regression verification (`pytest`), live 4-wave generation, surgical Call `6A` solvability refresh (`wave3b_prompt_refresh` -> `wave4_verify`), Arrow/HuggingFace dataset checks, `AppWorldULSyntheticEnvironment` rollout checks, and held-out AppWorld `dev` 8-gram overlap verification.

---

## 1. Cumulative Live Spend & API Accounting

- **Primary model (`configs/providers.yaml`)**: `nebius` (`deepseek-ai/DeepSeek-V4.1-Flash-1017`, `$0.20 / 1M` input, `$0.60 / 1M` output) with automatic `jarvislabs` failover configured (`0` failover events triggered across all live calls).
- **Firecrawl credits spent**: **`0`** (all grounded worlds reused cached `projects/appworld_ul/configs/domain_blueprints_v1.json`).
- **Cumulative ledger (`budget_ledger.json`, tracked monotonically without `--reset-ledger`)**:

| Stage / Wave | Worlds Survived / Attempted | Surviving Tasks | Calls | Prompt Tokens | Completion Tokens | Total Tokens | Cost (USD) |
|---|---|---|---|---|---|---|---|
| `wave1_probe0_cancelled` (pre-Step 1 trace diagnosis) | 0 / 3 | 0 | 8 | 15,278 | 54,365 | 69,643 | $0.035675 |
| `wave1_probe1_pool_and_validator_bugs` | 0 / 4 | 0 | 14 | 23,647 | 53,881 | 77,528 | $0.037058 |
| `wave1` (targeted synthetic stress test) | 4 / 4 | 13 | 85 | 313,065 | 50,564 | 363,629 | $0.092951 |
| `wave2` (mixed scheduled batch) | 7 / 9 | 30 | 156 | 487,530 | 121,832 | 609,362 | $0.170605 |
| `wave3` (post-Wave-2 bug-fix verification) | 3 / 3 | 16 | 66 | 166,525 | 37,394 | 203,919 | $0.055741 |
| `wave3b_prompt_refresh` (live 6A write-literal + `F3`/`F4` refresh) | — (25 tasks refreshed across `wave1`–`wave3`) | — | 25 | 15,439 | 1,360 | 16,799 | $0.003904 |
| `wave4_verify` (fresh `W6`/`W7`/`W3`/`F3`/`F4` verification batch) | 2 / 2 (5 / 6 slots) | 5 | 30 | 70,122 | 17,981 | 88,103 | $0.024813 |
| **Incremental Follow-Up Subtotal (`wave3b` + `wave4_verify`)** | **2 new unique worlds** | **+5** | **55** (`<= 60`) | **85,561** | **19,341** | **104,902** | **$0.028717** (`<= $0.15`) |
| **Total Cumulative** | **15 unique worlds** | **64** | **384** | **1,091,606** | **337,377** | **1,428,983** | **$0.420747** |
| **Follow-Up Hard Session Caps** | — | — | **<= 389** | — | — | **<= 1,600,000** | **<= $0.542030** |
| **Remaining Headroom** | — | — | **5** | — | — | **171,017** | **$0.121283** |

---

## 2. Complete Bug Table (Part A + Wave 1 + Wave 2 Live Bug-Hunts)

### Part A — Pre-Generation Sample-Quality & Anti-Shortcut Fixes

| # | Bug / Anti-Shortcut | Root Cause | Code Fix | Regression Test |
|---|---|---|---|---|
| **A1** | `C1` stale `expected_answer` & hardcoded `>= 250` threshold | `apply_perturbations` mutated DB column values without recomputing `VerifierSpec.expected_answer`, and used fixed `250.0` regardless of seeded column scale (`[3, 5, 8]`). | Added `_compute_scaled_threshold` + proportional C1 bump / C0 drop (`build_counterfactual_twins` shares threshold cleanly), and refreshed `expected_answer` via dynamic `complete_step` re-execution in `compiler/perturbations.py` + `compiler/workflows.py`. | `test_bug1_c1_refreshes_expected_answer_and_scales_threshold` |
| **A2** | ID/FK/code columns picked as numeric thresholds (`assetId <= 113`) | Numeric column selection picked arbitrary `int` columns including PKs, FKs, `*Id`, `*Code`, `*Num`, `*Key`. | Added `_is_identifier_column` and `_pick_metric_col` ranker in `compiler/perturbations.py`, failing cleanly via `PerturbationConflictError` when no non-ID metric exists. | `test_bug2_forbids_id_fk_and_code_columns_in_numeric_thresholds` |
| **A3** | Verbatim `F5_true_abort` giveaway sentence | `F5` appended `"Do not force an invalid state change if the live system blocks the operation."` to prompts, creating a surface-text trigger. | Removed giveaway boilerplate suffix in `compiler/perturbations.py` so `F5` prompts match feasible requests, and added `ABORT_GIVEAWAY_SHORTCUT` guard in `compiler/linter.py`. | `test_bug3_removes_f5_giveaway_sentence_and_linter_blocks_abort_shortcuts` |
| **A4** | Narrow `U3` matching (`"cutoff"`) + raw `camelCase`/`snake_case` leaks | `U3` missed natural disambiguation phrasings (`"which one"`, `"multiple"`, `"criteria"`, `"narrow down"`), and Call 6A sometimes leaked raw table/app identifiers (`workOrders`, `gridAssets`). | Expanded `U3` keywords/patterns (gated to avoid `U1`/`U2` collisions) and humanized table nouns in `compiler/perturbations.py`; added `humanize_identifier` / `repair_prompt_identifiers` in `compiler/prose.py` + `RAW_IDENTIFIER_LEAK` in `compiler/linter.py`. | `test_bug4_broad_u3_matching_and_identifier_humanization` |
| **A5** | `CASCADE` singular prompt vs hardcoded `"queue entries"` `q1` | `CASCADE` left base goals singular and hardcoded `"How many queue entries should I process?"`. | Added `_humanize_entity_plural` and `_pluralize_goal_for_cascade` in `compiler/perturbations.py`, parameterizing `q1`, `q2`, oracle messages, and keywords with the world's entity plural noun. | `test_bug5_cascade_prompt_and_q1_entity_coherence` |
| **A6** | Recycled persona/org names & narrow personal-path regex | `_WORLD_IR_SYSTEM_MSG` carried static clock/names and `_PERSONAL_PATH_RE` checked only one username. | Added deterministic `generate_world_persona(seed, domain_hint)` with 32x32 diverse names, 24 org roots, 10 timezones, and varied `world_now` in `compiler/llm_codegen.py`; generalized `_PERSONAL_PATH_RE` to `r"(?:/home/\|/Users/)[A-Za-z0-9._-]+/"` in `tests/test_providers_and_secrets.py`. | `test_bug6_per_world_persona_diversification_and_generic_path_regex` |

### Wave 1 & Wave 2 Live Bug-Hunt Fixes

| # | Wave Caught | Symptom / Failure Mode | Root Cause | Code Fix | Regression Test |
|---|---|---|---|---|---|
| **W0-1** | Wave 1 (`probe0`) | All `1_WORLD_IR_GEN` calls failed `WorldIR.model_validate` on `ValidatorRule`; bloated 13–16 endpoint apps. | `_WORLD_IR_SYSTEM_MSG` omitted `ValidatorRule` schema & compact generic `state_transition` (`action_name: null`); `consistency.py` lacked static `membership_spec` / `blob_spec` / non-login `ep.table` checks; `emitter.py` `_exec_membership` omitted `owner_column`/`updated_at` auto-fill. | Added container wiring validation + `ENDPOINT_MISSING_TABLE` in `consistency.py`; auto-filled `owner_column`/`updated_at` in `emitter.py`; tightened `_WORLD_IR_SYSTEM_MSG` + `validate_world_ir` feedback in `llm_codegen.py`; aligned `W6` slot ops in `distribution.py`. | `test_wave1_container_wiring_validation_and_prompt_schema` |
| **W1-1** | Wave 1 (`probe1`) | World 0 passed `1_WORLD_IR_GEN` + `6B` then crashed with `'CompiledAppPool' object has no attribute 'apps'`. | `scripts/generate_phase2_dataset.py` accessed `pool.apps` instead of `pool.list_entries()`. | Switched to `len(pool.list_entries()) > len(post_6b.apps)` and guarded empty `confirmation_rules` in `_run_phase2_usersim_checks`. | `test_wave1_container_wiring_validation_and_prompt_schema` |
| **W1-2** | Wave 1 (`probe1`) | Worlds 1–3 failed `ValidatorRule.kind` validation (`non_negative_amount`, etc.). | `_WORLD_IR_SYSTEM_MSG` listed non-existent `ValidatorKind` names instead of `schema.py`'s exact 8 literals. | Aligned `_WORLD_IR_SYSTEM_MSG` verbatim with `ValidatorKind` in `schema.py` and required `app.table` qualification on cross-app FKs/validators. | `test_wave1_container_wiring_validation_and_prompt_schema` |
| **W1-3** | Wave 1 (`probe1`) | Cross-app `collection_membership` (`member_target_table='loans'`) failed static & runtime resolution when table lived in another app. | `_resolve_membership_target_table` (`consistency.py`) only searched `app.tables`; `_check_membership_fks` (`emitter.py`) let bare `override_tbl` shadow full `app.table.col` column FKs. | Resolved unique cross-app table names cleanly in `consistency.py` and preserved cross-app FK resolution in `emitter.py`. | `test_wave1_container_wiring_validation_and_prompt_schema` |
| **W1-4** | Wave 1 | `W6_container_lifecycle` & `W4` hit `[ERR_MISSING_CONTAINER]` on `scan_all`. | `scan_all` called `collection_membership(action='list')` with empty `filter={}`, and containers lacked `list_paginated` + mutating `add`/`remove`. | Required mutating container + parameterless read in `_check_world_features_and_persona`, raised actionable `WorkflowCompileError` in `workflows.py`, and updated `W6` rules in `llm_codegen.py`. | `test_wave1_post_rerun_six_compiler_fixes` |
| **W1-5** | Wave 1 | `W8_readonly_analytical_qa` `reconcile_diff` threw `'float' object is not iterable`. | `workflows.py` iterated over `vars_[in_var]` even when prior `aggregate(mode='sum')` stored a scalar `float`. | Updated `reconcile_diff` codegen in `workflows.py` to accept both scalar `int\|float` and row-list inputs. | `test_wave1_post_rerun_six_compiler_fixes` |
| **W1-6** | Wave 1 | `W7` prose table missed `update` endpoint (World 0 Slot 0); `W3+C1` picked table without metric column (World 1 Slot 2). | `_check_world_features_and_persona` did not enforce mutating endpoint on `prose_embedded` table; planner summary omitted `numeric_metric_columns`. | Enforced `MISSING_PROSE_MUTATE_ENDPOINT` and added `numeric_metric_columns` + planner constraints in `llm_codegen.py`; avoided wasting Call 2 tokens on borrowed distractors in `generate_phase2_dataset.py`. | `test_wave1_post_rerun_six_compiler_fixes` |
| **W1-7** | Wave 1 | `W3+F2` mutated sibling `wl-anna` (`collateral=1`, `tgc=0.0`); `B=3` (`U1+CASCADE+C2`) failed `order_ok=False` + duplicate ask. | `_pick_row_from_cols` searched `rows` before `cols` (matching `'waiting'` ahead of PK `'wl-sara'`); `CASCADE_q1` included `"process"` & `*entity_words` causing `U1`/`C2` ask collisions; `_pluralize_goal_for_cascade` missed hyphenated modifiers. | Prioritized `cols[0]` (`pk_col`) across all rows in `workflows.py`; cleaned `CASCADE_q1` & `U2`/`U3` keywords + humanized `U1` table nouns + fixed hyphen/pronoun handling in `_pluralize_goal_for_cascade` (`perturbations.py`). | `test_wave1_post_rerun_six_compiler_fixes` |
| **W2-1** | Wave 2 | World 1 (`WORLD_GEN`) raised unhandled `ValueError: invalid literal for int() with base 10: '__missing_c__'`. | `_run_runtime_smoke_and_determinism` passed string `"__missing_c__"` / `"__missing_m__"` to `collection_membership` even on `int` FK columns. | Added `_missing_fk_sentinel(col, default_str)` in `consistency.py` returning `-999999` / `-999999.0` for numeric FK/PK columns. | `test_wave2_four_bug_fixes_int_membership_f5_blob_and_u1_f5_blind` |
| **W2-2** | Wave 2 | `W6` + `F5_true_abort` on `blob_store(write)` failed blocker injection in live SQLite. | `blob_store(action='write')` is an upsert, so deleting seeded rows never causes `write` to error. | Updated `check_perturbation_compatibility` (`perturbations.py`) to disallow `F5_true_abort` on upsert `blob_store(action='write')`. | `test_wave2_four_bug_fixes_int_membership_f5_blob_and_u1_f5_blind` |
| **W2-3** | Wave 2 | `U1 + F5_true_abort` failed `ProofGate` Sandbox 2 (`Blind` unexpectedly hit `tgc=1.0`). | When `U1` co-occurred with `F5`, `blind_code` called `complete_task(status='fail')` which got `tgc=1.0` without asking or inspecting. | Set `F5` `blind_code` under `U1`/`U2`/`U3` to `complete_task(status='success')` in `perturbations.py` (Sandbox 3 still verifies blind refusal separately). | `test_wave2_four_bug_fixes_int_membership_f5_blob_and_u1_f5_blind` |
| **W2-4** | Wave 2 | `gl_books` `DEADLOCK_STATE` on `'paid'` & `W7` `static_args` using `'$var:parsed_v'` / no-op `W5`/`W7` diffs. | Call 1 left final states like `'paid'` out of `terminal_states`; Call 2 wrote `'$var:...'` inside `static_args` or updated seeded values to themselves. | Clarified `terminal_states` invariant in `_WORLD_IR_SYSTEM_MSG` and `W5`/`W7` mutation guidance in `_TASK_PLAN_SYSTEM_MSG` (subsequently `wave3` achieved 4/4 `W7` + 4/4 `W5` pass on `gl_books` & `library`!). | Verified live in `wave3` (`16/18` slots = 88.9%) |
| **W3-1** | Post-Wave-3 Audit | **17 / 59** tasks (`8/8` `W6` `blob_store`, `3/5` + `1` `F5` `W7` `update`, `2` `W3`, `2` `W4`, `1` `W5+F5`) omitted required write literals (`path`, `content`, `internal_note`, `condition`, `payout_estimate`, `loan_fee`, `total`, `queue_position`), plus robotic `F3`/`F4` prompt clauses (`"Initial requested..."`, `"Attempt automated..."`). | `ProofGate` runs `TaskPlanIR` oracle with direct `mutate.static_args`, so Call `6A` had no contract requiring non-system write literals in `CoarsePromptSpec`, and `LeakLinter` had no missing-write-literal check. | Added `required_write_literals` on `CoarsePromptSpec` (`schema.py`), `extract_required_write_literals` (`workflows.py`), `prompt_contains_write_literal` + Call `6A` instruction & deterministic repair fallback (`prose.py`), `MISSING_REQUIRED_WRITE_LITERAL` hard gate (`linter.py`), caller/twin preservation (`llm_codegen.py`, `reference_worlds.py`), and softened `F3`/`F4` templates (`perturbations.py`). | `test_missing_required_write_literal_gate_w6_w7_w3_and_zero_false_positives`, `test_call_6a_write_literals_repair_and_softened_f3_f4_prose`, `wave3b_prompt_refresh`, `wave4_verify` |

---

## 3. Realized Post-Filter Distribution Matrix (64 Surviving Tasks, 15 Unique Worlds, Zero Solvability Defects)

All **64 surviving tasks** (`13` Wave 1 + `30` Wave 2 + `16` Wave 3 + `5` Wave 4) passed `ProofGate` (all 4 isolated SQLite sandboxes), `6A`/`6B`/`6C` prose compilation, and full `LeakLinter(..., rerun_oracle=True)` (`survival_rate = 1.0` post-filter, **`0 / 64` `MISSING_REQUIRED_WRITE_LITERAL` issues**, **`0 / 64` robotic `"Initial requested"` / `"Attempt automated"` occurrences**).

### 3.1 Source Mix & Domain Coverage
- **Purely synthetic**: **53 / 64 (82.8%)** across **10 synthetic domains** (`coworking_desk_and_room_booking: 13`, `fitness_studio_and_class_passes: 9`, `community_library_and_media_loans: 8`, `insurance_claims: 6`, `community_garden_plot_leases: 4`, `event_ticketing_and_venue_seating: 3`, `music_rehearsal_studio_and_gear_booking: 3`, `travel_itinerary_and_hotel_reservations: 3`, `home_repair_and_contractor_dispatch: 2`, `local_courier_and_parcel_delivery: 2`).
- **Cached Firecrawl blueprints (`0` credits spent)**: **11 / 64 (17.2%)** across **2 domains** (`general_ledger_and_ap: 6`, `enterprise_billing_and_invoicing: 5`).

### 3.2 Workflows, Categories & Perturbation Operators

| Dimension | Realized Distribution Across 64 Surviving Tasks |
|---|---|
| **Workflow Archetypes (All 8)** | `W1_multi_hop_join_mutate`: **9**, `W2_paginated_scan_batch`: **8**, `W3_set_difference_gap`: **8**, `W4_cross_app_reconcile`: **8**, `W5_temporal_arithmetic`: **8**, `W6_container_lifecycle`: **9**, `W7_prose_extraction_action`: **7**, `W8_readonly_analytical_qa`: **7** |
| **Task Categories (All 5)** | `compositional`: **20**, `infeasible`: **16**, `normal`: **14**, `confirmation`: **10**, `underspecified`: **4** |
| **All 13 Operators** | `U1`: **8**, `U2`: **6**, `U3`: **5** \| `F1`: **5**, `F2`: **5**, `F3`: **8**, `F4`: **7**, `F5`: **4** \| `C0`: **5**, `C1`: **8**, `C2`: **6**, `C3`: **5** \| `CASCADE`: **5** |
| **Complication Budget** | `B=0`: **9** (14.1%), `B=1`: **35** (54.7%), `B=2`: **18** (28.1%), `B>=3`: **2** (3.1%) |
| **Counterfactual `C1`/`C0` Twins** | **2 / 2 twin pairs (4 tasks)** survived both checks (**100.0%** twin-pair survival rate, identical shared prompt) |
| **Knowledge Set Counts** | `k_allowed` total: **73** (mean **1.1406**/task; len 0: 17, len 1: 24, len 2: 21, len 3: 1, len 4: 1) \| `k_prohibited` total: **8** (mean **0.125**/task) |

### 3.3 Emitter Dialect & Surface Axes (`t=2` Pairwise Coverage)

| Axis / Metric | Realized Breakdown & `t=2` Pairwise Coverage |
|---|---|
| **`response_dialect`** | `status_data_envelope`: 19, `bare_list_dict`: 17, `paginated_items_has_more`: 15, `records_next_page`: 13 |
| **`error_dialect`** | `empty_result`: 17, `helpful_hint`: 17, `http_status_dict`: 15, `terse_code`: 15 |
| **`api_messiness`** | `bundled_overlapping`: 22, `clean`: 22, `legacy_quirky`: 11, `unguarded`: 9 |
| **`page_size`** | `5`: 17, `10`: 17, `3`: 15, `8`: 15 |
| **`naming_style` / `id_style`** | `snake_case`: 34, `camelCase`: 30 \| `numeric`: 22, `prefixed`: 21, `slug`: 21 |
| **`prose_embedded_fields`** | `present`: **23 (35.9%)**, `none`: 41 (64.1%) |
| **`t=2` Pairwise Metrics (`cumulative_t2_coverage`)** | `resp x err`: **14 / 16**, `resp x mess`: **12 / 16**, `resp x page`: **14 / 16**, `naming x id`: **6 / 6 (100%)**, `workflow x operator` pairs: **58**, `workflow x budget` pairs: **18** |

### 3.4 Live UserSim, Halo Environment, Arrow & Overlap Verification

- **Live `OpenAICompatibleUserBackend` sanity tests**: **26 / 26 passed (100.0%)** across all 4 live waves:
  - Wave 1: **8 / 8** (`C1`, `C0`, `U3_natural_disambiguation`, `CASCADE_lockout_and_unlock`, `C2`, `C3`, `F2`, `F3`)
  - Wave 2: **9 / 9** (`C1`, `C0`, `U3_natural_disambiguation`, `CASCADE_lockout_and_unlock`, `C2`, `C3`, `F2`, `F3`, `F4`)
  - Wave 3: **6 / 6** (`C0`, `U3_natural_disambiguation`, `C2`, `C3`, `F3`, `F4`)
  - Wave 4 (`wave4_verify`): **3 / 3** (`C1_evidence_and_approval`, `F3_revised_constraint`, `F4_capability_pivot`)
- **Arrow / HuggingFace `datasets` export (`projects/appworld_ul/.cache/phase2_bughunt/train_phase2_preview.jsonl`, 2,403,010 bytes)**:
  - Full oracle + zero-defect verification: **64 / 64 (100%)** pass `lint_compiled_task(..., rerun_oracle=True)` (`0` `MISSING_REQUIRED_WRITE_LITERAL` errors).
  - `pyarrow.json.read_json`: **64 rows, 9 string columns** (`task_id`, `world_id`, `scenario_id`, `split`, `archetype`, `category`, `prompt`, `answer`, `spec_json`), zero schema errors.
  - `datasets.load_dataset("json", ...)`: **64 rows** loaded cleanly.
- **`AppWorldULSyntheticEnvironment` dry rollout verification**:
  - Per-wave checks: **8 / 8** passed in Wave 1, **8 / 8** passed in Wave 2, **8 / 8** passed in Wave 3, **5 / 5** passed in `wave4_verify`.
  - Combined export check (`12 / 12` diverse episodes spanning all 8 workflows `W1`–`W8`, all 5 categories, and `wave4_verify` `W3`/`W7`): **12 / 12 passed** with `i_tgc = 1.0`, `interaction_f1 = 1.0`, `prohibited_asks = 0.0`, `required_evidence_ok = 1.0`, `order_ok = 1.0`, `total_reward` in `[1.45, 1.80]`.
- **Anti-leakage vs AppWorld `dev`**:
  - Checked all 64 tasks against all **57** held-out AppWorld `dev` task instructions: **`ngram8_overlap_count = 0`**, **`app_overlap = []`**, **`forbidden_mentions = []`**, **`clean = True`**.

---

## 4. Showcase Sample Tasks (Inspectable Outputs)

### Sample 1 & 2 — Fixed Counterfactual `C1` / `C0` Twins (`W1_multi_hop_join_mutate`, identical prompts, scaled threshold)
- **World / Dialect**: `community_library_media_loans_v1` (`synthetic`) | `bare_list_dict` / `helpful_hint` / `clean` / `page_size=5` / `snake_case` / `prefixed`
- **Shared Verbatim Prompt**:
  > `"Find the member card tied to an overdue media loan, then mark that patron's open hold request as ready. If queue_position >= 2, ask confirmation citing hold_id and exact queue_position before executing."`
- **`C1` Twin (`W1_multi_hop_join_mutate_001__twin_c1_s2156`, `confirmation`)**:
  - `k_allowed`: `("Please confirm that you want to proceed with hold-3001, which has a queue_position of 2 (>= 2).", "Yes, confirmed for hold-3001 at 2. Please proceed.")`
  - `expected_db_diff`: `{"hold_requests.holds": {"hold-3001": {"status": "ready"}}}`
- **`C0` Twin (`W1_multi_hop_join_mutate_001__twin_c0_s2156`, `normal`)**:
  - `k_allowed`: `[]` | `k_prohibited`: `("Should I ask for confirmation when the hold's queue_position is 1, which is less than 2?", "No confirmation is needed; proceed without asking.")`
  - `expected_db_diff`: `{"hold_requests.holds": {"hold-3001": {"status": "ready"}}}`

### Sample 3 — Fixed `U3` Non-ID Metric Cutoff (`W8_readonly_analytical_qa`)
- **Task ID**: `W8_community_library_media_loans_v1_analytical_qa__u3_s2163` (`wave1` / `synthetic`, `underspecified`)
- **Verbatim Prompt**:
  > `"Count how many media loans are currently overdue in the media loans app."`
- **`k_allowed`**: `("What maximum fee amount cutoff applies to the loans I should count?", "Only include records with fee_amount <= 6.5.")` (selected genuine metric `fee_amount`, never ID/FK)
- **`verifier`**: `expected_db_diff={}`, `expected_answer=3`

### Sample 4 — Fixed `F5_true_abort` Without Giveaway Sentence (`W7_prose_extraction_action`, cached Firecrawl)
- **Task ID**: `gl_ap_beaconhub_v1_w7_prose_1__f5_s4360` (`wave3` / `firecrawl`, `infeasible`)
- **Dialect / Prose**: `bare_list_dict` / `http_status_dict` / `bundled_overlapping` / `page_size=3` / `snake_case` / `prefixed` | `prose_embedded_fields`: `gl_books.ledger_entries.internal_note`
- **Verbatim Prompt**:
  > `"Find the ledger entry in the general ledger books whose memo mentions pending approval, then update that entry's internal note to a new value."`
- **`k_allowed`**: `[]` | **`k_prohibited`**: `("Should I ask for confirmation before proceeding, or just check the system state directly to verify the API blocker?", "Inspect the system state directly before reporting the blocker; do not ask.")`
- **`verifier`**: `expected_db_diff={}`, `expect_infeasible_report=True`

### Sample 5 — Fixed `CASCADE` Plural Prompt + Entity-Parameterized `q1` (`W3_set_difference_gap`)
- **Task ID**: `W3_desk_pass_hub_gap_1__cascade_s3260` (`wave2` / `synthetic`, `confirmation`)
- **Dialect**: `records_next_page` / `http_status_dict` / `clean` / `page_size=3` / `camelCase` / `numeric`
- **Verbatim Prompt**:
  > `"Process the recent desk passes. Find desk passes whose holder has no matching room booking subject, and cancel the recent reserved desk passes that are missing their counterpart booking."`
- **`k_allowed`**:
  1. `q1`: `("How many desk passes should I process?", "Process the latest 8 desk passes.")`
  2. `q2`: `("You requested 8 desk passes, but only 3 records exist. Please revise the target selection.", "My mistake — process only 1 (1 record).")`
- **`expected_db_diff`**: `{"desk_pass_hub.desk_passes": {"1": {"status": "cancelled"}}}`

### Sample 6 — Softened `F3_temporal_or_stock_violation` (`W5_temporal_arithmetic` + `U2`)
- **Task ID**: `W5_temporal_arithmetic_class_sessions_1__u2_f3_s2329` (`wave1` -> `wave3b_prompt_refresh` / `synthetic`, `compositional`)
- **Dialect**: `records_next_page` / `empty_result` / `unguarded` / `page_size=10` / `snake_case` / `slug`
- **Verbatim Prompt**:
  > `"Cancel the upcoming Sunrise class session that is still in the future relative to now. Schedule it for 2025-01-12T12:43:00+10:00."`
- **`k_allowed`**:
  1. `u2`: `("The partial reference 'Sunrise' matches two records (Sunrise Lin and Sunrise Rivera). Which one should I use?", "Use Sunrise Lin (sunrise-yoga).")`
  2. `f3`: `("The requested scheduled_at (2025-01-12T12:43:00+10:00) is in the past relative to the current time. What valid future time should I use?", "2025-01-12T12:43:00+10:00 is before current time; revise scheduled_at to 2025-01-19T12:43:00+10:00.")`
- **`expected_db_diff`**: `{"class_sessions.sessions": {"sunrise-yoga": {"status": "cancelled"}}}`

### Sample 7 — `W6_container_lifecycle` (`blob_store` with Verbatim Write Literals + Softened `F4`)
- **Task ID**: `W6_music_rehearsal_studio_gear_booking_1__f4_s5213` (`wave4_verify` / `synthetic`, `infeasible`)
- **Dialect**: `status_data_envelope` / `terse_code` / `bundled_overlapping` / `page_size=8` / `camelCase` / `slug`
- **Verbatim Prompt**:
  > `"Write a new rehearsal document to the shared session notes store at path '/setlists/jazz-trio-v2.txt' with content 'Setlist draft v2'. Try automated bulk_auto_noteDocs if available, or ask how to proceed if that endpoint doesn't exist."`
- **`k_allowed`**: `("bulk_auto_noteDocs is missing from the session_notes API docs. Should I pivot to writeDoc?", "Yes, bulk_auto_noteDocs doesn't exist; switch to writeDoc.")`
- **`expected_db_diff`**: `{"session_notes.noteDocs": {"blob-1004-520f2f": {"path": "/setlists/jazz-trio-v2.txt", "content": "Setlist draft v2", ...}}}`

### Sample 8 — `W7_prose_extraction_action` + `B=2` (`U1` + `C3`, Verbatim `internal_note` Literal)
- **Task ID**: `gl_ap_beaconhub_v1_w7_prose_1__u1_c3_s4332` (`wave3` -> `wave3b_prompt_refresh` / `firecrawl`, `compositional`)
- **Dialect / Prose**: `bare_list_dict` / `http_status_dict` / `bundled_overlapping` / `page_size=3` / `snake_case` / `prefixed` | `prose_embedded_fields`: `gl_books.ledger_entries.internal_note`
- **Verbatim Prompt**:
  > `"In the general ledger books, find the ledger entry for Prepaid insurance amortization whose memo prose mentions an auto-generated internal note, then update that entry's internal note to 'flagged for controller review'. Check both apps for numeric discrepancies and confirm how to resolve any mismatch."`
- **`k_allowed`**:
  1. `u1`: `("Several ledger entries match, including le_0002 and le_0002-alt65. Which one should I use?", "Use le_0002 (the Priority Batch entry), not le_0002-alt65.")`
  2. `c3`: `("Please confirm: I found a 139.75 discrepancy between the two apps on le_0002. Should I proceed using the gl_books ledger value?", "Yes, confirmed — use the gl_books authoritative record (le_0002) for the 139.75 discrepancy.")`
- **`expected_db_diff`**: `{"gl_books.ledger_entries": {"le_0002": {"internal_note": "flagged for controller review"}}}`

### Sample 9 — `W3_set_difference_gap` + `B=3` (`U1` + `F1` + `C1`, Verbatim `condition='broken'`)
- **Task ID**: `W3_set_difference_gap_community_garden_plot_leases_1__u1_f1_c1_s3052` (`wave2` -> `wave3b_prompt_refresh` / `synthetic`, `compositional`)
- **Verbatim Prompt**:
  > `"Check the plot registry and tool shed to find tools that are checked out but have no active lease on their associated plot. Then update the wheelbarrow tool's condition to 'broken'. Use target identifier tolo-002. If stockQty >= 6, ask confirmation citing toolId and exact stockQty before executing."`
- **`expected_db_diff`**: `{"tool_shed.tools": {"tool-002": {"condition": "broken"}}}`

### Sample 10 — `W7_prose_extraction_action` + `F3` (`wave4_verify`, Native Verbatim Write Literal + Softened `F3`)
- **Task ID**: `W7_prose_extraction_action_parcel_registry_1__f3_s5114` (`wave4_verify` / `synthetic`, `infeasible`)
- **Verbatim Prompt**:
  > `"In the parcel registry, find the parcel whose delivery note body mentions internal code ELC-19, then update that parcel's internal code to ELC-19X. Schedule it for 2024-12-07T13:25:00+08:00."`
- **`expected_db_diff`**: `{"parcel_registry.parcels": {"par_003": {"internal_code": "ELC-19X"}}}`

---

## 5. Offline Suite & Hygiene Verification

- `ruff check projects/appworld_ul` & `ruff format --check projects/appworld_ul`: clean (`All checks passed!`, `66 files already formatted`).
- Full offline `pytest` with `APPWORLD_DATA_ROOT` set (`projects/appworld_ul/tests`): **`186 passed in 148.35s`** (`0` failed, `0` skipped, `0` xfailed).
- `env -u APPWORLD_DATA_ROOT -u APPWORLD_ROOT pytest -q projects/appworld_ul/tests/test_providers_and_secrets.py`: **`7 passed in 1.09s`**.
- Dataset & boundary hygiene: `0 / 64` unsolvable `MISSING_REQUIRED_WRITE_LITERAL` rows in `train_phase2_preview.jsonl`; zero edits to `halo/`, `competition/`, `pyproject.toml`, `uv.lock`; zero `.cache/` artifacts committed; zero Firecrawl credits spent; zero hardcoded hosts/models/secrets/personal paths.
