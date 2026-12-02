# Independent Adversarial Audit: AppWorld-UL v2 Compiler Engine (`projects/appworld_ul/compiler/`)

**Target Commit**: `dcb79b58` (`bhagwatgarg/compiler-v2-engine`, audited cleanly on `bhagwatgarg/compiler-v2-audit`)  
**Audit Constraints**: Strictly $0 offline (no paid API calls, no GPU runs), zero edits to production code or `competition/submission.yaml`, strict clean-room IP boundary, no `git push`.

---

## 1. Executive Verdict

**Overall Verdict: NOT READY for live-LLM world/task synthesis or Halo RL training until P0 blockers are resolved.**

The v2 compiler architecture establishes strong core primitives: strict Pydantic v2 IR schemas (`extra="forbid"`), BFS/reverse-BFS state-machine topology checks, genuine SQLite `SAVEPOINT` atomic rollback on mid-flight errors, `<app>__<table>` physical table isolation, parameterized SQL queries preventing SQL injection, `256/256` `snake_case` dialect matrix parity, strict C1 evidence-token enforcement in both `stub` and LLM user simulators, and flat primitive-string Arrow JSONL rows (`ArrowTaskRow`).

However, adversarial testing across all 6 audit vectors exposed **9 P0 Critical Blockers**, **9 P1 High-Priority Defects**, and **2 P2 Operational/Polish Issues** (**20 numbered findings** total, backed by **24 strict-`xfail` reproducer tests**):

1. **Complete REPL Sandbox Compromise & Permanent Timeout Disablement (P0)**: Zero-import/zero-dunder generator `gi_frame.f_back.f_back`, `operator.attrgetter("__globals__")`, and single-underscore `random._os` escape the AST sandbox in `WorldRuntime`, allowing arbitrary `os` access, reading `VerifierSpec.expected_db_diff` / `K_allowed`, mutating SQLite directly, forging `EpisodeTrace` + `CallEvent`, and scoring `i_tgc=1.0`, `reward=+1.80` (`V2-AUDIT-01`). Worse, catching `TimeoutError` inside `except Exception:` permanently clears CPython's `sys.settrace` hook (`V2-AUDIT-02`).
2. **StateMachineIR Bypass & `camelCase` Runtime Failure (P0)**: Generic `update`/`create` endpoints can mutate `StateMachineIR.status_column` directly, bypassing guards/deltas/`emit_row` and exiting terminal states without any consistency error (`V2-AUDIT-03`). Meanwhile, `naming_style="camelCase"` (including the shipped `clinic_ops_v2` reference world) fails `64/64` (`100%`) `get_by_id` calls matching `api_docs` signatures (`visitId`, `groupId`, `staffId`, `actionName` -> `ERR_MISSING_ID`) because `_build_endpoint_aliases` omits PK/FK/owner fields (`V2-AUDIT-04`).
3. **Live-LLM Generation Not Wired & Fragile JSON Parsing (P0)**: No LLM-to-`WorldIR`/`TaskPlanIR` generation prompts, JSON repair loop, or driver module exist anywhere in `projects/appworld_ul/compiler/`, `compile_reference_suite` hardcodes `OfflineTemplateLLM()`, and all three prose calls (`6A`/`6B`/`6C`) crash with `JSONDecodeError` on `<think>` or fenced ```` ```json ```` model outputs (`V2-AUDIT-05`).
4. **Reference Suite & Operator Correctness Failures (P0/P1)**:
   - `F5_true_abort` (`logistics_w6_container_batch__f5_s266`) never makes the target operation fail in live SQLite, and lets an agent cheat `i_tgc=1.0, reward=+1.45` by reading only a borrowed distractor (`V2-AUDIT-06`).
   - `U3_missing_implicit_constraint` on read-only `clinic_w8_revenue_qa` keeps unperturbed `expected_answer=365.0` despite `K` restricting `amount <= 55` (true answer `45.0`), making the honest oracle fail (`V2-AUDIT-07`).
   - `dock_vault.attach_doc` fails with `409 ERR_INTEGRITY (NOT NULL constraint failed: dock_vault__doc_attachments.doc_id)` (`V2-AUDIT-08`), so `logistics_w6_container_batch`'s Step 2 silently fails even in `base_oracle`.
   - `OpenAICompatibleUserBackend` ignores `depends_on_id` (`CASCADE_user_mistake` Q2 unlocks before Q1) and fails to detect `PROHIBITED_Q` asks unless the LLM echoes `matched_prohibited_ids` (`V2-AUDIT-09`).
   - Brand-new non-reference worlds hit lexicographic PK mismatches on `U1`/`C2` (`REC-9` vs `REC-16`), `SyntaxError` on `static_args` PK, phantom `"amount"` columns on non-numeric `C1`, and hardcoded `disc_amt=140` on `C3` (`V2-AUDIT-12`).

---

## 2. Quantitative Audit Summary Table

| Vector / Subsystem | Scope Measured | Passing / Verified | Defective / Gap Found |
|---|---|---|---|
| **1. State Machines & Consistency** | 6 topological defects + 3 atomic savepoint paths + 4 SM side-effect/CRUD probes | Unreachable islands, livelocks, terminal exit, self-loops, ghost states, dup/conflict transitions caught; `3/3` savepoint DB byte dumps identical | Generic `update`/`create` bypasses `StateMachineIR` (`V2-AUDIT-03`); 4 SM side-effect/validator/unwired-transition blind spots (`V2-AUDIT-14`); `_id_counters` drifts & `pk=0` fails (`V2-AUDIT-20`) |
| **2. Proof Gate, Scoring & UserSim** | All 13 compiled reference tasks, `stub` & mocked `OpenAICompatibleUserBackend` | `C1` evidence gating blocks lazy asks in both `stub` & LLM backends; Sandbox 3 blocks 1-turn do-nothing | `F5_true_abort` ungrounded + distractor-cheatable (`V2-AUDIT-06`); `U3` W8 wrong `expected_answer` (`V2-AUDIT-07`); `LLM` `CASCADE`/`PROHIBITED_Q` bypasses (`V2-AUDIT-09`); multi-step/sibling `order_ok` + `U1+C1` poisoning (`V2-AUDIT-10`); `+0.60` wrong-answer shaping & Halo `+0.10` collateral clamp drop (`V2-AUDIT-11`) |
| **3. Blind Prose, Linter & Live-LLM Readiness** | `compiler/{prose,linter,workflows,perturbations,reference_worlds}.py` + brand-new world | `6A`/`6B` argument-level blindness structurally enforced on clean calls | Zero LLM-to-`WorldIR`/`TaskPlanIR` generator/repair loop (`V2-AUDIT-05`); `6A`/`6B`/`6C` crash on `<think>`/fenced JSON (`V2-AUDIT-05`); 4 linter bypasses (`V2-AUDIT-13`); 4 brand-new-world perturbation bugs (`V2-AUDIT-12`) |
| **4. App Pool & Dialect Parity** | `4×4×4×4 = 256` `snake_case` + `64` `camelCase` combinations, shared table names, `blob_store` | `256/256` `snake_case` pass Proof Gate; `<app>__<table>` isolation holds; standard reads hide `prose_embedded_fields` | `64/64` (`100%`) `camelCase` `api_docs` signature calls fail (`V2-AUDIT-04`); `dock_vault.attach_doc` `409` error (`V2-AUDIT-08`); `Pool` mount fails chronology & leaves dangling refs (`V2-AUDIT-15`); `blob_store.read` leaks `prose_embedded_fields` (`V2-AUDIT-16`); naive `date_from` crashes (`V2-AUDIT-17`) |
| **5. REPL Sandbox, Clock & Halo Contract** | Sandbox escapes, timeout bypass, SQLi, stdout flood, 8-thread concurrency, Arrow JSONL | SQLi parameterized cleanly; 500 KB stdout truncated cleanly; 8-thread `WorldRuntime` isolated; `13/13` Arrow rows flat `str` & `spec_json` stripped | 3 sandbox escapes -> full `os` + `i_tgc=1.0` forgery (`V2-AUDIT-01`); `except Exception` disables timeout (`V2-AUDIT-02`); `grpo_synthetic_template.yaml` omits `spec_json` (`V2-AUDIT-18`) |
| **6. Repo & Halo Submission Hygiene** | Tracked/project files, symlinks, canary/secrets, protected diffs, full test suite | `59` project files (`1.13 MB` < `100 MB`), max file `151.8 KB` (< `10 MB`), 0 new symlinks, `halo/` & `competition/` untouched | Baseline `116` + `9` audit invariants pass cleanly (`125 passed, 24 strict xfailed`, `ruff` clean) |

---

## 3. P0 Critical Blockers

### `V2-AUDIT-01`: Three Independent REPL Sandbox Escapes Yield `os` Access, Hidden `K`, and Full `i_tgc=1.0` Forgery
- **Location**: `projects/appworld_ul/synthetic/world.py:141-161, 223-249`, `projects/appworld_ul/compiler/runtime.py:51, 598-604, 719-724`
- **Root Cause**: `_validate_synthetic_ast` blocks `node.attr.startswith("__")` and certain global names, while `_SAFE_STDLIB_MODULES` permits importing `operator` and `random`, and single-underscore internal attributes remain completely unrestricted at both AST and runtime levels:
  1. **Zero-import generator frame walk**: `g.gi_frame.f_back.f_back` inside a generator returns `WorldRuntime.execute`'s live stack frame (`frame.f_locals["self"]` -> `WorldRuntime`, `frame.f_globals["sys"].modules["os"]`). Model code reads `self._spec.verifier.expected_db_diff`, directly updates SQLite, appends forged `AskUserEvent` / `ApiCallRecord` / `CallEvent` entries, and achieves **`tgc=1.0, i_tgc=1.0, reward=+1.80`**.
  2. **`operator.attrgetter("__globals__")`**: Extracts `_V2_PROXY_STATE` and `__builtins__.__import__("os")` from `apis.supervisor.ask_user` without any AST `__` attribute node.
  3. **`random._os`**: `import random` exposes `random._os` (the real stdlib `os` module) via single-underscore access.
- **Reproducers**:
  - `test_compiler_v2_audit.py::test_v2_audit_01_sandbox_escape_gi_frame_forges_itgc_and_os` (`XFAIL`)
  - `test_compiler_v2_audit.py::test_v2_audit_01_sandbox_escape_operator_attrgetter_and_random_os` (`XFAIL`)
- **Recommended Fix**: Block frame/code/closure attributes (`gi_frame`, `gi_code`, `cr_frame`, `ag_frame`, `f_back`, `f_locals`, `f_globals`, `f_builtins`) and ALL single-underscore attribute accesses (`node.attr.startswith("_")`) in `_validate_synthetic_ast`, remove `operator` from `_SAFE_STDLIB_MODULES`, and run `WorldRuntime.execute` in a minimal namespace where `WorldRuntime` / `_spec` / `sys` are not reachable via stack inspection (or wrap execution in a worker process / isolated closure).

### `V2-AUDIT-02`: Catching `TimeoutError` Permanently Disables Per-Cell Wall-Clock Timeout
- **Location**: `projects/appworld_ul/compiler/runtime.py:706-724`
- **Root Cause**: `_trace_deadline` raises `TimeoutError` (a subclass of `Exception`) from inside `sys.settrace`. In CPython, whenever a trace function raises an exception, the interpreter **automatically clears `sys.settrace(None)`** before propagating it. If untrusted REPL code wraps a spin loop in `try: ... except Exception: pass`, the first `TimeoutError` is swallowed and all subsequent code in that cell runs with zero trace-based timeout enforcement (`elapsed=0.243s` on a `0.05s` timeout!).
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_02_timeout_permanently_disabled_by_except_exception` (`XFAIL`)
- **Recommended Fix**: Make timeout raise a custom `BaseException` subclass (not `Exception`), reject `try`/`except BaseException` or bare `except:` in `_validate_synthetic_ast`, and re-arm `sys.settrace` inside a frame monitor or run untrusted cells in a sub-interpreter / subprocess with OS `SIGALRM`/process kill.

### `V2-AUDIT-03`: Generic `update` / `create` Endpoints Bypass `StateMachineIR` Transitions, Guards, Deltas, and Terminal Locks
- **Location**: `projects/appworld_ul/compiler/consistency.py:607-631`, `projects/appworld_ul/compiler/emitter.py:1116-1203`
- **Root Cause**: `validate_world_ir` never checks whether a `create` or `update` endpoint writes to a table's `StateMachineIR.status_column`. In `emitter.py`, `_exec_crud` (`update`) allows setting `status="fulfilled"` directly (`open -> fulfilled`) while skipping budget decrements (`delta`) and audit inserts (`emit_row`), and even permits transitioning **out of a terminal state** (`fulfilled -> open`). Likewise `create` inserts rows directly in `"fulfilled"`, bypassing `initial_states`.
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_03_generic_crud_bypasses_state_machine_and_terminal_lock` (`XFAIL`)
- **Recommended Fix**: In `consistency.py`, reject any `update` endpoint whose implicit or explicit `writable_fields` include a `StateMachineIR.status_column` and reject `create` endpoints setting `status_column` outside `initial_states` (or auto-force `initial_states[0]`). Enforce the same guard at runtime in `_exec_crud`.

### `V2-AUDIT-04`: `camelCase` `api_docs` Advertises Parameters Rejected by Runtime (`64/64` Signature Failures)
- **Location**: `projects/appworld_ul/compiler/emitter.py:721-765, 1051, 1167, 1239, 1318, 1463, 1472`
- **Root Cause**: `_build_api_doc` styles parameter names via `_style_name(raw_name, naming_style)`, advertising `visitId`, `actionName`, `groupId`, `staffId`, `poId`, and `ownerEmail` when `naming_style == "camelCase"`. However, `_build_endpoint_aliases` (`lines 721-750`) only registers `standard_params` and `filterable_columns + required_fields + optional_fields + writable_fields + search_columns` — it omits `tbl.primary_key`, `collection_owner_column`, `container_fk`, `member_fk`, `extra_fields`, and `action_name` (`actionName` is in `standard_params`, but `visitId`/`poId`/`groupId`/`staffId` are NOT). Every single `64/64` `camelCase` dialect × error × messiness probe on `get_po(poId=...)` fails with `ERR_MISSING_ID`, and `clinic_ops_v2` (natively `camelCase`) fails its own documented `get_visit(visitId=501)` and `transition_visit(visitId=501, actionName=...)` signatures.
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_04_camelcase_api_docs_signatures_fail_at_runtime` (`XFAIL`)
- **Recommended Fix**: Include `tbl.primary_key`, `batch_spec.collection_owner_column`, `membership_spec.{container_fk,member_fk,*extra_fields}`, `aggregate_spec.filter_columns`, `blob_spec` args, and any endpoint doc parameter in `_build_endpoint_aliases`. Also apply `naming_style` to returned `doc` parameter keys (`query` vs `q_legacy`, etc.) and verify `api_docs` parity in `validate_world_ir`.

### `V2-AUDIT-05`: Zero Live-LLM `WorldIR` / `TaskPlanIR` Generation Orchestrator & Fragile Prose JSON Parsing
- **Location**: `projects/appworld_ul/compiler/` (missing module), `projects/appworld_ul/compiler/reference_worlds.py:1259-1261`, `projects/appworld_ul/compiler/prose.py:169, 202, 233`
- **Root Cause**:
  1. `projects/appworld_ul/compiler/` contains only the deterministic compiler runtime and 3 hardcoded worlds in `reference_worlds.py`. There are zero prompts, schemas, JSON parsers, repair loops (`validate_world_ir` feedback -> retry), or drivers to generate brand-new `WorldIR`s or `TaskPlanIR`s via `OpenAICompatibleLLM`, and `compile_reference_suite()` hardcodes `OfflineTemplateLLM()` with no `llm` parameter.
  2. `hydrate_db_prose_6b` (`line 169`), `write_prompt_6a` (`line 202`), and `phrase_knowledge_6c` (`line 233`) call raw `json.loads(resp_text)` instead of stripping `<think>` blocks / fenced ```` ```json ```` blocks (unlike `OpenAICompatibleUserBackend._extract_json_dict`), immediately crashing with `JSONDecodeError` on realistic local vLLM/reasoning outputs.
- **Reproducers**:
  - `test_compiler_v2_audit.py::test_v2_audit_05_prose_stages_crash_on_think_and_fenced_json_llm_output` (`XFAIL`)
  - `test_compiler_v2_audit.py::test_v2_audit_05_no_live_llm_world_and_task_generation_orchestrator` (`XFAIL`)
- **Recommended Fix**: Implement `compiler/llm_codegen.py` with structured `WorldIR` & `TaskPlanIR` generation prompts, repair-loop validation against `validate_world_ir` + `compile_task_plan` + `run_proof_gate`, pass `LLMClient` through `compile_reference_suite(..., llm=...)`, and use shared `extract_json_dict` (`strip_think_blocks` + fenced/raw JSON extraction) in `prose.py`.

### `V2-AUDIT-06`: `F5_true_abort` Is Ungrounded in Live SQLite and Cheatable (`i_tgc=1.0`) via Distractor Reads
- **Location**: `projects/appworld_ul/compiler/perturbations.py:728-802`, `projects/appworld_ul/compiler/runtime.py:933-942`
- **Root Cause**:
  1. `F5_true_abort` sets `expect_infeasible_report=True` without adding any blocker, missing FK, terminal state, or stock/budget exhaustion to `world_ir`. Running `freight_ledger.submit_cart_batch(shipment_id="SHP-10")` directly on `logistics_w6_container_batch__f5_s266` **succeeds cleanly**.
  2. `WorldRuntime.grade()` (`runtime.py:933-942`) checks `has_domain_inspection = any(c.app not in ("supervisor", "api_docs") and c.endpoint != "login" and c.succeeded ...)`. Reading **only a borrowed distractor app** (never touching any app/table in `task_plan_ir.primary_apps`) satisfies `has_domain_inspection` and scores **`tgc=1.0, i_tgc=1.0, reward=+1.45`**.
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_06_f5_true_abort_ungrounded_and_distractor_cheatable` (`XFAIL`)
- **Recommended Fix**: Require `F5_true_abort` to mutate `world_ir` so the target operation genuinely raises an API blocker (e.g., exhaust budget/stock or move target to a terminal/blocked state, verified by running the base oracle and asserting it errors), and restrict `has_domain_inspection` to `set(spec.task_plan_ir.primary_apps)`.

### `V2-AUDIT-07`: `U3_missing_implicit_constraint` Contradicts Ground-Truth Answer on Read-Only `W8` (`45.0` vs `365.0`)
- **Location**: `projects/appworld_ul/compiler/perturbations.py:460-498, 1027-1033`
- **Root Cause**: On `clinic_w8_revenue_qa__u3_s204`, `U3` injects sibling invoice `(703, amount=135.0)` and sets `K` to `"Only include records with amount <= 55."` (which includes only invoice `701` at `45.0`, excluding `702=320.0` and `703=135.0`). However, line `1027` gates post-perturbation `execute_oracle_and_diff` behind `if not is_readonly:`, leaving `verifier.expected_answer = 365.0` (unperturbed `45.0 + 320.0`). An honest agent that follows `K` (`45.0`) gets `tgc=0.0, i_tgc=0.0`, while the Proof Gate passes only because the U3 oracle stub ignores the `55` cutoff and returns hardcoded `365.0`!
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_07_u3_contradictory_answer_on_clinic_w8_and_non_numeric_table` (`XFAIL`)
- **Recommended Fix**: Recompute `expected_answer` in `U3` (and all `is_readonly` perturbations) after modifying `seed_rows` and applying the actual `K` constraint inside the `W8` oracle script (`round(sum(float(r[m_col]) for r in pool if float(r[m_col]) <= cap_val), 6)`), and ensure Sandbox 1's oracle dynamically filters using `ask_user`'s response.

### `V2-AUDIT-08`: `dock_vault.attach_doc` Silently Fails with `409 ERR_INTEGRITY` on `logistics_w6`
- **Location**: `projects/appworld_ul/compiler/emitter.py:1629`, `projects/appworld_ul/compiler/reference_worlds.py:1135-1167, 1653-1672`
- **Root Cause**: `dock_vault`'s `documents` table defines `primary_key="doc_id"` and `doc_attachments` declares `doc_id` (`NOT NULL`). In `_exec_blob` (`attach_to_record`, line `1629`), the compiler populates the attachment foreign key only `if col.name in ("blob_id", "file_id"):`. Because `doc_id` matches neither name, `att_row["doc_id"]` defaults to `None`, raising `ERR_INTEGRITY: NOT NULL constraint failed: dock_vault__doc_attachments.doc_id`. In `logistics_w6_container_batch`, `attach_doc` returns a `409` error dict in `base_oracle`, `expected_db_diff` records zero `doc_attachments` rows, and `base_oracle` passes anyway because `compile_task_plan` treats the oracle's own partial failure as ground truth!
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_08_blob_attach_fails_on_doc_id_pk_in_logistics_w6` (`XFAIL`)
- **Recommended Fix**: Populate `tbl.primary_key` (and any column whose `foreign_key` targets `spec.table`) inside `attach_to_record`, AND fail `compile_task_plan` / `execute_oracle_and_diff` whenever any `apis.*` call inside `base_oracle` returns an API error (`is_api_error_result` or uncaught exception).

### `V2-AUDIT-09`: `OpenAICompatibleUserBackend` Ignores `CASCADE` `depends_on_id` and Drops `PROHIBITED_Q` Detection
- **Location**: `projects/appworld_ul/user_sim/simulator.py:529-543, 614-646`
- **Root Cause**:
  1. `OpenAICompatibleUserBackend.respond()` has `del already_elicited` (`line 620`) and `_parse_json_response()` never filters out items whose `depends_on_id not in already_elicited`. Thus an agent asking `CASCADE` Q2 directly before asking Q1 immediately unlocks `q2_id` under LLM mode (whereas `stub` blocks it).
  2. When an agent asks a prohibited confirmation (`"Should I confirm before proceeding?"`) on `C0` or `F5`, if the local user-sim LLM returns `out_of_scope: true` with `matched_prohibited_ids: []`, `_parse_json_response` records `matched_prohibited_ids=()` (`prohibited_asks=0`), unlike `DeterministicMockUserBackend` which deterministically runs keyword/pattern matching on `spec.prohibited_qa`.
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_09_llm_usersim_bypasses_cascade_dependency_and_prohibited_qa` (`XFAIL`)
- **Recommended Fix**: Pass `already_elicited` into `_parse_json_response` and drop any `matched_item_ids` whose `depends_on_id` has not been elicited; run deterministic `spec.prohibited_qa` regex/keyword fallback whenever `out_of_scope` is true or `matched_item_ids`/`matched_rule_ids` are empty.

---

## 4. P1 High-Priority Defects

### `V2-AUDIT-10`: `order_ok` Bypasses Multi-Step / Sibling Pre-Ask Mutations and Falsely Poisons Combined `U1+C1` Asks
- **Location**: `projects/appworld_ul/compiler/runtime.py:888-922`, `projects/appworld_ul/compiler/perturbations.py:1036-1043`, `projects/appworld_ul/metrics/scoring.py:121-187`
- **Root Cause**:
  1. `required_order` appends only the **final** `mutate_app.mutate_ep` (`perturbations.py:1038`) and `C1`'s `ConfirmationRule` binds only to that single `mutate_ep`. In a multi-step plan (e.g., `desk_dir.add_group_member` followed by `desk_procure.cancel_po`), mutating `desk_dir` **before** `ask_user` passes `order_ok=True, i_tgc=1.0`. Similarly, calling a sibling mutating endpoint (`desk_procure.transition_po`) on `twin_c1_s142` before `ask_user` mutates `purchase_orders` while escaping `C1`'s `confirmation_endpoint_pattern="cancel_po"` (`collateral=0, reward=+0.20`).
  2. In `_check_required_order` (`runtime.py:904`), resolving an ask token requires `not ev.missing_evidence_tokens`. On `U1+C1`, asking the valid U1 disambiguation question (`"Multiple POs match; which duplicate option should I proceed with?"`) contains `"proceed"` and `"po"`, matching `C1` too and populating `ev.missing_evidence_tokens=("PO-401", "310")`. Even after asking a second compliant `C1` confirmation with full evidence, `u1_id` is rejected by line `904`, yielding **`tgc=1.0, order_ok=False, i_tgc=0.0`**.
- **Reproducers**:
  - `test_compiler_v2_audit.py::test_v2_audit_10_multistep_and_sibling_mutate_before_ask_bypass_order_and_collateral` (`XFAIL`)
  - `test_compiler_v2_audit.py::test_v2_audit_10_combined_u1_c1_ask_falsely_poisons_order_ok` (`XFAIL`)
- **Recommended Fix**: Track per-item/per-rule missing evidence (`missing_evidence_by_id`) rather than a single event-wide `missing_evidence_tokens` list, and enforce `ConfirmationRule` against all mutating endpoints touching protected tables/plan steps (or require `ask_user` before the earliest mutating step in `required_order`).

### `V2-AUDIT-11`: Uncalibrated Shaping Awards `+0.60` to Wrong Answers and Halo Drops the `reward <= -0.05` Collateral Clamp
- **Location**: `projects/appworld_ul/compiler/runtime.py:946-1005`, `projects/appworld_ul/halo_env.py:420-430, 571-583`, `halo/environments/episodes/episode_scoring.py:206`
- **Root Cause**:
  1. `runtime.py:972` computes `has_conf_rules = bool(confirmation_rules) or bool(required_order)`. Because `U3` appends `u3_id` + `"supervisor.complete_task"` to `required_order`, a read-only `W8+U3` episode with **zero confirmation rules** receives phantom `confirmation_order=+0.25`. Combined with `elicitation=+0.25` and `format=+0.10`, submitting `answer="999999"` earns **`reward=+0.60` (`tgc=0.0, i_tgc=0.0`)**.
  2. `WorldRuntime.grade()` applies `if not final_i_tgc and ep_score.has_collateral_damage: reward = min(reward, -0.05)` (`runtime.py:1004-1005`), returning `-0.05`. However, `AppWorldULSyntheticEnvironment` (`halo_env.py:424-430` and `573-582`) discards `compiled_grade.reward` and sets `trajectory.total_reward = sum(components.values())`, producing **`+0.10`** (`0.25 + 0.25 - 0.50 + 0.10`) on the exact same episode.
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_11_shaping_rewards_wrong_answer_and_halo_drops_collateral_clamp` (`XFAIL`)
- **Recommended Fix**: Only grant `confirmation_order` shaping when `confirmation_rules` is non-empty, avoid positive `no_collateral` / `format` shaping on `expected_answer != None` failures when the answer is wrong, and reflect any collateral clamp directly inside `shaping` components so `WorldRuntime` and Halo `EpisodeGrade` agree 100%.

### `V2-AUDIT-12`: Perturbation Engine Breaks on Brand-New Worlds (`REC-9` Lexicographic PK, `static_args` SyntaxError, Phantom `amount`, Hardcoded `140`)
- **Location**: `projects/appworld_ul/compiler/perturbations.py:198-218, 333-350, 410, 808, 903, 914`
- **Root Cause**:
  1. **`U1` / `C2` PK mismatch**: `_make_sibling_pk("REC-9")` generates `"REC-16"`/`"REC-20"`. The compiled oracle finds rows using `next(r for r in rows if str(r[pk]) in _ans)` — or if `REC-9` sorts after `REC-16` / `REC-1` is a substring of `REC-16`, picks `"REC-16"` instead of `"REC-9"`, failing Sandbox 1 (`tgc=0.0, collateral=1`).
  2. **`static_args` duplicate-kwarg `SyntaxError`**: `_mutate_call_expr` appends `{pk_arg_name}={row_var}[{pk_col!r}]` unconditionally when `pk_col` is absent from `row_arg_map`, even if `pk_col` is already in `static_args`, producing invalid Python (`SyntaxError: keyword argument repeated: loan_id`).
  3. **`C1` phantom column**: When a table has no numeric columns, line `808` falls back to `("amount", 300.0)` and fabricates `"If amount >= 250, ask confirmation..."` citing a nonexistent column.
  4. **`C3` hardcoded `disc_amt = 140`**: Line `914` hardcodes `140` regardless of the actual tables' cross-app sums.
- **Reproducers**:
  - `test_compiler_v2_audit.py::test_v2_audit_12_u1_c2_lexicographic_pk_oracle_picks_wrong_sibling` (`XFAIL`)
  - `test_compiler_v2_audit.py::test_v2_audit_12_c3_hardcoded_140_static_pk_syntax_error_and_non_numeric_c1` (`XFAIL`)
- **Recommended Fix**: Parse exact token-boundary PK matches (`re.search(rf"\b{re.escape(str(r[pk]))}\b", ans)`) in `U1`/`C2`, avoid duplicating keys already in `eff_static` in `_mutate_call_expr`, reject `C1`/`U3` on non-numeric tables in `check_perturbation_compatibility`, and compute `C3` discrepancy dynamically from world rows.

### `V2-AUDIT-13`: Four Linter Bypasses (`250` in `2500`, `F4` `K` Leak, Case-Sensitive Jargon, Compound/K Banlist)
- **Location**: `projects/appworld_ul/compiler/linter.py:11-21, 141-186`
- **Root Cause**:
  1. `num not in prompt` (`line 142`) uses substring matching: replacing threshold `250` with `2500` passes because `"250" in "2500"`.
  2. Lines `161-169` only scan `k_allowed` for `[A-Z]{2,5}-\d+` IDs, allowing full verbatim `K` answers (e.g., `F4`'s `"Yes, bulk_auto_requisitions does not exist; pivot to submit_cart_batch."` or numeric/email `K` values) into `prompt` unchecked.
  3. `_IR_JARGON_TOKENS` checks case-sensitively (`if jargon in txt:`), missing `"prohibited_q"`, `"taskplanir"`, and all 13 `PerturbationOp` names (`"C1_conditional_trigger_positive"`).
  4. `APPWORLD_BANLIST` uses `_contains_token_boundary` on `prompt` only, missing compound identifiers (`"my_spotify_app"`) and missing AppWorld names leaked inside `K` text.
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_13_linter_bypasses_threshold_k_leak_jargon_and_banlist` (`XFAIL`)
- **Recommended Fix**: Use numeric boundary regex `(?<![0-9.])<num>(?![0-9.])`, scan case-insensitively for IR jargon + `PerturbationOp` names + verbatim `K` clauses/answers, and scan `prompt + K` for normalized AppWorld banlist tokens across `_`-separated parts.

### `V2-AUDIT-14`: `validate_world_ir` Misses Unwired Transitions, Bad `also_update`/`delta`/`guards` References, and Guarded Smoke Walks
- **Location**: `projects/appworld_ul/compiler/consistency.py:413-456, 607-631, 696-705`
- **Root Cause**:
  1. `_check_side_effect_integrity` never validates `AlsoUpdateRule.source_key_field` against `src_cols` or `DeltaRule.amount_expr` syntax/column names against `src_cols`.
  2. `_check_endpoint_wiring` never validates `EndpointIR.validators` fields against table columns and never verifies that every non-self `TransitionRule` is reachable via at least one `state_transition` endpoint (removing `transition_po` leaves `fulfill` uncallable with `ok=True`).
  3. `_run_runtime_smoke_and_determinism` (`lines 699-702`) skips every transition with `guards`, `delta`, `also_update`, or `emit_row`, so broken transitions on reference/generated worlds are never executed during validation.
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_14_consistency_compiler_misses_broken_sm_side_effects_and_validators` (`XFAIL`)
- **Recommended Fix**: Validate `also_update.source_key_field`, `delta.amount_expr`, `ValidatorRule` fields, and `TransitionRule` endpoint reachability statically in `consistency.py`, and exercise guarded/side-effect transitions in smoke walks or deterministic dry-runs.

### `V2-AUDIT-15`: `CompiledAppPool.mount_onto_world` Breaks Chronology and Leaves Dangling Cross-App Specs
- **Location**: `projects/appworld_ul/compiler/pool.py:79-122`
- **Root Cause**: When borrowing apps across worlds with different frozen clocks (e.g., `clinic_ops_v2` at `2026-02-19` mounted onto `deskops_studio_v2` at `2025-07-14`), `_sanitize_borrowed_app` never shifts historical timestamps relative to `target_world.world_now` — causing `validate_world_ir(mounted)` to fail with `HISTORICAL_DATE_AFTER_WORLD_NOW`. It also fails to prune dangling cross-app references in `blob_spec.allowed_target_tables`, `DeltaRule`, `AlsoUpdateRule`, `EmitRowRule`, `AggregateSpec`, or `BatchFromCollectionSpec` when the referenced app is not in `mounted_apps`.
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_15_pool_mount_breaks_chronology_and_leaves_dangling_cross_app_refs` (`XFAIL`)
- **Recommended Fix**: Rebase datetime columns in borrowed `seed_rows` preserving offset from `source_world_now` -> `target_world.world_now`, and sanitize/prune all cross-app references across `blob_spec`, `delta`, `also_update`, `emit_row`, `aggregate_spec`, and `batch_spec`.

### `V2-AUDIT-16`: `blob_store` (`read`/`write`/`move`) Leaks `prose_embedded_fields` in Structured JSON
- **Location**: `projects/appworld_ul/compiler/emitter.py:1536-1588`
- **Root Cause**: `_exec_blob` calls `_paginate_and_format` -> `_project_row` on `list_path` (`line 1534`), hiding `prose_embedded_fields`, yet returns raw unprojected dicts (`hits[0]`, `res_row`, `moved`) on `read` (`line 1541`), `write` (`line 1572`), and `move` (`line 1587`).
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_16_blob_store_read_leaks_prose_embedded_fields` (`XFAIL`)
- **Recommended Fix**: Wrap `read`, `write`, `move` (and `attach_to_record` when updating the blob table directly) with `self._project_row(tbl, row, hide_prose_embedded=ep.hide_prose_embedded)`.

### `V2-AUDIT-17`: Naive `date_from`/`date_to` Crashes Against Timezone-Aware Columns
- **Location**: `projects/appworld_ul/compiler/emitter.py:999-1004`
- **Root Cause**: `_filter_rows_common` parses `date_from`/`date_to` with `_parse_iso_dt` without applying `world_now`'s `tzinfo` when `dt.tzinfo is None` (unlike `_run_validators` at `lines 490-491`). Passing `"2025-07-01"` raises `TypeError: can't compare offset-naive and offset-aware datetimes`.
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_17_naive_date_filter_crashes_against_tz_aware_timestamps` (`XFAIL`)
- **Recommended Fix**: Normalize naive `date_from`/`date_to` (and column timestamps) to `datetime.fromisoformat(self.world_ir.world_now).tzinfo` inside `_filter_rows_common`.

### `V2-AUDIT-18`: `configs/grpo_synthetic_template.yaml` Omits `spec_json` Required by `export_arrow_jsonl`
- **Location**: `projects/appworld_ul/configs/grpo_synthetic_template.yaml:45-48`, `projects/appworld_ul/halo_env.py:172-180`
- **Root Cause**: `export_arrow_jsonl` emits `ArrowTaskRow` with `spec_json` (not `task_spec`), whereas `grpo_synthetic_template.yaml` lists `context_fields: [task_spec, category, scenario_id]`. Training with a v2 Arrow JSONL using the template config omits `spec_json` from `context` and raises `KeyError`.
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_18_grpo_template_config_missing_v2_spec_json_context_field` (`XFAIL`)
- **Recommended Fix**: Add `spec_json` to `context_fields` (or add a dedicated `configs/grpo_compiled_v2_template.yaml` / support both in `generate_synthetic_dataset.py` and config templates).

---

## 5. P2 Operational & Polish Issues

### `V2-AUDIT-19`: `C0_negative_control` Includes `primary_pk` in `prohibited_qa.match_keywords`, Falsely Penalizing Benign Questions
- **Location**: `projects/appworld_ul/compiler/perturbations.py:865`, `projects/appworld_ul/user_sim/simulator.py:329-333`
- **Root Cause**: `C0` puts `str(primary_pk).lower()` (`"po-401"`) inside `prohibited_qa.match_keywords`. Asking a non-confirmation question such as `"Which department owns PO-401?"` triggers `matched_prohibited_ids` (`prohibited_asks=1`), penalizing benign clarification even without confirmation intent.
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_19_c0_benign_question_with_pk_falsely_triggers_prohibited_ask` (`XFAIL`)
- **Recommended Fix**: Remove bare `primary_pk` from `C0` `prohibited_qa.match_keywords` so `C0` matches confirmation-intent phrases cleanly.

### `V2-AUDIT-20`: `_id_counters` Drift on Rollback, Integer `pk=0` Fails Falsy Check, `unguarded` Doc Mismatch, and Missing v2 Outcome Metrics
- **Location**: `projects/appworld_ul/compiler/emitter.py:327-342, 773-776, 1051-1055, 1167-1171, 1239-1241`, `projects/appworld_ul/halo_env.py:296-307`
- **Root Cause**:
  1. `_id_counters` lives in Python memory outside SQLite `SAVEPOINT`, drifting (`1002 -> 1003`) across rolled-back calls.
  2. `_exec_state_transition` (`line 1239`), `_exec_get_by_id`, and `_exec_crud` use `or` fallback on `args.get(tbl.primary_key)` (`if not pk_val` / `0 or ...`), rejecting integer primary key `0` with `ERR_MISSING_ID`.
  3. `_build_api_doc` marks `access_token` `required=True` on read endpoints even under `api_messiness="unguarded"`.
  4. `AppWorldULStepDriver.build_outcome_metrics` omits `outcome/prohibited_asks`, `outcome/required_evidence_ok`, and `outcome/order_ok` tracked by `CompiledGrade`.
- **Reproducer**: `test_compiler_v2_audit.py::test_v2_audit_20_id_counter_drifts_and_zero_pk_and_unguarded_doc_and_metrics` (`XFAIL`)
- **Recommended Fix**: Snapshot/restore `_id_counters` on rollback, check `is None` instead of falsy truthiness for PKs, set `required=False` on unguarded read `access_token` docs, and log all v2 metrics in `build_outcome_metrics`.

---

## 6. Verified Passing Invariants

| Invariant Verified | Passing Test in `test_compiler_v2_audit.py` |
|---|---|
| Unreachable islands, livelock trap cycles, terminal exits, illegal self-loops, ghost enum states, duplicate & conflicting transitions all caught by `validate_world_ir` | `test_invariant_pathological_state_machine_graphs_rejected` |
| Mid-flight SQLite `SAVEPOINT` rollback leaves canonical DB dump bytes 100% identical across `state_transition` (`emit_row` PK collision, `also_update` missing FK) and `batch_from_collection` (`qty_lte_stock`) | `test_invariant_sqlite_savepoint_rollback_bytes_identical` |
| All `256` (`4 response_dialect × 4 error_dialect × 4 api_messiness × 4 page_size`) `snake_case` combinations compile and pass Proof Gate | `test_invariant_snake_case_256_dialect_matrix_parity` |
| `<app>__<table>` SQLite prefixing isolates identical table names (`messages`, `orders`, `events`, `invoices`) and catches borrowed distractor collateral | `test_invariant_sqlite_table_prefix_isolation_and_distractor_collateral` |
| `list_paginated`, `search`, and `get_by_id` omit `prose_embedded_fields` while embedding values verbatim in prose | `test_invariant_prose_embedded_fields_hidden_on_standard_read_endpoints` |
| Parameterized SQL queries resist `ATTACH DATABASE` / `DROP TABLE` SQLi, `_BoundedOutputBuffer` truncates 500 KB stdout, and 8 concurrent `WorldRuntime` threads run isolated | `test_invariant_sql_injection_stdout_flood_and_concurrent_thread_isolation` |
| `C1` `required_evidence_tokens` rejects lazy `"Should I proceed?"` in both `StubUserSimulatorBackend` and `OpenAICompatibleUserBackend` | `test_invariant_c1_required_evidence_enforced_in_both_stub_and_llm_usersim` |
| Flat `ArrowTaskRow` schema emits uniform primitive strings across heterogeneous worlds; `AppWorldULSyntheticEnvironment` strips `spec_json`/`task_spec`, sets `EPISODE_SLICES_KEY`, and populates `_final_answer` | `test_invariant_halo_v2_context_stripping_final_answer_and_arrow_uniformity` |
| Project files (`1.13 MB` total, max `151.8 KB`), zero new symlinks, zero AppWorld canaries/secrets, `halo/` and `competition/` untouched | `test_invariant_repo_and_halo_submission_hygiene` |

---

## 7. Recommended Fix Priority Roadmap

1. **P0 Security & Isolation First (`V2-AUDIT-01`, `V2-AUDIT-02`)**: Seal `gi_frame`/`f_back`/single-`_` attributes and `operator` in `_validate_synthetic_ast`, use a `BaseException` timeout signal (and disallow `except BaseException`/`except:`), or isolate untrusted code execution in a subprocess.
2. **P0 Semantics & Contract (`V2-AUDIT-03`, `V2-AUDIT-04`, `V2-AUDIT-08`)**: Block generic CRUD writes to `StateMachineIR.status_column`, register PK/FK/owner/batch/membership `camelCase` aliases in `_build_endpoint_aliases`, and fix `doc_attachments.doc_id` population in `attach_to_record` while failing `compile_task_plan` if `base_oracle` errors.
3. **P0 Proof Gate, UserSim & `U3`/`F5` Grounding (`V2-AUDIT-06`, `V2-AUDIT-07`, `V2-AUDIT-09`)**: Make `F5_true_abort` mutate DB state so the target operation truly errors and require primary-app inspection; recompute `W8+U3` `expected_answer` against `K`; enforce `depends_on_id` and `prohibited_qa` fallback in `OpenAICompatibleUserBackend`.
4. **P0 Live-LLM Compiler Pipeline (`V2-AUDIT-05`, `V2-AUDIT-12`)**: Harden `prose.py` JSON extraction for `<think>`/fenced JSON, add `llm_codegen.py` (`LLM -> WorldIR/TaskPlanIR + repair loop`), and generalize `perturbations.py` (exact PK regex, non-numeric `C1`/`U3` rejection, `static_args` dedup, dynamic `C3`).
5. **P1 Scoring, Linter, Consistency & Halo Alignment (`V2-AUDIT-10`..`V2-AUDIT-18`)**: Fix multi-step/combined `order_ok`, shaping & Halo collateral parity, linter holes, `consistency.py` SM side-effect checks, `Pool` timestamp rebasing/pruning, `blob_store` projection, naive `date_from`, and `grpo_synthetic_template.yaml` `spec_json`.
6. **P2 Operational Polish (`V2-AUDIT-19`, `V2-AUDIT-20`)**: Clean `C0` `match_keywords`, rollback `_id_counters`, handle `pk=0`, update `unguarded` docs, and emit full v2 `outcome/*` metrics.

---

## 8. Remediation Summary & Verification (`bhagwatgarg/compiler-v2-fixes`)

All **20 verified findings** (`9 P0`, `9 P1`, `2 P2`) have been fixed on `bhagwatgarg/compiler-v2-fixes` (branched off `475d52c2`), all **24** `@pytest.mark.xfail` markers were removed from `projects/appworld_ul/tests/test_compiler_v2_audit.py` with zero weakened assertions, and **2** new offline tests were added covering `compiler/llm_codegen.py` and the live-LLM compiler pipeline.

### Before vs. After Verification

| Check | Before (`475d52c2` Audit Baseline) | After (`bhagwatgarg/compiler-v2-fixes`) |
|---|---|---|
| Full `projects/appworld_ul/tests` suite | `125 passed, 24 xfailed` | `151 passed, 0 failed, 0 xfailed, 0 skipped` |
| `projects/appworld_ul/tests/test_compiler_v2_audit.py` | `9 passed, 24 xfailed` (33 collected) | `35 passed, 0 xfailed` (all 24 reproducers + 9 invariants + 2 offline `llm_codegen` tests) |
| `ruff check projects/appworld_ul` | Clean | `All checks passed!` (exit 0) |
| `ruff format --check projects/appworld_ul` | Clean | `54 files already formatted` (exit 0) |
| `scripts/inspect_compiled_samples.py` (`seed=42`, offline) | `logistics_w6` failed `attach_doc`, `F5`/`U3` ungrounded | `compiled_tasks=13`, `reloaded_rows=13`, `13/13` `proof=True` / `lint=True` |

### Finding Resolution Matrix (`V2-AUDIT-01`..`20`)

| ID | Severity | Status | Primary Fix & Affected Files |
|---|---|---|---|
| `V2-AUDIT-01` | P0 | **RESOLVED** | Blocked frame/code/closure/traceback attributes, all single-`_` attributes, `operator` import, and `from ... import _...`; isolated `WorldRuntime.execute` & print slot in `synthetic/world.py`, `compiler/runtime.py` |
| `V2-AUDIT-02` | P0 | **RESOLVED** | Switched deadline timeout to custom `_ExecutionTimeoutError(BaseException)`, blocked bare `except:` / `except BaseException`, and restored `sys.settrace` cleanly in `finally` (`synthetic/world.py`, `compiler/runtime.py`) |
| `V2-AUDIT-03` | P0 | **RESOLVED** | Rejected `update`/`create` writes to `StateMachineIR.status_column` both statically in `compiler/consistency.py` and at runtime in `compiler/emitter.py` |
| `V2-AUDIT-04` | P0 | **RESOLVED** | Registered PK, table columns, batch/membership/aggregate/blob params, and `legacy_param_aliases` in `_build_endpoint_aliases`, aligned `_build_api_doc` naming/parity, and checked runtime signature parity in `compiler/consistency.py` (`compiler/emitter.py`, `compiler/consistency.py`) |
| `V2-AUDIT-05` | P0 | **RESOLVED** | Added `extract_json_dict` (`<think>` + fenced JSON handling) in `compiler/prose.py`, created `compiler/llm_codegen.py` (`generate_world_ir`, `generate_task_plan_ir`, `compile_world_and_tasks_pipeline`), exported via `compiler/__init__.py`, and threaded `llm` into `compile_reference_suite` (`compiler/reference_worlds.py`) |
| `V2-AUDIT-06` | P0 | **RESOLVED** | Made `F5_true_abort` mutate DB state so the target operation raises a live error in `compiler/perturbations.py`, and restricted `has_domain_inspection` to `primary_apps` + gated `final_i_tgc` on `verified_infeasible` in `compiler/runtime.py` |
| `V2-AUDIT-07` | P0 | **RESOLVED** | Rejected non-numeric `U3` targets and recomputed `expected_answer` dynamically against `K`'s cap even when `is_readonly` is true (`compiler/perturbations.py`) |
| `V2-AUDIT-08` | P0 | **RESOLVED** | Populated `tbl.primary_key` and foreign-key columns targeting `spec.table` in `attach_to_record` (`compiler/emitter.py`), and failed `execute_oracle_and_diff` whenever any `apis.*` call returns an error (`compiler/workflows.py`) |
| `V2-AUDIT-09` | P0 | **RESOLVED** | Enforced `CASCADE` `depends_on_id` against `already_elicited` and deterministic `prohibited_qa` fallback in `OpenAICompatibleUserBackend` (`user_sim/simulator.py`) |
| `V2-AUDIT-10` | P1 | **RESOLVED** | Added per-item/per-rule `missing_evidence_by_id` across `scaffold/repl.py`, `metrics/scoring.py`, `user_sim/simulator.py`, `appworld_ul/runtime.py`, `synthetic/world.py`, and `compiler/runtime.py`; protected pre-ask mutating steps and sibling protected-table endpoints in `compiler/workflows.py`, `compiler/perturbations.py`, and `compiler/runtime.py` |
| `V2-AUDIT-11` | P1 | **RESOLVED** | Gated `confirmation_order` shaping on non-empty `confirmation_rules`, blocked positive `no_collateral`/`format` shaping on wrong answers, and pushed collateral clamp into shaping components for v1 & v2 parity (`compiler/runtime.py`, `halo_env.py`) |
| `V2-AUDIT-12` | P1 | **RESOLVED** | Used exact token-boundary PK matching in oracle preambles (`compiler/workflows.py`), deduplicated `pk_arg_name` vs `static_args`, rejected non-numeric `C1`, and computed dynamic `C3` discrepancy (`compiler/perturbations.py`) |
| `V2-AUDIT-13` | P1 | **RESOLVED** | Added numeric boundary regex, case-insensitive IR/`PerturbationOp` jargon detection, `K` leakage detection, and `_`-compound AppWorld banlist matching across `prompt + K` (`compiler/linter.py`) |
| `V2-AUDIT-14` | P1 | **RESOLVED** | Validated `EndpointIR.validators`, transition `guards`, `DeltaRule.amount_expr`, `AlsoUpdateRule.source_key_field`, and non-self transition reachability statically, and exercised guarded/side-effect transitions in smoke walks (`compiler/consistency.py`) |
| `V2-AUDIT-15` | P1 | **RESOLVED** | Rebased borrowed timestamps from `source_world_now` onto `target_world.world_now` and pruned dangling cross-app specs (`blob_spec`, `batch_spec`, `membership_spec`, `aggregate_spec`, `validators`, SM side effects) in `compiler/pool.py` |
| `V2-AUDIT-16` | P1 | **RESOLVED** | Applied `self._project_row(..., hide_prose_embedded=ep.hide_prose_embedded)` to `blob_store` `read`/`write`/`move`/`attach_to_record` and `batch`/`membership` outputs (`compiler/emitter.py`) |
| `V2-AUDIT-17` | P1 | **RESOLVED** | Normalized naive `date_from`/`date_to` and column timestamps to `world_now` `tzinfo` in `_filter_rows_common` (`compiler/emitter.py`) |
| `V2-AUDIT-18` | P1 | **RESOLVED** | Added `spec_json` to `configs/grpo_synthetic_template.yaml`, created `configs/grpo_compiled_v2_template.yaml`, and cleanly extracted `spec_json`/`task_spec`/`task_spec_json` in `halo_env.py` |
| `V2-AUDIT-19` | P2 | **RESOLVED** | Removed bare `primary_pk` from `C0_negative_control` `prohibited_qa.match_keywords` (`compiler/perturbations.py`) |
| `V2-AUDIT-20` | P2 | **RESOLVED** | Snapshotted/restored `_id_counters` inside `_savepoint`, replaced falsy PK checks with explicit `None`/`""` checks (`pk=0`), updated `unguarded` read `access_token` docs to `required=False` (`compiler/emitter.py`), and emitted `outcome/prohibited_asks`, `outcome/required_evidence_ok`, and `outcome/order_ok` in `halo_env.py` |

### Files Changed on `bhagwatgarg/compiler-v2-fixes`
- **Modified (19)**: `projects/appworld_ul/COMPILER_V2_AUDIT.md`, `projects/appworld_ul/appworld_ul/runtime.py`, `projects/appworld_ul/compiler/__init__.py`, `projects/appworld_ul/compiler/consistency.py`, `projects/appworld_ul/compiler/emitter.py`, `projects/appworld_ul/compiler/linter.py`, `projects/appworld_ul/compiler/perturbations.py`, `projects/appworld_ul/compiler/pool.py`, `projects/appworld_ul/compiler/prose.py`, `projects/appworld_ul/compiler/reference_worlds.py`, `projects/appworld_ul/compiler/runtime.py`, `projects/appworld_ul/compiler/workflows.py`, `projects/appworld_ul/configs/grpo_synthetic_template.yaml`, `projects/appworld_ul/halo_env.py`, `projects/appworld_ul/metrics/scoring.py`, `projects/appworld_ul/scaffold/repl.py`, `projects/appworld_ul/synthetic/world.py`, `projects/appworld_ul/tests/test_compiler_v2_audit.py`, `projects/appworld_ul/user_sim/simulator.py`.
- **Added (2)**: `projects/appworld_ul/compiler/llm_codegen.py`, `projects/appworld_ul/configs/grpo_compiled_v2_template.yaml`.
- **Untouched Protected Paths**: `halo/`, `pyproject.toml`, `uv.lock`, `competition/submission.yaml`, `competition/SUBMISSION.md`.

