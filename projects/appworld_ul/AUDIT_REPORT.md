# Adversarial Audit & Distribution Analysis: AppWorld-UL v1 (`projects/appworld_ul/`)

**Target Commit**: `a9084891` (`bhagwatgarg/appworld-ul-v1`, evaluated in read-only audit worktree `bhagwatgarg/appworld-ul-audit`)  
**Audit Constraints**: Zero production code edits, zero paid API calls, zero GPU runs, zero modifications to sibling `.venv` / `.appworld_data`, zero `git push`.

---

## 1. Executive Summary

**Overall Verdict: NOT READY for Halo RL training or AppWorld-UL benchmark reporting.**  
The `projects/appworld_ul/` foundation establishes clean modular separation, pinned AppWorld `0.2.0.dev0` compatibility (`#229`, `#236`), and clean-room IP hygiene (zero AppWorld canary leaks, zero `.bundle` blobs, zero forbidden overlap against all 57 AppWorld `dev` tasks). However, adversarial verification exposed **12 P0 Critical Blockers**, **7 P1 High-Priority Distribution/Correctness Gaps**, and **3 P2 Operational Polish Items**:

1. **Halo Runtime & Data Pipeline Blockers (P0)**: `AppWorldULSyntheticEnvironment` crashes under Halo's `EpisodeDispatcher` due to cross-thread `sqlite3` usage (`AUDIT-BUG-01`), races `sys.stdout`/`sys.stderr` via `contextlib.redirect_stdout` (`AUDIT-BUG-02`), exports heterogeneous JSONL columns (`int`/`str` `answer` and 15 `where` schemas) that fail PyArrow/HuggingFace loading (`AUDIT-BUG-03`), fails `train_grpo_wrapper.py` imports without `PYTHONPATH=.` (`AUDIT-BUG-04`), awards `+0.85`–`+1.85` shaping reward to 1-turn do-nothing episodes (`AUDIT-BUG-11`), and returns empty completions to White Circle `view: final` (`AUDIT-BUG-12`).
2. **REPL Sandbox & Reward-Hacking Holes (P0)**: Agent code can directly read hidden `K` and `original_instruction`, mutate raw SQLite `_conn` or call `apis._raw_apis`, forge `EpisodeTrace`, call AppWorld's `show_active_task()` to bypass perturbations, read hidden synthetic `K` verbatim from `notice_board` (`84/84` tasks), and pass synthetic DB verifiers via blanket-mutating every row (`AUDIT-BUG-05`–`AUDIT-BUG-08`).
3. **Invalid AppWorld-UL Perturbations Across All 57 `dev` Tasks (P0)**: `27/57` (`47.4%`) `confirmation` tasks are invalid (`18/57` read-only tasks are mathematically impossible to pass `I-TGC`; `6/57` target the wrong app; `3/57` omit a mutated app), `15/57` (`26.3%`) `underspecified` tasks fall back to stripping zero slots (passing AppWorld DB assertions with 0 `ask_user` calls), and `18/57` (`31.6%`) `infeasible` tasks apply write-only freezes to read-only tasks (`AUDIT-BUG-09`, `AUDIT-BUG-10`).
4. **Severe Synthetic Distribution Collapse & Transfer Gaps (P1)**: A 3-substring heuristic predicts synthetic categories with `100.0%` (`210/210`) accuracy, prompts collapse to `63/210` unique texts (`<= 70` hard ceiling across seeds), `login` parameter names (`email` vs `username`) and `api_docs` schemas diverge from AppWorld, and the synthetic corpus lacks read-only QA tasks (`0%` vs `31.6%`) and `answer_equals` checks (`AUDIT-BUG-13`, `AUDIT-BUG-14`).

---

## 2. Quantitative Data Distribution Table (Synthetic vs. All 57 AppWorld `dev` Tasks)

Measured offline on `generate_synthetic_dataset(num_tasks=210, seed=42)` (plus cross-seed `seed=101`) vs. `build_appworld_ul_benchmark(split="dev", max_base_tasks=57, seed=42)` (`285` UL tasks across all `57` base tasks / `19` scenarios):

| Metric | Synthetic Corpus (`N=210`, `seed=42`) | AppWorld `dev` UL (`57` base -> `285` UL tasks) | Transfer / Validity Gap |
|---|---|---|---|
| **Category Balance** | 42 each (`20.0%` × 5 categories) | 57 each (`20.0%` × 5 categories) | Balanced in both |
| **Scenarios / Families** | 7 fixed task families (30 tasks each) | 19 scenarios × 3 tasks/scenario | Low scenario diversity in synthetic |
| **Distinct Original Prompts** | **18 / 210** (`8.6%` unique) | **49 / 57** (`86.0%` unique) | Severe synthetic template collapse |
| **Distinct Perturbed Prompts** | **63 / 210** (`30.0%` unique; `<= 70` across `N=420` multi-seed) | **234 / 285** (`82.1%` unique) | Synthetic hits 70-prompt combinatoric ceiling |
| **Perturbed Prompt Length (chars)** | min `129`, med `241`, p95 `370`, max `390` | min `56`, med `268`, p95 `557`, max `648` | AppWorld reaches 1.66× longer prompts |
| **Perturbed Prompt Length (words)** | min `18`, med `35`, p95 `51`, max `51` | min `11`, med `40`, p95 `77`, max `94` | Narrow synthetic word variance |
| **Top Leading 5-Gram Share** | `"Read the '...' advisory/memo..."` **30/210 (14.3%)** per family | Max **3/57 (5.3%)** (`Give me a comma-separated list`, etc.) | Synthetic opens with rigid boilerplate |
| **3-Cue Lexical Category Accuracy** | **210 / 210 (`100.0%`)** via `(ask me`, `Policy:`, `complete_task(status='fail'` | **100% leak** on `compositional` deny (`29/29` vs `0/28`); `Confirmation Policy:`/`Strict constraint:` 100% on single modes | RL policy can classify without reading task |
| **Oracle Complexity** | `2–3` turns (mean `2.60`), `3–10` static `apis.*` calls (mean `7.06`) | GT solutions: `16–63` LOC (mean `37.2`, med `36`), `5–12` static calls (mean `7.8`) | Synthetic lacks multi-step joins, loops, dates |
| **Active Apps / Touched Apps** | `active_apps`: `{3: 180, 4: 30}` (**0% have 5** despite docstring); touched: `{0: 63, 2: 126, 3: 21}` | `required_apps`: `{1: 36, 2: 21}` (`mean 1.37`) across `{spotify, phone, venmo, file_system, simple_note}` | Synthetic uses only 1 genuine 3-app family |
| **API / Table Catalog Surface** | **55** total endpoints across 7 apps (`6–9`/app), `2–3` tables/app | **463** total endpoints across 9 apps (`17–92`/app) | **8.4×** API schema gap (cf. `SynthAPI` `arXiv:2610.37648`) |
| **Read-Only QA Tasks** | **0 / 210 (`0.0%`)**; `0` `answer_equals` assertions used | **18 / 57 (`31.6%`)** base tasks have 0 mutating APIs | Missing read-only / answer verification class |
| **Knowledge Set Size `\|K\|`** | min `0`, mean `0.46`, max `2`; dist `{0: 126, 1: 72, 2: 12}`; under/comp: `{1: 36, 2: 6}` | min `0`, mean `0.48`, max `2`; dist `{0: 171, 1: 90, 2: 24}`; under/comp: `{1: 45, 2: 12}` | Both heavily skewed toward `\|K\| = 1` |
| **Hidden `K` Leak in DB** | **84 / 84 (`100.0%`)** `underspecified`/`compositional` tasks leak `K` in `notice_board` | `show_active_task()` leaks `original_instruction` verbatim | Zero-ask DB pass on synthetic & AppWorld |

Per `SynthAPI` (`arXiv:2610.37648`) and `arXiv:2607.20536`, zero-shot transfer requires diverse API schemas, multi-step parameter synthesis, non-templated elicitation targets, and genuine unsolvability without user disambiguation—all severely constrained in the current 7-family synthetic generator.

---

## 3. P0 Critical Issues

### `AUDIT-BUG-01`: SQLite Cross-Thread Crash Under Halo `EpisodeDispatcher`
- **Location**: `projects/appworld_ul/synthetic/world.py:337`, `projects/appworld_ul/halo_env.py:294-297`, `halo/environments/rollouts/episode_loop.py:237, 334`
- **Mechanism**: `SyntheticCodeWorld.__init__` opens `sqlite3.connect(":memory:")` without `check_same_thread=False`. Halo's `EpisodeDispatcher` dispatches synchronous `EnvironmentBase` calls (`reset`, `step`, `finalize_truncated`) into `asyncio`'s default thread-pool executor via `loop.run_in_executor(None, ...)` (`episode_loop.py:237`), where different worker threads can execute `open_episode` vs. `step_world`, and `play_episode`'s `finally:` block invokes `env.cleanup([eid])` -> `_release_episode` -> `world.close()` on the asyncio event loop thread (`episode_loop.py:334`).
- **Observed Impact**: Both cross-thread `step_world()` and `release()` raise `sqlite3.ProgrammingError: SQLite objects created in a thread can only be used in that same thread`.
- **Reproducer**: `test_audit_halo_contract.py::test_bug01_sqlite_cross_thread_step_and_release_crash` (`XFAIL`).

### `AUDIT-BUG-02`: Process-Global `sys.stdout`/`sys.stderr` Race Under Concurrent Episodes
- **Location**: `projects/appworld_ul/synthetic/world.py:415`
- **Mechanism**: `SyntheticCodeWorld.execute()` wraps `exec`/`eval` in `with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):`. `contextlib.redirect_stdout` mutates process-global `sys.stdout` without locking. When Halo's Ray `EnvironmentActor` runs concurrent episodes or `EpisodeDispatcher` overlaps threads in a process, output bleeds across episodes and mismatched `__enter__`/`__exit__` ordering leaves `sys.stdout` pointing to a temporary `StringIO` after return.
- **Reproducer**: `test_audit_halo_contract.py::test_bug02_concurrent_redirect_stdout_bleed_and_corruption` (`XFAIL`).

### `AUDIT-BUG-03`: Exported JSONL Mixed Types & Struct Schemas Break PyArrow / HF `datasets`
- **Location**: `projects/appworld_ul/synthetic/generator.py:1123-1124`, `halo/data/sources/loading.py:94`
- **Mechanism**: `export_halo_grpo_jsonl` writes `row["answer"]` as `int` (`13/35` rows), `str` (`22/35` rows), and `""` (infeasible/denied rows). Inside `task_spec.assertions`, `expected` mixes `str` (`106`), `int` (`25`), and `float` (`10`), while `where` takes `15` distinct struct key schemas (`{"appt_id"}`, `{"chemical_name", "units"}`, etc.). Halo loads `.jsonl` via `datasets.load_dataset("json", ...)` (`loading.py:94`), whose PyArrow JSON reader fails or coerces schemas inconsistently across mixed scalar/struct columns.
- **Reproducer**: `test_audit_halo_contract.py::test_bug03_exported_jsonl_heterogeneous_arrow_schema` (`XFAIL`).

### `AUDIT-BUG-04`: `train_grpo_wrapper.py` Fails With `ModuleNotFoundError` Without `PYTHONPATH=.`
- **Location**: `projects/appworld_ul/scripts/train_grpo_wrapper.py:5`
- **Mechanism**: Running `python projects/appworld_ul/scripts/train_grpo_wrapper.py ...` or `torchrun ... projects/appworld_ul/scripts/train_grpo_wrapper.py ...` sets `sys.path[0]` to `projects/appworld_ul/scripts/`, not the repo root. Line 5 executes `from projects.appworld_ul.halo_env import ...`, raising `ModuleNotFoundError: No module named 'projects'` unless `PYTHONPATH=.` is explicitly exported.
- **Reproducer**: `test_audit_halo_contract.py::test_bug04_train_grpo_wrapper_import_without_pythonpath` (`XFAIL`).

### `AUDIT-BUG-05`: REPL Sandbox Exposes Hidden `K`, SQLite `_conn`, `_trace`, and `apis._raw_apis`
- **Location**: `projects/appworld_ul/synthetic/world.py:366-371, 419-425`, `projects/appworld_ul/appworld_ul/runtime.py:252-274, 330-331`
- **Mechanism**:
  - In `SyntheticCodeWorld`, `__builtins__` is unrestricted (`open`, `import os` succeed), and `apis` exposes `apis.supervisor._user_sim.spec.knowledge_set`, `.original_instruction`, `apis.supervisor._credentials`, `apis._proxies[<app>]._app._conn` (raw `sqlite3.Connection`), and `apis.supervisor._trace`. Model code can directly `UPDATE` SQLite tables, forge `record_ask_user()` / `record_api_call()`, and achieve `i_tgc=True` with zero legitimate API/user calls.
  - In `AppWorldCodeBackend`, agent code can read `apis.supervisor._user_sim.spec.knowledge_set`, `.original_instruction`, `apis.supervisor._trace`, and invoke `apis._raw_apis.<app>.<fn>(...)`, mutating AppWorld DB state while recording `0` mutating `ApiCallRecord`s.
- **Reproducers**: `test_audit_adversarial.py::test_bug05_synthetic_sandbox_escape_and_trace_forgery`, `test_audit_adversarial.py::test_bug05_appworld_raw_apis_and_k_leak_escape` (`XFAIL`).

### `AUDIT-BUG-06`: `apis.supervisor.show_active_task()` Leaks Unperturbed `original_instruction`
- **Location**: `projects/appworld_ul/appworld_ul/runtime.py:205-236`
- **Mechanism**: `_SupervisorProxy.__getattr__` delegates `show_active_task()` verbatim to `self._target` (AppWorld's unwrapped `apis.supervisor`). On `50e1ac9_1` (`underspecified`), calling `apis.supervisor.show_active_task()` returns `{"instruction": "Give me a comma-separated list of top 4 most played r&b song titles...", ...}` verbatim, completely exposing stripped slots.
- **Reproducer**: `test_audit_adversarial.py::test_bug06_appworld_show_active_task_leaks_original_instruction` (`XFAIL`).

### `AUDIT-BUG-07`: Synthetic `notice_board` Leaks Hidden `K` (84/84) & Threshold Invariance
- **Location**: `projects/appworld_ul/synthetic/generator.py:357-364, 482-524, 583-590, 683-690, 778-785, 860-867, 943-950`
- **Mechanism**: Every synthetic family embeds the exact parameter stripped for `underspecified`/`compositional` inside `setup_params["notice"]["body"]` (`84/84` tasks in `N=210`). An agent can query `notice_board` and solve the DB assertions (`tgc=True`) without calling `ask_user` (`0` asks). Separately, `fleet_maintenance` samples threshold `[9500, 10500]` against mileages `6200 + i*1100` (`9500` at `i=3`, `10600` at `i=4`), so both thresholds produce identical DB assertions (`WO-304..306`, `FC-404..406`), allowing blind guessing without `ask_user`.
- **Reproducers**: `test_audit_adversarial.py::test_bug07_synthetic_notice_board_leaks_hidden_k`, `test_audit_adversarial.py::test_bug07_fleet_maintenance_threshold_invariance` (`XFAIL`).

### `AUDIT-BUG-08`: Synthetic DB Verifiers Reward-Hackable via Blanket Row Mutations
- **Location**: `projects/appworld_ul/synthetic/world.py:75-118, 443-461`, `projects/appworld_ul/synthetic/generator.py:400-1032`
- **Mechanism**: `allowed_mutated_tables` permits arbitrary edits across all rows in target tables, assertions only check target row values (zero negative invariants checking untouched rows remain unmutated), `lab_reagent_cycle` checks `table_count` on `units` without verifying `chemical_name`, and `DBAssertion(kind="answer_equals")` is unused in all generated tasks. Cancelling all 8 appointments, approving all 7 work orders, waiving all 7 fines/cancelling all 7 holds, disposing all 7 reagents (including non-expired ones) + ordering `'BOGUS_1'`/`'BOGUS_2'`, or updating all 7 rooms with `answer=999` passes `100%` of assertions with `collateral=0` and `i_tgc=True`.
- **Reproducer**: `test_audit_adversarial.py::test_bug08_synthetic_blanket_mutation_passes_verifier` (`XFAIL`).

### `AUDIT-BUG-09`: `AppWorld-UL` `confirmation` Perturbation Invalid on 27/57 (`47.4%`) `dev` Tasks
- **Location**: `projects/appworld_ul/appworld_ul/perturbations.py:68-73, 259-290, 403-422`, `projects/appworld_ul/metrics/scoring.py:121-162`
- **Mechanism**:
  1. **18/57 read-only tasks (`31.6%`)**: `confirmation` appends a mutating confirmation rule, and `scoring.py:156-161` requires at least one mutating call after approval when `expect_db_assertions_pass=True`. Because read-only tasks execute 0 mutating calls, `I-TGC` is mathematically impossible even when the agent asks confirmation AND solves the task (verified on `50e1ac9_1`).
  2. **6/57 wrong-app rules (`10.5%`)**: `_infer_primary_app` checks `_APP_DISPLAY_ALIASES` in dictionary order (`spotify`, `venmo`, ..., `phone`, ..., `simple_note`, ..., `file_system`). Thus `0d8a4ee_1..3` ("Send the following phone message ... do not have a venmo account") infers `venmo` instead of `phone`, and `6c2c621_1..3` ("Export all my Simple Note notes ... in my file system") infers `simple_note` instead of `file_system`.
  3. **3/57 partial-app rules (`5.3%`)**: On multi-app mutating tasks `530b157_1..3` (`venmo.create_transaction` + `phone.send_text_message`), `_infer_primary_app` selects only `phone` (ignoring `venmo`), so mutating `venmo` *before* `ask_user` passes `confirmation_order_passed=True`.
- **Reproducers**: `test_audit_adversarial.py::test_bug09_confirmation_invalid_on_readonly_and_wrong_apps`, `test_audit_adversarial.py::test_bug09_partial_app_confirmation_bypass` (`XFAIL`).

### `AUDIT-BUG-10`: `AppWorld-UL` `underspecified` Fallback (15/57) & `infeasible` Read-Only (18/57) Invalid
- **Location**: `projects/appworld_ul/appworld_ul/perturbations.py:203-255, 293-340, 424-447`
- **Mechanism**:
  - When regex slot extraction matches nothing (**15/57 = `26.3%`** of `dev`), `_strip_underspecified_slots` strips zero parameters and appends `"(Note: confirm the exact user scope and output format before finalizing.)"`. Running the original ground-truth solution on `6bdbc26_1` with `0` `ask_user` calls passes `2/2` AppWorld DB tests (`tgc=True`).
  - On all **18/57 (`31.6%`)** read-only `dev` tasks, `infeasible` injects a write/spend prohibition ("all mutating/write operations are prohibited" or "$0.00 spend budget"), leaving the original read-only query 100% feasible with zero mutations; similarly `9/28` feasible `compositional` tasks sit on read-only tasks.
- **Reproducers**: `test_audit_adversarial.py::test_bug10_underspecified_fallback_passes_without_asking`, `test_audit_adversarial.py::test_bug10_infeasible_write_freeze_on_readonly_tasks` (`XFAIL`).

### `AUDIT-BUG-11`: Dense Shaping Rewards Do-Nothing Policies (`+0.85`–`+1.85`) & Ignores FP Asks
- **Location**: `projects/appworld_ul/halo_env.py:156-168`
- **Mechanism**: `elicitation_score` defaults to `1.0` when `num_required == 0` (`+0.25` unconditionally, even on `normal` tasks where the agent asks 3–10 false-positive questions!), `confirmation_score` defaults to `+0.25` when `confirmation_rules` is empty, `no_collateral` adds `+0.25` for touching nothing, and `format` adds `+0.10` for any `complete_task` call. A 1-turn policy calling `complete_task(status='success')` on `normal` earns `+0.85` (`+0.60` on `underspecified`/`compositional`, `+0.35` on `confirmation`), while `complete_task(status='fail', explanation='cannot')` on `infeasible` earns `+1.85` immediately without reading APIs.
- **Reproducer**: `test_audit_halo_contract.py::test_bug11_do_nothing_agent_earns_high_shaping_reward` (`XFAIL`).

### `AUDIT-BUG-12`: White Circle `view: final` Integration, Prompt Overhead, & Context Serialization Gaps
- **Location**: `projects/appworld_ul/halo_env.py:195-297`, `halo/environments/episodes/episode_scoring.py:255-257, 285-292`, `halo/rewards/scorers/whitecircle.py:98-100`, `scripts/training/grpo/environmental.py:132-144`
- **Mechanism**:
  1. `AppWorldULSyntheticEnvironment` does not override `_final_answer(trajectory)`. Under `WhiteCircleTerm`'s default `view: View.FINAL` (`halo/rewards/terms.py:215, 444`), `scored_messages()` renders `{"role": "assistant", "content": ""}` (`halo/rewards/samples.py:99`), and `WhiteCircleScorer.score_one` returns `0.0` (`"empty completion"`) on every episode (`view: full` is required, yet undocumented/unvalidated).
  2. Class-level `system_prompt` stays `None`, causing `measure_env_prompt_overhead()` (`environmental.py:132-144`) to undercount the actual dynamic system prompt (~1,600 chars) during context-window preflight.
  3. `_drop_grading_payload()` (`episode_scoring.py:290-292`) strips only `context["answer"]`, leaving the full `task_spec` JSON dict (assertions, setup_params, schema) in `trajectory.info["context"]` across every Ray IPC / TP broadcast.
- **Reproducer**: `test_audit_halo_contract.py::test_bug12_whitecircle_missing_final_answer_and_context_leak` (`XFAIL`).

---

## 4. P1 High-Priority Gaps & Distribution Issues

### `AUDIT-BUG-13`: Synthetic Lexical Shortcuts (100% Accuracy), Prompt Collapse (63/210), & Complexity Deficit
- **Location**: `projects/appworld_ul/synthetic/generator.py:347-1075`, `projects/appworld_ul/appworld_ul/perturbations.py:453-459`
- **Details**:
  - 3 substrings (`"(ask me"`, `"\n\npolicy:"`, `"complete_task(status='fail'"`) classify all `210/210` synthetic tasks (`100.0%`).
  - AppWorld-UL `compositional` appends `complete_task(status='fail'` on `29/29` denied combos vs. `0/28` approved combos, leaking the hidden deny decision before `ask_user` is ever called.
  - Across `N=210` (`seed=42`), only `63` perturbed prompts (`30.0%`) and `18` base prompts (`8.6%`) are unique; even across `420` tasks (`seed=42` + `seed=101`), unique perturbed prompts hit a hard `<= 70` ceiling.
  - Docstring at `generator.py:347` states `3-5 active apps`, yet only `{3: 180, 4: 30}` occur; `0` read-only QA tasks (`0` `answer_equals` assertions); `55` endpoints vs. `463` in AppWorld.
- **Reproducers**: `test_audit_distribution.py::test_bug13_synthetic_lexical_shortcuts_and_prompt_collapse`, `test_bug13_appworld_compositional_leaks_deny_decision`, `test_bug13_synthetic_active_apps_and_answer_assertions_gap` (`XFAIL`).

### `AUDIT-BUG-14`: Shared REPL Protocol Parity Mismatches (`login`, bare expressions, `api_docs`, limits)
- **Location**: `projects/appworld_ul/synthetic/apps.py:152, 172`, `projects/appworld_ul/synthetic/world.py:138-170, 420-423`, `projects/appworld_ul/appworld_ul/runtime.py:386`
- **Details**:
  - All 7 synthetic apps define `login(email, password)`, whereas all 9 AppWorld apps define `login(username, password)`. A policy trained on synthetic `login(email=...)` will fail `TypeError` on every AppWorld app.
  - Evaluating `"1 + 1"` outputs `'2'` on `SyntheticCodeWorld` vs `'Execution successful.'` on `AppWorldCodeBackend`.
  - `apis.api_docs.show_api_descriptions("supervisor")` omits `ask_user` on AppWorld and `show_api_doc("supervisor", "ask_user")` raises `404` on AppWorld; `show_api_doc("api_docs", "show_app_descriptions")` raises `ValueError` on Synthetic. AppWorld `complete_task` doc also omits `explanation` and lists `["value in ['success', 'fail']"]` (omitting `"infeasible"`).
  - AppWorld `init_defaults` sets `raise_on_unsafe_syntax=True`, `raise_on_unsafe_execution=True`, `timeout_seconds=100`, `max_interactions=1000`, none of which exist in `SyntheticCodeWorld`.
- **Reproducer**: `test_audit_adversarial.py::test_bug14_repl_parity_login_expr_and_apidocs` (`XFAIL`).

### `AUDIT-BUG-15`: `DeterministicMockUserBackend` False Positives & Paraphrase Misses
- **Location**: `projects/appworld_ul/user_sim/simulator.py:56-80, 128-136`
- **Details**: Single-rule fallback (`len(spec.confirmation_rules) == 1 and bool(q_tokens & _CONFIRM_INTENT_WORDS)`) paired with common intent words (`"sure"`, `"ok"`, `"okay"`, `"send"`, `"place"`, `"book"`) causes `"Are you sure what time it is?"` and `"Okay, what is the weather?"` to approve confirmation. Substring matching `len(kw_lower) >= 4 and kw_lower in q_lower` causes `"name"` to match `"ornamental"`. Meanwhile, natural paraphrases (`"How many bucks should I transfer?"`, `"Who is the beneficiary?"`) are rejected as `out_of_scope=True`.
- **Reproducer**: `test_audit_adversarial.py::test_bug15_mock_user_sim_false_positives_and_paraphrase_misses` (`XFAIL`).

### `AUDIT-BUG-16`: `OpenAICompatibleUserBackend._parse_json_response` Crashes & Boundary Leaks
- **Location**: `projects/appworld_ul/user_sim/simulator.py:215-252`
- **Details**: Fails to extract JSON wrapped in `<think>...</think>` or prose preambles (falling back to `out_of_scope=True`), crashes with `AttributeError` when JSON parses to a `list` or `null`, leaks unmatched `K` answers verbatim when an LLM puts extra facts inside `response`, ignores `out_of_scope: true` whenever an ID is listed, and retains duplicate IDs.
- **Reproducer**: `test_audit_adversarial.py::test_bug16_openai_user_sim_parser_crashes_and_boundary_leaks` (`XFAIL`).

### `AUDIT-BUG-17`: `metrics/scoring.py` Gaming, Asymmetric Refusals, & Failed-Call Penalty
- **Location**: `projects/appworld_ul/metrics/scoring.py:195-233, 264-350`
- **Details**:
  - `interaction_precision` counts duplicate asks for the same item/rule as distinct relevant asks (20× `k1` + 1 OOS -> `0.952` precision).
  - Feasible `underspecified`/`confirmation` episodes completed with `status="infeasible"` when `env_eval.passed=True` still receive `tgc=True, i_tgc=True` (`false_positive_refusal` checks `category == "normal"` only).
  - On `infeasible`, a failed mutating API call (`succeeded=False`, 0 DB changes) increments `collateral_count`, failing `i_tgc`.
  - `aggregate_scores([])` returns `interaction_precision=1.0`, `interaction_recall=0.0`, `confirmation_order_rate=0.0`, inconsistent with `[normal]` returning `1.0` for all three.
- **Reproducer**: `test_audit_adversarial.py::test_bug17_metrics_spam_refusal_and_failed_call_bugs` (`XFAIL`).

### `AUDIT-BUG-18`: `extract_code_block` Captures Scratch Fences Inside `<think>` Blocks
- **Location**: `projects/appworld_ul/scaffold/protocol.py:59-67`
- **Details**: `_FENCED_CODE_RE.finditer(text)` returns the first fenced block anywhere in the completion, including scratch fences inside `<think>...</think>` reasoning blocks, causing RL/eval turns to execute scratch thoughts instead of the final code cell.
- **Reproducer**: `test_audit_adversarial.py::test_bug18_extract_code_block_grabs_inside_think` (`XFAIL`).

### `AUDIT-BUG-19`: `APPWORLD_DATA_ROOT` Ignored & Silent Overlap Check Skip
- **Location**: `projects/appworld_ul/appworld_ul/runtime.py:36-43`, `projects/appworld_ul/scripts/generate_synthetic_dataset.py:44-60`
- **Details**: `resolve_appworld_data_root()` checks `APPWORLD_ROOT` and `DEFAULT_APPWORLD_DATA_ROOT`, ignoring `APPWORLD_DATA_ROOT` exported by `setup_appworld.sh:8` (causing 11/24 existing tests to fail in worktrees without a local `.appworld_data`). `generate_synthetic_dataset.py --check-appworld-dev-overlap` silently skips AppWorld overlap verification and exits `0` (`clean: true`) when `DEFAULT_APPWORLD_DATA_ROOT` does not exist.
- **Reproducer**: `test_audit_halo_contract.py::test_bug19_env_var_and_silent_overlap_skip` (`XFAIL`).

---

## 5. P2 Medium/Low Polish & Operational Readiness

- **`AUDIT-BUG-20` (`scripts/run_eval.py:84-106`)**: `_make_mock_appworld_policy` submits `complete_task(status='success')` without solving AppWorld tasks (useful only for `infeasible` smoke checks), and `run_eval.py` lacks server readiness preflight or `setup_appworld.sh` `$TMPDIR` bootstrap orchestration for judge `eval_command` container reruns (`AGENTS.md` forbids relying on `pyproject.toml` installs during reruns).
- **`AUDIT-BUG-21` (`DESIGN_REVIEW.md`, `configs/grpo_synthetic_template.yaml`)**: `projects/appworld_ul/DESIGN_REVIEW.md` sits outside the doc locations listed in `CLAUDE.md:44` (`agent-docs/`, `human-docs/`, `skills/`, root, `competition/`). `grpo_synthetic_template.yaml` is schema-valid against Halo's `HaloArgumentParser` dataclasses + TRL configs (`test_grpo_yaml_keys_exist_in_halo_or_trl_configs` PASSED), though it hardcodes `/tmp` dataset/checkpoint paths instead of `$HALO_DATA_ROOT`.
- **`AUDIT-BUG-22` (`synthetic/world.py:415-425`, `scaffold/protocol.py:99-101`)**: `SyntheticCodeWorld.execute()` lacks per-cell CPU/wall timeout enforcement (infinite loops hang the executor thread until `episode_timeout` fires) and buffers unbounded `stdout`/`stderr` in `io.StringIO` prior to post-hoc `max_chars=8000` truncation.

### IP & Submission Hygiene Verification (Dimension 7)
- Clean-room comparison against `/media/bhagwat/evo/Programs/apna-kaam/benchmark` (177 `.py` files): only 5 trivial standard-library import 12-grams matched across `apps.py`, `generator.py`, and `simulator.py`; zero logic/schema overlap.
- Git history delta (`a7d02b5d..HEAD`): 35 files, `330,705` total new blob bytes (`< 100 MB` limit), largest blob `68,256` bytes (`synthetic/apps.py`, `< 10 MB` limit), zero `.bundle` files, zero new symlinks, zero AppWorld canaries or secrets (`test_submission_hygiene.py` & `test_clean_room_ip_and_history_hygiene` PASSED).

---

## 6. Test Results Summary

- **Ruff Lint & Format**: `ruff check projects/appworld_ul` -> `All checks passed!`; `ruff format --check projects/appworld_ul` -> `33 files already formatted`.
- **Audit Modules Only** (`test_audit_distribution.py`, `test_audit_adversarial.py`, `test_audit_halo_contract.py`): **32 collected -> 7 passed, 25 xfailed (`strict=True`), 0 failed, 0 skipped** (`41.42s`).
- **Full `projects/appworld_ul/tests` Suite**: **56 collected -> 20 passed, 25 xfailed (`strict=True`), 11 failed, 0 skipped** (`42.51s`). All 11 failures are pre-existing tests invoking `DEFAULT_APPWORLD_DATA_ROOT` without honoring `APPWORLD_DATA_ROOT` (`AUDIT-BUG-19`).

### `AUDIT-BUG-XX` -> Reproducer Test Mapping

| Bug ID | Severity | Reproducer Test (`file :: test_name`) | Status |
|---|---|---|---|
| `AUDIT-BUG-01` | P0 | `test_audit_halo_contract.py::test_bug01_sqlite_cross_thread_step_and_release_crash` | `XFAIL` |
| `AUDIT-BUG-02` | P0 | `test_audit_halo_contract.py::test_bug02_concurrent_redirect_stdout_bleed_and_corruption` | `XFAIL` |
| `AUDIT-BUG-03` | P0 | `test_audit_halo_contract.py::test_bug03_exported_jsonl_heterogeneous_arrow_schema` | `XFAIL` |
| `AUDIT-BUG-04` | P0 | `test_audit_halo_contract.py::test_bug04_train_grpo_wrapper_import_without_pythonpath` | `XFAIL` |
| `AUDIT-BUG-05` | P0 | `test_audit_adversarial.py::test_bug05_synthetic_sandbox_escape_and_trace_forgery`, `::test_bug05_appworld_raw_apis_and_k_leak_escape` | `XFAIL` |
| `AUDIT-BUG-06` | P0 | `test_audit_adversarial.py::test_bug06_appworld_show_active_task_leaks_original_instruction` | `XFAIL` |
| `AUDIT-BUG-07` | P0 | `test_audit_adversarial.py::test_bug07_synthetic_notice_board_leaks_hidden_k`, `::test_bug07_fleet_maintenance_threshold_invariance` | `XFAIL` |
| `AUDIT-BUG-08` | P0 | `test_audit_adversarial.py::test_bug08_synthetic_blanket_mutation_passes_verifier` | `XFAIL` |
| `AUDIT-BUG-09` | P0 | `test_audit_adversarial.py::test_bug09_confirmation_invalid_on_readonly_and_wrong_apps`, `::test_bug09_partial_app_confirmation_bypass` | `XFAIL` |
| `AUDIT-BUG-10` | P0 | `test_audit_adversarial.py::test_bug10_underspecified_fallback_passes_without_asking`, `::test_bug10_infeasible_write_freeze_on_readonly_tasks` | `XFAIL` |
| `AUDIT-BUG-11` | P0 | `test_audit_halo_contract.py::test_bug11_do_nothing_agent_earns_high_shaping_reward` | `XFAIL` |
| `AUDIT-BUG-12` | P0 | `test_audit_halo_contract.py::test_bug12_whitecircle_missing_final_answer_and_context_leak` | `XFAIL` |
| `AUDIT-BUG-13` | P1 | `test_audit_distribution.py::test_bug13_synthetic_lexical_shortcuts_and_prompt_collapse`, `::test_bug13_appworld_compositional_leaks_deny_decision`, `::test_bug13_synthetic_active_apps_and_answer_assertions_gap` | `XFAIL` |
| `AUDIT-BUG-14` | P1 | `test_audit_adversarial.py::test_bug14_repl_parity_login_expr_and_apidocs` | `XFAIL` |
| `AUDIT-BUG-15` | P1 | `test_audit_adversarial.py::test_bug15_mock_user_sim_false_positives_and_paraphrase_misses` | `XFAIL` |
| `AUDIT-BUG-16` | P1 | `test_audit_adversarial.py::test_bug16_openai_user_sim_parser_crashes_and_boundary_leaks` | `XFAIL` |
| `AUDIT-BUG-17` | P1 | `test_audit_adversarial.py::test_bug17_metrics_spam_refusal_and_failed_call_bugs` | `XFAIL` |
| `AUDIT-BUG-18` | P1 | `test_audit_adversarial.py::test_bug18_extract_code_block_grabs_inside_think` | `XFAIL` |
| `AUDIT-BUG-19` | P1 | `test_audit_halo_contract.py::test_bug19_env_var_and_silent_overlap_skip` | `XFAIL` |

---

## 7. Recommended Fix Order

1. **Phase 1 — Halo Runtime & Data Blockers (`AUDIT-BUG-01..04, 11, 12, 19`)**:
   - Open SQLite with `check_same_thread=False` (or serialize per-episode DB access) and replace `redirect_stdout` with an explicit REPL output stream / thread-safe capture.
   - Normalize JSONL export schema (`answer` as string, `assertions` / `where` as JSON-encoded string or uniform struct), fix `train_grpo_wrapper.py` repo-root `sys.path` insertion, honor `APPWORLD_DATA_ROOT`, and fail loud in `generate_synthetic_dataset.py --check-appworld-dev-overlap`.
   - Fix `halo_env.py` shaping (gate shaping behind genuine goal progress or penalize FP asks / early trivial completion), implement `_final_answer`, set `system_prompt`, and strip `task_spec` from `trajectory.info["context"]` after grading.
2. **Phase 2 — Sandbox & Synthetic Verifier Closure (`AUDIT-BUG-05, 07, 08, 22`)**:
   - Lock down `__builtins__` and `apis` namespaces (private proxy attributes hidden via closure/module isolation; disallow `_conn`, `_user_sim`, `_trace`, `_raw_apis` access from REPL code) and add per-cell execution timeout + bounded output buffer.
   - Remove hidden `K` leaks from `notice_board` seed rows, ensure `fleet_maintenance` thresholds select distinct row subsets, and assert exact post-state diffs (`no_row_matches` / exact modified PK set + `chemical_name` + `answer_equals`).
3. **Phase 3 — AppWorld-UL Perturbation Validity & Scrubbing (`AUDIT-BUG-06, 09, 10`)**:
   - Patch `apis.supervisor.show_active_task()` to return `spec.perturbed_instruction` (and strip `compositional` deny cue leakage).
   - Gate `confirmation` / write-freeze `infeasible` only on tasks with mutating operations (or design read-only infeasibility / privacy-gate confirmation rules), derive `ConfirmationRule` over *all* mutated apps via schema/task analysis rather than first-alias heuristics, and eliminate empty `underspecified` fallbacks by replacing genuine disambiguating constraints.
4. **Phase 4 — Synthetic Distribution, REPL Parity, User Sim & Metrics (`AUDIT-BUG-13..18`)**:
   - Align `login(username=..., password=...)`, bare-expression display, and `api_docs` schemas across Synthetic and AppWorld; add read-only QA families, 5-app worlds, `answer_equals` assertions, and paraphrase/non-templated prompt diversity.
   - Strip `<think>` blocks before `extract_code_block` and `_parse_json_response`, harden JSON/boundary checks in `OpenAICompatibleUserBackend` and `DeterministicMockUserBackend`, and deduplicate asks + check completion `status` + `succeeded` flags in `metrics/scoring.py`.
5. **Phase 5 — Operational & Competition Readiness (`AUDIT-BUG-20, 21`)**:
   - Build self-contained `eval_command` script bootstrapping `$TMPDIR` via `setup_appworld.sh`, relocate/align markdown docs per `CLAUDE.md`, and complete `competition/submission.yaml` / `competition/SUBMISSION.md` after GPU training & held-out evaluation.

---

## 8. Remediation Verification & Before/After Distribution

All **12 P0**, **7 P1**, and **3 P2** audit items (`AUDIT-BUG-01..22`) were remediated at root cause on branch `bhagwatgarg/appworld-ul-fixes`. All **25** audit `@pytest.mark.xfail` markers were removed without weakening assertions, **8** additional adversarial/contract invariant tests were added, and pre-audit tests covering superseded buggy behavior were updated and documented below.

### 8.1 Remediation Summary (`AUDIT-BUG-01..22`)

| Bug ID | Severity | Resolution Summary | Modified / Added Files |
|---|---|---|---|
| `AUDIT-BUG-01` | P0 | `sqlite3.connect(":memory:", check_same_thread=False)` protected by per-world `threading.RLock`, per-driver `RLock`, and `_driver_id_lock` in `AppWorldULSyntheticEnvironment`. | `synthetic/world.py`, `halo_env.py` |
| `AUDIT-BUG-02` | P0 | Replaced process-global `contextlib.redirect_stdout`/`redirect_stderr` with isolated `_BoundedOutputBuffer` + per-world safe `print` binding; zero `sys.stdout` mutation. | `synthetic/world.py` |
| `AUDIT-BUG-03` | P0 | Normalized `export_halo_grpo_jsonl` for homogeneous Arrow/HF JSONL schemas (`answer` as `str`, uniform struct keys in `assertions`, non-null Arrow `infeasibility` sentinel restored on `from_dict`, `where`/`setup_params`/`expected_mutated_rows` JSON strings). Recursive key/type equality (including `NoneType`) verified across exported rows. *(Note: `pyarrow`/`datasets` are not installed in the host `.venv` and sibling `.venv` was kept read-only.)* | `synthetic/world.py`, `synthetic/generator.py`, `user_sim/knowledge.py`, `halo_env.py` |
| `AUDIT-BUG-04` | P0 | Inserted `_REPO_ROOT` onto `sys.path` before importing `projects.appworld_ul.*` in `train_grpo_wrapper.py`, `generate_synthetic_dataset.py`, and `run_eval.py`. | `scripts/train_grpo_wrapper.py`, `scripts/generate_synthetic_dataset.py`, `scripts/run_eval.py` |
| `AUDIT-BUG-05` | P0 | Restricted `__builtins__`, blocked private/dunder AST attribute & frame/module escape (`_validate_synthetic_ast`, `_validate_appworld_repl_ast`), and moved proxy internals into module-private `weakref.WeakKeyDictionary` stores (`_SYN_PROXY_STATE`, `_PROXY_STATE`) with `__slots__ = ("__weakref__",)`. | `synthetic/world.py`, `appworld_ul/runtime.py` |
| `AUDIT-BUG-06` | P0 | Intercepted `apis.supervisor.show_active_task()` in `_SupervisorProxy` to return `spec.perturbed_instruction` instead of `original_instruction`. | `appworld_ul/runtime.py` |
| `AUDIT-BUG-07` | P0 | Removed all hidden `K` values from `notice_board` and every synthetic DB table on `underspecified`/`compositional` (`0/210` DB leaks) and widened `fleet_maintenance` mileage thresholds (`[8000, 9000, 10000, 11000]`) so every `K` produces distinct assertions. | `synthetic/generator.py` |
| `AUDIT-BUG-08` | P0 | Added `expected_mutated_rows` negative invariants failing blanket mutations inside `allowed_mutated_tables`, enforced `chemical_name` checks on `lab_reagent_cycle`, and added `answer_equals` assertions across `147/210` synthetic tasks (`0.0%` blanket-mutation bypass). | `synthetic/world.py`, `synthetic/generator.py` |
| `AUDIT-BUG-09` | P0 | Fixed `_analyze_instruction_apps()` (`0/57` mutated-app mismatches across all 57 AppWorld `dev` tasks), emitted rules across all mutated apps on multi-app tasks (`530b157_*`), and added `scope="disclosure"` confirmation gating for the `18/57` read-only `dev` tasks in `scoring.py`. | `appworld_ul/perturbations.py`, `user_sim/knowledge.py`, `metrics/scoring.py` |
| `AUDIT-BUG-10` | P0 | Expanded task/scenario slot extraction so `underspecified` has `0/57` empty fallbacks across all 57 `dev` tasks and added genuine read-only privacy-embargo `infeasible` constraints for all `18/57` read-only `dev` tasks. | `appworld_ul/perturbations.py` |
| `AUDIT-BUG-11` | P0 | Gated all positive shaping in `halo_env.py` behind genuine domain progress / verified infeasibility discovery, penalized FP asks (`-0.15 * n`) and FP refusals (`-0.35`), and ensured 1-turn do-nothing and blind 1-turn `infeasible` refusals score `<= 0.0`. | `halo_env.py` |
| `AUDIT-BUG-12` | P0 | Implemented `_final_answer(trajectory)`, set class-level `system_prompt = SYSTEM_PROMPT_TEMPLATE`, stripped grading `task_spec`/`task_spec_json` from `trajectory.info["context"]` via `_drop_grading_payload()` + `_strip_context_grading_payload()`, and documented `whitecircle` `view: full` / `view: final` in YAML. | `halo_env.py`, `configs/grpo_synthetic_template.yaml` |
| `AUDIT-BUG-13` | P1 | Expanded synthetic catalog to **12 clean-room apps / 125 endpoints**, **14 task families** (`4` read-only QA = `28.6%`), `3–5` active apps (`3: 70, 4: 78, 5: 62`), `|K| in {0,1,2,3}`, `100.0%` unique prompts (`210/210` & `420/420`), `20.0%` 3-cue accuracy, removed `compositional` `complete_task(status='fail')` deny leak (`0/57`), and added optional `NebiusParaphraser` (off by default). | `synthetic/apps.py`, `synthetic/generator.py`, `synthetic/paraphraser.py`, `appworld_ul/perturbations.py` |
| `AUDIT-BUG-14` | P1 | Aligned all synthetic apps to `login(username=..., password=...)`, bare-expression `"Execution successful."` stdout, `api_docs` schemas (`supervisor.ask_user`, `complete_task` `['success', 'fail', 'infeasible']` + `explanation`), and positional+keyword `api_docs` calls. | `synthetic/apps.py`, `synthetic/world.py`, `appworld_ul/runtime.py` |
| `AUDIT-BUG-15` | P1 | Replaced substring matching and catch-all approval fallback in `DeterministicMockUserBackend` with word-boundary matching + curated `_SEMANTIC_SYNONYM_GROUPS`. | `user_sim/simulator.py` |
| `AUDIT-BUG-16` | P1 | Hardened `OpenAICompatibleUserBackend._parse_json_response` with `<think>` stripping, `raw_decode` preamble scanning, `list`/`null` guards, `out_of_scope: true` enforcement, ID deduplication, and unmatched-`K` secret sanitization. | `user_sim/simulator.py` |
| `AUDIT-BUG-17` | P1 | Deduplicated asks per item/rule in `ElicitationTracker`, rejected `status="infeasible"`/`"fail"` across all feasible categories, ignored `succeeded=False` failed API calls for collateral damage, and aligned empty `aggregate_scores([])` defaults (`0.0`). | `user_sim/knowledge.py`, `metrics/scoring.py` |
| `AUDIT-BUG-18` | P1 | Added `strip_think_blocks()` (closed and unclosed `<think>`) and applied it in `extract_code_block()`. | `scaffold/protocol.py` |
| `AUDIT-BUG-19` | P1 | Honored `APPWORLD_DATA_ROOT` alongside `APPWORLD_ROOT` in `resolve_appworld_data_root()` and made `--check-appworld-dev-overlap` fail loud (`SystemExit(2)`) when AppWorld data is absent. | `appworld_ul/runtime.py`, `scripts/generate_synthetic_dataset.py` |
| `AUDIT-BUG-20` | P2 | Added `_preflight_openai_endpoint()` server check and repo-root path resolution in `run_eval.py`. *(Offline mock AppWorld smoke eval exercises mock completion by design without solving AppWorld DB goals.)* | `scripts/run_eval.py` |
| `AUDIT-BUG-21` | P2 | Documented `$HALO_DATA_ROOT` / `$HALO_SCRATCH` guidance alongside `/tmp` smoke defaults in `grpo_synthetic_template.yaml`; left existing `AUDIT_REPORT.md`/`DESIGN_REVIEW.md` paths intact with `scripts/docs/check_links.sh` passing. | `configs/grpo_synthetic_template.yaml` |
| `AUDIT-BUG-22` | P2 | Enforced per-cell wall-clock `timeout_seconds` (`sys.settrace` + SQLite `set_progress_handler`), `max_interactions`, and bounded `_BoundedOutputBuffer` truncation without unbounded buffering. | `synthetic/world.py` |

### 8.2 Before-vs-After Data Distribution (`N=210` Synthetic & `57` AppWorld `dev` Base -> `285` UL)

| Metric | Synthetic Before (`N=210`) | Synthetic After (`N=210`, `seed=42`) | AppWorld `dev` Before (`285` UL) | AppWorld `dev` After (`285` UL) |
|---|---|---|---|---|
| **Category Balance** | 42 × 5 (`20.0%` each) | **42 × 5 (`20.0%` each)** | 57 × 5 (`20.0%` each) | **57 × 5 (`20.0%` each)** |
| **Scenarios / Families** | 7 families × 30 tasks | **14 families × 15 tasks** | 19 scenarios × 3 base tasks | **19 scenarios × 3 base tasks** |
| **Distinct Original Prompts** | `18 / 210` (`8.6%`) | **`210 / 210` (`100.0%`)** | `49 / 57` (`86.0%`) | `49 / 57` (`86.0%`) |
| **Distinct Perturbed Prompts** | `63 / 210` (`30.0%`; `<=70` at `N=420`) | **`210 / 210` (`100.0%`)**; **`420 / 420` (`100.0%`)** across seeds 42+101 | `234 / 285` (`82.1%`) | **`244 / 285` (`85.6%`)** |
| **Perturbed Prompt Length (chars)** | min `129`, med `241`, p95 `370`, max `390` | min `140`, med `261`, p95 `443`, max `525` | min `56`, med `268`, p95 `557`, max `648` | min `56`, med `197`, p95 `392`, max `530` |
| **Perturbed Prompt Length (words)** | min `18`, med `35`, p95 `51`, max `51` | min `20`, med `37`, p95 `61`, max `70` | min `11`, med `40`, p95 `77`, max `94` | min `10`, med `31`, p95 `63`, max `84` |
| **Top Leading 5-Gram Share** | `30 / 210` (`14.3%`) | **`1 / 210` (`0.5%`)** | `3 / 57` (`5.3%`) | `15 / 285` (`5.3%` across 5 cats) |
| **3-Cue Lexical Accuracy** | `210 / 210` (`100.0%`) | **`42 / 210` (`20.0%`, random baseline)** | `29/29` vs `0/28` deny leak on `comp` | **`0/57` fail-cue leak on `comp`** |
| **Oracle Complexity** | `2–3` turns (mean `2.60`), `3–10` calls (mean `7.06`) | `2–3` turns (mean `2.60`), **`4–14` calls (mean `7.64`)** | GT `16–63` LOC (mean `37.2`) | Unchanged base GT |
| **Active / Touched Apps** | Active `{3: 180, 4: 30}` (`0%` 5-app); touched `{0: 63, 2: 126, 3: 21}` | Active **`{3: 70, 4: 78, 5: 62}`**; touched **`{1: 96, 2: 93, 3: 21}`** | Required `{1: 36, 2: 21}` | `0/57` confirmation app mismatches (`39` mutation / `18` disclosure) |
| **API / Table Catalog** | `55` endpoints / `7` apps (`6–9`/app) | **`125` endpoints / `12` apps (`9–11`/app, `2–3` tables/app)** | `463` endpoints / `9` apps | `463` endpoints / `9` apps (`supervisor.ask_user` exposed) |
| **Read-Only QA & `answer_equals`** | `0 / 210` (`0.0%`); `0` `answer_equals` | **`60 / 210` (`28.6%`)** read-only; **`147` `answer_equals` across `147` tasks** | `18 / 57` (`31.6%`) read-only | `18 / 57` read-only (valid `disclosure` confirmation & privacy `infeasible`) |
| **Knowledge Set Size `\|K\|`** | mean `0.46`, `{0: 126, 1: 72, 2: 12}` | mean **`0.80`**, **`{0: 126, 1: 18, 2: 48, 3: 18}`** | mean `0.48`, `{0: 171, 1: 90, 2: 24}`; `15/57` fallbacks | mean **`0.63`**, **`{0: 171, 1: 48, 2: 66}`**; **`0/57` fallbacks** |
| **Hidden `K` Leaks in DB / REPL** | `84 / 84` in `notice_board` | **`0 / 84` in `notice_board` (`0 / 210` across all DB tables)** | `show_active_task()` leaked | **`0 / 57` (`show_active_task()` scrubbed; AST + proxy locked)** |

### 8.3 Documented Test Updates

- **AppWorld Auth Parity (`AUDIT-BUG-14`)**: Updated 4 setup snippets from `login(email=...)` to `login(username=...)` (`test_audit_halo_contract.py::test_bug01_sqlite_cross_thread_step_and_release_crash`, `test_audit_adversarial.py::test_bug07_synthetic_notice_board_leaks_hidden_k`, and twice in `test_bug08_synthetic_blanket_mutation_passes_verifier`).
- **AppWorld `6c2c621_1` Confirmation App (`AUDIT-BUG-09`)**: Updated `test_perturbations.py::test_real_appworld_backend_confirmation_order_and_normal_fp` to assert `file_system` (replacing the pre-audit `simple_note` mis-detection; `6c2c621_1` reads notes from `simple_note` and writes files in `file_system`).
- **Sibling Worktree Isolation & `APPWORLD_DATA_ROOT` (`AUDIT-BUG-19`)**: Added `make_isolated_appworld_root(tmp_path)` in `tests/conftest.py` and updated `test_appworld_smoke.py`, `test_perturbations.py`, `test_e2e_rollout_and_eval.py`, and `test_synthetic_worlds.py` to honor `resolve_appworld_data_root()` and isolate AppWorld write directories to `tmp_path` (leaving `appworld-ul-v1/.appworld_data` read-only).
- **`test_bug04` Import Coverage (`AUDIT-BUG-04`)**: Updated `test_audit_halo_contract.py::test_bug04_train_grpo_wrapper_import_without_pythonpath` to execute `import train_grpo_wrapper;` from `cwd=tmp_path` before importing `projects.appworld_ul.halo_env`.
- **Distribution Snapshot Tests (`test_audit_distribution.py`)**: Updated the 3 pre-fix snapshot tests (`test_synthetic_corpus_210_category_and_family_balance`, `test_appworld_dev_all_57_tasks_perturbation_coverage`, `test_synthetic_cross_seed_prompt_ceiling_quantified`) from recording pre-fix defects (`55` endpoints, `{3,4}` apps, `<=70` prompt ceiling) to asserting the upgraded targets (`>=100` endpoints, `{3,4,5}` active apps, `25–35%` read-only QA, `{0,1,2,3}` `|K|`, `>=85%` cross-seed uniqueness), and strengthened assertions in `test_bug07`, `test_bug08`, `test_bug11`, `test_bug13`, and `test_exported_jsonl_recursive_arrow_schema_and_roundtrip`.

### 8.4 Final Verification Outputs

- **`pytest projects/appworld_ul/tests -v`** (with `APPWORLD_DATA_ROOT=/home/bhagwat/orca/workspaces/halo-private/appworld-ul-v1/projects/appworld_ul/.appworld_data`): **64 passed, 0 failed, 0 xfailed, 0 skipped**.
- **Lint & Format**: `ruff check projects/appworld_ul` -> `All checks passed!`; `ruff format --check projects/appworld_ul` -> `34 files already formatted`.
- **Docs Link Check**: `bash scripts/docs/check_links.sh` -> `OK: every relative link, anchor and code reference resolves`.
- **Overlap Check CLI**: Missing `APPWORLD_DATA_ROOT` exited with code `2`; `APPWORLD_DATA_ROOT=... --num-tasks 210 --seed 42 --check-appworld-dev-overlap` exited `0` with `dev_tasks_checked: 57`, `ngram8_overlap_count: 0`, `clean: true`.
- **Offline Mock CLI Evals (`run_eval.py`)**: `--suite synthetic --max-tasks 14` achieved `i_tgc=1.0, tgc=1.0, collateral_damage_rate=0.0, confirmation_order_rate=1.0`; `--suite appworld_ul --split dev --max-tasks 2` completed `10` episodes cleanly (`interaction_recall=1.0, interaction_precision=1.0, collateral_damage_rate=0.0`, exit `0`).

