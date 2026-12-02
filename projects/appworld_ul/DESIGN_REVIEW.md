# AppWorld-UL v1 Foundation — Design Review

## 1. Repository Layout & Halo 1.3.0 Compliance

All project code is isolated under `projects/appworld_ul/` with only `.gitignore` updated at the repository root. Core Halo files (`halo/`, `pyproject.toml`, `uv.lock`) and competition manifests (`competition/submission.yaml`, `competition/SUBMISSION.md`) are untouched.

- **Git branch ancestry**: `bhagwatgarg/appworld-ul-v1` was fast-forwarded from `aece45c1` onto `work` (`a7d02b5d`, tracking `whitecircle/halo` `competition`), so every commit descends from `competition`.
- **Submission hygiene**:
  - No tracked file > 10 MB; total non-ignored project files are well below 100 MB.
  - Zero new symlinks (`.agents/skills` and `.claude/skills` remain the only tracked symlinks).
  - Zero submodules or nested `.git` directories.
  - `projects/appworld_ul/.venv/`, `.appworld_data/`, `experiments/`, `outputs/`, and `**/*.bundle` are gitignored.
  - Zero unpacked `.bundle` files, AppWorld solutions, or AppWorld canary strings are tracked.

```text
projects/appworld_ul/
├── __init__.py
├── DESIGN_REVIEW.md
├── requirements-appworld.txt          # Pinned upstream AppWorld + bug-fix dependency constraints
├── setup_appworld.sh                  # Reproducible isolated venv + LFS bundle hydration + data download
├── halo_env.py                        # Halo EnvironmentBase adapter + host-testable step driver
├── configs/
│   └── grpo_synthetic_template.yaml   # Verified Halo 1.3.0 Environmental GRPO config template
├── scaffold/                          # Shared Code Agent REPL interface & OpenAI/vLLM policy runner
│   ├── protocol.py
│   ├── repl.py
│   └── runner.py
├── user_sim/                          # Knowledge-bounded user simulator (mock & OpenAI/vLLM backends)
│   ├── knowledge.py
│   └── simulator.py
├── metrics/                           # AppWorld-UL metrics (TGC, SGC, I-TGC, I-SGC, recall/precision, FP, collateral)
│   └── scoring.py
├── appworld_ul/                       # Strictly held-out AppWorld runtime wrapper & 5-category perturbator
│   ├── runtime.py
│   └── perturbations.py
├── synthetic/                         # Clean-room IP-safe 7-app SQLite worlds & offline task generator
│   ├── apps.py
│   ├── world.py
│   └── generator.py
├── eval/                              # Unified multi-turn suite evaluator writing JSON/JSONL reports
│   └── evaluator.py
├── scripts/                           # Offline dataset export, eval runner, and Halo GRPO training wrapper
│   ├── generate_synthetic_dataset.py
│   ├── run_eval.py
│   └── train_grpo_wrapper.py
└── tests/                             # 5 pytest modules (24 tests, 0 skipped)
```

---

## 2. AppWorld Setup, Bug Pins & Reproducibility in Halo 1.3.0

### Pinned Dependency Rationale

Exact pins are recorded in `projects/appworld_ul/requirements-appworld.txt`:

- **`appworld==0.2.0.dev0` at immutable commit `42b5bcf3cd334fee33f0c37c02070a9f5807add5`**: PyPI's latest release (`appworld==0.1.3.post1`) pins `pydantic>=1.9.0,<2.0.0` and `sqlmodel>=0.0.8,<0.0.11`, which conflicts with Halo 1.3.0's Pydantic v2 stack (`pydantic==2.12.3`). Upstream `0.2.0.dev0` uses Pydantic v2 + `sqlmodel>=0.0.19`.
- **`sqlmodel==0.0.44` (`>=0.0.19,<0.0.45`)**: avoids `StonyBrookNLP/appworld#229`, where `sqlmodel>=0.0.45` rejects naive `FakeDatetime` instances injected by `freezegun`.
- **`pydantic==2.12.3` (`<2.14`)**: avoids `StonyBrookNLP/appworld#236` (`pydantic#14055`), where `pydantic>=2.14` fails schema generation inside `freezegun.freeze_time`, and matches Halo 1.3.0's `uv.lock`.
- **`fastapi==0.136.3`**: matches Halo 1.3.0's `uv.lock` and preserves `**extra` on `fastapi.Path()` (`appworld/apps/__init__.py:359` passes `embed=True` to `Path()`, which `fastapi>=0.165` rejects with `TypeError`).
- **`freezegun==1.5.1`**: pinned per AppWorld's constraint.

### Git LFS Bundle Hydration (`setup_appworld.sh`)

`uv pip install git+...` does not invoke `git-lfs`, leaving `appworld/.source/apps.bundle` and `tests.bundle` as 3-line pointer files. `setup_appworld.sh` fetches both objects from `media.githubusercontent.com` at commit `42b5bcf3cd334fee33f0c37c02070a9f5807add5`, verifies their SHA-256 digests (`88d21fc5...` and `7b93343d...`), runs `appworld install`, and downloads benchmark data into a gitignored directory.

> Note: `appworld verify tests` invokes a subprocess looking for `python` on `PATH`; prepend `$APPWORLD_VENV/bin` to `PATH` on Ubuntu systems that ship `python3` without a `python` binary.

### Running Inside Stock Halo 1.3.0 Containers / `whitehalo`

- **Training (zero extra installs)**: `AppWorldULSyntheticEnvironment` (`halo_env.py`) and `synthetic/` use only Python standard-library `sqlite3` plus Halo's built-in stack. Launching `torchrun --nproc_per_node=N projects/appworld_ul/scripts/train_grpo_wrapper.py <config.yaml>` inside the stock Halo 1.3.0 image (via `whitehalo shell --scratch ...`) registers `appworld_ul_synthetic` and runs `scripts.training.grpo.environmental.main` without touching `pyproject.toml` or `uv.lock`.
- **Held-out AppWorld-UL evaluation**: `run_eval.py` runs completely offline against local OpenAI-compatible/vLLM endpoints (`--policy-base-url`, `--user-sim-base-url`, `api_key="EMPTY"`). In a clean Halo 1.3.0 rerun sandbox without the local `.venv`, `setup_appworld.sh` provisions an isolated venv and data root under `$TMPDIR` or `HALO_SCRATCH` outside the repo tree.

---

## 3. Shared Code Agent Scaffold & AppWorld-UL Engine

- **Identical REPL interface**: Both `SyntheticCodeWorld` (`synthetic/world.py`) and `AppWorldCodeBackend` (`appworld_ul/runtime.py`) implement `CodeWorldBackend` and expose the exact same Python REPL surface (`apis.api_docs.show_app_descriptions()`, `show_api_descriptions()`, `show_api_doc()`, `apis.<app>.<fn>(...)`, `apis.supervisor.show_profile()`, `show_account_passwords()`, `ask_user(question)`, `complete_task(answer=..., status=..., explanation=...)`), system prompt (`build_system_prompt`), fenced code parser (`extract_code_block`), and observation formatting (`format_execution_observation`).
- **Ordered execution trace**: `EpisodeTrace` assigns a single monotonic sequence number `seq` across all `ApiCallRecord`, `AskUserEvent`, and `CompletionRecord` entries so confirmation-before-mutation ordering is exact (`ask_user.seq < mutating_call.seq`).
- **Strictly held-out AppWorld-UL (`appworld_ul/`)**:
  - `HELD_OUT_SPLITS = {"dev", "test_normal", "test_challenge"}`; `"train"` and any task ID belonging to AppWorld's `train` split raise `ValueError`.
  - Five categories: `underspecified` (1-2 disambiguating slots moved into `K` while original DB assertions remain intact), `confirmation` (explicit confirmation policy + `ConfirmationRule` before mutating calls), `infeasible` (impossible constraints + zero app DB mutations verified via initial vs. final `output_db_home_path_on_disk` snapshot excluding `supervisor.jsonl` / `supervisor` keys in `model_hashes.json`), `compositional` (multi-perturbation feasible and denied-infeasible combinations), and `normal` (unperturbed controls).
  - Knowledge-bounded simulated user (`DeterministicMockUserBackend` and `OpenAICompatibleUserBackend`) reveals only matched items in `K` and flags out-of-scope queries cleanly without leakage.
  - Paper-faithful scoring (`metrics/scoring.py`): `TGC`, `SGC`, `I-TGC`, `I-SGC`, `interaction_recall`, `interaction_precision`, `normal_false_positive_ask_rate`, `normal_false_positive_refusal_rate`, `collateral_damage_rate`, `infeasible_collateral_damage_rate`, and `confirmation_order_rate`.

---

## 4. Clean-Room IP-Safe Synthetic Generator

- Purpose-built and specific to this AppWorld-UL Code Agent workflow across 7 non-AppWorld SQLite applications (`notice_board`, `clinic_desk`, `fleet_ops`, `library_hub`, `grant_portal`, `lab_inventory`, `campus_housing`) with zero overlap against AppWorld's 9 reserved app names (`APPWORLD_RESERVED_APPS`).
- Each app provides session authentication (`login`/`logout`), paginated `list_*` endpoints (`page_index`, `page_limit`), and stateful mutating operations backed by in-memory SQLite tables with full-table DB diffing and declarative `DBAssertion` verifiers.
- Seven multi-app task families cover all 5 interaction categories and vary active distractor apps (3-5 per world), entities, thresholds, and pagination pages deterministically by seed.
- `export_halo_grpo_jsonl` strips `oracle_code_turns` from exported training rows (`prompt`, `answer`, `task_spec`, `category`, `scenario_id`).

---

## 5. Verification Results Observed

- **AppWorld upstream verification (`appworld==0.2.0.dev0 @ 42b5bcf3cd`)**:
  - `Testing apps`: `1652 passed in 77.39s`
  - `test_appworld.py`: `110 passed, 2 skipped in 92.95s`
  - `test_background_server.py` (with `.venv/bin` on `PATH`): `21 passed in 20.51s`
  - `appworld verify tasks --include-only-first-n-tasks 3`: `Passed 3/3 tasks`
- **Project pytest suite** (`projects/appworld_ul/.venv/bin/pytest projects/appworld_ul/tests -v`):
  - `24 passed, 5002 warnings in 220.11s (0:03:40)` (0 failures, 0 skipped; covers pinned dep regression tests for `#229` & `#236`, real AppWorld dev load/execute/evaluate/DB diff, all 5 perturbation categories & metrics, 35 synthetic oracle pass + sabotaged fail checks, 0-overlap vs all 57 AppWorld `dev` tasks, local HTTP OpenAI-compatible policy/user-sim tests, Halo environment contract tests, and submission hygiene).
- **Lint, format & docs checks**:
  - `projects/appworld_ul/.venv/bin/ruff check projects/appworld_ul`: `All checks passed!`
  - `projects/appworld_ul/.venv/bin/ruff format --check projects/appworld_ul`: `30 files already formatted`
  - `bash scripts/docs/check_links.sh`: `OK: every relative link, anchor and code reference resolves`
- **Smoke CLI evaluation runs** (mock backends, output under `/tmp/appworld_ul_smoke_eval`):
  - `--suite synthetic --max-tasks 10`: `num_episodes=10`, `tgc=1.0`, `i_tgc=1.0`, `interaction_recall=1.0`, `interaction_precision=1.0`, `collateral_damage_rate=0.0` across all 5 categories.
  - `--suite appworld_ul --split dev --max-tasks 1`: `num_episodes=5` (all 5 categories on `50e1ac9_1`), `interaction_recall=1.0`, `interaction_precision=1.0`, `normal_false_positive_ask_rate=0.0`, `collateral_damage_rate=0.0`, `infeasible` `i_tgc=1.0`, `compositional` (denied) `i_tgc=1.0`.

---

## 6. Open Decisions Before Any Paid API Call, GPU Run, or Submission

1. **Competition track & base model (`ft-<model>`)**: Select the exact track (`ft-hf`, `ft-gpt-oss`, `ft-gemma`, `ft-mistral`, `ft-inkling`, `ft-meta`, or `ft-nemotron`) and HuggingFace model ID (`extra.model` in `competition/submission.yaml`), plus whether to include an SFT warmup stage on verified synthetic oracle trajectories before Environmental GRPO.
2. **Competition setup & acknowledgment**: Run `competition/setup.sh` in the participant terminal, record `base_commit` in `competition/submission.yaml`, and fill the participant acknowledgment in `competition/SUBMISSION.md`.
3. **GPU topology & rollout server configuration**: Choose training GPU type (`H100`, `H200`, `B200`, `B300`, or `RTX 6000 PRO`), LoRA vs full fine-tuning, and trainer/vLLM GPU split for `configs/grpo_synthetic_template.yaml`.
4. **Local user-simulator model for held-out eval**: Decide which open-weight model served via local vLLM/SGLang backs `OpenAICompatibleUserBackend` during final `appworld_ul` evaluation (`eval_command` in `competition/submission.yaml`), keeping zero external paid API keys.
5. **Judge rerun sandbox provisioning for `eval_command`**: Since Halo competition reruns do not install `pyproject.toml` changes, confirm whether `finetune.eval_command` should invoke `bash projects/appworld_ul/setup_appworld.sh` (pointing `APPWORLD_VENV` and `APPWORLD_DATA_ROOT` to `$TMPDIR`) before executing `run_eval.py`.
6. **Public artifact targets**: Confirm HuggingFace dataset/model repository IDs and public writeup URL (HuggingFace Space or Lovable) ahead of the Dec 10 cutoff.
