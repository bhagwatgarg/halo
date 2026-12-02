"""Halo 1.3.0 Environmental GRPO contract, concurrency, schema, and White Circle audit tests."""

import ast
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import yaml

from projects.appworld_ul.appworld_ul.runtime import resolve_appworld_data_root
from projects.appworld_ul.halo_env import AppWorldULStepDriver, AppWorldULSyntheticEnvironment
from projects.appworld_ul.synthetic.generator import (
    build_synthetic_world,
    export_halo_grpo_jsonl,
    generate_synthetic_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = REPO_ROOT / "projects" / "appworld_ul"


def _collect_halo_dataclass_fields() -> set[str]:
    cfg_files = (
        REPO_ROOT / "halo/configs/grpo_environmental.py",
        REPO_ROOT / "halo/configs/grpo.py",
        REPO_ROOT / "halo/configs/rollout_arguments.py",
        REPO_ROOT / "halo/configs/script_arguments.py",
        REPO_ROOT / "halo/configs/parallelism_arguments.py",
    )
    fields_found: set[str] = set()
    for path in cfg_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        fields_found.add(item.target.id)
    return fields_found


def _find_halo_env_classdef() -> ast.ClassDef:
    tree = ast.parse((PROJECT_ROOT / "halo_env.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "HALO_AVAILABLE":
            for stmt in node.body:
                if isinstance(stmt, ast.ClassDef) and stmt.name == "AppWorldULSyntheticEnvironment":
                    return stmt
    raise AssertionError("Could not locate `if HALO_AVAILABLE:` AppWorldULSyntheticEnvironment definition.")


def test_grpo_yaml_keys_exist_in_halo_or_trl_configs() -> None:
    """Verify grpo_synthetic_template.yaml keys align with Halo config dataclasses and TRL GRPO/Model keys."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/grpo_synthetic_template.yaml").read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)

    halo_fields = _collect_halo_dataclass_fields()
    assert "num_rollout_workers" not in cfg  # retired key in halo/configs/parser.py
    assert cfg["environment_type"] == "appworld_ul_synthetic"
    assert cfg["rewards"] == [{"source": "environment"}]
    assert (cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]) % cfg["num_generations"] == 0
    assert cfg["per_device_eval_batch_size"] % cfg["num_generations"] == 0

    example_keys: set[str] = set()
    for p in (REPO_ROOT / "examples").rglob("*.yaml"):
        loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            example_keys.update(loaded.keys())

    known_keys = halo_fields | example_keys
    unknown = sorted(set(cfg.keys()) - known_keys)
    assert not unknown, f"Unknown keys in grpo_synthetic_template.yaml: {unknown}"


def test_halo_env_class_ast_conforms_to_environment_base_hooks() -> None:
    """Verify Halo-side AppWorldULSyntheticEnvironment defines required EnvironmentBase hooks."""
    cls_def = _find_halo_env_classdef()
    method_names = {n.name for n in cls_def.body if isinstance(n, ast.FunctionDef)}
    assign_names = {
        t.id for n in cls_def.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)
    }
    for required_method in ("_reset_single", "_step_single", "_grade_episode", "_release_episode", "rollout_metrics"):
        assert required_method in method_names
    assert "_compute_reward" not in method_names
    for required_attr in ("LENGTH_CUTOFF_NUDGE", "EMPTY_TURN_NUDGE", "SHAPING_COMPONENTS"):
        assert required_attr in assign_names


@pytest.mark.xfail(
    strict=True,
    reason=(
        "AUDIT-BUG-01: sqlite3.connect(':memory:') without check_same_thread=False crashes with "
        "ProgrammingError under Halo EpisodeDispatcher cross-thread execution"
    ),
)
def test_bug01_sqlite_cross_thread_step_and_release_crash() -> None:
    """World opened in executor thread must step and release cleanly on another thread."""
    tasks = generate_synthetic_dataset(num_tasks=5, seed=42, split="train")
    driver = AppWorldULStepDriver(max_turns=8)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        ep_id, _world, _spec, _sys = pool.submit(
            driver.open_episode, {"task_spec": tasks[0].to_dict(include_oracle=False)}
        ).result()
    try:
        _obs, _done, _rew, info = driver.step_world(
            ep_id,
            "```python\n"
            "prof = apis.supervisor.show_profile()\n"
            "creds = {c['account_name']: c for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.notice_board.login(email=prof['email'], password=creds['notice_board']['password'])['access_token']\n"
            "print(apis.notice_board.list_notices(access_token=tok))\n"
            "```",
        )
        assert "execution_error" not in info, f"Cross-thread SQLite error: {info.get('execution_error')}"
    finally:
        driver.release(ep_id)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "AUDIT-BUG-02: contextlib.redirect_stdout mutates process-global sys.stdout without synchronization, "
        "causing cross-episode stdout bleed and sys.stdout corruption under concurrent threads"
    ),
)
def test_bug02_concurrent_redirect_stdout_bleed_and_corruption() -> None:
    """Concurrent SyntheticCodeWorld.execute() calls must isolate stdout/stderr and preserve sys.stdout."""
    tasks = generate_synthetic_dataset(num_tasks=5, seed=42, split="train")
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    b1 = threading.Barrier(2, timeout=2.0)
    b2 = threading.Barrier(2, timeout=2.0)
    outputs: dict[str, str] = {}
    errors: list[BaseException] = []

    def run_world(label: str, task_idx: int, marker: str) -> None:
        world = build_synthetic_world(tasks[task_idx])
        world._ns["_b1"] = b1
        world._ns["_b2"] = b2
        try:
            res = world.execute(f"_b1.wait()\nprint({marker!r})\n_b2.wait()\n")
            outputs[label] = res.stdout
        except BaseException as exc:  # pragma: no cover - diagnostic capture
            errors.append(exc)
        finally:
            world.close()

    t_a = threading.Thread(target=run_world, args=("A", 0, "FROM_EPISODE_A"))
    t_b = threading.Thread(target=run_world, args=("B", 1, "FROM_EPISODE_B"))
    try:
        t_a.start()
        t_b.start()
        t_a.join(timeout=5.0)
        t_b.join(timeout=5.0)
        after_stdout = sys.stdout
        after_stderr = sys.stderr
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr

    assert not errors
    assert after_stdout is orig_stdout
    assert after_stderr is orig_stderr
    assert "FROM_EPISODE_A" in outputs.get("A", "")
    assert "FROM_EPISODE_B" not in outputs.get("A", "")
    assert "FROM_EPISODE_B" in outputs.get("B", "")
    assert "FROM_EPISODE_A" not in outputs.get("B", "")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "AUDIT-BUG-03: export_halo_grpo_jsonl writes mixed int/str answer column and heterogeneous "
        "assertions[].expected / assertions[].where schemas that break PyArrow JSON loading"
    ),
)
def test_bug03_exported_jsonl_heterogeneous_arrow_schema(tmp_path: Path) -> None:
    """Exported GRPO JSONL must have Arrow-compatible homogeneous column and nested struct schemas."""
    tasks = generate_synthetic_dataset(num_tasks=35, seed=42, split="train")
    out_file = export_halo_grpo_jsonl(tasks, tmp_path / "train.jsonl")
    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]

    answer_types = {type(r["answer"]).__name__ for r in rows}
    expected_types = {type(a["expected"]).__name__ for r in rows for a in r["task_spec"]["assertions"]}
    where_schemas = {tuple(sorted((a["where"] or {}).keys())) for r in rows for a in r["task_spec"]["assertions"]}

    assert len(answer_types) == 1, f"Heterogeneous row['answer'] types: {sorted(answer_types)}"
    assert len(expected_types) == 1, f"Heterogeneous assertions[].expected types: {sorted(expected_types)}"
    assert len(where_schemas) == 1, f"Heterogeneous assertions[].where schemas: {len(where_schemas)} variants"


@pytest.mark.xfail(
    strict=True,
    reason="AUDIT-BUG-04: scripts/train_grpo_wrapper.py fails with ModuleNotFoundError: No module named 'projects' when invoked without PYTHONPATH=.",
)
def test_bug04_train_grpo_wrapper_import_without_pythonpath() -> None:
    """Running train_grpo_wrapper.py directly as a script must resolve projects.appworld_ul without PYTHONPATH=."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    script_dir = str(PROJECT_ROOT / "scripts")
    code = (
        "import sys; "
        f"sys.path = [{script_dir!r}] + [p for p in sys.path if p not in ('', {str(REPO_ROOT)!r})]; "
        "import projects.appworld_ul.halo_env"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.xfail(
    strict=True,
    reason=(
        "AUDIT-BUG-11: Do-nothing agent calling complete_task immediately scores +0.85 on normal (+1.85 on infeasible) "
        "and false-positive ask_user on normal tasks suffers 0.0 shaping penalty"
    ),
)
def test_bug11_do_nothing_agent_earns_high_shaping_reward() -> None:
    """Do-nothing completion on feasible normal task must not collect +0.85 shaping reward, and FP asks must be penalized."""
    tasks = generate_synthetic_dataset(num_tasks=10, seed=42, split="train")
    normal_task = next(t for t in tasks if t.perturbed_spec.category == "normal")

    env = AppWorldULSyntheticEnvironment(max_turns=8)
    ids1, _ = env.reset(
        [normal_task.perturbed_spec.perturbed_instruction], [{"task_spec": normal_task.to_dict(include_oracle=False)}]
    )
    step1 = env.step(ids1, ["```python\napis.supervisor.complete_task(status='success')\n```"], [{}])[0]
    do_nothing_reward = step1.trajectory.total_reward
    env.cleanup(ids1)

    ids2, _ = env.reset(
        [normal_task.perturbed_spec.perturbed_instruction], [{"task_spec": normal_task.to_dict(include_oracle=False)}]
    )
    step2 = env.step(
        ids2,
        [
            "```python\n"
            "for _ in range(3):\n"
            "    apis.supervisor.ask_user('Unnecessary question?')\n"
            "apis.supervisor.complete_task(status='success')\n"
            "```"
        ],
        [{}],
    )[0]
    metrics2 = env.rollout_metrics(step2.trajectory)
    env.cleanup(ids2)

    assert do_nothing_reward <= 0.15, f"Do-nothing agent earned {do_nothing_reward:.2f} total reward on failed task"
    assert metrics2["reward/elicitation"] < 0.0, f"3 FP asks received {metrics2['reward/elicitation']:.2f} shaping"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "AUDIT-BUG-12: AppWorldULSyntheticEnvironment lacks _final_answer (breaking WhiteCircleTerm default view=final), "
        "leaves system_prompt=None (undercounting prompt overhead), and leaks task_spec in trajectory.info['context']"
    ),
)
def test_bug12_whitecircle_missing_final_answer_and_context_leak() -> None:
    """Halo environment adapter must override _final_answer, declare system_prompt, and drop task_spec at grade."""
    cls_def = _find_halo_env_classdef()
    methods = {n.name for n in cls_def.body if isinstance(n, ast.FunctionDef)}
    assigns = {t.id for n in cls_def.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    halo_src = (PROJECT_ROOT / "halo_env.py").read_text(encoding="utf-8")
    assert "_final_answer" in methods
    assert "system_prompt" in assigns
    assert "task_spec" in halo_src and '.pop("task_spec"' in halo_src


@pytest.mark.xfail(
    strict=True,
    reason=(
        "AUDIT-BUG-19: resolve_appworld_data_root() ignores APPWORLD_DATA_ROOT, and "
        "generate_synthetic_dataset.py --check-appworld-dev-overlap silently passes when data is missing"
    ),
)
def test_bug19_env_var_and_silent_overlap_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """resolve_appworld_data_root must honor APPWORLD_DATA_ROOT and overlap check must fail loud if data is absent."""
    monkeypatch.delenv("APPWORLD_ROOT", raising=False)
    monkeypatch.setenv("APPWORLD_DATA_ROOT", str(tmp_path))
    assert resolve_appworld_data_root() == tmp_path.resolve()

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "projects.appworld_ul.scripts.generate_synthetic_dataset",
            "--num-tasks",
            "7",
            "--output",
            str(tmp_path / "syn.jsonl"),
            "--check-appworld-dev-overlap",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, (
        "generate_synthetic_dataset --check-appworld-dev-overlap silently passed with 0 dev tasks"
    )
