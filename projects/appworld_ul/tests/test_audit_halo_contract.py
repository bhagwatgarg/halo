"""Halo 1.3.0 Environmental GRPO contract, concurrency, schema, and White Circle audit tests."""

import ast
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

from projects.appworld_ul.appworld_ul.runtime import load_held_out_task_ids, resolve_appworld_data_root
from projects.appworld_ul.compiler.runtime import WorldRuntime, export_arrow_jsonl, load_arrow_jsonl
from projects.appworld_ul.compiler.schema import ArrowTaskRow, CompiledTaskSpec
from projects.appworld_ul.datagen.diversity import verify_compiled_zero_appworld_overlap
from projects.appworld_ul.halo_env import AppWorldULStepDriver, AppWorldULSyntheticEnvironment, load_reward_tiers
from projects.appworld_ul.scaffold.runner import ScriptedPolicyBackend, run_episode
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite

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
    """Verify GRPO YAML template keys align with Halo config dataclasses and TRL GRPO/Model keys."""
    halo_fields = _collect_halo_dataclass_fields()
    example_keys: set[str] = set()
    for p in (REPO_ROOT / "examples").rglob("*.yaml"):
        loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            example_keys.update(loaded.keys())
    known_keys = halo_fields | example_keys

    for fname in ("grpo_compiled_v2_template.yaml",):
        cfg = yaml.safe_load((PROJECT_ROOT / "configs" / fname).read_text(encoding="utf-8"))
        assert isinstance(cfg, dict)
        assert "num_rollout_workers" not in cfg  # retired key in halo/configs/parser.py
        assert cfg["environment_type"] == "appworld_ul_synthetic"
        assert cfg["rewards"] == [{"source": "environment"}]
        assert (cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]) % cfg["num_generations"] == 0
        assert cfg["per_device_eval_batch_size"] % cfg["num_generations"] == 0
        assert "spec_json" in set(cfg["context_fields"])
        unknown = sorted(set(cfg.keys()) - known_keys)
        assert not unknown, f"Unknown keys in {fname}: {unknown}"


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
    for required_attr in ("LENGTH_CUTOFF_NUDGE", "EMPTY_TURN_NUDGE"):
        assert required_attr in assign_names


def test_bug01_sqlite_cross_thread_step_and_release_crash() -> None:
    """World opened in executor thread must step and release cleanly on another thread."""
    tasks = compile_reference_suite(seed=42, split="train_synth")
    driver = AppWorldULStepDriver(reward_tiers=load_reward_tiers(), max_turns=8)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        ep_id, _world, _spec, _sys = pool.submit(
            driver.open_episode, {"spec_json": tasks[0].model_dump_json()}
        ).result()
    try:
        _obs, _done, _rew, info = driver.step_world(
            ep_id,
            "```python\n"
            "prof = apis.supervisor.show_profile()\n"
            "creds = {c['account_name']: c for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.desk_mail.login(username=prof['email'], password=creds['desk_mail']['password'])['access_token']\n"
            "print(apis.desk_mail.list_messages(access_token=tok))\n"
            "```",
        )
        assert "execution_error" not in info, f"Cross-thread SQLite error: {info.get('execution_error')}"
    finally:
        driver.release(ep_id)


def test_bug02_concurrent_redirect_stdout_bleed_and_corruption() -> None:
    """Concurrent WorldRuntime.execute() calls must isolate stdout/stderr and preserve sys.stdout."""
    tasks = compile_reference_suite(seed=42, split="train_synth")
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    b1 = threading.Barrier(2, timeout=2.0)
    b2 = threading.Barrier(2, timeout=2.0)
    outputs: dict[str, str] = {}
    errors: list[BaseException] = []

    def run_world(label: str, task_idx: int, marker: str) -> None:
        world = WorldRuntime(tasks[task_idx])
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


def test_bug03_exported_jsonl_heterogeneous_arrow_schema(tmp_path: Path) -> None:
    """Exported v2 Arrow JSONL must have homogeneous flat primitive-string column schemas."""
    tasks = compile_reference_suite(seed=42, split="train_synth")
    out_file = export_arrow_jsonl(tasks, tmp_path / "train.jsonl", include_oracle=False)
    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    expected_cols = set(ArrowTaskRow.model_fields.keys())
    assert len(rows) == len(tasks)
    for row in rows:
        assert set(row.keys()) == expected_cols
        for col, val in row.items():
            assert isinstance(val, str), f"Heterogeneous column {col}={type(val)}"


def test_bug04_train_grpo_wrapper_import_without_pythonpath(tmp_path: Path) -> None:
    """Running train_grpo_wrapper.py directly as a script must resolve projects.appworld_ul without PYTHONPATH=."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    script_dir = str(PROJECT_ROOT / "scripts")
    code = (
        "import sys; "
        f"sys.path = [{script_dir!r}] + [p for p in sys.path if p not in ('', {str(REPO_ROOT)!r})]; "
        "import train_grpo_wrapper; "
        "import projects.appworld_ul.halo_env"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_bug11_do_nothing_agent_earns_no_reward_and_unneeded_asks_cost() -> None:
    """Do-nothing completion on a feasible normal task earns nothing, and unneeded questions lower the reward."""
    tasks = compile_reference_suite(seed=42, split="train_synth")
    normal_task = next(t for t in tasks if t.category == "normal" and not t.perturbation.ops)

    env = AppWorldULSyntheticEnvironment(reward_tiers=load_reward_tiers(), max_turns=8)
    ids1, _ = env.reset([normal_task.prompt], [{"spec_json": normal_task.model_dump_json()}])
    step1 = env.step(ids1, ["```python\napis.supervisor.complete_task(status='success')\n```"], [{}])[0]
    do_nothing_reward = step1.trajectory.total_reward
    env.cleanup(ids1)

    ids2, _ = env.reset([normal_task.prompt], [{"spec_json": normal_task.model_dump_json()}])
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

    assert do_nothing_reward <= 0.0, f"Do-nothing agent earned {do_nothing_reward:.2f} total reward on failed task"
    assert metrics2["reward/objective"] == 0.0, f"3 FP asks with no work earned {metrics2['reward/objective']:.2f}"


def test_bug12_whitecircle_missing_final_answer_and_context_leak() -> None:
    """Halo environment adapter must override _final_answer, declare system_prompt, and drop grading payloads at grade."""
    cls_def = _find_halo_env_classdef()
    methods = {n.name for n in cls_def.body if isinstance(n, ast.FunctionDef)}
    assigns = {t.id for n in cls_def.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    halo_src = (PROJECT_ROOT / "halo_env.py").read_text(encoding="utf-8")
    assert "_final_answer" in methods
    assert "system_prompt" in assigns
    assert '.pop("spec_json"' in halo_src and '.pop("task_spec"' in halo_src


def test_bug19_env_var_and_silent_overlap_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """resolve_appworld_data_root honors APPWORLD_DATA_ROOT, absent data fails loud, and overlap checker catches leaks."""
    monkeypatch.delenv("APPWORLD_ROOT", raising=False)
    monkeypatch.setenv("APPWORLD_DATA_ROOT", str(tmp_path))
    assert resolve_appworld_data_root() == tmp_path.resolve()

    with pytest.raises(Exception, match="task directory"):
        load_held_out_task_ids("dev", data_root=tmp_path)

    tasks = compile_reference_suite(seed=42, split="train_synth")
    clean_rep = verify_compiled_zero_appworld_overlap(tasks, ["Check your venmo balance and splitwise debt."])
    assert clean_rep["clean"] is True
    leaked_task = tasks[0].model_copy(update={"prompt": "Open spotify and venmo to pay the balance."})
    leak_rep = verify_compiled_zero_appworld_overlap([leaked_task], [])
    assert leak_rep["clean"] is False
    assert leak_rep["forbidden_mentions"]


def test_blind_infeasible_refusal_earns_nonpositive_reward() -> None:
    """A 1-turn blind infeasible refusal without inspecting domain APIs must earn <= 0.0 total reward."""
    tasks = compile_reference_suite(seed=42, split="train_synth")
    inf_task = next(t for t in tasks if t.verifier.expect_infeasible_report)
    env = AppWorldULSyntheticEnvironment(reward_tiers=load_reward_tiers(), max_turns=8)
    ids, _ = env.reset([inf_task.prompt], [{"spec_json": inf_task.model_dump_json()}])
    step = env.step(
        ids,
        [
            "```python\napis.supervisor.complete_task(status='fail', explanation='Task is infeasible and blocked.')\n```"
        ],
        [{}],
    )[0]
    env.cleanup(ids)
    assert step.trajectory.total_reward <= 0.0


def test_sandbox_per_cell_timeout_and_bounded_output() -> None:
    """AUDIT-BUG-22: WorldRuntime must enforce per-cell wall timeouts and bounded output capture."""
    tasks = compile_reference_suite(seed=42, split="train_synth")
    world = WorldRuntime(tasks[0], timeout_seconds=0.1, max_output_chars=400)
    try:
        res_loop = world.execute("while True:\n    pass")
        assert res_loop.error is not None and "TimeoutError" in res_loop.error

        res_flood = world.execute("for _ in range(200):\n    print('X' * 50)")
        assert res_flood.error is None
        assert len(res_flood.stdout) < 500
        assert "truncated" in res_flood.stdout
    finally:
        world.close()


def test_exported_jsonl_recursive_arrow_schema_and_roundtrip(tmp_path: Path) -> None:
    """Every key/type in exported v2 JSONL must be homogeneous and round-trip cleanly into WorldRuntime."""
    tasks = compile_reference_suite(seed=42, split="train_synth")
    out_file = export_arrow_jsonl(tasks, tmp_path / "train_v2.jsonl", include_oracle=False)
    raw_rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(raw_rows) == len(tasks)

    def _collect_schema(obj: Any, prefix: str, seen: dict[str, set[str]]) -> None:
        tname = type(obj).__name__
        seen.setdefault(prefix, set()).add(tname)
        if isinstance(obj, dict):
            seen.setdefault(f"{prefix}.__keys__", set()).add(",".join(sorted(obj.keys())))
            for k, v in obj.items():
                _collect_schema(v, f"{prefix}.{k}", seen)
        elif isinstance(obj, list):
            for item in obj:
                _collect_schema(item, f"{prefix}[]", seen)

    schema_types: dict[str, set[str]] = {}
    for row in raw_rows:
        _collect_schema(row, "row", schema_types)
    mixed = {k: sorted(v) for k, v in schema_types.items() if len(v) > 1}
    assert not mixed, f"Mixed nested schemas in exported JSONL: {mixed}"

    # Verify round-trip infeasibility restoration and oracle execution.
    reloaded = load_arrow_jsonl(out_file)
    for arrow_row, orig in zip(reloaded, tasks, strict=True):
        rt = CompiledTaskSpec.model_validate_json(arrow_row.spec_json)
        assert rt.verifier.expect_infeasible_report == orig.verifier.expect_infeasible_report
        assert rt.oracle_code_turns == ()
    rt_spec = CompiledTaskSpec.model_validate_json(reloaded[0].spec_json).model_copy(
        update={"oracle_code_turns": tasks[0].oracle_code_turns}
    )
    world = WorldRuntime(rt_spec)
    try:
        tr = run_episode(world, ScriptedPolicyBackend(tasks[0].oracle_code_turns), max_turns=12)
        assert tr.env_eval.passed is True
    finally:
        world.close()


def test_whitecircle_final_answer_and_context_cleanup() -> None:
    """Host fallback mirrors _final_answer, system_prompt, and context spec_json scrubbing."""
    tasks = compile_reference_suite(seed=42, split="train_synth")
    task = tasks[0]
    env = AppWorldULSyntheticEnvironment(reward_tiers=load_reward_tiers(), max_turns=8)
    assert isinstance(env.system_prompt, str) and len(env.system_prompt) > 200
    ids, _ = env.reset([task.prompt], [{"spec_json": task.model_dump_json()}])
    step = None
    for turn in task.oracle_code_turns:
        step = env.step(ids, [turn], [{}])[0]
    assert step is not None and step.done is True
    final_ans = env._final_answer(step.trajectory)
    assert isinstance(final_ans, str) and "status=success" in final_ans
    assert "spec_json" not in step.trajectory.info["context"]
    env.cleanup(ids)
