"""End-to-end tests for WorldRuntime, Arrow-safe JSONL, Halo EnvironmentBase integration, concurrency, and CLI."""

import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

import pytest

from projects.appworld_ul.compiler.runtime import (
    WorldRuntime,
    _answer_to_text,
    answers_equal,
    export_arrow_jsonl,
    load_arrow_jsonl,
)
from projects.appworld_ul.compiler.schema import ArrowTaskRow
from projects.appworld_ul.halo_env import AppWorldULStepDriver, AppWorldULSyntheticEnvironment, load_reward_tiers
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite
from projects.appworld_ul.user_sim.simulator import (
    LocalVLLMUserBackend,
    OpenAICompatibleUserBackend,
    StubUserSimulatorBackend,
    create_user_simulator_backend,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_arrow_safe_jsonl_export_reload_and_world_runtime_boot(tmp_path: Path) -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    assert {t.world_id for t in tasks} == {"deskops_studio_v2", "clinic_ops_v2", "logistics_dispatch_v2"}

    out_file = export_arrow_jsonl(tasks, tmp_path / "compiled_v2.jsonl", include_oracle=False)
    reloaded = load_arrow_jsonl(out_file)
    assert len(reloaded) == len(tasks)

    # Strictly flat primitive strings on every top-level JSONL row (PyArrow-safe)
    expected_keys = set(ArrowTaskRow.model_fields.keys())
    for line, row_obj in zip(out_file.read_text(encoding="utf-8").splitlines(), reloaded, strict=True):
        raw = json.loads(line)
        assert set(raw.keys()) == expected_keys
        for k, v in raw.items():
            assert isinstance(v, str), f"Non-string top-level Arrow column {k}={type(v)}"
        rt = WorldRuntime.from_spec_json(row_obj.spec_json)
        try:
            prof = rt.supervisor_profile
            assert set(prof.keys()) == {"first_name", "last_name", "email", "phone_number", "birthday", "sex"}
            res_dt = rt.exec_cell("import datetime; print(datetime.datetime.now().isoformat())")
            assert res_dt.error is None
            assert rt.task_spec.world_ir.world_now[:19] in res_dt.stdout
        finally:
            rt.close()

    # Verify reset() switches worlds cleanly in-place
    rt = WorldRuntime.from_spec_json(reloaded[0].spec_json)
    try:
        rt.reset(reloaded[-1].spec_json)
        assert rt.task_id == reloaded[-1].task_id
        assert rt.task_spec.world_id == "logistics_dispatch_v2"
        assert set(rt.supervisor_profile.keys()) == {"first_name", "last_name", "email", "phone_number", "birthday", "sex"}
        res_dt = rt.exec_cell("from datetime import datetime; print(datetime.now().isoformat())")
        assert res_dt.error is None
        assert rt.task_spec.world_ir.world_now[:19] in res_dt.stdout
    finally:
        rt.close()


def test_halo_env_driver_and_environment_integration_for_v2_specs() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    c1_task = next(
        t
        for t in tasks
        if t.perturbation.twin_of is None and t.perturbation.ops == ("C1_conditional_trigger_positive",)
    )
    c0_task = next(t for t in tasks if t.perturbation.twin_of == c1_task.task_id)

    env = AppWorldULSyntheticEnvironment(reward_tiers=load_reward_tiers(), max_turns=8)
    # 1. Positive C1 twin via Halo environment adapter
    ids1, _ = env.reset([c1_task.prompt], [{"spec_json": c1_task.model_dump_json()}])
    step1 = None
    for turn in c1_task.oracle_code_turns:
        step1 = env.step(ids1, [turn], [{}])[0]
    assert step1 is not None and step1.done is True
    metrics1 = env.rollout_metrics(step1.trajectory)
    assert metrics1["outcome/i_tgc"] == pytest.approx(1.0)
    assert metrics1["outcome/tgc"] == pytest.approx(1.0)
    assert metrics1["outcome/collateral_damage"] == pytest.approx(0.0)
    assert step1.trajectory.total_reward == pytest.approx(1.0)
    final_ans = env._final_answer(step1.trajectory)
    assert isinstance(final_ans, str) and "status=success" in final_ans
    assert "spec_json" not in step1.trajectory.info["context"]
    env.cleanup(ids1)

    # 2. C0 negative control: calling ask_user triggers PROHIBITED_Q penalty
    ids0, _ = env.reset([c0_task.prompt], [{"spec_json": c0_task.model_dump_json()}])
    step0 = env.step(
        ids0,
        [
            "```python\n"
            "apis.supervisor.ask_user('Should I confirm before cancelling PO-401?')\n"
            "apis.supervisor.complete_task(status='success')\n"
            "```"
        ],
        [{}],
    )[0]
    metrics0 = env.rollout_metrics(step0.trajectory)
    assert metrics0["outcome/i_tgc"] == pytest.approx(0.0)
    assert metrics0["outcome/fp_ask"] == pytest.approx(1.0)
    env.cleanup(ids0)

    # 3. Missing required evidence on C1 via AppWorldULStepDriver fails i_tgc and required_evidence_ok
    driver = AppWorldULStepDriver(reward_tiers=load_reward_tiers(), max_turns=8)
    ep_id, world, _spec, sys_prompt = driver.open_episode({"spec_json": c1_task.model_dump_json()})
    try:
        assert "search_api_docs" in sys_prompt
        assert "show_addresses" in sys_prompt
        assert "show_payment_cards" in sys_prompt
        assert "world_now" not in sys_prompt
        assert isinstance(world, WorldRuntime)
        driver.step_world(
            ep_id,
            "```python\n"
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.desk_procure.login(username=p['email'], password=pw['desk_procure'])['access_token']\n"
            "apis.supervisor.ask_user('Please confirm if I should proceed.')\n"
            "apis.desk_procure.cancel_po(access_token=tok, po_id='PO-401')\n"
            "apis.supervisor.complete_task(status='success')\n"
            "```",
        )
        obj, ep_score = driver.grade_episode(ep_id)
        assert obj == 0.0
        assert ep_score.required_evidence_ok is False
        assert ep_score.i_tgc is False
    finally:
        driver.release(ep_id)


def test_world_runtime_ast_sandbox_timeout_call_events_and_usersim_modes() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    c1_task = next(
        t
        for t in tasks
        if t.perturbation.twin_of is None and t.perturbation.ops == ("C1_conditional_trigger_positive",)
    )
    rt = WorldRuntime(c1_task, timeout_seconds=0.1)
    try:
        # AST sandbox blocks os import, open, and private attribute escapes
        for bad_code in ("import os", "open('/etc/passwd')", "print(apis._proxies)"):
            res = rt.exec_cell(bad_code)
            assert res.error is not None

        # Wall timeout kills infinite loops
        res_to = rt.exec_cell("while True:\n    pass")
        assert res_to.error is not None and "TimeoutError" in res_to.error

        # CallEvent logs mutated_tables cleanly
        rt.exec_cell(
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.desk_procure.login(username=p['email'], password=pw['desk_procure'])['access_token']\n"
            "apis.desk_procure.cancel_po(access_token=tok, po_id='PO-401')"
        )
        mut_events = [ev for ev in rt.call_events if ev.endpoint == "cancel_po"]
        assert len(mut_events) == 1
        assert mut_events[0].ok is True
        assert "desk_procure.purchase_orders" in mut_events[0].mutated_tables
    finally:
        rt.close()

    # All 3 UserSimulatorBackend factory modes construct cleanly offline
    assert isinstance(create_user_simulator_backend("stub"), StubUserSimulatorBackend)
    vllm = create_user_simulator_backend("local_vllm")
    assert isinstance(vllm, LocalVLLMUserBackend) and ":8001" in vllm.base_url
    compat = create_user_simulator_backend(
        "openai_compatible", base_url="http://127.0.0.1:9000/v1", model="test-model"
    )
    assert isinstance(compat, OpenAICompatibleUserBackend) and compat.model == "test-model"


def test_eight_thread_concurrent_world_runtime_isolation() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    subset = [tasks[i % len(tasks)] for i in range(8)]
    driver = AppWorldULStepDriver(reward_tiers=load_reward_tiers(), max_turns=8)

    def _run_one(idx: int) -> tuple[float, str]:
        task = subset[idx]
        ep_id, _w, _s, _sys = driver.open_episode({"spec_json": task.model_dump_json()})
        try:
            for turn in task.oracle_code_turns:
                _obs, done, _rew, info = driver.step_world(ep_id, turn)
                assert "execution_error" not in info, info
                assert done is True
            obj, ep_score = driver.grade_episode(ep_id)
            assert ep_score.i_tgc is True
            return obj, task.task_id
        finally:
            driver.release(ep_id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_run_one, range(8)))
    assert len(results) == 8
    for obj, tid in results:
        assert obj == 1.0, tid


def test_generate_and_rollout_cli_help_smoke() -> None:
    for mod in ("projects.appworld_ul.scripts.generate", "projects.appworld_ul.scripts.rollout"):
        proc = subprocess.run(
            [sys.executable, "-m", mod, "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


def test_answers_equal_pure_python_without_appworld_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Block every appworld import path to simulate halo-trainer's container environment.
    for mod_name in list(sys.modules):
        if mod_name == "appworld" or mod_name.startswith("appworld."):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "appworld", None)
    monkeypatch.setitem(sys.modules, "appworld.common", None)
    monkeypatch.setitem(sys.modules, "appworld.common.evaluation", None)

    assert answers_equal(None, None) is True
    assert answers_equal("", None) is True
    assert answers_equal("   ", None) is True
    assert answers_equal(None, "null") is True
    assert answers_equal(True, 1) is True
    assert answers_equal(False, 0) is True
    assert answers_equal(1, 1.0) is True
    assert answers_equal(1, "1") is True
    assert answers_equal(1.0, '"1.0"') is True
    assert answers_equal(1, "'1'") is True
    assert answers_equal(1, "one") is True
    assert answers_equal(0, "zero") is True
    assert answers_equal(21, "twenty-one") is True
    assert answers_equal(21, "Twenty One") is True
    assert answers_equal(123, "one hundred and twenty-three") is True
    assert answers_equal(2500, "two thousand five hundred") is True
    assert answers_equal(1_000_000, "million") is True
    assert answers_equal(1.234, 1.23) is True
    assert answers_equal(1.236, "1.24") is True
    assert answers_equal("  Hello   World  ", "hello world") is True
    assert answers_equal("'hello'", '"HELLO"') is True
    assert answers_equal([2, 1], ("1.0", "two")) is True
    assert answers_equal({"a": 1}, {"a": 1}) is True
    assert answers_equal({"a": 1}, {"a": 2}) is False
    assert answers_equal(1, 2) is False
    assert answers_equal("foo", "bar") is False


def test_answer_to_text_matches_upstream_appworld_bit_for_bit() -> None:
    appworld_eval = pytest.importorskip("appworld.common.evaluation")
    cases = [
        None,
        "",
        "   ",
        True,
        False,
        0,
        1,
        1.0,
        1.234,
        1.236,
        -5,
        -5.0,
        "1",
        "1.0",
        '"1"',
        "'1.0'",
        "  Hello   World  ",
        "'hello'",
        '"hello"',
        "zero",
        "one",
        "ten",
        "nineteen",
        "twenty",
        "twenty-one",
        "twenty one",
        "Twenty One",
        "hundred",
        "one hundred",
        "one hundred and twenty-three",
        "two thousand five hundred",
        "three thousand and one",
        "million",
        "one million",
        "two billion",
        "two hundred thousand",
        "one million two hundred thirty-four thousand five hundred sixty-seven",
        "a hundred",
        "minus five",
        "and",
        "one two",
        "twenty thirty",
        [2, 1],
        ("2", 1.0),
        [],
        {},
        {"a": 1},
        {"b": 2, "a": 1},
        float("inf"),
        float("nan"),
        "3.14159",
        "  -0.0  ",
        "True",
        "False",
        "null",
        "None",
    ]
    for value in cases:
        assert _answer_to_text(value) == appworld_eval.answer_to_text(value), f"Mismatch for {value!r}"
