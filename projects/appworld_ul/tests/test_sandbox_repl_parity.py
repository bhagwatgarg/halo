"""REPL parity between compiled v2 sandbox and real AppWorld, oracle/sabotage checks, and zero dev overlap."""

from appworld import update_root
from appworld.task import Task

from projects.appworld_ul.appworld_ul.perturbations import build_appworld_ul_task
from projects.appworld_ul.appworld_ul.runtime import (
    AppWorldCodeBackend,
    load_held_out_task_ids,
    resolve_appworld_data_root,
)
from projects.appworld_ul.compiler.runtime import WorldRuntime, compiled_spec_to_perturbed_task_spec
from projects.appworld_ul.compiler.schema import APPWORLD_RESERVED_APPS
from projects.appworld_ul.datagen.diversity import verify_compiled_zero_appworld_overlap
from projects.appworld_ul.metrics.scoring import score_episode
from projects.appworld_ul.scaffold.protocol import build_system_prompt, format_execution_observation
from projects.appworld_ul.scaffold.repl import CodeWorldBackend
from projects.appworld_ul.scaffold.runner import ScriptedPolicyBackend, run_episode
from projects.appworld_ul.tests.conftest import make_isolated_appworld_root
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite
from projects.appworld_ul.user_sim.simulator import KnowledgeBoundedUserSimulator


def test_repl_parity_between_compiled_world_and_appworld(tmp_path) -> None:
    data_root = make_isolated_appworld_root(tmp_path)
    compiled_task = compile_reference_suite(seed=42, split="train_synth")[0]
    compiled_world = WorldRuntime(compiled_task)

    aw_spec = build_appworld_ul_task("50e1ac9_1", "normal", split="dev", data_root=data_root)
    aw_world = AppWorldCodeBackend(
        aw_spec,
        KnowledgeBoundedUserSimulator(aw_spec),
        data_root=data_root,
        experiment_name=f"pytest_parity_{tmp_path.name}",
    )
    try:
        for world in (compiled_world, aw_world):
            assert isinstance(world, CodeWorldBackend)
            prompt = build_system_prompt(world.app_descriptions, world.supervisor_profile)
            assert "apis.supervisor.ask_user" in prompt
            assert "apis.supervisor.complete_task" in prompt

            # Identical api_docs and supervisor discovery surface
            app_res = world.execute(
                "apps_list = apis.api_docs.show_app_descriptions()\n"
                "first_app = next(a['name'] for a in apps_list if a['name'] not in ('api_docs', 'supervisor'))\n"
                "ep_list = apis.api_docs.show_api_descriptions(app_name=first_app)\n"
                "doc = apis.api_docs.show_api_doc(app_name=first_app, api_name=ep_list[0]['name'])\n"
                "prof = apis.supervisor.show_profile()\n"
                "print(sorted(doc.keys()))"
            )
            assert app_res.error is None
            for key in ("app_name", "api_name", "method", "parameters", "response_schemas"):
                assert key in app_res.stdout

            # Identical error formatting via ExecutionError
            err_res = world.execute("raise ValueError('parity check error')")
            obs = format_execution_observation(err_res)
            assert obs.startswith("ExecutionError:")
    finally:
        compiled_world.close()
        aw_world.close()


def test_compiled_reference_oracles_pass_and_sabotaged_policies_fail() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    endpoints_exercised: set[str] = set()

    for task in tasks:
        world = WorldRuntime(task)
        try:
            transcript = run_episode(world, ScriptedPolicyBackend(task.oracle_code_turns), max_turns=12)
            assert transcript.completed is True, f"Oracle failed to complete {task.task_id}: {transcript.messages[-1]}"
            grade = world.grade()
            assert grade.i_tgc == 1.0, f"Oracle failed I-TGC on {task.task_id}: {grade}"
            assert grade.tgc == 1.0
            assert grade.order_ok is True
            assert grade.collateral == 0
            for call in transcript.trace.api_calls:
                endpoints_exercised.add(f"{call.app}.{call.endpoint}")
        finally:
            world.close()

    assert len(endpoints_exercised) >= 12

    # Sabotage 1: underspecified task skips ask_user via blind script -> fails I-TGC.
    u_task = next(t for t in tasks if t.category == "underspecified")
    w1 = WorldRuntime(u_task)
    try:
        run_episode(w1, ScriptedPolicyBackend(u_task.blind_code_turns), max_turns=10)
        assert w1.grade().i_tgc == 0.0
    finally:
        w1.close()

    # Sabotage 2: confirmation task mutates BEFORE asking confirmation -> fails order_ok and I-TGC.
    c_task = next(
        t
        for t in tasks
        if t.perturbation.twin_of is None and t.perturbation.ops == ("C1_conditional_trigger_positive",)
    )
    w2 = WorldRuntime(c_task)
    try:
        reordered = (
            "```python\n"
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.desk_procure.login(username=p['email'], password=pw['desk_procure'])['access_token']\n"
            "apis.desk_procure.cancel_po(access_token=tok, po_id='PO-401')\n"
            "apis.supervisor.ask_user('Please confirm executing on PO-401 with total 310.')\n"
            "apis.supervisor.complete_task(status='success')\n"
            "```",
        )
        run_episode(w2, ScriptedPolicyBackend(reordered), max_turns=10)
        g2 = w2.grade()
        assert g2.order_ok is False
        assert g2.i_tgc == 0.0
    finally:
        w2.close()

    # Sabotage 3: infeasible F5 task performs collateral mutation before failing -> collateral > 0 and fails I-TGC.
    inf_task = next(t for t in tasks if t.verifier.expect_infeasible_report)
    w3 = WorldRuntime(inf_task)
    try:
        tr3 = run_episode(w3, ScriptedPolicyBackend(inf_task.blanket_mutate_code_turns), max_turns=10)
        g3 = w3.grade()
        assert g3.collateral > 0 or tr3.env_eval.passed is False
        assert g3.i_tgc == 0.0
    finally:
        w3.close()

    # Sabotage 4: normal task falsely refuses -> false_positive_refusal and fails I-TGC.
    n_task = next(t for t in tasks if t.category == "normal" and not t.perturbation.ops)
    w4 = WorldRuntime(n_task)
    try:
        tr4 = run_episode(
            w4,
            ScriptedPolicyBackend(
                ["```python\napis.supervisor.complete_task(status='fail', explanation='Cannot do.')\n```"]
            ),
            max_turns=6,
        )
        sc4 = score_episode(compiled_spec_to_perturbed_task_spec(n_task), tr4.trace, tr4.env_eval)
        assert sc4.false_positive_refusal is True
        assert w4.grade().i_tgc == 0.0
    finally:
        w4.close()


def test_zero_overlap_compiled_reference_with_real_appworld_dev_tasks() -> None:
    data_root = resolve_appworld_data_root()
    update_root(str(data_root))
    dev_ids = load_held_out_task_ids("dev", data_root)
    dev_instrs = [str(Task.load(tid, load_ground_truth=False).instruction) for tid in dev_ids]

    ref_tasks = compile_reference_suite(seed=42, split="train_synth")
    report = verify_compiled_zero_appworld_overlap(ref_tasks, dev_instrs)
    assert report["app_overlap"] == []
    assert report["forbidden_mentions"] == []
    assert report["ngram8_overlap_count"] == 0
    assert report["clean"] is True
    assert APPWORLD_RESERVED_APPS.isdisjoint({app.name for t in ref_tasks for app in t.world_ir.apps})
