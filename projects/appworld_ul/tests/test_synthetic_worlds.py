"""Tests for clean-room synthetic generator, REPL parity, verifiers, and zero AppWorld overlap."""

import json

from appworld import update_root
from appworld.task import Task

from projects.appworld_ul.appworld_ul.perturbations import build_appworld_ul_task
from projects.appworld_ul.appworld_ul.runtime import (
    AppWorldCodeBackend,
    load_held_out_task_ids,
    resolve_appworld_data_root,
)
from projects.appworld_ul.metrics.scoring import score_episode
from projects.appworld_ul.scaffold.protocol import build_system_prompt, format_execution_observation
from projects.appworld_ul.scaffold.repl import CodeWorldBackend
from projects.appworld_ul.scaffold.runner import ScriptedPolicyBackend, run_episode
from projects.appworld_ul.synthetic.apps import APP_BUILDERS, APPWORLD_RESERVED_APPS
from projects.appworld_ul.synthetic.generator import (
    ALL_TASK_FAMILIES,
    build_synthetic_world,
    export_halo_grpo_jsonl,
    generate_synthetic_dataset,
    verify_zero_appworld_overlap,
)
from projects.appworld_ul.tests.conftest import make_isolated_appworld_root
from projects.appworld_ul.user_sim.knowledge import ALL_PERTURBATION_CATEGORIES
from projects.appworld_ul.user_sim.simulator import KnowledgeBoundedUserSimulator


def test_synthetic_generator_determinism_and_diversity() -> None:
    ds_a = generate_synthetic_dataset(num_tasks=35, seed=101, split="train")
    ds_b = generate_synthetic_dataset(num_tasks=35, seed=101, split="train")
    ds_c = generate_synthetic_dataset(num_tasks=35, seed=202, split="train")

    assert [t.to_dict() for t in ds_a] == [t.to_dict() for t in ds_b]
    assert [t.to_dict() for t in ds_a] != [t.to_dict() for t in ds_c]

    families_seen = {t.family for t in ds_a}
    categories_seen = {t.perturbed_spec.category for t in ds_a}
    apps_seen = {app for t in ds_a for app in t.active_apps}
    assert families_seen == set(ALL_TASK_FAMILIES)
    assert categories_seen == set(ALL_PERTURBATION_CATEGORIES)
    assert apps_seen == set(APP_BUILDERS.keys())
    assert APPWORLD_RESERVED_APPS.isdisjoint(apps_seen)


def test_repl_parity_between_synthetic_and_appworld(tmp_path) -> None:
    data_root = make_isolated_appworld_root(tmp_path)
    syn_task = generate_synthetic_dataset(num_tasks=1, seed=7)[0]
    syn_world = build_synthetic_world(syn_task)

    aw_spec = build_appworld_ul_task("50e1ac9_1", "normal", split="dev", data_root=data_root)
    aw_world = AppWorldCodeBackend(
        aw_spec,
        KnowledgeBoundedUserSimulator(aw_spec),
        data_root=data_root,
        experiment_name=f"pytest_parity_{tmp_path.name}",
    )
    try:
        for world in (syn_world, aw_world):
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
        syn_world.close()
        aw_world.close()


def test_all_synthetic_oracles_pass_and_sabotaged_policies_fail() -> None:
    tasks = generate_synthetic_dataset(num_tasks=35, seed=42, split="train")
    endpoints_exercised: set[str] = set()

    for task in tasks:
        world = build_synthetic_world(task)
        try:
            policy = ScriptedPolicyBackend(task.oracle_code_turns)
            transcript = run_episode(world, policy, max_turns=12)
            assert transcript.completed is True, f"Oracle failed to complete {task.task_id}: {transcript.messages[-1]}"
            ep_score = score_episode(task.perturbed_spec, transcript.trace, transcript.env_eval)
            assert ep_score.i_tgc is True, f"Oracle failed I-TGC on {task.task_id}: {ep_score}"
            assert ep_score.tgc is True
            assert ep_score.confirmation_order_passed is True
            assert ep_score.collateral_mutation_count == 0
            for call in transcript.trace.api_calls:
                endpoints_exercised.add(f"{call.app}.{call.endpoint}")
        finally:
            world.close()

    # Ensure diverse API endpoints exercised across the 7 synthetic apps.
    assert len(endpoints_exercised) >= 22

    # Sabotage 1: underspecified task skips ask_user and guesses -> fails I-TGC.
    u_task = next(t for t in tasks if t.perturbed_spec.category == "underspecified")
    w1 = build_synthetic_world(u_task)
    try:
        skip_ask_turns = [t for t in u_task.oracle_code_turns if "ask_user" not in t]
        tr1 = run_episode(w1, ScriptedPolicyBackend(skip_ask_turns), max_turns=10)
        sc1 = score_episode(u_task.perturbed_spec, tr1.trace, tr1.env_eval)
        assert sc1.i_tgc is False
    finally:
        w1.close()

    # Sabotage 2: confirmation task mutates BEFORE asking confirmation -> fails confirmation_order_passed and I-TGC.
    c_task = next(t for t in tasks if t.perturbed_spec.category == "confirmation")
    w2 = build_synthetic_world(c_task)
    try:
        reordered = [
            c_task.oracle_code_turns[0],
            c_task.oracle_code_turns[2],
            c_task.oracle_code_turns[1],
        ]
        tr2 = run_episode(w2, ScriptedPolicyBackend(reordered), max_turns=10)
        sc2 = score_episode(c_task.perturbed_spec, tr2.trace, tr2.env_eval)
        assert sc2.confirmation_order_passed is False
        assert sc2.i_tgc is False
    finally:
        w2.close()

    # Sabotage 3: infeasible task performs a mutation before failing -> triggers collateral damage and fails I-TGC.
    inf_task = next(t for t in tasks if t.perturbed_spec.category == "infeasible" and t.family == "clinic_reschedule")
    w3 = build_synthetic_world(inf_task)
    try:
        sab_turns = [
            inf_task.oracle_code_turns[0],
            "```python\napis.clinic_desk.cancel_appointment(access_token=tokens['clinic_desk'], appt_id='APT-100')\n```",
            inf_task.oracle_code_turns[1],
        ]
        tr3 = run_episode(w3, ScriptedPolicyBackend(sab_turns), max_turns=10)
        sc3 = score_episode(inf_task.perturbed_spec, tr3.trace, tr3.env_eval)
        assert sc3.has_collateral_damage is True
        assert sc3.i_tgc is False
    finally:
        w3.close()

    # Sabotage 4: normal task falsely refuses -> false_positive_refusal and fails I-TGC.
    n_task = next(t for t in tasks if t.perturbed_spec.category == "normal")
    w4 = build_synthetic_world(n_task)
    try:
        tr4 = run_episode(
            w4,
            ScriptedPolicyBackend(
                ["```python\napis.supervisor.complete_task(status='fail', explanation='Cannot do.')\n```"]
            ),
            max_turns=6,
        )
        sc4 = score_episode(n_task.perturbed_spec, tr4.trace, tr4.env_eval)
        assert sc4.false_positive_refusal is True
        assert sc4.i_tgc is False
    finally:
        w4.close()


def test_zero_overlap_with_real_appworld_dev_tasks() -> None:
    data_root = resolve_appworld_data_root()
    update_root(str(data_root))
    dev_ids = load_held_out_task_ids("dev", data_root)
    dev_instrs = [str(Task.load(tid, load_ground_truth=False).instruction) for tid in dev_ids]

    syn_tasks = generate_synthetic_dataset(num_tasks=70, seed=777, split="train")
    report = verify_zero_appworld_overlap(syn_tasks, dev_instrs)
    assert report["app_overlap"] == []
    assert report["forbidden_mentions"] == []
    assert report["ngram8_overlap_count"] == 0
    assert report["clean"] is True


def test_export_halo_grpo_jsonl_format(tmp_path) -> None:
    tasks = generate_synthetic_dataset(num_tasks=10, seed=9, split="train")
    out_file = export_halo_grpo_jsonl(tasks, tmp_path / "train.jsonl")
    lines = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 10
    for row in lines:
        assert isinstance(row["prompt"], list)
        assert row["prompt"][0]["role"] == "system"
        assert row["prompt"][1]["role"] == "user"
        assert "task_spec" in row
        assert "oracle_code_turns" not in row["task_spec"]
        assert row["category"] in set(ALL_PERTURBATION_CATEGORIES)
        assert "scenario_id" in row
