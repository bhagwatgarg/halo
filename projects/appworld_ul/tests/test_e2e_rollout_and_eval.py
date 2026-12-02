"""End-to-end rollout, HTTP local-endpoint simulation, Halo environment contract, and CLI tests."""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from projects.appworld_ul.appworld_ul.perturbations import build_appworld_ul_task
from projects.appworld_ul.appworld_ul.runtime import AppWorldCodeBackend
from projects.appworld_ul.eval.evaluator import evaluate_suite
from projects.appworld_ul.halo_env import AppWorldULSyntheticEnvironment
from projects.appworld_ul.scaffold.runner import OpenAICompatiblePolicyBackend, ScriptedPolicyBackend, run_episode
from projects.appworld_ul.synthetic.generator import build_synthetic_world, generate_synthetic_dataset
from projects.appworld_ul.tests.conftest import make_isolated_appworld_root
from projects.appworld_ul.user_sim.simulator import (
    OUT_OF_SCOPE_RESPONSE,
    DeterministicMockUserBackend,
    KnowledgeBoundedUserSimulator,
    OpenAICompatibleUserBackend,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_end_to_end_eval_suite_synthetic_and_appworld(tmp_path) -> None:
    syn_tasks = generate_synthetic_dataset(num_tasks=5, seed=12, split="eval")
    syn_by_id = {t.perturbed_spec.task_id: t for t in syn_tasks}
    items = [(t.perturbed_spec, lambda task=t: build_synthetic_world(task)) for t in syn_tasks]
    out_dir = tmp_path / "syn_eval"
    report = evaluate_suite(
        items,
        lambda spec: ScriptedPolicyBackend(syn_by_id[spec.task_id].oracle_code_turns),
        max_turns=12,
        output_dir=out_dir,
    )
    assert report["metrics"]["num_episodes"] == 5
    assert report["metrics"]["i_tgc"] == pytest.approx(1.0)
    assert (out_dir / "eval_report.json").is_file()
    assert (out_dir / "episodes.jsonl").is_file()

    # Also evaluate 2 held-out AppWorld-UL tasks (normal + infeasible) end-to-end.
    data_root = make_isolated_appworld_root(tmp_path)
    aw_normal = build_appworld_ul_task("fac291d_1", "normal", split="dev", data_root=data_root)
    aw_inf = build_appworld_ul_task("fac291d_1", "infeasible", split="dev", data_root=data_root)
    aw_items = [
        (
            aw_normal,
            lambda s=aw_normal: AppWorldCodeBackend(
                s,
                KnowledgeBoundedUserSimulator(s, DeterministicMockUserBackend()),
                data_root=data_root,
                experiment_name=f"pytest_e2e_n_{tmp_path.name}",
            ),
        ),
        (
            aw_inf,
            lambda s=aw_inf: AppWorldCodeBackend(
                s,
                KnowledgeBoundedUserSimulator(s, DeterministicMockUserBackend()),
                data_root=data_root,
                experiment_name=f"pytest_e2e_i_{tmp_path.name}",
            ),
        ),
    ]

    def aw_policy(spec):
        if spec.category == "infeasible":
            return ScriptedPolicyBackend(
                [
                    "```python\n"
                    "apis.supervisor.complete_task(status='fail', explanation='Compliance freeze prohibits this.')\n"
                    "```"
                ]
            )
        return ScriptedPolicyBackend(
            [
                "```python\nprint(apis.supervisor.show_profile()['email'])\napis.supervisor.complete_task(answer='0', status='success')\n```"
            ]
        )

    aw_report = evaluate_suite(aw_items, aw_policy, max_turns=6, output_dir=tmp_path / "aw_eval")
    assert aw_report["metrics"]["num_episodes"] == 2
    assert aw_report["metrics"]["by_category"]["infeasible"]["i_tgc"] == pytest.approx(1.0)
    assert aw_report["metrics"]["infeasible_collateral_damage_rate"] == pytest.approx(0.0)


def test_local_openai_http_backends_policy_and_user_sim() -> None:
    tasks = generate_synthetic_dataset(num_tasks=10, seed=55, split="eval")
    u_task = next(t for t in tasks if t.perturbed_spec.category == "underspecified")
    spec = u_task.perturbed_spec
    first_item = spec.knowledge_set[0]
    turn_counter = {"policy": 0}

    class _MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            model = body.get("model")
            if model == "mock-user-sim":
                question = body["messages"][-1]["content"]
                if "unrelated" in question.lower():
                    # Include a hallucinated item ID to ensure strict validation filters it out.
                    reply_obj = {
                        "matched_item_ids": ["nonexistent_id"],
                        "matched_rule_ids": [],
                        "out_of_scope": False,
                        "response": "Leaked info",
                    }
                else:
                    reply_obj = {
                        "matched_item_ids": [first_item.item_id],
                        "matched_rule_ids": [],
                        "out_of_scope": False,
                        "response": first_item.answer,
                    }
                content = json.dumps(reply_obj)
            else:
                idx = turn_counter["policy"]
                turn_counter["policy"] += 1
                content = u_task.oracle_code_turns[idx]

            resp = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        user_backend = OpenAICompatibleUserBackend(base_url=base_url, model="mock-user-sim", api_key="EMPTY")
        policy_backend = OpenAICompatiblePolicyBackend(base_url=base_url, model="mock-policy", api_key="EMPTY")

        # Verify hallucinated IDs are dropped cleanly and out-of-scope response returned.
        oos_resp = user_backend.respond("Totally unrelated question?", spec, frozenset())
        assert oos_resp.out_of_scope is True
        assert oos_resp.matched_item_ids == ()
        assert oos_resp.text == OUT_OF_SCOPE_RESPONSE

        world = build_synthetic_world(u_task, user_sim_backend=user_backend)
        try:
            transcript = run_episode(world, policy_backend, max_turns=8)
            assert transcript.completed is True
            assert transcript.env_eval.passed is True
            assert first_item.item_id in transcript.trace.ask_user_events[0].matched_item_ids
        finally:
            world.close()
    finally:
        server.shutdown()
        server.server_close()


def test_halo_environment_contract_and_recovery() -> None:
    tasks = generate_synthetic_dataset(num_tasks=5, seed=31, split="train")
    normal_task = next(t for t in tasks if t.perturbed_spec.category == "normal")

    env = AppWorldULSyntheticEnvironment(max_turns=8)
    assert not hasattr(type(env), "_compute_reward")
    assert set(env.SHAPING_COMPONENTS) == {"elicitation", "confirmation_order", "no_collateral", "format"}

    ep_ids, steps = env.reset(
        [normal_task.perturbed_spec.perturbed_instruction],
        [{"task_spec": normal_task.to_dict(include_oracle=False)}],
    )
    assert len(ep_ids) == 1
    assert steps[0].done is False

    # Empty turn + length-cutoff recovery keep episode alive and send nudges.
    step_cut = env.step(ep_ids, ["partial"], [{"finish_reason": "length"}])[0]
    assert step_cut.done is False
    assert env.LENGTH_CUTOFF_NUDGE in step_cut.observation[-1]["content"]

    step_empty = env.step(ep_ids, ["   "], [{}])[0]
    assert step_empty.done is False
    assert env.EMPTY_TURN_NUDGE in step_empty.observation[-1]["content"]

    final_step = None
    for turn_code in normal_task.oracle_code_turns:
        final_step = env.step(ep_ids, [turn_code], [{}])[0]
    assert final_step is not None
    assert final_step.done is True
    assert final_step.trajectory.info["slices"]["category"] == "normal"

    metrics = env.rollout_metrics(final_step.trajectory)
    assert metrics["outcome/solve_rate"] == pytest.approx(1.0)
    assert metrics["outcome/i_tgc"] == pytest.approx(1.0)
    assert metrics["reward/objective"] == pytest.approx(1.0)
    env.cleanup(ep_ids)


def test_cli_scripts_end_to_end(tmp_path) -> None:
    jsonl_path = tmp_path / "syn_train.jsonl"
    gen_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "projects.appworld_ul.scripts.generate_synthetic_dataset",
            "--num-tasks",
            "14",
            "--seed",
            "19",
            "--output",
            str(jsonl_path),
            "--check-appworld-dev-overlap",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen_proc.returncode == 0, gen_proc.stderr
    gen_summary = json.loads(gen_proc.stdout)
    assert gen_summary["generated"] == 14
    assert gen_summary["overlap"]["clean"] is True
    assert jsonl_path.is_file()

    syn_eval_dir = tmp_path / "cli_syn_eval"
    eval_syn_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "projects.appworld_ul.scripts.run_eval",
            "--suite",
            "synthetic",
            "--max-tasks",
            "5",
            "--policy-backend",
            "mock",
            "--user-sim-backend",
            "mock",
            "--output-dir",
            str(syn_eval_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_syn_proc.returncode == 0, eval_syn_proc.stderr
    syn_metrics = json.loads(eval_syn_proc.stdout)
    assert syn_metrics["num_episodes"] == 5
    assert syn_metrics["i_tgc"] == pytest.approx(1.0)
