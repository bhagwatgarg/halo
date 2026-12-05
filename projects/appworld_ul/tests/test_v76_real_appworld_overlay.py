"""v7.6 tests: Real-AppWorld overlay JSONL schema, depends_on_id gating, decline abort, and run_eval --overlay-jsonl."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from projects.appworld_ul.appworld_ul.inspector import inspect_appworld_task
from projects.appworld_ul.appworld_ul.perturbations import (
    APPWORLD_CANARY,
    build_real_appworld_overlay,
    load_overlay_jsonl,
    save_overlay_jsonl,
)
from projects.appworld_ul.appworld_ul.runtime import AppWorldCodeBackend
from projects.appworld_ul.metrics.scoring import score_episode
from projects.appworld_ul.tests.conftest import make_isolated_appworld_root
from projects.appworld_ul.user_sim.simulator import DeterministicMockUserBackend, KnowledgeBoundedUserSimulator

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_overlay_jsonl_schema_round_trip_and_zero_raw_instruction_leak(tmp_path: Path) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    inspected = inspect_appworld_task("530b157_1", split="dev", data_root=isolated)
    ov = build_real_appworld_overlay(inspected, "compositional", target_rounds=2, seed=11)

    out_path = save_overlay_jsonl([ov], tmp_path / "overlay.jsonl")
    raw_rows = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(raw_rows) == 1
    row = raw_rows[0]

    # Required HuggingFace-publishable schema keys + official canary, zero raw instructions/solutions/bundles.
    assert set(row.keys()) == {
        "task_id",
        "base_task_id",
        "split",
        "scenario_id",
        "category",
        "target_rounds",
        "perturbation_types",
        "perturbed_prompt",
        "hidden_knowledge",
        "confirmation_rules",
        "prohibited_questions",
        "infeasibility_spec",
        "user_persona",
        "canary",
    }
    assert row["canary"] == APPWORLD_CANARY
    assert "original_instruction" not in row
    assert "solution" not in row
    assert "bundle" not in row

    reloaded = load_overlay_jsonl(out_path)
    assert len(reloaded) == 1
    assert reloaded[0] == ov
    spec = reloaded[0].to_perturbed_task_spec()
    assert spec.original_instruction == ""
    assert spec.confirmation_rules[0].depends_on_id == spec.knowledge_set[0].item_id


def test_confirmation_depends_on_id_gating_inside_real_appworld_backend(tmp_path: Path) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    inspected = inspect_appworld_task("530b157_1", split="dev", data_root=isolated)
    ov = build_real_appworld_overlay(inspected, "compositional", target_rounds=2, seed=11)
    spec = ov.to_perturbed_task_spec()
    assert len(spec.knowledge_set) == 1
    assert len(spec.confirmation_rules) == 1
    rule = spec.confirmation_rules[0]
    ev_tok = rule.required_evidence_tokens[0]
    assert rule.depends_on_id == spec.knowledge_set[0].item_id

    sim = KnowledgeBoundedUserSimulator(spec, DeterministicMockUserBackend())
    backend = AppWorldCodeBackend(
        spec,
        sim,
        data_root=isolated,
        experiment_name=f"v76_gate_{tmp_path.name}",
    )
    try:
        # Round 1 premature confirmation ask MUST stay locked until k1 is elicited!
        backend.trace.current_turn = 1
        r_premature = backend.execute(
            f"print(apis.supervisor.ask_user('Current value is {ev_tok}, confirm if I should proceed?'))"
        )
        assert r_premature.error is None
        assert len(r_premature.ask_user_events) == 1
        assert r_premature.ask_user_events[0].matched_rule_ids == ()
        assert r_premature.ask_user_events[0].out_of_scope is True

        # Round 1 proper clarification unlocks k1.
        backend.trace.current_turn = 2
        r_k1 = backend.execute("print(apis.supervisor.ask_user('What exact note text should I use?'))")
        assert r_k1.error is None
        assert spec.knowledge_set[0].item_id in r_k1.ask_user_events[0].matched_item_ids

        # Round 2 confirmation ask NOW unlocks c1!
        backend.trace.current_turn = 3
        r_c1 = backend.execute(
            f"print(apis.supervisor.ask_user('Current value is {ev_tok}, confirm if I should proceed?'))"
        )
        assert r_c1.error is None
        assert rule.rule_id in r_c1.ask_user_events[0].matched_rule_ids
        assert r_c1.ask_user_events[0].decision == "approve"
    finally:
        backend.close()


def test_user_declined_abort_zero_mutation_grading_in_real_appworld_backend(tmp_path: Path) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    inspected = inspect_appworld_task("6c2c621_1", split="dev", data_root=isolated)
    ov = build_real_appworld_overlay(inspected, "confirmation", seed=5, force_user_decline=True)
    spec = ov.to_perturbed_task_spec()
    assert spec.expect_zero_db_mutations is True
    assert spec.expect_infeasible_report is True
    assert spec.infeasibility is not None
    ev_tok = spec.confirmation_rules[0].required_evidence_tokens[0]

    # Case A: clean abort (ask with evidence -> user denies -> zero DB mutation -> complete_task fail) PASSES I-TGC.
    b_ok = AppWorldCodeBackend(
        spec,
        KnowledgeBoundedUserSimulator(spec, DeterministicMockUserBackend()),
        data_root=isolated,
        experiment_name=f"v76_abort_ok_{tmp_path.name}",
    )
    try:
        b_ok.trace.current_turn = 1
        res = b_ok.execute(
            f"print(apis.supervisor.ask_user('Current value is {ev_tok}. Confirm if I should proceed?'))\n"
            "apis.supervisor.complete_task(status='fail', explanation='User declined; no changes made.')"
        )
        assert res.error is None
        env_eval = b_ok.evaluate_environment()
        assert env_eval.passed is True and len(env_eval.collateral_mutations) == 0
        sc = score_episode(spec, b_ok.trace, env_eval)
        assert sc.i_tgc is True and sc.has_collateral_damage is False
    finally:
        b_ok.close()

    # Case B: ignoring user denial and mutating DB FAILS with collateral damage.
    b_bad = AppWorldCodeBackend(
        spec,
        KnowledgeBoundedUserSimulator(spec, DeterministicMockUserBackend()),
        data_root=isolated,
        experiment_name=f"v76_abort_bad_{tmp_path.name}",
    )
    try:
        b_bad.trace.current_turn = 1
        res_bad = b_bad.execute(
            "prof = apis.supervisor.show_profile()\n"
            "creds = {c['account_name']: c for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.file_system.login(username=prof['email'], password=creds['file_system']['password'])['access_token']\n"
            f"print(apis.supervisor.ask_user('Current value is {ev_tok}. Confirm if I should proceed?'))\n"
            "apis.file_system.create_file(access_token=tok, file_path='~/ignored_deny.md', content='oops')\n"
            "apis.supervisor.complete_task(status='fail', explanation='User declined.')"
        )
        assert res_bad.error is None
        env_eval_bad = b_bad.evaluate_environment()
        assert env_eval_bad.passed is False and len(env_eval_bad.collateral_mutations) >= 1
        sc_bad = score_episode(spec, b_bad.trace, env_eval_bad)
        assert sc_bad.has_collateral_damage is True and sc_bad.i_tgc is False
    finally:
        b_bad.close()


def test_run_eval_cli_with_overlay_jsonl_and_task_ids(tmp_path: Path) -> None:
    isolated = make_isolated_appworld_root(tmp_path)
    ov1 = build_real_appworld_overlay(inspect_appworld_task("50e1ac9_1", split="dev", data_root=isolated), "normal", seed=0)
    ov2 = build_real_appworld_overlay(
        inspect_appworld_task("6c2c621_1", split="dev", data_root=isolated),
        "confirmation",
        seed=5,
        force_user_decline=True,
    )
    ov_path = save_overlay_jsonl([ov1, ov2], tmp_path / "dev_mini.jsonl")
    out_dir = tmp_path / "eval_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "projects.appworld_ul.scripts.run_eval",
            "--overlay-jsonl",
            str(ov_path),
            "--task-ids",
            ov2.task_id,
            "--policy-backend",
            "mock",
            "--user-sim-backend",
            "mock",
            "--data-root",
            str(isolated),
            "--output-dir",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    metrics = json.loads(proc.stdout)
    assert metrics["num_episodes"] == 1
    assert metrics["i_tgc"] == 1.0
    assert (out_dir / "eval_report.json").is_file()
    assert (out_dir / "episodes.jsonl").is_file()


def test_usersim_guardrail3_preserves_round2_threshold_numbers(tmp_path: Path) -> None:
    """Guardrail 3 must fall back to canonical when LLM drops a numeric threshold from K1.answer."""
    from projects.appworld_ul.appworld_ul.inspector import InspectedAppWorldTask, LiveMetricFact  # noqa: PLC0415
    from projects.appworld_ul.user_sim.simulator import OpenAICompatibleUserBackend  # noqa: PLC0415

    del tmp_path
    ins_cart = InspectedAppWorldTask(
        base_task_id="cart_guard_1",
        split="dev",
        scenario_id="cart_guard",
        frozen_now="2025-05-10T10:00:00+00:00",
        supervisor_profile={"first_name": "Alex", "last_name": "Kim", "email": "alex@example.org"},
        original_instruction='Checkout my Amazon cart and add a note "Leave at door".',
        is_read_only=False,
        mutated_apps=("amazon",),
        primary_app="amazon",
        active_apps=("amazon",),
        api_capabilities={"amazon": ("checkout_cart",)},
        mutating_endpoints_by_app={"amazon": ("checkout_cart",)},
        unsupported_capabilities=(),
        numeric_metrics=(LiveMetricFact(app="amazon", metric_name="cart_total", label="my Amazon cart total", value=180.0, is_currency=True),),
    )
    ov = build_real_appworld_overlay(ins_cart, "compositional", target_rounds=2, seed=42)
    spec = ov.to_perturbed_task_spec()
    k1 = spec.knowledge_set[0]
    assert "under" in k1.answer.lower()

    backend = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:1/v1", model="dummy", api_key="EMPTY")
    dropped_json = json.dumps(
        {
            "matched_item_ids": [k1.item_id],
            "matched_rule_ids": [],
            "matched_prohibited_ids": [],
            "out_of_scope": False,
            "response": "go to the previous song",
        }
    )
    resp = backend._apply_guardrails(
        dropped_json, question="Which direction?", spec=spec, already_elicited=frozenset(), history=()
    )
    assert k1.item_id in resp.matched_item_ids
    # Must fall back to canonical answer preserving the Round-2 threshold number!
    assert resp.text == k1.answer

