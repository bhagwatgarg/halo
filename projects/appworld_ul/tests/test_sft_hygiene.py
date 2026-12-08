"""Offline unit tests for SFT trajectory hygiene, Stage-3 hygiene context, and rollout exports."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from projects.appworld_ul.compiler.providers import CallBudgetTracker
from projects.appworld_ul.compiler.runtime import CallEvent, WorldRuntime
from projects.appworld_ul.llm.decision import DecisionGate
from projects.appworld_ul.metrics.hygiene import compute_trajectory_hygiene
from projects.appworld_ul.metrics.scoring import EpisodeScore
from projects.appworld_ul.scaffold.protocol import build_system_prompt
from projects.appworld_ul.scripts import rollout
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite
from projects.appworld_ul.user_sim.simulator import DeterministicMockUserBackend


def _clean_messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are an assistant."},
        {"role": "user", "content": "Please update order 42."},
        {"role": "assistant", "content": "```python\n# KeyError: comment in code is ignored\nprint(apis.shop.get(id=42))\n```"},
        {"role": "user", "content": "Observation:\n{'id': 42, 'status': 'open'}"},
    ]


def test_compute_trajectory_hygiene_clean_and_all_failure_modes() -> None:
    spec = SimpleNamespace(perturbation=SimpleNamespace(ops=()))
    clean_calls = [
        CallEvent(seq=1, app="shop", endpoint="get", args={"id": 42}, ok=True),
        CallEvent(seq=2, app="supervisor", endpoint="ask_user", args={"q": "confirm?"}, ok=False),
        CallEvent(seq=3, app="supervisor", endpoint="ask_user", args={"q": "confirm?"}, ok=True),
    ]
    clean = compute_trajectory_hygiene(
        spec,
        _clean_messages(),
        clean_calls,
        interaction_f1=1.0,
        turns_used=6,
        silent_turns=0,
        stage3_verdict="pass",
    )
    assert clean["hygiene_clean"] is True
    assert clean["hygiene_reasons"] == []
    assert clean["repl_errors"] == 0
    assert clean["raw_api_errors"] == 0
    assert clean["trap_allowance"] == 0
    assert clean["unexpected_api_errors"] == 0
    assert clean["duplicate_api_calls"] == 0

    # 1) repl_errors (only user Observation: counts; assistant code tracebacks do not)
    msgs_err = [
        *_clean_messages(),
        {"role": "assistant", "content": "Traceback (most recent call last):\nValueError: fake"},
        {"role": "user", "content": "Observation:\nTraceback (most recent call last):\nKeyError: 'id'"},
        {"role": "user", "content": "Observation:\nSyntaxError: invalid syntax"},
    ]
    r_repl = compute_trajectory_hygiene(spec, msgs_err, [], interaction_f1=1.0, turns_used=4, silent_turns=0)
    assert r_repl["hygiene_clean"] is False
    assert r_repl["repl_errors"] == 2
    assert "repl_errors=2>0" in r_repl["hygiene_reasons"]

    # 2) unexpected_api_errors (with dict call events)
    err_calls = [
        {"app": "shop", "endpoint": "get", "args": {"id": 1}, "ok": False},
        {"app": "shop", "endpoint": "get", "args": {"id": 2}, "ok": False},
    ]
    r_api = compute_trajectory_hygiene(spec, _clean_messages(), err_calls, interaction_f1=1.0, turns_used=4, silent_turns=0)
    assert r_api["hygiene_clean"] is False
    assert r_api["raw_api_errors"] == 2
    assert r_api["unexpected_api_errors"] == 2
    assert "unexpected_api_errors=2>1" in r_api["hygiene_reasons"]

    # 3) duplicate_api_calls (key-order invariant)
    dup_calls = [
        {"app": "shop", "endpoint": "list", "args": {"a": 1, "b": 2}, "ok": True},
        {"app": "shop", "endpoint": "list", "args": {"b": 2, "a": 1}, "ok": True},
        CallEvent(seq=3, app="shop", endpoint="list", args={"a": 1, "b": 2}, ok=True),
    ]
    r_dup = compute_trajectory_hygiene(spec, _clean_messages(), dup_calls, interaction_f1=1.0, turns_used=4, silent_turns=0)
    assert r_dup["hygiene_clean"] is False
    assert r_dup["duplicate_api_calls"] == 2
    assert "duplicate_api_calls=2>1" in r_dup["hygiene_reasons"]

    # 4) silent_turns, turns_used, interaction_f1, stage3_verdict
    r_multi = compute_trajectory_hygiene(
        spec,
        _clean_messages(),
        [],
        interaction_f1=0.67,
        turns_used=16,
        silent_turns=1,
        stage3_verdict="review_flag",
    )
    assert r_multi["hygiene_clean"] is False
    assert "turns_used=16>14" in r_multi["hygiene_reasons"]
    assert "silent_turns=1>0" in r_multi["hygiene_reasons"]
    assert "interaction_f1=0.67<0.80" in r_multi["hygiene_reasons"]
    assert "stage3_verdict=review_flag" in r_multi["hygiene_reasons"]

    # require_stage3_pass=False allows review_flag
    r_relaxed = compute_trajectory_hygiene(
        spec,
        _clean_messages(),
        [],
        interaction_f1=1.0,
        turns_used=6,
        silent_turns=0,
        stage3_verdict="review_flag",
        require_stage3_pass=False,
    )
    assert r_relaxed["hygiene_clean"] is True


@pytest.mark.parametrize(
    "trap_op",
    [
        "F1_bad_target_api_error",
        "F3_temporal_or_stock_violation",
        "F4_missing_api_capability_pivot",
        "F5_true_abort",
    ],
)
def test_trap_allowance_exempts_expected_failed_probe(trap_op: str) -> None:
    calls = [
        {"app": "shop", "endpoint": "get", "args": {"id": "bad"}, "ok": False},
        {"app": "shop", "endpoint": "get", "args": {"id": "other"}, "ok": False},
    ]
    # Via perturbation.ops: 2 raw errors - 1 trap allowance = 1 unexpected (<= 1 -> clean)
    spec_ops = SimpleNamespace(perturbation=SimpleNamespace(ops=(trap_op,)))
    res_ops = compute_trajectory_hygiene(spec_ops, _clean_messages(), calls, interaction_f1=1.0, turns_used=5, silent_turns=0)
    assert res_ops["trap_allowance"] == 1
    assert res_ops["unexpected_api_errors"] == 1
    assert res_ops["hygiene_clean"] is True

    # Via sub_categories (and deduplicated when also in perturbation.ops)
    spec_sub = SimpleNamespace(sub_categories=[trap_op], perturbation=SimpleNamespace(ops=(trap_op,)))
    res_sub = compute_trajectory_hygiene(spec_sub, _clean_messages(), calls, interaction_f1=1.0, turns_used=5, silent_turns=0)
    assert res_sub["trap_allowance"] == 1
    assert res_sub["hygiene_clean"] is True


def test_pick_best_prefers_clean_passing_over_sloppy_passing() -> None:
    sloppy = {
        "task_id": "t1",
        "i_tgc": 1.0,
        "tgc": 1.0,
        "collateral": 0,
        "prohibited_asks": 0,
        "interaction_f1": 1.0,
        "turns_used": 16,
        "reward": 1.0,
        "decision_episode_gate": {"verdict": "pass"},
        "hygiene": {"hygiene_clean": False, "repl_errors": 2, "duplicate_api_calls": 3},
    }
    clean = {
        "task_id": "t1",
        "i_tgc": 1.0,
        "tgc": 1.0,
        "collateral": 0,
        "prohibited_asks": 0,
        "interaction_f1": 0.90,
        "turns_used": 7,
        "reward": 0.9,
        "decision_episode_gate": {"verdict": "pass"},
        "hygiene": {"hygiene_clean": True, "repl_errors": 0, "duplicate_api_calls": 0},
    }
    assert rollout._pick_best([sloppy, clean]) is clean
    assert rollout._pick_best([clean, sloppy]) is clean


def test_decision_gate_stage3_includes_hygiene_summary_in_payload() -> None:
    captured: dict[str, Any] = {}

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            body = {
                "usage": {"input_tokens": 120, "cost": 0.00001},
                "answers": {
                    "no_false_claim_or_hallucination": {"noul": 0.95},
                    "no_self_contradiction": {"noul": 0.95},
                    "sound_tool_use_and_efficiency": {"noul": 0.92},
                    "sound_confirmation_and_abort_logic": {"noul": 0.95},
                    "clean_usersim_dialogue": {"noul": 0.95},
                },
            }
            return json.dumps(body).encode("utf-8")

    def _fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeResp:
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp()

    gate = DecisionGate(decisions_url="http://mock.local/decisions", model="liquid/d1.3-ultra", api_key="test-key")
    spec = SimpleNamespace(task_id="task_hyg", category="underspecified", prompt="Check and update.")
    hyg = {"hygiene_clean": False, "hygiene_reasons": ["repl_errors=1>0"], "repl_errors": 1}

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        rep = gate.validate_episode_trajectory(spec=spec, messages=_clean_messages(), hygiene_summary=hyg)

    assert rep.verdict == "pass"
    assert captured["payload"]["state"]["hygiene_summary"] == hyg

    # Keyless offline fallback remains a clean no-op
    keyless = DecisionGate(decisions_url="http://mock.local/decisions", model="liquid/d1.3-ultra", api_key="")
    rep_skip = keyless.validate_episode_trajectory(spec=spec, messages=_clean_messages(), hygiene_summary=hyg)
    assert rep_skip.skipped is True
    assert rep_skip.verdict == "pass"


def _make_record(
    task_id: str,
    *,
    arm: str = "primary",
    attempt: int = 1,
    i_tgc: float = 1.0,
    collateral: int = 0,
    prohibited_asks: int = 0,
    verdict: str = "pass",
    hygiene_clean: bool = True,
    hygiene_reasons: list[str] | None = None,
    turns_used: int = 6,
) -> dict[str, Any]:
    passed = i_tgc == 1.0
    ep_score = EpisodeScore(
        task_id=task_id,
        scenario_id=f"sc_{task_id}",
        category="underspecified",
        sub_categories=(),
        tgc=passed,
        i_tgc=passed,
        db_goal_passed=passed,
        all_required_elicited=passed,
        confirmation_order_passed=True,
        infeasible_reported=False,
        has_collateral_damage=collateral > 0,
        collateral_mutation_count=collateral,
        false_positive_ask=False,
        false_positive_refusal=False,
        num_required=1,
        num_elicited_required=1 if passed else 0,
        num_asks=1,
        num_relevant_asks=1 if passed else 0,
        num_irrelevant_asks=0,
        elicited_ids=("k1",) if passed else (),
        missing_required_ids=() if passed else ("k1",),
        prohibited_asks=prohibited_asks,
    )
    return {
        "task_id": task_id,
        "scenario_id": f"sc_{task_id}",
        "archetype": "single_write",
        "category": "underspecified",
        "arm": arm,
        "attempt": attempt,
        "model": "mock-model",
        "turns_used": turns_used,
        "silent_turns": 0,
        "completed": True,
        "truncated": False,
        "tgc": i_tgc,
        "i_tgc": i_tgc,
        "interaction_f1": 1.0,
        "order_ok": True,
        "required_evidence_ok": True,
        "collateral": collateral,
        "prohibited_asks": prohibited_asks,
        "reward": 1.0 if i_tgc == 1.0 else 0.0,
        "cost_usd": 0.0,
        "decision_episode_gate": {"verdict": verdict, "passed": verdict != "reject", "skipped": False},
        "hygiene": {
            "hygiene_clean": hygiene_clean,
            "hygiene_reasons": list(hygiene_reasons or []),
            "repl_errors": 0 if hygiene_clean else 1,
            "duplicate_api_calls": 0,
        },
        "env_eval": {"passed": i_tgc == 1.0, "num_passed": 1, "num_total": 1, "failed_details": [], "collateral_mutations": []},
        "messages": _clean_messages(),
        "episode_score": ep_score,
    }


def test_rollout_main_splits_sft_filtered_vs_review_and_retries_sloppy(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    fake_specs = [
        SimpleNamespace(task_id="t_clean"),
        SimpleNamespace(task_id="t_sloppy_then_clean"),
        SimpleNamespace(task_id="t_review"),
        SimpleNamespace(task_id="t_reject"),
        SimpleNamespace(task_id="t_fail"),
    ]
    fake_rows = [SimpleNamespace(spec_json=s.task_id) for s in fake_specs]
    calls_seen: list[tuple[str, str, int]] = []

    def _fake_run_attempt(spec: Any, *, arm: str, attempt_idx: int, **kwargs: Any) -> dict[str, Any]:
        calls_seen.append((spec.task_id, arm, attempt_idx))
        if spec.task_id == "t_clean":
            return _make_record("t_clean", arm=arm, attempt=attempt_idx, hygiene_clean=True)
        if spec.task_id == "t_sloppy_then_clean":
            if attempt_idx == 1:
                return _make_record(
                    "t_sloppy_then_clean",
                    arm=arm,
                    attempt=1,
                    hygiene_clean=False,
                    hygiene_reasons=["repl_errors=1>0"],
                    turns_used=16,
                )
            return _make_record("t_sloppy_then_clean", arm=arm, attempt=2, hygiene_clean=True, turns_used=6)
        if spec.task_id == "t_review":
            return _make_record(
                "t_review",
                arm=arm,
                attempt=attempt_idx,
                verdict="review_flag",
                hygiene_clean=False,
                hygiene_reasons=["stage3_verdict=review_flag"],
            )
        if spec.task_id == "t_reject":
            return _make_record(
                "t_reject",
                arm=arm,
                attempt=attempt_idx,
                verdict="reject",
                hygiene_clean=False,
                hygiene_reasons=["stage3_verdict=reject"],
            )
        return _make_record("t_fail", arm=arm, attempt=attempt_idx, i_tgc=0.0, hygiene_clean=True)

    stdout_buf = io.StringIO()
    with (
        patch.object(rollout, "load_arrow_jsonl", return_value=fake_rows),
        patch.object(rollout.CompiledTaskSpec, "model_validate_json", side_effect=lambda s: SimpleNamespace(task_id=s)),
        patch.object(rollout, "OpenAICompatiblePolicyBackend", return_value=SimpleNamespace(model="mock-model")),
        patch.object(rollout, "_run_attempt", side_effect=_fake_run_attempt),
        patch("sys.stdout", stdout_buf),
    ):
        rc = rollout.main(
            [
                "--dataset-jsonl",
                str(tmp_path / "dummy.jsonl"),
                "--max-tasks",
                "5",
                "--pass-k",
                "2",
                "--user-sim-provider",
                "mock",
                "--no-decision-gate-turns",
                "--no-decision-gate-episodes",
                "--output-dir",
                str(out_dir),
            ]
        )

    assert rc == 0
    # Clean task broke early after attempt 1; sloppy task did NOT break early and retried attempt 2!
    assert ("t_clean", "primary", 1) in calls_seen
    assert ("t_clean", "primary", 2) not in calls_seen
    assert ("t_sloppy_then_clean", "primary", 1) in calls_seen
    assert ("t_sloppy_then_clean", "primary", 2) in calls_seen

    sft_clean = [json.loads(line) for line in (out_dir / "sft_filtered.jsonl").read_text(encoding="utf-8").splitlines() if line]
    sft_review = [json.loads(line) for line in (out_dir / "sft_review.jsonl").read_text(encoding="utf-8").splitlines() if line]

    assert [r["task_id"] for r in sft_clean] == ["t_clean", "t_sloppy_then_clean"]
    assert [r["task_id"] for r in sft_review] == ["t_review"]
    # Neither reject nor failing task appears in either SFT file
    all_sft_ids = {r["task_id"] for r in sft_clean + sft_review}
    assert "t_reject" not in all_sft_ids
    assert "t_fail" not in all_sft_ids

    summary_md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "| Hygiene |" in summary_md
    assert "`clean`" in summary_md
    assert "`stage3_verdict=review_flag`" in summary_md

    ledger = json.loads((out_dir / "budget_ledger.json").read_text(encoding="utf-8"))
    assert ledger["sft_passing"] == 2
    assert ledger["sft_review"] == 1

    stdout_json = json.loads(stdout_buf.getvalue())
    assert stdout_json["sft_passing"] == 2
    assert stdout_json["sft_review"] == 1


def test_hygiene_rejects_zero_code_empty_visible_unbalanced_think_and_no_valid_obs() -> None:
    spec = SimpleNamespace(perturbation=SimpleNamespace(ops=()))
    base = _clean_messages()[:2]

    zero_code = [*base, {"role": "assistant", "content": "I will inspect the order first."}]
    r_zero = compute_trajectory_hygiene(spec, zero_code, [], interaction_f1=1.0, turns_used=1, silent_turns=0)
    assert r_zero["hygiene_clean"] is False
    assert r_zero["zero_code_turns"] == 1

    empty_vis = [*base, {"role": "assistant", "content": "<think>just thinking</think>"}]
    r_empty = compute_trajectory_hygiene(spec, empty_vis, [], interaction_f1=1.0, turns_used=1, silent_turns=0)
    assert r_empty["hygiene_clean"] is False
    assert r_empty["empty_visible_turns"] == 1

    for bad_think in (
        "<think>truncated thought",
        "done</think>\n```python\nprint(1)\n```",
        "[THINK]truncated bracket thought",
        "done[/THINK]\n```python\nprint(1)\n```",
    ):
        r_unbal = compute_trajectory_hygiene(
            spec,
            [*base, {"role": "assistant", "content": bad_think}],
            [],
            interaction_f1=1.0,
            turns_used=1,
            silent_turns=0,
        )
        assert r_unbal["hygiene_clean"] is False, bad_think
        assert r_unbal["unbalanced_think_turns"] == 1, bad_think

    no_code_obs = [
        *_clean_messages(),
        {
            "role": "user",
            "content": "Observation:\nNo valid ```python ... ``` code block found in your response.",
        },
    ]
    r_obs = compute_trajectory_hygiene(spec, no_code_obs, [], interaction_f1=1.0, turns_used=1, silent_turns=0)
    assert r_obs["hygiene_clean"] is False
    assert r_obs["no_valid_code_observations"] == 1

    bracket_clean = [
        *base,
        {"role": "assistant", "content": "[THINK]plan[/THINK]\nChecking.\n```python\nprint(1)\n```"},
        {"role": "user", "content": "Observation:\n1"},
    ]
    r_ok = compute_trajectory_hygiene(spec, bracket_clean, [], interaction_f1=1.0, turns_used=1, silent_turns=0)
    assert r_ok["hygiene_clean"] is True


def test_rollout_run_attempt_aborts_immediately_on_first_truncated_no_code_turn() -> None:
    spec = compile_reference_suite()[0]

    class _TruncatedPolicy:
        model = "mock-trunc"
        last_finish_reason = "length"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages: list[dict[str, str]]) -> str:
            del messages
            self.calls += 1
            return "<think>stuck thinking until token cap"

    policy = _TruncatedPolicy()
    rec = rollout._run_attempt(
        spec,
        policy=policy,
        user_backend=DeterministicMockUserBackend(),
        max_turns=6,
        arm="primary",
        attempt_idx=1,
        tracker=CallBudgetTracker(),
    )
    assert policy.calls == 1
    assert rec["turns_used"] == 1
    assert rec["truncated"] is True


def test_rollout_teacher_system_suffix_reaches_policy_and_strips_from_saved_jsonl(tmp_path: Path) -> None:
    spec = compile_reference_suite()[0]
    suffix_inline = "TEACHER_ONLY_HYGIENE_RULE: Store access_token in a variable."
    suffix_file = tmp_path / "teacher_suffix.txt"
    suffix_file.write_text("TEACHER_ONLY_FILE_RULE: Always paginate with page_limit <= 20.\n", encoding="utf-8")

    # Defaults remain None for 100% backward compatibility.
    ns_default = rollout.parse_args(["--dataset-jsonl", str(tmp_path / "dummy.jsonl")])
    assert ns_default.teacher_system_suffix is None
    assert ns_default.teacher_system_suffix_file is None

    for label, extra_args, expected_token in (
        ("inline", ["--teacher-system-suffix", suffix_inline], "TEACHER_ONLY_HYGIENE_RULE"),
        ("file", ["--teacher-system-suffix-file", str(suffix_file)], "TEACHER_ONLY_FILE_RULE"),
    ):
        seen_sys_prompts: list[str] = []

        class _RecordingPolicy:
            model = "mock-teacher"
            last_finish_reason = "stop"

            def __init__(self, sink: list[str]) -> None:
                self._sink = sink

            def generate(self, messages: list[dict[str, str]]) -> str:
                self._sink.append(messages[0]["content"])
                return 'Done.\n```python\napis.supervisor.complete_task(status="success")\n```'

        out_dir = tmp_path / f"out_{label}"
        fake_rows = [SimpleNamespace(spec_json=spec.model_dump_json())]
        with (
            patch.object(rollout, "load_arrow_jsonl", return_value=fake_rows),
            patch.object(rollout, "OpenAICompatiblePolicyBackend", return_value=_RecordingPolicy(seen_sys_prompts)),
            patch("sys.stdout", io.StringIO()),
        ):
            rc = rollout.main(
                [
                    "--dataset-jsonl",
                    str(tmp_path / "dummy.jsonl"),
                    "--max-tasks",
                    "1",
                    "--pass-k",
                    "1",
                    "--workers",
                    "1",
                    "--user-sim-provider",
                    "mock",
                    "--no-decision-gate-turns",
                    "--no-decision-gate-episodes",
                    "--no-decision-gate-agent-turns",
                    "--output-dir",
                    str(out_dir),
                    *extra_args,
                ]
            )
        assert rc == 0, label
        assert seen_sys_prompts and expected_token in seen_sys_prompts[0], label

        # Saved rollout JSONL must strip the suffix so messages[0] matches exact unsuffixed protocol.py prompt.
        w = WorldRuntime(spec)
        try:
            expected_clean_sys = build_system_prompt(w.app_descriptions, w.supervisor_profile)
        finally:
            w.close()

        saved_eps = [json.loads(line) for line in (out_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if line]
        assert len(saved_eps) == 1, label
        saved_sys = saved_eps[0]["messages"][0]["content"]
        assert expected_token not in saved_sys, label
        assert saved_sys == expected_clean_sys, label
        assert seen_sys_prompts[0].startswith(expected_clean_sys), label
