"""Offline unit tests for scale-readiness-v6 deliverables ($0 external API spend)."""

from __future__ import annotations

import concurrent.futures
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from projects.appworld_ul.compiler.runtime import compiled_spec_to_perturbed_task_spec
from projects.appworld_ul.halo_env import AppWorldULSyntheticEnvironment, resolve_user_sim_backend
from projects.appworld_ul.metrics.hygiene import compute_trajectory_hygiene
from projects.appworld_ul.metrics.scoring import EpisodeScore
from projects.appworld_ul.scripts import format_sft, rollout
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite
from projects.appworld_ul.user_sim.simulator import LocalVLLMUserBackend, OpenAICompatibleUserBackend


def _single_block_msgs() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are an assistant."},
        {"role": "user", "content": "Update order 42."},
        {"role": "assistant", "content": "Checking order.\n```python\nprint(apis.shop.get(id=42))\n```"},
        {"role": "user", "content": "Observation:\n{'id': 42}"},
    ]


def test_hygiene_multi_block_code_guard_and_rollout_flag() -> None:
    spec = SimpleNamespace(perturbation=SimpleNamespace(ops=()))

    # Single block per turn passes cleanly.
    clean = compute_trajectory_hygiene(spec, _single_block_msgs(), [], interaction_f1=1.0, turns_used=3, silent_turns=0)
    assert clean["hygiene_clean"] is True
    assert clean["multi_block_turns"] == 0
    assert clean["max_code_blocks_in_turn"] == 1

    # 2-block turn is rejected with max_code_blocks_per_turn=1.
    two_block = [
        *_single_block_msgs()[:2],
        {
            "role": "assistant",
            "content": "Step 1\n```python\nprint(1)\n```\nFake obs\n```python\nprint(2)\n```",
        },
    ]
    res2 = compute_trajectory_hygiene(spec, two_block, [], interaction_f1=1.0, turns_used=2, silent_turns=0)
    assert res2["hygiene_clean"] is False
    assert res2["multi_block_turns"] == 1
    assert res2["max_code_blocks_in_turn"] == 2
    assert "multi_block_turns=1>0(max=2>1)" in res2["hygiene_reasons"]

    # GLM-style 17-block Turn-1 roleplay hallucination is rejected.
    blocks_17 = "\n".join(f"M: step {i}\n```python\nprint({i})\n```\nN: fake obs {i}" for i in range(17))
    msgs_17 = [*_single_block_msgs()[:2], {"role": "assistant", "content": blocks_17}]
    res17 = compute_trajectory_hygiene(spec, msgs_17, [], interaction_f1=1.0, turns_used=1, silent_turns=0)
    assert res17["hygiene_clean"] is False
    assert res17["multi_block_turns"] == 1
    assert res17["max_code_blocks_in_turn"] == 17
    assert "multi_block_turns=1>0(max=17>1)" in res17["hygiene_reasons"]

    # Relaxing max_code_blocks_per_turn=2 allows the 2-block turn.
    res2_relaxed = compute_trajectory_hygiene(
        spec, two_block, [], interaction_f1=1.0, turns_used=2, silent_turns=0, max_code_blocks_per_turn=2
    )
    assert res2_relaxed["hygiene_clean"] is True
    assert res2_relaxed["multi_block_turns"] == 0

    # CLI flag wiring in rollout.py
    parsed = rollout.parse_args(["--dataset-jsonl", "dummy.jsonl", "--max-sft-code-blocks-per-turn", "2", "--workers", "4", "--resume"])
    assert parsed.max_sft_code_blocks_per_turn == 2
    assert parsed.workers == 4
    assert parsed.resume is True
    assert rollout._hygiene_kwargs_from_args(parsed)["max_code_blocks_per_turn"] == 2


def _make_rollout_rec(
    task_id: str,
    *,
    arm: str = "primary",
    attempt: int = 1,
    i_tgc: float = 1.0,
    hygiene_clean: bool = True,
    verdict: str = "pass",
) -> dict[str, Any]:
    passed = i_tgc == 1.0
    ep = EpisodeScore(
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
        has_collateral_damage=False,
        collateral_mutation_count=0,
        false_positive_ask=False,
        false_positive_refusal=False,
        num_required=1,
        num_elicited_required=1 if passed else 0,
        num_asks=1,
        num_relevant_asks=1 if passed else 0,
        num_irrelevant_asks=0,
        elicited_ids=("k1",) if passed else (),
        missing_required_ids=() if passed else ("k1",),
    )
    return {
        "task_id": task_id,
        "world_id": f"world_{task_id}",
        "scenario_id": f"sc_{task_id}",
        "archetype": "single_write",
        "category": "underspecified",
        "arm": arm,
        "attempt": attempt,
        "model": "mock-model",
        "turns_used": 4,
        "silent_turns": 0,
        "completed": True,
        "truncated": False,
        "tgc": i_tgc,
        "i_tgc": i_tgc,
        "interaction_f1": 1.0 if passed else 0.0,
        "order_ok": True,
        "required_evidence_ok": True,
        "collateral": 0,
        "prohibited_asks": 0,
        "reward": 1.0 if passed else 0.0,
        "cost_usd": 0.0,
        "decision_episode_gate": {"verdict": verdict, "passed": verdict != "reject", "skipped": False},
        "hygiene": {
            "hygiene_clean": hygiene_clean,
            "hygiene_reasons": [] if hygiene_clean else ["multi_block_turns=1>0(max=2>1)"],
            "repl_errors": 0,
            "multi_block_turns": 0 if hygiene_clean else 1,
            "max_code_blocks_in_turn": 1 if hygiene_clean else 2,
            "duplicate_api_calls": 0,
        },
        "env_eval": {"passed": passed, "num_passed": 1, "num_total": 1, "failed_details": [], "collateral_mutations": []},
        "messages": _single_block_msgs(),
        "episode_score": ep,
    }


def test_rollout_parallel_workers_and_resume_checkpointing(tmp_path: Path) -> None:
    out_dir = tmp_path / "rollout_out"
    task_ids = [f"t_{i}" for i in range(6)]
    fake_rows = [SimpleNamespace(spec_json=tid) for tid in task_ids]
    calls_lock = threading.Lock()
    calls_run1: list[tuple[str, str, int]] = []

    def _run1(spec: Any, *, arm: str, attempt_idx: int, **kwargs: Any) -> dict[str, Any]:
        with calls_lock:
            calls_run1.append((spec.task_id, arm, attempt_idx))
        if spec.task_id in {"t_0", "t_1", "t_2"}:
            return _make_rollout_rec(spec.task_id, arm=arm, attempt=attempt_idx, i_tgc=1.0, hygiene_clean=True)
        if spec.task_id == "t_3":
            # Sloppy pass on primary -> goes to sft_review unless escalated.
            return _make_rollout_rec(spec.task_id, arm=arm, attempt=attempt_idx, i_tgc=1.0, hygiene_clean=False)
        # t_4, t_5 fail on run1 primary.
        return _make_rollout_rec(spec.task_id, arm=arm, attempt=attempt_idx, i_tgc=0.0, hygiene_clean=True)

    with (
        patch.object(rollout, "load_arrow_jsonl", return_value=fake_rows),
        patch.object(rollout.CompiledTaskSpec, "model_validate_json", side_effect=lambda s: SimpleNamespace(task_id=s)),
        patch.object(rollout, "OpenAICompatiblePolicyBackend", return_value=SimpleNamespace(model="mock-model")),
        patch.object(rollout, "_run_attempt", side_effect=_run1),
        patch("sys.stdout", io.StringIO()),
    ):
        rc1 = rollout.main(
            [
                "--dataset-jsonl",
                str(tmp_path / "dummy.jsonl"),
                "--max-tasks",
                "6",
                "--pass-k",
                "1",
                "--steering-retries",
                "0",
                "--workers",
                "4",
                "--user-sim-provider",
                "mock",
                "--no-decision-gate-turns",
                "--no-decision-gate-episodes",
                "--output-dir",
                str(out_dir),
            ]
        )
    assert rc1 == 0
    assert (out_dir / "attempts_checkpoint.jsonl").is_file()
    ckpt_lines = [json.loads(ln) for ln in (out_dir / "attempts_checkpoint.jsonl").read_text(encoding="utf-8").splitlines() if ln]
    assert len(ckpt_lines) == 6
    eps1 = [json.loads(ln) for ln in (out_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if ln]
    assert [r["task_id"] for r in eps1] == task_ids  # deterministic ordering despite 4 workers!
    assert "episode_score" not in eps1[0] and "episode_score_dict" not in eps1[0]

    # Run 2: --resume with --pass-k 2 and --escalate-model; t_0..t_2 must be skipped completely!
    calls_run2: list[tuple[str, str, int]] = []

    def _run2(spec: Any, *, arm: str, attempt_idx: int, **kwargs: Any) -> dict[str, Any]:
        with calls_lock:
            calls_run2.append((spec.task_id, arm, attempt_idx))
        if spec.task_id == "t_4" and arm == "primary" and attempt_idx == 2:
            return _make_rollout_rec(spec.task_id, arm=arm, attempt=attempt_idx, i_tgc=1.0, hygiene_clean=True)
        if arm == "escalate":
            return _make_rollout_rec(spec.task_id, arm=arm, attempt=attempt_idx, i_tgc=1.0, hygiene_clean=True)
        return _make_rollout_rec(spec.task_id, arm=arm, attempt=attempt_idx, i_tgc=0.0, hygiene_clean=True)

    stdout2 = io.StringIO()
    with (
        patch.object(rollout, "load_arrow_jsonl", return_value=fake_rows),
        patch.object(rollout.CompiledTaskSpec, "model_validate_json", side_effect=lambda s: SimpleNamespace(task_id=s)),
        patch.object(rollout, "OpenAICompatiblePolicyBackend", return_value=SimpleNamespace(model="mock-model")),
        patch.object(rollout, "_run_attempt", side_effect=_run2),
        patch("sys.stdout", stdout2),
    ):
        rc2 = rollout.main(
            [
                "--dataset-jsonl",
                str(tmp_path / "dummy.jsonl"),
                "--max-tasks",
                "6",
                "--pass-k",
                "2",
                "--steering-retries",
                "0",
                "--workers",
                "4",
                "--resume",
                "--escalate-model",
                "mock-strong",
                "--user-sim-provider",
                "mock",
                "--no-decision-gate-turns",
                "--no-decision-gate-episodes",
                "--output-dir",
                str(out_dir),
            ]
        )
    assert rc2 == 0
    called_tids = {tid for tid, _, _ in calls_run2}
    # Clean tasks from run1 were skipped completely!
    assert not (called_tids & {"t_0", "t_1", "t_2"})
    # Primary attempt 1 was skipped for t_3, t_4, t_5; primary attempt 2 ran for them.
    assert ("t_4", "primary", 1) not in calls_run2
    assert ("t_4", "primary", 2) in calls_run2
    # t_4 succeeded cleanly on attempt 2 so it did NOT escalate; t_3 and t_5 escalated.
    assert ("t_4", "escalate", 1) not in calls_run2
    assert ("t_3", "escalate", 1) in calls_run2
    assert ("t_5", "escalate", 1) in calls_run2

    sft_rows = [json.loads(ln) for ln in (out_dir / "sft_filtered.jsonl").read_text(encoding="utf-8").splitlines() if ln]
    assert [r["task_id"] for r in sft_rows] == task_ids
    summary2 = json.loads(stdout2.getvalue())
    assert summary2["sft_passing"] == 6
    assert summary2["aggregate"]["i_tgc"] == pytest.approx(1.0)


def test_usersim_stage2_counters_thread_safe() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    u_task = next(t for t in tasks if t.category == "underspecified")
    spec = compiled_spec_to_perturbed_task_spec(u_task)
    first_item = spec.knowledge_set[0]
    ev_tokens = " ".join(first_item.required_evidence_tokens)

    class _FakeGate:
        available = True

        def validate_usersim_turn(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                passed=False,
                skipped=False,
                failed_checks=("in_character_human_voice",),
                checks={},
                cost_usd=0.0,
                failure_guidance=lambda: ["stay in character"],
            )

    backend = OpenAICompatibleUserBackend(
        base_url="http://127.0.0.1:9/v1",
        model="mock",
        api_key="EMPTY",
        decision_gate=_FakeGate(),  # type: ignore[arg-type]
    )
    fake_reply = SimpleNamespace(
        content=json.dumps(
            {
                "matched_item_ids": [first_item.item_id],
                "matched_rule_ids": [],
                "out_of_scope": False,
                "response": first_item.answer,
            }
        )
    )
    with (
        patch.object(backend._client, "complete", return_value=fake_reply),
        concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool,
    ):
        futs = [pool.submit(backend.respond, f"Which target? {ev_tokens}", spec, frozenset()) for _ in range(32)]
        for f in futs:
            f.result()
    assert backend.stage2_checked == 32
    assert backend.stage2_retries == 32


def test_format_sft_dedup_hygiene_cap_holdout_replay_and_token_warn(tmp_path: Path) -> None:
    in_path = tmp_path / "sft_filtered.jsonl"
    replay_path = tmp_path / "replay.jsonl"
    excl_path = tmp_path / "heldout_eval.jsonl"
    out_path = tmp_path / "train_halo.jsonl"
    holdout_path = tmp_path / "holdout_halo.jsonl"
    meta_path = tmp_path / "meta.jsonl"
    summary_path = tmp_path / "summary.json"

    # Excluded world file
    excl_path.write_text(json.dumps({"task_id": "eval_1", "world_id": "w_excluded"}) + "\n", encoding="utf-8")

    ul_rows: list[dict[str, Any]] = []
    # Duplicate task_id: lower quality vs higher quality clean
    ul_rows.append(
        {
            "task_id": "t_dup",
            "world_id": "w1",
            "category": "underspecified",
            "archetype": "single_write",
            "reward": 0.5,
            "turns_used": 10,
            "interaction_f1": 0.8,
            "hygiene": {"hygiene_clean": False},
            "messages": _single_block_msgs(),
        }
    )
    ul_rows.append(
        {
            "task_id": "t_dup",
            "world_id": "w1",
            "category": "underspecified",
            "archetype": "single_write",
            "reward": 1.0,
            "turns_used": 4,
            "interaction_f1": 1.0,
            "hygiene": {"hygiene_clean": True},
            "messages": [
                {"role": "user", "content": "Best dup prompt"},
                {"role": "assistant", "content": "```python\nprint('best')\n```"},
            ],
        }
    )
    # Multi-block row that should be rejected by format_sft
    ul_rows.append(
        {
            "task_id": "t_multiblock",
            "world_id": "w1",
            "category": "underspecified",
            "messages": [
                {"role": "user", "content": "Do X"},
                {"role": "assistant", "content": "```python\nprint(1)\n```\n```python\nprint(2)\n```"},
            ],
        }
    )
    # Excluded world row
    ul_rows.append(
        {
            "task_id": "t_excl",
            "world_id": "w_excluded",
            "category": "confirmation",
            "messages": _single_block_msgs(),
        }
    )
    # 10 non-normal rows across worlds w1..w5 (including one very long row for --warn-max-tokens)
    for i in range(10):
        wid = f"w{(i % 5) + 1}"
        msgs = _single_block_msgs()
        if i == 0:
            msgs = [{"role": "user", "content": "x" * 400}, {"role": "assistant", "content": "```python\nprint('ok')\n```"}]
        ul_rows.append(
            {
                "task_id": f"t_ul_{i}",
                "world_id": wid,
                "category": "confirmation" if i % 2 == 0 else "infeasible",
                "archetype": "single_write",
                "reward": 1.0,
                "turns_used": 4,
                "interaction_f1": 1.0,
                "messages": msgs,
            }
        )
    # 8 normal rows across w1..w5 (so normal cap of 0.20 must downsample them)
    for i in range(8):
        ul_rows.append(
            {
                "task_id": f"t_norm_{i}",
                "world_id": f"w{(i % 5) + 1}",
                "category": "normal",
                "archetype": "single_write",
                "reward": 1.0,
                "turns_used": 3,
                "interaction_f1": 1.0,
                "messages": _single_block_msgs(),
            }
        )
    in_path.write_text("\n".join(json.dumps(r) for r in ul_rows) + "\n", encoding="utf-8")

    # General replay JSONL using ShareGPT 'conversations' with human/gpt aliases
    replay_rows = [
        {
            "id": f"rep_{i}",
            "conversations": [
                {"from": "human", "value": f"Explain concept {i}."},
                {"from": "gpt", "value": f"Concept {i} is explained clearly."},
            ],
        }
        for i in range(10)
    ]
    replay_path.write_text("\n".join(json.dumps(r) for r in replay_rows) + "\n", encoding="utf-8")

    stdout_buf = io.StringIO()
    with patch("sys.stdout", stdout_buf):
        rc = format_sft.main(
            [
                "--input-jsonl",
                str(in_path),
                "--output-jsonl",
                str(out_path),
                "--conversation-field",
                "prompt",
                "--exclude-worlds-from-jsonl",
                str(excl_path),
                "--holdout-world-fraction",
                "0.20",
                "--holdout-out",
                str(holdout_path),
                "--max-normal-ratio",
                "0.20",
                "--general-replay-jsonl",
                str(replay_path),
                "--replay-ratio",
                "0.25",
                "--warn-max-tokens",
                "100",
                "--seed",
                "42",
                "--metadata-out",
                str(meta_path),
                "--summary-out",
                str(summary_path),
            ]
        )
    assert rc == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["dropped_reasons"]["excluded_world_id"] == 1
    assert summary["dropped_reasons"]["ul:multi_block_assistant_turn"] == 1
    assert summary["holdout_rows"] > 0
    # 0 world overlap between train and holdout
    assert not (set(summary["train_world_ids"]) & set(summary["holdout_world_ids"]))
    # Normal ratio cap <= 0.20 among train UL rows
    train_norm = summary["train_by_category"].get("normal", 0)
    assert train_norm / summary["train_ul_rows"] <= 0.20 + 1e-9
    assert summary["normal_dropped_by_cap"] > 0
    # General replay mixed in
    assert summary["train_replay_rows"] > 0
    # Token length warning reported
    assert summary["exceeds_warn_max_tokens_count"] >= 1

    # Strict Halo schema uniformity: ONLY {"prompt": [{"role": str, "content": str}, ...]}
    for path in (out_path, holdout_path):
        lines = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln]
        assert lines
        for row in lines:
            assert list(row.keys()) == ["prompt"]
            assert isinstance(row["prompt"], list) and row["prompt"]
            for msg in row["prompt"]:
                assert set(msg.keys()) == {"role", "content"}
                assert msg["role"] in {"system", "user", "assistant"}
                assert isinstance(msg["content"], str) and msg["content"].strip()

    # Metadata sidecar exists and matches train + holdout count
    meta_rows = [json.loads(ln) for ln in meta_path.read_text(encoding="utf-8").splitlines() if ln]
    assert len(meta_rows) == summary["train_rows"] + summary["holdout_rows"]


def test_format_sft_keeps_multi_block_general_replay_but_rejects_multi_block_ul(tmp_path: Path) -> None:
    in_path = tmp_path / "ul.jsonl"
    replay_path = tmp_path / "replay.jsonl"
    out_path = tmp_path / "out.jsonl"
    summary_path = tmp_path / "summary.json"

    two_block_assistant = "Example 1:\n```python\nprint('a')\n```\nExample 2:\n```python\nprint('b')\n```"
    ul_rows = [
        {
            "task_id": "ul_clean",
            "world_id": "w1",
            "category": "underspecified",
            "messages": _single_block_msgs(),
        },
        {
            "task_id": "ul_multiblock",
            "world_id": "w1",
            "category": "underspecified",
            "messages": [
                {"role": "user", "content": "Run two things"},
                {"role": "assistant", "content": two_block_assistant},
            ],
        },
    ]
    replay_rows = [
        {
            "id": "tutorial_multi_snippet",
            "messages": [
                {"role": "user", "content": "Show two Python print examples."},
                {"role": "assistant", "content": two_block_assistant},
            ],
        }
    ]
    in_path.write_text("\n".join(json.dumps(r) for r in ul_rows) + "\n", encoding="utf-8")
    replay_path.write_text("\n".join(json.dumps(r) for r in replay_rows) + "\n", encoding="utf-8")

    with patch("sys.stdout", io.StringIO()):
        rc = format_sft.main(
            [
                "--input-jsonl",
                str(in_path),
                "--output-jsonl",
                str(out_path),
                "--general-replay-jsonl",
                str(replay_path),
                "--replay-ratio",
                "0.50",
                "--summary-out",
                str(summary_path),
            ]
        )
    assert rc == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["train_ul_rows"] == 1
    assert summary["train_replay_rows"] == 1
    assert summary["dropped_reasons"].get("ul:multi_block_assistant_turn") == 1
    assert "replay:multi_block_assistant_turn" not in summary["dropped_reasons"]

    out_rows = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln]
    assert len(out_rows) == 2
    assert any(
        any(m["content"] == two_block_assistant for m in row["prompt"])
        for row in out_rows
    )


def test_halo_env_live_http_usersim_via_kwargs_and_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    u_task = next(t for t in tasks if t.category == "underspecified")
    first_item = compiled_spec_to_perturbed_task_spec(u_task).knowledge_set[0]

    # Default with no kwargs or env vars preserves None -> DeterministicMockUserBackend back-compat.
    for var in (
        "APPWORLD_UL_USER_SIM_MODE",
        "APPWORLD_UL_USER_SIM_URL",
        "APPWORLD_UL_USER_SIM_MODEL",
        "APPWORLD_UL_USER_SIM_PROVIDER",
        "APPWORLD_UL_USER_SIM_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    assert resolve_user_sim_backend() is None

    hits: list[dict[str, Any]] = []

    class _MockUserSimHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            hits.append(body)
            reply = {
                "matched_item_ids": [first_item.item_id],
                "matched_rule_ids": [],
                "out_of_scope": False,
                "response": first_item.answer,
            }
            payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": json.dumps(reply)}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockUserSimHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}/v1"

        ev_hint = " ".join(first_item.required_evidence_tokens)
        q_code = f"```python\nprint(apis.supervisor.ask_user({f'Could you clarify between {ev_hint}?'!r}))\n```"

        # (a) Instantiation via environment_kwargs (mode inferred as local_vllm from base_url)
        env_kwargs = AppWorldULSyntheticEnvironment(
            max_turns=4,
            user_sim_base_url=base_url,
            user_sim_model="mock-local-usersim",
        )
        assert isinstance(env_kwargs._driver.user_sim_backend, LocalVLLMUserBackend)
        ids_a, _ = env_kwargs.reset([u_task.prompt], [{"spec_json": u_task.model_dump_json()}])
        step_a = env_kwargs.step(ids_a, [q_code], [{}])[0]
        assert first_item.answer in step_a.observation[-1]["content"]
        assert len(hits) == 1
        assert hits[0]["model"] == "mock-local-usersim"
        env_kwargs.cleanup(ids_a)

        # (b) Instantiation via APPWORLD_UL_USER_SIM_* env vars (openai_compatible)
        monkeypatch.setenv("APPWORLD_UL_USER_SIM_MODE", "openai_compatible")
        monkeypatch.setenv("APPWORLD_UL_USER_SIM_URL", base_url)
        monkeypatch.setenv("APPWORLD_UL_USER_SIM_MODEL", "mock-env-usersim")
        monkeypatch.setenv("APPWORLD_UL_USER_SIM_API_KEY", "EMPTY")
        env_from_vars = AppWorldULSyntheticEnvironment(max_turns=4)
        assert isinstance(env_from_vars._driver.user_sim_backend, OpenAICompatibleUserBackend)
        ids_b, _ = env_from_vars.reset([u_task.prompt], [{"spec_json": u_task.model_dump_json()}])
        step_b = env_from_vars.step(ids_b, [q_code], [{}])[0]
        assert first_item.answer in step_b.observation[-1]["content"]
        assert len(hits) == 2
        assert hits[1]["model"] == "mock-env-usersim"
        env_from_vars.cleanup(ids_b)
    finally:
        server.shutdown()
        server.server_close()
