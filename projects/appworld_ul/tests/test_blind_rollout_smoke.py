"""Offline tests for blind rollout smoke runner, config-driven policy failover, and budget persistence."""

import io
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from projects.appworld_ul.appworld_ul.perturbations import build_appworld_ul_task
from projects.appworld_ul.compiler.providers import BudgetExceededError, CallBudgetTracker, resolve_provider_config
from projects.appworld_ul.metrics.scoring import EpisodeScore
from projects.appworld_ul.scaffold.repl import EnvironmentEvalResult, EpisodeTrace
from projects.appworld_ul.scaffold.runner import OpenAICompatiblePolicyBackend
from projects.appworld_ul.scripts import run_blind_rollout_smoke as smoke
from projects.appworld_ul.tests.conftest import make_isolated_appworld_root


class _MockHTTPResponse:
    def __init__(self, body: dict[str, Any]) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_MockHTTPResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def test_blind_roles_resolve_across_providers() -> None:
    for provider in ("nebius", "jarvislabs", "local_vllm"):
        for role in ("blind_teacher", "open_baseline"):
            cfg = resolve_provider_config(role, provider=provider, require_api_key=False)
            assert cfg.model
            assert cfg.base_url.endswith("/v1")
            assert cfg.max_tokens == (1536 if provider != "local_vllm" else 1536)


def test_policy_backend_budget_failover_and_request_extra_strip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sec_dir = tmp_path / "secrets"
    sec_dir.mkdir()
    (sec_dir / "nebius.key").write_text("nb-secret-policy-111\n", encoding="utf-8")
    (sec_dir / "jarvislabs.key").write_text("jl-secret-policy-222\n", encoding="utf-8")
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    monkeypatch.delenv("JARVISLABS_API_KEY", raising=False)

    budget = CallBudgetTracker(max_calls=5, max_total_tokens=100_000, max_cost_usd=0.50)
    seen_payloads: list[dict[str, Any]] = []
    seen_urls: list[str] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _MockHTTPResponse:
        del timeout
        seen_urls.append(req.full_url)
        payload = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(payload)
        if len(seen_urls) == 1:
            # Simulate 400 on provider request_extra key -> must strip and retry same provider.
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=400,
                msg="Bad Request",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "unsupported chat_template_kwargs"}'),
            )
        if len(seen_urls) == 2:
            # Simulate 402 billing failure -> failover to jarvislabs.
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=402,
                msg="Payment Required",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "insufficient_quota for nb-secret-policy-111"}'),
            )
        return _MockHTTPResponse(
            {
                "usage": {"prompt_tokens": 40, "completion_tokens": 15},
                "choices": [{"message": {"role": "assistant", "content": "```python\nprint(1)\n```"}}],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    policy = OpenAICompatiblePolicyBackend(
        role="open_baseline",
        provider="nebius",
        secrets_dir=sec_dir,
        budget=budget,
        stage_name="smoke:policy",
        max_retries=0,
        require_api_key=True,
    )
    out = policy.generate([{"role": "user", "content": "hi"}])
    assert "print(1)" in out
    assert "chat_template_kwargs" in seen_payloads[0]
    assert "chat_template_kwargs" not in seen_payloads[1]
    assert policy.provider == "jarvislabs"
    assert len(policy.failover_events) == 1
    assert "nb-secret-policy-111" not in json.dumps(policy.failover_events)
    assert budget.calls == 1
    assert budget.total_tokens == 55

    # Explicit base_url local mode stays keyless and does not inject cloud request_extra.
    local_policy = OpenAICompatiblePolicyBackend(base_url="http://localhost:8000/v1", model="local-test")
    assert local_policy.provider == "local_vllm"
    assert local_policy.request_extra == {}
    assert local_policy.fallback_provider is None


def test_smoke_ledger_reward_summary_and_try_finally_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify train split rejection & dev preset validity on isolated AppWorld root.
    isolated = make_isolated_appworld_root(tmp_path)
    for base_id, cat in smoke.ARM_B_DEV_12_SPECS:
        spec = build_appworld_ul_task(base_id, cat, split="dev", data_root=isolated, seed=42)
        assert spec.split == "dev"

    # 2. Verify ledger accounting & summary aggregation.
    ledger_path = tmp_path / "out" / "budget_ledger.json"
    ledger = smoke.load_budget_ledger(ledger_path, reset=True)
    tracker = smoke.make_tracker_from_ledger(ledger, max_calls=10, max_total_tokens=10_000, max_cost_usd=0.50)
    start_sum = tracker.summary()
    tracker.record_usage(stage="arm1:policy", model="m1", prompt_tokens=100, completion_tokens=50)
    delta = smoke.update_ledger_from_tracker(
        ledger,
        arm="arm1",
        run_meta={"suite": "appworld_dev"},
        tracker=tracker,
        start_summary=start_sum,
    )
    assert delta["calls"] == 1
    assert ledger["cumulative"]["total_tokens"] == 150

    ep_score = EpisodeScore(
        task_id="t1",
        scenario_id="s1",
        category="normal",
        sub_categories=("normal",),
        tgc=True,
        i_tgc=True,
        db_goal_passed=True,
        all_required_elicited=True,
        confirmation_order_passed=True,
        infeasible_reported=False,
        has_collateral_damage=False,
        collateral_mutation_count=0,
        false_positive_ask=False,
        false_positive_refusal=False,
        num_required=0,
        num_elicited_required=0,
        num_asks=0,
        num_relevant_asks=0,
        num_irrelevant_asks=0,
        elicited_ids=(),
        missing_required_ids=(),
    )
    trace = EpisodeTrace()
    trace.record_api_call(app="spotify", endpoint="show_profile", kwargs_keys=(), is_mutating=False, succeeded=True)
    trace.record_completion(status="success", answer="ok")
    spec0 = build_appworld_ul_task("50e1ac9_1", "normal", split="dev", data_root=isolated, seed=42)
    reward = smoke.compute_appworld_episode_reward(
        spec0,
        trace,
        EnvironmentEvalResult(passed=True, num_passed=1, num_total=1),
        ep_score,
    )
    assert reward == pytest.approx(1.45)

    # 3. Verify try...finally persistence when BudgetExceededError trips after 1st episode on CLI run.
    sec_dir = tmp_path / "sec"
    sec_dir.mkdir()
    (sec_dir / "nebius.key").write_text("nb-test-secret\n", encoding="utf-8")
    out_dir = tmp_path / "smoke_out"

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _MockHTTPResponse:
        del req, timeout
        return _MockHTTPResponse(
            {
                "usage": {"prompt_tokens": 500, "completion_tokens": 100},
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "```python\napis.supervisor.complete_task(status='fail', explanation='blocked')\n```",
                        }
                    }
                ],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_blind_rollout_smoke.py",
            "--arm",
            "budget_test",
            "--suite",
            "appworld_dev",
            "--split",
            "dev",
            "--policy-role",
            "open_baseline",
            "--provider",
            "nebius",
            "--secrets-dir",
            str(sec_dir),
            "--appworld-data-root",
            str(isolated),
            "--task-ids",
            "50e1ac9_1:infeasible,37a8675_1:normal",
            "--max-calls",
            "1",
            "--max-cost-usd",
            "0.50",
            "--out-dir",
            str(out_dir),
            "--reset-ledger",
        ],
    )
    smoke.main()

    saved_ledger = json.loads((out_dir / "budget_ledger.json").read_text(encoding="utf-8"))
    saved_summary = json.loads((out_dir / "budget_test_summary.json").read_text(encoding="utf-8"))
    saved_episodes = (out_dir / "budget_test_episodes.jsonl").read_text(encoding="utf-8").splitlines()
    assert saved_ledger["cumulative"]["calls"] == 1
    assert saved_summary["meta"]["budget_stopped"] is True
    assert saved_summary["meta"]["episodes_completed"] == 1
    assert len(saved_episodes) == 1
    with pytest.raises(BudgetExceededError):
        t2 = smoke.make_tracker_from_ledger(saved_ledger, max_calls=1, max_total_tokens=10_000, max_cost_usd=0.50)
        t2.check_before_call(stage="next", model="m")
