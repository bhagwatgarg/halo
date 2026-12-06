"""The user-simulator comparison: metrics over the tasks both rollouts hold, ledger-shared cost, seeded pairs."""

from __future__ import annotations

import json
from pathlib import Path

from projects.appworld_ul.scripts import compare_user_sims


def _rollout(root: Path, provider: str, model: str, rows: list[tuple[str, str, bool]], usd: float) -> Path:
    root.mkdir(parents=True)
    results = []
    for task, category, solved in rows:
        msgs = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": f"do {task}"},
            {"role": "assistant", "content": "```python\napis.supervisor.ask_user('which one?')\n```"},
            {"role": "user", "content": "Observation:\nthe blue one"},
        ]
        results.append(
            {
                "task_id": task,
                "category": category,
                "i_tgc": float(solved),
                "tgc": float(solved),
                "collateral": 0,
                "prohibited_asks": 0,
                "hygiene": {"hygiene_clean": True},
                "messages": msgs,
            }
        )
    (root / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "cached_tokens": 0}
    traces = [
        {"stage": "user_sim", "provider": provider, "model": model, "usage": usage, "task_id": rows[0][0]},
        {
            "stage": "USERSIM_STAGE2_GATE",
            "task_id": rows[0][0],
            "passed": False,
            "retried": True,
            "failed_checks": ["no_unasked_leak_or_premature_approval"],
        },
        {"stage": "USERSIM_TURN", "task_id": rows[0][0], "response": "the blue one", "out_of_scope": False},
    ]
    (root / "usersim_traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))
    stages = {"policy_primary": {"estimated_cost_usd": usd}, "DECISION_GATE_EPISODE": {"estimated_cost_usd": 0.1}}
    (root / "budget_ledger.json").write_text(json.dumps({"cumulative": {"by_stage": stages}}))
    return root


def test_the_comparison_covers_only_shared_tasks_and_shares_the_run_cost(tmp_path: Path) -> None:
    a = _rollout(
        tmp_path / "a",
        "nebius",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        [("t1", "normal", True), ("t2", "underspecified", False), ("t3", "normal", True), ("t4", "normal", True)],
        4.0,
    )
    b = _rollout(
        tmp_path / "b", "mistral", "ministral-8b-2512", [("t1", "normal", False), ("t2", "underspecified", True)], 1.0
    )
    compare_user_sims.main(
        [
            "--a",
            str(a),
            "--a-name",
            "deepseek",
            "--b",
            str(b),
            "--b-name",
            "mistral",
            "--out",
            str(tmp_path / "out"),
            "--pairs",
            "2",
        ]
    )
    report = json.loads((tmp_path / "out/comparison.json").read_text())
    assert report["deepseek"]["overall"] == {"tasks": 2, "full_pass": 1, "goal_pass": 1, "clean_rows": 1}
    assert report["mistral"]["by_category"]["underspecified"]["full_pass"] == 1
    assert report["deepseek"]["cost_usd"]["teacher"] == 2.0 and report["mistral"]["cost_usd"]["teacher"] == 1.0
    assert report["mistral"]["user_replies"]["failed_check"]["no_unasked_leak_or_premature_approval"] == 1
    # ministral-8b at $0.10 / 1M tokens in and out: 1,100 tokens.
    assert report["mistral"]["cost_usd"]["user_sim_from_traces"] == round(1100 * 0.10 / 1e6, 4)
    page = (tmp_path / "out/showcase.html").read_text()
    assert page.count("<h2>") == 2 and "mistral user" in page
