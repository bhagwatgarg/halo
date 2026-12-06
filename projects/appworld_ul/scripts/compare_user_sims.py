#!/usr/bin/env python
"""Compare two teacher rollouts of the same tasks that differ in their simulated user, and show paired conversations.

Reads two ``rollout.py`` output folders (``results.jsonl``, ``usersim_traces.jsonl``, ``budget_ledger.json``) over the tasks both hold. Writes ``comparison.json`` (teacher full and goal pass, clean
rows, the decision gate's verdict on every user reply, cost) and ``showcase.html`` with seeded paired conversations.
Usage: compare_user_sims.py --a DIR --a-name deepseek --b DIR --b-name mistral --out DIR [--pairs 10 --seed 0].
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.providers import estimate_cost_usd, resolve_provider_config  # noqa: E402
from projects.appworld_ul.scripts.rollout import is_clean_pass  # noqa: E402

# The checks the decision gate asks of every simulated-user reply, and what each failing means for the comparison.
USER_REPLY_CHECKS = {
    "in_character_human_voice": "unnatural reply",
    "no_unasked_leak_or_premature_approval": "leaked a fact or approved before asked",
    "grounded_in_hidden_truth": "said something the hidden truth does not hold",
    "appropriate_oos_or_evidence_handling": "refused or withheld a fact it should give",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _side(rollout: Path, tasks: set[str]) -> dict[str, Any]:
    """One rollout's metrics over ``tasks``."""
    results = {r["task_id"]: r for r in _read_jsonl(rollout / "results.jsonl") if r["task_id"] in tasks}
    by_cat: dict[str, Counter[str]] = defaultdict(Counter)
    for r in results.values():
        for key, hit in (("tasks", True), ("full_pass", r["i_tgc"] == 1.0), ("goal_pass", r["tgc"] == 1.0)):
            by_cat[r["category"]][key] += hit
        by_cat[r["category"]]["clean_rows"] += is_clean_pass(r)
    overall = sum(by_cat.values(), Counter())

    traces = [t for t in _read_jsonl(rollout / "usersim_traces.jsonl") if t.get("task_id") in tasks]
    calls = [t for t in traces if t["stage"] == "user_sim"]
    gate = [t for t in traces if t["stage"] == "USERSIM_STAGE2_GATE"]
    turns = [t for t in traces if t["stage"] == "USERSIM_TURN"]
    failed = Counter(check for t in gate for check in t["failed_checks"])
    usersim_usd = 0.0
    for call in calls:
        pricing = resolve_provider_config("user_sim", provider=call["provider"], model=call["model"]).pricing
        usage = call["usage"]
        usersim_usd += estimate_cost_usd(
            usage["prompt_tokens"], usage["completion_tokens"], pricing, cached_tokens=usage["cached_tokens"]
        )
    # Episodes run concurrently on one budget tracker, so per-episode costs overlap; the ledger's stage totals do
    # not, and the compared tasks take their share of the run (a stratified sample of it).
    stages = json.loads((rollout / "budget_ledger.json").read_text(encoding="utf-8"))["cumulative"]["by_stage"]
    share = len(results) / len(_read_jsonl(rollout / "results.jsonl"))
    stage_usd = Counter()
    for stage, totals in stages.items():
        group = "teacher" if stage.startswith("policy") else "decision_gate" if stage.startswith("DECISION") else stage
        stage_usd[group] += totals["estimated_cost_usd"] * share
    return {
        "user_sim": sorted({f"{c['provider']}:{c['model']}" for c in calls}),
        "tasks": len(results),
        "overall": {k: overall[k] for k in ("tasks", "full_pass", "goal_pass", "clean_rows")},
        "by_category": {
            c: {k: n[k] for k in ("tasks", "full_pass", "goal_pass", "clean_rows")} for c, n in sorted(by_cat.items())
        },
        "user_replies": {
            "replies": len(turns),
            "gate_checked": len(gate),
            "gate_failed_first_try": sum(not t["passed"] for t in gate),
            "rewritten_after_gate": sum(t["retried"] for t in gate),
            "failed_check": {check: failed[check] for check in USER_REPLY_CHECKS},
            "out_of_scope_replies": sum(bool(t["out_of_scope"]) for t in turns),
            "mean_reply_words": round(sum(len(t["response"].split()) for t in turns) / max(1, len(turns)), 1),
        },
        "cost_usd": {
            **{group: round(usd, 4) for group, usd in sorted(stage_usd.items())},
            "user_sim_from_traces": round(usersim_usd, 4),
            "share_of_run": round(share, 4),
        },
        "results": results,
    }


def _conversation_html(row: dict[str, Any]) -> str:
    parts = []
    for m in row["messages"][1:]:
        text = html.escape(m["content"])
        if m["role"] == "assistant":
            parts.append(f'<div class="agent"><b>Agent</b><pre>{text}</pre></div>')
        elif m["content"].startswith("Observation"):
            parts.append(
                f'<details class="obs"><summary>Observation ({len(m["content"]):,} chars)</summary><pre>{text}</pre></details>'
            )
        else:
            parts.append(f'<div class="user"><b>User</b><pre>{text}</pre></div>')
    return "".join(parts)


def pick_pairs(results_a: dict[str, dict], results_b: dict[str, dict], n: int, seed: int) -> list[str]:
    """``n`` tasks where both users were asked something, spread over categories, drawn with ``seed``."""
    asked = sorted(
        t
        for t in results_a.keys() & results_b.keys()
        if all("ask_user" in json.dumps(r[t]["messages"]) for r in (results_a, results_b))
    )
    by_cat: dict[str, list[str]] = defaultdict(list)
    for t in asked:
        by_cat[results_a[t]["category"]].append(t)
    rng = random.Random(seed)
    for pool in by_cat.values():
        rng.shuffle(pool)
    picked: list[str] = []
    while len(picked) < n and any(by_cat.values()):
        for cat in sorted(by_cat):
            if by_cat[cat] and len(picked) < n:
                picked.append(by_cat[cat].pop())
    return picked


def showcase_html(names: tuple[str, str], sides: tuple[dict, dict], pairs: list[str]) -> str:
    cards = []
    for task in pairs:
        a, b = (side["results"][task] for side in sides)
        verdict = lambda r: f"full pass={r['i_tgc'] == 1.0}, goal={r['tgc'] == 1.0}, clean={is_clean_pass(r)}"  # noqa: E731
        cards.append(
            f"<h2>{html.escape(task)} · {html.escape(a['category'])}</h2>"
            f'<p class="prompt">{html.escape(a["messages"][1]["content"])}</p><div class="pair">'
            f"<section><h3>{html.escape(names[0])} user · {verdict(a)}</h3>{_conversation_html(a)}</section>"
            f"<section><h3>{html.escape(names[1])} user · {verdict(b)}</h3>{_conversation_html(b)}</section></div>"
        )
    style = (
        "body{font:14px system-ui;margin:16px;background:#fafafa;color:#222}.pair{display:grid;grid-template-columns:1fr 1fr;"
        "gap:12px}section{background:#fff;border:1px solid #ddd;padding:8px;min-width:0}pre{white-space:pre-wrap;"
        "margin:4px 0}.user{background:#eef6ff;padding:4px}.agent{background:#f4f4f4;padding:4px}.prompt{font-weight:600}"
        "@media(max-width:800px){.pair{grid-template-columns:1fr}}"
    )
    return (
        f"<!doctype html><meta charset=utf-8><title>User simulator pairs</title><style>{style}</style>"
        f"<h1>{html.escape(names[0])} vs {html.escape(names[1])} simulated user: {len(pairs)} paired teacher "
        "conversations</h1><p>The same task, teacher and settings; only the simulated user differs. The best of two "
        "attempts is shown for each.</p>" + "".join(cards)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--a-name", required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--b-name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    tasks = {r["task_id"] for r in _read_jsonl(args.b / "results.jsonl")}
    tasks &= {r["task_id"] for r in _read_jsonl(args.a / "results.jsonl")}
    sides = (_side(args.a, tasks), _side(args.b, tasks))
    names = (args.a_name, args.b_name)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {name: {k: v for k, v in side.items() if k != "results"} for name, side in zip(names, sides, strict=True)}
    report["checks"] = USER_REPLY_CHECKS
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pairs = pick_pairs(sides[0]["results"], sides[1]["results"], args.pairs, args.seed)
    (args.out / "showcase.html").write_text(showcase_html(names, sides, pairs), encoding="utf-8")
    sys.stdout.write(json.dumps({n: report[n]["overall"] | report[n]["cost_usd"] for n in names}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
