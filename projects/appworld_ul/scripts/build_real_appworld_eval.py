#!/usr/bin/env python
"""Build HuggingFace-publishable, DB-grounded Real-AppWorld overlay JSONL using our modular pipeline."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.appworld_ul.perturbations import (  # noqa: E402
    APPWORLD_CANARY,
    build_balanced_real_appworld_overlays,
    save_overlay_jsonl,
)
from projects.appworld_ul.appworld_ul.runtime import resolve_appworld_data_root  # noqa: E402
from projects.appworld_ul.compiler.providers import CallBudgetTracker  # noqa: E402
from projects.appworld_ul.datagen.authoring import check_prompt_quality_guards  # noqa: E402
from projects.appworld_ul.llm.client import ChatClient  # noqa: E402
from projects.appworld_ul.llm.decision import DecisionGate  # noqa: E402

_DOUBLE_POSSESSIVE_RE = re.compile(r"\bcurrent\s+my\b", re.IGNORECASE)
_HARDCODED_CONTAINER_RE = re.compile(r"\b(?:legacy\s+favorites\s+2021|old\s+archive\s+2021)\b", re.IGNORECASE)
_BOGUS_TAIL_UPDATE_RE = re.compile(
    r"(?:^|[.?!;,]\s*)(?:and\s+|also\s+)?(?:please\s+)?(?:go\s+ahead\s+and\s+)?(?:update|set|modify|change)\s+"
    r"(?:the|my)\s+(?:target\s+)?(?:criteria|filter|scope|timeframe|threshold|limit|choice|details|direction|item\s+count|skip\s+direction|transaction\s+direction|song\s+limit)"
    r"(?:\s+for\s+me|\s+too)?(?:,\s*(?:thanks|thx|please))?[.!?]?$",
    re.IGNORECASE,
)
_INVERTED_POLARITY_AUDIT_RE = re.compile(
    r"\b(?:should|must|supposed\s+to)\s+still\s+be\s+(?:at\s+or\s+above|or\s+more|at\s+least)\b|"
    r"\bstill\s+(?:at\s+or\s+above|or\s+more)\b",
    re.IGNORECASE,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DB-grounded Real-AppWorld eval overlay JSONL.")
    parser.add_argument("--split", default="dev", choices=("dev", "test_normal", "test_challenge"))
    parser.add_argument("--output", type=Path, required=True, help="Output overlay JSONL path.")
    parser.add_argument("--max-tasks", type=int, default=None, help="Optional cap on base tasks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--provider", default="nebius", help="Call A authoring provider (or 'mock' for offline).")
    parser.add_argument("--model", default=None, help="Optional Call A model override.")
    parser.add_argument("--max-cost-usd", type=float, default=0.25, help="Hard USD budget cap.")
    parser.add_argument("--secrets-dir", type=str, default=None, help="Colon/comma-separated secrets dir list.")
    parser.add_argument("--no-decision-gate", action="store_true", help="Disable OpenRouter Stage-1 DecisionGate.")
    parser.add_argument("--data-root", type=Path, default=None)
    return parser.parse_args(argv)


def audit_overlay_jsonl(path: Path) -> dict[str, Any]:
    """Run automated compliance, prose quality, and leak checks on a written overlay JSONL file."""
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    forbidden_keys = {"original_instruction", "solution", "ground_truth", "bundle"}
    key_violations = [r["task_id"] for r in rows if any(k in r for k in forbidden_keys)]
    missing_canary = [r["task_id"] for r in rows if r.get("canary") != APPWORLD_CANARY]

    double_possessive_violations: list[str] = []
    hardcoded_container_violations: list[str] = []
    telegraph_or_bogus_update_violations: list[str] = []
    inverted_polarity_violations: list[str] = []
    container_owners: dict[str, list[str]] = {}

    for r in rows:
        tid = str(r["task_id"])
        prompt = str(r.get("perturbed_prompt") or "")
        all_texts = [prompt]
        for cr in r.get("confirmation_rules", ()):
            all_texts.append(str(cr.get("policy_text") or ""))
            all_texts.append(str(cr.get("answer") or ""))
        for hk in r.get("hidden_knowledge", ()):
            all_texts.append(str(hk.get("answer") or ""))
            qt = str(hk.get("question_topic") or "").strip()
            if qt.lower().startswith("nonexistent "):
                container_owners.setdefault(qt.lower(), []).append(tid)
        blob = "\n".join(all_texts)

        if _DOUBLE_POSSESSIVE_RE.search(blob):
            double_possessive_violations.append(tid)
        if _HARDCODED_CONTAINER_RE.search(blob):
            hardcoded_container_violations.append(tid)
        if check_prompt_quality_guards(prompt) or _BOGUS_TAIL_UPDATE_RE.search(prompt):
            telegraph_or_bogus_update_violations.append(tid)
        if _INVERTED_POLARITY_AUDIT_RE.search(prompt):
            inverted_polarity_violations.append(tid)

    duplicate_container_violations = sorted(
        {tid for tids in container_owners.values() if len(tids) > 1 for tid in tids}
    )

    return {
        "num_rows": len(rows),
        "unique_base_tasks": len({r["base_task_id"] for r in rows}),
        "unique_scenarios": len({r["scenario_id"] for r in rows}),
        "by_category": dict(sorted(Counter(r["category"] for r in rows).items())),
        "by_target_rounds": dict(sorted(Counter(int(r["target_rounds"]) for r in rows).items())),
        "by_perturbation_type": dict(sorted(Counter(pt for r in rows for pt in r["perturbation_types"]).items())),
        "user_decline_aborts": sum(1 for r in rows if r.get("infeasibility_spec") is not None),
        "negative_controls": sum(1 for r in rows if "C0_negative_control" in r.get("perturbation_types", ())),
        "forbidden_key_violations": key_violations,
        "missing_canary_violations": missing_canary,
        "double_possessive_violations": double_possessive_violations,
        "hardcoded_container_violations": hardcoded_container_violations,
        "duplicate_container_violations": duplicate_container_violations,
        "telegraph_or_bogus_update_violations": telegraph_or_bogus_update_violations,
        "inverted_polarity_violations": inverted_polarity_violations,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_root = resolve_appworld_data_root(args.data_root)
    budget = CallBudgetTracker(max_cost_usd=args.max_cost_usd)
    trace_path = args.output.parent / f"{args.output.stem}_build_trace.jsonl"

    llm_client: ChatClient | None = None
    if args.provider != "mock":
        llm_client = ChatClient(
            role="prose_gen",
            provider=args.provider,
            model=args.model,
            secrets_dir=args.secrets_dir,
            budget=budget,
            stage_name="REAL_AW_CALL_A",
            require_api_key=True,
            trace_path=trace_path,
        )

    decision_gate: DecisionGate | None = None
    if not args.no_decision_gate and llm_client is not None:
        dg = DecisionGate(secrets_dir=args.secrets_dir, budget=budget, trace_path=trace_path)
        if dg.available:
            decision_gate = dg

    stats: dict[str, int] = {}
    overlays = build_balanced_real_appworld_overlays(
        split=args.split,
        max_tasks=args.max_tasks,
        data_root=data_root,
        seed=args.seed,
        llm_client=llm_client,
        decision_gate=decision_gate,
        stats=stats,
    )
    save_overlay_jsonl(overlays, args.output)
    audit = audit_overlay_jsonl(args.output)
    summary = {
        "output": str(args.output),
        "split": args.split,
        "provider": args.provider,
        "model": llm_client.model if llm_client else "mock",
        "decision_gate_enabled": decision_gate is not None,
        "funnel": stats,
        "audit": audit,
        "budget": budget.summary(),
    }
    (args.output.parent / f"{args.output.stem}_build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    sys.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
