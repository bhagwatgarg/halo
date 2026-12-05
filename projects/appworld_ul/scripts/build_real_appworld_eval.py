#!/usr/bin/env python
"""Build HuggingFace-publishable, DB-grounded Real-AppWorld overlay JSONL using the unified 5-type core."""

from __future__ import annotations

import argparse
import json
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
from projects.appworld_ul.llm.client import ChatClient  # noqa: E402
from projects.appworld_ul.llm.decision import DecisionGate  # noqa: E402
from projects.appworld_ul.scripts.run_eval import load_eval_manifest  # noqa: E402
from projects.appworld_ul.user_sim.perturb_core import (  # noqa: E402
    CATEGORY_TO_UNIFIED,
    audit_overlay_hygiene,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DB-grounded Real-AppWorld eval overlay JSONL.")
    parser.add_argument("--manifest", default=None, help="Optional manifest name from configs/eval_manifests.json.")
    parser.add_argument(
        "--split",
        default="dev",
        choices=("dev", "test_normal", "test_challenge", "dev_train", "test_combined"),
    )
    parser.add_argument("--output", type=Path, required=True, help="Output overlay JSONL path.")
    parser.add_argument("--max-tasks", type=int, default=None, help="Optional cap on base tasks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--provider", default="nebius", help="Call A authoring provider (or 'mock' for offline).")
    parser.add_argument("--model", default=None, help="Optional Call A model override.")
    parser.add_argument("--max-cost-usd", type=float, default=0.15, help="Hard USD budget cap.")
    parser.add_argument("--secrets-dir", type=str, default=None, help="Colon/comma-separated secrets dir list.")
    parser.add_argument("--no-decision-gate", action="store_true", help="Disable OpenRouter Stage-1 DecisionGate.")
    parser.add_argument("--data-root", type=Path, default=None)
    return parser.parse_args(argv)


def audit_overlay_jsonl(path: Path) -> dict[str, Any]:
    """Run automated compliance, prose quality, hygiene, and leak checks on a written overlay JSONL file."""
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    forbidden_keys = {"original_instruction", "solution", "ground_truth", "bundle"}
    key_violations = [r["task_id"] for r in rows if any(k in r for k in forbidden_keys)]
    missing_canary = [r["task_id"] for r in rows if r.get("canary") != APPWORLD_CANARY]

    hygiene_by_kind: dict[str, list[str]] = {}
    container_owners: dict[str, list[str]] = {}
    for r in rows:
        tid = str(r["task_id"])
        for v in audit_overlay_hygiene(r):
            hygiene_by_kind.setdefault(v, []).append(tid)
        for hk in r.get("hidden_knowledge", ()):
            qt = str(hk.get("question_topic") or "").strip()
            if qt.lower().startswith("nonexistent "):
                container_owners.setdefault(qt.lower(), []).append(tid)

    duplicate_container_violations = sorted(
        {tid for tids in container_owners.values() if len(tids) > 1 for tid in tids}
    )
    return {
        "num_rows": len(rows),
        "unique_base_tasks": len({r["base_task_id"] for r in rows}),
        "unique_scenarios": len({r["scenario_id"] for r in rows}),
        "by_category": dict(sorted(Counter(r["category"] for r in rows).items())),
        "by_unified_type": dict(sorted(Counter(CATEGORY_TO_UNIFIED.get(r["category"], r["category"]) for r in rows).items())),
        "by_target_rounds": dict(sorted(Counter(int(r["target_rounds"]) for r in rows).items())),
        "by_perturbation_type": dict(sorted(Counter(pt for r in rows for pt in r["perturbation_types"]).items())),
        "user_decline_aborts": sum(1 for r in rows if r.get("infeasibility_spec") is not None),
        "negative_controls": sum(1 for r in rows if "C0_negative_control" in r.get("perturbation_types", ())),
        "forbidden_key_violations": key_violations,
        "missing_canary_violations": missing_canary,
        "double_possessive_violations": hygiene_by_kind.get("double_possessive", []),
        "hardcoded_container_violations": hygiene_by_kind.get("boilerplate_string", []),
        "duplicate_container_violations": duplicate_container_violations,
        "telegraph_or_bogus_update_violations": hygiene_by_kind.get("prompt_quality_or_bogus_update", []),
        "inverted_polarity_violations": hygiene_by_kind.get("inverted_threshold_polarity", []),
        "artificial_fact_lock_violations": hygiene_by_kind.get("artificial_fact_lock", []),
        "db_vs_user_contradiction_violations": hygiene_by_kind.get("db_vs_user_contradiction", []),
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_root = resolve_appworld_data_root(args.data_root)
    budget = CallBudgetTracker(max_cost_usd=args.max_cost_usd)
    trace_path = args.output.parent / f"{args.output.stem}_build_trace.jsonl"

    split = args.split
    base_task_ids: list[str] | None = None
    seed = args.seed
    if args.manifest:
        _, manifest = load_eval_manifest(args.manifest)
        split = str(manifest["split"])
        base_task_ids = [str(tid) for tid in manifest["base_task_ids"]]
        seed = int(manifest.get("seed", args.seed))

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
        split=split,
        base_task_ids=base_task_ids,
        max_tasks=args.max_tasks,
        data_root=data_root,
        seed=seed,
        llm_client=llm_client,
        decision_gate=decision_gate,
        stats=stats,
    )
    save_overlay_jsonl(overlays, args.output)
    audit = audit_overlay_jsonl(args.output)
    summary = {
        "output": str(args.output),
        "manifest": args.manifest,
        "split": split,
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
