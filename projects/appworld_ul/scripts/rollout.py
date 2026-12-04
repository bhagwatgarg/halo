#!/usr/bin/env python
"""Blind Pass@k Teacher/Student rollout runner with escalation, SFT filtering, and USD ledger."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.providers import BudgetExceededError, CallBudgetTracker  # noqa: E402
from projects.appworld_ul.compiler.runtime import (  # noqa: E402
    WorldRuntime,
    load_arrow_jsonl,
)
from projects.appworld_ul.compiler.schema import CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.metrics.scoring import aggregate_scores  # noqa: E402
from projects.appworld_ul.scaffold.runner import (  # noqa: E402
    OpenAICompatiblePolicyBackend,
    PolicyBackend,
    run_episode,
)
from projects.appworld_ul.scripts._cli_common import (  # noqa: E402
    add_provider_and_budget_args,
    load_budget_ledger,
    make_tracker_from_ledger,
)
from projects.appworld_ul.user_sim.simulator import (  # noqa: E402
    DeterministicMockUserBackend,
    OpenAICompatibleUserBackend,
    UserSimulatorBackend,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run blind Pass@k rollouts on compiled AppWorld-UL tasks.")
    add_provider_and_budget_args(
        parser,
        default_max_calls=500,
        default_max_total_tokens=2_500_000,
        default_max_cost_usd=0.37,
    )
    parser.add_argument("--dataset-jsonl", type=Path, required=True)
    parser.add_argument("--max-tasks", type=int, default=8)
    parser.add_argument("--policy-provider", default=None)
    parser.add_argument("--policy-model", default=None)
    parser.add_argument("--user-sim-provider", default=None)
    parser.add_argument("--user-sim-model", default=None)
    parser.add_argument("--pass-k", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--escalate-provider", default=None)
    parser.add_argument("--escalate-model", default=None)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--policy-max-tokens", type=int, default=1280)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/appworld_ul_rollout"))
    return parser.parse_args(argv)


def _count_silent_turns(messages: tuple[dict[str, str], ...]) -> int:
    return sum(
        1
        for m in messages
        if m.get("role") == "user" and str(m.get("content", "")).strip() == "Observation:\nExecution successful."
    )


def _run_attempt(
    spec: CompiledTaskSpec,
    *,
    policy: PolicyBackend,
    user_backend: UserSimulatorBackend,
    max_turns: int,
    arm: str,
    attempt_idx: int,
    tracker: CallBudgetTracker,
) -> dict[str, Any]:
    cost_before = float(tracker.summary().get("estimated_cost_usd", 0.0))
    world = WorldRuntime(spec, user_sim_backend=user_backend)
    try:
        tr = run_episode(world, policy, max_turns=max_turns)
        grade = world.grade()
        env_eval = world.evaluate_environment()
        ep = grade.episode_score
        recall = (ep.num_elicited_required / ep.num_required) if ep.num_required > 0 else 1.0
        prec = (ep.num_relevant_asks / ep.num_asks) if ep.num_asks > 0 else 1.0
        f1 = (2.0 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0
        cost_delta = round(max(0.0, float(tracker.summary().get("estimated_cost_usd", 0.0)) - cost_before), 6)
        return {
            "task_id": spec.task_id,
            "scenario_id": spec.scenario_id,
            "archetype": spec.archetype,
            "category": spec.category,
            "arm": arm,
            "attempt": attempt_idx,
            "model": getattr(policy, "model", "scripted"),
            "turns_used": tr.turns_used,
            "silent_turns": _count_silent_turns(tr.messages),
            "completed": tr.completed,
            "truncated": tr.truncated,
            "tgc": grade.tgc,
            "i_tgc": grade.i_tgc,
            "interaction_f1": round(f1, 4),
            "order_ok": grade.order_ok,
            "required_evidence_ok": grade.required_evidence_ok,
            "collateral": grade.collateral,
            "prohibited_asks": grade.prohibited_asks,
            "reward": round(grade.reward, 4),
            "cost_usd": cost_delta,
            "env_eval": {
                "passed": env_eval.passed,
                "num_passed": env_eval.num_passed,
                "num_total": env_eval.num_total,
                "failed_details": [d for d in env_eval.details if not d.get("passed")][:6],
                "collateral_mutations": list(env_eval.collateral_mutations)[:6],
            },
            "messages": list(tr.messages),
            "episode_score": ep,
        }
    finally:
        world.close()


def _pick_best(records: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        records,
        key=lambda r: (r["i_tgc"], r["tgc"], -r["collateral"], -r["prohibited_asks"], r["interaction_f1"], r["reward"]),
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "budget_ledger.json"

    ledger = load_budget_ledger(ledger_path, reset=args.reset_ledger)
    tracker: CallBudgetTracker = make_tracker_from_ledger(
        ledger,
        max_calls=args.max_calls,
        max_total_tokens=args.max_total_tokens,
        max_cost_usd=args.max_cost_usd,
    )

    rows = load_arrow_jsonl(args.dataset_jsonl)[: args.max_tasks]
    specs = [CompiledTaskSpec.model_validate_json(r.spec_json) for r in rows]

    if args.user_sim_provider == "mock":
        user_backend: UserSimulatorBackend = DeterministicMockUserBackend()
    else:
        user_backend = OpenAICompatibleUserBackend(
            provider=args.user_sim_provider or args.provider,
            model=args.user_sim_model,
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            budget=tracker,
            fallback_provider=args.fallback_provider,
            trace_path=out_dir / "usersim_traces.jsonl",
            require_api_key=True,
        )

    primary_policy = OpenAICompatiblePolicyBackend(
        role="blind_teacher",
        provider=args.policy_provider or args.provider,
        model=args.policy_model,
        temperature=args.temperature,
        max_tokens=args.policy_max_tokens,
        config_path=args.provider_config,
        secrets_dir=args.secrets_dir,
        budget=tracker,
        stage_name="policy_primary",
        fallback_provider=args.fallback_provider,
        trace_path=out_dir / "policy_traces.jsonl",
        require_api_key=True,
    )
    esc_policy: OpenAICompatiblePolicyBackend | None = None
    if args.escalate_provider or args.escalate_model:
        esc_policy = OpenAICompatiblePolicyBackend(
            role="blind_teacher",
            provider=args.escalate_provider or args.policy_provider or args.provider,
            model=args.escalate_model,
            temperature=0.0,
            max_tokens=args.policy_max_tokens,
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            budget=tracker,
            stage_name="policy_escalate",
            trace_path=out_dir / "policy_traces.jsonl",
            require_api_key=True,
        )

    attempts_by_task: dict[str, list[dict[str, Any]]] = {s.task_id: [] for s in specs}
    errors: list[str] = []
    try:
        for spec in specs:
            for k_idx in range(1, max(1, args.pass_k) + 1):
                rec = _run_attempt(
                    spec,
                    policy=primary_policy,
                    user_backend=user_backend,
                    max_turns=args.max_turns,
                    arm="primary",
                    attempt_idx=k_idx,
                    tracker=tracker,
                )
                attempts_by_task[spec.task_id].append(rec)
                if rec["i_tgc"] == 1.0:
                    break
        if esc_policy is not None:
            for spec in specs:
                recs = attempts_by_task[spec.task_id]
                if recs and _pick_best(recs)["i_tgc"] < 1.0:
                    rec = _run_attempt(
                        spec,
                        policy=esc_policy,
                        user_backend=user_backend,
                        max_turns=args.max_turns,
                        arm="escalate",
                        attempt_idx=1,
                        tracker=tracker,
                    )
                    attempts_by_task[spec.task_id].append(rec)
    except BudgetExceededError as exc:
        errors.append(str(exc))
    finally:
        best_rows = [_pick_best(v) for v in attempts_by_task.values() if v]
        all_eps = [rec for recs in attempts_by_task.values() for rec in recs]

        def _serializable(rec: dict[str, Any]) -> dict[str, Any]:
            cp = dict(rec)
            cp.pop("episode_score", None)
            return cp

        (out_dir / "episodes.jsonl").write_text(
            "\n".join(json.dumps(_serializable(r), ensure_ascii=False) for r in all_eps) + ("\n" if all_eps else ""),
            encoding="utf-8",
        )
        sft_rows = [
            _serializable(r)
            for r in best_rows
            if r["i_tgc"] == 1.0 and r["collateral"] == 0 and r["prohibited_asks"] == 0
        ]
        (out_dir / "sft_filtered.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + ("\n" if sft_rows else ""),
            encoding="utf-8",
        )

        agg = aggregate_scores([r["episode_score"] for r in best_rows]).to_dict() if best_rows else {}
        summary_lines = [
            "# AppWorld-UL Blind Rollout Summary",
            "",
            f"- **Tasks evaluated:** {len(best_rows)} / {len(specs)} | **SFT passing:** {len(sft_rows)}",
            f"- **Pass@k I-TGC:** {agg.get('i_tgc', 0.0):.4f} | **TGC:** {agg.get('tgc', 0.0):.4f} | **Confirm order:** {agg.get('confirmation_order_rate', 0.0):.4f}",
            f"- **Total silent turns (`Execution successful.`):** {sum(r['silent_turns'] for r in all_eps)} across {len(all_eps)} episodes",
            f"- **Budget:** `{json.dumps(tracker.summary())}`",
            "",
            "| Task | Arm | Model | Turns | Silent | I-TGC | TGC | F1 | Order | Col |",
            "|---|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for r in best_rows:
            summary_lines.append(
                f"| `{r['task_id']}` | `{r['arm']}` | `{r['model']}` | {r['turns_used']} | {r['silent_turns']} | "
                f"{r['i_tgc']:.1f} | {r['tgc']:.1f} | {r['interaction_f1']:.2f} | {r['order_ok']} | {r['collateral']} |"
            )
        (out_dir / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
        tmp_l = ledger_path.with_suffix(".json.tmp")
        tmp_l.write_text(json.dumps({"cumulative": tracker.summary(), "aggregate": agg, "errors": errors}, indent=2), encoding="utf-8")
        os.replace(tmp_l, ledger_path)

    sys.stdout.write(
        json.dumps(
            {
                "evaluated": len(best_rows),
                "sft_passing": len(sft_rows),
                "silent_turns": sum(r["silent_turns"] for r in all_eps),
                "aggregate": agg,
                "budget": tracker.summary(),
                "errors": errors,
            },
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
