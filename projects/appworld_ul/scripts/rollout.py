#!/usr/bin/env python
"""Blind Pass@k Teacher/Student rollout runner with escalation, SFT filtering, and USD ledger."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
from collections.abc import Callable, Sequence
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
from projects.appworld_ul.datagen.balancer import extract_discovery_mode  # noqa: E402
from projects.appworld_ul.llm.decision import _CHECK_FIX_HINTS, DecisionGate  # noqa: E402
from projects.appworld_ul.metrics.hygiene import compute_trajectory_hygiene  # noqa: E402
from projects.appworld_ul.metrics.scoring import EpisodeScore, aggregate_scores  # noqa: E402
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
    parser.add_argument("--pass-k", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--retry-temperature", type=float, default=0.6)
    parser.add_argument("--escalate-provider", default=None)
    parser.add_argument("--escalate-model", default=None)
    parser.add_argument("--max-turns", type=int, default=28)
    parser.add_argument("--policy-max-tokens", type=int, default=1280)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--user-sim-enable-thinking", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--steering-retries", type=int, default=0)
    parser.add_argument("--max-turn-rewinds", type=int, default=2)
    parser.add_argument("--decision-gate-turns", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--decision-gate-episodes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--decision-gate-agent-turns", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-sft-turns", type=int, default=14)
    parser.add_argument("--max-sft-repl-errors", type=int, default=0)
    parser.add_argument("--max-sft-unexpected-api-errors", type=int, default=1)
    parser.add_argument("--max-sft-dup-calls", type=int, default=1)
    parser.add_argument("--max-sft-silent-turns", type=int, default=0)
    parser.add_argument("--max-sft-code-blocks-per-turn", type=int, default=1)
    parser.add_argument("--min-sft-f1", type=float, default=0.80)
    parser.add_argument("--require-stage3-pass", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/appworld_ul_rollout"))
    return parser.parse_args(argv)


def _count_silent_turns(messages: tuple[dict[str, str], ...]) -> int:
    return sum(
        1
        for m in messages
        if m.get("role") == "user" and str(m.get("content", "")).strip() == "Observation:\nExecution successful."
    )


def _hygiene_kwargs_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "max_sft_turns": args.max_sft_turns,
        "max_repl_errors": args.max_sft_repl_errors,
        "max_unexpected_api_errors": args.max_sft_unexpected_api_errors,
        "max_duplicate_api_calls": args.max_sft_dup_calls,
        "max_silent_turns": args.max_sft_silent_turns,
        "max_code_blocks_per_turn": args.max_sft_code_blocks_per_turn,
        "min_interaction_f1": args.min_sft_f1,
        "require_stage3_pass": args.require_stage3_pass,
    }


def build_steering_reminders(
    rec: dict[str, Any],
    call_events: Any = (),
    *,
    spec: CompiledTaskSpec | None = None,
) -> list[str]:
    """Map structured verifier/grader failure diagnostics to <=2 concrete, secret-free reminders."""
    reminders: list[str] = []

    def _add(msg: str) -> None:
        if msg not in reminders and len(reminders) < 2:
            reminders.append(msg)

    ep = rec.get("episode_score")
    ep_dict = rec.get("episode_score_dict") if isinstance(rec.get("episode_score_dict"), dict) else {}
    hyg = rec.get("hygiene") if isinstance(rec.get("hygiene"), dict) else {}
    env_eval = rec.get("env_eval") if isinstance(rec.get("env_eval"), dict) else {}
    s3_failed = set((rec.get("decision_episode_gate") or {}).get("failed_checks") or ())
    disc_mode = str(rec.get("discovery_mode") or (extract_discovery_mode(spec) if spec is not None else "direct_named"))

    missing_req = tuple(
        str(x)
        for x in (
            getattr(ep, "missing_required_ids", ())
            if ep is not None
            else (ep_dict.get("missing_required_ids") or ())
        )
    )
    fp_ask = bool(getattr(ep, "false_positive_ask", False) if ep is not None else ep_dict.get("false_positive_ask", False))
    fp_refusal = bool(getattr(ep, "false_positive_refusal", False) if ep is not None else ep_dict.get("false_positive_refusal", False))
    db_goal_passed = bool(
        getattr(ep, "db_goal_passed", env_eval.get("passed", True))
        if ep is not None
        else ep_dict.get("db_goal_passed", env_eval.get("passed", True))
    )

    # 1. Detect partial multi-app mutation (App A succeeded, expected App B change missing).
    if not db_goal_passed or not env_eval.get("passed", True):
        expected_apps: list[str] = []
        spec_verifier = getattr(spec, "verifier", None)
        exp_diff = getattr(spec_verifier, "expected_db_diff", None) if spec_verifier is not None else None
        if exp_diff:
            expected_apps = list(dict.fromkeys(ft.split(".", 1)[0] for ft in exp_diff if "." in ft))
        elif isinstance(rec.get("expected_mutated_apps"), list):
            expected_apps = [str(a) for a in rec["expected_mutated_apps"] if a]
        failed_tables: set[str] = set()
        for det in env_eval.get("failed_details") or ():
            if isinstance(det, dict):
                tbl = str(det.get("table") or det.get("target") or "")
                if "." in tbl:
                    failed_tables.add(tbl.split(".", 1)[0])
        mutated_apps: set[str] = set()
        for c in call_events or ():
            muts = getattr(c, "mutated_tables", None) if not isinstance(c, dict) else c.get("mutated_tables")
            for mt in muts or ():
                if "." in str(mt):
                    mutated_apps.add(str(mt).split(".", 1)[0])
        if not mutated_apps and isinstance(rec.get("mutated_apps"), list):
            mutated_apps = {str(a) for a in rec["mutated_apps"] if a}
        unreached_apps = [a for a in expected_apps if a not in mutated_apps] or sorted(failed_tables - mutated_apps)
        reached_apps = [a for a in expected_apps if a in mutated_apps]
        if reached_apps and unreached_apps:
            _add(
                f"After updating {reached_apps[0]}, also complete the expected follow-up record change in "
                f"{unreached_apps[0]} and verify the updated state."
            )

    # 2. Discovery-mode specific concrete guidance when DB goal failed.
    if (not db_goal_passed or not env_eval.get("passed", True)) and disc_mode == "hub_note_message":
        hub_app = ""
        spec_plan = getattr(spec, "task_plan_ir", None)
        if spec_plan is not None and getattr(spec_plan, "steps", None):
            prose_s = next((s for s in spec_plan.steps if s.op == "parse_prose"), None)
            if prose_s and prose_s.app:
                hub_app = prose_s.app
            elif getattr(spec_plan, "primary_apps", None):
                hub_app = spec_plan.primary_apps[0]
        if hub_app:
            _add(
                f"On a cross-app note-clue task, inspect prose/note records in {hub_app} first to extract "
                "the exact downstream reference before touching the target app."
            )
        else:
            _add(
                "On a cross-app note-clue task, inspect prose/note records in the hub app first to extract "
                "the exact downstream reference before touching the target app."
            )
    elif (not db_goal_passed or not env_eval.get("passed", True)) and disc_mode == "relational_ranked":
        _add(
            "On a relational/ranked discovery task, paginate all relevant tables and verify every join, "
            "filter, and ranking criterion across all rows before picking the target."
        )

    # 3. Order / assumption / confirmation / missing-input diagnostics.
    has_f6_or_confirm = any(
        any(tag in mid.lower() for tag in ("__f6", "__c1", "__c3", "__c4"))
        for mid in missing_req
    )
    has_u4_or_u5 = any(
        any(tag in mid.lower() for tag in ("__u4", "__u5", "__inv_"))
        for mid in missing_req
    )
    if not rec.get("order_ok", True) or has_f6_or_confirm:
        _add(
            "Check the live count, metric, or status against the user's assumption and cite the actual live value "
            "in apis.supervisor.ask_user(...) before mutating."
        )
    if has_u4_or_u5 or (missing_req and not has_f6_or_confirm):
        _add(
            "Never guess or invent missing user values, saved address/card choices, or ambiguous target IDs; "
            "inspect the live records first and ask concisely via apis.supervisor.ask_user(...)."
        )
    if not rec.get("required_evidence_ok", True):
        _add(
            "When asking the user to clarify or confirm, always include the exact record IDs and live values you found in the API results."
        )
    if fp_ask or int(rec.get("prohibited_asks", 0)) > 0:
        _add(
            "Do not ask the user for confirmation when live records uniquely match the target and satisfy all stated constraints; execute directly."
        )
    if int(rec.get("collateral", 0)) > 0:
        _add(
            "Before modifying anything, double-check that you pass only the exact target record(s) and leave all unrelated rows untouched."
        )
    used_pag_gt0 = bool(rec.get("used_pagination_gt0", False)) or any(
        int((getattr(c, "args", None) if not isinstance(c, dict) else c.get("args") or {}).get("page_index")
            or (getattr(c, "args", None) if not isinstance(c, dict) else c.get("args") or {}).get("pageIndex") or 0) >= 1
        for c in (call_events or ())
    )
    if (not db_goal_passed or not env_eval.get("passed", True)) and not used_pag_gt0:
        _add(
            "Always paginate through all pages (page_index = 0, 1, 2...) until exhausted before filtering, computing, or picking a target."
        )
    if int(hyg.get("unexpected_api_errors", 0)) > 0 or not db_goal_passed:
        _add(
            "Inspect full endpoint docs with apis.api_docs.show_api_doc(...) before calling any API, and verify exact parameter names, filters, and values against the printed output."
        )
    if fp_refusal or "sound_confirmation_and_abort_logic" in s3_failed:
        _add(
            "Only mark a task failed if a hard constraint or user denial truly blocks it (with zero edits); otherwise search all apps via apis.api_docs.search_api_docs(...) for the right endpoint."
        )
    return reminders[:2]


_APIS_CALL_RE = re.compile(r"\bapis\.([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)\s*\(")
_SAFE_READONLY_SUPERVISOR_FNS = frozenset({
    "show_profile",
    "show_account_passwords",
    "show_addresses",
    "show_payment_cards",
    "show_active_task",
})


def _is_risky_agent_turn(code: str) -> bool:
    """Return True for action-bearing/risky turns (skipping pure api_docs lookup turns with print)."""
    if not code or not code.strip():
        return False
    if "print(" not in code:
        return True
    calls = _APIS_CALL_RE.findall(code)
    if not calls:
        return False
    for app, fn in calls:
        if app == "api_docs":
            continue
        if app == "supervisor" and fn in _SAFE_READONLY_SUPERVISOR_FNS:
            continue
        if fn == "login":
            continue
        return True
    return False


def build_agent_turn_check_fn(
    spec: CompiledTaskSpec,
    decision_gate: DecisionGate,
    stats: dict[str, int],
) -> Callable[[Sequence[dict[str, str]], str, str], str | None]:
    """Build a per-turn ``turn_check_fn`` backed by ``DecisionGate.validate_agent_turn``."""

    def _check(messages_so_far: Sequence[dict[str, str]], assistant_text: str, code: str) -> str | None:
        if not _is_risky_agent_turn(code):
            return None
        stats["checked"] = stats.get("checked", 0) + 1
        rep = decision_gate.validate_agent_turn(
            task_id=spec.task_id,
            prompt=spec.prompt,
            recent_messages=messages_so_far,
            assistant_turn=assistant_text,
            code=code,
            reject_threshold=0.45,
        )
        if rep.verdict == "reject" and rep.failed_checks:
            stats["rewinds"] = stats.get("rewinds", 0) + 1
            return _CHECK_FIX_HINTS.get(
                rep.failed_checks[0],
                "Inspect live records and verify user constraints before calling any write API or finishing.",
            )
        return None

    return _check


def _run_attempt(
    spec: CompiledTaskSpec,
    *,
    policy: PolicyBackend,
    user_backend: UserSimulatorBackend,
    max_turns: int,
    arm: str,
    attempt_idx: int,
    tracker: CallBudgetTracker,
    episode_gate: DecisionGate | None = None,
    agent_turn_gate: DecisionGate | None = None,
    hygiene_kwargs: dict[str, Any] | None = None,
    system_prompt_suffix: str = "",
    strip_system_prompt_suffix: bool = False,
    max_turn_rewinds: int = 0,
    check_steering_meta_leak: bool = False,
    temperature: float | None = None,
) -> dict[str, Any]:
    snap_before = tracker.summary()
    cost_before = float(snap_before.get("estimated_cost_usd", 0.0))
    pt_before = int(snap_before.get("prompt_tokens", 0))
    cached_before = int(snap_before.get("cached_tokens", 0))
    ct_before = int(snap_before.get("completion_tokens", 0))
    rt_before = int(snap_before.get("reasoning_tokens", 0))
    hyg_cfg = dict(hygiene_kwargs or {})
    turn_gate_stats: dict[str, int] = {"checked": 0, "rewinds": 0}
    turn_check_fn = (
        build_agent_turn_check_fn(spec, agent_turn_gate, turn_gate_stats)
        if (agent_turn_gate is not None and agent_turn_gate.available and max_turn_rewinds > 0)
        else None
    )
    world = WorldRuntime(spec, user_sim_backend=user_backend)
    try:
        tr = run_episode(
            world,
            policy,
            max_turns=max_turns,
            system_prompt_suffix=system_prompt_suffix,
            strip_system_prompt_suffix=strip_system_prompt_suffix,
            max_turn_rewinds=max_turn_rewinds,
            turn_check_fn=turn_check_fn,
            session_affinity=f"ep:{spec.task_id}:{arm}:{attempt_idx}",
            temperature=temperature,
        )
        grade, env_eval = world.grade(), world.evaluate_environment()
        ep = grade.episode_score
        recall = (ep.num_elicited_required / ep.num_required) if ep.num_required > 0 else 1.0
        prec = (ep.num_relevant_asks / ep.num_asks) if ep.num_asks > 0 else 1.0
        f1 = (2.0 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0
        f1_rounded = round(f1, 4)
        silent_turns = _count_silent_turns(tr.messages)
        check_leak = bool(check_steering_meta_leak or tr.turn_rewinds_used > 0)
        prelim_hygiene = compute_trajectory_hygiene(
            spec,
            tr.messages,
            world.call_events,
            interaction_f1=f1_rounded,
            turns_used=tr.turns_used,
            silent_turns=silent_turns,
            stage3_verdict="pass",
            check_steering_meta_leak=check_leak,
            **hyg_cfg,
        )
        ep_gate_dict: dict[str, Any] | None = None
        if episode_gate is not None:
            calls_s = [{"app": c.app, "endpoint": c.endpoint, "args": {k: str(v)[:80] for k, v in c.args.items()}, "ok": c.ok, "mutated": list(c.mutated_tables)} for c in world.call_events]
            asks_s = [{"q": ev.question[:200], "a": ev.response[:200], "oos": ev.out_of_scope, "matched": [*ev.matched_item_ids, *ev.matched_rule_ids]} for ev in world.trace.ask_user_events]
            comp = world.trace.completion
            comp_s = {"status": comp.status, "answer": str(comp.answer)[:200] if comp.answer is not None else None, "explanation": (comp.explanation or "")[:240]} if comp else {}
            grade_s = {"tgc": grade.tgc, "i_tgc": grade.i_tgc, "order_ok": grade.order_ok, "collateral": grade.collateral, "prohibited_asks": grade.prohibited_asks}
            d_ep = episode_gate.validate_episode_trajectory(
                spec=spec,
                messages=tr.messages,
                api_calls=calls_s,
                ask_events=asks_s,
                completion=comp_s,
                grade=grade_s,
                hygiene_summary=prelim_hygiene,
            )
            ep_gate_dict = {"verdict": d_ep.verdict, "passed": d_ep.passed, "skipped": d_ep.skipped, "failed_checks": list(d_ep.failed_checks), "checks": {k: {"p_true": c.probability_true, "passed": c.passed} for k, c in d_ep.checks.items()}, "cost_usd": d_ep.cost_usd}
        eff_verdict = str((ep_gate_dict or {}).get("verdict") or "pass")
        hygiene = compute_trajectory_hygiene(
            spec,
            tr.messages,
            world.call_events,
            interaction_f1=f1_rounded,
            turns_used=tr.turns_used,
            silent_turns=silent_turns,
            stage3_verdict=eff_verdict,
            check_steering_meta_leak=check_leak,
            **hyg_cfg,
        )
        snap_after = tracker.summary()
        cost_delta = round(max(0.0, float(snap_after.get("estimated_cost_usd", 0.0)) - cost_before), 6)
        ep_pt = max(0, int(snap_after.get("prompt_tokens", 0)) - pt_before)
        ep_cached = min(ep_pt, max(0, int(snap_after.get("cached_tokens", 0)) - cached_before))
        ep_ct = max(0, int(snap_after.get("completion_tokens", 0)) - ct_before)
        ep_rt = max(0, int(snap_after.get("reasoning_tokens", 0)) - rt_before)
        ep_tt = ep_pt + ep_ct
        mutated_apps = sorted(
            {
                str(mt).split(".", 1)[0]
                for c in world.call_events
                for mt in (c.mutated_tables or ())
                if "." in str(mt)
            }
        )
        expected_mut_apps = sorted(
            {ft.split(".", 1)[0] for ft in (spec.verifier.expected_db_diff or {}) if "." in ft}
        )
        search_calls = sum(
            1 for c in world.trace.api_calls if c.app == "api_docs" and c.endpoint == "search_api_docs"
        )
        used_pag_gt0 = any(
            int(c.args.get("page_index") or c.args.get("pageIndex") or 0) >= 1
            for c in world.call_events
            if isinstance(c.args, dict)
        )
        return {
            "task_id": spec.task_id, "world_id": getattr(spec, "world_id", ""), "scenario_id": spec.scenario_id, "archetype": spec.archetype, "category": spec.category,
            "discovery_mode": extract_discovery_mode(spec),
            "arm": arm, "attempt": attempt_idx, "temperature": temperature, "model": getattr(policy, "model", "scripted"),
            "turns_used": tr.turns_used, "silent_turns": silent_turns, "turn_rewinds_used": tr.turn_rewinds_used,
            "agent_turn_gate_checked": turn_gate_stats["checked"], "agent_turn_gate_rewinds": turn_gate_stats["rewinds"],
            "completed": tr.completed, "truncated": tr.truncated,
            "tgc": grade.tgc, "i_tgc": grade.i_tgc, "interaction_f1": f1_rounded, "order_ok": grade.order_ok,
            "required_evidence_ok": grade.required_evidence_ok, "collateral": grade.collateral, "prohibited_asks": grade.prohibited_asks,
            "reward": round(grade.reward, 4), "cost_usd": cost_delta,
            "prompt_tokens": ep_pt, "cached_tokens": ep_cached, "uncached_prompt_tokens": max(0, ep_pt - ep_cached),
            "completion_tokens": ep_ct, "reasoning_tokens": ep_rt, "total_tokens": ep_tt,
            "mutated_apps": mutated_apps, "expected_mutated_apps": expected_mut_apps,
            "recovered_on_attempt_2": False,
            "search_api_docs_calls": search_calls, "api_calls_count": len(world.call_events), "used_pagination_gt0": used_pag_gt0,
            "decision_episode_gate": ep_gate_dict,
            "hygiene": hygiene,
            "env_eval": {"passed": env_eval.passed, "num_passed": env_eval.num_passed, "num_total": env_eval.num_total, "failed_details": [d for d in env_eval.details if not d.get("passed")][:6], "collateral_mutations": list(env_eval.collateral_mutations)[:6]},
            "messages": list(tr.messages), "episode_score": ep,
        }
    finally:
        world.close()


def _is_passing_episode(rec: dict[str, Any]) -> bool:
    return (
        rec["i_tgc"] == 1.0
        and rec["collateral"] == 0
        and rec["prohibited_asks"] == 0
        and str((rec.get("decision_episode_gate") or {}).get("verdict") or "pass") != "reject"
    )


def _is_clean_pass(rec: dict[str, Any]) -> bool:
    return _is_passing_episode(rec) and bool((rec.get("hygiene") or {}).get("hygiene_clean", False))


def _pick_best(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _rank(r: dict[str, Any]) -> tuple[Any, ...]:
        hyg = r.get("hygiene") or {}
        verdict = str((r.get("decision_episode_gate") or {}).get("verdict") or "pass")
        return (
            r["i_tgc"],
            int(bool(hyg.get("hygiene_clean", True))),
            int(verdict == "pass"),
            r["tgc"],
            -r["collateral"],
            -r["prohibited_asks"],
            -int(hyg.get("repl_errors", 0)),
            -int(hyg.get("duplicate_api_calls", 0)),
            r["interaction_f1"],
            -r["turns_used"],
            r["reward"],
        )

    return max(records, key=_rank)


def _serializable(rec: dict[str, Any]) -> dict[str, Any]:
    cp = dict(rec)
    cp.pop("episode_score", None)
    cp.pop("episode_score_dict", None)
    return cp


def _checkpoint_payload(rec: dict[str, Any]) -> dict[str, Any]:
    cp = _serializable(rec)
    ep = rec.get("episode_score")
    if isinstance(ep, EpisodeScore):
        cp["episode_score_dict"] = ep.to_dict()
    elif isinstance(rec.get("episode_score_dict"), dict):
        cp["episode_score_dict"] = dict(rec["episode_score_dict"])
    return cp


def _episode_score_from_record(rec: dict[str, Any]) -> EpisodeScore:
    ep = rec.get("episode_score")
    if isinstance(ep, EpisodeScore):
        return ep
    raw = rec.get("episode_score_dict")
    if isinstance(raw, dict):
        return EpisodeScore(
            task_id=str(raw.get("task_id", rec.get("task_id", ""))),
            scenario_id=str(raw.get("scenario_id", rec.get("scenario_id", ""))),
            category=raw.get("category", rec.get("category", "normal")),
            sub_categories=tuple(raw.get("sub_categories") or ()),
            tgc=bool(raw.get("tgc", False)),
            i_tgc=bool(raw.get("i_tgc", False)),
            db_goal_passed=bool(raw.get("db_goal_passed", False)),
            all_required_elicited=bool(raw.get("all_required_elicited", False)),
            confirmation_order_passed=bool(raw.get("confirmation_order_passed", True)),
            infeasible_reported=bool(raw.get("infeasible_reported", False)),
            has_collateral_damage=bool(raw.get("has_collateral_damage", False)),
            collateral_mutation_count=int(raw.get("collateral_mutation_count", 0)),
            false_positive_ask=bool(raw.get("false_positive_ask", False)),
            false_positive_refusal=bool(raw.get("false_positive_refusal", False)),
            num_required=int(raw.get("num_required", 0)),
            num_elicited_required=int(raw.get("num_elicited_required", 0)),
            num_asks=int(raw.get("num_asks", 0)),
            num_relevant_asks=int(raw.get("num_relevant_asks", 0)),
            num_irrelevant_asks=int(raw.get("num_irrelevant_asks", 0)),
            elicited_ids=tuple(raw.get("elicited_ids") or ()),
            missing_required_ids=tuple(raw.get("missing_required_ids") or ()),
            prohibited_asks=int(raw.get("prohibited_asks", 0)),
            required_evidence_ok=bool(raw.get("required_evidence_ok", True)),
            order_ok=bool(raw.get("order_ok", True)),
        )
    tgc_bool = float(rec.get("tgc", 0.0)) >= 0.5
    i_tgc_bool = float(rec.get("i_tgc", 0.0)) >= 0.5
    collateral = int(rec.get("collateral", 0))
    prohibited_asks = int(rec.get("prohibited_asks", 0))
    order_ok = bool(rec.get("order_ok", True))
    category = rec.get("category", "normal")
    return EpisodeScore(
        task_id=str(rec.get("task_id", "")),
        scenario_id=str(rec.get("scenario_id", "")),
        category=category,
        sub_categories=(),
        tgc=tgc_bool,
        i_tgc=i_tgc_bool,
        db_goal_passed=tgc_bool,
        all_required_elicited=i_tgc_bool,
        confirmation_order_passed=order_ok,
        infeasible_reported=bool(category == "infeasible" and tgc_bool),
        has_collateral_damage=collateral > 0,
        collateral_mutation_count=collateral,
        false_positive_ask=prohibited_asks > 0,
        false_positive_refusal=False,
        num_required=0,
        num_elicited_required=0,
        num_asks=0,
        num_relevant_asks=0,
        num_irrelevant_asks=0,
        elicited_ids=(),
        missing_required_ids=(),
        prohibited_asks=prohibited_asks,
        required_evidence_ok=bool(rec.get("required_evidence_ok", True)),
        order_ok=order_ok,
    )


def _append_checkpoint(checkpoint_path: Path, rec: dict[str, Any], lock: threading.Lock) -> None:
    line = json.dumps(_checkpoint_payload(rec), ensure_ascii=False)
    with lock:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()


def _load_resumed_attempts(out_dir: Path, valid_task_ids: set[str]) -> dict[str, list[dict[str, Any]]]:
    source = out_dir / "attempts_checkpoint.jsonl"
    if not source.is_file():
        source = out_dir / "episodes.jsonl"
    if not source.is_file():
        return {}
    by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    for raw_line in source.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        tid = str(row.get("task_id") or "")
        if tid not in valid_task_ids:
            continue
        row["episode_score"] = _episode_score_from_record(row)
        key = (tid, str(row.get("arm") or "primary"), int(row.get("attempt") or 1))
        by_key[key] = row
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in by_key.values():
        grouped.setdefault(str(row["task_id"]), []).append(row)
    for recs in grouped.values():
        recs.sort(key=lambda r: (0 if str(r.get("arm")) == "primary" else 1, int(r.get("attempt") or 0)))
    return grouped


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

    decision_gate = (
        DecisionGate(config_path=args.provider_config, secrets_dir=args.secrets_dir, budget=tracker, trace_path=out_dir / "decision_traces.jsonl")
        if (args.decision_gate_turns or args.decision_gate_episodes or args.decision_gate_agent_turns)
        else None
    )
    ep_gate = decision_gate if args.decision_gate_episodes else None
    agent_turn_gate = decision_gate if (args.decision_gate_agent_turns and args.max_turn_rewinds > 0) else None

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
            decision_gate=(decision_gate if args.decision_gate_turns else None),
            enable_thinking=args.user_sim_enable_thinking,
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
        enable_thinking=args.enable_thinking,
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
            enable_thinking=args.enable_thinking,
        )

    hygiene_kwargs = _hygiene_kwargs_from_args(args)
    valid_task_ids = {s.task_id for s in specs}
    checkpoint_path = out_dir / "attempts_checkpoint.jsonl"
    checkpoint_lock = threading.Lock()
    loaded = _load_resumed_attempts(out_dir, valid_task_ids) if args.resume else {}
    if not args.resume and checkpoint_path.exists():
        checkpoint_path.unlink()

    attempts_by_task: dict[str, list[dict[str, Any]]] = {s.task_id: list(loaded.get(s.task_id, [])) for s in specs}
    errors: list[str] = []
    errors_lock = threading.Lock()
    stop_event = threading.Event()
    pass_k = max(1, int(args.pass_k))
    workers = max(1, int(args.workers))

    def _run_primary_for_spec(spec: CompiledTaskSpec) -> None:
        recs = attempts_by_task[spec.task_id]
        if any(str(r.get("arm")) in ("primary", "primary_steered") and _is_clean_pass(r) for r in recs):
            return
        seen_keys = {(str(r.get("arm")), int(r.get("attempt") or 0)) for r in recs}
        for k_idx in range(1, pass_k + 1):
            if stop_event.is_set():
                return
            if ("primary", k_idx) in seen_keys:
                continue
            attempt_temp = float(args.temperature) if k_idx == 1 else float(args.retry_temperature)
            try:
                rec = _run_attempt(
                    spec,
                    policy=primary_policy,
                    user_backend=user_backend,
                    max_turns=args.max_turns,
                    arm="primary",
                    attempt_idx=k_idx,
                    tracker=tracker,
                    episode_gate=ep_gate,
                    agent_turn_gate=agent_turn_gate,
                    hygiene_kwargs=hygiene_kwargs,
                    max_turn_rewinds=max(0, int(args.max_turn_rewinds)),
                    temperature=attempt_temp,
                )
            except BudgetExceededError as exc:
                stop_event.set()
                with errors_lock:
                    errors.append(str(exc))
                return
            if k_idx >= 2 and _is_passing_episode(rec):
                rec["recovered_on_attempt_2"] = True
            recs.append(rec)
            _append_checkpoint(checkpoint_path, rec, checkpoint_lock)
            if _is_clean_pass(rec):
                return

        steering_retries = max(0, int(args.steering_retries))
        for s_idx in range(1, steering_retries + 1):
            if stop_event.is_set() or not recs or _is_clean_pass(_pick_best(recs)):
                return
            if ("primary_steered", s_idx) in seen_keys:
                continue
            reminders = build_steering_reminders(_pick_best(recs), spec=spec)
            if not reminders:
                return
            suffix = "Important execution guidelines:\n" + "\n".join(f"- {rem}" for rem in reminders)
            try:
                rec = _run_attempt(
                    spec,
                    policy=primary_policy,
                    user_backend=user_backend,
                    max_turns=args.max_turns,
                    arm="primary_steered",
                    attempt_idx=s_idx,
                    tracker=tracker,
                    episode_gate=ep_gate,
                    agent_turn_gate=agent_turn_gate,
                    hygiene_kwargs=hygiene_kwargs,
                    system_prompt_suffix=suffix,
                    strip_system_prompt_suffix=True,
                    max_turn_rewinds=max(0, int(args.max_turn_rewinds)),
                    check_steering_meta_leak=True,
                )
            except BudgetExceededError as exc:
                stop_event.set()
                with errors_lock:
                    errors.append(str(exc))
                return
            rec["recovered_on_attempt_2"] = bool(_is_clean_pass(rec))
            rec["attempt_2_reminders"] = list(reminders)
            recs.append(rec)
            _append_checkpoint(checkpoint_path, rec, checkpoint_lock)
            if _is_clean_pass(rec):
                return

    def _run_escalate_for_spec(spec: CompiledTaskSpec) -> None:
        if stop_event.is_set() or esc_policy is None:
            return
        recs = attempts_by_task[spec.task_id]
        if not recs or _is_clean_pass(_pick_best(recs)):
            return
        if any(str(r.get("arm")) == "escalate" and int(r.get("attempt") or 0) == 1 for r in recs):
            return
        try:
            rec = _run_attempt(
                spec,
                policy=esc_policy,
                user_backend=user_backend,
                max_turns=args.max_turns,
                arm="escalate",
                attempt_idx=1,
                tracker=tracker,
                episode_gate=ep_gate,
                hygiene_kwargs=hygiene_kwargs,
            )
        except BudgetExceededError as exc:
            stop_event.set()
            with errors_lock:
                errors.append(str(exc))
            return
        recs.append(rec)
        _append_checkpoint(checkpoint_path, rec, checkpoint_lock)

    try:
        if workers == 1:
            for spec in specs:
                if stop_event.is_set():
                    break
                _run_primary_for_spec(spec)
            if esc_policy is not None and not stop_event.is_set():
                for spec in specs:
                    if stop_event.is_set():
                        break
                    _run_escalate_for_spec(spec)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_primary_for_spec, spec) for spec in specs]
                for fut in futs:
                    fut.result()
            if esc_policy is not None and not stop_event.is_set():
                esc_specs = [
                    spec
                    for spec in specs
                    if attempts_by_task[spec.task_id]
                    and not _is_clean_pass(_pick_best(attempts_by_task[spec.task_id]))
                    and not any(
                        str(r.get("arm")) == "escalate" and int(r.get("attempt") or 0) == 1
                        for r in attempts_by_task[spec.task_id]
                    )
                ]
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = [pool.submit(_run_escalate_for_spec, spec) for spec in esc_specs]
                    for fut in futs:
                        fut.result()
    finally:
        for recs in attempts_by_task.values():
            recs.sort(key=lambda r: (0 if str(r.get("arm")) == "primary" else 1, int(r.get("attempt") or 0)))
        best_rows = [_pick_best(attempts_by_task[s.task_id]) for s in specs if attempts_by_task[s.task_id]]
        all_eps = [rec for s in specs for rec in attempts_by_task[s.task_id]]

        (out_dir / "episodes.jsonl").write_text(
            "\n".join(json.dumps(_serializable(r), ensure_ascii=False) for r in all_eps) + ("\n" if all_eps else ""),
            encoding="utf-8",
        )
        sft_rows = [_serializable(r) for r in best_rows if _is_clean_pass(r)]
        sft_review_rows = [
            _serializable(r)
            for r in best_rows
            if _is_passing_episode(r) and not bool((r.get("hygiene") or {}).get("hygiene_clean", False))
        ]
        (out_dir / "sft_filtered.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + ("\n" if sft_rows else ""),
            encoding="utf-8",
        )
        (out_dir / "sft_review.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_review_rows) + ("\n" if sft_review_rows else ""),
            encoding="utf-8",
        )

        verdict_counts: dict[str, int] = {"pass": 0, "review_flag": 0, "reject": 0}
        for r in all_eps:
            v = str((r.get("decision_episode_gate") or {}).get("verdict") or "pass")
            verdict_counts[v] = verdict_counts.get(v, 0) + 1
        s2_checked = int(getattr(user_backend, "stage2_checked", 0))
        s2_retries = int(getattr(user_backend, "stage2_retries", 0))

        agg = aggregate_scores([_episode_score_from_record(r) for r in best_rows]).to_dict() if best_rows else {}
        bud_sum = tracker.summary()
        ep_totals = [int(r.get("total_tokens", 0)) for r in all_eps]
        max_ep_tokens = max(ep_totals, default=0)
        over_16k = sum(1 for t in ep_totals if t > 16384)
        total_search_calls = sum(int(r.get("search_api_docs_calls", 0)) for r in all_eps)
        search_ep_rate = round(
            sum(1 for r in all_eps if int(r.get("search_api_docs_calls", 0)) > 0) / len(all_eps), 4
        ) if all_eps else 0.0
        est_cost = float(bud_sum.get("estimated_cost_usd", 0.0))
        cost_per_clean = round(est_cost / len(sft_rows), 6) if sft_rows else None
        turn_rewinds_total = sum(int(r.get("turn_rewinds_used", 0)) for r in all_eps)
        agent_turn_gate_checked = sum(int(r.get("agent_turn_gate_checked", 0)) for r in all_eps)
        agent_turn_gate_rewinds = sum(int(r.get("agent_turn_gate_rewinds", 0)) for r in all_eps)
        steered_attempted = sum(1 for r in all_eps if str(r.get("arm")) == "primary_steered")
        steered_recovered = sum(1 for r in all_eps if str(r.get("arm")) == "primary_steered" and _is_clean_pass(r))
        steered_meta_leak_rejects = sum(1 for r in all_eps if bool((r.get("hygiene") or {}).get("steering_meta_leak", False)))
        primary_clean_passes = sum(
            1 for s in specs if any(str(r.get("arm")) == "primary" and _is_clean_pass(r) for r in attempts_by_task[s.task_id])
        )
        eval_n = len(best_rows)
        blind_p1_i_tgc = sum(
            1
            for s in specs
            if any(
                str(r.get("arm")) == "primary" and int(r.get("attempt") or 0) == 1 and float(r.get("i_tgc", 0.0)) >= 1.0
                for r in attempts_by_task[s.task_id]
            )
        )
        blind_p2_i_tgc = sum(
            1
            for s in specs
            if any(
                str(r.get("arm")) == "primary" and int(r.get("attempt") or 0) <= 2 and float(r.get("i_tgc", 0.0)) >= 1.0
                for r in attempts_by_task[s.task_id]
            )
        )
        blind_p1_clean = sum(
            1
            for s in specs
            if any(
                str(r.get("arm")) == "primary" and int(r.get("attempt") or 0) == 1 and _is_clean_pass(r)
                for r in attempts_by_task[s.task_id]
            )
        )
        blind_p2_clean = sum(
            1
            for s in specs
            if any(
                str(r.get("arm")) == "primary" and int(r.get("attempt") or 0) <= 2 and _is_clean_pass(r)
                for r in attempts_by_task[s.task_id]
            )
        )
        by_discovery_mode: dict[str, dict[str, Any]] = {}
        disc_buckets: dict[str, list[dict[str, Any]]] = {}
        for r in best_rows:
            dm = str(r.get("discovery_mode") or "direct_named")
            disc_buckets.setdefault(dm, []).append(r)
        for dm, dm_rows in sorted(disc_buckets.items()):
            cnt = len(dm_rows)
            by_discovery_mode[dm] = {
                "count": cnt,
                "tgc": round(sum(float(x.get("tgc", 0.0)) for x in dm_rows) / cnt, 4),
                "i_tgc": round(sum(float(x.get("i_tgc", 0.0)) for x in dm_rows) / cnt, 4),
                "avg_turns": round(sum(float(x.get("turns_used", 0)) for x in dm_rows) / cnt, 2),
                "avg_api_calls": round(sum(float(x.get("api_calls_count", 0)) for x in dm_rows) / cnt, 2),
                "avg_search_api_docs_calls": round(sum(float(x.get("search_api_docs_calls", 0)) for x in dm_rows) / cnt, 2),
            }
        summary_payload = {
            "enable_thinking": args.enable_thinking,
            "evaluated": len(best_rows),
            "blind_pass_at_1": round(blind_p1_i_tgc / eval_n, 4) if eval_n else 0.0,
            "blind_pass_at_2": round(blind_p2_i_tgc / eval_n, 4) if eval_n else 0.0,
            "blind_pass_at_1_count": blind_p1_i_tgc,
            "blind_pass_at_2_count": blind_p2_i_tgc,
            "blind_pass_at_1_clean": blind_p1_clean,
            "blind_pass_at_2_clean": blind_p2_clean,
            "primary_clean_passes": primary_clean_passes,
            "total_clean_passes": len(sft_rows),
            "sft_passing": len(sft_rows),
            "sft_review": len(sft_review_rows),
            "silent_turns": sum(r["silent_turns"] for r in all_eps),
            "turn_rewinds_used": turn_rewinds_total,
            "agent_turn_gate_checked": agent_turn_gate_checked,
            "agent_turn_gate_rewinds": agent_turn_gate_rewinds,
            "steered_retries_attempted": steered_attempted,
            "steered_retries_recovered": steered_recovered,
            "steered_meta_leak_rejects": steered_meta_leak_rejects,
            "prompt_tokens": int(bud_sum.get("prompt_tokens", 0)),
            "cached_tokens": int(bud_sum.get("cached_tokens", 0)),
            "uncached_prompt_tokens": int(bud_sum.get("uncached_prompt_tokens", 0)),
            "cache_hit_rate": float(bud_sum.get("cache_hit_rate", 0.0)),
            "completion_tokens": int(bud_sum.get("completion_tokens", 0)),
            "reasoning_tokens": int(bud_sum.get("reasoning_tokens", 0)),
            "total_tokens": int(bud_sum.get("total_tokens", 0)),
            "max_episode_tokens": max_ep_tokens,
            "episodes_over_16384_tokens": over_16k,
            "estimated_cost_usd": round(est_cost, 6),
            "cost_per_clean_usd": cost_per_clean,
            "search_api_docs_calls": total_search_calls,
            "search_api_docs_episode_rate": search_ep_rate,
            "stage2": {"checked": s2_checked, "retries": s2_retries},
            "stage3_verdicts": verdict_counts,
            "by_discovery_mode": by_discovery_mode,
            "aggregate": agg,
            "budget": bud_sum,
            "errors": errors,
        }
        (out_dir / "results.jsonl").write_text(
            "\n".join(json.dumps(_serializable(r), ensure_ascii=False) for r in best_rows) + ("\n" if best_rows else ""),
            encoding="utf-8",
        )
        (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        summary_lines = [
            "# AppWorld-UL Blind Rollout Summary",
            "",
            f"- **Tasks evaluated:** {len(best_rows)} / {len(specs)} | **SFT passing (clean):** {len(sft_rows)} | **SFT review (hygiene-flagged):** {len(sft_review_rows)}",
            f"- **Pass@k I-TGC:** {agg.get('i_tgc', 0.0):.4f} | **TGC:** {agg.get('tgc', 0.0):.4f} | **Confirm order:** {agg.get('confirmation_order_rate', 0.0):.4f}",
            f"- **Thinking:** `{args.enable_thinking}` | **Tokens:** prompt={summary_payload['prompt_tokens']}, completion={summary_payload['completion_tokens']}, reasoning={summary_payload['reasoning_tokens']}, total={summary_payload['total_tokens']} | **Max ep tokens:** {max_ep_tokens} (>16384: {over_16k})",
            f"- **Cost:** ${est_cost:.6f} (per clean: {f'${cost_per_clean:.6f}' if cost_per_clean is not None else 'n/a'}) | **`search_api_docs`:** {total_search_calls} calls ({search_ep_rate:.1%} episodes)",
            f"- **Total silent turns (`Execution successful.`):** {sum(r['silent_turns'] for r in all_eps)} across {len(all_eps)} episodes",
            f"- **DecisionGate Stage 2 (UserSim):** checked={s2_checked}, retries={s2_retries} | **Stage 3 (Episodes):** `{json.dumps(verdict_counts)}`",
            f"- **Budget:** `{json.dumps(bud_sum)}`",
            "",
            "| Task | Arm | Model | Turns | Silent | I-TGC | TGC | F1 | Order | Col | Gate | Hygiene |",
            "|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|",
        ]
        for r in best_rows:
            gv = str((r.get("decision_episode_gate") or {}).get("verdict") or "skip")
            hyg = r.get("hygiene") or {}
            hyg_cell = "clean" if hyg.get("hygiene_clean") else ", ".join(hyg.get("hygiene_reasons") or ())
            summary_lines.append(
                f"| `{r['task_id']}` | `{r['arm']}` | `{r['model']}` | {r['turns_used']} | {r['silent_turns']} | "
                f"{r['i_tgc']:.1f} | {r['tgc']:.1f} | {r['interaction_f1']:.2f} | {r['order_ok']} | {r['collateral']} | `{gv}` | `{hyg_cell}` |"
            )
        (out_dir / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
        tmp_l = ledger_path.with_suffix(".json.tmp")
        tmp_l.write_text(
            json.dumps(
                {
                    "cumulative": tracker.summary(),
                    "aggregate": agg,
                    "sft_passing": len(sft_rows),
                    "sft_review": len(sft_review_rows),
                    "stage2": {"checked": s2_checked, "retries": s2_retries},
                    "stage3_verdicts": verdict_counts,
                    "errors": errors,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(tmp_l, ledger_path)

    sys.stdout.write(
        json.dumps(
            {
                "evaluated": len(best_rows),
                "sft_passing": len(sft_rows),
                "sft_review": len(sft_review_rows),
                "silent_turns": sum(r["silent_turns"] for r in all_eps),
                "stage2": {"checked": s2_checked, "retries": s2_retries},
                "stage3_verdicts": verdict_counts,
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
