#!/usr/bin/env python
"""Reusable friend-showcase HTML renderer for AppWorld-UL live rollouts & generated tasks."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.runtime import load_arrow_jsonl  # noqa: E402
from projects.appworld_ul.compiler.schema import CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.compiler.schema_helpers import humanize_identifier  # noqa: E402
from projects.appworld_ul.datagen.balancer import (  # noqa: E402
    DiversityBalancer,
    extract_app_topology,
    extract_discovery_mode,
    extract_interaction_rounds,
    extract_task_action_kind,
)
from projects.appworld_ul.scaffold.protocol import extract_code_block, strip_think_blocks  # noqa: E402

_THINK_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n.*?```", re.IGNORECASE | re.DOTALL)
_APIS_CALL_RE = re.compile(r"\bapis\.([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)\s*\(")

_DISCOVERY_LABELS: dict[str, tuple[str, str]] = {
    "hub_note_message": ("Cross-App Note Clue", "badge-note"),
    "relational_ranked": ("Relational / Ranked Hunt", "badge-ranked"),
    "direct_named": ("Direct Multi-App", "badge-direct"),
}
_TOPOLOGY_LABELS: dict[str, str] = {
    "single_app_deep": "Single App Deep",
    "cross_app_read_act": "Cross-App Read -> Act",
    "two_app_write": "2-App Coordinated Write",
    "three_app_chain": "3-App Causal Chain",
}
_ROUNDS_LABELS: dict[str, str] = {
    "rounds_0": "0 Rounds (Direct)",
    "rounds_1": "1 Round Clarification",
    "rounds_2": "2 Rounds Multi-Turn",
    "rounds_3": "3+ Rounds Multi-Turn",
}
_CATEGORY_LABELS: dict[str, str] = {
    "normal": "Direct / No Complication",
    "underspecified": "Missing Details",
    "infeasible": "Blocked / Invalid Input",
    "confirmation": "Confirmation Required",
    "compositional": "Multi-Step Complication",
}
_ARCHETYPE_LABELS: dict[str, str] = {
    "W1_cross_app_set_diff": "Cross-App Set Gap",
    "W2_paginated_scan_batch": "Paginated Scan & Batch",
    "W3_state_machine_gate": "Lifecycle State Check",
    "W4_cross_app_reconcile": "Cross-App Reconciliation",
    "W5_temporal_arithmetic": "Schedule & Date Arithmetic",
    "W6_container_lifecycle": "Collection & Container Update",
    "W7_prose_extraction_action": "Note & Memo Extraction",
    "W8_readonly_analytical_qa": "Read-Only Analytical Q&A",
}
_ACTION_LABELS: dict[str, str] = {
    "readonly": "Read-Only Query",
    "update": "Update Record",
    "create": "Create Record",
    "delete": "Delete Record",
    "state_transition": "Lifecycle Transition",
    "collection_membership": "Collection Membership",
    "blob_store": "Attachment / Blob",
    "batch_from_collection": "Batch Action",
}
_OP_LABELS: dict[str, str] = {
    "U1_db_entity_collision": "Duplicate Record Disambiguation",
    "U2_cross_app_partial_ref": "Partial Name Clarification",
    "U3_missing_implicit_constraint": "Missing Selection Limit",
    "U4_missing_write_param": "Missing Required Input",
    "U5_supervisor_choice": "Saved Address / Card Choice",
    "F1_bad_target_api_error": "Wrong Record Reference",
    "F2_wrong_timeframe_or_relocated": "Relocated / Empty Folder",
    "F3_temporal_or_stock_violation": "Invalid Date or Stock Limit",
    "F4_missing_api_capability_pivot": "Unavailable Feature Fallback",
    "F5_true_abort": "Blocked Lifecycle State",
    "F6_wrong_user_fact": "Incorrect User Assumption",
    "C0_negative_control": "Safe Direct Execution",
    "C1_conditional_trigger_positive": "Threshold Approval Check",
    "C2_selective_n_candidates": "Selective Candidate Approval",
    "C3_cross_app_discrepancy": "Cross-App Mismatch Check",
    "C4_denied_confirmation": "Declined Approval (Cancel)",
    "C4_deny_pivot": "Declined Primary -> Alternate Record",
    "CASCADE_user_mistake": "Count Mismatch Follow-Up",
    "CASCADE_invalid_param": "Rejected Input Fallback",
}
_NOISE_LABELS: dict[str, str] = {
    "clean": "Clean prose",
    "lowercase_casual": "Lowercase casual",
    "typos_abbrev": "Typos & abbreviations",
    "fragmented_rushed": "Short & rushed",
}
_JARGON_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bI-TGC\b"), "Interactive Goal Pass"),
    (re.compile(r"\bTGC\b"), "Goal Pass"),
    (re.compile(r"\bProofGate\b", re.IGNORECASE), "compile check"),
    (re.compile(r"\bDecisionGate\b", re.IGNORECASE), "quality check"),
    (re.compile(r"\bk_allowed\b", re.IGNORECASE), "hidden user answers"),
    (re.compile(r"\b(?:U[1-5]|C[0-4]|F[1-6]|W[1-8])\b"), "workflow check"),
)


def _plain_english(text: str) -> str:
    out = str(text or "")
    for pat, repl in _JARGON_REPLACEMENTS:
        out = pat.sub(repl, out)
    return out


def _extract_think_and_prose(content: str) -> tuple[str, str, str]:
    """Return ``(thinking, prose, code)`` from a raw assistant message."""
    raw = str(content or "")
    thinks = [m.group(1).strip() for m in _THINK_RE.finditer(raw) if m.group(1).strip()]
    think = "\n\n".join(thinks)
    cleaned = strip_think_blocks(raw)
    code = extract_code_block(raw) or ""
    prose = _FENCE_RE.sub("", cleaned).strip()
    return think, prose, code


def _eval_simple_str(node: ast.AST, env: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue):
                inner = _eval_simple_str(v.value, env)
                parts.append(inner if inner is not None else "{...}")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _eval_simple_str(node.left, env)
        right = _eval_simple_str(node.right, env)
        if left is not None and right is not None:
            return left + right
    return None


def _extract_ask_user_calls(code: str) -> list[str]:
    """Extract all ``apis.supervisor.ask_user(...)`` question strings from a Python code block."""
    if not code or "ask_user" not in code:
        return []
    questions: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        for m in re.finditer(r"ask_user\s*\(\s*(?:question\s*=\s*)?(['\"])(.*?)\1", code, re.DOTALL):
            questions.append(m.group(2))
        return questions

    env: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            val = _eval_simple_str(node.value, env)
            if val is not None:
                env[node.targets[0].id] = val
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        is_ask = isinstance(fn, ast.Attribute) and fn.attr == "ask_user"
        if not is_ask:
            continue
        arg_node: ast.AST | None = node.args[0] if node.args else None
        if arg_node is None:
            for kw in node.keywords:
                if kw.arg == "question":
                    arg_node = kw.value
                    break
        if arg_node is not None:
            q = _eval_simple_str(arg_node, env)
            questions.append(q if q is not None else ast.unparse(arg_node))
        else:
            questions.append("")
    return questions


def _extract_complete_call(code: str) -> dict[str, str] | None:
    """Extract ``complete_task(answer=..., status=..., explanation=...)`` fields if present."""
    if not code or "complete_task" not in code:
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"status": "success", "answer": "", "explanation": ""}
    env: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            val = _eval_simple_str(node.value, env)
            if val is not None:
                env[node.targets[0].id] = val
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "complete_task":
            out = {"status": "success", "answer": "", "explanation": ""}
            for kw in node.keywords:
                if kw.arg in out:
                    s_val = _eval_simple_str(kw.value, env)
                    if s_val is not None:
                        out[kw.arg] = s_val
                    elif isinstance(kw.value, ast.Constant) and kw.value.value is not None:
                        out[kw.arg] = str(kw.value.value)
            return out
    return None


def _clean_observation(obs: str) -> str:
    txt = str(obs or "").strip()
    if txt.startswith("Observation:"):
        txt = txt[len("Observation:") :].strip()
    return txt


def build_episode_timeline(
    messages: list[dict[str, Any]],
    usersim_turns: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Parse ALL episode messages untruncated into chat bubbles and collapsible API step drawers."""
    timeline: list[dict[str, Any]] = []
    pending_steps: list[dict[str, Any]] = []
    step_num = 0
    ask_round = 0
    usersim_idx = 0
    usersim_think_count = 0
    us_list = list(usersim_turns or [])

    def _flush_tools() -> None:
        if not pending_steps:
            return
        api_names: list[str] = []
        for st in pending_steps:
            for a in st["apis"]:
                if a not in api_names:
                    api_names.append(a)
        summary = ", ".join(api_names[:5]) + (" ..." if len(api_names) > 5 else "")
        timeline.append(
            {
                "kind": "tool_group",
                "count": len(pending_steps),
                "summary": summary or "Python execution",
                "steps": list(pending_steps),
            }
        )
        pending_steps.clear()

    # Skip system prompt; process every remaining message end-to-end (NEVER truncate!)
    body = [m for m in messages if str(m.get("role", "")) != "system"]
    i = 0
    if body and str(body[0].get("role", "")) == "user":
        timeline.append({"kind": "user_turn1", "text": str(body[0].get("content", "")).strip()})
        i = 1

    while i < len(body):
        msg = body[i]
        role = str(msg.get("role", ""))
        if role != "assistant":
            i += 1
            continue
        think, prose, code = _extract_think_and_prose(str(msg.get("content", "")))
        obs_raw = ""
        if i + 1 < len(body) and str(body[i + 1].get("role", "")) == "user":
            obs_raw = _clean_observation(str(body[i + 1].get("content", "")))
            i += 2
        else:
            i += 1

        apis = list(dict.fromkeys(f"{a}.{fn}" for a, fn in _APIS_CALL_RE.findall(code)))
        ask_qs = _extract_ask_user_calls(code)
        comp = _extract_complete_call(code)

        if ask_qs:
            _flush_tools()
            for q_idx, q_text in enumerate(ask_qs):
                ask_round += 1
                us_rec: dict[str, Any] | None = None
                if usersim_idx < len(us_list):
                    us_rec = us_list[usersim_idx]
                    usersim_idx += 1
                q_display = (str(us_rec.get("question") or "").strip() if us_rec else "") or q_text.strip() or prose
                reply_text = str(us_rec.get("response") or "").strip() if us_rec else ""
                us_think = str(us_rec.get("thinking") or us_rec.get("reasoning") or "").strip() if us_rec else ""
                us_retried = bool(us_rec.get("retried", False)) if us_rec else False
                if us_think:
                    usersim_think_count += 1
                pre_obs = ""
                if not reply_text and obs_raw:
                    lines = [ln for ln in obs_raw.splitlines() if ln.strip()]
                    if lines:
                        reply_text = lines[-1]
                        if len(lines) > 1:
                            pre_obs = "\n".join(lines[:-1])
                elif reply_text and obs_raw and reply_text in obs_raw:
                    idx_pos = obs_raw.rfind(reply_text)
                    pre_obs = obs_raw[:idx_pos].strip()

                timeline.append(
                    {
                        "kind": "agent_ask",
                        "round_num": ask_round,
                        "think": think if q_idx == 0 else "",
                        "text": q_display,
                        "code": code,
                        "pre_obs": pre_obs,
                    }
                )
                timeline.append(
                    {
                        "kind": "user_reply",
                        "round_num": ask_round,
                        "text": reply_text or "(no reply captured)",
                        "usersim_think": us_think,
                        "usersim_retried": us_retried,
                    }
                )
            continue

        if comp is not None:
            _flush_tools()
            final_text = comp["answer"] or comp["explanation"] or prose or f"Task marked {comp['status']}."
            timeline.append(
                {
                    "kind": "agent_final",
                    "status": comp["status"],
                    "think": think,
                    "text": final_text,
                    "code": code,
                }
            )
            continue

        step_num += 1
        pending_steps.append(
            {
                "step": step_num,
                "think": think,
                "prose": prose,
                "code": code,
                "apis": apis,
                "obs": obs_raw,
            }
        )

    _flush_tools()
    return timeline, ask_round, step_num, usersim_think_count


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def build_showcase_data(
    *,
    dataset_jsonl: Path,
    rollout_dir: Path,
    audit_json: Path | None = None,
    title: str = "AppWorld-UL v7.10 — Live Interactive Conversations & Thinking Showcase",
    subtitle: str = "",
) -> dict[str, Any]:
    """Assemble plain-English JSON payload for the friend-showcase HTML renderer."""
    rows = load_arrow_jsonl(dataset_jsonl)
    specs_by_id: dict[str, CompiledTaskSpec] = {}
    tasks_payload: list[dict[str, Any]] = []

    for row in rows:
        spec = CompiledTaskSpec.model_validate_json(row.spec_json)
        specs_by_id[spec.task_id] = spec
        disc = extract_discovery_mode(spec)
        disc_lbl, disc_cls = _DISCOVERY_LABELS.get(disc, (humanize_identifier(disc).title(), "badge-direct"))
        topo = extract_app_topology(spec)
        topo_lbl = _TOPOLOGY_LABELS.get(topo, humanize_identifier(topo).title())
        rnds = extract_interaction_rounds(spec)
        rnds_lbl = _ROUNDS_LABELS.get(rnds, rnds)
        act = extract_task_action_kind(spec)
        act_lbl = _ACTION_LABELS.get(act, humanize_identifier(act).title())
        cat_lbl = _CATEGORY_LABELS.get(spec.category, humanize_identifier(spec.category).title())
        p_card = spec.world_ir.persona_card
        diff_rows = sum(len(v) for v in (spec.verifier.expected_db_diff or {}).values())
        exp_checks = [_plain_english(str(c)) for c in ((spec.perturbation.params or {}).get("expected_checks") or ())]
        p_ctx = dict(spec.coarse_prompt.persona_context or {})
        raw_noise = str(p_ctx.get("writing_noise") or getattr(p_card, "writing_noise", "clean") or "clean")
        tasks_payload.append(
            {
                "task_id": spec.task_id,
                "domain": humanize_identifier(spec.world_ir.domain).title(),
                "discovery": disc,
                "discovery_label": disc_lbl,
                "discovery_badge_cls": disc_cls,
                "topology": topo,
                "topology_label": topo_lbl,
                "rounds_key": rnds,
                "rounds_label": rnds_lbl,
                "category": spec.category,
                "category_label": cat_lbl,
                "action_label": act_lbl,
                "diff_rows": diff_rows,
                "apps": [humanize_identifier(a.name) for a in spec.world_ir.apps],
                "setting_kind": str(p_card.setting_kind or "Personal").title(),
                "writing_noise": _NOISE_LABELS.get(raw_noise, "Clean prose"),
                "prompt": spec.prompt,
                "withheld_targets": list(spec.coarse_prompt.discoverable_from_db or ()),
                "expected_checks": exp_checks,
                "hidden_answers": [{"answer": k.answer} for k in spec.k_allowed],
            }
        )

    best_results = _load_jsonl(rollout_dir / "results.jsonl")
    all_episodes = _load_jsonl(rollout_dir / "episodes.jsonl") or best_results
    summary = json.loads((rollout_dir / "summary.json").read_text(encoding="utf-8")) if (rollout_dir / "summary.json").is_file() else {}
    usersim_all = [r for r in _load_jsonl(rollout_dir / "usersim_traces.jsonl") if r.get("stage") == "USERSIM_TURN"]
    audit = json.loads(audit_json.read_text(encoding="utf-8")) if (audit_json and audit_json.is_file()) else {}
    all_specs = list(specs_by_id.values())
    if all_specs:
        dc = dict(audit.get("distribution_coverage") or DiversityBalancer().coverage_report(all_specs))
        n_specs = len(all_specs)

        def _tbl(counts: Counter[str], targets: dict[str, float]) -> dict[str, Any]:
            keys = list(dict.fromkeys([*targets.keys(), *sorted(counts.keys())]))
            return {
                k: {
                    "target_share": round(float(targets.get(k, 0.0)), 4),
                    "actual_count": int(counts.get(k, 0)),
                    "actual_share": round(int(counts.get(k, 0)) / n_specs, 4),
                }
                for k in keys
            }

        depth_c: Counter[str] = Counter()
        page_c: Counter[str] = Counter()
        persona_c: Counter[str] = Counter()
        for sp in all_specs:
            pp = sp.perturbation.params or {}
            pc = sp.coarse_prompt.persona_context or {}
            depth_c[str(pp.get("workflow_depth") or ("analytical_qa" if sp.verifier.expect_zero_mutations and not sp.verifier.expect_infeasible_report else "single_write"))] += 1
            page_c[str(pp.get("page_target") or "page_1_or_any")] += 1
            persona_c[str(pc.get("persona_style") or sp.coarse_prompt.style_persona or "calm_clear")] += 1
        dc["workflow_depth"] = _tbl(
            depth_c,
            {"multi_app_chain": 0.45, "batch_multi_row": 0.20, "single_write_or_transition_or_delete": 0.20, "analytical_qa": 0.15},
        )
        dc["page_target"] = _tbl(page_c, {"page_2_plus": 0.40, "page_1_or_any": 0.60})
        dc["persona_style"] = _tbl(
            persona_c,
            {"calm_clear": 0.25, "terse_busy": 0.25, "casual_mobile": 0.25, "matter_of_fact": 0.25},
        )
        audit["distribution_coverage"] = dc

    attempts_by_task: dict[str, list[dict[str, Any]]] = {}
    for ep in all_episodes:
        attempts_by_task.setdefault(str(ep.get("task_id") or ""), []).append(ep)

    us_by_task: dict[str, list[dict[str, Any]]] = {}
    for u in usersim_all:
        us_by_task.setdefault(str(u.get("task_id") or ""), []).append(u)

    episodes_payload: list[dict[str, Any]] = []
    by_disc_stats: dict[str, dict[str, Any]] = {}
    round_counts: dict[str, int] = {"rounds_0": 0, "rounds_1": 0, "rounds_2plus": 0}
    total_us_think = 0
    total_us_turns = len(usersim_all)
    total_us_retries = sum(1 for u in usersim_all if u.get("retried"))

    for idx, rec in enumerate(best_results, start=1):
        tid = str(rec.get("task_id") or "")
        spec = specs_by_id.get(tid)
        disc = str(rec.get("discovery_mode") or (extract_discovery_mode(spec) if spec else "direct_named"))
        disc_lbl, disc_cls = _DISCOVERY_LABELS.get(disc, (humanize_identifier(disc).title(), "badge-direct"))
        topo = extract_app_topology(spec) if spec else "cross_app_read_act"
        topo_lbl = _TOPOLOGY_LABELS.get(topo, humanize_identifier(topo).title())
        rnds = extract_interaction_rounds(spec) if spec else "rounds_0"
        rnds_lbl = _ROUNDS_LABELS.get(rnds, rnds)
        act = extract_task_action_kind(spec) if spec else "update"
        act_lbl = _ACTION_LABELS.get(act, humanize_identifier(act).title())
        cat = str(rec.get("category") or (spec.category if spec else "normal"))
        cat_lbl = _CATEGORY_LABELS.get(cat, humanize_identifier(cat).title())
        arch_lbl = _ARCHETYPE_LABELS.get(str(rec.get("archetype") or ""), "Multi-App Workflow")
        domain_lbl = humanize_identifier(spec.world_ir.domain).title() if spec else "Compiled World"
        ops_lbls = [_OP_LABELS.get(op, humanize_identifier(op).title()) for op in (spec.perturbation.ops if spec else ())] or ["Direct / No Complication"]
        p_card = spec.world_ir.persona_card if spec else None
        p_ctx_e = dict(spec.coarse_prompt.persona_context or {}) if spec else {}
        raw_noise_e = str(p_ctx_e.get("writing_noise") or getattr(p_card, "writing_noise", "clean") or "clean")
        noise_lbl = _NOISE_LABELS.get(raw_noise_e, "Clean prose")
        setting_lbl = str(p_card.setting_kind if p_card else "Personal").title()
        apps = [humanize_identifier(a.name) for a in spec.world_ir.apps] if spec else []

        # Match usersim turns for the winning attempt (last N asks of this task if multiple attempts)
        task_us = us_by_task.get(tid, [])
        msgs = list(rec.get("messages") or [])
        ask_calls_in_best = sum(
            len(_extract_ask_user_calls(extract_code_block(str(m.get("content", ""))) or ""))
            for m in msgs
            if str(m.get("role", "")) == "assistant"
        )
        matched_us = task_us[-ask_calls_in_best:] if (ask_calls_in_best > 0 and len(task_us) >= ask_calls_in_best) else task_us

        timeline, ask_count, repl_count, us_think_cnt = build_episode_timeline(msgs, matched_us)
        total_us_think += us_think_cnt
        if ask_count == 0:
            round_counts["rounds_0"] += 1
        elif ask_count == 1:
            round_counts["rounds_1"] += 1
        else:
            round_counts["rounds_2plus"] += 1

        goal_solved = float(rec.get("i_tgc", 0.0)) >= 1.0
        hyg = rec.get("hygiene") if isinstance(rec.get("hygiene"), dict) else {}
        verdict = str((rec.get("decision_episode_gate") or {}).get("verdict") or "pass")
        clean_pass = goal_solved and int(rec.get("collateral", 0)) == 0 and int(rec.get("prohibited_asks", 0)) == 0 and bool(hyg.get("hygiene_clean", False)) and verdict != "reject"
        verdict_lbl = {"pass": "Passed", "review_flag": "Flagged for Review", "reject": "Rejected"}.get(verdict, "Passed")
        exp_checks = [_plain_english(str(c)) for c in ((spec.perturbation.params or {}).get("expected_checks") or ())] if spec else []
        ep_attempts = attempts_by_task.get(tid, [rec])

        episodes_payload.append(
            {
                "num": idx,
                "title": f"{domain_lbl}: {disc_lbl} — {ops_lbls[0] if ops_lbls else arch_lbl}",
                "teacher": str(rec.get("model") or "Policy Model"),
                "discovery": disc,
                "discovery_label": disc_lbl,
                "discovery_badge_cls": disc_cls,
                "topology": topo,
                "topology_label": topo_lbl,
                "rounds_key": rnds,
                "rounds_label": rnds_lbl,
                "category": cat,
                "category_label": cat_lbl,
                "archetype_label": arch_lbl,
                "action_label": act_lbl,
                "ops": ops_lbls,
                "writing_noise_label": noise_lbl,
                "setting_kind": setting_lbl,
                "apps": apps,
                "goal_solved": goal_solved,
                "clean_pass": clean_pass,
                "collateral": int(rec.get("collateral", 0)),
                "turns_used": int(rec.get("turns_used", 0)),
                "silent_turns": int(rec.get("silent_turns", 0)),
                "reasoning_tokens": int(rec.get("reasoning_tokens", 0)),
                "prompt_tokens": int(rec.get("prompt_tokens", 0)),
                "cached_tokens": int(rec.get("cached_tokens", 0)),
                "cost_usd": float(rec.get("cost_usd", 0.0)),
                "gate_verdict_label": verdict_lbl,
                "attempt_count": len(ep_attempts),
                "winning_attempt": int(rec.get("attempt", 1)),
                "withheld_targets": list(spec.coarse_prompt.discoverable_from_db or ()) if spec else [],
                "hidden_answers": [{"answer": k.answer} for k in (spec.k_allowed if spec else ())],
                "expected_checks": exp_checks,
                "ask_count": ask_count,
                "repl_count": repl_count,
                "usersim_think_count": us_think_cnt,
                "timeline": timeline,
            }
        )

        b = by_disc_stats.setdefault(disc, {"label": disc_lbl, "count": 0, "solved": 0, "gate_passed": 0, "asks": 0, "usersim_think": 0})
        b["count"] += 1
        b["solved"] += int(goal_solved)
        b["gate_passed"] += int(verdict != "reject")
        b["asks"] += ask_count
        b["usersim_think"] += us_think_cnt

    eval_n = len(episodes_payload)
    p1_cnt = int(summary.get("blind_pass_at_1_count", sum(1 for tid, eps in attempts_by_task.items() if any(int(e.get("attempt", 1)) == 1 and float(e.get("i_tgc", 0.0)) >= 1.0 for e in eps))))
    p2_cnt = int(summary.get("blind_pass_at_2_count", sum(1 for e in episodes_payload if e["goal_solved"])))
    p1_rate = round(100.0 * p1_cnt / eval_n, 1) if eval_n else 0.0
    p2_rate = round(100.0 * p2_cnt / eval_n, 1) if eval_n else 0.0
    cache_rate = round(100.0 * float(summary.get("cache_hit_rate", 0.0)), 1)
    rollout_cost = float(summary.get("estimated_cost_usd", sum(e["cost_usd"] for e in episodes_payload)))
    gen_cost = float((audit.get("budget") or {}).get("estimated_cost_usd", 0.0))
    total_cost = round(gen_cost + rollout_cost, 6)
    cost_per_task = round(rollout_cost / eval_n, 4) if eval_n else 0.0

    funnel = audit.get("acceptance_funnel") or {}
    coh_att = int(funnel.get("coherent_slots_attempted", 0))
    coh_pass = int(funnel.get("coherent_slots_passed", 0))
    stats_payload = {
        "evaluated": eval_n,
        "blind_pass_at_1_count": p1_cnt,
        "blind_pass_at_2_count": p2_cnt,
        "blind_pass_at_1_pct": p1_rate,
        "blind_pass_at_2_pct": p2_rate,
        "cache_hit_pct": cache_rate,
        "cost_per_task_usd": cost_per_task,
        "round_counts": round_counts,
        "worlds_compiled": int(funnel.get("worlds_compiled", 0)),
        "worlds_attempted": int(funnel.get("worlds_attempted", 0)),
        "plans_compiled": int(funnel.get("plans_compiled", 0)) or coh_pass,
        "plans_attempted": int(funnel.get("plans_attempted", 0)) or coh_att,
        "spec_checks_passed": int(funnel.get("proof_gate_passed", 0)) or coh_pass,
        "spec_checks_checked": int(funnel.get("proof_gate_checked", 0)) or coh_att,
        "prompts_survived": int(funnel.get("prompts_survived", 0)) or int(funnel.get("tasks_survived", len(tasks_payload))),
        "prompts_attempted": int(funnel.get("prompts_attempted", 0)) or coh_att or len(tasks_payload),
        "episodes_solved": p2_cnt,
        "episodes_evaluated": eval_n,
        "silent_turns": int(summary.get("silent_turns", sum(e["silent_turns"] for e in episodes_payload))),
        "collateral_edits": sum(e["collateral"] for e in episodes_payload),
        "policy_thinking_tokens": int(summary.get("reasoning_tokens", sum(e["reasoning_tokens"] for e in episodes_payload))),
        "usersim_think_total": total_us_think,
        "usersim_turns_total": max(total_us_turns, sum(e["ask_count"] for e in episodes_payload)),
        "usersim_retries": total_us_retries,
        "agent_turn_rewinds": int(summary.get("agent_turn_gate_rewinds", 0)),
        "agent_turn_checks": int(summary.get("agent_turn_gate_checked", 0)),
        "gen_cost_usd": round(gen_cost, 6),
        "rollout_cost_usd": round(rollout_cost, 6),
        "total_cost_usd": total_cost,
        "by_discovery": by_disc_stats,
    }

    return {
        "title": _plain_english(title),
        "subtitle": _plain_english(subtitle or "100% live synthetic tasks & Thinking-ON Blind Pass@2 rollouts · Full untruncated conversations & private reasoning"),
        "episodes": episodes_payload,
        "tasks": tasks_payload,
        "audit": audit,
        "stats": stats_payload,
        "labels": {
            "discovery": {k: v[0] for k, v in _DISCOVERY_LABELS.items()},
            "topology": _TOPOLOGY_LABELS,
            "rounds": _ROUNDS_LABELS,
            "action": _ACTION_LABELS,
            "workflow_depth": {
                "multi_app_chain": "Multi-App Chain (>=2 apps)",
                "batch_multi_row": "Batch Multi-Row (>=2 rows)",
                "single_write_or_transition_or_delete": "Single Write / Transition / Delete",
                "analytical_qa": "Read-Only Analytical Q&A",
            },
            "page_target": {"page_2_plus": "Page 2+ Paginated Target", "page_1_or_any": "Page 1 / Any"},
            "persona_style": {
                "calm_clear": "Calm & Clear",
                "terse_busy": "Terse & Busy",
                "casual_mobile": "Casual Mobile",
                "matter_of_fact": "Matter-of-Fact",
            },
        },
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>__TITLE__</title>
<style>
  *, *::before, *::after { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 16px 14px 28px;
    background: var(--background, #f8fafc);
    color: var(--foreground, #0f172a);
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    font-size: 14px;
    line-height: 1.5;
  }
  code, pre { font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, Consolas, monospace); }
  .wrap { max-width: 1020px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }
  .hero {
    background: var(--card, #ffffff);
    color: var(--card-foreground, #0f172a);
    border: 1px solid var(--border, #cbd5e1);
    border-radius: var(--radius, 12px);
    padding: 15px 17px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .hero-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 12px; }
  .hero h1 { margin: 0; font-size: 18.5px; font-weight: 700; letter-spacing: -0.01em; }
  .hero p { margin: 4px 0 0; font-size: 13px; color: var(--muted-foreground, #475569); }
  .hero-kpis {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 8px;
    padding-top: 8px;
    border-top: 1px solid var(--border, #e2e8f0);
  }
  .hero-kpi {
    background: var(--background, #f8fafc);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: 8px;
    padding: 7px 10px;
  }
  .hero-kpi-label { font-size: 11px; color: var(--muted-foreground, #64748b); font-weight: 600; text-transform: uppercase; letter-spacing: 0.02em; }
  .hero-kpi-val { font-size: 15px; font-weight: 700; color: var(--foreground, #0f172a); margin-top: 2px; }
  .tabs { display: flex; flex-wrap: wrap; gap: 6px; }
  .tab-btn {
    appearance: none;
    border: 1px solid var(--border, #cbd5e1);
    background: var(--secondary, #f1f5f9);
    color: var(--secondary-foreground, #1e293b);
    padding: 7px 13px;
    border-radius: var(--radius, 8px);
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  .tab-btn:hover { background: var(--accent, #e2e8f0); color: var(--accent-foreground, #0f172a); }
  .tab-btn.active { background: var(--primary, #2563eb); color: var(--primary-foreground, #ffffff); border-color: var(--primary, #2563eb); }
  .card {
    background: var(--card, #ffffff);
    color: var(--card-foreground, #0f172a);
    border: 1px solid var(--border, #cbd5e1);
    border-radius: var(--radius, 10px);
    padding: 13px 15px;
  }
  .filter-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .pill-btn {
    appearance: none;
    border: 1px solid var(--border, #cbd5e1);
    background: var(--background, #f8fafc);
    color: var(--muted-foreground, #475569);
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .pill-btn:hover { background: var(--accent, #e2e8f0); color: var(--accent-foreground, #0f172a); }
  .pill-btn.active { background: var(--foreground, #0f172a); color: var(--background, #ffffff); border-color: var(--foreground, #0f172a); }
  .picker-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .task-select {
    flex: 1 1 320px; min-width: 0; padding: 8px 10px;
    border-radius: var(--radius, 8px);
    border: 1px solid var(--input, #cbd5e1);
    background: var(--background, #ffffff);
    color: var(--foreground, #0f172a);
    font-size: 13.5px; font-weight: 500;
  }
  .nav-btn {
    appearance: none;
    border: 1px solid var(--border, #cbd5e1);
    background: var(--secondary, #f1f5f9);
    color: var(--secondary-foreground, #0f172a);
    padding: 6px 11px;
    border-radius: var(--radius, 8px);
    font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .nav-btn:hover:not(:disabled) { background: var(--accent, #e2e8f0); color: var(--accent-foreground, #0f172a); }
  .nav-btn:disabled { opacity: 0.45; cursor: default; }
  .meta-badges { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .badge {
    display: inline-flex; align-items: center; padding: 3px 9px; border-radius: 999px;
    font-size: 11.5px; font-weight: 600;
    background: var(--secondary, #f1f5f9); color: var(--secondary-foreground, #334155);
    border: 1px solid var(--border, #e2e8f0);
  }
  .badge-pass { background: #dcfce7; color: #166534; border-color: #86efac; }
  .badge-fail { background: #fee2e2; color: #991b1b; border-color: #fca5a5; }
  .badge-warn { background: #fef3c7; color: #92400e; border-color: #fcd34d; }
  .badge-info { background: #dbeafe; color: #1e40af; border-color: #93c5fd; }
  .badge-think { background: #ede9fe; color: #5b21b6; border-color: #c4b5fd; }
  .badge-multi { background: #e0f2fe; color: #075985; border-color: #7dd3fc; }
  .badge-note { background: #fae8ff; color: #86198f; border-color: #e879f9; }
  .badge-ranked { background: #ffedd5; color: #9a3412; border-color: #fdba74; }
  .badge-direct { background: #ccfbf1; color: #115e59; border-color: #5eead4; }
  .meta-sub { font-size: 12.5px; color: var(--muted-foreground, #475569); }
  .highlight-box {
    margin-top: 8px; padding: 8px 11px; border-radius: 8px;
    border-left: 3px solid var(--primary, #2563eb);
    background: var(--muted, #f1f5f9); font-size: 12.5px;
  }
  .withheld-box {
    margin-top: 8px; padding: 7px 10px; border-radius: 8px;
    border: 1px dashed #c084fc;
    background: #faf5ff; font-size: 12px; color: #581c87;
  }
  .withheld-chip {
    display: inline-block; margin: 2px 4px 2px 0; padding: 1px 7px; border-radius: 6px;
    background: #ffffff; border: 1px solid #d8b4fe; color: #6b21a8; font-size: 11.5px;
  }
  .legend-bar {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    padding: 8px 12px; border-radius: 8px;
    background: var(--muted, #f1f5f9); border: 1px solid var(--border, #cbd5e1);
    font-size: 12px; color: var(--muted-foreground, #475569);
  }
  .legend-actions { display: flex; flex-wrap: wrap; gap: 6px; }
  .chat-stream { display: flex; flex-direction: column; gap: 8px; }
  .msg-row { display: flex; flex-direction: column; max-width: 84%; gap: 3px; }
  .msg-row.user { align-self: flex-end; align-items: flex-end; }
  .msg-row.agent { align-self: flex-start; align-items: flex-start; }
  .msg-label { font-size: 11px; font-weight: 600; color: var(--muted-foreground, #64748b); padding: 0 2px; }
  .bubble { padding: 7px 11px; border-radius: 10px; font-size: 13px; line-height: 1.45; white-space: pre-wrap; word-break: break-word; }
  .bubble-user-t1 { background: var(--primary, #2563eb); color: var(--primary-foreground, #ffffff); border-bottom-right-radius: 3px; }
  .bubble-user-reply { background: #ecfeff; color: #0f172a; border: 1.5px solid #67e8f9; border-bottom-right-radius: 3px; }
  .bubble-agent { background: var(--card, #ffffff); color: var(--card-foreground, #0f172a); border: 1px solid var(--border, #cbd5e1); border-bottom-left-radius: 3px; }
  .bubble-agent-ask { background: #eff6ff; color: #1e3a8a; border: 1.5px solid #93c5fd; border-bottom-left-radius: 3px; }
  .bubble-agent-ok { border-color: #86efac; background: #f0fdf4; color: #14532d; }
  .bubble-agent-fail { border-color: #fcd34d; background: #fffbeb; color: #78350f; }
  .think-box {
    margin: 1px 0; padding: 3px 8px; border-radius: 7px;
    background: #f5f3ff; border: 1px solid #ddd6fe; color: #4c1d95;
    font-size: 11.5px; max-width: 100%;
  }
  .think-box > summary { cursor: pointer; font-weight: 600; list-style: none; }
  .think-box > summary::-webkit-details-marker { display: none; }
  .think-text { margin-top: 4px; padding-top: 4px; border-top: 1px dashed #ddd6fe; white-space: pre-wrap; word-break: break-word; line-height: 1.4; color: #3b0764; }
  .usersim-think-box {
    margin: 1px 0; padding: 3px 8px; border-radius: 7px;
    background: #ecfeff; border: 1px solid #a5f3fc; color: #155e75;
    font-size: 11.5px; max-width: 100%; text-align: left;
  }
  .usersim-think-box > summary { cursor: pointer; font-weight: 600; list-style: none; }
  .usersim-think-box > summary::-webkit-details-marker { display: none; }
  .usersim-think-text { margin-top: 4px; padding-top: 4px; border-top: 1px dashed #a5f3fc; white-space: pre-wrap; word-break: break-word; line-height: 1.4; color: #164e63; }
  .inline-code-peek { margin: 2px 0 0 2px; font-size: 11px; color: var(--muted-foreground, #64748b); max-width: 100%; }
  .inline-code-peek summary { cursor: pointer; }
  .tool-drawer {
    width: 100%; border: 1px dashed var(--border, #cbd5e1);
    background: var(--muted, #f1f5f9); border-radius: 9px; padding: 6px 10px;
  }
  .tool-drawer > summary {
    cursor: pointer; font-size: 12px; font-weight: 600; color: var(--muted-foreground, #475569);
    list-style: none; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 6px;
  }
  .tool-drawer > summary::-webkit-details-marker { display: none; }
  .tool-steps { margin-top: 8px; display: flex; flex-direction: column; gap: 7px; }
  .tool-step { background: var(--card, #ffffff); border: 1px solid var(--border, #e2e8f0); border-radius: 7px; padding: 7px 9px; }
  .step-hdr { font-size: 11.5px; font-weight: 700; color: var(--muted-foreground, #475569); margin-bottom: 4px; }
  pre.code-block {
    margin: 4px 0 0; padding: 6px 8px; border-radius: 6px;
    background: var(--secondary, #f1f5f9); color: var(--foreground, #0f172a);
    font-size: 11.5px; line-height: 1.4; overflow-x: auto; white-space: pre-wrap; word-break: break-word;
  }
  .obs-peek { margin-top: 4px; font-size: 11.5px; color: var(--muted-foreground, #64748b); }
  .obs-peek summary { cursor: pointer; }
  .eval-variant-grid { display: flex; flex-direction: column; gap: 10px; margin-top: 10px; }
  .variant-card { background: var(--background, #f8fafc); border: 1px solid var(--border, #cbd5e1); border-radius: 9px; padding: 11px 13px; }
  .variant-prompt { margin: 6px 0; font-size: 13.5px; white-space: pre-wrap; color: var(--foreground, #0f172a); }
  .secret-list {
    margin-top: 6px; padding: 7px 10px; border-radius: 6px;
    background: var(--card, #ffffff); border: 1px solid var(--border, #e2e8f0); font-size: 12px;
  }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 10px; }
  .kpi-card { background: var(--card, #ffffff); border: 1px solid var(--border, #cbd5e1); border-radius: 10px; padding: 12px 14px; }
  .kpi-title { font-size: 12px; color: var(--muted-foreground, #64748b); }
  .kpi-val { font-size: 18px; font-weight: 700; margin: 3px 0; }
  .kpi-sub { font-size: 12px; color: var(--muted-foreground, #64748b); }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border, #e2e8f0); vertical-align: top; }
  th { font-size: 11px; text-transform: uppercase; letter-spacing: 0.03em; color: var(--muted-foreground, #64748b); }
  .bar-row { display: grid; grid-template-columns: 195px 1fr 110px; gap: 10px; align-items: center; margin: 6px 0; font-size: 12px; }
  .bar-track { height: 10px; border-radius: 999px; background: var(--secondary, #e2e8f0); overflow: hidden; }
  .bar-fill { height: 100%; background: var(--chart-1, #2563eb); border-radius: 999px; }
  .hidden { display: none !important; }
  @media (max-width: 640px) { .msg-row { max-width: 96%; } .bar-row { grid-template-columns: 125px 1fr 75px; } }
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div class="hero-top">
      <div>
        <h1 id="hero-title"></h1>
        <p id="hero-subtitle"></p>
      </div>
      <div class="tabs">
        <button class="tab-btn active" id="btn-samples" type="button">Live Conversations + Thinking</button>
        <button class="tab-btn" id="btn-tasks" type="button">Live Generated Tasks</button>
        <button class="tab-btn" id="btn-stats" type="button">Funnel &amp; Coverage</button>
      </div>
    </div>
    <div class="hero-kpis" id="hero-kpis"></div>
  </div>

  <div id="tab-samples">
    <div class="card">
      <div class="filter-pills" id="sample-filters"></div>
      <div class="picker-row">
        <select id="sample-select" class="task-select" aria-label="Select conversation"></select>
        <button id="prev-btn" class="nav-btn" type="button">&larr; Prev</button>
        <button id="next-btn" class="nav-btn" type="button">Next &rarr;</button>
      </div>
    </div>

    <div class="card" id="sample-meta" style="margin-top:10px;"></div>

    <div class="legend-bar" style="margin-top:10px;">
      <span><strong>Guide:</strong> Right = Human / Simulated User (private thinking above reply) &middot; Left = Assistant Question &amp; Final Reply (thinking above reply) &middot; Dashed = behind-the-scenes API steps</span>
      <div class="legend-actions">
        <button id="think-btn" class="nav-btn" type="button">Expand all thinking</button>
        <button id="tools-btn" class="nav-btn" type="button">Expand all API steps</button>
      </div>
    </div>

    <div class="chat-stream" id="chat-stream" style="margin-top:10px;"></div>
  </div>

  <div id="tab-tasks" class="hidden">
    <div class="card">
      <h3 style="margin:0 0 6px;font-size:15px;" id="tasks-heading">Live Generated Tasks</h3>
      <p style="margin:0 0 10px;font-size:12.5px;color:var(--muted-foreground,#475569);">
        Balanced across Cross-App Note Clue, Relational / Ranked Hunt, and Direct Multi-App tasks, with zero Turn-1 leaks of database-discoverable record IDs or codes.
      </p>
      <div class="filter-pills" id="task-filters"></div>
    </div>
    <div class="card" id="dist-summary" style="margin-top:10px;"></div>
    <div class="eval-variant-grid" id="task-list" style="margin-top:10px;"></div>
  </div>

  <div id="tab-stats" class="hidden">
    <div class="kpi-grid" id="kpi-grid"></div>
    <div class="card" style="margin-top:10px;">
      <h3 style="margin:0 0 8px;font-size:15px;">Rollout Outcomes by Discovery Mode</h3>
      <div class="table-wrap" id="disc-table"></div>
    </div>
    <div class="card" style="margin-top:10px;">
      <h3 style="margin:0 0 8px;font-size:15px;">End-to-End Live Generation &amp; Rollout Funnel</h3>
      <div class="table-wrap" id="funnel-table"></div>
    </div>
    <div class="card" style="margin-top:10px;" id="stats-axes"></div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;

const state = {
  tab: "samples",
  sampleFilter: "all",
  sampleIdx: 0,
  taskFilter: "all",
  toolsOpen: false,
  thinkOpen: false,
};

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setTab(tab) {
  state.tab = tab;
  ["samples", "tasks", "stats"].forEach(t => {
    document.getElementById("tab-" + t).classList.toggle("hidden", t !== tab);
    document.getElementById("btn-" + t).classList.toggle("active", t === tab);
  });
}

document.getElementById("btn-samples").onclick = () => setTab("samples");
document.getElementById("btn-tasks").onclick = () => setTab("tasks");
document.getElementById("btn-stats").onclick = () => setTab("stats");

document.getElementById("think-btn").onclick = () => {
  state.thinkOpen = !state.thinkOpen;
  document.getElementById("think-btn").textContent = state.thinkOpen ? "Collapse all thinking" : "Expand all thinking";
  renderSampleBody();
};

document.getElementById("tools-btn").onclick = () => {
  state.toolsOpen = !state.toolsOpen;
  document.getElementById("tools-btn").textContent = state.toolsOpen ? "Collapse all API steps" : "Expand all API steps";
  renderSampleBody();
};

function renderHero() {
  document.getElementById("hero-title").textContent = DATA.title;
  document.getElementById("hero-subtitle").textContent = DATA.subtitle;
  document.getElementById("btn-samples").textContent = `Live Conversations + Thinking (${DATA.episodes.length})`;
  document.getElementById("btn-tasks").textContent = `Live Generated Tasks (${DATA.tasks.length})`;
  document.getElementById("tasks-heading").textContent = `100% Live Generated Tasks (${DATA.tasks.length} Tasks)`;
  const st = DATA.stats;
  const rc = st.round_counts || { rounds_0: 0, rounds_1: 0, rounds_2plus: 0 };
  document.getElementById("hero-kpis").innerHTML = `
    <div class="hero-kpi"><div class="hero-kpi-label">Blind Pass@1</div><div class="hero-kpi-val">${st.blind_pass_at_1_count}/${st.evaluated} (${st.blind_pass_at_1_pct}%)</div></div>
    <div class="hero-kpi"><div class="hero-kpi-label">Blind Pass@2</div><div class="hero-kpi-val">${st.blind_pass_at_2_count}/${st.evaluated} (${st.blind_pass_at_2_pct}%)</div></div>
    <div class="hero-kpi"><div class="hero-kpi-label">Prefix Cache Hit</div><div class="hero-kpi-val">${st.cache_hit_pct}%</div></div>
    <div class="hero-kpi"><div class="hero-kpi-label">Rollout Spend / Task</div><div class="hero-kpi-val">$${st.cost_per_task_usd.toFixed(4)}</div></div>
    <div class="hero-kpi"><div class="hero-kpi-label">Round Counts</div><div class="hero-kpi-val">0R: ${rc.rounds_0} &middot; 1R: ${rc.rounds_1} &middot; 2R+: ${rc.rounds_2plus}</div></div>
  `;
}

function getFilteredSamples() {
  const f = state.sampleFilter;
  if (f === "all") return DATA.episodes;
  if (f === "passed") return DATA.episodes.filter(e => e.goal_solved);
  if (f === "failed") return DATA.episodes.filter(e => !e.goal_solved);
  if (f === "r0") return DATA.episodes.filter(e => e.ask_count === 0);
  if (f === "r1") return DATA.episodes.filter(e => e.ask_count === 1);
  if (f === "r2") return DATA.episodes.filter(e => e.ask_count >= 2);
  if (f === "hub_note_message" || f === "relational_ranked" || f === "direct_named") {
    return DATA.episodes.filter(e => e.discovery === f);
  }
  if (f === "usersim") return DATA.episodes.filter(e => e.usersim_think_count > 0);
  return DATA.episodes;
}

function renderSamples() {
  const filters = [
    ["all", `All (${DATA.episodes.length})`],
    ["passed", `Passed (${DATA.episodes.filter(e => e.goal_solved).length})`],
    ["failed", `Failed (${DATA.episodes.filter(e => !e.goal_solved).length})`],
    ["r0", `0 Rounds (${DATA.episodes.filter(e => e.ask_count === 0).length})`],
    ["r1", `1 Round (${DATA.episodes.filter(e => e.ask_count === 1).length})`],
    ["r2", `2+ Rounds (${DATA.episodes.filter(e => e.ask_count >= 2).length})`],
    ["hub_note_message", `Cross-App Note Clue (${DATA.episodes.filter(e => e.discovery === "hub_note_message").length})`],
    ["relational_ranked", `Relational / Ranked Hunt (${DATA.episodes.filter(e => e.discovery === "relational_ranked").length})`],
    ["direct_named", `Direct Multi-App (${DATA.episodes.filter(e => e.discovery === "direct_named").length})`],
    ["usersim", `With User-Sim Thinking (${DATA.episodes.filter(e => e.usersim_think_count > 0).length})`],
  ];
  const fEl = document.getElementById("sample-filters");
  fEl.innerHTML = filters.map(([k, lbl]) =>
    `<button class="pill-btn ${state.sampleFilter === k ? "active" : ""}" data-f="${k}" type="button">${esc(lbl)}</button>`
  ).join("");
  fEl.querySelectorAll("button").forEach(b => {
    b.onclick = () => { state.sampleFilter = b.dataset.f; state.sampleIdx = 0; renderSamples(); };
  });

  const list = getFilteredSamples();
  if (state.sampleIdx >= list.length) state.sampleIdx = 0;

  const sel = document.getElementById("sample-select");
  sel.innerHTML = list.map((s, i) => {
    const st = s.clean_pass ? "CLEAN PASS" : (s.goal_solved ? "PASSED" : "FAILED");
    return `<option value="${i}">${s.num}. [${esc(s.discovery_label)}] ${esc(s.title)} &mdash; ${st}</option>`;
  }).join("");
  sel.value = String(state.sampleIdx);
  sel.onchange = () => { state.sampleIdx = Number(sel.value) || 0; renderSampleBody(); };

  document.getElementById("prev-btn").disabled = state.sampleIdx <= 0;
  document.getElementById("next-btn").disabled = state.sampleIdx >= list.length - 1;
  document.getElementById("prev-btn").onclick = () => {
    if (state.sampleIdx > 0) { state.sampleIdx--; sel.value = String(state.sampleIdx); renderSamples(); }
  };
  document.getElementById("next-btn").onclick = () => {
    if (state.sampleIdx < list.length - 1) { state.sampleIdx++; sel.value = String(state.sampleIdx); renderSamples(); }
  };

  renderSampleBody();
}

function renderThink(thinkText) {
  if (!thinkText) return "";
  const openAttr = state.thinkOpen ? " open" : "";
  return `
    <details class="think-box"${openAttr}>
      <summary>Assistant Thinking (${thinkText.length.toLocaleString()} chars &middot; click to expand)</summary>
      <div class="think-text">${esc(thinkText)}</div>
    </details>
  `;
}

function renderUserSimThink(thinkText, retried) {
  if (!thinkText) return "";
  const openAttr = state.thinkOpen ? " open" : "";
  const retryTag = retried ? " &middot; Quality-Retried" : "";
  return `
    <details class="usersim-think-box"${openAttr}>
      <summary>Private User-Sim Thinking (hidden from assistant${retryTag} &middot; ${thinkText.length.toLocaleString()} chars)</summary>
      <div class="usersim-think-text">${esc(thinkText)}</div>
    </details>
  `;
}

function renderWithheldTargets(targets) {
  if (!targets || !targets.length) return "";
  const chips = targets.map(t => `<span class="withheld-chip"><code>${esc(t)}</code></span>`).join("");
  return `
    <div class="withheld-box">
      <strong>Database Targets Withheld from Turn 1 (agent must discover):</strong>
      <div style="margin-top:4px;">${chips}</div>
    </div>
  `;
}

function renderSampleBody() {
  const list = getFilteredSamples();
  const s = list[state.sampleIdx];
  if (!s) {
    document.getElementById("sample-meta").innerHTML = `<div class="meta-sub">No conversations match this filter.</div>`;
    document.getElementById("chat-stream").innerHTML = "";
    return;
  }

  const outBadge = s.clean_pass
    ? `<span class="badge badge-pass">Clean Interactive Pass (Attempt ${s.winning_attempt})</span>`
    : (s.goal_solved
      ? `<span class="badge badge-pass">Goal Passed (Attempt ${s.winning_attempt} &middot; Quality Check: ${esc(s.gate_verdict_label)})</span>`
      : `<span class="badge badge-fail">Failed (Quality Check: ${esc(s.gate_verdict_label)} &middot; Collateral edits: ${s.collateral})</span>`);

  const kHtml = s.hidden_answers.length
    ? `<div style="margin-top:8px;font-size:12px;color:var(--muted-foreground,#475569);"><strong>Hidden User Answers (withheld at Turn 1):</strong> ${s.hidden_answers.map(k => `<code>${esc(k.answer)}</code>`).join(" &middot; ")}</div>`
    : "";
  const chkHtml = s.expected_checks.length
    ? `<div class="highlight-box"><strong>Expected Behavior:</strong> ${esc(s.expected_checks.join(" | "))}</div>`
    : "";

  const cachePct = s.prompt_tokens > 0 ? Math.round((s.cached_tokens / s.prompt_tokens) * 100) : 0;
  document.getElementById("sample-meta").innerHTML = `
    <div class="meta-badges">
      ${outBadge}
      <span class="badge ${esc(s.discovery_badge_cls)}">${esc(s.discovery_label)}</span>
      <span class="badge badge-multi">${esc(s.topology_label)}</span>
      <span class="badge badge-info">${esc(s.rounds_label)} (${s.ask_count} actual asks)</span>
      <span class="badge">${esc(s.action_label)}</span>
      <span class="badge">${esc(s.setting_kind)} &middot; ${esc(s.writing_noise_label)}</span>
      <span class="badge badge-think">${s.reasoning_tokens.toLocaleString()} thinking tokens</span>
    </div>
    <div class="meta-sub">
      Model: <strong>${esc(s.teacher)}</strong> &middot;
      Apps: <code>${esc(s.apps.join(", "))}</code> &middot;
      Turns: ${s.turns_used} (${s.repl_count} API steps, ${s.silent_turns} silent) &middot;
      Cache hit: ${cachePct}% &middot;
      Cost: $${s.cost_usd.toFixed(4)} &middot;
      Attempts: ${s.attempt_count}
    </div>
    ${renderWithheldTargets(s.withheld_targets)}
    ${chkHtml}
    ${kHtml}
  `;

  const openTools = state.toolsOpen ? " open" : "";
  document.getElementById("chat-stream").innerHTML = s.timeline.map(item => {
    if (item.kind === "user_turn1") {
      return `
        <div class="msg-row user">
          <div class="msg-label">Human User &middot; Turn 1 (${esc(s.writing_noise_label)})</div>
          <div class="bubble bubble-user-t1">${esc((item.text || "").trim())}</div>
        </div>
      `;
    }
    if (item.kind === "user_reply") {
      return `
        <div class="msg-row user">
          <div class="msg-label">Human User Reply &middot; Round ${item.round_num}</div>
          ${renderUserSimThink(item.usersim_think, item.usersim_retried)}
          <div class="bubble bubble-user-reply">${esc((item.text || "").trim())}</div>
        </div>
      `;
    }
    if (item.kind === "agent_ask") {
      return `
        <div class="msg-row agent">
          <div class="msg-label">Assistant Question &middot; Round ${item.round_num}</div>
          ${renderThink(item.think)}
          <div class="bubble bubble-agent-ask">${esc((item.text || "").trim())}</div>
          <details class="inline-code-peek"${openTools}>
            <summary>Inspect Python call</summary>
            <pre class="code-block">${esc((item.code || "").trim())}</pre>
            ${item.pre_obs ? `<div class="meta-sub" style="margin-top:6px;">Earlier API output in same turn (hidden from user):</div><pre class="code-block">${esc(item.pre_obs)}</pre>` : ""}
          </details>
        </div>
      `;
    }
    if (item.kind === "agent_final") {
      const cls = s.goal_solved && item.status === "success" ? "bubble-agent-ok" : "bubble-agent-fail";
      return `
        <div class="msg-row agent">
          <div class="msg-label">Assistant &rarr; Final Reply (${esc(item.status)})</div>
          ${renderThink(item.think)}
          <div class="bubble bubble-agent ${cls}">${esc((item.text || "").trim())}</div>
          <details class="inline-code-peek"${openTools}>
            <summary>Inspect final Python call</summary>
            <pre class="code-block">${esc((item.code || "").trim())}</pre>
          </details>
        </div>
      `;
    }
    if (item.kind === "tool_group") {
      const stepsHtml = item.steps.map(st => `
        <div class="tool-step">
          <div class="step-hdr">Step ${st.step}${st.apis.length ? ` &middot; ${esc(st.apis.join(", "))}` : ""}</div>
          ${renderThink(st.think)}
          <pre class="code-block">${esc(st.code)}</pre>
          ${st.obs ? `<details class="obs-peek"><summary>API / REPL output (hidden from user)</summary><pre class="code-block">${esc(st.obs)}</pre></details>` : ""}
        </div>
      `).join("");
      return `
        <details class="tool-drawer"${openTools}>
          <summary>
            <span>&#9881; ${item.count} behind-the-scenes API step${item.count > 1 ? "s" : ""}</span>
            <span>${esc(item.summary)}</span>
          </summary>
          <div class="tool-steps">${stepsHtml}</div>
        </details>
      `;
    }
    return "";
  }).join("");
}

function renderAxisBars(title, entries, labelMap) {
  const rows = Object.entries(entries || {}).map(([k, v]) => {
    const pct = Math.round((v.actual_share || 0) * 100);
    const tgt = Math.round((v.target_share || 0) * 100);
    return `
      <div class="bar-row">
        <div><strong>${esc((labelMap && labelMap[k]) || k)}</strong> (${v.actual_count || 0})</div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, pct)}%"></div></div>
        <div>${pct}% (target ${tgt}%)</div>
      </div>
    `;
  }).join("");
  return `<div style="margin-top:10px;"><div style="font-size:13px;font-weight:700;margin-bottom:4px;">${esc(title)}</div>${rows}</div>`;
}

function renderTasks() {
  const filters = [
    ["all", `All (${DATA.tasks.length})`],
    ["hub_note_message", `Cross-App Note Clue (${DATA.tasks.filter(t => t.discovery === "hub_note_message").length})`],
    ["relational_ranked", `Relational / Ranked Hunt (${DATA.tasks.filter(t => t.discovery === "relational_ranked").length})`],
    ["direct_named", `Direct Multi-App (${DATA.tasks.filter(t => t.discovery === "direct_named").length})`],
    ["multi_round", `Interactive (1+ Rounds) (${DATA.tasks.filter(t => t.rounds_key !== "rounds_0").length})`],
  ];
  const fEl = document.getElementById("task-filters");
  fEl.innerHTML = filters.map(([k, lbl]) =>
    `<button class="pill-btn ${state.taskFilter === k ? "active" : ""}" data-tf="${k}" type="button">${esc(lbl)}</button>`
  ).join("");
  fEl.querySelectorAll("button").forEach(b => {
    b.onclick = () => { state.taskFilter = b.dataset.tf; renderTasks(); };
  });

  const dc = (DATA.audit && DATA.audit.distribution_coverage) || {};
  document.getElementById("dist-summary").innerHTML = `
    <div style="font-size:14px;font-weight:700;margin-bottom:4px;">Live Discovery &amp; Multi-App Coverage (${DATA.tasks.length} Tasks)</div>
    <div class="meta-sub">Zero Turn-1 leaks of database-discoverable record IDs or codes</div>
    ${renderAxisBars("Discovery Mode Split", dc.discovery_mode, DATA.labels.discovery)}
    ${renderAxisBars("App Topology Depth", dc.app_topology, DATA.labels.topology)}
  `;

  let shown = DATA.tasks;
  if (state.taskFilter === "multi_round") shown = shown.filter(t => t.rounds_key !== "rounds_0");
  else if (state.taskFilter !== "all") shown = shown.filter(t => t.discovery === state.taskFilter);

  document.getElementById("task-list").innerHTML = shown.map(t => `
    <div class="variant-card">
      <div class="meta-badges">
        <span class="badge ${esc(t.discovery_badge_cls)}">${esc(t.discovery_label)}</span>
        <span class="badge badge-multi">${esc(t.topology_label)}</span>
        <span class="badge badge-info">${esc(t.rounds_label)}</span>
        <span class="badge">${esc(t.category_label)}</span>
        <span class="badge">${esc(t.action_label)}</span>
        ${t.diff_rows > 1 ? `<span class="badge badge-pass">${t.diff_rows} DB rows updated</span>` : ""}
      </div>
      <div style="font-size:12px;color:var(--muted-foreground,#475569);"><strong>${esc(t.domain)}</strong> &middot; Apps: <code>${esc(t.apps.join(", "))}</code> &middot; ${esc(t.setting_kind)} (${esc(t.writing_noise)})</div>
      <div class="variant-prompt">${esc(t.prompt)}</div>
      ${renderWithheldTargets(t.withheld_targets)}
      <details class="secret-list">
        <summary style="cursor:pointer;font-weight:600;">Hidden User Cheat Sheet &amp; Expected Behavior</summary>
        ${t.expected_checks.length ? `<div style="margin-top:6px;"><strong>Expected:</strong> ${esc(t.expected_checks.join(" | "))}</div>` : ""}
        ${t.hidden_answers.length ? t.hidden_answers.map((k, idx) => `<div style="margin-top:4px;"><strong>Hidden Answer ${idx + 1}:</strong> <code>${esc(k.answer)}</code></div>`).join("") : `<div style="margin-top:4px;">No hidden clarification required.</div>`}
      </details>
    </div>
  `).join("");
}

function renderStats() {
  const st = DATA.stats;
  document.getElementById("kpi-grid").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-title">World &amp; Plan Compilation</div>
      <div class="kpi-val">${st.worlds_compiled}/${st.worlds_attempted} Worlds &middot; ${st.plans_compiled}/${st.plans_attempted} Plans</div>
      <div class="kpi-sub">${st.spec_checks_passed}/${st.spec_checks_checked} zero-cost compile checks passed; ${st.prompts_survived}/${st.prompts_attempted} prompts survived</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">Blind Pass@1 &rarr; Pass@2</div>
      <div class="kpi-val">${st.blind_pass_at_1_count}/${st.evaluated} (${st.blind_pass_at_1_pct}%) &rarr; ${st.blind_pass_at_2_count}/${st.evaluated} (${st.blind_pass_at_2_pct}%)</div>
      <div class="kpi-sub">Pure un-hinted blind retries (temp 0.0 &rarr; 0.6)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">Prefix Cache &amp; Hygiene</div>
      <div class="kpi-val">${st.cache_hit_pct}% Cache Hit &middot; ${st.silent_turns} Silent</div>
      <div class="kpi-sub">${st.collateral_edits} collateral DB edits &middot; ${st.usersim_think_total}/${st.usersim_turns_total} User-Sim turns with private thinking</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">Combined Live API Spend</div>
      <div class="kpi-val">$${st.total_cost_usd.toFixed(4)}</div>
      <div class="kpi-sub">$${st.gen_cost_usd.toFixed(4)} generation + $${st.rollout_cost_usd.toFixed(4)} rollout ($${st.cost_per_task_usd.toFixed(4)}/task)</div>
    </div>
  `;

  const discRows = Object.values(st.by_discovery || {}).map(d => `
    <tr>
      <td><strong>${esc(d.label)}</strong></td>
      <td>${d.count}</td>
      <td>${d.solved} / ${d.count}</td>
      <td>${d.gate_passed} / ${d.count}</td>
      <td>${d.asks}</td>
      <td>${d.usersim_think}</td>
    </tr>
  `).join("");
  document.getElementById("disc-table").innerHTML = `
    <table>
      <thead><tr><th>Discovery Mode</th><th>Episodes</th><th>Goal Passed</th><th>Quality Check Passed</th><th>Agent Asks</th><th>Private User-Sim Thinking</th></tr></thead>
      <tbody>${discRows}</tbody>
    </table>
  `;

  const funnelRows = [
    ["Worlds compiled / attempted", `${st.worlds_compiled} / ${st.worlds_attempted}`],
    ["Task plans compiled / attempted", `${st.plans_compiled} / ${st.plans_attempted}`],
    ["Zero-cost compile checks passed", `${st.spec_checks_passed} / ${st.spec_checks_checked}`],
    ["Prompt authoring survival", `${st.prompts_survived} / ${st.prompts_attempted}`],
    ["Blind Pass@1 / Blind Pass@2", `${st.blind_pass_at_1_count}/${st.evaluated} (${st.blind_pass_at_1_pct}%) / ${st.blind_pass_at_2_count}/${st.evaluated} (${st.blind_pass_at_2_pct}%)`],
    ["Prefix cache hit rate", `${st.cache_hit_pct}%`],
    ["Policy thinking tokens", `${st.policy_thinking_tokens.toLocaleString()} tokens`],
    ["Private User-Sim thinking turns", `${st.usersim_think_total} / ${st.usersim_turns_total} turns (${st.usersim_retries} retries)`],
    ["Combined live spend", `$${st.total_cost_usd.toFixed(4)} ($${st.gen_cost_usd.toFixed(4)} gen + $${st.rollout_cost_usd.toFixed(4)} rollout)`],
  ];
  document.getElementById("funnel-table").innerHTML = `
    <table>
      <thead><tr><th>Pipeline Stage / Metric</th><th>Measured Live Value</th></tr></thead>
      <tbody>${funnelRows.map(r => `<tr><td><strong>${r[0]}</strong></td><td>${r[1]}</td></tr>`).join("")}</tbody>
    </table>
  `;

  const dc = (DATA.audit && DATA.audit.distribution_coverage) || {};
  document.getElementById("stats-axes").innerHTML = `
    <h3 style="margin:0 0 8px;font-size:15px;">Live Coverage Breakdown (${DATA.tasks.length} Generated Tasks)</h3>
    ${renderAxisBars("1. Discovery Mode", dc.discovery_mode, DATA.labels.discovery)}
    ${renderAxisBars("2. App Topology Depth", dc.app_topology, DATA.labels.topology)}
    ${renderAxisBars("3. Back-and-Forth Conversation Rounds", dc.interaction_rounds, DATA.labels.rounds)}
    ${renderAxisBars("4. Workflow Depth", dc.workflow_depth, DATA.labels.workflow_depth)}
    ${renderAxisBars("5. Write Action Verbs", dc.mutate_action_kind, DATA.labels.action)}
    ${renderAxisBars("6. Pagination (Page 2+ Targets)", dc.page_target, DATA.labels.page_target)}
    ${renderAxisBars("7. Natural Persona Voices", dc.persona_style, DATA.labels.persona_style)}
  `;
}

renderHero();
renderSamples();
renderTasks();
renderStats();
</script>
</body>
</html>
"""


def render_showcase_html(data: dict[str, Any]) -> str:
    """Render standalone showcase HTML with safe JSON embedding."""
    safe_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    safe_title = (
        str(data.get("title") or "AppWorld-UL Showcase")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return _HTML_TEMPLATE.replace("__TITLE__", safe_title).replace("__DATA_JSON__", safe_json)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render reusable friend-showcase HTML for AppWorld-UL rollouts.")
    parser.add_argument("--dataset-jsonl", type=Path, required=True)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--audit-json", type=Path, default=None)
    parser.add_argument("--output", type=Path, action="append", required=True)
    parser.add_argument("--title", default="AppWorld-UL v7.10 — Live Interactive Conversations & Thinking Showcase")
    parser.add_argument("--subtitle", default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data = build_showcase_data(
        dataset_jsonl=args.dataset_jsonl,
        rollout_dir=args.rollout_dir,
        audit_json=args.audit_json,
        title=args.title,
        subtitle=args.subtitle,
    )
    html = render_showcase_html(data)
    for out_path in args.output:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
