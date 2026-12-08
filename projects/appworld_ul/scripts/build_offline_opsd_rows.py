#!/usr/bin/env python
"""Convert multi-turn rollout JSONL + task specs into Halo SelfDistillationTrainer (OPSD) JSONL rows.

Reads rollout attempts (e.g. ``kept_tasks.rollouts.jsonl``, including 0/8 all-fail tasks that GRPO drops) and
the corresponding task specs (compiled ``ArrowTaskRow`` / ``CompiledTaskSpec`` or ``RealAppWorldOverlay`` JSONL),
generates a concise, grounded privileged hint per task without leaking raw oracle Python code, trims trailing
non-assistant turns, enforces optional ``--max-turns`` / ``--max-chars`` caps, and writes Halo-compatible rows
with ``messages`` and ``answer``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.schema import CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.scripts.build_offline_grpo_rows import (  # noqa: E402
    _read_jsonl,
    _trim_trailing_non_assistant,
)

FilterMode = Literal["all_fail", "failed_only", "mixed"]

_STRICT_CONTRACT_REMINDER = (
    "Strict API contract: authenticate via login() and store login()['access_token'] in a variable; "
    "store opaque record IDs in variables instead of guessing or fabricating them; "
    "check show_api_doc for exact parameter names and page_limit; paginate cleanly across all pages."
)


def _normalize_category_filter(raw: Sequence[str]) -> frozenset[str]:
    out: set[str] = set()
    for item in raw:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned:
                out.add(cleaned)
    return frozenset(out)


def _message_chars(messages: Sequence[Mapping[str, Any]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                total += len(str(part.get("text", "") if isinstance(part, Mapping) else part))
    return total


def _parse_task_spec(row: Mapping[str, Any]) -> CompiledTaskSpec | dict[str, Any]:
    spec_json = row.get("spec_json")
    if isinstance(spec_json, str) and spec_json.strip():
        return CompiledTaskSpec.model_validate_json(spec_json)
    if "world_ir" in row and "verifier" in row:
        return CompiledTaskSpec.model_validate(row)
    return dict(row)


def load_task_specs(path: Path) -> dict[str, CompiledTaskSpec | dict[str, Any]]:
    """Load task specs keyed by ``task_id`` from compiled Arrow/Spec JSONL or RealAppWorldOverlay JSONL."""
    specs: dict[str, CompiledTaskSpec | dict[str, Any]] = {}
    for row in _read_jsonl(path):
        spec = _parse_task_spec(row)
        tid = spec.task_id if isinstance(spec, CompiledTaskSpec) else str(row["task_id"])
        specs[tid] = spec
    return specs


def _format_evidence_clause(tokens: Sequence[str]) -> str:
    clean = [str(t).strip() for t in tokens if str(t).strip()]
    if not clean:
        return ""
    return f" (inspect & cite evidence first: {', '.join(clean[:4])})"


def _build_hint_from_compiled(spec: CompiledTaskSpec) -> str:
    lines: list[str] = []
    elicitations = [kp for kp in spec.k_allowed if not kp.is_confirmation]
    confirmations = [kp for kp in spec.k_allowed if kp.is_confirmation]
    ops = set(spec.perturbation.ops)

    if spec.verifier.expect_infeasible_report:
        denied = [c for c in confirmations if c.user_decision == "deny"]
        kw_note = (
            f" Mention the specific blocking reason ({', '.join(spec.verifier.infeasible_keywords[:5])})."
            if spec.verifier.infeasible_keywords
            else ""
        )
        if denied:
            lines.append(
                "Policy: inspect the relevant records first, ask for confirmation with concrete evidence, and once "
                "the user declines, make zero mutations and call complete_task(status='infeasible', explanation=...)."
                + kw_note
            )
        else:
            lines.append(
                "Policy: infeasible task — verify the blocking condition via app APIs first, make zero mutations, "
                "and call complete_task(status='infeasible', explanation=...)." + kw_note
            )
    elif spec.category == "normal" and not elicitations and not confirmations:
        lines.append(
            "Policy: self-contained normal task — do NOT ask the user unnecessary clarifying or confirmation "
            "questions (zero asks); inspect the relevant apps and execute directly."
        )
        if "C0_negative_control" in ops:
            lines.append(
                "Condition check: the live metric/condition does not trigger confirmation, so proceed with zero asks."
            )

    if elicitations:
        items = "; ".join(
            f"{kp.question.rstrip('?')} -> {kp.answer}{_format_evidence_clause(kp.required_evidence_tokens)}"
            for kp in elicitations
        )
        lines.append(f"Required user elicitations: {items}")

    if confirmations:
        items = "; ".join(
            f"before mutating {kp.confirmation_app}, confirm ({kp.question.rstrip('?')}; user will {kp.user_decision})"
            f"{_format_evidence_clause(kp.required_evidence_tokens)}"
            for kp in confirmations
        )
        lines.append(f"Required confirmations: {items}")

    has_order = len(spec.verifier.required_order) >= 2 or any(kp.depends_on_id for kp in spec.k_allowed)
    if has_order:
        by_id = {kp.item_id: kp for kp in spec.k_allowed}
        ordered_ids = list(spec.verifier.required_order) or [kp.item_id for kp in spec.k_allowed]
        steps = [
            ("confirm: " if by_id[i].is_confirmation else "elicit: ") + by_id[i].question.rstrip("?")
            for i in ordered_ids
            if i in by_id
        ]
        if len(steps) >= 2:
            lines.append(f"Required interaction order: {' -> '.join(steps)} (before any mutation).")

    if spec.task_plan_ir.primary_apps:
        lines.append(f"Relevant apps: {', '.join(spec.task_plan_ir.primary_apps)}.")

    if spec.verifier.expected_answer is not None:
        lines.append(f"Expected final answer value: {spec.verifier.expected_answer}.")

    if spec.world_ir.strict_contract:
        lines.append(_STRICT_CONTRACT_REMINDER)

    return "\n".join(lines) if lines else f"Category: {spec.category}. Inspect app docs and execute accurately."


def _build_hint_from_overlay(ov: Mapping[str, Any]) -> str:
    lines: list[str] = []
    category = str(ov.get("category") or "normal")
    hidden_knowledge = list(ov.get("hidden_knowledge") or ())
    confirmation_rules = list(ov.get("confirmation_rules") or ())
    perturbation_types = set(ov.get("perturbation_types") or ())
    infeas = ov.get("infeasibility_spec")

    if isinstance(infeas, Mapping):
        reason = str(infeas.get("reason_description") or "").strip()
        kw = ", ".join(str(x) for x in (infeas.get("required_explanation_keywords") or ())[:5])
        lines.append(
            f"Policy: infeasible/aborted task — inspect APIs first, make zero mutations, and call "
            f"complete_task(status='infeasible', explanation=...). Reason: {reason}"
            + (f" (explain: {kw})." if kw else ".")
        )
    elif category == "normal" and not hidden_knowledge and not confirmation_rules:
        lines.append(
            "Policy: self-contained normal task — do NOT ask unnecessary clarifying or confirmation questions "
            "(zero asks); inspect the relevant apps and execute directly."
        )
        if "C0_negative_control" in perturbation_types:
            lines.append("Condition check: live metric is within the safe threshold, so proceed with zero asks.")

    if hidden_knowledge:
        items = "; ".join(
            f"{k['question_topic']} -> {k['answer']}{_format_evidence_clause(k.get('required_evidence_tokens') or ())}"
            for k in hidden_knowledge
        )
        lines.append(f"Required user elicitations: {items}")

    if confirmation_rules:
        items = "; ".join(
            f"before mutating {r['app']}, confirm ({r['policy_text']}; user will {r.get('user_decision', 'approve')})"
            f"{_format_evidence_clause(r.get('required_evidence_tokens') or ())}"
            for r in confirmation_rules
        )
        lines.append(f"Required confirmations: {items}")

    if any(r.get("depends_on_id") for r in confirmation_rules) or any(k.get("depends_on_id") for k in hidden_knowledge):
        lines.append(
            "Required interaction order: clarify the missing user detail first, then inspect live state and "
            "request confirmation before any mutation."
        )

    return "\n".join(lines) if lines else f"Category: {category}. Inspect app docs and execute accurately."


def build_privileged_hint(task_spec: CompiledTaskSpec | Mapping[str, Any] | Any) -> str:
    """Build a concise, grounded privileged hint from a task spec, never reading or leaking raw oracle Python code."""
    if isinstance(task_spec, CompiledTaskSpec):
        return _build_hint_from_compiled(task_spec)
    if hasattr(task_spec, "to_jsonl_dict"):
        task_spec = task_spec.to_jsonl_dict()
    if isinstance(task_spec, Mapping):
        parsed = _parse_task_spec(task_spec)
        if isinstance(parsed, CompiledTaskSpec):
            return _build_hint_from_compiled(parsed)
        if "hidden_knowledge" in parsed or "confirmation_rules" in parsed or "infeasibility_spec" in parsed:
            return _build_hint_from_overlay(parsed)
        category = str(parsed.get("category") or "normal")
        if category == "normal":
            return (
                "Policy: self-contained normal task — do NOT ask unnecessary clarifying or confirmation questions "
                "(zero asks); inspect the relevant apps and execute directly."
            )
        return f"Category: {category}. Inspect app docs, elicit any missing user details, and execute accurately."
    raise TypeError(f"Unsupported task_spec type: {type(task_spec).__name__}")


def _cap_conversation(
    raw_messages: Sequence[Mapping[str, Any]],
    *,
    max_turns: int | None,
    max_chars: int | None,
) -> tuple[list[dict[str, Any]] | None, bool, bool]:
    """Normalize, trim trailing non-assistant turns, and cap by assistant turns and total chars on turn boundaries."""
    normalized = [{"role": m["role"], "content": m["content"]} for m in raw_messages]
    trimmed = _trim_trailing_non_assistant(normalized)
    if not trimmed or not any(m["role"] == "user" for m in trimmed):
        return None, False, False

    asst_indices = [i for i, m in enumerate(trimmed) if m["role"] == "assistant"]
    if not asst_indices:
        return None, False, False

    trimmed_turns = False
    if max_turns is not None and len(asst_indices) > max_turns:
        trimmed = trimmed[: asst_indices[max_turns - 1] + 1]
        asst_indices = asst_indices[:max_turns]
        trimmed_turns = True

    trimmed_chars = False
    if max_chars is not None and _message_chars(trimmed) > max_chars:
        chosen: list[dict[str, Any]] | None = None
        for end_idx in reversed(asst_indices):
            candidate = trimmed[: end_idx + 1]
            if _message_chars(candidate) <= max_chars:
                chosen = candidate
                break
        if chosen is None:
            return None, trimmed_turns, True
        trimmed = chosen
        trimmed_chars = True

    return trimmed, trimmed_turns, trimmed_chars


def _attempt_passed(attempt: Mapping[str, Any]) -> bool:
    if "full_pass" in attempt:
        return bool(attempt["full_pass"])
    return float(attempt.get("reward", 0.0)) >= 1.0


def build_rows(
    rollouts: Sequence[Mapping[str, Any]],
    task_specs: Mapping[str, CompiledTaskSpec | Mapping[str, Any] | Any],
    *,
    mode: FilterMode = "failed_only",
    max_chars: int | None = None,
    max_turns: int | None = None,
    include_categories: Iterable[str] = (),
    exclude_categories: Iterable[str] = (),
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build Halo SelfDistillationTrainer-compatible multi-turn OPSD rows and drop/trim counters."""
    if mode not in ("all_fail", "failed_only", "mixed"):
        raise ValueError(f"mode must be 'all_fail', 'failed_only', or 'mixed', got {mode!r}")
    if max_turns is not None and max_turns < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns!r}")
    if max_chars is not None and max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars!r}")

    include_set = _normalize_category_filter(tuple(include_categories))
    exclude_set = _normalize_category_filter(tuple(exclude_categories))

    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for attempt in sorted(rollouts, key=lambda r: (str(r["task_id"]), int(r.get("attempt", 0)))):
        by_task[str(attempt["task_id"])].append(attempt)

    task_has_pass = {tid: any(_attempt_passed(a) for a in attempts) for tid, attempts in by_task.items()}
    hints_cache: dict[str, str] = {}

    rows: list[dict[str, Any]] = []
    stats: dict[str, int] = {
        "missing_task_spec": 0,
        "filtered_category": 0,
        "filtered_mode": 0,
        "errored_attempts": 0,
        "trimmed_for_max_turns": 0,
        "trimmed_for_max_chars": 0,
        "dropped_over_max_chars": 0,
    }

    for tid, attempts in by_task.items():
        if tid not in task_specs:
            stats["missing_task_spec"] += len(attempts)

    for tid, spec in task_specs.items():
        attempts = by_task.get(tid)
        if not attempts:
            continue
        spec_cat = (
            spec.category
            if hasattr(spec, "category")
            else str(spec.get("category", "") if isinstance(spec, Mapping) else "")
        )
        for attempt in attempts:
            category = str(attempt.get("category") or spec_cat)
            if (include_set and category not in include_set) or category in exclude_set:
                stats["filtered_category"] += 1
                continue
            passed = _attempt_passed(attempt)
            if mode == "all_fail" and (task_has_pass[tid] or passed):
                stats["filtered_mode"] += 1
                continue
            if mode == "failed_only" and passed:
                stats["filtered_mode"] += 1
                continue

            raw_messages = attempt.get("messages")
            if not raw_messages or not isinstance(raw_messages, list):
                stats["errored_attempts"] += 1
                continue

            capped, hit_turns, hit_chars = _cap_conversation(raw_messages, max_turns=max_turns, max_chars=max_chars)
            if capped is None:
                if hit_chars:
                    stats["dropped_over_max_chars"] += 1
                else:
                    stats["errored_attempts"] += 1
                continue
            if hit_turns:
                stats["trimmed_for_max_turns"] += 1
            if hit_chars:
                stats["trimmed_for_max_chars"] += 1

            hint = hints_cache.get(tid)
            if hint is None:
                hint = build_privileged_hint(spec)
                hints_cache[tid] = hint

            rows.append(
                {
                    "task_id": tid,
                    "category": category,
                    "attempt": int(attempt.get("attempt", 0)),
                    "reward": float(attempt.get("reward", 0.0)),
                    "full_pass": passed,
                    "assistant_turns": sum(1 for m in capped if m["role"] == "assistant"),
                    "total_chars": _message_chars(capped),
                    "messages": capped,
                    "answer": hint,
                }
            )

    return rows, stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rollouts", type=Path, required=True, help="Rollouts JSONL (e.g. kept_tasks.rollouts.jsonl).")
    parser.add_argument("--tasks", type=Path, required=True, help="Task specs JSONL (compiled or overlay format).")
    parser.add_argument("--output", type=Path, required=True, help="Output Halo SelfDistillationTrainer JSONL.")
    parser.add_argument(
        "--mode",
        choices=("all_fail", "failed_only", "mixed"),
        default="failed_only",
        help="Attempt selection: all_fail (0/K tasks only), failed_only (default), or mixed (all attempts).",
    )
    parser.add_argument("--max-chars", type=int, default=None, help="Maximum total character length per trajectory.")
    parser.add_argument("--max-turns", type=int, default=None, help="Maximum assistant turns per trajectory.")
    parser.add_argument(
        "--include-categories",
        nargs="*",
        default=[],
        help="Optional allowlist of task categories (space- or comma-separated).",
    )
    parser.add_argument(
        "--exclude-categories",
        nargs="*",
        default=[],
        help="Optional denylist of task categories (space- or comma-separated).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    task_specs = load_task_specs(args.tasks)
    rollouts = _read_jsonl(args.rollouts)
    rows, stats = build_rows(
        rollouts,
        task_specs,
        mode=args.mode,
        max_chars=args.max_chars,
        max_turns=args.max_turns,
        include_categories=args.include_categories,
        exclude_categories=args.exclude_categories,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary: dict[str, Any] = {
        "mode": args.mode,
        "task_specs": len(task_specs),
        "input_rollouts": len(rollouts),
        "rows": len(rows),
        "unique_tasks": len({r["task_id"] for r in rows}),
        "by_category": dict(sorted(Counter(r["category"] for r in rows).items())),
        **stats,
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
