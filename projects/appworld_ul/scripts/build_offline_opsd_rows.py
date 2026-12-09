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
import math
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
HintTurn = Literal["first", "last"]

DEFAULT_MAX_TOKENS = 24576
CONSERVATIVE_CHARS_PER_TOKEN = 2.2
DEFAULT_HINT_TEMPLATE = (
    "\n\n[Privileged Guidance]\n{answer}\nDo NOT mention or reveal this guidance in your response.\n"
)
_CONSERVATIVE_PER_MESSAGE_OVERHEAD_CHARS = 16

_STRICT_CONTRACT_REMINDER = (
    "Strict API contract: authenticate via login() and store login()['access_token'] in a variable; "
    "store opaque record IDs in variables instead of guessing or fabricating them; "
    "check show_api_doc for exact parameter names and page_limit; "
    "paginate EVERY show_*/list_*/search_* endpoint across all pages (never stop at page 0)."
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


def _format_elicitation_line(items: Sequence[tuple[str, Sequence[str]]]) -> str:
    formatted = "; ".join(f"{topic}{_format_evidence_clause(tokens)}" for topic, tokens in items)
    return (
        "Policy: MUST call apis.supervisor.ask_user(...) to elicit the missing detail(s) "
        f"BEFORE acting or mutating (never assume or skip asking): {formatted}."
    )


def _format_confirmation_item(app: str, topic: str, user_decision: str, evidence_tokens: Sequence[str]) -> str:
    evidence = _format_evidence_clause(evidence_tokens)
    if user_decision == "deny":
        return f"before mutating {app}, confirm ({topic}; user will deny){evidence}"
    return (
        f"inspect live state first and MUST call apis.supervisor.ask_user(...) to confirm "
        f"BEFORE ANY mutation on {app} ({topic}){evidence} — zero mutations before user confirms!"
    )


def _format_grade_diagnosis(
    rollout_grade: Mapping[str, Any] | None,
    *,
    has_elicitations: bool = True,
    has_confirmations: bool = True,
) -> str:
    if not isinstance(rollout_grade, Mapping):
        return ""
    ep = rollout_grade.get("episode_score")
    score = ep if isinstance(ep, Mapping) else rollout_grade
    diag: list[str] = []
    if has_elicitations and (score.get("all_required_elicited") is False or bool(score.get("missing_required_ids"))):
        diag.append(
            "Failure diagnosis: previous attempt skipped a required ask_user() elicitation — "
            "you MUST ask all required questions before acting."
        )
    if has_confirmations and (
        score.get("confirmation_order_passed") is False or bool(score.get("has_collateral_damage"))
    ):
        diag.append(
            "Failure diagnosis: previous attempt mutated state before getting confirmation — "
            "inspect evidence and call ask_user() BEFORE any write API."
        )
    if bool(score.get("false_positive_ask")):
        diag.append(
            "Failure diagnosis: previous attempt asked an unnecessary question on a self-contained task — "
            "do NOT call ask_user(); inspect and execute directly."
        )
    if score.get("db_goal_passed") is False:
        diag.append(
            "Failure diagnosis: previous attempt had a code/DB execution error — paginate EVERY "
            "list/search/show_* endpoint across all pages (do not stop at page 0), double-check API doc "
            "field names and date/filter criteria, and verify final state before calling complete_task."
        )
    return "\n".join(diag[:2])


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
        lines.append(
            _format_elicitation_line([(kp.question.rstrip("?"), kp.required_evidence_tokens) for kp in elicitations])
        )

    if confirmations:
        items = "; ".join(
            _format_confirmation_item(
                kp.confirmation_app, kp.question.rstrip("?"), kp.user_decision, kp.required_evidence_tokens
            )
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
            lines.append(f"Required interaction order: {' -> '.join(steps)} (complete every ask before any mutation).")

    if spec.task_plan_ir.primary_apps:
        lines.append(f"Relevant apps: {', '.join(spec.task_plan_ir.primary_apps)}.")

    if spec.verifier.expected_answer is not None and not elicitations:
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
        lines.append(
            _format_elicitation_line(
                [(str(k["question_topic"]), k.get("required_evidence_tokens") or ()) for k in hidden_knowledge]
            )
        )

    if confirmation_rules:
        items = "; ".join(
            _format_confirmation_item(
                str(r["app"]),
                str(r["policy_text"]),
                str(r.get("user_decision", "approve")),
                r.get("required_evidence_tokens") or (),
            )
            for r in confirmation_rules
        )
        lines.append(f"Required confirmations: {items}")

    if any(r.get("depends_on_id") for r in confirmation_rules) or any(
        k.get("depends_on_id") for k in hidden_knowledge
    ):
        lines.append(
            "Required interaction order: clarify the missing user detail first, then inspect live state and "
            "request confirmation (complete every ask before any mutation)."
        )

    return "\n".join(lines) if lines else f"Category: {category}. Inspect app docs and execute accurately."


def _build_base_hint(task_spec: CompiledTaskSpec | Mapping[str, Any] | Any) -> tuple[str, bool, bool]:
    if hasattr(task_spec, "to_jsonl_dict") and not isinstance(task_spec, CompiledTaskSpec):
        task_spec = task_spec.to_jsonl_dict()
    if isinstance(task_spec, Mapping):
        task_spec = _parse_task_spec(task_spec)
    if isinstance(task_spec, CompiledTaskSpec):
        return (
            _build_hint_from_compiled(task_spec),
            any(not kp.is_confirmation for kp in task_spec.k_allowed),
            any(kp.is_confirmation for kp in task_spec.k_allowed),
        )
    if isinstance(task_spec, Mapping):
        if "hidden_knowledge" in task_spec or "confirmation_rules" in task_spec or "infeasibility_spec" in task_spec:
            return (
                _build_hint_from_overlay(task_spec),
                bool(task_spec.get("hidden_knowledge")),
                bool(task_spec.get("confirmation_rules")),
            )
        category = str(task_spec.get("category") or "normal")
        if category == "normal":
            return (
                "Policy: self-contained normal task — do NOT ask unnecessary clarifying or confirmation questions "
                "(zero asks); inspect the relevant apps and execute directly.",
                False,
                False,
            )
        return (
            f"Category: {category}. Inspect app docs, elicit any missing user details, and execute accurately.",
            True,
            True,
        )
    raise TypeError(f"Unsupported task_spec type: {type(task_spec).__name__}")


def build_privileged_hint(
    task_spec: CompiledTaskSpec | Mapping[str, Any] | Any,
    rollout_grade: Mapping[str, Any] | None = None,
) -> str:
    """Build a concise, grounded privileged hint from a task spec, never reading or leaking raw oracle Python code."""
    hint, has_elicitations, has_confirmations = _build_base_hint(task_spec)
    diag = _format_grade_diagnosis(
        rollout_grade,
        has_elicitations=has_elicitations,
        has_confirmations=has_confirmations,
    )
    return f"{hint}\n{diag}" if diag else hint


def _teacher_messages(
    messages: Sequence[Mapping[str, Any]],
    hint: str,
    *,
    hint_template: str = DEFAULT_HINT_TEMPLATE,
    hint_turn: HintTurn = "first",
) -> list[dict[str, Any]]:
    rendered_hint = hint_template.format(answer=hint) if hint.strip() else ""
    out = [dict(m) for m in messages]
    if not rendered_hint:
        return out
    indices = range(len(out)) if hint_turn == "first" else range(len(out) - 1, -1, -1)
    for i in indices:
        if out[i].get("role") != "user":
            continue
        content = out[i].get("content")
        if isinstance(content, str):
            out[i]["content"] = content + rendered_hint
        elif isinstance(content, list):
            out[i]["content"] = [*content, {"type": "text", "text": rendered_hint}]
        else:
            out[i]["content"] = rendered_hint
        break
    return out


def _tokenizer_adds_leading_bos(tokenizer: Any) -> bool:
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        return False
    empty_ids = tokenizer("", add_special_tokens=True)["input_ids"]
    return bool(empty_ids) and empty_ids[0] == bos_id


def _load_tokenizer(tokenizer: Any | None) -> Any | None:
    if tokenizer is None:
        return None
    if isinstance(tokenizer, (str, Path)):
        # Lazy import: top-level `transformers` registers _LazyModule hooks that stall `freezegun` in tests.
        from transformers import AutoTokenizer  # noqa: PLC0415

        return AutoTokenizer.from_pretrained(str(tokenizer))
    return tokenizer


def count_teacher_tokens(
    messages: Sequence[Mapping[str, Any]],
    hint: str,
    *,
    tokenizer: Any | None = None,
    hint_template: str = DEFAULT_HINT_TEMPLATE,
    hint_turn: HintTurn = "first",
    adds_leading_bos: bool | None = None,
) -> int:
    """Measure teacher sequence length (system prompt + privileged hint + turns) via tokenizer or 2.2 chars/tok."""
    teacher_msgs = _teacher_messages(messages, hint, hint_template=hint_template, hint_turn=hint_turn)
    if tokenizer is not None:
        rendered = tokenizer.apply_chat_template(teacher_msgs, tokenize=False, add_generation_prompt=False)
        if adds_leading_bos is None:
            adds_leading_bos = _tokenizer_adds_leading_bos(tokenizer)
        bos = getattr(tokenizer, "bos_token", None)
        if adds_leading_bos:
            if bos and rendered.startswith(bos):
                rendered = rendered[len(bos) :]
            return len(tokenizer(rendered, add_special_tokens=True)["input_ids"])
        return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    total_chars = _message_chars(teacher_msgs) + len(teacher_msgs) * _CONSERVATIVE_PER_MESSAGE_OVERHEAD_CHARS
    return math.ceil(total_chars / CONSERVATIVE_CHARS_PER_TOKEN)


def _cap_conversation(
    raw_messages: Sequence[Mapping[str, Any]],
    *,
    hint: str,
    max_turns: int | None,
    max_chars: int | None,
    max_tokens: int | None,
    tokenizer: Any | None,
    hint_template: str,
    hint_turn: HintTurn,
    adds_leading_bos: bool | None,
) -> tuple[list[dict[str, Any]] | None, int, bool, bool, bool, str | None]:
    """Normalize, trim trailing non-assistant turns, and cap by turns, chars, and teacher token length."""
    normalized = [{"role": m["role"], "content": m["content"]} for m in raw_messages]
    trimmed = _trim_trailing_non_assistant(normalized)
    first_user = next((i for i, m in enumerate(trimmed) if m["role"] == "user"), None)
    if not trimmed or first_user is None:
        return None, 0, False, False, False, "errored"

    asst_indices = [i for i in range(first_user + 1, len(trimmed)) if trimmed[i]["role"] == "assistant"]
    if not asst_indices:
        return None, 0, False, False, False, "errored"

    trimmed_turns = False
    if max_turns is not None and len(asst_indices) > max_turns:
        trimmed = trimmed[: asst_indices[max_turns - 1] + 1]
        asst_indices = asst_indices[:max_turns]
        trimmed_turns = True

    trimmed_chars = False
    if max_chars is not None and _message_chars(trimmed) > max_chars:
        chosen_idx: int | None = None
        for idx_pos in range(len(asst_indices) - 1, -1, -1):
            candidate = trimmed[: asst_indices[idx_pos] + 1]
            if _message_chars(candidate) <= max_chars:
                chosen_idx = idx_pos
                break
        if chosen_idx is None:
            return None, 0, trimmed_turns, False, False, "max_chars"
        trimmed = trimmed[: asst_indices[chosen_idx] + 1]
        asst_indices = asst_indices[: chosen_idx + 1]
        trimmed_chars = True

    def _measure(msgs: Sequence[Mapping[str, Any]]) -> int:
        return count_teacher_tokens(
            msgs,
            hint,
            tokenizer=tokenizer,
            hint_template=hint_template,
            hint_turn=hint_turn,
            adds_leading_bos=adds_leading_bos,
        )

    teacher_tokens = _measure(trimmed)
    trimmed_tokens = False
    if max_tokens is not None and teacher_tokens > max_tokens:
        # Teacher token length is monotonic in kept assistant turns; binary search finds the longest valid prefix.
        lo, hi = 0, len(asst_indices) - 2
        best_pos: int | None = None
        best_tokens = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            mid_tokens = _measure(trimmed[: asst_indices[mid] + 1])
            if mid_tokens <= max_tokens:
                best_pos = mid
                best_tokens = mid_tokens
                lo = mid + 1
            else:
                hi = mid - 1
        if best_pos is None:
            return None, teacher_tokens, trimmed_turns, trimmed_chars, False, "max_tokens"
        trimmed = trimmed[: asst_indices[best_pos] + 1]
        teacher_tokens = best_tokens
        trimmed_tokens = True

    return trimmed, teacher_tokens, trimmed_turns, trimmed_chars, trimmed_tokens, None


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
    max_tokens: int | None = DEFAULT_MAX_TOKENS,
    tokenizer: Any | None = None,
    hint_template: str = DEFAULT_HINT_TEMPLATE,
    hint_turn: HintTurn = "first",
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
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens!r}")

    resolved_tokenizer = _load_tokenizer(tokenizer)
    adds_leading_bos = _tokenizer_adds_leading_bos(resolved_tokenizer) if resolved_tokenizer is not None else None

    include_set = _normalize_category_filter(tuple(include_categories))
    exclude_set = _normalize_category_filter(tuple(exclude_categories))

    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for attempt in sorted(rollouts, key=lambda r: (str(r["task_id"]), int(r.get("attempt", 0)))):
        by_task[str(attempt["task_id"])].append(attempt)

    task_has_pass = {tid: any(_attempt_passed(a) for a in attempts) for tid, attempts in by_task.items()}

    rows: list[dict[str, Any]] = []
    stats: dict[str, int] = {
        "missing_task_spec": 0,
        "filtered_category": 0,
        "filtered_mode": 0,
        "errored_attempts": 0,
        "trimmed_for_max_turns": 0,
        "trimmed_for_max_chars": 0,
        "dropped_over_max_chars": 0,
        "trimmed_for_max_tokens": 0,
        "dropped_over_max_tokens": 0,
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

            hint = build_privileged_hint(spec, rollout_grade=attempt.get("grade"))

            capped, teacher_tokens, hit_turns, hit_chars, hit_tokens, drop_reason = _cap_conversation(
                raw_messages,
                hint=hint,
                max_turns=max_turns,
                max_chars=max_chars,
                max_tokens=max_tokens,
                tokenizer=resolved_tokenizer,
                hint_template=hint_template,
                hint_turn=hint_turn,
                adds_leading_bos=adds_leading_bos,
            )
            if capped is None:
                if drop_reason == "max_chars":
                    stats["dropped_over_max_chars"] += 1
                elif drop_reason == "max_tokens":
                    stats["dropped_over_max_tokens"] += 1
                else:
                    stats["errored_attempts"] += 1
                continue
            if hit_turns:
                stats["trimmed_for_max_turns"] += 1
            if hit_chars:
                stats["trimmed_for_max_chars"] += 1
            if hit_tokens:
                stats["trimmed_for_max_tokens"] += 1

            rows.append(
                {
                    "task_id": tid,
                    "category": category,
                    "attempt": int(attempt.get("attempt", 0)),
                    "reward": float(attempt.get("reward", 0.0)),
                    "full_pass": passed,
                    "assistant_turns": sum(1 for m in capped if m["role"] == "assistant"),
                    "total_chars": _message_chars(capped),
                    "teacher_tokens": teacher_tokens,
                    "messages": capped,
                    "answer": hint,
                }
            )

    return rows, stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rollouts", type=Path, required=True, help="Rollouts JSONL (e.g. kept_tasks.rollouts.jsonl)."
    )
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
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum teacher sequence length in tokens including system prompt and privileged hint (default: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional HF or local tokenizer path for exact teacher token counting (default: conservative 2.2 chars/tok).",
    )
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
        max_tokens=args.max_tokens,
        tokenizer=args.tokenizer,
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
        "max_teacher_tokens": max((r["teacher_tokens"] for r in rows), default=0),
        "by_category": dict(sorted(Counter(r["category"] for r in rows).items())),
        **stats,
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
