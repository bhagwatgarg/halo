"""Deterministic trajectory hygiene scoring and SFT cleanliness gates."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from projects.appworld_ul.scaffold.protocol import (
    NO_VALID_CODE_OBSERVATION_MARKER,
    count_code_blocks,
    has_unbalanced_think_tags,
    strip_think_blocks,
)

_PYTHON_BUG_MARKERS: tuple[str, ...] = (
    "SyntaxError:",
    "NameError:",
    "TypeError:",
    "KeyError:",
    "AttributeError:",
    "ValueError:",
    "IndexError:",
    "ZeroDivisionError:",
)

_REPL_ERROR_MARKERS: tuple[str, ...] = (
    "Traceback (most recent call last):",
    *_PYTHON_BUG_MARKERS,
)

_EXPECTED_TRAP_OPS: frozenset[str] = frozenset(
    {
        "F1_bad_target_api_error",
        "F3_temporal_or_stock_violation",
        "F4_missing_api_capability_pivot",
        "F5_true_abort",
        "CASCADE_invalid_param",
    }
)

_STEERING_META_LEAK_MARKERS: tuple[str, ...] = (
    "previous attempt",
    "last attempt",
    "earlier attempt",
    "failed check",
    "as reminded",
    "per the reminder",
    "earlier run",
    "on my last try",
)


def has_steering_meta_leak(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Return True if any assistant turn (including inside ``<think>`` blocks) leaks steering/retry meta-talk."""
    for msg in messages:
        if str(msg.get("role", "")) != "assistant":
            continue
        low = str(msg.get("content", "")).lower()
        if any(marker in low for marker in _STEERING_META_LEAK_MARKERS):
            return True
    return False


def _extract_trap_ops(spec: Any) -> set[str]:
    """Return expected failed-probe trap operator names present on ``spec``."""
    ops: set[str] = set()
    if spec is None:
        return ops
    sub_cats = spec.get("sub_categories") if isinstance(spec, Mapping) else getattr(spec, "sub_categories", None)
    if isinstance(sub_cats, (list, tuple, set, frozenset)):
        ops.update(str(item) for item in sub_cats)
    pert = spec.get("perturbation") if isinstance(spec, Mapping) else getattr(spec, "perturbation", None)
    if pert is not None:
        pert_ops = pert.get("ops") if isinstance(pert, Mapping) else getattr(pert, "ops", None)
        if isinstance(pert_ops, (list, tuple, set, frozenset)):
            ops.update(str(item) for item in pert_ops)
    return ops & _EXPECTED_TRAP_OPS


def _count_repl_errors(messages: Sequence[Mapping[str, Any]], *, trap_allowance: int = 0) -> int:
    """Count REPL ``Observation:`` user turns containing Python traceback/exception markers (exempting up to ``trap_allowance`` expected ``CompiledApiError`` probes)."""
    count = 0
    exempted = 0
    for msg in messages:
        if str(msg.get("role", "")) != "user":
            continue
        content = str(msg.get("content", ""))
        if not content.lstrip().startswith("Observation:"):
            continue
        if any(marker in content for marker in _REPL_ERROR_MARKERS):
            is_expected_api_err = (
                exempted < trap_allowance
                and "CompiledApiError:" in content
                and not any(bm in content for bm in _PYTHON_BUG_MARKERS)
            )
            if is_expected_api_err:
                exempted += 1
                continue
            count += 1
    return count


def _extract_call_fields(ev: Any) -> tuple[str, str, Any, bool]:
    if isinstance(ev, Mapping):
        return (
            str(ev.get("app", "")),
            str(ev.get("endpoint", "")),
            ev.get("args", {}),
            bool(ev.get("ok", True)),
        )
    return (
        str(getattr(ev, "app", "")),
        str(getattr(ev, "endpoint", "")),
        getattr(ev, "args", {}),
        bool(getattr(ev, "ok", True)),
    )


def _inspect_turn_format(
    messages: Sequence[Mapping[str, Any]],
    max_code_blocks_per_turn: int,
) -> tuple[int, int, int, int, int, int]:
    """Return turn format counters across messages."""
    multi_block_turns = 0
    max_blocks = 0
    zero_code_turns = 0
    empty_visible_turns = 0
    unbalanced_think_turns = 0
    no_valid_code_observations = 0
    for msg in messages:
        role = str(msg.get("role", ""))
        content = str(msg.get("content", ""))
        if role == "assistant":
            if has_unbalanced_think_tags(content):
                unbalanced_think_turns += 1
            if not strip_think_blocks(content):
                empty_visible_turns += 1
            blocks = count_code_blocks(content)
            if blocks == 0:
                zero_code_turns += 1
            if blocks > max_blocks:
                max_blocks = blocks
            if blocks > max_code_blocks_per_turn:
                multi_block_turns += 1
        elif role == "user" and NO_VALID_CODE_OBSERVATION_MARKER in content:
            no_valid_code_observations += 1
    return (
        multi_block_turns,
        max_blocks,
        zero_code_turns,
        empty_visible_turns,
        unbalanced_think_turns,
        no_valid_code_observations,
    )


def _infer_required_rounds(spec: Any) -> int:
    """Infer required interactive user Q&A rounds from ``spec`` (0..3+)."""
    if spec is None:
        return 0
    k_allowed = spec.get("k_allowed") if isinstance(spec, Mapping) else getattr(spec, "k_allowed", None)
    if isinstance(k_allowed, (list, tuple, set, frozenset)):
        return len(k_allowed)
    req_ids = (
        spec.get("required_elicitation_ids")
        if isinstance(spec, Mapping)
        else getattr(spec, "required_elicitation_ids", None)
    )
    if isinstance(req_ids, (list, tuple, set, frozenset)):
        return len(req_ids)
    k_set = spec.get("knowledge_set") if isinstance(spec, Mapping) else getattr(spec, "knowledge_set", None)
    c_rules = (
        spec.get("confirmation_rules")
        if isinstance(spec, Mapping)
        else getattr(spec, "confirmation_rules", None)
    )
    n_k = len(k_set) if isinstance(k_set, (list, tuple, set, frozenset)) else 0
    n_c = len(c_rules) if isinstance(c_rules, (list, tuple, set, frozenset)) else 0
    return n_k + n_c


def compute_trajectory_hygiene(
    spec: Any,
    messages: Sequence[Mapping[str, Any]],
    call_events: Sequence[Any],
    *,
    interaction_f1: float,
    turns_used: int,
    silent_turns: int,
    stage3_verdict: str = "pass",
    max_sft_turns: int | None = None,
    max_repl_errors: int = 0,
    max_unexpected_api_errors: int = 1,
    max_duplicate_api_calls: int = 1,
    max_silent_turns: int = 0,
    max_code_blocks_per_turn: int = 1,
    min_interaction_f1: float = 0.80,
    require_stage3_pass: bool = True,
    check_steering_meta_leak: bool = False,
) -> dict[str, Any]:
    """Compute trajectory hygiene metrics and SFT cleanliness verdict for one episode."""
    num_required_rounds = _infer_required_rounds(spec)
    eff_max_sft_turns = (
        14 + 4 * min(3, max(0, num_required_rounds))
        if max_sft_turns is None
        else int(max_sft_turns)
    )
    trap_allowance = len(_extract_trap_ops(spec))
    repl_errors = _count_repl_errors(messages, trap_allowance=trap_allowance)
    (
        multi_block_turns,
        max_code_blocks_in_turn,
        zero_code_turns,
        empty_visible_turns,
        unbalanced_think_turns,
        no_valid_code_observations,
    ) = _inspect_turn_format(messages, max_code_blocks_per_turn)
    raw_api_errors = 0
    duplicate_api_calls = 0
    seen_calls: set[tuple[str, str, str]] = set()

    for ev in call_events:
        app, endpoint, args, ok = _extract_call_fields(ev)
        if app == "supervisor":
            continue
        if not ok:
            raw_api_errors += 1
        sig = (app, endpoint, json.dumps(args, sort_keys=True, default=str))
        if sig in seen_calls:
            duplicate_api_calls += 1
        else:
            seen_calls.add(sig)

    unexpected_api_errors = max(0, raw_api_errors - trap_allowance)
    eff_verdict = str(stage3_verdict or "pass")
    f1_val = float(interaction_f1)

    reasons: list[str] = []
    if repl_errors > max_repl_errors:
        reasons.append(f"repl_errors={repl_errors}>{max_repl_errors}")
    if multi_block_turns > 0:
        reasons.append(
            f"multi_block_turns={multi_block_turns}>0(max={max_code_blocks_in_turn}>{max_code_blocks_per_turn})"
        )
    if zero_code_turns > 0:
        reasons.append(f"zero_code_turns={zero_code_turns}>0")
    if empty_visible_turns > 0:
        reasons.append(f"empty_visible_turns={empty_visible_turns}>0")
    if unbalanced_think_turns > 0:
        reasons.append(f"unbalanced_think_turns={unbalanced_think_turns}>0")
    if no_valid_code_observations > 0:
        reasons.append(f"no_valid_code_observations={no_valid_code_observations}>0")
    if unexpected_api_errors > max_unexpected_api_errors:
        reasons.append(f"unexpected_api_errors={unexpected_api_errors}>{max_unexpected_api_errors}")
    if duplicate_api_calls > max_duplicate_api_calls:
        reasons.append(f"duplicate_api_calls={duplicate_api_calls}>{max_duplicate_api_calls}")
    if turns_used > eff_max_sft_turns:
        reasons.append(f"turns_used={turns_used}>{eff_max_sft_turns}")
    if silent_turns > max_silent_turns:
        reasons.append(f"silent_turns={silent_turns}>{max_silent_turns}")
    if f1_val < min_interaction_f1:
        reasons.append(f"interaction_f1={f1_val:.2f}<{min_interaction_f1:.2f}")
    if require_stage3_pass and eff_verdict != "pass":
        reasons.append(f"stage3_verdict={eff_verdict}")
    meta_leak = bool(check_steering_meta_leak and has_steering_meta_leak(messages))
    if meta_leak:
        reasons.append("steering_meta_leak")

    return {
        "hygiene_clean": not reasons,
        "hygiene_reasons": reasons,
        "steering_meta_leak": meta_leak,
        "repl_errors": repl_errors,
        "multi_block_turns": multi_block_turns,
        "max_code_blocks_in_turn": max_code_blocks_in_turn,
        "zero_code_turns": zero_code_turns,
        "empty_visible_turns": empty_visible_turns,
        "unbalanced_think_turns": unbalanced_think_turns,
        "no_valid_code_observations": no_valid_code_observations,
        "raw_api_errors": raw_api_errors,
        "trap_allowance": trap_allowance,
        "unexpected_api_errors": unexpected_api_errors,
        "duplicate_api_calls": duplicate_api_calls,
        "silent_turns": int(silent_turns),
        "turns_used": int(turns_used),
        "max_sft_turns": eff_max_sft_turns,
        "interaction_f1": round(f1_val, 4),
        "stage3_verdict": eff_verdict,
    }
