"""Counterfactual blind-unsolvability check for user facts a task withholds from Turn 1."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

# (db_diff, expected_answer, error) from executing one oracle program in a fresh WorldRuntime.
OracleRun = Callable[[str], tuple[Mapping[str, Any], Any, str | None]]

_MAX_CANDIDATE_ROWS = 6


def _norm(value: Any) -> str:
    return str(value if value is not None else "").strip().lower()


def _value_columns(before_snap: Mapping[str, Sequence[Mapping[str, Any]]], value: str) -> set[tuple[str, str]]:
    """Return every (table, column) whose live cell equals ``value`` (case-insensitive)."""
    target = _norm(value)
    return {
        (table, col)
        for table, rows in before_snap.items()
        for row in rows
        for col, cell in row.items()
        if not isinstance(cell, (dict, list)) and _norm(cell) == target
    }


def _substitute_literal(code: str, secret: str, alt: str) -> str | None:
    """Replace the secret's literal occurrences in oracle code (string or bare number); ``None`` if absent."""
    out = code
    for q in ("'", '"'):
        out = out.replace(f"{q}{secret}{q}", f"{q}{alt}{q}")
    if out != code:
        return out
    if re.fullmatch(r"-?\d+(?:\.\d+)?", secret) and re.fullmatch(r"-?\d+(?:\.\d+)?", alt):
        out = re.sub(rf"(?<![\w.]){re.escape(secret)}(?![\w.])", alt, code)
        if out != code:
            return out
    return None


def _outcome_key(diff: Mapping[str, Any], answer: Any) -> str:
    return json.dumps({"diff": diff, "answer": _norm(answer)}, sort_keys=True, ensure_ascii=False, default=str)


def find_candidate_rows(
    before_snap: Mapping[str, Sequence[Mapping[str, Any]]],
    values: Sequence[str],
) -> list[dict[str, Any]]:
    """Return live rows holding any of ``values`` in a cell, tagged with their table, for the scenario gate."""
    wanted = {_norm(v) for v in values if _norm(v)}
    out: list[dict[str, Any]] = []
    for table, rows in before_snap.items():
        for row in rows:
            if any(not isinstance(c, (dict, list)) and _norm(c) in wanted for c in row.values()):
                out.append({"table": table, **{k: (v[:120] if isinstance(v, str) else v) for k, v in row.items()}})
                if len(out) >= _MAX_CANDIDATE_ROWS:
                    return out
    return out


def check_blind_unsolvable(
    fact: Mapping[str, Any],
    *,
    oracle_python: str,
    before_snap: Mapping[str, Sequence[Mapping[str, Any]]],
    base_diff: Mapping[str, Any],
    base_answer: Any,
    expect_abort: bool,
    run_oracle: OracleRun | None,
) -> list[str]:
    """Return errors unless a blind agent guessing any declared alternative would be graded wrong.

    The fact must list ``alternative_values``. When the secret is a live DB value, every alternative must be a
    live value of the same column (a real competing record). With ``run_oracle``, substituting each alternative
    into the oracle must execute cleanly and, unless the task aborts, change the DB diff or the answer; a chained
    task passes ``None``, since its later rounds hold only for the secret's record.
    """
    secret = str(fact.get("secret_value") or "").strip()
    raw_alts = fact.get("alternative_values")
    alts = [str(a).strip() for a in (raw_alts if isinstance(raw_alts, list) else []) if str(a).strip()]
    alts = [a for a in dict.fromkeys(alts) if _norm(a) != _norm(secret)]
    if not secret:
        return []
    if not alts:
        return [
            f"alternative_values is empty for withheld secret_value {secret!r}: list the other live values Turn 1 "
            "could equally refer to (if only one record fits Turn 1, the detail is not missing; withhold another one)."
        ]
    errs: list[str] = []
    secret_cols = _value_columns(before_snap, secret)
    if secret_cols:
        for alt in alts:
            if not (_value_columns(before_snap, alt) & secret_cols):
                errs.append(
                    f"alternative_values entry {alt!r} is not a live value of the same column as secret_value {secret!r} "
                    f"({sorted(f'{t}.{c}' for t, c in secret_cols)[:2]}); alternatives must be competing live records."
                )
        if errs:
            return errs
    if run_oracle is None:
        return []
    base_key = _outcome_key(base_diff, base_answer)
    for alt in alts:
        alt_code = _substitute_literal(oracle_python, secret, alt)
        if alt_code is None:
            return [f"oracle_python must use withheld secret_value {secret!r} as a literal argument value."]
        diff, answer, err = run_oracle(alt_code)
        if err:
            errs.append(
                f"oracle_python crashes when the user picks alternative {alt!r} instead of {secret!r}: "
                f"{err.strip().splitlines()[-1][:160]} (alternatives must be values the task can act on)."
            )
        elif not expect_abort and _outcome_key(diff, answer) == base_key:
            errs.append(
                f"Choosing alternative {alt!r} instead of secret_value {secret!r} gives the same DB diff and answer, "
                "so the withheld detail does not matter; withhold a detail that changes the outcome."
            )
    return errs
