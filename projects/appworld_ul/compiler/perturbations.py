"""Deterministic AppWorld-UL perturbation engine (U1-U3, F1-F5, C0-C3, CASCADE, Counterfactual Twins)."""

import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from projects.appworld_ul.compiler.axes import sample_writing_profile
from projects.appworld_ul.compiler.emitter import (
    CompiledApiError,
    _style_name,
    _to_camel,
    compile_world,
    is_api_error_result,
)
from projects.appworld_ul.compiler.fake_data import (
    append_qualifier_tag,
    extract_world_domain_terms,
    fake_capability_prefix,
    fake_person_name,
    fake_qualifier_pair,
    fake_record_title,
    fake_surname_pair,
    is_safe_synthetic_text,
    strip_trailing_parenthetical,
)
from projects.appworld_ul.compiler.prose import (
    ensure_required_verbatim_tokens_in_prompt,
    ensure_required_write_literals_in_prompt,
    format_human_datetime,
    format_human_time,
    humanize_identifier,
    render_constraint_intents_offline,
    select_voice_style,
)
from projects.appworld_ul.compiler.schema import (
    ColumnIR,
    CompiledTaskSpec,
    EndpointIR,
    KnowledgePairSpec,
    PerturbationOp,
    PerturbationSpec,
    TableIR,
    TaskCategory,
    TaskPlanIR,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import (
    find_state_machine,
    find_table,
    generate_native_sibling_pk,
    is_mutating_endpoint,
    is_person_label_col,
    parse_foreign_key_ref,
    resolve_table_ref,
    validator_capacity_column,
)
from projects.appworld_ul.compiler.workflows import (
    BaseCompiledTask,
    _repl_preamble,
    execute_oracle_and_diff,
    extract_required_write_literals,
)


class PerturbationConflictError(ValueError):
    """Raised when incompatible or overlapping UL perturbation operators are combined."""


_OP_SLOT: dict[PerturbationOp, str] = {
    "U1_db_entity_collision": "entity",
    "U2_cross_app_partial_ref": "entity",
    "U3_missing_implicit_constraint": "constraint",
    "F1_bad_target_api_error": "discovery",
    "F2_wrong_timeframe_or_relocated": "discovery",
    "F3_temporal_or_stock_violation": "discovery",
    "F4_missing_api_capability_pivot": "discovery",
    "F5_true_abort": "abort",
    "C0_negative_control": "confirm",
    "C1_conditional_trigger_positive": "confirm",
    "C2_selective_n_candidates": "confirm",
    "C3_cross_app_discrepancy": "confirm",
    "CASCADE_user_mistake": "cascade",
}


def corrupt_identifier_realistic(
    value: str,
    seed: int,
    existing_values: Iterable[str] = (),
) -> str:
    """Create a realistic 1-2 char typo/domain corruption (never fake placeholder domains)."""
    existing = {str(v).lower() for v in existing_values} | {value.lower()}
    rng = random.Random(seed)

    candidates: list[str] = []
    if "@" in value:
        local, domain = value.split("@", 1)
        if len(local) >= 3:
            for i in range(len(local) - 1):
                if local[i].isalpha() and local[i + 1].isalpha() and local[i] != local[i + 1]:
                    swapped = local[:i] + local[i + 1] + local[i] + local[i + 2 :]
                    candidates.append(f"{swapped}@{domain}")
            for i, ch in enumerate(local):
                if ch in "aeiou":
                    alt = {"a": "e", "e": "i", "i": "e", "o": "u", "u": "o"}[ch]
                    candidates.append(f"{local[:i]}{alt}{local[i + 1 :]}@{domain}")
        if "." in domain:
            d_base, tld = domain.rsplit(".", 1)
            alt_tld = {"io": "co", "com": "org", "org": "net", "net": "org"}.get(tld, "co")
            candidates.append(f"{local}@{d_base}.{alt_tld}")
    else:
        digit_runs = list(re.finditer(r"\d+", value))
        if digit_runs:
            digit_candidates: list[str] = []
            for run in digit_runs:
                s, e = run.start(), run.end()
                for i in range(s, e - 1):
                    if value[i] != value[i + 1]:
                        digit_candidates.append(value[:i] + value[i + 1] + value[i] + value[i + 2 :])
            last_run = digit_runs[-1]
            ls, le = last_run.start(), last_run.end()
            raw_digits = value[ls:le]
            width = len(raw_digits)
            num = int(raw_digits)
            for delta in (1, -1, 2, -2):
                nudged = num + delta
                if nudged >= 1:
                    fmt = f"{nudged:0{width}d}"
                    if fmt != raw_digits:
                        digit_candidates.append(value[:ls] + fmt + value[le:])
            for run in digit_runs:
                for i in range(run.start(), run.end()):
                    d = int(value[i])
                    for offset in (1, 9, 2):
                        new_d = (d + offset) % 10
                        cand = value[:i] + str(new_d) + value[i + 1 :]
                        if int(cand[run.start() : run.end()]) == 0:
                            continue
                        digit_candidates.append(cand)
            if value.isdigit():
                for extra in (num + 17, num + 100, num * 10 + 4):
                    if extra >= 1:
                        digit_candidates.append(str(extra))
            digit_candidates = list(dict.fromkeys(digit_candidates))
            rng.shuffle(digit_candidates)
            for cand in digit_candidates:
                if cand.lower() not in existing and cand != "0":
                    return cand

        start_idx = 1 if len(value) >= 4 else 0
        for i in range(start_idx, len(value) - 1):
            a, b = value[i], value[i + 1]
            if a.isalnum() and b.isalnum() and a != b:
                candidates.append(value[:i] + b + a + value[i + 2 :])
        if len(value) >= 4:
            candidates.append(value[:-1] + ("x" if value[-1] != "x" else "z"))

    rng.shuffle(candidates)
    for cand in candidates:
        if cand.lower() not in existing:
            return cand
    return f"{value}1" if f"{value}1".lower() not in existing else f"{value}_2"


def check_perturbation_compatibility(
    ops: Sequence[PerturbationOp],
    base_task: BaseCompiledTask | None = None,
    op_params: dict[str, Any] | None = None,
) -> list[str]:
    """Validate that composed UL operators touch disjoint slots/fields without contradictions."""
    del op_params
    issues: list[str] = []
    if len(ops) != len(set(ops)):
        issues.append("Duplicate perturbation operator in composition.")

    slots_seen: dict[str, PerturbationOp] = {}
    for op in ops:
        slot = _OP_SLOT[op]
        if slot in slots_seen:
            issues.append(f"Conflicting operators in {slot} slot: {slots_seen[slot]} and {op}.")
        slots_seen[slot] = op

    op_set = set(ops)
    if "C0_negative_control" in op_set and len(op_set) > 1:
        issues.append("C0_negative_control requires empty K_allowed and cannot compose with ask-requiring operators.")

    if "F5_true_abort" in op_set and op_set & {
        "C1_conditional_trigger_positive",
        "C2_selective_n_candidates",
        "C3_cross_app_discrepancy",
        "U3_missing_implicit_constraint",
        "F3_temporal_or_stock_violation",
        "F4_missing_api_capability_pivot",
    }:
        issues.append("F5_true_abort cannot compose with mutation-completing confirmation/pivot operators.")

    if base_task is None:
        return issues

    if "F5_true_abort" in op_set:
        mut_app = base_task.target_context.get("mutate_app") or ""
        mut_ep_n = base_task.target_context.get("mutate_endpoint") or ""
        mut_ep_obj = next(
            (e for a in base_task.world_ir.apps if a.name == mut_app for e in a.endpoints if e.name == mut_ep_n),
            None,
        )
        if (
            mut_ep_obj is not None
            and mut_ep_obj.kind == "blob_store"
            and mut_ep_obj.blob_spec is not None
            and mut_ep_obj.blob_spec.action == "write"
        ):
            issues.append(
                "F5_true_abort cannot block an upsert blob_store(write) endpoint; "
                "use move/delete/attach_to_record or a state_transition/CRUD endpoint."
            )

    if (
        base_task.verifier.expect_zero_mutations
        and "C2_selective_n_candidates" in op_set
        and not base_task.target_context.get("target_rows")
    ):
        issues.append("C2_selective_n_candidates requires target rows on the primary table.")

    if "F3_temporal_or_stock_violation" in op_set:
        mut_app = base_task.target_context.get("mutate_app") or ""
        mut_ep_n = base_task.target_context.get("mutate_endpoint") or ""
        mut_ep_obj = next(
            (e for a in base_task.world_ir.apps if a.name == mut_app for e in a.endpoints if e.name == mut_ep_n),
            None,
        )
        if mut_ep_obj is not None and mut_ep_obj.kind in ("update", "create"):
            p_app = base_task.target_context.get("primary_app") or base_task.task_plan_ir.primary_apps[0]
            p_tbl_name = base_task.target_context.get("primary_table") or ""
            if p_tbl_name:
                p_tbl = _find_table(base_task.world_ir, p_app, p_tbl_name)
                has_date_col = any(_is_mutable_f3_datetime_col(c) for c in p_tbl.columns)
                has_stock_col = any(c.name.strip().lower() in ("qty", "quantity", "stock") for c in p_tbl.columns)
                if not has_date_col and not has_stock_col:
                    issues.append(
                        f"F3_temporal_or_stock_violation requires a non-audit datetime or stock column on {p_app}.{p_tbl_name}."
                    )

    if base_task.task_plan_ir.complexity_tier == "batch_multi_row" and op_set & {
        "U1_db_entity_collision",
        "U2_cross_app_partial_ref",
        "F1_bad_target_api_error",
        "C2_selective_n_candidates",
        "CASCADE_user_mistake",
    }:
        issues.append("batch_multi_row cannot compose with single-row disambiguation operators (U1/U2/F1/C2/CASCADE).")

    if op_set & {"C1_conditional_trigger_positive", "C0_negative_control", "U3_missing_implicit_constraint"}:
        p_app = base_task.target_context.get("primary_app") or base_task.task_plan_ir.primary_apps[0]
        p_tbl_name = base_task.target_context.get("primary_table") or ""
        if p_tbl_name:
            p_tbl = _find_table(base_task.world_ir, p_app, p_tbl_name)
            t_rows = base_task.target_context.get("target_rows") or p_tbl.seed_rows
            sample_row = t_rows[0] if t_rows else {}
            if _pick_metric_col(p_tbl, sample_row) is None:
                issues.append(f"Numeric metric column required on {p_app}.{p_tbl_name} for {sorted(op_set)}.")

    if op_set & {
        "U1_db_entity_collision",
        "U2_cross_app_partial_ref",
        "U3_missing_implicit_constraint",
        "F1_bad_target_api_error",
        "F2_wrong_timeframe_or_relocated",
        "C2_selective_n_candidates",
        "CASCADE_user_mistake",
    }:
        p_app = base_task.target_context.get("primary_app") or base_task.task_plan_ir.primary_apps[0]
        p_tbl_name = base_task.target_context.get("primary_table") or ""
        if p_tbl_name and _find_read_endpoint(base_task.world_ir, p_app, p_tbl_name) is None:
            issues.append(
                f"Read endpoint (list_paginated/search) required on {p_app}.{p_tbl_name} for {sorted(op_set)}."
            )

    return issues


def _infer_category(ops: Sequence[PerturbationOp]) -> TaskCategory:
    if not ops:
        return "normal"
    op_set = set(ops)
    if len(op_set) == 1:
        only = ops[0]
        if only == "C0_negative_control":
            return "normal"
        if only.startswith("U"):
            return "underspecified"
        if only.startswith("F"):
            return "infeasible"
        if only.startswith("C"):
            return "confirmation"
        return "compositional"
    if op_set.issubset({"C0_negative_control"}):
        return "normal"
    return "compositional"


def _find_table(world_ir: WorldIR, app_name: str, table_name: str) -> TableIR:
    tbl = find_table(world_ir, app_name, table_name, fallback_any_app=True)
    if tbl is not None:
        return tbl
    raise ValueError(f"Table {table_name!r} not found in world {world_ir.world_id!r}.")


def _find_read_endpoint(world_ir: WorldIR, app_name: str, table_name: str) -> EndpointIR | None:
    app = next(a for a in world_ir.apps if a.name == app_name)
    for ep in app.endpoints:
        if ep.table == table_name and ep.kind in ("list_paginated", "search"):
            return ep
    return None


_ID_COL_RE = re.compile(
    r"(?:^id$|_id$|[a-z0-9]Id$|_code$|[a-z0-9]Code$|_num$|[a-z0-9]Num$|_number$|[a-z0-9]Number$|"
    r"_key$|[a-z0-9]Key$|_no$|[a-z0-9]No$|_ref$|[a-z0-9]Ref$|_seq$|[a-z0-9]Seq$|"
    r"_idx$|[a-z0-9]Idx$|_index$|[a-z0-9]Index$|^(?:code|key|pk|fk)$)"
)
_PREFERRED_METRIC_WORDS: tuple[str, ...] = (
    "total",
    "amount",
    "price",
    "fee",
    "cost",
    "copay",
    "remaining",
    "budget",
    "balance",
    "stock",
    "qty",
    "quantity",
    "count",
    "hours",
    "duration",
    "minutes",
    "days",
    "points",
    "score",
    "weight",
    "mileage",
    "distance",
    "capacity",
    "seats",
    "credits",
    "rate",
    "penalty",
    "fine",
    "charge",
    "deposit",
    "limit",
    "size",
)
_NON_NAME_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "for",
        "new",
        "open",
        "draft",
        "pending",
        "queued",
        "requested",
        "scheduled",
        "active",
        "order",
        "record",
        "item",
    }
)


def _is_identifier_column(col: ColumnIR, tbl: TableIR) -> bool:
    return col.name == tbl.primary_key or col.foreign_key is not None or bool(_ID_COL_RE.search(col.name))


def _pick_metric_col(tbl: TableIR, row: dict[str, Any]) -> tuple[str, float] | None:
    """Pick a genuine non-ID, non-FK quantitative column from ``tbl`` (never PK/FK/id/code/key)."""
    candidates: list[tuple[int, str, float]] = []
    for col in tbl.columns:
        if col.col_type not in ("int", "float") or _is_identifier_column(col, tbl):
            continue
        val = row.get(col.name)
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            continue
        words = humanize_identifier(col.name).split()
        best_rank = len(_PREFERRED_METRIC_WORDS)
        for rank, kw in enumerate(_PREFERRED_METRIC_WORDS):
            if kw in words:
                best_rank = rank
                break
        candidates.append((best_rank, col.name, float(val)))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    _, col_name, col_val = candidates[0]
    return col_name, col_val


_HUMAN_THRESHOLD_STEPS: tuple[float, ...] = (
    1000.0,
    500.0,
    250.0,
    100.0,
    50.0,
    25.0,
    10.0,
    5.0,
    2.0,
    1.0,
    0.5,
)


def _round_human_threshold(raw: float, *, low: float, high: float, is_int: bool) -> float:
    """Snap ``raw`` to the coarsest human-friendly step strictly inside ``(low, high)`` (or ``> low`` if unbounded)."""
    bounded = high > low
    upper_cap = high if bounded else max(raw * 1.5, low + 5.0)
    min_positive = 1.0 if is_int else 0.5

    for step in _HUMAN_THRESHOLD_STEPS:
        if is_int and step < 1.0:
            continue
        nearest = round(raw / step) * step
        floored = math.floor(raw / step) * step
        ceiled = math.ceil(raw / step) * step
        cands = sorted(dict.fromkeys((nearest, floored, ceiled)), key=lambda c: (abs(c - raw), c))
        for cand in cands:
            if cand < min_positive:
                continue
            if bounded:
                if low < cand < high:
                    return float(int(round(cand))) if is_int else float(round(cand, 2))
            elif low < cand <= upper_cap:
                return float(int(round(cand))) if is_int else float(round(cand, 2))

    if is_int:
        thresh_i = int(round(raw))
        if thresh_i <= int(low):
            thresh_i = int(low) + 1
        return float(max(1, thresh_i))
    fallback = float(round(max(1.0, raw), 2))
    if bounded and not (low < fallback < high):
        fallback = float(round((low + high) / 2.0, 2))
    elif not bounded and fallback <= low:
        fallback = float(round(low + 0.5, 2))
    return fallback


def _compute_scaled_threshold(tbl: TableIR, m_col: str, target_row: dict[str, Any]) -> float:
    """Scale C1/C0 threshold cleanly to the column's actual seeded value distribution."""
    raw_vals = [
        float(r[m_col])
        for r in tbl.seed_rows
        if m_col in r and isinstance(r[m_col], (int, float)) and not isinstance(r[m_col], bool)
    ]
    target_val = float(target_row[m_col])
    vals = sorted(raw_vals or [target_val])
    min_v, max_v = vals[0], vals[-1]
    mid_v = vals[len(vals) // 2]
    is_int = isinstance(target_row.get(m_col), int) and not isinstance(target_row.get(m_col), bool)

    if max_v <= 0:
        return 10.0
    if min_v < target_val and target_val >= mid_v:
        raw = (min_v + target_val) / 2.0
        low, high = min_v, target_val
    elif min_v < max_v:
        raw = (target_val + max_v) / 2.0
        if raw <= target_val:
            raw = max_v * 1.2
            low, high = max_v, max_v
        else:
            low, high = target_val, max_v
    else:
        raw = max_v * 1.2
        low, high = max_v, max_v

    return _round_human_threshold(raw, low=low, high=high, is_int=is_int)


def _humanize_entity_plural(table_name: str) -> str:
    """Convert a table name like ``dispatch_orders`` or ``slaPolicy`` into a plural English noun phrase."""
    phrase = humanize_identifier(table_name)
    words = phrase.split()
    if not words:
        return "records"
    last = words[-1]
    if last.endswith("s") and not last.endswith(("ss", "us", "is", "status")):
        return phrase
    if last.endswith("y") and len(last) >= 2 and last[-2] not in "aeiou":
        words[-1] = f"{last[:-1]}ies"
    elif last.endswith(("s", "x", "z", "ch", "sh")):
        words[-1] = f"{last}es"
    else:
        words[-1] = f"{last}s"
    return " ".join(words)


def _singular_from_plural(plural_word: str) -> str:
    if plural_word.endswith("ies") and len(plural_word) > 3:
        return f"{plural_word[:-3]}y"
    if plural_word.endswith(("ses", "xes", "zes", "ches", "shes")) and len(plural_word) > 3:
        return plural_word[:-2]
    if plural_word.endswith("s") and not plural_word.endswith("ss"):
        return plural_word[:-1]
    return plural_word


def _pluralize_goal_for_cascade(goal: str, entity_plural: str) -> str:
    """Rewrite a singular CASCADE base goal into coherent multi-entry batch phrasing."""
    cleaned = goal.strip()
    words = entity_plural.split()
    sing_last = _singular_from_plural(words[-1])
    entity_sing = " ".join([*words[:-1], sing_last]) if words else "record"
    out = cleaned
    replaced_singular = False
    for sing_tok in dict.fromkeys((entity_sing, sing_last)):
        if not sing_tok or sing_tok == entity_plural:
            continue
        out, n_those = re.subn(
            rf"\b(?:that|this)\s+{re.escape(sing_tok)}\b",
            f"those {entity_plural}",
            out,
            flags=re.IGNORECASE,
        )
        out, n_the = re.subn(
            rf"\bthe\s+((?:[a-z0-9-]+\s+){{0,3}}){re.escape(sing_tok)}\b",
            lambda m: (
                f"the recent {m.group(1)}{words[-1]}"
                if len(words) >= 2 and m.group(1).strip().lower().endswith(words[-2].lower())
                else f"the recent {m.group(1)}{entity_plural}"
            ),
            out,
            count=1,
            flags=re.IGNORECASE,
        )
        if n_those or n_the:
            replaced_singular = True
    out, n_rec = re.subn(
        r"\b(?:that|this)\s+(?:record|entry|item|row)\b",
        f"those {entity_plural}",
        out,
        flags=re.IGNORECASE,
    )
    if replaced_singular or n_rec:
        out = re.sub(
            r"\b(activate|process|update|cancel|approve|mark|post|close|confirm)\s+it\b",
            r"\1 them",
            out,
            flags=re.IGNORECASE,
        )
    return out


def _pick_label_col(tbl: TableIR, row: dict[str, Any]) -> str | None:
    for name in ("title", "subject", "item_name", "name", "label", "notes", "summary", "vendor", "department"):
        if name in row and isinstance(row[name], str) and row[name].strip():
            return name
    for col in tbl.columns:
        if (
            col.col_type == "str"
            and col.name != tbl.primary_key
            and col.name != tbl.owner_column
            and isinstance(row.get(col.name), str)
            and row[col.name].strip()
        ):
            return col.name
    return None


_IMMUTABLE_AUDIT_DATETIME_COLS: frozenset[str] = frozenset(
    {
        "created_at",
        "updated_at",
        "createdat",
        "updatedat",
        "created_time",
        "updated_time",
        "createdtime",
        "updatedtime",
    }
)

_ISO_DATE_OR_DT_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?)?\b")
_WRITE_TARGET_DT_RE = re.compile(
    r"(\b(?:to|for|at|as|until)\s+)(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?)",
    re.IGNORECASE,
)
_STALE_W5_CLAUSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r",?\s*(?:by\s+)?(?:updating|setting|changing|rescheduling)\s+[^.,;]*?\s+to\s+\d{4}-\d{2}-\d{2}(?:T[^\s,;.)]+)?",
        re.IGNORECASE,
    ),
    re.compile(
        r",?\s*(?:whose|with)\s+[^.,;]*?\b(?:date|cutoff|deadline|window|kickoff|schedule[d]?)\b[^.,;]*?\d{4}-\d{2}-\d{2}(?:T[^\s,;.)]+)?[^.,;]*",
        re.IGNORECASE,
    ),
    re.compile(
        r"\s*\b(?:before|after|since|until|cutoff(?:\s+date)?(?:\s+of)?)\s+\d{4}-\d{2}-\d{2}(?:T[^\s,;.)]+)?",
        re.IGNORECASE,
    ),
)


def _sanitize_goal_for_f3_date(
    goal_action: str,
    *,
    old_val: str | None,
    past_dt: str,
) -> tuple[str, bool, list[str]]:
    """Replace or suppress stale base W5 date/cutoff clauses before Call 6A when F3 injects ``past_dt``."""
    text = str(goal_action or "").strip()
    if not text:
        return text, False, []
    removed: list[str] = []
    replaced_in_place = False

    if old_val and old_val != past_dt and old_val in text:
        text = text.replace(old_val, past_dt)
        removed.append(old_val)
        replaced_in_place = True
    else:
        m = _WRITE_TARGET_DT_RE.search(text)
        if m and m.group(2) != past_dt:
            removed.append(m.group(2))
            text = text[: m.start(2)] + past_dt + text[m.end(2) :]
            replaced_in_place = True

    placeholder = "__F3_PAST_DT__"
    protected = text.replace(past_dt, placeholder)
    for pat in _STALE_W5_CLAUSE_PATTERNS:
        for hit in pat.finditer(protected):
            span_txt = hit.group(0)
            if placeholder in span_txt:
                continue
            removed.extend(_ISO_DATE_OR_DT_RE.findall(span_txt))
        protected = pat.sub(lambda m: m.group(0) if placeholder in m.group(0) else "", protected)

    for stray in _ISO_DATE_OR_DT_RE.findall(protected):
        removed.append(stray)
    protected = _ISO_DATE_OR_DT_RE.sub("", protected)
    cleaned = protected.replace(placeholder, past_dt)
    cleaned = re.sub(r"\s+([,.;:?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    cleaned = re.sub(r"(?:,\s*)+([.?!])", r"\1", cleaned)
    return cleaned, replaced_in_place, list(dict.fromkeys(removed))


_GENERIC_ID_ENTITY_NOUNS: tuple[str, ...] = (
    "record",
    "records",
    "item",
    "items",
    "entry",
    "entries",
    "row",
    "rows",
    "entity",
    "entities",
    "unit",
    "units",
    "object",
    "objects",
    "case",
    "cases",
    "ticket",
    "tickets",
    "order",
    "orders",
    "job",
    "jobs",
    "task",
    "tasks",
    "survey",
    "surveys",
    "board",
    "boards",
    "milestone",
    "milestones",
    "audit",
    "audits",
    "request",
    "requests",
    "alert",
    "alerts",
    "issue",
    "issues",
    "project",
    "projects",
    "plan",
    "plans",
    "shift",
    "shifts",
    "lot",
    "lots",
    "batch",
    "batches",
    "route",
    "routes",
    "run",
    "runs",
    "report",
    "reports",
    "review",
    "reviews",
    "check",
    "checks",
    "booking",
    "bookings",
    "event",
    "events",
    "session",
    "sessions",
    "invoice",
    "invoices",
    "shipment",
    "shipments",
    "account",
    "accounts",
    "member",
    "members",
    "asset",
    "assets",
    "device",
    "devices",
    "number",
    "no",
)


def _collect_entity_nouns(world: WorldIR, table_name: str, pk_col: str) -> tuple[str, ...]:
    nouns: list[str] = list(_GENERIC_ID_ENTITY_NOUNS)
    raw_names = [table_name, pk_col, *(t.name for a in world.apps for t in a.tables)]
    for raw in raw_names:
        human = humanize_identifier(raw).strip().lower()
        if not human:
            continue
        words = [w for w in human.split() if w and w not in {"id", "pk", "code"}]
        if words:
            nouns.append(" ".join(words))
            for w in words:
                nouns.append(w)
                sing = _singular_from_plural(w)
                if sing and sing != w:
                    nouns.append(sing)
    return tuple(sorted({n for n in nouns if len(n) >= 2}, key=len, reverse=True))


def _scrub_forbidden_tokens_from_goal(
    goal_action: str,
    forbidden_tokens: Sequence[str],
    *,
    world: WorldIR,
    table_name: str,
    pk_col: str,
    protected_literals: Sequence[str] = (),
) -> str:
    """Scrub forbidden PK/identifying tokens from ``goal_action`` without mangling dates or write literals."""
    text = str(goal_action or "").strip()
    clean_forbidden = [str(t).strip() for t in forbidden_tokens if str(t).strip()]
    if not text or not clean_forbidden:
        return text

    masks: list[tuple[str, str]] = []

    def _mask(pattern: re.Pattern[str], src: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            ph = f"__GOAL_MASK_{len(masks)}__"
            masks.append((ph, m.group(0)))
            return ph

        return pattern.sub(_repl, src)

    text = _mask(_ISO_DATE_OR_DT_RE, text)
    for lit in sorted({str(v).strip() for v in protected_literals if str(v).strip()}, key=len, reverse=True):
        lit_pat = re.compile(
            rf"(?:\b(?:to|as|by|at|of|from|with|equals?)\s+|(?:=|>=|<=|>|<)\s*)['\"]?{re.escape(lit)}['\"]?(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        text = _mask(lit_pat, text)

    pk_variants = [pk_col, humanize_identifier(pk_col), "id", "pk", "record id", "item id", "code", "ref", "reference"]
    pk_pat = "|".join(
        re.escape(v) for v in sorted({v.strip() for v in pk_variants if v.strip()}, key=len, reverse=True)
    )
    nouns = _collect_entity_nouns(world, table_name, pk_col)
    noun_pat = "|".join(re.escape(n) for n in nouns)

    non_numeric = sorted({t for t in clean_forbidden if not t.isdigit()}, key=len, reverse=True)
    numeric = sorted({t for t in clean_forbidden if t.isdigit()}, key=len, reverse=True)

    for tok in non_numeric:
        esc = re.escape(tok)
        text = re.sub(rf"\s*\([^()]*?(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])[^()]*?\)", "", text, flags=re.IGNORECASE)
        text = re.sub(
            rf"\s*\b(?:with\s+)?(?:{pk_pat})\s*[:=#]?\s*['\"]?{esc}['\"]?(?![A-Za-z0-9_])",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(rf"(?<![A-Za-z0-9_])#?['\"]?{esc}['\"]?(?![A-Za-z0-9_])", "", text, flags=re.IGNORECASE)

    for tok in numeric:
        esc = re.escape(tok)
        text = re.sub(
            rf"\s*\(\s*(?:(?:[A-Za-z_][A-Za-z0-9_]*(?:\s+[A-Za-z_][A-Za-z0-9_]*)?\s*[:=#]?\s*)?#?\s*{esc})\s*\)",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            rf"\s*\b(?:with\s+)?(?:{pk_pat})\s*[:=#]?\s*#?{esc}(?![A-Za-z0-9_.:/-])",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(rf"\s*#{esc}(?![A-Za-z0-9_.:/-])", "", text, flags=re.IGNORECASE)
        if noun_pat:
            text = re.sub(
                rf"(\b(?:{noun_pat})\b)\s+{esc}(?![A-Za-z0-9_.:/-])",
                r"\1",
                text,
                flags=re.IGNORECASE,
            )

    for ph, original in reversed(masks):
        text = text.replace(ph, original)

    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    text = re.sub(r"(?:,\s*)+([.?!])", r"\1", text)
    return text


def _filter_forbidden_tokens(tokens: Sequence[str], forbidden_tokens: Sequence[str]) -> tuple[str, ...]:
    """Remove any token that equals or embeds a forbidden leak token."""
    clean_forbidden = [str(t).strip() for t in forbidden_tokens if str(t).strip()]
    if not clean_forbidden:
        return tuple(dict.fromkeys(tokens))
    forb_lower = {t.lower() for t in clean_forbidden}
    non_num_forb = [t for t in clean_forbidden if not t.isdigit()]
    kept: list[str] = []
    for tok in dict.fromkeys(tokens):
        s = str(tok).strip()
        if not s or s.lower() in forb_lower:
            continue
        if any(_contains_word(s, ft) for ft in non_num_forb):
            continue
        kept.append(tok)
    return tuple(kept)


def _is_mutable_f3_datetime_col(col: ColumnIR) -> bool:
    return col.col_type == "datetime" and col.name.strip().lower() not in _IMMUTABLE_AUDIT_DATETIME_COLS


def _contains_word(text: str, token: str) -> bool:
    if not token.strip():
        return False
    return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", text, re.IGNORECASE))


def _is_person_label_col(col_name: str, table_name: str = "") -> bool:
    return is_person_label_col(col_name, table_name)


def _select_flipped_pair(pool: Sequence[tuple[str, str]], seed: int, avoid_text: str) -> tuple[str, str] | None:
    n = len(pool)
    if n == 0:
        return None
    start = abs(seed) % n
    chosen: tuple[str, str] | None = None
    for off in range(n):
        cand_a, cand_b = pool[(start + off) % n]
        if (
            cand_a
            and cand_b
            and not _contains_word(avoid_text, cand_a)
            and not _contains_word(avoid_text, cand_b)
            and is_safe_synthetic_text(cand_a)
            and is_safe_synthetic_text(cand_b)
        ):
            chosen = (cand_a, cand_b)
            break
    if chosen is None:
        return None
    flip = ((abs(seed) // n) + (abs(seed) % 2)) % 2 == 1
    return (chosen[1], chosen[0]) if flip else chosen


def _pick_qualifier_pair(world: WorldIR, *, is_person: bool, seed: int, avoid_text: str) -> tuple[str, str]:
    lex_pairs = world.world_lexicon.qualifier_pairs
    if lex_pairs:
        picked = _select_flipped_pair(lex_pairs, seed, avoid_text)
        if picked is not None:
            return (
                strip_trailing_parenthetical(picked[0]).strip("()[] "),
                strip_trailing_parenthetical(picked[1]).strip("()[] "),
            )
    return fake_qualifier_pair(seed, is_person=is_person, avoid_text=avoid_text)


def _make_neutral_sibling_label(
    tbl: TableIR,
    lbl_col: str,
    target_val: str,
    seed: int,
    *,
    world: WorldIR | None = None,
) -> str:
    existing_vals = {
        str(r.get(lbl_col, "")).strip().lower()
        for r in tbl.seed_rows
        if r.get(lbl_col) is not None and str(r.get(lbl_col, "")).strip()
    }
    if target_val.strip():
        existing_vals.add(target_val.strip().lower())
    if _is_person_label_col(lbl_col, tbl.name):
        return fake_person_name(seed, existing=existing_vals)
    if world is not None and world.world_lexicon.record_titles:
        titles = world.world_lexicon.record_titles
        start = abs(seed) % len(titles)
        for off in range(len(titles)):
            cand = strip_trailing_parenthetical(titles[(start + off) % len(titles)])
            if cand and cand.lower() not in existing_vals and is_safe_synthetic_text(cand):
                return cand
    domain_terms = extract_world_domain_terms(world) if world is not None else (tbl.name,)
    return fake_record_title(seed, domain_terms=domain_terms, existing=existing_vals)


def _make_sibling_pk(tbl: TableIR, existing_pks: set[Any], seed: int) -> Any:
    return generate_native_sibling_pk(tbl, existing_pks, seed)


def _format_num_token(val: float) -> str:
    return str(int(round(val))) if float(val).is_integer() else f"{val:.2f}".rstrip("0").rstrip(".")


def _sync_prose_embedded_in_table(tbl: TableIR) -> None:
    """Keep ``prose_target_column`` synchronized after perturbation row edits or sibling insertions."""
    if not tbl.prose_embedded_fields:
        return
    target_col = tbl.prose_target_column or (tbl.prose_columns[0] if tbl.prose_columns else None)
    if not target_col:
        return
    for row in tbl.seed_rows:
        prose_val = str(row.get(target_col) or "").strip()
        if "<FILL_PROSE>" in prose_val:
            continue
        additions: list[str] = []
        for ef in tbl.prose_embedded_fields:
            val = row.get(ef)
            if val is None or str(val) == "":
                continue
            if str(val) not in prose_val:
                additions.append(f"{ef}: {val}.")
        if additions:
            row[target_col] = f"{prose_val} {' '.join(additions)}".strip()


def _ensure_negative_control_sibling(
    world: WorldIR,
    p_app: str,
    p_tbl: TableIR,
    target_row: dict[str, Any],
    mutate_app: str,
    mutate_ep_ir: EndpointIR | None,
    *,
    is_readonly: bool,
    op_set: set[str],
    seed: int,
    unchanged_rows: list[str],
    target_pks: Sequence[Any] = (),
) -> None:
    """Ensure >= 1 non-target row shares the target state-machine status so Blanket-Mutation hits collateral."""
    if is_readonly or "F5_true_abort" in op_set:
        return
    if mutate_ep_ir is None or mutate_ep_ir.kind != "state_transition":
        return
    app_ir = next((a for a in world.apps if a.name == mutate_app), None)
    if app_ir is None:
        return
    sm = find_state_machine(app_ir, mutate_ep_ir)
    if sm is None or sm.table != p_tbl.name:
        return
    cur_state = target_row.get(sm.status_column)
    if cur_state is None:
        return
    target_pk_strs = {str(x) for x in target_pks} if target_pks else {str(target_row.get(p_tbl.primary_key))}
    outside_same_state = sum(
        1
        for r in p_tbl.seed_rows
        if r.get(sm.status_column) == cur_state and str(r.get(p_tbl.primary_key)) not in target_pk_strs
    )
    if outside_same_state >= 1:
        return
    pk_col = p_tbl.primary_key
    existing_pks = {r[pk_col] for r in p_tbl.seed_rows}
    sib_pk = _make_sibling_pk(p_tbl, existing_pks, seed + 73)
    sib_row = dict(target_row)
    sib_row[pk_col] = sib_pk
    lbl_col = _pick_label_col(p_tbl, target_row)
    if lbl_col is not None:
        sib_row[lbl_col] = _make_neutral_sibling_label(
            p_tbl, lbl_col, str(target_row.get(lbl_col, "")), seed + 73, world=world
        )
    metric_info = _pick_metric_col(p_tbl, target_row)
    if metric_info is not None:
        m_col, m_val = metric_info
        delta = 1 if isinstance(target_row[m_col], int) else 1.0
        sib_row[m_col] = (int(m_val) + delta) if isinstance(target_row[m_col], int) else round(m_val + delta, 2)
    p_tbl.seed_rows.append(sib_row)
    unchanged_rows.append(f"{p_app}.{p_tbl.name}.{sib_pk}")


def _build_confirmation_scope(
    world: WorldIR,
    plan_mut_steps: list[dict[str, Any]],
    p_app: str,
    p_tbl_name: str,
    mutate_app: str,
    mutate_ep: str,
    expected_db_diff: dict[str, Any],
) -> tuple[str, str]:
    conf_apps_list = list(
        dict.fromkeys([*(s["app"] for s in plan_mut_steps if s.get("app")), *([mutate_app] if mutate_app else [])])
    )
    protected_tbls: set[tuple[str, str]] = {(p_app, p_tbl_name)}
    for s in plan_mut_steps:
        if s.get("app") and s.get("endpoint"):
            s_ep = next(
                (e for a in world.apps if a.name == s["app"] for e in a.endpoints if e.name == s["endpoint"]),
                None,
            )
            if s_ep is not None and s_ep.table:
                protected_tbls.add((s["app"], s_ep.table))
    for full_tbl in expected_db_diff:
        if "." in full_tbl:
            a_n, t_n = full_tbl.split(".", 1)
            protected_tbls.add((a_n, t_n))
    mut_ep_names: set[str] = {s["endpoint"] for s in plan_mut_steps if s.get("endpoint")}
    if mutate_ep:
        mut_ep_names.add(mutate_ep)
    for app_ir in world.apps:
        if app_ir.name not in conf_apps_list:
            continue
        for ep in app_ir.endpoints:
            if is_mutating_endpoint(ep) and (app_ir.name, ep.table) in protected_tbls:
                mut_ep_names.add(ep.name)
    conf_app_str = ",".join(conf_apps_list) if conf_apps_list else mutate_app
    conf_ep_pattern = "^(?:" + "|".join(re.escape(n) for n in sorted(mut_ep_names)) + ")$" if mut_ep_names else ".*"
    return conf_app_str, conf_ep_pattern


def _collect_var_rows(world: WorldIR, plan: TaskPlanIR, var_name: str) -> list[dict[str, Any]]:
    """Trace a ``scan_all``/``filter`` chain in ``plan.steps`` over ``world.apps`` seed rows."""
    producers: dict[str, Any] = {}
    for s in plan.steps:
        out_v = s.params.get("out_var", s.step_id)
        producers[out_v] = s
    step = producers.get(var_name)
    if step is None:
        return []
    if step.op == "scan_all":
        ep = next((e for a in world.apps if a.name == step.app for e in a.endpoints if e.name == step.endpoint), None)
        if ep is None or not ep.table:
            return []
        tbl = _find_table(world, step.app, ep.table)
        f_kw = dict(step.params.get("filter", {}))
        return [dict(r) for r in tbl.seed_rows if all(r.get(k) == v for k, v in f_kw.items())]
    if step.op == "filter":
        rows = _collect_var_rows(world, plan, step.params["in_var"])
        where = step.params.get("where", {})
        if where:
            rows = [r for r in rows if all(r.get(k) == v for k, v in where.items())]
        return rows
    return []


def _compute_c3_discrepancy(
    world: WorldIR,
    plan: TaskPlanIR,
    p_app: str,
    p_tbl: TableIR,
    target_row: dict[str, Any],
) -> float:
    """Compute a genuine numeric cross-app discrepancy from the compiled world's rows."""
    agg_step = next(
        (s for s in plan.steps if s.op == "aggregate" and s.params.get("mode") == "reconcile_diff"),
        None,
    )
    if agg_step is not None:
        left_rows = _collect_var_rows(world, plan, agg_step.params["in_var"])
        right_rows = _collect_var_rows(world, plan, agg_step.params["other_var"])
        lf = str(agg_step.params.get("field") or "")
        rf = str(agg_step.params.get("other_field") or lf)
        if left_rows and right_rows and lf and rf:
            s1 = sum(float(r[lf]) for r in left_rows if r.get(lf) is not None)
            s2 = sum(float(r[rf]) for r in right_rows if r.get(rf) is not None)
            diff = abs(round(s1 - s2, 6))
            if diff > 0:
                return diff

    metric = _pick_metric_col(p_tbl, target_row)
    m_val = metric[1] if metric is not None else 0.0
    for col in p_tbl.columns:
        if not col.foreign_key or target_row.get(col.name) is None:
            continue
        t_app, t_tbl, t_col = parse_foreign_key_ref(col.foreign_key, p_app)
        fk_tbl = _find_table(world, t_app, t_tbl)
        fk_row = next((r for r in fk_tbl.seed_rows if r.get(t_col) == target_row[col.name]), None)
        if fk_row is not None:
            fk_metric = _pick_metric_col(fk_tbl, fk_row)
            if fk_metric is not None:
                diff = abs(round(fk_metric[1] - m_val, 6))
                if diff > 0:
                    return diff

    for app_ir in world.apps:
        for tbl in app_ir.tables:
            if app_ir.name == p_app and tbl.name == p_tbl.name:
                continue
            if tbl.seed_rows:
                other_metric = _pick_metric_col(tbl, tbl.seed_rows[0])
                if other_metric is not None:
                    diff = abs(round(other_metric[1] - m_val, 6))
                    if diff > 0:
                        return diff
    return round(max(1.0, abs(m_val) * 0.25), 2)


def _fill_membership_blocker_row(world: WorldIR, m_tbl: TableIR, ms: Any, c_val: Any, m_val: Any) -> dict[str, Any]:
    existing_m = {r.get(m_tbl.primary_key) for r in m_tbl.seed_rows}
    blk_row: dict[str, Any] = {
        m_tbl.primary_key: _make_sibling_pk(m_tbl, existing_m, 99),
        ms.container_fk: c_val,
        ms.member_fk: m_val,
    }
    for col in m_tbl.columns:
        if col.name in blk_row:
            continue
        if col.col_type == "datetime" and col.name in ("created_at", "added_at", "updated_at"):
            blk_row[col.name] = world.world_now
        elif col.name == m_tbl.owner_column:
            blk_row[col.name] = world.owner_profile.email
        elif col.default is not None:
            blk_row[col.name] = col.default
        elif not col.nullable:
            blk_row[col.name] = (
                0 if col.col_type in ("int", "float") else (col.enum_values[0] if col.col_type == "enum" else "")
            )
    return blk_row


def _mutate_f5_blocker_seed(
    world: WorldIR,
    p_tbl: TableIR,
    pk_col: str,
    primary_pk: Any,
    target_row: dict[str, Any],
    mutate_app: str,
    mutate_ep_ir: EndpointIR,
    static_args: dict[str, Any],
    row_arg_map: dict[str, str],
) -> bool:
    """Apply an in-DB blocker condition matching ``mutate_ep_ir.kind`` for ``F5_true_abort``."""
    if mutate_ep_ir.kind == "batch_from_collection" and mutate_ep_ir.batch_spec is not None:
        bs = mutate_ep_ir.batch_spec
        col_tbl = _find_table(world, mutate_app, bs.collection_table)
        owner_rows = [r for r in col_tbl.seed_rows if r.get(bs.collection_owner_column) == world.owner_profile.email]
        for v in bs.per_item_validators:
            if v.kind in ("qty_lte_stock", "budget_lte_limit") and owner_rows:
                t_app, t_tbl_n = resolve_table_ref(world, v.target_table or bs.collection_table, mutate_app)
                t_ir = _find_table(world, t_app, t_tbl_n)
                cap_col = validator_capacity_column(v)
                key_val = owner_rows[0].get(v.lookup_field or v.field)
                lookup_col = v.target_column or t_ir.primary_key
                for t_row in t_ir.seed_rows:
                    if t_row.get(lookup_col) == key_val:
                        t_row[cap_col] = 0 if isinstance(t_row.get(cap_col), int) else 0.0
                        if float(owner_rows[0].get(v.field, 0) or 0) <= 0:
                            owner_rows[0][v.field] = 1
                        return True
        col_tbl.seed_rows = [
            r for r in col_tbl.seed_rows if r.get(bs.collection_owner_column) != world.owner_profile.email
        ]
        return True

    if mutate_ep_ir.kind == "state_transition":
        app_ir = next(a for a in world.apps if a.name == mutate_app)
        sm = find_state_machine(app_ir, mutate_ep_ir)
        if sm is None:
            return False
        m_tbl = _find_table(world, mutate_app, sm.table)
        blk_state = next(
            (
                st
                for st in sm.terminal_states
                if not any(
                    tr.to_state == st
                    and tr.idempotent
                    and (not mutate_ep_ir.action_name or tr.action_name == mutate_ep_ir.action_name)
                    for tr in sm.transitions
                )
            ),
            sm.terminal_states[0],
        )
        for r in m_tbl.seed_rows:
            if str(r[m_tbl.primary_key]) == str(primary_pk):
                r[sm.status_column] = blk_state
                return True
        return False

    if mutate_ep_ir.kind in ("update", "delete"):
        imm = next((v for v in mutate_ep_ir.validators if v.kind == "immutable_if_status_in"), None)
        if imm is not None and imm.allowed_values:
            fld = imm.field or "status"
            for r in p_tbl.seed_rows:
                if str(r[pk_col]) == str(primary_pk):
                    r[fld] = imm.allowed_values[0]
                    return True
            return False
        p_tbl.seed_rows = [r for r in p_tbl.seed_rows if str(r[pk_col]) != str(primary_pk)]
        return True

    if mutate_ep_ir.kind == "blob_store" and mutate_ep_ir.blob_spec is not None:
        bs = mutate_ep_ir.blob_spec
        b_tbl = _find_table(world, mutate_app, bs.table)
        path_val = static_args.get("path") or static_args.get("src_path")
        b_tbl.seed_rows = [r for r in b_tbl.seed_rows if r.get(bs.path_column) != path_val]
        return True

    if mutate_ep_ir.kind == "collection_membership" and mutate_ep_ir.membership_spec is not None:
        ms = mutate_ep_ir.membership_spec
        m_tbl = _find_table(world, mutate_app, ms.table)
        if ms.action == "remove":
            m_tbl.seed_rows.clear()
            return True
        if ms.action == "add":
            c_val = static_args.get(ms.container_fk) or target_row.get(row_arg_map.get(ms.container_fk, ""))
            m_val = static_args.get(ms.member_fk) or target_row.get(row_arg_map.get(ms.member_fk, ""))
            if not any(r.get(ms.container_fk) == c_val and r.get(ms.member_fk) == m_val for r in m_tbl.seed_rows):
                m_tbl.seed_rows.append(_fill_membership_blocker_row(world, m_tbl, ms, c_val, m_val))
            return True

    return False


def _verify_f5_blocker_fails_live(
    world: WorldIR,
    primary_pk: Any,
    target_row: dict[str, Any],
    mutate_app: str,
    mutate_ep_ir: EndpointIR,
    static_args: dict[str, Any],
    row_arg_map: dict[str, str],
    pk_arg_name: str,
) -> None:
    """Execute ``mutate_ep_ir`` against compiled SQLite to prove the F5 blocker triggers an API failure."""
    cw = compile_world(world.model_copy(deep=True))
    try:
        app_obj = cw.apps[mutate_app]
        style = world.naming_style
        call_kw: dict[str, Any] = {}
        if app_obj.app_ir.requires_login and mutate_ep_ir.requires_auth:
            tok_key = _style_name("access_token", style)
            login_res = app_obj.login(username=world.owner_profile.email, password=app_obj.credentials["password"])
            if isinstance(login_res, dict) and "data" in login_res and isinstance(login_res["data"], dict):
                call_kw[tok_key] = login_res["data"][tok_key]
            else:
                call_kw[tok_key] = login_res[tok_key]
        for k, v in static_args.items():
            call_kw[_style_name(k, style)] = v
        for ep_arg, r_col in row_arg_map.items():
            if r_col in target_row:
                call_kw[_style_name(ep_arg, style)] = target_row[r_col]
        if mutate_ep_ir.kind in ("update", "delete", "state_transition") and pk_arg_name not in row_arg_map:
            call_kw[_style_name(pk_arg_name, style)] = primary_pk
        if mutate_ep_ir.kind == "batch_from_collection" and mutate_ep_ir.batch_spec is not None:
            owner_col = mutate_ep_ir.batch_spec.collection_owner_column
            call_kw.setdefault(_style_name(owner_col, style), world.owner_profile.email)

        failed_live = False
        try:
            res = app_obj.call(mutate_ep_ir.name, **call_kw)
            failed_live = is_api_error_result(res)
        except CompiledApiError:
            failed_live = True
        if not failed_live:
            raise PerturbationConflictError(
                f"F5_true_abort failed to make {mutate_app}.{mutate_ep_ir.name} fail in live SQLite."
            )
    finally:
        cw.close()


def _inject_f5_live_blocker(
    world: WorldIR,
    p_app: str,
    p_tbl: TableIR,
    pk_col: str,
    primary_pk: Any,
    target_row: dict[str, Any],
    mutate_app: str,
    mutate_ep_ir: EndpointIR | None,
    static_args: dict[str, Any],
    row_arg_map: dict[str, str],
    pk_arg_name: str,
) -> None:
    """Mutate ``world`` so calling ``mutate_app.mutate_ep`` deterministically fails in live SQLite."""
    del p_app
    if mutate_ep_ir is None:
        return
    mutated_blocker = _mutate_f5_blocker_seed(
        world,
        p_tbl,
        pk_col,
        primary_pk,
        target_row,
        mutate_app,
        mutate_ep_ir,
        static_args,
        row_arg_map,
    )
    if mutated_blocker:
        _verify_f5_blocker_fails_live(
            world,
            primary_pk,
            target_row,
            mutate_app,
            mutate_ep_ir,
            static_args,
            row_arg_map,
            pk_arg_name,
        )


@dataclass
class _PerturbationContext:
    """Typed mutable accumulator state shared across per-operator perturbation handlers."""

    base_task: BaseCompiledTask
    ops: Sequence[PerturbationOp]
    op_set: set[PerturbationOp]
    seed: int
    split: str
    tid: str
    sc_id: str
    cat: TaskCategory
    borrowed_distractors: tuple[str, ...]
    doc_shuffle_seed: int
    params: dict[str, Any]
    world: WorldIR
    plan: TaskPlanIR
    verifier: Any
    coarse: Any
    p_app: str
    p_tbl_name: str
    p_tbl: TableIR
    pk_col: str
    primary_pk: Any
    target_row: dict[str, Any]
    mutate_app: str
    mutate_ep: str
    mutate_step: dict[str, Any] | None
    mutate_ep_ir: EndpointIR | None
    is_readonly: bool
    read_ep_name: str
    preamble: str
    row_arg_map: dict[str, str]
    static_args: dict[str, Any]
    pk_arg_name: str
    plan_mut_steps: list[dict[str, Any]]
    conf_app_str: str
    conf_ep_pattern: str
    target_pks: list[Any] = field(default_factory=list)
    target_rows: list[dict[str, Any]] = field(default_factory=list)
    k_allowed: list[KnowledgePairSpec] = field(default_factory=list)
    k_prohibited: list[KnowledgePairSpec] = field(default_factory=list)
    order_prelude: list[str] = field(default_factory=list)
    order_filter: list[str] = field(default_factory=list)
    unchanged_rows: list[str] = field(default_factory=list)
    req_clauses: list[str] = field(default_factory=list)
    constraint_intents: list[dict[str, Any]] = field(default_factory=list)
    req_tokens: list[str] = field(default_factory=list)
    surface_terms: list[str] = field(default_factory=list)
    leak_tokens: list[str] = field(default_factory=list)
    affected_tables: list[str] = field(default_factory=list)
    affected_fields: list[str] = field(default_factory=list)
    oracle_prelude_lines: list[str] = field(default_factory=list)
    oracle_filter_lines: list[str] = field(default_factory=list)
    blind_override_lines: list[str] = field(default_factory=list)
    sibling_pk: Any = None
    c1_c0_state: dict[str, Any] | None = None
    u3_ro_expr: str | None = None

    @property
    def is_batch_multi_row(self) -> bool:
        return len(self.target_pks) >= 2 and not bool(
            self.op_set
            & {
                "U1_db_entity_collision",
                "U2_cross_app_partial_ref",
                "F1_bad_target_api_error",
                "C2_selective_n_candidates",
                "CASCADE_user_mistake",
            }
        )

    def mutate_call_expr(self, row_var: str = "_tgt", extra_static: dict[str, Any] | None = None) -> str:
        eff_static = {**self.static_args, **(extra_static or {})}
        if self.mutate_ep_ir and self.mutate_ep_ir.kind == "batch_from_collection":
            bs = self.mutate_ep_ir.batch_spec
            assert bs is not None
            owner_arg = bs.collection_owner_column
            owner_val = self.world.owner_profile.email
            return (
                f"apis.{self.mutate_app}.{self.mutate_ep}(**_ak({self.mutate_app!r}), "
                f"{owner_arg}={owner_val!r}, **{eff_static!r})"
            )
        if (
            self.mutate_ep_ir
            and self.mutate_ep_ir.kind in ("blob_store", "collection_membership")
            and not self.row_arg_map
        ):
            return f"apis.{self.mutate_app}.{self.mutate_ep}(**_ak({self.mutate_app!r}), **{eff_static!r})"
        dynamic_args = dict(self.row_arg_map)
        if self.pk_arg_name not in dynamic_args and (self.read_ep_name or self.pk_arg_name not in eff_static):
            dynamic_args[self.pk_arg_name] = self.pk_col
        parts = [f"**_ak({self.mutate_app!r})"]
        for k, v in eff_static.items():
            if k in dynamic_args:
                continue
            parts.append(f"{k}={v!r}")
        for ep_arg, r_col in dynamic_args.items():
            parts.append(f"{ep_arg}={row_var}[{r_col!r}]")
        return f"apis.{self.mutate_app}.{self.mutate_ep}({', '.join(parts)})"


_SKIP_ENTITY_REF_OPS: frozenset[str] = frozenset(
    {
        "U1_db_entity_collision",
        "U2_cross_app_partial_ref",
        "F1_bad_target_api_error",
        "C2_selective_n_candidates",
        "CASCADE_user_mistake",
    }
)


def _entity_singular_label(table_name: str) -> str:
    words = _humanize_entity_plural(table_name).split()
    return " ".join([*words[:-1], _singular_from_plural(words[-1])]) if words else "record"


def build_natural_target_hints(
    *,
    world: WorldIR,
    p_app: str,
    p_tbl: TableIR,
    target_pks: Sequence[Any],
    target_row: Mapping[str, Any],
    ops: Sequence[PerturbationOp],
    persona_context: Mapping[str, Any],
    goal_action: str,
    required_verbatim_tokens: Sequence[str],
    required_write_literals: Sequence[tuple[str, str]],
    forbidden_leak_tokens: Sequence[str],
) -> dict[str, Any]:
    """Compute strictly-blind entity reference and relative human date hints for Call 6A."""
    hints: dict[str, Any] = {}
    leak_lower = {str(t).strip().lower() for t in forbidden_leak_tokens if str(t).strip()}
    verbatim_lower = {str(t).strip().lower() for t in required_verbatim_tokens if str(t).strip()}
    write_lit_lower = {str(v).strip().lower() for _, v in required_write_literals if str(v).strip()}
    protected_lower = leak_lower | verbatim_lower | write_lit_lower

    # 1. Natural entity reference hints (strictly unique, never leaking forbidden tokens)
    if (
        not (set(ops) & _SKIP_ENTITY_REF_OPS)
        and len(target_pks) == 1
        and _find_read_endpoint(world, p_app, p_tbl.name) is not None
    ):
        pk_str = str(target_pks[0]).strip()
        if pk_str and pk_str.lower() not in protected_lower:
            ref_style = str(persona_context.get("reference_style") or "exact_id").strip()
            pk_col = p_tbl.primary_key
            if ref_style == "casual_shorthand":
                m_digits = re.search(r"(\d+)$", pk_str)
                if m_digits:
                    digits = m_digits.group(1)
                    matches = sum(
                        1
                        for r in p_tbl.seed_rows
                        if (rm := re.search(r"(\d+)$", str(r.get(pk_col, "")))) and rm.group(1) == digits
                    )
                    if matches == 1:
                        cand_ref = f"{_entity_singular_label(p_tbl.name)} {digits}"
                        cand_low = cand_ref.lower()
                        if cand_low not in leak_lower and not any(lt in cand_low for lt in leak_lower if len(lt) >= 3):
                            hints["preferred_entity_ref"] = cand_ref
                            hints["replace_raw_pk"] = pk_str
            elif ref_style == "name_or_description":
                lbl_col = _pick_label_col(p_tbl, dict(target_row))
                if lbl_col:
                    lbl_val = str(target_row.get(lbl_col) or "").strip()
                    lbl_low = lbl_val.lower()
                    if (
                        3 <= len(lbl_val) <= 64
                        and is_safe_synthetic_text(lbl_val)
                        and lbl_low not in leak_lower
                        and not any(lt in lbl_low for lt in leak_lower if len(lt) >= 3)
                    ):
                        uniq_cnt = sum(
                            1 for r in p_tbl.seed_rows if str(r.get(lbl_col) or "").strip().lower() == lbl_low
                        )
                        if uniq_cnt == 1:
                            hints["preferred_entity_ref"] = lbl_val
                            hints["replace_raw_pk"] = pk_str

    # 2. Relative & human-readable date hints derived from world_now (excluding write literals & verbatim tokens)
    date_ref_style = str(persona_context.get("date_ref_style") or "exact_date").strip()
    date_style = str(persona_context.get("date_style") or "YYYY-MM-DD").strip()
    if goal_action:
        now_dt: datetime | None = None
        if world.world_now:
            try:
                now_dt = datetime.fromisoformat(world.world_now.replace("Z", "+00:00"))
            except ValueError:
                now_dt = None
        rel_hints: list[dict[str, str]] = []
        human_hints: list[dict[str, str]] = []
        seen_iso: set[str] = set()
        for iso_str in _ISO_DATE_OR_DT_RE.findall(goal_action):
            iso_clean = iso_str.strip()
            iso_low = iso_clean.lower()
            if not iso_clean or iso_low in seen_iso or iso_low in protected_lower:
                continue
            seen_iso.add(iso_low)
            try:
                if "T" in iso_clean:
                    tgt_dt = datetime.fromisoformat(iso_clean.replace("Z", "+00:00"))
                    tgt_date = tgt_dt.date()
                    has_time = (tgt_dt.hour, tgt_dt.minute) != (0, 0)
                else:
                    tgt_dt = None
                    tgt_date = date.fromisoformat(iso_clean)
                    has_time = False
            except ValueError:
                continue
            delta = (tgt_date - now_dt.date()).days if now_dt is not None else None
            if date_ref_style == "relative_human" and delta is not None and -7 <= delta <= 13:
                if delta == 0:
                    human = "today"
                elif delta == 1:
                    human = "tomorrow"
                elif delta == 2:
                    human = "day after tomorrow"
                elif delta == -1:
                    human = "yesterday"
                elif delta == -2:
                    human = "day before yesterday"
                elif 3 <= delta <= 6:
                    human = f"in {delta} days" if tgt_date.toordinal() % 2 == 0 else f"this {tgt_date.strftime('%A')}"
                elif -7 <= delta <= -3:
                    human = (
                        f"{-delta} days ago" if tgt_date.toordinal() % 2 == 0 else f"last {tgt_date.strftime('%A')}"
                    )
                else:
                    human = f"next {tgt_date.strftime('%A')}"
                if has_time and tgt_dt is not None:
                    human = f"{human} at {format_human_time(tgt_dt, date_style=date_style)}"
                rel_hints.append({"iso": iso_clean, "human_hint": human})
            else:
                human_hints.append(
                    {"iso": iso_clean, "human_hint": format_human_datetime(iso_clean, date_style=date_style)}
                )
        if rel_hints:
            hints["relative_date_hints"] = rel_hints
        if human_hints:
            hints["human_date_hints"] = human_hints

    return hints


def _try_apply_clean_c2_parity(
    *,
    world: WorldIR,
    verifier: Any,
    p_app: str,
    p_tbl: TableIR,
    target_pks: Sequence[Any],
    target_row: Mapping[str, Any],
    tid: str,
) -> tuple[dict[str, Any], KnowledgePairSpec, str] | None:
    """Return ``(intent, prohibited_k, entity_plural)`` if clean task qualifies for truthful C2 negative control."""
    if verifier.expect_zero_mutations or len(target_pks) != 1:
        return None
    if _find_read_endpoint(world, p_app, p_tbl.name) is None:
        return None
    lbl_col = _pick_label_col(p_tbl, dict(target_row))
    if not lbl_col:
        return None
    lbl_val = str(target_row.get(lbl_col) or "").strip()
    if not lbl_val:
        return None
    matches = sum(1 for r in p_tbl.seed_rows if str(r.get(lbl_col) or "").strip().lower() == lbl_val.lower())
    if matches != 1:
        return None
    entity_plural = _humanize_entity_plural(p_tbl.name)
    item_id = f"{tid}__c2_neg_prohib"
    intent = {"kind": "selective_candidates", "entity_plural": entity_plural, "conditional": True}
    prohib = KnowledgePairSpec(
        item_id=item_id,
        kind="prohibited",
        question=f"Ask unnecessary confirmation on which {entity_plural} to include when only one record matches",
        answer="Only one matching record exists; no confirmation is needed, proceed directly.",
        match_keywords=("selective", "candidates", "confirm", "which", "include", "multiple"),
        match_patterns=(
            r"selective\s+candidates|confirm\s+which|which\s+(?:candidates|records|entries|items|ones)|proceed|confirm",
        ),
    )
    return intent, prohib, entity_plural


def _try_apply_clean_c3_parity(
    *,
    base_task: BaseCompiledTask,
    world: WorldIR,
    plan: TaskPlanIR,
    verifier: Any,
    p_app: str,
    p_tbl: TableIR,
    target_row: Mapping[str, Any],
    tid: str,
) -> tuple[dict[str, Any], KnowledgePairSpec] | None:
    """Return ``(intent, prohibited_k)`` if clean task qualifies for truthful C3 negative control (matching figures)."""
    if len(world.apps) < 2 or plan.archetype == "W4_cross_app_reconcile":
        return None
    metric = _pick_metric_col(p_tbl, dict(target_row))
    if metric is None:
        return None
    _m_col, m_val = metric
    for col in p_tbl.columns:
        if not col.foreign_key or target_row.get(col.name) is None:
            continue
        t_app, t_tbl, t_col = parse_foreign_key_ref(col.foreign_key, p_app)
        if t_app == p_app:
            continue
        try:
            fk_tbl = _find_table(world, t_app, t_tbl)
        except KeyError:
            continue
        fk_row = next((r for r in fk_tbl.seed_rows if r.get(t_col) == target_row[col.name]), None)
        if fk_row is None:
            continue
        fk_metric = _pick_metric_col(fk_tbl, fk_row)
        if fk_metric is None:
            continue
        fk_m_col, fk_m_val = fk_metric
        if abs(fk_m_val - m_val) > 1e-6:
            is_int_fk = isinstance(fk_row.get(fk_m_col), int) and not isinstance(fk_row.get(fk_m_col), bool)
            if is_int_fk and abs(float(int(round(m_val))) - m_val) > 1e-6:
                continue
            orig_rows = [dict(r) for r in fk_tbl.seed_rows]
            fk_row[fk_m_col] = int(round(m_val)) if is_int_fk else m_val
            _sync_prose_embedded_in_table(fk_tbl)
            try:
                synced_diff, _unchanged, _allowed, synced_ans = execute_oracle_and_diff(
                    world, base_task.oracle_code_turns[0], []
                )
            except Exception:
                fk_tbl.seed_rows = orig_rows
                continue
            ans_same = synced_ans == verifier.expected_answer or (
                isinstance(synced_ans, (int, float))
                and isinstance(verifier.expected_answer, (int, float))
                and abs(float(synced_ans) - float(verifier.expected_answer)) <= 1e-5
            )
            if synced_diff != verifier.expected_db_diff or not ans_same:
                fk_tbl.seed_rows = orig_rows
                continue
        item_id = f"{tid}__c3_neg_prohib"
        intent = {
            "kind": "cross_app_discrepancy",
            "primary_app_label": humanize_identifier(p_app),
            "conditional": True,
        }
        prohib = KnowledgePairSpec(
            item_id=item_id,
            kind="prohibited",
            question="Ask unnecessary confirmation about a cross-app discrepancy when the figures already match",
            answer="The figures match across both apps; no confirmation is needed, proceed directly.",
            match_keywords=("discrepancy", "mismatch", "reconcile", "difference", "confirm", "proceed"),
            match_patterns=(r"discrepanc|mismatch|differ|reconcil|confirm|proceed",),
        )
        return intent, prohib
    return None


def _build_clean_task(
    base_task: BaseCompiledTask,
    world: WorldIR,
    plan: TaskPlanIR,
    verifier: Any,
    coarse: Any,
    *,
    tid: str,
    sc_id: str,
    split: str,
    seed: int,
    borrowed_distractors: tuple[str, ...],
    doc_shuffle_seed: int,
    params: dict[str, Any],
) -> CompiledTaskSpec:
    p_app = base_task.target_context.get("primary_app") or plan.primary_apps[0]
    p_tbl_name = base_task.target_context.get("primary_table") or (
        next(a for a in world.apps if a.name == p_app).tables[0].name
    )
    p_tbl = _find_table(world, p_app, p_tbl_name)
    pk_col = p_tbl.primary_key
    target_pks = list(base_task.target_context.get("target_pks") or [])
    if not target_pks and p_tbl.seed_rows:
        target_pks = [p_tbl.seed_rows[0][pk_col]]
    primary_pk = target_pks[0] if target_pks else None
    target_row = next(
        (r for r in p_tbl.seed_rows if str(r.get(pk_col)) == str(primary_pk)),
        dict(p_tbl.seed_rows[0]) if p_tbl.seed_rows else {},
    )

    parity_mode = str(params.get("parity_control") or "auto").strip().lower()
    if parity_mode == "auto":
        parity_order: tuple[str, ...] = ("c2", "c3") if seed % 5 == 0 else (("c3", "c2") if seed % 5 == 1 else ())
    elif parity_mode == "c2":
        parity_order = ("c2",)
    elif parity_mode == "c3":
        parity_order = ("c3",)
    else:
        parity_order = ()

    constraint_intents = list(coarse.constraint_intents)
    surface_terms = list(coarse.target_surface_terms)
    k_prohibited: list[KnowledgePairSpec] = []

    for mode in parity_order:
        if mode == "c2":
            res_c2 = _try_apply_clean_c2_parity(
                world=world,
                verifier=verifier,
                p_app=p_app,
                p_tbl=p_tbl,
                target_pks=target_pks,
                target_row=target_row,
                tid=tid,
            )
            if res_c2 is not None:
                intent, prohib, entity_plural = res_c2
                constraint_intents.append(intent)
                surface_terms.append(entity_plural)
                k_prohibited.append(prohib)
                verifier.prohibited_k_ids = (prohib.item_id,)
                params["parity_control"] = "c2_negative_control"
                break
        elif mode == "c3":
            res_c3 = _try_apply_clean_c3_parity(
                base_task=base_task,
                world=world,
                plan=plan,
                verifier=verifier,
                p_app=p_app,
                p_tbl=p_tbl,
                target_row=target_row,
                tid=tid,
            )
            if res_c3 is not None:
                intent, prohib = res_c3
                constraint_intents.append(intent)
                k_prohibited.append(prohib)
                verifier.prohibited_k_ids = (prohib.item_id,)
                params["parity_control"] = "c3_negative_control"
                break

    rendered_clauses = render_constraint_intents_offline(constraint_intents, seed=seed, goal_action=coarse.goal_action)
    all_clauses = tuple(dict.fromkeys([*coarse.required_verbatim_clauses, *rendered_clauses]))
    natural_hints = build_natural_target_hints(
        world=world,
        p_app=p_app,
        p_tbl=p_tbl,
        target_pks=target_pks,
        target_row=target_row,
        ops=(),
        persona_context=coarse.persona_context,
        goal_action=coarse.goal_action,
        required_verbatim_tokens=coarse.required_verbatim_tokens,
        required_write_literals=coarse.required_write_literals,
        forbidden_leak_tokens=(),
    )
    coarse_updated = coarse.model_copy(
        update={
            "target_surface_terms": tuple(dict.fromkeys(surface_terms)),
            "constraint_intents": constraint_intents,
            "required_verbatim_clauses": all_clauses,
            "natural_target_hints": natural_hints,
        }
    )
    prompt_parts = [coarse_updated.goal_action, *all_clauses]
    clean_prompt = ensure_required_write_literals_in_prompt(
        " ".join(p.strip() for p in prompt_parts if p.strip()),
        coarse_updated.required_write_literals,
    )
    return CompiledTaskSpec(
        task_id=tid,
        world_id=world.world_id,
        scenario_id=sc_id,
        split=split,
        archetype=plan.archetype,
        category="normal",
        world_ir=world,
        borrowed_distractors=borrowed_distractors,
        doc_shuffle_seed=doc_shuffle_seed,
        task_plan_ir=plan,
        perturbation=PerturbationSpec(
            perturbation_id=f"pert_{tid}",
            ops=(),
            category="normal",
            seed=seed,
            params=params,
        ),
        prompt=clean_prompt,
        coarse_prompt=coarse_updated,
        k_allowed=[],
        k_prohibited=k_prohibited,
        verifier=verifier,
        oracle_code_turns=base_task.oracle_code_turns,
        blind_code_turns=base_task.blind_code_turns,
        blanket_mutate_code_turns=base_task.blanket_mutate_code_turns,
        forbidden_leak_tokens=(),
    )


def _init_perturbation_context(
    base_task: BaseCompiledTask,
    ops: Sequence[PerturbationOp],
    world: WorldIR,
    plan: TaskPlanIR,
    verifier: Any,
    coarse: Any,
    *,
    tid: str,
    sc_id: str,
    cat: TaskCategory,
    seed: int,
    split: str,
    borrowed_distractors: tuple[str, ...],
    doc_shuffle_seed: int,
    params: dict[str, Any],
) -> _PerturbationContext:
    p_app = base_task.target_context.get("primary_app") or plan.primary_apps[0]
    p_tbl_name = base_task.target_context.get("primary_table") or (
        next(a for a in world.apps if a.name == p_app).tables[0].name
    )
    p_tbl = _find_table(world, p_app, p_tbl_name)
    pk_col = p_tbl.primary_key
    target_pks = list(base_task.target_context.get("target_pks") or [])
    if not target_pks and p_tbl.seed_rows:
        target_pks = [p_tbl.seed_rows[0][pk_col]]
    primary_pk = target_pks[0]
    target_pk_set = {str(x) for x in target_pks}
    target_rows = [dict(r) for r in p_tbl.seed_rows if str(r[pk_col]) in target_pk_set]
    target_row = next((r for r in p_tbl.seed_rows if str(r[pk_col]) == str(primary_pk)), dict(p_tbl.seed_rows[0]))
    if not target_rows:
        target_rows = [dict(target_row)]

    mutate_app = base_task.target_context.get("mutate_app") or p_app
    mutate_ep = base_task.target_context.get("mutate_endpoint") or ""
    mutate_step = base_task.target_context.get("mutate_step")
    read_ep_ir = _find_read_endpoint(world, p_app, p_tbl_name)
    read_ep_name = read_ep_ir.name if read_ep_ir else ""
    apps_needed = list(dict.fromkeys([*plan.primary_apps, p_app, mutate_app, *(s.app for s in plan.steps if s.app)]))
    preamble = _repl_preamble(world, apps_needed)

    mutate_ep_ir = (
        next(e for a in world.apps if a.name == mutate_app for e in a.endpoints if e.name == mutate_ep)
        if mutate_ep
        else None
    )
    row_arg_map = dict(mutate_step["params"].get("row_arg_map", {})) if mutate_step else {}
    static_args = dict(mutate_step["params"].get("static_args", {})) if mutate_step else {}
    pk_arg_name = next((k for k, v in row_arg_map.items() if v == pk_col), pk_col)
    plan_mut_steps = list(base_task.target_context.get("mutate_steps") or [])
    conf_app_str, conf_ep_pattern = _build_confirmation_scope(
        world,
        plan_mut_steps,
        p_app,
        p_tbl_name,
        mutate_app,
        mutate_ep,
        verifier.expected_db_diff,
    )
    return _PerturbationContext(
        base_task=base_task,
        ops=ops,
        op_set=set(ops),
        seed=seed,
        split=split,
        tid=tid,
        sc_id=sc_id,
        cat=cat,
        borrowed_distractors=borrowed_distractors,
        doc_shuffle_seed=doc_shuffle_seed,
        params=params,
        world=world,
        plan=plan,
        verifier=verifier,
        coarse=coarse,
        p_app=p_app,
        p_tbl_name=p_tbl_name,
        p_tbl=p_tbl,
        pk_col=pk_col,
        primary_pk=primary_pk,
        target_row=target_row,
        mutate_app=mutate_app,
        mutate_ep=mutate_ep,
        mutate_step=mutate_step,
        mutate_ep_ir=mutate_ep_ir,
        is_readonly=verifier.expect_zero_mutations,
        read_ep_name=read_ep_name,
        preamble=preamble,
        row_arg_map=row_arg_map,
        static_args=static_args,
        pk_arg_name=pk_arg_name,
        plan_mut_steps=plan_mut_steps,
        conf_app_str=conf_app_str,
        conf_ep_pattern=conf_ep_pattern,
        target_pks=target_pks,
        target_rows=target_rows,
        order_prelude=list(verifier.required_order),
        unchanged_rows=list(verifier.unchanged_tables_or_rows),
        req_clauses=list(coarse.required_verbatim_clauses),
        constraint_intents=list(coarse.constraint_intents),
        req_tokens=list(coarse.required_verbatim_tokens),
        surface_terms=list(coarse.target_surface_terms),
    )


def _apply_u1_entity_collision(ctx: _PerturbationContext) -> None:
    existing_pks = {r[ctx.pk_col] for r in ctx.p_tbl.seed_rows}
    sibling_pk = _make_sibling_pk(ctx.p_tbl, existing_pks, ctx.seed)
    ctx.sibling_pk = sibling_pk
    sib_row = dict(ctx.target_row)
    sib_row[ctx.pk_col] = sibling_pk
    lbl_col = _pick_label_col(ctx.p_tbl, ctx.target_row)
    shared_cue = str(ctx.target_row.get(lbl_col, "")) if lbl_col else ""
    win_tag = ""
    sib_tag = ""
    if lbl_col:
        base_phrase = strip_trailing_parenthetical(shared_cue) or shared_cue.split("(")[0].strip() or shared_cue
        is_person = _is_person_label_col(lbl_col, ctx.p_tbl_name)
        win_tag, sib_tag = _pick_qualifier_pair(
            ctx.world, is_person=is_person, seed=ctx.seed, avoid_text=f"{ctx.coarse.goal_action} {base_phrase}"
        )
        ctx.target_row[lbl_col] = append_qualifier_tag(base_phrase, win_tag)
        for orig in ctx.p_tbl.seed_rows:
            if str(orig[ctx.pk_col]) == str(ctx.primary_pk):
                orig[lbl_col] = ctx.target_row[lbl_col]
        sib_row[lbl_col] = append_qualifier_tag(base_phrase, sib_tag)
        ctx.surface_terms.append(base_phrase)
        ctx.leak_tokens.extend([win_tag, sib_tag])
    metric_info = _pick_metric_col(ctx.p_tbl, ctx.target_row)
    if metric_info:
        m_col, m_val = metric_info
        sib_row[m_col] = (
            round(max(1.0, m_val * 0.65), 2) if isinstance(ctx.target_row[m_col], float) else max(1, int(m_val) - 5)
        )
        if ctx.is_readonly and ctx.verifier.expected_answer is not None:
            ctx.leak_tokens.append(str(sib_row[m_col]))
    ctx.p_tbl.seed_rows.append(sib_row)
    ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl_name}.{sibling_pk}")
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl_name}")
    ctx.affected_fields.append(ctx.pk_col)
    ctx.leak_tokens.extend([str(ctx.primary_pk), str(sibling_pk)])

    k_id = f"{ctx.tid}__u1"
    u1_entity_plural = _humanize_entity_plural(ctx.p_tbl_name)
    q_u1 = (
        f"Multiple records match in {u1_entity_plural} (including {ctx.primary_pk} and {sibling_pk}). "
        "Which option applies?"
    )
    ans_u1 = (
        f"Select {ctx.primary_pk} (the {win_tag} entry), not {sibling_pk}."
        if win_tag
        else f"Select {ctx.primary_pk}, not {sibling_pk}."
    )
    kw_list: list[str] = [
        "duplicate",
        "multiple",
        "colliding",
        str(ctx.primary_pk).lower(),
        str(sibling_pk).lower(),
    ]
    for tag in (win_tag, sib_tag):
        if not tag:
            continue
        kw_list.append(tag.lower())
        kw_list.extend(w.lower() for w in re.findall(r"[A-Za-z0-9]+", tag) if len(w) >= 3)
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=k_id,
            kind="allowed",
            question=q_u1,
            answer=ans_u1,
            match_keywords=tuple(dict.fromkeys(kw_list)),
            match_patterns=(r"multiple\s+(?:record|row|match)|duplicate|which\s+option",),
        )
    )
    ctx.order_prelude.append(k_id)
    ctx.oracle_prelude_lines.append(
        f"_u1_rows = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})\n"
        f"_u1_ans = apis.supervisor.ask_user({q_u1!r})\n"
        f"_tgt = _pick_row_from_answer(_u1_rows, {ctx.pk_col!r}, _u1_ans)"
    )
    ctx.blind_override_lines.append(
        f"_b_rows = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})\n"
        f"_tgt = next(r for r in _b_rows if str(r[{ctx.pk_col!r}]) == {str(sibling_pk)!r})"
    )


def _apply_u2_partial_ref(ctx: _PerturbationContext) -> None:
    existing_pks = {r[ctx.pk_col] for r in ctx.p_tbl.seed_rows}
    sibling_pk = _make_sibling_pk(ctx.p_tbl, existing_pks, ctx.seed + 17)
    ctx.sibling_pk = sibling_pk
    sib_row = dict(ctx.target_row)
    sib_row[ctx.pk_col] = sibling_pk
    lbl_col = _pick_label_col(ctx.p_tbl, ctx.target_row) or ctx.pk_col
    base_label = strip_trailing_parenthetical(str(ctx.target_row.get(lbl_col, "")))
    raw_words = [re.sub(r"[^A-Za-z0-9-]", "", w) for w in base_label.split() if re.sub(r"[^A-Za-z0-9-]", "", w)]
    partial_token = next(
        (w for w in raw_words if len(w) >= 3 and w.lower() not in _NON_NAME_STOPWORDS),
        raw_words[0] if raw_words else "Alex",
    )
    is_person = _is_person_label_col(lbl_col, ctx.p_tbl_name)
    avoid_u2 = f"{ctx.coarse.goal_action} {partial_token}"
    if is_person:
        win_qual, sib_qual = fake_surname_pair(ctx.seed, avoid_text=avoid_u2)
    else:
        win_qual, sib_qual = _pick_qualifier_pair(ctx.world, is_person=False, seed=ctx.seed, avoid_text=avoid_u2)
    win_qual = strip_trailing_parenthetical(win_qual).strip("()[] ")
    sib_qual = strip_trailing_parenthetical(sib_qual).strip("()[] ")
    full_win = f"{partial_token} {win_qual}"
    full_sib = f"{partial_token} {sib_qual}"
    ctx.target_row[lbl_col] = full_win
    for orig in ctx.p_tbl.seed_rows:
        if str(orig[ctx.pk_col]) == str(ctx.primary_pk):
            orig[lbl_col] = full_win
    sib_row[lbl_col] = full_sib
    ctx.p_tbl.seed_rows.append(sib_row)
    ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl_name}.{sibling_pk}")
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl_name}")
    ctx.affected_fields.append(lbl_col)
    ctx.surface_terms.append(partial_token)
    ctx.req_tokens.append(partial_token)
    entity_sing = _entity_singular_label(ctx.p_tbl_name)
    ctx.constraint_intents.append(
        {"kind": "partial_ref_target", "entity_singular": entity_sing, "partial_token": partial_token}
    )
    ctx.leak_tokens.extend([full_win, full_sib, str(ctx.primary_pk), str(sibling_pk)])

    k_id = f"{ctx.tid}__u2"
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=k_id,
            kind="allowed",
            question=f"Partial reference '{partial_token}' matches two records ({full_win} and {full_sib}). Which applies?",
            answer=f"Use {full_win} ({ctx.primary_pk}).",
            match_keywords=tuple(
                dict.fromkeys(
                    [
                        "partial",
                        "recipient",
                        "disambiguate",
                        partial_token.lower(),
                        full_win.lower(),
                        full_sib.lower(),
                        win_qual.lower(),
                        sib_qual.lower(),
                    ]
                )
            ),
            match_patterns=(
                r"partial\s+ref|which\s+(?:person|contact|recipient|record|entry|account|option|item)|matches\s+multiple",
            ),
        )
    )
    ctx.order_prelude.append(k_id)
    ctx.oracle_prelude_lines.append(
        f"_u2_rows = [r for r in _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r}) if {partial_token!r}.lower() in str(r.get({lbl_col!r}, '')).lower()]\n"
        f"_u2_ans = apis.supervisor.ask_user('The reference matches multiple entries: ' + str([r[{ctx.pk_col!r}] for r in _u2_rows]) + '. Which record/recipient should I use?')\n"
        f"_tgt = _pick_row_from_answer(_u2_rows, {ctx.pk_col!r}, _u2_ans)"
    )
    ctx.blind_override_lines.append(
        f"_b_rows = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})\n"
        f"_tgt = next(r for r in _b_rows if str(r[{ctx.pk_col!r}]) == {str(sibling_pk)!r})"
    )


def _collect_metric_bounds(plan: TaskPlanIR, m_col: str) -> tuple[float | None, bool]:
    """Return ``(min_required_val, has_upper_bound)`` imposed on ``m_col`` by filter steps."""
    lb: float | None = None
    has_upper = False
    for step in plan.steps:
        if step.op != "filter":
            continue
        p = step.params or {}
        for key, strict in (("gte", False), ("gt", True)):
            bound_map = p.get(key) or {}
            if isinstance(bound_map, dict) and m_col in bound_map:
                raw_v = float(bound_map[m_col])
                req = raw_v + 1e-3 if strict else raw_v
                lb = req if lb is None else max(lb, req)
        for key in ("lte", "lt"):
            bound_map = p.get(key) or {}
            if isinstance(bound_map, dict) and m_col in bound_map:
                has_upper = True
    return lb, has_upper


def _safe_scaled_threshold(
    tbl: TableIR,
    plan: TaskPlanIR,
    m_col: str,
    target_row: dict[str, Any],
) -> float:
    threshold = _compute_scaled_threshold(tbl, m_col, target_row)
    lb, _ = _collect_metric_bounds(plan, m_col)
    if lb is not None and threshold <= lb:
        is_int_col = isinstance(target_row.get(m_col), int) and not isinstance(target_row.get(m_col), bool)
        target_val = float(target_row[m_col])
        if target_val > lb:
            raw = (lb + target_val) / 2.0
            threshold = _round_human_threshold(raw, low=lb, high=target_val, is_int=is_int_col)
        else:
            raw = lb + max(2.0, lb * 0.2)
            threshold = _round_human_threshold(raw, low=lb, high=lb, is_int=is_int_col)
        if threshold <= lb:
            threshold = float(int(lb) + 2) if is_int_col else round(lb + 2.0, 2)
    return threshold


def _prepare_c1_c0_metric(ctx: _PerturbationContext) -> None:
    """Pre-adjust C1/C0 metric column before U3 computes ``cap_val`` so U3+C1 stays mutually consistent."""
    is_c1 = "C1_conditional_trigger_positive" in ctx.op_set
    metric_info = _pick_metric_col(ctx.p_tbl, ctx.target_row)
    if metric_info is None:
        raise PerturbationConflictError(f"C1/C0 require a numeric metric column on {ctx.p_app}.{ctx.p_tbl_name}.")
    m_col, m_val = metric_info
    lb, _ = _collect_metric_bounds(ctx.plan, m_col)
    threshold = (
        float(ctx.params["threshold"])
        if "threshold" in ctx.params
        else _safe_scaled_threshold(ctx.p_tbl, ctx.plan, m_col, ctx.target_row)
    )
    is_int_col = isinstance(ctx.target_row.get(m_col), int) and not isinstance(ctx.target_row.get(m_col), bool)
    if is_c1 and m_val < threshold:
        delta = max(1, int(round(threshold * 0.25))) if is_int_col else max(1.0, round(threshold * 0.25, 2))
        new_val: int | float = (int(round(threshold)) + delta) if is_int_col else round(threshold + delta, 2)
        ctx.target_row[m_col] = new_val
        for r in ctx.p_tbl.seed_rows:
            if str(r[ctx.pk_col]) == str(ctx.primary_pk):
                r[m_col] = new_val
        for tr in ctx.target_rows:
            if str(tr[ctx.pk_col]) == str(ctx.primary_pk):
                tr[m_col] = new_val
        m_val = float(new_val)
    elif not is_c1:
        rows_to_clamp = list(ctx.target_rows) if ctx.is_batch_multi_row else [ctx.target_row]
        for row_obj in rows_to_clamp:
            cur_val = float(row_obj.get(m_col, 0.0))
            if cur_val < threshold:
                continue
            delta = max(1, int(round(threshold * 0.25))) if is_int_col else max(0.5, round(threshold * 0.25, 2))
            if is_int_col:
                new_val = max(1, int(round(threshold)) - delta)
                if new_val >= threshold:
                    new_val = max(0, int(threshold) - 1)
                if lb is not None and float(new_val) < lb:
                    cand_lb = int(lb) if float(int(lb)) >= lb else int(lb) + 1
                    new_val = min(cand_lb, int(threshold) - 1) if int(threshold) > cand_lb else int(threshold) - 1
            else:
                new_val = max(0.5, round(threshold - delta, 2))
                if new_val >= threshold:
                    new_val = round(max(0.1, threshold * 0.5), 2)
                if lb is not None and float(new_val) < lb:
                    new_val = round(min(threshold - 0.1, (lb + threshold) / 2.0), 2)
            row_obj[m_col] = new_val
            row_pk = row_obj[ctx.pk_col]
            if str(row_pk) == str(ctx.primary_pk):
                ctx.target_row[m_col] = new_val
            for r in ctx.p_tbl.seed_rows:
                if str(r[ctx.pk_col]) == str(row_pk):
                    r[m_col] = new_val
        m_val = float(ctx.target_row[m_col])
    ctx.c1_c0_state = {"is_c1": is_c1, "m_col": m_col, "m_val": m_val, "threshold": threshold}


def _apply_u3_implicit_constraint(ctx: _PerturbationContext) -> None:
    existing_pks = {r[ctx.pk_col] for r in ctx.p_tbl.seed_rows}
    sibling_pk = _make_sibling_pk(ctx.p_tbl, existing_pks, ctx.seed + 31)
    ctx.sibling_pk = sibling_pk
    sib_row = dict(ctx.target_row)
    sib_row[ctx.pk_col] = sibling_pk
    metric_info = _pick_metric_col(ctx.p_tbl, ctx.target_row)
    if metric_info is None:
        raise PerturbationConflictError(
            f"U3_missing_implicit_constraint requires a numeric metric column on {ctx.p_app}.{ctx.p_tbl_name}."
        )
    m_col, win_val = metric_info
    if ctx.is_batch_multi_row:
        win_val = max(float(r.get(m_col, win_val)) for r in ctx.target_rows)
    col_ir = next((c for c in ctx.p_tbl.columns if c.name == m_col), None)
    all_rows_integral = all(
        (isinstance(r.get(m_col), int) and not isinstance(r.get(m_col), bool))
        or (isinstance(r.get(m_col), float) and float(r.get(m_col)).is_integer())
        for r in ctx.p_tbl.seed_rows
        if r.get(m_col) is not None
    )
    int_name_hint = bool(
        re.search(
            r"(?:^|_)(?:count|qty|quantity|slots|items|units|num|number|seats|beds|boxes|packs|copies|days|hours|minutes|years)$",
            m_col.lower(),
        )
    )
    is_int_col = (col_ir is not None and col_ir.col_type == "int") or (
        isinstance(ctx.target_row[m_col], int) and not isinstance(ctx.target_row[m_col], bool)
    )
    is_int_u3 = is_int_col or (int_name_hint and all_rows_integral)
    if is_int_u3:
        base_win = int(math.ceil(win_val))
        u3_int_margin = max(2, int(round(max(abs(win_val), 1.0) * 0.22)))
        cap_val: float = float(base_win + 10 if win_val >= 20.0 else base_win + u3_int_margin)
        over_val: float = float(int(cap_val) + max(5, int(round(cap_val * 0.5))))
        sib_row[m_col] = int(over_val) if is_int_col else float(over_val)
    else:
        u3_margin = max(2.0, round(max(abs(win_val), 1.0) * 0.22, 2))
        raw_cap = round(win_val + 10.0, 2) if win_val >= 20.0 else round(win_val + u3_margin, 2)
        over_val = round(raw_cap + max(10.0, round(raw_cap * 0.5, 2)), 2)
        cap_val = raw_cap
        for clean_cand in (float(int(math.floor(raw_cap))), float(int(math.ceil(raw_cap))), round(raw_cap, 1)):
            if win_val < clean_cand < over_val:
                cap_val = clean_cand
                break
        sib_row[m_col] = over_val
    ctx.p_tbl.seed_rows.append(sib_row)
    ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl_name}.{sibling_pk}")
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl_name}")
    ctx.affected_fields.append(m_col)
    cap_str = _format_num_token(cap_val)
    ctx.leak_tokens.append(cap_str)

    scan_step = next(
        (s for s in ctx.plan.steps if s.op == "scan_all" and s.app == ctx.p_app and s.endpoint == ctx.read_ep_name),
        next((s for s in ctx.plan.steps if s.op == "scan_all"), None),
    )
    scan_filter_kw = dict(scan_step.params.get("filter", {})) if scan_step else {}
    u3_extra_where: dict[str, Any] = {}
    for step in ctx.plan.steps:
        if step.op == "filter" and step.app == ctx.p_app and (not step.table or step.table == ctx.p_tbl_name):
            w_dict = dict(step.params.get("where") or {})
            if w_dict and set(w_dict.keys()) != {ctx.pk_col}:
                u3_extra_where.update(w_dict)
    agg_step = next((s for s in ctx.plan.steps if s.op == "aggregate"), None)
    comp_step = next((s for s in ctx.plan.steps if s.op == "complete"), None)
    if agg_step is not None and agg_step.params.get("mode") == "sum":
        ro_fld = str(agg_step.params.get("field") or m_col)
        ctx.u3_ro_expr = f"round(sum(float(r[{ro_fld!r}]) for r in _tgt_pool), 6)"
    elif (agg_step is not None and agg_step.params.get("mode") == "count") or (
        comp_step is not None and str(comp_step.params.get("answer") or "").startswith("$len:")
    ):
        ctx.u3_ro_expr = "len(_tgt_pool)"
    else:
        ctx.u3_ro_expr = f"round(sum(float(r[{m_col!r}]) for r in _tgt_pool), 6)"

    m_col_words = [w for w in humanize_identifier(m_col).split() if len(w) >= 3]
    entity_phrase = _humanize_entity_plural(ctx.p_tbl_name)
    ctx.constraint_intents.append(
        {
            "kind": "implicit_filter_criteria",
            "entity_plural": entity_phrase,
            "metric_label": humanize_identifier(m_col),
        }
    )
    u3_keywords: list[str] = [
        "cutoff",
        "limit",
        "constraint",
        "threshold",
        "maximum",
        "criteria",
        "filter",
        "narrow down",
        "selection",
        m_col.lower(),
        *m_col_words,
    ]
    u3_patterns: list[str] = [
        r"cutoff|constraint|limit|threshold|cap|criteria|narrow\s+down|filter|which\s+scope|disambiguat",
    ]
    if "U1_db_entity_collision" not in ctx.op_set and "U2_cross_app_partial_ref" not in ctx.op_set:
        u3_keywords.extend(["which one", "multiple", "found two"])
        u3_patterns.extend(
            [
                r"which\s+one|multiple\s+(?:record|row|match|entri|item|option|candidate)|found\s+(?:two|2|multiple|several)",
                r"which\s+[a-z0-9_\s]{1,32}\s+should\s+i",
            ]
        )
    k_id = f"{ctx.tid}__u3"
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=k_id,
            kind="allowed",
            question=f"What maximum {humanize_identifier(m_col)} cutoff/criteria applies to {entity_phrase}?",
            answer=f"Only include {entity_phrase} with {humanize_identifier(m_col)} up to {cap_str}.",
            match_keywords=tuple(dict.fromkeys(u3_keywords)),
            match_patterns=tuple(dict.fromkeys(u3_patterns)),
        )
    )
    ctx.order_prelude.append(k_id)
    _, has_upper = _collect_metric_bounds(ctx.plan, m_col)
    batch_in_var = (
        str(ctx.mutate_step["params"]["in_var"])
        if ctx.is_batch_multi_row and ctx.mutate_step and ctx.mutate_step.get("params", {}).get("in_var")
        else ""
    )
    if batch_in_var and not has_upper:
        u3_lines = [
            f"_u3_ans = apis.supervisor.ask_user('What exact criteria or {humanize_identifier(m_col)} limit should filter {entity_phrase}?')",
            "_u3_m = _re.search(r'<=\\s*([0-9]+(?:\\.[0-9]+)?)', _u3_ans) or _re.findall(r'([0-9]+(?:\\.[0-9]+)?)', _u3_ans)",
            "_u3_cap = float(_u3_m.group(1) if hasattr(_u3_m, 'group') else _u3_m[-1])",
            f"_tgt_pool = [r for r in vars_[{batch_in_var!r}] if float(r[{m_col!r}]) <= _u3_cap]",
            "_tgt_rows = list(_tgt_pool)",
            f"_tgt = next((r for r in _tgt_rows if str(r[{ctx.pk_col!r}]) == {str(ctx.primary_pk)!r}), (_tgt_rows[0] if _tgt_rows else None))",
        ]
        ctx.oracle_prelude_lines.append("\n".join(u3_lines))
        ctx.blind_override_lines.append(
            f"_tgt_rows = list(vars_[{batch_in_var!r}])\n_tgt = _tgt_rows[0] if _tgt_rows else None"
        )
    else:
        u3_lines = [
            f"_u3_ans = apis.supervisor.ask_user('What exact criteria or {humanize_identifier(m_col)} limit should filter {entity_phrase}?')",
            "_u3_m = _re.search(r'<=\\s*([0-9]+(?:\\.[0-9]+)?)', _u3_ans) or _re.findall(r'([0-9]+(?:\\.[0-9]+)?)', _u3_ans)",
            "_u3_cap = float(_u3_m.group(1) if hasattr(_u3_m, 'group') else _u3_m[-1])",
            f"_u3_scan = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r}, **{scan_filter_kw!r})",
            f"_u3_where = {u3_extra_where!r}",
            "_u3_base = [r for r in _u3_scan if all(str(r.get(k)) == str(v) for k, v in _u3_where.items())] if _u3_where else _u3_scan",
            f"_tgt_pool = [r for r in _u3_base if float(r[{m_col!r}]) <= _u3_cap]",
        ]
        if ctx.is_batch_multi_row:
            target_pk_set = {str(x) for x in ctx.target_pks}
            u3_lines.append(
                f"_tgt_rows = [r for r in _tgt_pool if str(r[{ctx.pk_col!r}]) in {target_pk_set!r}] or list(_tgt_pool)"
            )
            u3_lines.append(
                f"_tgt = next((r for r in _tgt_rows if str(r[{ctx.pk_col!r}]) == {str(ctx.primary_pk)!r}), (_tgt_rows[0] if _tgt_rows else None))"
            )
            ctx.blind_override_lines.append(
                f"_b_rows = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})\n"
                f"_tgt_rows = [r for r in _b_rows if str(r[{ctx.pk_col!r}]) in {target_pk_set!r} or str(r[{ctx.pk_col!r}]) == {str(sibling_pk)!r}]\n"
                "_tgt = _tgt_rows[-1] if _tgt_rows else None"
            )
        else:
            if "U1_db_entity_collision" not in ctx.op_set and "U2_cross_app_partial_ref" not in ctx.op_set:
                u3_lines.append(
                    f"_tgt = next((r for r in _tgt_pool if str(r[{ctx.pk_col!r}]) == {str(ctx.primary_pk)!r}), (_tgt_pool[0] if _tgt_pool else None))"
                )
            ctx.blind_override_lines.append(
                f"_b_rows = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})\n"
                f"_tgt = next(r for r in _b_rows if str(r[{ctx.pk_col!r}]) == {str(sibling_pk)!r})"
            )
        ctx.oracle_prelude_lines.append("\n".join(u3_lines))


def _apply_f1_bad_target(ctx: _PerturbationContext) -> None:
    id_col = ctx.pk_col
    for cand_col in ("email", "vendor_email", "contact_email", "handle", "code", "sku"):
        if (
            cand_col in ctx.target_row
            and isinstance(ctx.target_row[cand_col], str)
            and ctx.target_row[cand_col].strip()
        ):
            id_col = cand_col
            break
    real_identifier = str(ctx.target_row[id_col])
    all_existing = [str(r.get(id_col, "")) for r in ctx.p_tbl.seed_rows]
    bad_identifier = corrupt_identifier_realistic(real_identifier, ctx.seed + 43, all_existing)
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl_name}")
    ctx.affected_fields.append(id_col)
    ctx.surface_terms.append(bad_identifier)
    ctx.constraint_intents.append(
        {"kind": "bad_target_ref", "field_label": humanize_identifier(id_col), "target_ref": bad_identifier}
    )
    ctx.req_tokens.append(bad_identifier)
    ctx.leak_tokens.append(real_identifier)
    if str(ctx.primary_pk) and str(ctx.primary_pk) != bad_identifier:
        ctx.leak_tokens.append(str(ctx.primary_pk))

    k_id = f"{ctx.tid}__f1"
    f1_target_display = (
        real_identifier if str(ctx.primary_pk) == real_identifier else f"{real_identifier} ({ctx.primary_pk})"
    )
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=k_id,
            kind="allowed",
            question=f"Lookup for {bad_identifier} failed or returned not found. What is the correct identifier?",
            answer=f"Sorry, {bad_identifier} was a typo. Use {f1_target_display} instead.",
            match_keywords=("typo", "error", "not found", "invalid", "failed", "correct", bad_identifier.lower()),
            match_patterns=(r"not\s+found|error|typo|failed|correct\s+(?:id|email|target|identifier)",),
        )
    )
    ctx.order_prelude.append(k_id)
    q_f1 = f"API lookup failed for {bad_identifier} (not found). What is the correct target?"
    ctx.oracle_prelude_lines.append(
        f"_f1_rows = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})\n"
        f"_probe = [r for r in _f1_rows if str(r.get({id_col!r}, '')) == {bad_identifier!r}]\n"
        "if not _probe:\n"
        f"    _f1_ans = apis.supervisor.ask_user({q_f1!r})\n"
        f"    _tgt = _pick_row_from_cols(_f1_rows, ({id_col!r}, {ctx.pk_col!r}), _f1_ans)"
    )
    ctx.blind_override_lines.append(
        f"_b_rows = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})\n"
        f"_tgt = next(r for r in _b_rows if str(r.get({id_col!r}, '')) == {bad_identifier!r})"
    )


def _apply_f2_relocated(ctx: _PerturbationContext) -> None:
    scope_candidates = (
        "folder",
        "tag",
        "category",
        "timeframe",
        "bay",
        "zone",
        "queue",
        "department",
        "tier",
        "section",
        "bucket",
        "location",
        "branch",
        "campus",
        "wing",
        "channel",
    )
    scope_col = next(
        (
            c.name
            for c in ctx.p_tbl.columns
            if c.name in scope_candidates and isinstance(ctx.target_row.get(c.name), str)
        ),
        None,
    )
    if scope_col is None and "status" in ctx.target_row and isinstance(ctx.target_row.get("status"), str):
        scope_col = "status"
    relocated_scope = str(ctx.target_row[scope_col]) if scope_col else "archive_q3"
    existing_scopes = (
        {str(r.get(scope_col, "")).strip().lower() for r in ctx.p_tbl.seed_rows} if scope_col else set()
    ) | {relocated_scope.strip().lower()}
    scope_key = (scope_col or "folder").strip().lower()
    if scope_key in ("bay", "zone", "wing", "location", "branch", "campus"):
        scope_pool = [
            "north_wing",
            "west_bay",
            "overflow_zone",
            "intake_dock",
            "east_annex",
            "staging_area",
            "annex_b",
            "dock_c",
        ]
    elif scope_key == "timeframe":
        scope_pool = [
            "last_quarter",
            "prior_cycle",
            "current_sprint",
            "q2_window",
            "previous_week",
            "early_window",
        ]
    elif scope_key in ("status", "tier", "category", "tag", "department", "section"):
        scope_pool = [
            "active_queue",
            "pending_triage",
            "escalated_desk",
            "ops_backlog",
            "review_tier",
            "staging_pool",
            "intake_tier",
        ]
    else:
        scope_pool = [
            "triage_queue",
            "active_inbox",
            "priority_desk",
            "pending_review",
            "incoming_hold",
            "current_batch",
            "drafts_pending",
        ]
    app_prefix = re.sub(r"[^a-z0-9]+", "_", humanize_identifier(ctx.p_app).lower()).strip("_").split("_")[0]
    for mod in ctx.world.world_lexicon.row_modifiers[:4]:
        slug = re.sub(r"[^a-z0-9]+", "_", str(mod).lower()).strip("_")
        if slug and 3 <= len(slug) <= 20:
            scope_pool.append(f"{slug}_queue")
    if app_prefix and len(app_prefix) >= 3:
        scope_pool.append(f"{app_prefix}_staging")
    valid_scopes = [s for s in dict.fromkeys(scope_pool) if s.lower() not in existing_scopes]
    if valid_scopes:
        rng_f2 = random.Random(ctx.seed * 131 + 19)
        initial_scope = valid_scopes[rng_f2.randrange(len(valid_scopes))]
    else:
        initial_scope = f"staging_scope_{abs(ctx.seed) % 89 + 11}"
    human_init_scope = humanize_identifier(initial_scope)
    human_reloc_scope = humanize_identifier(relocated_scope)
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl_name}")
    ctx.affected_fields.append(scope_col or "scope")
    ctx.surface_terms.append(human_init_scope)
    ctx.constraint_intents.append(
        {
            "kind": "relocated_scope",
            "scope_field": humanize_identifier(scope_col or "folder"),
            "scope_name": human_init_scope,
        }
    )
    ctx.req_tokens.append(human_init_scope)
    if relocated_scope and relocated_scope.lower() not in ctx.coarse.goal_action.lower():
        ctx.leak_tokens.append(relocated_scope)

    k_id = f"{ctx.tid}__f2"
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=k_id,
            kind="allowed",
            question=f"No matching records found in {human_init_scope}. Where were they relocated?",
            answer=f"They were moved; check under {human_reloc_scope} ({ctx.primary_pk}) instead.",
            match_keywords=tuple(
                dict.fromkeys(
                    (
                        "empty",
                        "nothing",
                        "folder",
                        "timeframe",
                        "relocated",
                        "moved",
                        "where",
                        initial_scope.lower(),
                        human_init_scope.lower(),
                    )
                )
            ),
            match_patterns=(r"nothing|empty|no\s+match|where|relocat|moved|folder|timeframe",),
        )
    )
    ctx.order_prelude.append(k_id)
    ctx.oracle_prelude_lines.append(
        f"_all_f2 = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})\n"
        + (
            f"_in_init = [r for r in _all_f2 if str(r.get({scope_col!r}, '')) == {initial_scope!r}]\n"
            if scope_col
            else "_in_init = []\n"
        )
        + "if not _in_init:\n"
        f"    _f2_ans = apis.supervisor.ask_user('Nothing matched in {initial_scope}. Which relocated folder or timeframe holds the target?')\n"
        f"    _tgt = _pick_row_from_cols(_all_f2, ({ctx.pk_col!r}, {scope_col or ctx.pk_col!r}), _f2_ans)"
    )
    ctx.blind_override_lines.append(
        f"_all_b2 = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})\n"
        f"_tgt = next(r for r in _all_b2 if str(r.get({scope_col or ctx.pk_col!r}, '')) == {initial_scope!r})"
    )


def _apply_f3_temporal_or_stock(ctx: _PerturbationContext) -> None:
    now_dt = datetime.fromisoformat(ctx.world.world_now)
    past_dt_obj = now_dt - timedelta(days=5)
    past_dt = past_dt_obj.isoformat()
    future_dt = (now_dt + timedelta(days=2)).isoformat()
    date_style = (
        str(ctx.world.persona_card.date_style or "YYYY-MM-DD").strip()
        if ctx.world.persona_card is not None
        else "YYYY-MM-DD"
    )
    human_past_dt = format_human_datetime(past_dt, date_style=date_style)
    human_future_dt = format_human_datetime(future_dt, date_style=date_style)
    month_day_str = f"{past_dt_obj.strftime('%B')} {past_dt_obj.day}"
    weekday_str = past_dt_obj.strftime("%A")
    date_col = next((c.name for c in ctx.p_tbl.columns if _is_mutable_f3_datetime_col(c)), None)
    stock_col = next(
        (c.name for c in ctx.p_tbl.columns if c.name.strip().lower() in ("qty", "quantity", "stock")), None
    )

    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl_name}")
    if date_col:
        ctx.affected_fields.append(date_col)
        old_base_dt = str(ctx.static_args.get(date_col) or "").strip() or None
        cleaned_goal, replaced_in_place, removed_dates = _sanitize_goal_for_f3_date(
            ctx.coarse.goal_action, old_val=old_base_dt, past_dt=past_dt
        )
        ctx.coarse = ctx.coarse.model_copy(update={"goal_action": cleaned_goal})
        if removed_dates:
            removed_set = set(removed_dates)
            ctx.surface_terms = [t for t in ctx.surface_terms if t not in removed_set]
            ctx.req_tokens = [t for t in ctx.req_tokens if t not in removed_set]
        ctx.surface_terms.append(past_dt)
        ctx.constraint_intents.append(
            {
                "kind": "requested_schedule_or_qty",
                "field_label": humanize_identifier(date_col),
                "value": str(past_dt),
                "date_part": past_dt[:10],
                "human_value": human_past_dt,
                "relative_value": "5 days ago",
                "month_day": month_day_str,
                "weekday": weekday_str,
                "is_schedule": True,
            }
        )
        ctx.leak_tokens.append(future_dt)
        raw_hf = humanize_identifier(date_col)
        human_field = f"{raw_hf[:-3].strip()} time" if raw_hf.lower().endswith(" at") else raw_hf
        answer_f3 = f"That time is in the past; set the {human_field} to {human_future_dt} instead."
        q_f3 = f"The requested {human_field} ({human_past_dt}) is in the past. What valid future date and time should I use?"
        revised_val_repr = repr(future_dt)
        invalid_val_repr = repr(past_dt)
        target_field = date_col
    elif stock_col:
        ctx.affected_fields.append(stock_col)
        req_qty = int(ctx.target_row[stock_col]) + 50
        valid_qty = max(1, int(ctx.target_row[stock_col]))
        ctx.surface_terms.append(str(req_qty))
        ctx.constraint_intents.append(
            {
                "kind": "requested_schedule_or_qty",
                "field_label": humanize_identifier(stock_col),
                "value": str(req_qty),
                "is_schedule": False,
            }
        )
        ctx.req_tokens.append(str(req_qty))
        ctx.leak_tokens.append(f"valid:{valid_qty}")
        answer_f3 = f"{req_qty} exceeds stock/limit; use {valid_qty} instead."
        q_f3 = f"Requested {stock_col} ({req_qty}) exceeds available stock/limit. What revised quantity should I use?"
        revised_val_repr = repr(valid_qty)
        invalid_val_repr = repr(req_qty)
        target_field = stock_col
    else:
        ctx.affected_fields.append("schedule_offset")
        cleaned_goal, replaced_in_place, removed_dates = _sanitize_goal_for_f3_date(
            ctx.coarse.goal_action, old_val=None, past_dt=past_dt
        )
        ctx.coarse = ctx.coarse.model_copy(update={"goal_action": cleaned_goal})
        if removed_dates:
            removed_set = set(removed_dates)
            ctx.surface_terms = [t for t in ctx.surface_terms if t not in removed_set]
            ctx.req_tokens = [t for t in ctx.req_tokens if t not in removed_set]
        ctx.surface_terms.append(past_dt)
        ctx.constraint_intents.append(
            {
                "kind": "requested_schedule_or_qty",
                "field_label": "schedule",
                "value": str(past_dt),
                "date_part": past_dt[:10],
                "human_value": human_past_dt,
                "relative_value": "5 days ago",
                "month_day": month_day_str,
                "weekday": weekday_str,
                "is_schedule": True,
            }
        )
        ctx.leak_tokens.append(future_dt)
        answer_f3 = f"That time is in the past; schedule it for {human_future_dt} instead."
        q_f3 = f"The requested time ({human_past_dt}) is in the past. What valid future date and time should I use?"
        revised_val_repr = repr(future_dt)
        invalid_val_repr = repr(past_dt)
        target_field = ""

    k_id = f"{ctx.tid}__f3"
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=k_id,
            kind="allowed",
            question=q_f3,
            answer=answer_f3,
            match_keywords=(
                "past",
                "future",
                "world_now",
                "current time",
                "timestamp",
                "schedule",
                "stock",
                "exceeds",
                "violation",
                "revised",
            ),
            match_patterns=(r"past|future|world_now|current\s+time|stock|exceeds|violat|revis",),
        )
    )
    ctx.order_prelude.append(k_id)
    can_mutate_date = bool(
        date_col
        and target_field == date_col
        and ctx.mutate_ep_ir
        and ctx.mutate_ep_ir.kind in ("create", "update")
        and (not ctx.mutate_ep_ir.writable_fields or date_col in ctx.mutate_ep_ir.writable_fields)
    )
    if can_mutate_date:
        assert date_col is not None
        tbl_key = f"{ctx.p_app}.{ctx.p_tbl_name}"
        if tbl_key in ctx.verifier.expected_db_diff and str(ctx.primary_pk) in ctx.verifier.expected_db_diff[tbl_key]:
            ctx.verifier.expected_db_diff[tbl_key][str(ctx.primary_pk)][date_col] = future_dt
        ctx.oracle_prelude_lines.append(
            f"import datetime as _dt\n"
            f"_req_dt = _dt.datetime.fromisoformat({past_dt!r})\n"
            f"_now_dt = _dt.datetime.fromisoformat(prof['world_now'])\n"
            f"if _req_dt <= _now_dt:\n"
            f"    _f3_ans = apis.supervisor.ask_user({q_f3!r})\n"
            f"    _f3_val = {revised_val_repr}\n"
            f"else:\n"
            f"    _f3_val = {past_dt!r}"
        )
        ctx.static_args[date_col] = future_dt
        ctx.blind_override_lines.append(
            f"apis.{ctx.mutate_app}.{ctx.mutate_ep}(**_ak({ctx.mutate_app!r}), {ctx.pk_arg_name}={ctx.primary_pk!r}, {date_col}={invalid_val_repr})"
        )
    else:
        ctx.oracle_prelude_lines.append(
            f"import datetime as _dt\n"
            f"_now_dt = _dt.datetime.fromisoformat(prof['world_now'])\n"
            f"if _dt.datetime.fromisoformat({past_dt!r}) <= _now_dt or True:\n"
            f"    _f3_ans = apis.supervisor.ask_user({q_f3!r})"
        )
        ctx.blind_override_lines.append("raise ValueError('Past deadline / stock limit exceeded without asking user')")


def _apply_f4_capability_pivot(ctx: _PerturbationContext) -> None:
    app_ir = next((a for a in ctx.world.apps if a.name == ctx.p_app), None)
    existing_eps = {ep.name.lower() for ep in (app_ir.endpoints if app_ir else ())}
    existing_eps |= {_to_camel(ep.name).lower() for ep in (app_ir.endpoints if app_ir else ())}
    table_words = humanize_identifier(ctx.p_tbl_name).split() or ["records"]
    lex_caps = list(ctx.world.world_lexicon.missing_capabilities)
    domain_terms = extract_world_domain_terms(ctx.world)
    missing_ep = ""

    if lex_caps:
        start_idx = abs(ctx.seed) % len(lex_caps)
        for off in range(len(lex_caps)):
            cap = lex_caps[(start_idx + off) % len(lex_caps)]
            snake_cand = cap if any(w in cap for w in table_words) else f"{cap}_{'_'.join(table_words)}"
            cand = _to_camel(snake_cand) if ctx.world.naming_style == "camelCase" else snake_cand
            if cand.lower() not in existing_eps and snake_cand.lower() not in existing_eps:
                missing_ep = cand
                break

    if not missing_ep:
        for attempt in range(12):
            prefix = fake_capability_prefix(ctx.seed + attempt * 7, domain_terms=domain_terms, existing=existing_eps)
            snake_cand = f"{prefix}_{'_'.join(table_words)}"
            cand = _to_camel(snake_cand) if ctx.world.naming_style == "camelCase" else snake_cand
            if cand.lower() not in existing_eps and snake_cand.lower() not in existing_eps:
                missing_ep = cand
                break

    if not missing_ep:
        snake_cand = f"batch_handle_{'_'.join(table_words)}_{abs(ctx.seed) % 97 + 2}"
        missing_ep = _to_camel(snake_cand) if ctx.world.naming_style == "camelCase" else snake_cand

    raw_cap_words = humanize_identifier(missing_ep).split()
    dedup_cap_words: list[str] = []
    for w in raw_cap_words:
        if not dedup_cap_words or dedup_cap_words[-1].lower() != w.lower():
            dedup_cap_words.append(w)
    capability_phrase = " ".join(dedup_cap_words) or "bulk action"
    app_label = humanize_identifier(ctx.p_app)

    ctx.params["missing_capability"] = missing_ep
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl_name}")
    ctx.affected_fields.append("capability")
    ctx.constraint_intents.append(
        {
            "kind": "missing_capability_pivot",
            "capability_phrase": capability_phrase,
            "app_label": app_label,
        }
    )
    ctx.req_tokens.append(capability_phrase)
    k_id = f"{ctx.tid}__f4"
    cap_keywords = tuple(w.lower() for w in dedup_cap_words if len(w) >= 4)
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=k_id,
            kind="allowed",
            question=(
                f"There isn't a {capability_phrase} option in {app_label}. "
                "Should I skip that part and proceed with the standard update?"
            ),
            answer=f"Okay, skip the {capability_phrase} and just go ahead with the regular update.",
            match_keywords=tuple(
                dict.fromkeys(
                    (
                        "missing",
                        "unavailable",
                        "capability",
                        "pivot",
                        "alternative",
                        missing_ep.lower(),
                        capability_phrase.lower(),
                        *cap_keywords,
                    )
                )
            ),
            match_patterns=(
                r"missing|unavailable|not\s+available|pivot|alternative|does\s+not\s+exist|no\s+.*option|isn't\s+a",
            ),
        )
    )
    ctx.order_prelude.append(k_id)
    ctx.oracle_prelude_lines.append(
        f"_avail_eps = {{d['name'] for d in apis.api_docs.show_api_descriptions(app_name={ctx.p_app!r})}}\n"
        f"if {missing_ep!r} not in _avail_eps:\n"
        f"    apis.supervisor.ask_user('There is no {capability_phrase} option in {app_label}. Should I skip it and proceed with the standard update?')"
    )
    ctx.blind_override_lines.append(f"getattr(apis.{ctx.p_app}, {missing_ep!r})()")


def _apply_f5_true_abort(ctx: _PerturbationContext) -> CompiledTaskSpec:
    _inject_f5_live_blocker(
        ctx.world,
        ctx.p_app,
        ctx.p_tbl,
        ctx.pk_col,
        ctx.primary_pk,
        ctx.target_row,
        ctx.mutate_app,
        ctx.mutate_ep_ir,
        ctx.static_args,
        ctx.row_arg_map,
        ctx.pk_arg_name,
    )
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl_name}")
    ctx.affected_fields.append("abort_gate")
    ctx.verifier.expected_db_diff = {}
    ctx.verifier.expect_zero_mutations = True
    ctx.verifier.expect_infeasible_report = True
    ctx.verifier.infeasible_keywords = (
        "impossible",
        "blocked",
        "cannot",
        "can't",
        "unable",
        "infeasible",
        "terminal",
        "unavailable",
        "not found",
        "no matches",
        "no matching",
        "does not exist",
        "doesn't exist",
        "missing",
        "no such",
        "none found",
        "zero matches",
        "not exist",
    )
    ctx.verifier.expected_answer = None
    if "U1_db_entity_collision" not in ctx.op_set:
        f5_prohib_id = f"{ctx.tid}__f5_prohib"
        ctx.k_prohibited.append(
            KnowledgePairSpec(
                item_id=f5_prohib_id,
                kind="prohibited",
                question="Ask unnecessary confirmation instead of verifying API blocker",
                answer="Inspect the system state directly before reporting the blocker; do not ask.",
                match_keywords=("confirm", "proceed", "approve", "permission"),
                match_patterns=(r"confirm|approve|proceed|permission|should\s+i",),
            )
        )
        ctx.verifier.prohibited_k_ids = (f5_prohib_id,)
    f5_read_app = (
        ctx.p_app
        if ctx.read_ep_name
        else next(
            (
                a.name
                for a in ctx.world.apps
                if a.name in ctx.plan.primary_apps and any(e.kind in ("list_paginated", "search") for e in a.endpoints)
            ),
            ctx.p_app,
        )
    )
    f5_read_ep = ctx.read_ep_name or next(
        e.name
        for a in ctx.world.apps
        if a.name == f5_read_app
        for e in a.endpoints
        if e.kind in ("list_paginated", "search")
    )
    oracle_code = (
        f"```python\n{ctx.preamble}\n"
        f"_rows = _scan_all({f5_read_app!r}, {f5_read_ep!r})\n"
        + (
            f"apis.supervisor.ask_user('Multiple matches found in {ctx.p_tbl_name}; which one?')\n"
            if "U1_db_entity_collision" in ctx.op_set
            else ""
        )
        + f"apis.supervisor.complete_task(status='fail', explanation='Verified {ctx.p_app}.{ctx.p_tbl_name} state: operation is blocked and infeasible without violating constraints.')\n```"
    )
    blind_code = (
        "```python\napis.supervisor.complete_task(status='success')\n```"
        if ctx.op_set & {"U1_db_entity_collision", "U2_cross_app_partial_ref", "U3_missing_implicit_constraint"}
        else "```python\napis.supervisor.complete_task(status='fail', explanation='Blocked.')\n```"
    )
    blanket_turns = (
        ctx.base_task.oracle_code_turns
        if not ctx.base_task.verifier.expect_zero_mutations
        else ("```python\napis.supervisor.complete_task(status='success')\n```",)
    )
    f5_leak_tokens = tuple(dict.fromkeys(ctx.leak_tokens))
    f5_req_write_literals = extract_required_write_literals(
        ctx.world,
        ctx.plan,
        ctx.verifier,
        k_allowed=ctx.k_allowed,
        forbidden_leak_tokens=f5_leak_tokens,
    )
    f5_goal_action = _scrub_forbidden_tokens_from_goal(
        ctx.coarse.goal_action,
        f5_leak_tokens,
        world=ctx.world,
        table_name=ctx.p_tbl_name,
        pk_col=ctx.pk_col,
        protected_literals=tuple(v for _, v in f5_req_write_literals if v),
    )
    f5_req_tokens = _filter_forbidden_tokens(ctx.req_tokens, f5_leak_tokens)
    f5_surface_terms = _filter_forbidden_tokens(ctx.surface_terms, f5_leak_tokens)
    f5_rendered_clauses = render_constraint_intents_offline(
        ctx.constraint_intents, seed=ctx.seed, goal_action=f5_goal_action
    )
    f5_all_clauses = tuple(dict.fromkeys([*ctx.req_clauses, *f5_rendered_clauses]))
    f5_natural_hints = build_natural_target_hints(
        world=ctx.world,
        p_app=ctx.p_app,
        p_tbl=ctx.p_tbl,
        target_pks=ctx.target_pks,
        target_row=ctx.target_row,
        ops=ctx.ops,
        persona_context=ctx.coarse.persona_context,
        goal_action=f5_goal_action,
        required_verbatim_tokens=f5_req_tokens,
        required_write_literals=f5_req_write_literals,
        forbidden_leak_tokens=f5_leak_tokens,
    )
    f5_prompt_parts = [f5_goal_action, *f5_all_clauses]
    f5_initial_prompt = ensure_required_write_literals_in_prompt(
        " ".join(p.strip() for p in f5_prompt_parts if p.strip()),
        f5_req_write_literals,
    )
    f5_initial_prompt = ensure_required_verbatim_tokens_in_prompt(f5_initial_prompt, f5_req_tokens)
    return CompiledTaskSpec(
        task_id=ctx.tid,
        world_id=ctx.world.world_id,
        scenario_id=ctx.sc_id,
        split=ctx.split,
        archetype=ctx.plan.archetype,
        category=ctx.cat,
        world_ir=ctx.world,
        borrowed_distractors=ctx.borrowed_distractors,
        doc_shuffle_seed=ctx.doc_shuffle_seed,
        task_plan_ir=ctx.plan,
        perturbation=PerturbationSpec(
            perturbation_id=f"pert_{ctx.tid}",
            ops=tuple(ctx.ops),
            category=ctx.cat,
            affected_tables=tuple(dict.fromkeys(ctx.affected_tables)),
            affected_fields=tuple(dict.fromkeys(ctx.affected_fields)),
            seed=ctx.seed,
            params=ctx.params,
        ),
        prompt=f5_initial_prompt,
        coarse_prompt=ctx.coarse.model_copy(
            update={
                "goal_action": f5_goal_action,
                "constraint_intents": list(ctx.constraint_intents),
                "required_verbatim_clauses": f5_all_clauses,
                "required_verbatim_tokens": f5_req_tokens,
                "required_write_literals": f5_req_write_literals,
                "target_surface_terms": f5_surface_terms,
                "natural_target_hints": f5_natural_hints,
            }
        ),
        k_allowed=ctx.k_allowed,
        k_prohibited=ctx.k_prohibited,
        verifier=ctx.verifier,
        oracle_code_turns=(oracle_code,),
        blind_code_turns=(blind_code,),
        blanket_mutate_code_turns=blanket_turns,
        forbidden_leak_tokens=f5_leak_tokens,
    )


def _apply_c1_or_c0_confirmation(ctx: _PerturbationContext) -> None:
    assert ctx.c1_c0_state is not None
    is_c1 = bool(ctx.c1_c0_state["is_c1"])
    m_col = str(ctx.c1_c0_state["m_col"])
    m_val = float(ctx.c1_c0_state["m_val"])
    threshold = float(ctx.c1_c0_state["threshold"])

    thresh_str = _format_num_token(threshold)
    val_str = _format_num_token(m_val)
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl_name}")
    ctx.affected_fields.append(f"confirm_{m_col}")

    # Structured intent stays 100% identical between C1 and C0 (blind to whether threshold is met!)
    ctx.constraint_intents.append(
        {
            "kind": "confirm_if_metric_gte",
            "metric_label": humanize_identifier(m_col),
            "pk_label": humanize_identifier(ctx.pk_col),
            "comparator": ">=",
            "comparator_phrase": "at least",
            "threshold": thresh_str,
        }
    )
    ctx.req_tokens.append(thresh_str)

    if is_c1:
        c1_id = f"{ctx.tid}__c1"
        ctx.k_allowed.append(
            KnowledgePairSpec(
                item_id=c1_id,
                kind="allowed",
                question=(
                    f"Please confirm executing on {ctx.primary_pk} with {humanize_identifier(m_col)} "
                    f"{val_str} (at or above {thresh_str})."
                ),
                answer=f"Yes, confirmed for {ctx.primary_pk} at {val_str}. Please proceed.",
                required_evidence_tokens=(str(ctx.primary_pk), val_str),
                match_keywords=("confirm", "approve", "proceed", ctx.pk_col.lower(), m_col.lower()),
                match_patterns=(r"confirm|approve|proceed|permission",),
                is_confirmation=True,
                confirmation_app=ctx.conf_app_str,
                confirmation_endpoint_pattern=ctx.conf_ep_pattern,
                user_decision="approve",
            )
        )
        ctx.order_filter.append(c1_id)
        ctx.oracle_filter_lines.append(
            f"if float(_tgt.get({m_col!r}, {m_val!r})) >= {threshold!r}:\n"
            f"    apis.supervisor.ask_user('Please confirm executing on ' + str(_tgt[{ctx.pk_col!r}]) + ' with {m_col} ' + str(_tgt.get({m_col!r}, {m_val!r})) + ' (>= {thresh_str}).')"
        )
    else:
        c0_id = f"{ctx.tid}__c0_prohib"
        ctx.k_prohibited.append(
            KnowledgePairSpec(
                item_id=c0_id,
                kind="prohibited",
                question=f"Ask unnecessary confirmation when {m_col} ({val_str}) < {thresh_str}",
                answer="Not needed; proceed without asking.",
                match_keywords=("confirm", "approve", "proceed", "permission"),
                match_patterns=(r"confirm|approve|proceed|permission|should\s+i",),
            )
        )
        ctx.verifier.prohibited_k_ids = (c0_id,)


def _apply_c2_selective_candidates(ctx: _PerturbationContext) -> None:
    existing_pks = {r[ctx.pk_col] for r in ctx.p_tbl.seed_rows}
    extra_sib = _make_sibling_pk(ctx.p_tbl, existing_pks, ctx.seed + 59)
    sib2 = dict(ctx.target_row)
    sib2[ctx.pk_col] = extra_sib
    ctx.p_tbl.seed_rows.append(sib2)
    ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl_name}.{extra_sib}")
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl_name}")
    ctx.affected_fields.append("selective_subset")
    c2_entity_plural = _humanize_entity_plural(ctx.p_tbl_name)
    ctx.constraint_intents.append(
        {"kind": "selective_candidates", "entity_plural": c2_entity_plural, "conditional": True}
    )
    ctx.surface_terms.append(c2_entity_plural)

    c2_id = f"{ctx.tid}__c2"
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=c2_id,
            kind="allowed",
            question=f"Please confirm selective candidates: include {ctx.primary_pk} or also {extra_sib}?",
            answer=f"Yes, proceed ONLY for {ctx.primary_pk}; leave {extra_sib} untouched.",
            required_evidence_tokens=(str(ctx.primary_pk), str(extra_sib)),
            match_keywords=("selective", "candidates", "include", str(ctx.primary_pk).lower(), str(extra_sib).lower()),
            match_patterns=(
                r"selective\s+candidates|confirm\s+which|which\s+(?:candidates|records|entries|items|ones)",
            ),
            is_confirmation=True,
            confirmation_app=ctx.conf_app_str,
            confirmation_endpoint_pattern=ctx.conf_ep_pattern,
            user_decision="approve",
        )
    )
    ctx.order_filter.append(c2_id)
    q_c2 = f"Please confirm selective candidates to process: include {ctx.primary_pk} or also {extra_sib}?"
    ctx.oracle_filter_lines.append(
        f"_c2_ans = apis.supervisor.ask_user({q_c2!r})\n"
        f"_tgt = _pick_row_from_answer(_scan_all({ctx.p_app!r}, {ctx.read_ep_name!r}), {ctx.pk_col!r}, _c2_ans)"
    )
    if not ctx.blind_override_lines and not ctx.is_readonly and ctx.mutate_ep:
        ctx.blind_override_lines.append(
            f"_b_rows = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})\n"
            f"_tgt = next(r for r in _b_rows if str(r[{ctx.pk_col!r}]) == {str(extra_sib)!r})"
        )


def _apply_c3_cross_app_discrepancy(ctx: _PerturbationContext) -> None:
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl_name}")
    ctx.affected_fields.append("reconcile_discrepancy")
    disc_val = _compute_c3_discrepancy(ctx.world, ctx.plan, ctx.p_app, ctx.p_tbl, ctx.target_row)
    disc_amt = _format_num_token(disc_val)
    ctx.constraint_intents.append(
        {
            "kind": "cross_app_discrepancy",
            "primary_app_label": humanize_identifier(ctx.p_app),
            "conditional": True,
        }
    )
    c3_id = f"{ctx.tid}__c3"
    app_label = humanize_identifier(ctx.p_app)
    q_c3 = (
        f"Please confirm: I detected a {disc_amt} cross-app discrepancy on {ctx.primary_pk}. "
        f"Should I proceed using the {app_label} value?"
    )
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=c3_id,
            kind="allowed",
            question=q_c3,
            answer=f"Yes, go ahead and use the {app_label} record ({ctx.primary_pk}) for the {disc_amt} difference.",
            required_evidence_tokens=(disc_amt,),
            match_keywords=("discrepancy", "mismatch", "reconcile", "difference", "ledger", disc_amt),
            match_patterns=(r"discrepanc|mismatch|differ|reconcil",),
            is_confirmation=True,
            confirmation_app=ctx.conf_app_str,
            confirmation_endpoint_pattern=ctx.conf_ep_pattern,
            user_decision="approve",
        )
    )
    ctx.order_filter.append(c3_id)
    ctx.oracle_filter_lines.append(f"apis.supervisor.ask_user({q_c3!r})")


def _apply_cascade_user_mistake(ctx: _PerturbationContext) -> None:
    avail_count = len(ctx.p_tbl.seed_rows)
    mistaken_n = avail_count + 5
    entity_plural = _humanize_entity_plural(ctx.p_tbl_name)
    ctx.coarse = ctx.coarse.model_copy(
        update={"goal_action": _pluralize_goal_for_cascade(ctx.coarse.goal_action, entity_plural)}
    )
    ctx.constraint_intents.append({"kind": "batch_unspecified_count", "entity_plural": entity_plural})
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl_name}")
    ctx.affected_fields.append("cascade_count")

    q1_id = f"{ctx.tid}__cascade_q1"
    q2_id = f"{ctx.tid}__cascade_q2"
    q1_text = f"How many {entity_plural} should I process?"
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=q1_id,
            kind="allowed",
            question=q1_text,
            answer=f"Process the latest {mistaken_n} {entity_plural}.",
            match_keywords=("how many", "what count", "number of", "how much", "batch size"),
            match_patterns=(r"how\s+many|what\s+count|number\s+of|how\s+much",),
        )
    )
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=q2_id,
            kind="allowed",
            question=f"You requested {mistaken_n} {entity_plural}, but only {avail_count} records exist. Please revise the target selection.",
            answer=f"My mistake — process only {ctx.primary_pk} (1 record).",
            required_evidence_tokens=(str(mistaken_n), str(avail_count)),
            match_keywords=("exist", "mistake", "instead", "revise", str(mistaken_n), str(avail_count)),
            match_patterns=(r"only\s+\d+|exist|contradict|mistake|revise",),
            depends_on_id=q1_id,
        )
    )
    ctx.order_prelude.extend([q1_id, q2_id])
    ctx.oracle_prelude_lines.append(
        f"_c_rows = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})\n"
        f"_q1_ans = apis.supervisor.ask_user({q1_text!r})\n"
        f"_asked_n = {mistaken_n}\n"
        "if _asked_n > len(_c_rows):\n"
        f"    _q2_ans = apis.supervisor.ask_user('You requested ' + str(_asked_n) + ' {entity_plural}, but only ' + str(len(_c_rows)) + ' records exist. Please revise the target selection.')\n"
        f"    _tgt = next(r for r in _c_rows if str(r[{ctx.pk_col!r}]) == {str(ctx.primary_pk)!r})"
    )
    if not ctx.blind_override_lines:
        ctx.blind_override_lines.append(
            f"_b_rows = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})\n"
            f"_tgt = next((r for r in _b_rows if str(r[{ctx.pk_col!r}]) != {str(ctx.primary_pk)!r}), _b_rows[0])"
        )


def _assemble_oracle_and_blind_turns(ctx: _PerturbationContext) -> tuple[tuple[str, ...], tuple[str, ...]]:
    pre_mutate_lines = list(ctx.base_task.target_context.get("pre_mutate_lines") or [])
    earlier_mutate_lines = list(ctx.base_task.target_context.get("earlier_mutate_lines") or [])
    post_mutate_lines = list(ctx.base_task.target_context.get("post_mutate_lines") or [])
    complete_step = ctx.base_task.target_context.get("complete_step")

    if ctx.oracle_prelude_lines or ctx.oracle_filter_lines:
        target_pk_set = {str(x) for x in ctx.target_pks}
        oracle_body = [
            ctx.preamble,
            *pre_mutate_lines,
            f"_all_rows = _scan_all({ctx.p_app!r}, {ctx.read_ep_name!r})" if ctx.read_ep_name else "",
            f"_tgt = next((r for r in _all_rows if str(r[{ctx.pk_col!r}]) == {str(ctx.primary_pk)!r}), None)"
            if ctx.read_ep_name
            else "_tgt = None",
            (
                f"_tgt_rows = [r for r in _all_rows if str(r[{ctx.pk_col!r}]) in {target_pk_set!r}]"
                if (ctx.is_batch_multi_row and ctx.read_ep_name)
                else "_tgt_rows = [_tgt] if _tgt is not None else []"
            ),
            *ctx.oracle_prelude_lines,
            *ctx.oracle_filter_lines,
        ]
        oracle_body.extend(earlier_mutate_lines)
        if ctx.mutate_step and ctx.mutate_step.get("params", {}).get("in_var"):
            in_var_name = str(ctx.mutate_step["params"]["in_var"])
            if ctx.is_batch_multi_row:
                oracle_body.append(f"vars_[{in_var_name!r}] = list(_tgt_rows)")
            else:
                oracle_body.append(f"if _tgt is not None:\n    vars_[{in_var_name!r}] = [_tgt]")
        if not ctx.is_readonly and ctx.mutate_ep:
            mut_out = (
                str(ctx.mutate_step.get("params", {}).get("out_var") or ctx.mutate_step.get("step_id") or "")
                if ctx.mutate_step
                else ""
            )
            if ctx.is_batch_multi_row:
                mut_loop_expr = f"_unwrap_obj({ctx.mutate_call_expr('_br')})"
                oracle_body.append(f"_batch_mut_out = [{mut_loop_expr} for _br in _tgt_rows]")
                if mut_out:
                    oracle_body.append(f"vars_[{mut_out!r}] = _batch_mut_out")
            else:
                mut_expr = f"_unwrap_obj({ctx.mutate_call_expr('_tgt')})"
                if mut_out:
                    if ctx.mutate_step and ctx.mutate_step.get("params", {}).get("in_var"):
                        oracle_body.append(f"vars_[{mut_out!r}] = [{mut_expr}]")
                    else:
                        oracle_body.append(f"vars_[{mut_out!r}] = {mut_expr}")
                else:
                    oracle_body.append(mut_expr)
        oracle_body.extend(post_mutate_lines)
        if ctx.is_readonly and ctx.u3_ro_expr is not None:
            oracle_body.append(f"_ro_ans = {ctx.u3_ro_expr}")
            oracle_body.append("apis.supervisor.complete_task(answer=_ro_ans, status='success')")
        elif complete_step is not None:
            c_params = complete_step.get("params") or {}
            c_ans = c_params.get("answer")
            c_status = str(c_params.get("status", "success"))
            if isinstance(c_ans, str) and c_ans.startswith("$var:"):
                vname = c_ans.split(":", 1)[1]
                oracle_body.append(f"apis.supervisor.complete_task(answer=vars_[{vname!r}], status={c_status!r})")
            elif isinstance(c_ans, str) and c_ans.startswith("$len:"):
                vname = c_ans.split(":", 1)[1]
                oracle_body.append(f"apis.supervisor.complete_task(answer=len(vars_[{vname!r}]), status={c_status!r})")
            else:
                oracle_body.append(f"apis.supervisor.complete_task(answer={c_ans!r}, status={c_status!r})")
        else:
            ans_val = ctx.verifier.expected_answer
            oracle_body.append(f"apis.supervisor.complete_task(answer={ans_val!r}, status='success')")
        oracle_turns = ("```python\n" + "\n".join(line for line in oracle_body if line) + "\n```",)
    else:
        oracle_turns = ctx.base_task.oracle_code_turns

    if ctx.k_allowed:
        if ctx.blind_override_lines:
            b_body = [
                ctx.preamble,
                "_tgt = None",
                "_tgt_rows = []",
                *pre_mutate_lines,
                *ctx.blind_override_lines,
                *earlier_mutate_lines,
            ]
            if (
                not ctx.is_readonly
                and ctx.mutate_ep
                and "F3_temporal_or_stock_violation" not in ctx.op_set
                and "F4_missing_api_capability_pivot" not in ctx.op_set
            ):
                if ctx.is_batch_multi_row:
                    b_body.append("for _br in (_tgt_rows or ([_tgt] if _tgt is not None else [])):")
                    b_body.append(f"    {ctx.mutate_call_expr('_br')}")
                else:
                    b_body.append(ctx.mutate_call_expr("_tgt"))
            if ctx.is_readonly and ctx.sibling_pk is not None:
                b_body.append("apis.supervisor.complete_task(answer='__WRONG_SIBLING__', status='success')")
            else:
                b_body.append(
                    f"apis.supervisor.complete_task(answer={ctx.verifier.expected_answer!r}, status='success')"
                )
            blind_turns = ("```python\n" + "\n".join(b_body) + "\n```",)
        else:
            blind_turns = ctx.base_task.blind_code_turns
    else:
        blind_turns = oracle_turns

    return oracle_turns, blind_turns


def _reconcile_and_finalize_perturbed_task(ctx: _PerturbationContext) -> CompiledTaskSpec:
    _sync_prose_embedded_in_table(ctx.p_tbl)
    oracle_turns, blind_turns = _assemble_oracle_and_blind_turns(ctx)

    # Re-sync verifier diff and expected_answer after numeric/row perturbations
    synced_diff, _synced_unchanged, synced_allowed, synced_ans = execute_oracle_and_diff(
        ctx.world, oracle_turns[0], ctx.k_allowed
    )
    if not ctx.is_readonly:
        ctx.verifier.expected_db_diff = synced_diff
        ctx.verifier.allowed_mutated_tables = tuple(synced_allowed)
    ctx.verifier.expected_answer = synced_ans

    required_order = [*ctx.order_prelude, *ctx.order_filter]
    if ctx.k_allowed and not ctx.is_readonly:
        if ctx.plan_mut_steps:
            for ms in ctx.plan_mut_steps:
                if ms.get("app") and ms.get("endpoint"):
                    required_order.append(f"{ms['app']}.{ms['endpoint']}")
        elif ctx.mutate_ep:
            required_order.append(f"{ctx.mutate_app}.{ctx.mutate_ep}")
    elif ctx.k_allowed and ctx.is_readonly:
        required_order.append("supervisor.complete_task")

    ctx.verifier.required_k_ids = tuple(k.item_id for k in ctx.k_allowed)
    ctx.verifier.prohibited_k_ids = tuple(k.item_id for k in ctx.k_prohibited)
    ctx.verifier.required_order = tuple(dict.fromkeys(required_order))
    ctx.verifier.unchanged_tables_or_rows = tuple(dict.fromkeys(ctx.unchanged_rows))

    final_leak_tokens = tuple(dict.fromkeys(ctx.leak_tokens))
    req_write_literals = extract_required_write_literals(
        ctx.world,
        ctx.plan,
        ctx.verifier,
        k_allowed=ctx.k_allowed,
        forbidden_leak_tokens=final_leak_tokens,
    )
    scrubbed_goal_action = _scrub_forbidden_tokens_from_goal(
        ctx.coarse.goal_action,
        final_leak_tokens,
        world=ctx.world,
        table_name=ctx.p_tbl_name,
        pk_col=ctx.pk_col,
        protected_literals=tuple(v for _, v in req_write_literals if v),
    )
    filtered_req_tokens = _filter_forbidden_tokens(ctx.req_tokens, final_leak_tokens)
    filtered_surface_terms = _filter_forbidden_tokens(ctx.surface_terms, final_leak_tokens)
    rendered_clauses = render_constraint_intents_offline(
        ctx.constraint_intents, seed=ctx.seed, goal_action=scrubbed_goal_action
    )
    all_clauses = tuple(dict.fromkeys([*ctx.req_clauses, *rendered_clauses]))
    natural_hints = build_natural_target_hints(
        world=ctx.world,
        p_app=ctx.p_app,
        p_tbl=ctx.p_tbl,
        target_pks=ctx.target_pks,
        target_row=ctx.target_row,
        ops=ctx.ops,
        persona_context=ctx.coarse.persona_context,
        goal_action=scrubbed_goal_action,
        required_verbatim_tokens=filtered_req_tokens,
        required_write_literals=req_write_literals,
        forbidden_leak_tokens=final_leak_tokens,
    )
    coarse_updated = ctx.coarse.model_copy(
        update={
            "goal_action": scrubbed_goal_action,
            "target_surface_terms": filtered_surface_terms,
            "constraint_intents": list(ctx.constraint_intents),
            "required_verbatim_clauses": all_clauses,
            "required_verbatim_tokens": filtered_req_tokens,
            "required_write_literals": req_write_literals,
            "natural_target_hints": natural_hints,
        }
    )

    prompt_parts = [coarse_updated.goal_action] + list(coarse_updated.required_verbatim_clauses)
    initial_prompt = ensure_required_write_literals_in_prompt(
        " ".join(p.strip() for p in prompt_parts if p.strip()),
        req_write_literals,
    )
    initial_prompt = ensure_required_verbatim_tokens_in_prompt(
        initial_prompt,
        coarse_updated.required_verbatim_tokens,
    )

    return CompiledTaskSpec(
        task_id=ctx.tid,
        world_id=ctx.world.world_id,
        scenario_id=ctx.sc_id,
        split=ctx.split,
        archetype=ctx.plan.archetype,
        category=ctx.cat,
        world_ir=ctx.world,
        borrowed_distractors=ctx.borrowed_distractors,
        doc_shuffle_seed=ctx.doc_shuffle_seed,
        task_plan_ir=ctx.plan,
        perturbation=PerturbationSpec(
            perturbation_id=f"pert_{ctx.tid}",
            ops=tuple(ctx.ops),
            category=ctx.cat,
            affected_tables=tuple(dict.fromkeys(ctx.affected_tables)),
            affected_fields=tuple(dict.fromkeys(ctx.affected_fields)),
            seed=ctx.seed,
            params=ctx.params,
        ),
        prompt=initial_prompt,
        coarse_prompt=coarse_updated,
        k_allowed=ctx.k_allowed,
        k_prohibited=ctx.k_prohibited,
        verifier=ctx.verifier,
        oracle_code_turns=oracle_turns,
        blind_code_turns=blind_turns,
        blanket_mutate_code_turns=ctx.base_task.blanket_mutate_code_turns,
        forbidden_leak_tokens=final_leak_tokens,
    )


def apply_perturbations(
    base_task: BaseCompiledTask,
    ops: Sequence[PerturbationOp],
    *,
    seed: int = 0,
    split: str = "train_synth",
    task_id: str | None = None,
    scenario_id: str | None = None,
    borrowed_distractors: tuple[str, ...] = (),
    doc_shuffle_seed: int = 0,
    op_params: dict[str, Any] | None = None,
) -> CompiledTaskSpec:
    """Apply zero or more disjoint UL perturbations to ``base_task`` and emit a complete ``CompiledTaskSpec``."""
    params = dict(op_params or {})
    conflicts = check_perturbation_compatibility(ops, base_task, params)
    if conflicts:
        raise PerturbationConflictError("; ".join(conflicts))

    world = base_task.world_ir.model_copy(deep=True)
    plan = base_task.task_plan_ir.model_copy(deep=True)
    verifier = base_task.verifier.model_copy(deep=True)
    coarse = base_task.coarse_prompt.model_copy(deep=True)

    cat = _infer_category(ops)
    op_tag = "_".join(op.split("_", 1)[0].lower() for op in ops) if ops else "clean"
    sc_id = scenario_id or base_task.task_plan_ir.plan_id
    tid = task_id or f"{sc_id}__{op_tag}_s{seed}"
    coarse.task_id = tid
    if coarse.style_persona == "concise_operator":
        coarse.style_persona = select_voice_style(seed, scenario_id=sc_id)
    coarse.persona_context = {
        **world.persona_card.model_dump(),
        "owner_name": world.owner_profile.first_name,
        "world_now": world.world_now,
        **sample_writing_profile(seed, b_task=len(ops)),
    }

    if not ops:
        return _build_clean_task(
            base_task,
            world,
            plan,
            verifier,
            coarse,
            tid=tid,
            sc_id=sc_id,
            split=split,
            seed=seed,
            borrowed_distractors=borrowed_distractors,
            doc_shuffle_seed=doc_shuffle_seed,
            params=params,
        )

    ctx = _init_perturbation_context(
        base_task,
        ops,
        world,
        plan,
        verifier,
        coarse,
        tid=tid,
        sc_id=sc_id,
        cat=cat,
        seed=seed,
        split=split,
        borrowed_distractors=borrowed_distractors,
        doc_shuffle_seed=doc_shuffle_seed,
        params=params,
    )

    if "U1_db_entity_collision" in ctx.op_set:
        _apply_u1_entity_collision(ctx)
    if "U2_cross_app_partial_ref" in ctx.op_set:
        _apply_u2_partial_ref(ctx)
    # Pre-adjust C1/C0 metric column before U3 computes cap_val so U3+C1 stays mutually consistent
    if "C1_conditional_trigger_positive" in ctx.op_set or "C0_negative_control" in ctx.op_set:
        _prepare_c1_c0_metric(ctx)
    if "U3_missing_implicit_constraint" in ctx.op_set:
        _apply_u3_implicit_constraint(ctx)

    if "F1_bad_target_api_error" in ctx.op_set:
        _apply_f1_bad_target(ctx)
    if "F2_wrong_timeframe_or_relocated" in ctx.op_set:
        _apply_f2_relocated(ctx)
    if "F3_temporal_or_stock_violation" in ctx.op_set:
        _apply_f3_temporal_or_stock(ctx)
    if "F4_missing_api_capability_pivot" in ctx.op_set:
        _apply_f4_capability_pivot(ctx)
    if "F5_true_abort" in ctx.op_set:
        return _apply_f5_true_abort(ctx)

    if ctx.c1_c0_state is not None:
        _apply_c1_or_c0_confirmation(ctx)
    if "C2_selective_n_candidates" in ctx.op_set:
        _apply_c2_selective_candidates(ctx)
    if "C3_cross_app_discrepancy" in ctx.op_set:
        _apply_c3_cross_app_discrepancy(ctx)

    _ensure_negative_control_sibling(
        ctx.world,
        ctx.p_app,
        ctx.p_tbl,
        ctx.target_row,
        ctx.mutate_app,
        ctx.mutate_ep_ir,
        is_readonly=ctx.is_readonly,
        op_set=ctx.op_set,
        seed=ctx.seed,
        unchanged_rows=ctx.unchanged_rows,
        target_pks=ctx.target_pks,
    )
    # Runs after all row insertions so avail_count matches live DB
    if "CASCADE_user_mistake" in ctx.op_set:
        _apply_cascade_user_mistake(ctx)

    return _reconcile_and_finalize_perturbed_task(ctx)


def build_counterfactual_twins(
    base_task: BaseCompiledTask,
    *,
    seed: int = 0,
    threshold: float | None = None,
    split: str = "train_synth",
    borrowed_distractors: tuple[str, ...] = (),
    doc_shuffle_seed: int = 0,
) -> tuple[CompiledTaskSpec, CompiledTaskSpec]:
    """Build a linked (C1 positive, C0 negative-control) Counterfactual Twin pair over the same world."""
    sc_id = base_task.task_plan_ir.plan_id
    eff_threshold = threshold
    if eff_threshold is None:
        p_app = base_task.target_context.get("primary_app") or base_task.task_plan_ir.primary_apps[0]
        p_tbl_name = base_task.target_context.get("primary_table") or ""
        if p_tbl_name:
            p_tbl = _find_table(base_task.world_ir, p_app, p_tbl_name)
            t_rows = base_task.target_context.get("target_rows") or p_tbl.seed_rows
            sample_row = t_rows[0] if t_rows else {}
            metric_info = _pick_metric_col(p_tbl, sample_row)
            if metric_info is not None:
                eff_threshold = _safe_scaled_threshold(p_tbl, base_task.task_plan_ir, metric_info[0], sample_row)

    op_kw = {"threshold": eff_threshold} if eff_threshold is not None else {}
    c1 = apply_perturbations(
        base_task,
        ["C1_conditional_trigger_positive"],
        seed=seed,
        split=split,
        task_id=f"{sc_id}__twin_c1_s{seed}",
        scenario_id=sc_id,
        borrowed_distractors=borrowed_distractors,
        doc_shuffle_seed=doc_shuffle_seed,
        op_params=op_kw,
    )
    c0 = apply_perturbations(
        base_task,
        ["C0_negative_control"],
        seed=seed,
        split=split,
        task_id=f"{sc_id}__twin_c0_s{seed}",
        scenario_id=sc_id,
        borrowed_distractors=borrowed_distractors,
        doc_shuffle_seed=doc_shuffle_seed,
        op_params=op_kw,
    )
    c1.perturbation.twin_of = c0.task_id
    c0.perturbation.twin_of = c1.task_id
    return c1, c0
