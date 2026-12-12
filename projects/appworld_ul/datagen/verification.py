"""Deterministic verification of one authored task candidate against its compiled world."""

from __future__ import annotations

import functools
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from projects.appworld_ul.compiler.api_docs import UNGUARDED_READ_KINDS
from projects.appworld_ul.compiler.oracle_helpers import with_oracle_helpers
from projects.appworld_ul.compiler.runtime import (
    WorldRuntime,
    _build_supervisor_addresses,
    _build_supervisor_payment_cards,
)
from projects.appworld_ul.compiler.schema import (
    CoarsePromptSpec,
    CompiledTaskSpec,
    PerturbationSpec,
    PlanStepIR,
    TaskPlanIR,
    VerifierSpec,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import (
    build_table_map,
    check_prompt_quality_guards,
    contains_purpose_leak,
    resolve_membership_target_ref,
)
from projects.appworld_ul.datagen.blind_check import check_blind_unsolvable, find_candidate_rows
from projects.appworld_ul.datagen.record_choice import is_human_label_column, names_a_record

_EM_DASH_RE = re.compile(r"[—–]")
_IGNORED_CREATE_DEFAULT_COLS = frozenset({"createdat", "updatedat", "addedat"})
_LABEL_COL_HINTS = (
    "name",
    "title",
    "label",
    "summary",
    "subject",
    "service",
    "policy",
    "route",
    "pass",
    "item",
    "product",
)

_RAW_ISO_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?\b")


_COMPARATOR_RE = re.compile(r"(?:>=|<=|!=|==)")


_HYGIENE_BAN_RE = re.compile(
    r"\b(?:supervisor'?s?|hey\s+pls|pls\s+updat|thx|ordr|crazy\s+(?:day|morning)\s+at\s+the|"
    r"apis\.|select\s+\*|from\s+table|primary_key|foreign_key|snake_case|world_ir)\b",
    re.IGNORECASE,
)


# Slot types whose user_facts withhold a detail the agent must ask for. Chains skip the counterfactual re-run and
# the gate's ambiguity question: a chain's later rounds hold only for the secret's record.
WITHHOLDING_TYPES = frozenset({"missing_user_detail", "multi_gap", "causal_two_round", "causal_three_round"})


COUNTERFACTUAL_TYPES = frozenset({"missing_user_detail", "multi_gap"})


def _norm_col_key(key: str) -> str:
    """Normalize camelCase / snake_case column names to a comparable lowercase alphanumeric key."""
    return "".join(ch for ch in str(key or "").lower() if ch.isalnum())


def _compute_db_diff(
    before: Mapping[str, list[dict[str, Any]]],
    after: Mapping[str, list[dict[str, Any]]],
    pk_by_table: Mapping[str, str],
    *,
    create_call_args_by_table: Mapping[str, Sequence[str] | set[str]] | None = None,
    fk_cols_by_table: Mapping[str, Sequence[str] | set[str]] | None = None,
    sm_status_col_by_table: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute exact column-level expected_db_diff between two SQLite snapshots."""
    diff: dict[str, dict[str, Any]] = {}
    for ft in sorted(set(before) | set(after)):
        pkc = pk_by_table.get(ft, "")
        if not pkc:
            continue
        bmap = {str(r[pkc]): r for r in before.get(ft, []) if pkc in r}
        amap = {str(r[pkc]): r for r in after.get(ft, []) if pkc in r}
        tbl_diff: dict[str, Any] = {}
        for pk_s, brow in bmap.items():
            if pk_s not in amap:
                tbl_diff[pk_s] = {"__deleted__": True}
            elif amap[pk_s] != brow:
                changed = {k: v for k, v in amap[pk_s].items() if brow.get(k) != v}
                if changed:
                    tbl_diff[pk_s] = changed
        explicit_keys = (create_call_args_by_table or {}).get(ft)
        allowed_create_norm: set[str] | None = None
        if explicit_keys:
            allowed_create_norm = {_norm_col_key(k) for k in explicit_keys}
            allowed_create_norm.add(_norm_col_key(pkc))
            for fk in (fk_cols_by_table or {}).get(ft, ()):
                allowed_create_norm.add(_norm_col_key(fk))
            sm_col = (sm_status_col_by_table or {}).get(ft)
            if sm_col:
                allowed_create_norm.add(_norm_col_key(sm_col))
        for pk_s, arow in amap.items():
            if pk_s not in bmap:
                if allowed_create_norm is not None:
                    tbl_diff[pk_s] = {
                        k: v
                        for k, v in arow.items()
                        if _norm_col_key(k) not in _IGNORED_CREATE_DEFAULT_COLS
                        and _norm_col_key(k) in allowed_create_norm
                    }
                else:
                    tbl_diff[pk_s] = {
                        k: v for k, v in arow.items() if _norm_col_key(k) not in _IGNORED_CREATE_DEFAULT_COLS
                    }
        if tbl_diff:
            diff[ft] = tbl_diff
    return diff


def _check_turn1_hygiene(prompt: str, *, is_readonly: bool = False) -> list[str]:
    """Deterministic human-language hygiene checks for generated Turn-1 prompts."""
    errs: list[str] = []
    txt = prompt.strip()
    if len(txt) < 12:
        errs.append("turn1_prompt is too short.")
    if _RAW_ISO_RE.search(txt):
        errs.append("turn1_prompt contains raw ISO timestamp.")
    if _COMPARATOR_RE.search(txt):
        errs.append("turn1_prompt contains raw comparator (>=/<=).")
    if _EM_DASH_RE.search(txt):
        errs.append("turn1_prompt contains em-dash.")
    if _HYGIENE_BAN_RE.search(txt):
        errs.append("turn1_prompt contains banned slang/schema jargon ('supervisor', 'hey pls', 'thx', SQL).")
    if contains_purpose_leak(txt) or "<FILL" in txt or "(missing:" in txt.lower():
        errs.append("turn1_prompt contains placeholder/leak marker.")
    errs.extend(check_prompt_quality_guards(txt, is_readonly=is_readonly))
    return errs


def _token_in_text(token: str, text: str) -> bool:
    t = str(token or "").strip()
    if not t:
        return False
    return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(t.lower())}(?![A-Za-z0-9_])", text.lower()))


def _collect_db_numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _collect_db_numbers(v, out)
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        for v in obj:
            _collect_db_numbers(v, out)


def _evidence_token_in_db(tok: str, db_blob: str, db_nums: set[float]) -> bool:
    """Match evidence tokens against DB rows, supporting pipe-separated OR-aliases and currency/comma normalization."""
    t = str(tok or "").strip()
    if not t:
        return False
    if "|" in t:
        parts = [p.strip() for p in t.split("|") if p.strip()]
        return any(_evidence_token_in_db(p, db_blob, db_nums) for p in parts)
    if t.lower() in db_blob:
        return True
    cleaned = t.replace("$", "").replace(",", "").replace("%", "").strip()
    if cleaned and cleaned.lower() in db_blob:
        return True
    try:
        val = float(cleaned)
    except ValueError:
        return False
    return any(math.isclose(val, n, rel_tol=1e-4, abs_tol=1e-4) for n in db_nums)


_GENERIC_STATUS_VALUES = frozenset(
    {
        "open",
        "closed",
        "active",
        "inactive",
        "pending",
        "paused",
        "draft",
        "archived",
        "completed",
        "cancelled",
        "canceled",
        "scheduled",
        "approved",
        "denied",
        "rejected",
        "failed",
        "success",
        "true",
        "false",
        "none",
        "null",
        "high",
        "medium",
        "low",
        "urgent",
        "normal",
        "in_progress",
        "resolved",
    }
)


def _lookup_row_human_labels_for_pk(
    secret_value: str,
    before_snap: Mapping[str, Sequence[Mapping[str, Any]]],
    world_ir: WorldIR,
) -> list[str]:
    """When ``secret_value`` matches a row's PK/ID in ``before_snap``, return that row's human name/title/label values."""
    sec_norm = str(secret_value or "").strip()
    if not sec_norm:
        return []
    sec_low = sec_norm.lower()
    labels: list[str] = []
    seen_low: set[str] = set()
    for app in world_ir.apps:
        sm_status_cols = {sm.table: sm.status_column for sm in app.state_machines}
        for tbl in app.tables:
            ft = f"{app.name}.{tbl.name}"
            fk_set = {c.name for c in tbl.columns if c.foreign_key}
            prose_set = set(tbl.prose_columns) | ({tbl.prose_target_column} if tbl.prose_target_column else set())
            skip_cols = (
                {tbl.primary_key, tbl.owner_column or "", sm_status_cols.get(tbl.name, "")} | fk_set | prose_set
            )
            label_cols = [
                c.name
                for c in tbl.columns
                if c.col_type == "str"
                and not c.enum_values
                and c.name not in skip_cols
                and is_human_label_column(c.name)
            ]
            if not label_cols:
                continue
            for row in before_snap.get(ft, ()):
                pk_val = row.get(tbl.primary_key)
                if pk_val is None or str(pk_val).strip().lower() != sec_low:
                    continue
                for cn in label_cols:
                    cand = str(row.get(cn) or "").strip()
                    cand_low = cand.lower()
                    if (
                        len(cand) >= 4
                        and cand_low != sec_low
                        and cand_low not in _GENERIC_STATUS_VALUES
                        and cand_low not in seen_low
                    ):
                        seen_low.add(cand_low)
                        labels.append(cand)
    return labels


def enrich_evidence_tokens_with_labels(
    ev_toks: Sequence[str],
    before_snap: Mapping[str, Sequence[Mapping[str, Any]]],
    world_ir: WorldIR,
) -> tuple[str, ...]:
    """Attach a human name/title/label alias (`pk|label`) whenever an evidence token matches a row's raw PK."""
    pk_lookup: dict[str, tuple[str, Mapping[str, Any], Any]] = {}
    for app in world_ir.apps:
        for tbl in app.tables:
            ft = f"{app.name}.{tbl.name}"
            for row in before_snap.get(ft, ()):
                pk_val = row.get(tbl.primary_key)
                if pk_val is not None:
                    pk_lookup[str(pk_val).strip()] = (ft, row, tbl)

    out: list[str] = []
    for raw_tok in ev_toks:
        tok = str(raw_tok or "").strip()
        if not tok:
            continue
        if "|" in tok or tok not in pk_lookup:
            out.append(tok)
            continue
        _, row, tbl = pk_lookup[tok]
        fk_set = {c.name for c in tbl.columns if c.foreign_key}
        prose_set = set(tbl.prose_columns) | ({tbl.prose_target_column} if tbl.prose_target_column else set())
        skip_cols = {tbl.primary_key, tbl.owner_column or ""} | fk_set | prose_set
        label_val: str | None = None
        # Prefer explicitly named label/title/name columns first.
        for col in tbl.columns:
            if col.col_type != "str" or col.name in skip_cols:
                continue
            if any(h in col.name.lower() for h in _LABEL_COL_HINTS):
                cand = str(row.get(col.name) or "").strip()
                if 3 <= len(cand) <= 64 and cand.lower() != tok.lower() and "|" not in cand:
                    label_val = cand
                    break
        out.append(f"{tok}|{label_val}" if label_val else tok)
    return tuple(out)


_ALLOWED_TRIGGER_KINDS = frozenset(
    {
        "violated_threshold",
        "violated_status_expectation",
        "explicit_check_before_action",
        "discovered_high_impact_action",
    }
)
_ALLOWED_IMPACT_KINDS = frozenset(
    {
        "permanent_deletion",
        "bulk_mutation",
        "irreversible_transition",
        "external_transfer_or_notification",
    }
)


_ALLOWED_THRESHOLD_OPS = frozenset({"<", "<=", ">", ">="})


def _check_confirmation_trigger(
    world_ir: WorldIR,
    before_snap: Mapping[str, Sequence[Mapping[str, Any]]],
    turn1: str,
    raw_facts: Sequence[Mapping[str, Any]],
    raw_conf: Mapping[str, Any] | None,
    trigger: Mapping[str, Any] | None,
    *,
    is_neg_ctrl: bool,
    expect_abort: bool,
) -> list[str]:
    """Deterministic Python validator for structured confirmation_trigger objects (zero prose regexes)."""
    del expect_abort
    if raw_conf is None and not is_neg_ctrl:
        return []
    if not isinstance(trigger, Mapping):
        return [
            "confirmation_trigger object is required whenever confirmation_rule is present or confirmation_variant is negative_control."
        ]
    kind = str(trigger.get("kind") or "").strip()
    if kind not in _ALLOWED_TRIGGER_KINDS:
        return [f"confirmation_trigger.kind={kind!r} invalid; must be one of {sorted(_ALLOWED_TRIGGER_KINDS)}."]
    cue_in = str(trigger.get("cue_in") or "").strip()
    if cue_in not in ("turn1", "round1", "round2"):
        return [f"confirmation_trigger.cue_in={cue_in!r} must be 'turn1' or 'round1'."]
    if cue_in == "turn1":
        cue_text = turn1
    else:
        if not raw_facts or not isinstance(raw_facts[-1], Mapping):
            return [f"confirmation_trigger.cue_in={cue_in!r} requires a non-empty user_facts answer."]
        cue_text = str(raw_facts[-1].get("answer") or "")

    if kind == "explicit_check_before_action":
        if is_neg_ctrl or raw_conf is None:
            return [
                "confirmation_trigger.kind='explicit_check_before_action' is only allowed when confirmation_rule is present (not negative_control)."
            ]
        return []

    if kind == "discovered_high_impact_action":
        if is_neg_ctrl or raw_conf is None:
            return [
                "confirmation_trigger.kind='discovered_high_impact_action' is only allowed when confirmation_rule is present (not negative_control)."
            ]
        impact_kind = str(trigger.get("impact_kind") or "").strip()
        if impact_kind not in _ALLOWED_IMPACT_KINDS:
            return [
                f"confirmation_trigger.impact_kind={impact_kind!r} invalid; must be one of {sorted(_ALLOWED_IMPACT_KINDS)}."
            ]
        ev_toks = [str(x).strip() for x in (raw_conf.get("required_evidence_tokens") or ()) if str(x).strip()]
        if not ev_toks:
            return ["discovered_high_impact_action requires at least one non-empty token in confirmation_rule.required_evidence_tokens."]
        return []

    table = str(trigger.get("table") or "").strip()
    pk = str(trigger.get("pk") or "").strip()
    column = str(trigger.get("column") or "").strip()
    pk_by_table = {f"{a.name}.{t.name}": t.primary_key for a in world_ir.apps for t in a.tables}
    if table not in pk_by_table:
        # A bare table name resolves when exactly one app owns a table of that name.
        owners = [full for full in pk_by_table if full.split(".", 1)[1] == table]
        table = owners[0] if len(owners) == 1 else table
    if table not in pk_by_table:
        return [f"confirmation_trigger.table={table!r} not found in world tables (use '<app>.<table>')."]
    pkc = pk_by_table[table]
    row = next((r for r in before_snap.get(table, ()) if str(r.get(pkc, "")) == pk), None)
    if row is None:
        return [f"confirmation_trigger row pk={pk!r} not found in live table {table!r}."]
    if column not in row:
        return [f"confirmation_trigger.column={column!r} not found on row {pk!r} in {table!r}."]
    live_val = row.get(column)

    if kind == "violated_threshold":
        op = str(trigger.get("operator") or "").strip()
        if op not in _ALLOWED_THRESHOLD_OPS:
            return [f"confirmation_trigger.operator={op!r} must be one of '<', '<=', '>', '>='."]
        try:
            stated_limit = float(trigger["stated_limit"])
            declared_actual = float(trigger["actual_value"])
        except (KeyError, TypeError, ValueError):
            return ["confirmation_trigger violated_threshold requires numeric stated_limit and actual_value."]
        if isinstance(live_val, bool) or not isinstance(live_val, (int, float)):
            return [f"confirmation_trigger live column {table}.{column}={live_val!r} is not numeric."]
        live_num = float(live_val)
        if not math.isclose(live_num, declared_actual, rel_tol=1e-4, abs_tol=1e-4):
            return [
                f"confirmation_trigger.actual_value={declared_actual} does not match live DB value {live_num} at {table}[{pk}].{column}."
            ]
        cue_nums = _extract_ground_nums(cue_text)
        if not any(math.isclose(stated_limit, n, rel_tol=1e-4, abs_tol=1e-4) for n in cue_nums):
            return [f"confirmation_trigger.stated_limit={stated_limit} must appear in cue text ({cue_in})."]
        if op == "<":
            satisfied = live_num < stated_limit
        elif op == "<=":
            satisfied = live_num <= stated_limit
        elif op == ">":
            satisfied = live_num > stated_limit
        else:
            satisfied = live_num >= stated_limit
        if raw_conf is not None and satisfied:
            return [
                f"confirmation_trigger violated_threshold is NOT violated: live {live_num} {op} {stated_limit} is True."
            ]
        if is_neg_ctrl and not satisfied:
            return [
                f"negative_control violated_threshold MUST be satisfied: live {live_num} {op} {stated_limit} is False."
            ]
        return []

    # Handle violated_status_expectation trigger.
    user_believed = str(trigger.get("user_believed") or "").strip()
    declared_actual_s = str(trigger.get("actual_value") or "").strip()
    if not user_believed or not declared_actual_s:
        return ["confirmation_trigger violated_status_expectation requires non-empty user_believed and actual_value."]
    live_s = str(live_val or "").strip()
    if live_s.lower() != declared_actual_s.lower():
        return [
            f"confirmation_trigger.actual_value={declared_actual_s!r} does not match live DB value {live_s!r} at {table}[{pk}].{column}."
        ]
    if _norm_ground(user_believed) not in _norm_ground(cue_text):
        return [f"confirmation_trigger.user_believed={user_believed!r} must appear in cue text ({cue_in})."]
    if raw_conf is not None and live_s.lower() == user_believed.lower():
        return [
            f"confirmation_trigger violated_status_expectation is NOT violated: live {live_s!r} equals user_believed {user_believed!r}."
        ]
    if is_neg_ctrl and live_s.lower() != user_believed.lower():
        return [
            f"negative_control status expectation MUST be satisfied: live {live_s!r} != user_believed {user_believed!r}."
        ]
    return []


_SERVER_TS_HINTS = ("created", "updated", "added", "sent", "modified", "completed", "cancelled", "logged", "recorded")


def _norm_ground(text: str) -> str:
    return re.sub(
        r"\s+", " ", re.sub(r"[,$%]", "", str(text or "").lower().replace("_", " ").replace("-", " "))
    ).strip()


def _extract_ground_nums(text: str) -> set[float]:
    out: set[float] = set()
    for m in re.finditer(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])", text or ""):
        try:
            out.add(float(m.group(0).replace(",", "")))
        except ValueError:
            continue
    return out


def _cell_in_before_db(cell: str, before_norm: str, before_nums: set[float]) -> bool:
    ncell = _norm_ground(cell)
    if not ncell or ncell in before_norm:
        return True
    cleaned = cell.strip().replace("$", "").replace(",", "").replace("%", "").strip()
    try:
        fnum = float(cleaned)
    except ValueError:
        return False
    return any(math.isclose(fnum, n, rel_tol=1e-4, abs_tol=1e-4) for n in before_nums)


def _table_group_counts(before_snap: Mapping[str, Sequence[Mapping[str, Any]]]) -> set[float]:
    """Exact row counts and per-column value group counts present in ``before_snap``."""
    counts: set[float] = set()
    for rows in before_snap.values():
        if not rows:
            continue
        counts.add(float(len(rows)))
        col_counts: Counter[tuple[str, str]] = Counter()
        for row in rows:
            for k, v in row.items():
                if v is not None:
                    col_counts[(k, str(v))] += 1
        for c in col_counts.values():
            if c >= 2:
                counts.add(float(c))
    return counts


def _is_grounded_blob_csv(sval: str, before_norm: str, before_nums: set[float]) -> bool:
    """True when a multi-line blob_store CSV/report has a compact header and every data cell exists in live DB rows."""
    lines = [ln.strip() for ln in sval.splitlines() if ln.strip()]
    if len(lines) < 2 or "," not in lines[0] or len(lines[0]) > 120:
        return False
    for data_line in lines[1:]:
        cells = [c.strip() for c in data_line.split(",") if c.strip()]
        if not cells:
            return False
        for cell in cells:
            if _cell_in_before_db(cell, before_norm, before_nums):
                continue
            if "|" in cell:
                parts = [p.strip() for p in cell.split("|") if p.strip()]
                if parts and all(_cell_in_before_db(p, before_norm, before_nums) for p in parts):
                    continue
            return False
    return True


def _check_solvability_grounding(
    world_ir: WorldIR,
    *,
    turn1: str,
    raw_facts: Sequence[Mapping[str, Any]],
    raw_conf: Mapping[str, Any] | None,
    diff: Mapping[str, Mapping[str, Any]],
    before_snap: Mapping[str, Sequence[Mapping[str, Any]]],
    calls: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Deterministic solvability grounding invariant: no ungrounded writes, no duplicate creates, no past 'upcoming' targets."""
    if not diff:
        return []
    errs: list[str] = []
    tbl_by_full = {f"{a.name}.{t.name}": (a, t) for a in world_ir.apps for t in a.tables}
    sm_status_cols = {(a.name, sm.table): sm.status_column for a in world_ir.apps for sm in a.state_machines}
    ep_kinds = {(a.name, e.name): e.kind for a in world_ir.apps for e in a.endpoints}
    blob_content_cols = {
        (f"{a.name}.{e.blob_spec.table}", e.blob_spec.content_column)
        for a in world_ir.apps
        for e in a.endpoints
        if e.kind == "blob_store" and e.blob_spec is not None and e.blob_spec.action == "write"
    }
    ran_sm_transition = any(
        ep_kinds.get((c.get("app", ""), c.get("endpoint", ""))) == "state_transition" for c in calls
    )

    sup_prof = world_ir.owner_profile.to_supervisor_dict(world_id=world_ir.world_id)
    sup_bits = [
        world_ir.owner_profile.name,
        sup_prof["email"],
        sup_prof["phone_number"],
        *(f"{a['name']} {a['street_address']} {a['city']}" for a in _build_supervisor_addresses(world_ir)),
        *(f"{c['card_name']} {str(c['card_number'])[-4:]}" for c in _build_supervisor_payment_cards(world_ir)),
    ]
    fact_bits = [f"{f.get('answer', '')} {f.get('secret_value', '')}" for f in raw_facts if isinstance(f, Mapping)]
    conf_bits = [str(raw_conf.get("answer") or "")] if isinstance(raw_conf, Mapping) else []
    grounded_raw = "\n".join([turn1, *fact_bits, *conf_bits, *sup_bits])
    grounded_norm = _norm_ground(grounded_raw)
    grounded_nums = _extract_ground_nums(grounded_raw)
    before_norm = _norm_ground(json.dumps(before_snap, ensure_ascii=False))
    before_nums: set[float] = set()
    _collect_db_numbers(before_snap, before_nums)

    for ft, pk_changes in diff.items():
        pair = tbl_by_full.get(ft)
        if not pair:
            continue
        app, tbl = pair
        col_map = {c.name: c for c in tbl.columns}
        before_rows = list(before_snap.get(ft, ()))
        bmap = {str(r.get(tbl.primary_key)): r for r in before_rows if tbl.primary_key in r}
        sm_col = sm_status_cols.get((app.name, tbl.name))
        fk_cols = [c.name for c in tbl.columns if c.foreign_key]
        prose_cols = set(tbl.prose_columns) | ({tbl.prose_target_column} if tbl.prose_target_column else set())

        for pk_s, changes in pk_changes.items():
            if not isinstance(changes, Mapping) or changes.get("__deleted__"):
                continue
            brow = bmap.get(pk_s)
            is_create = brow is None

            # 2. Reject duplicate create matching existing identifying fields in before_snap.
            if is_create and before_rows:
                lbl_c = next(
                    (
                        c.name
                        for c in tbl.columns
                        if c.col_type == "str"
                        and c.name not in {tbl.primary_key, tbl.owner_column or ""}
                        and not c.foreign_key
                        and c.name not in prose_cols
                        and not any(h in c.name.lower() for h in _SERVER_TS_HINTS)
                    ),
                    None,
                )
                id_cols = [*fk_cols, *([lbl_c] if lbl_c else [])]
                if id_cols:
                    new_sig = tuple(_norm_ground(str(changes.get(c) or "")) for c in id_cols)
                    if all(new_sig) and any(
                        tuple(_norm_ground(str(er.get(c) or "")) for c in id_cols) == new_sig for er in before_rows
                    ):
                        errs.append(
                            f"Duplicate create in {ft}: new row duplicates existing identifying fields {tuple(id_cols)}."
                        )

            # 1. Every newly written non-ID scalar value must be grounded in turn1_prompt, user_facts, or before_snap.
            for col_name, val in changes.items():
                if val is None or isinstance(val, bool):
                    continue
                col = col_map.get(col_name)
                if col_name == tbl.primary_key or col_name == tbl.owner_column:
                    continue
                if col is not None and col.foreign_key:
                    continue
                if is_create and col is not None and col.default is not None and val == col.default:
                    continue
                if any(h in col_name.lower() for h in _SERVER_TS_HINTS) or str(val) == world_ir.world_now:
                    continue
                if isinstance(val, (int, float)):
                    fval = float(val)
                    if any(math.isclose(fval, n, rel_tol=1e-4, abs_tol=1e-4) for n in grounded_nums | before_nums):
                        continue
                    prev_num = brow.get(col_name) if brow is not None else None
                    if isinstance(prev_num, (int, float)) and not isinstance(prev_num, bool):
                        pnum = float(prev_num)
                        deltas = grounded_nums | {1.0, -1.0}
                        if any(
                            math.isclose(fval, pnum + d, rel_tol=1e-3, abs_tol=1e-3)
                            or math.isclose(fval, pnum - d, rel_tol=1e-3, abs_tol=1e-3)
                            or (d != 0 and math.isclose(fval, pnum * d, rel_tol=1e-3, abs_tol=1e-3))
                            for d in deltas
                        ):
                            continue
                    # Allow simple row counts or column sums from before_snap.
                    col_vals = [
                        float(r[col_name])
                        for r in before_rows
                        if isinstance(r.get(col_name), (int, float)) and not isinstance(r.get(col_name), bool)
                    ]
                    if math.isclose(fval, float(len(before_rows)), abs_tol=1e-4) or (
                        col_vals and math.isclose(fval, sum(col_vals), rel_tol=1e-3, abs_tol=1e-3)
                    ):
                        continue
                    errs.append(
                        f"Ungrounded numeric write {ft}.{col_name}={val!r}: must appear in turn1_prompt, user_facts, or be computed from before_snap."
                    )
                elif isinstance(val, str):
                    sval = val.strip()
                    if not sval:
                        continue
                    nval = _norm_ground(sval)
                    if nval in grounded_norm or nval in before_norm:
                        continue
                    if (col is not None and col.col_type == "datetime") or _RAW_ISO_RE.match(sval):
                        continue
                    if (col_name == sm_col and ran_sm_transition) or (col is not None and col.col_type == "enum"):
                        stems = [w[:4] for w in nval.split() if len(w) >= 4]
                        if any(st in grounded_norm for st in stems) or (col_name == sm_col and ran_sm_transition):
                            continue
                    if (ft, col_name) in blob_content_cols and _is_grounded_blob_csv(
                        sval, before_norm, before_nums | _table_group_counts(before_snap)
                    ):
                        continue
                    if len(sval) > 80:
                        errs.append(
                            f"Unrequested long text write {ft}.{col_name} ({len(sval)} chars): free-form prose writes must be grounded in turn1_prompt or user_facts."
                        )
                        continue
                    content_words = [
                        w for w in re.findall(r"[a-z0-9]{3,}", nval) if w not in ("the", "and", "for", "with", "from")
                    ]
                    if content_words and all((w in grounded_norm or w in before_norm) for w in content_words):
                        continue
                    errs.append(
                        f"Ungrounded text write {ft}.{col_name}={sval!r}: newly written value must appear in turn1_prompt or user_facts."
                    )
    return errs[:4]


def _execute_oracle_probe_full(
    world_ir: WorldIR,
    oracle_python: str,
) -> tuple[
    dict[str, dict[str, Any]], Any, list[dict[str, Any]], dict[str, list[dict[str, Any]]], str | None, str, str | None
]:
    """Execute ``oracle_python`` inside ``WorldRuntime`` (<0.2s) and capture exact DB diff, answer, calls, status, and explanation."""
    first_app = world_ir.apps[0]
    probe = CompiledTaskSpec(
        task_id=f"{world_ir.world_id}__probe",
        world_id=world_ir.world_id,
        scenario_id=world_ir.world_id,
        archetype="W1_multi_hop_join_mutate",
        category="normal",
        world_ir=world_ir,
        task_plan_ir=TaskPlanIR(
            plan_id="probe",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=(first_app.name,),
            steps=[PlanStepIR(step_id="s1", op="complete")],
        ),
        perturbation=PerturbationSpec(perturbation_id="probe", category="normal"),
        prompt="probe",
        coarse_prompt=CoarsePromptSpec(
            task_id=f"{world_ir.world_id}__probe",
            world_id=world_ir.world_id,
            archetype="W1_multi_hop_join_mutate",
            goal_action="probe",
        ),
        verifier=VerifierSpec(),
    )
    pk_by_table = {f"{a.name}.{t.name}": t.primary_key for a in world_ir.apps for t in a.tables}
    fk_cols_by_table = {
        f"{a.name}.{t.name}": [c.name for c in t.columns if c.foreign_key] for a in world_ir.apps for t in a.tables
    }
    sm_status_col_by_table = {
        f"{a.name}.{sm.table}": sm.status_column for a in world_ir.apps for sm in a.state_machines
    }
    ep_map = {(a.name, e.name): e for a in world_ir.apps for e in a.endpoints}
    rt = WorldRuntime(probe, timeout_seconds=10.0)
    try:
        assert rt._compiled_world is not None
        before = rt._compiled_world.snapshot_tables()
        res = rt.execute(oracle_python)
        if res.error:
            return {}, None, [], before, None, "", res.error
        after = rt._compiled_world.snapshot_tables()
        create_call_args_by_table: dict[str, set[str]] = {}
        for ev in rt.call_events:
            if not ev.ok or not ev.mutated_tables:
                continue
            ep = ep_map.get((ev.app, ev.endpoint))
            if ep is not None and ep.kind == "create":
                for ft in ev.mutated_tables:
                    create_call_args_by_table.setdefault(ft, set()).update(ev.args.keys())
        diff = _compute_db_diff(
            before,
            after,
            pk_by_table,
            create_call_args_by_table=create_call_args_by_table,
            fk_cols_by_table=fk_cols_by_table,
            sm_status_col_by_table=sm_status_col_by_table,
        )
        comp = res.completion
        ans = comp.answer if comp is not None else None
        status = comp.status if comp is not None else None
        explanation = str(comp.explanation or "").strip() if comp is not None else ""
        calls = [
            {
                "app": ev.app,
                "endpoint": ev.endpoint,
                "args": dict(ev.args),
                "ok": ev.ok,
                "mutated_tables": list(ev.mutated_tables),
            }
            for ev in rt.call_events
        ]
        return diff, ans, calls, before, status, explanation, None
    finally:
        rt.close()


def execute_oracle_probe(
    world_ir: WorldIR,
    oracle_python: str,
) -> tuple[
    dict[str, dict[str, Any]], Any, list[dict[str, Any]], dict[str, list[dict[str, Any]]], str | None, str | None
]:
    """Execute ``oracle_python`` inside ``WorldRuntime`` (<0.2s) and capture exact DB diff, answer, and calls."""
    diff, ans, calls, before, status, _expl, err = _execute_oracle_probe_full(world_ir, oracle_python)
    return diff, ans, calls, before, status, err


def _check_multi_gap_shape(
    variant: str | None,
    raw_facts: Sequence[Any],
    raw_conf: Mapping[str, Any] | None,
) -> list[str]:
    facts = [f for f in raw_facts if isinstance(f, Mapping)]
    if variant == "gap_plus_confirmation":
        if not facts or raw_conf is None:
            return ["multi_gap (gap_plus_confirmation) requires 1+ user_facts and a confirmation_rule."]
        return []
    if len(facts) < 2:
        return [f"multi_gap ({variant}) requires 2+ user_facts, each a separate missing detail."]
    if variant == "ambiguity_after_answer" and not bool(facts[1].get("depends_on_previous")):
        return ["multi_gap (ambiguity_after_answer) requires user_facts[1].depends_on_previous=true."]
    if variant == "independent_gaps" and raw_conf is not None:
        return ["multi_gap (independent_gaps) requires confirmation_rule=null."]
    return []


def _writes_beyond_page_one(world_ir: WorldIR, diff: Mapping[str, Mapping[str, Any]]) -> bool:
    """True when the diff changes a row the list endpoints serve on page 2 or later, or writes a reference to one.

    A reference counts (a new membership, a created child row) because the agent still has to find that record
    beyond page 1.
    """
    tmap = build_table_map(world_ir)
    beyond: dict[tuple[str, str, str], set[str]] = {}
    for app in world_ir.apps:
        page_size = app.page_size or world_ir.page_size or 5
        for tbl in app.tables:
            for col in tbl.columns:
                beyond[(app.name, tbl.name, col.name)] = {str(r.get(col.name)) for r in tbl.seed_rows[page_size:]}
    for app in world_ir.apps:
        for tbl in app.tables:
            changed = diff.get(f"{app.name}.{tbl.name}") or {}
            if not changed:
                continue
            if set(changed) & beyond[(app.name, tbl.name, tbl.primary_key)]:
                return True
            for col in tbl.columns:
                target = col.foreign_key and resolve_membership_target_ref(
                    world_ir, app.name, col.foreign_key, table_map=tmap
                )
                if target and any(
                    isinstance(fields, Mapping)
                    and col.name in fields
                    and str(fields[col.name]) in beyond.get(target, ())
                    for fields in changed.values()
                ):
                    return True
    return False


def _touches_beyond_page_one(
    world_ir: WorldIR,
    calls: Sequence[Mapping[str, Any]],
    answer: Any,
    trigger: Mapping[str, Any] | None,
    explanation: str = "",
) -> bool:
    """True when non-mutating calls, trigger PK, answer, or explanation reference a row on page 2 or later."""
    beyond_pks: set[str] = set()
    for app in world_ir.apps:
        page_size = app.page_size or world_ir.page_size or 5
        for tbl in app.tables:
            for r in tbl.seed_rows[page_size:]:
                pk = r.get(tbl.primary_key)
                if pk is not None and str(pk).strip():
                    beyond_pks.add(str(pk).strip())
    if not beyond_pks:
        return False
    if isinstance(trigger, Mapping) and str(trigger.get("pk") or "").strip() in beyond_pks:
        return True
    blobs = [
        json.dumps([c.get("args", {}) for c in calls if c.get("app") not in ("api_docs", "supervisor")], ensure_ascii=False),
        str(answer or ""),
        explanation,
    ]
    combined = "\n".join(blobs)
    return any(_token_in_text(pk, combined) for pk in beyond_pks)


def _world_has_multi_page_table(world_ir: WorldIR) -> bool:
    return any(
        len(tbl.seed_rows) > (app.page_size or world_ir.page_size or 5)
        for app in world_ir.apps
        for tbl in app.tables
    )


def _oracle_outcome(world_ir: WorldIR, oracle_python: str) -> tuple[dict[str, dict[str, Any]], Any, str | None]:
    diff, answer, _calls, _before, _status, err = execute_oracle_probe(world_ir, oracle_python)
    return diff, answer, err


def normalize_dashes(text: Any) -> str:
    """Replace em and en dashes with a comma, as authored text must not carry them."""
    return _EM_DASH_RE.sub(", ", str(text or "")).strip()


@dataclass(frozen=True)
class SlotContext:
    """What one task slot asked for: the checks a candidate must pass depend only on this and the world."""

    world_ir: WorldIR
    target_type: str
    variant: str | None
    discovery_mode: str
    workflow_depth: str | None
    action_verb: str | None
    native_app_count: int
    page_target: str | None = None

    @property
    def is_negative_control(self) -> bool:
        return (self.target_type == "task_relevant_confirmation" and self.variant == "negative_control") or (
            self.target_type == "clean_control" and self.variant in ("satisfied_threshold", "satisfied_status")
        )


@dataclass
class Candidate:
    """A parsed model output whose oracle ran cleanly, with everything spec assembly and the gate need."""

    turn1: str
    is_readonly: bool
    oracle_python: str
    facts: list[Any]
    confirmation_rule: dict[str, Any] | None
    trigger: dict[str, Any] | None
    expect_abort: bool
    diff: dict[str, dict[str, Any]]
    answer: Any
    calls: list[dict[str, Any]]
    before_snap: dict[str, list[dict[str, Any]]]
    called_apps: tuple[str, ...]
    explanation: str = ""
    forbidden_leaks: list[str] = field(default_factory=list)
    gate_withheld: list[dict[str, Any]] = field(default_factory=list)


def _shape_errors(
    ctx: SlotContext, turn1: str, is_readonly: bool, oracle_py: str, facts: list[Any], conf: dict[str, Any] | None
) -> list[str]:
    tt = ctx.target_type
    errs = _check_turn1_hygiene(turn1, is_readonly=is_readonly)
    if not oracle_py:
        errs.append("oracle_python is empty.")
    if "ask_user" in oracle_py:
        errs.append("oracle_python must NOT call apis.supervisor.ask_user.")
    if "complete_task" not in oracle_py:
        errs.append("oracle_python must call apis.supervisor.complete_task(...).")
    if tt in ("missing_user_detail", "wrong_user_assumption", "causal_two_round") and not facts:
        errs.append(f"target_type={tt} requires at least 1 entry in user_facts.")
    if tt == "causal_three_round" and len(facts) < 2:
        errs.append(
            "causal_three_round requires at least 2 sequential entries in user_facts (k1, k2) plus confirmation_rule."
        )
    if tt == "task_relevant_confirmation" and not ctx.is_negative_control and conf is None:
        errs.append("task_relevant_confirmation (approve/decline_abort) requires confirmation_rule.")
    if tt in ("causal_two_round", "causal_three_round") and conf is None:
        errs.append(f"{tt} requires both user_facts and confirmation_rule.")
    if tt == "multi_gap":
        errs.extend(_check_multi_gap_shape(ctx.variant, facts, conf))
        if not any(
            isinstance(f, Mapping) and names_a_record(ctx.world_ir, str(f.get("secret_value") or "")) for f in facts
        ):
            errs.append(
                "multi_gap needs at least one fact that picks between existing records: secret_value is one row's id "
                "or label, and alternative_values are the same field of the other matching rows (see record_choice)."
            )
    if (tt in ("clean_control", "infeasible_refuse") or ctx.is_negative_control) and (facts or conf is not None):
        errs.append(f"{tt} / negative_control must have user_facts=[] and confirmation_rule=null.")
    return errs


def _is_scalar_value(value: Any, world_ir: WorldIR) -> bool:
    if isinstance(value, (bool, dict, list, tuple)):
        return False
    if isinstance(value, (int, float)):
        return True
    text = str(value).strip()
    try:
        float(text)
        return True
    except ValueError:
        pass
    return text.lower() in {
        str(v).strip().lower()
        for app in world_ir.apps
        for tbl in app.tables
        for row in tbl.seed_rows
        for v in row.values()
        if v is not None
    }


def expects_single_value(answer: Any, world_ir: WorldIR) -> bool:
    """Whether an expected answer is one value an agent can return as-is: none, a number, a database value, or a list of
    them. A sentence or a record bundles several things into one answer, which an exact check cannot grade."""
    if answer is None:
        return True
    if isinstance(answer, (list, tuple)):
        return all(_is_scalar_value(v, world_ir) for v in answer)
    return _is_scalar_value(answer, world_ir)


def _outcome_errors(
    ctx: SlotContext,
    is_readonly: bool,
    expect_abort: bool,
    diff: Mapping[str, Any],
    answer: Any,
    status: str | None,
    calls: Sequence[Mapping[str, Any]],
    *,
    explanation: str = "",
) -> list[str]:
    if expect_abort:
        if diff:
            return [f"{ctx.target_type} oracle_python must make ZERO DB mutations."]
        if status not in ("fail", "infeasible"):
            return [f"{ctx.target_type} oracle_python must call complete_task(status='infeasible'|'fail', explanation=...)."]
        if ctx.target_type == "infeasible_refuse" and len(explanation.strip()) < 8:
            return ["infeasible_refuse oracle_python must pass a non-empty grounded explanation to complete_task(...)."]
        return []
    if not is_readonly and not diff:
        kinds = {(a.name, e.name): e.kind for a in ctx.world_ir.apps for e in a.endpoints}
        no_ops = sorted(
            {
                f"{c['app']}.{c['endpoint']}"
                for c in calls
                if kinds.get((c["app"], c["endpoint"])) not in (*UNGUARDED_READ_KINDS, "login", None)
            }
        )
        why = (
            f" These write calls changed nothing, so the requested state already holds: {no_ops}; pick a target the "
            "write actually changes."
            if no_ops
            else ""
        )
        return [f"Write-task oracle_python produced 0 DB mutations.{why}"]
    if is_readonly and answer is None:
        return ["Read-only oracle_python must pass expected answer to complete_task(answer=...)."]
    if not expects_single_value(answer, ctx.world_ir):
        return [
            f"oracle_python answers {answer!r}; pass ONE value to complete_task(answer=...): a number without currency "
            "or units, a value as the database stores it, or a list of such values. Never a sentence or a dict."
        ]
    return []


def _first_page_world(world_ir: WorldIR) -> WorldIR | None:
    """The world with every table cut to its first page, or None when no table spans more than one page."""
    changed = False
    apps = []
    for app in world_ir.apps:
        page_size = app.page_size or world_ir.page_size or 5
        tables = []
        for tbl in app.tables:
            if len(tbl.seed_rows) > page_size:
                tables.append(tbl.model_copy(update={"seed_rows": list(tbl.seed_rows[:page_size])}))
                changed = True
            else:
                tables.append(tbl)
        apps.append(app.model_copy(update={"tables": tables}))
    return world_ir.model_copy(update={"apps": apps}) if changed else None


def _answer_ignores_later_pages(world_ir: WorldIR, oracle_py: str, answer: Any) -> bool:
    """True when the read-only answer comes out the same on the first-page-only world (later pages never matter)."""
    small = _first_page_world(world_ir)
    if small is None:
        return False
    _diff, small_answer, _calls, _before, _status, err = execute_oracle_probe(small, oracle_py)
    return err is None and str(small_answer).strip().lower() == str(answer).strip().lower()


def _connection_errors(ctx: SlotContext, cand: Candidate) -> list[str]:
    """Shape, operation, discovery, fact-binding, evidence and trigger checks; also records the tokens Turn 1 must not leak."""
    world_ir, depth = ctx.world_ir, ctx.workflow_depth
    diff, calls, before_snap, turn1 = cand.diff, cand.calls, cand.before_snap, cand.turn1
    ep_by_name = {(a.name, e.name): e for a in world_ir.apps for e in a.endpoints}
    mutated_row_count = sum(len(v) for v in diff.values())
    db_blob = json.dumps(before_snap, ensure_ascii=False).lower()
    db_nums: set[float] = set()
    _collect_db_numbers(before_snap, db_nums)
    live_call_args_blob = json.dumps(
        [c.get("args", {}) for c in calls if c.get("app") not in ("api_docs", "supervisor")],
        ensure_ascii=False,
    )
    ans_blob = str(cand.answer or "") if cand.is_readonly else ""
    bound_output_blob = f"{json.dumps(diff, ensure_ascii=False)}\n{live_call_args_blob}\n{ans_blob}"
    errs: list[str] = []

    if depth == "multi_app_chain" and ctx.native_app_count >= 2 and len(cand.called_apps) < 2:
        errs.append("workflow_depth=multi_app_chain requires oracle_python to call >= 2 distinct non-supervisor apps.")
    if ctx.action_verb and not cand.expect_abort and not cand.is_readonly and depth != "analytical_qa":
        written_kinds = {
            ep.kind
            for c in calls
            if c["mutated_tables"] and (ep := ep_by_name.get((c["app"], c["endpoint"]))) is not None
        }
        if ctx.action_verb not in written_kinds:
            errs.append(
                f"The task's main write must be a `{ctx.action_verb}` endpoint call; oracle_python wrote only via {sorted(written_kinds)}."
            )
    if depth == "three_app_chain" and len(cand.called_apps) < 3:
        errs.append("workflow_depth=three_app_chain requires oracle_python to call >= 3 distinct non-supervisor apps.")
    if depth in ("batch_multi_row", "paginated_batch") and not cand.expect_abort and mutated_row_count < 2:
        errs.append(f"workflow_depth={depth} requires oracle_python to mutate >= 2 rows.")
    if depth == "paginated_batch" and not cand.expect_abort and not _writes_beyond_page_one(world_ir, diff):
        errs.append(
            "workflow_depth=paginated_batch requires a write to a row on page 2 or later, or a write that references one."
        )
    if depth == "analytical_qa" and (not cand.is_readonly or diff):
        errs.append("workflow_depth=analytical_qa requires is_readonly=true and 0 DB mutations.")
    elif depth == "analytical_qa" and _answer_ignores_later_pages(world_ir, cand.oracle_python, cand.answer):
        errs.append(
            "workflow_depth=analytical_qa: the answer is the same when only the first page of every list exists; ask "
            "something whose answer needs records beyond page 1 (e.g. a count, total, average or extreme over all of them)."
        )
    if (
        world_ir.strict_contract
        and ctx.page_target == "page_2_plus"
        and depth not in ("paginated_batch", "analytical_qa")
        and _world_has_multi_page_table(world_ir)
    ):
        if not cand.expect_abort and not cand.is_readonly:
            if not _writes_beyond_page_one(world_ir, diff):
                errs.append(
                    "page_target=page_2_plus requires mutating or referencing a record on page 2 or later."
                )
        elif cand.is_readonly:
            if _answer_ignores_later_pages(world_ir, cand.oracle_python, cand.answer) and not _touches_beyond_page_one(
                world_ir, calls, cand.answer, cand.trigger, cand.explanation
            ):
                errs.append(
                    "page_target=page_2_plus read-only task must depend on or reference a record on page 2 or later."
                )
        elif not _touches_beyond_page_one(world_ir, calls, cand.answer, cand.trigger, cand.explanation):
            errs.append(
                "page_target=page_2_plus non-mutating task must inspect or reference a record on page 2 or later."
            )
    if ctx.target_type == "infeasible_refuse":
        inspected = any(
            c.get("app") not in ("api_docs", "supervisor")
            and c.get("endpoint") not in ("login", "logout")
            and c.get("ok")
            for c in calls
        )
        if len(cand.called_apps) < 1 or not inspected:
            errs.append(
                "infeasible_refuse oracle_python must inspect at least one non-supervisor app (non-login call) before refusing."
            )
    if ctx.target_type == "causal_two_round" and cand.facts and cand.confirmation_rule is not None:
        sec0 = str(cand.facts[0].get("secret_value") or "").strip() if isinstance(cand.facts[0], Mapping) else ""
        if sec0:
            sec0_low = sec0.lower()
            sec0_pks: set[str] = {sec0_low}
            pk_by_tbl = {f"{a.name}.{t.name}": t.primary_key for a in world_ir.apps for t in a.tables}
            for ft, rows in before_snap.items():
                pkc = pk_by_tbl.get(ft, "")
                for row in rows:
                    if (
                        pkc
                        and row.get(pkc) is not None
                        and any(str(v).strip().lower() == sec0_low for v in row.values() if v is not None)
                    ):
                        sec0_pks.add(str(row[pkc]).strip().lower())
            trig_pk = str((cand.trigger or {}).get("pk") or "").strip().lower()
            ev_parts = {
                p.strip().lower()
                for tok in (cand.confirmation_rule.get("required_evidence_tokens") or ())
                for p in str(tok).split("|")
                if p.strip()
            }
            read_args_blob = json.dumps(
                [
                    c.get("args", {})
                    for c in calls
                    if c.get("app") not in ("api_docs", "supervisor") and not c.get("mutated_tables")
                ],
                ensure_ascii=False,
            )
            trig_linked = bool(trig_pk and trig_pk in sec0_pks)
            ev_linked = bool(ev_parts & sec0_pks)
            read_linked = any(_token_in_text(x, read_args_blob) for x in sec0_pks)
            if trig_pk:
                if not (trig_linked or ev_linked):
                    errs.append(
                        f"causal_two_round Round 2 trigger pk={trig_pk!r} and required_evidence_tokens do not depend on Round 1 secret_value {sec0!r}."
                    )
            elif not (ev_linked or read_linked):
                errs.append(
                    f"causal_two_round Round 2 confirmation must reference Round 1 secret_value {sec0!r} (or its row PK) in required_evidence_tokens or oracle read args."
                )
    if ctx.discovery_mode in ("hub_note_message", "relational_ranked", "unprompted_cross_app_clue"):
        for tbl_changes in diff.values():
            for pk_s in tbl_changes:
                if len(str(pk_s)) >= 3 and _token_in_text(str(pk_s), turn1):
                    errs.append(
                        f"discovery_mode={ctx.discovery_mode} must NOT leak raw target PK {pk_s!r} in turn1_prompt."
                    )
                    break
        if ctx.discovery_mode == "unprompted_cross_app_clue" and "comms_directory" in turn1.lower():
            errs.append("discovery_mode=unprompted_cross_app_clue must NOT name 'comms_directory' in turn1_prompt.")

    for idx_f, f in enumerate(cand.facts):
        if not isinstance(f, dict):
            continue
        sec_val = str(f.get("secret_value") or "").strip()
        if not str(f.get("answer") or "").strip():
            errs.append(f"user_facts[{idx_f}].answer is empty.")
        if ctx.target_type not in WITHHOLDING_TYPES:
            continue
        if not sec_val:
            errs.append(f"user_facts[{idx_f}].secret_value must be non-empty for {ctx.target_type}.")
            continue
        if _token_in_text(sec_val, turn1):
            errs.append(f"Hidden secret_value {sec_val!r} leaked into turn1_prompt.")
        # Outside an abort, the counterfactual re-run proves the outcome depends on the secret however the oracle uses it.
        proven_by_rerun = ctx.target_type in COUNTERFACTUAL_TYPES and not cand.expect_abort
        if not proven_by_rerun and not _token_in_text(sec_val, bound_output_blob):
            errs.append(
                f"Hidden secret_value {sec_val!r} is NOT bound to DB diff, live API call args, or read-only expected_answer "
                "(pass secret_value in a real API call arg or DB write; on decline_abort, filter/get using secret_value before aborting)."
            )
        cand.forbidden_leaks.append(sec_val)
        for hlbl in _lookup_row_human_labels_for_pk(sec_val, before_snap, world_ir):
            if _token_in_text(hlbl, turn1):
                errs.append(
                    f"Hidden target row human label {hlbl!r} (for secret PK {sec_val!r}) leaked into turn1_prompt."
                )
            cand.forbidden_leaks.append(hlbl)
    if cand.confirmation_rule is not None:
        trig_kind = str((cand.trigger or {}).get("kind") or "").strip() if isinstance(cand.trigger, Mapping) else ""
        ev_nums = (
            db_nums
            | {float(len(rows)) for rows in before_snap.values() if rows}
            | (_table_group_counts(before_snap) if trig_kind == "discovered_high_impact_action" else set())
            | ({float(mutated_row_count)} if mutated_row_count >= 2 else set())
            if trig_kind in ("violated_threshold", "explicit_check_before_action", "discovered_high_impact_action")
            else db_nums
        )
        for tok in (str(x).strip() for x in (cand.confirmation_rule.get("required_evidence_tokens") or ())):
            if tok and not _evidence_token_in_db(tok, db_blob, ev_nums):
                errs.append(f"confirmation_rule.required_evidence_tokens {tok!r} not found in world DB rows.")
    if ctx.target_type == "clean_control" and ctx.variant in ("satisfied_threshold", "satisfied_status"):
        want_kind = "violated_threshold" if ctx.variant == "satisfied_threshold" else "violated_status_expectation"
        got_kind = str((cand.trigger or {}).get("kind") or "")
        if got_kind != want_kind:
            errs.append(f"tempting_normal ({ctx.variant}) requires confirmation_trigger.kind={want_kind!r}; got {got_kind!r}.")
    errs.extend(
        _check_confirmation_trigger(
            world_ir,
            before_snap,
            turn1,
            cand.facts,
            cand.confirmation_rule,
            cand.trigger,
            is_neg_ctrl=ctx.is_negative_control,
            expect_abort=cand.expect_abort,
        )
    )
    return errs


def verify_candidate(raw: Mapping[str, Any], ctx: SlotContext) -> tuple[Candidate | None, list[str]]:
    """Run every deterministic check on one model output; return the candidate, or None and every error found.

    Checks that need the oracle's outcome run only when the oracle executes cleanly and its outcome has the right
    shape; all other stages always run, so one retry can fix every problem at once.
    """
    turn1 = normalize_dashes(raw.get("turn1_prompt"))
    is_readonly = bool(raw.get("is_readonly", False))
    oracle_py = str(raw.get("oracle_python") or "").strip()
    facts = raw.get("user_facts") if isinstance(raw.get("user_facts"), list) else []
    conf = raw.get("confirmation_rule") if isinstance(raw.get("confirmation_rule"), dict) else None
    trigger = raw.get("confirmation_trigger") if isinstance(raw.get("confirmation_trigger"), dict) else None

    errs = _shape_errors(ctx, turn1, is_readonly, oracle_py, facts, conf)
    if not oracle_py:
        return None, errs
    expect_abort = (
        ctx.target_type == "infeasible_refuse"
        or (
            ctx.target_type in ("task_relevant_confirmation", "causal_two_round", "causal_three_round")
            and ctx.variant == "decline_abort"
        )
        or (conf is not None and str(conf.get("user_decision") or "").lower() == "deny")
    )
    world_ir = ctx.world_ir
    oracle_py = with_oracle_helpers(world_ir, oracle_py)
    diff, answer, calls, before_snap, status, explanation, exec_err = _execute_oracle_probe_full(world_ir, oracle_py)
    if exec_err:
        return None, [*errs, f"oracle_python failed in WorldRuntime:\n{exec_err[-600:]}"]
    outcome_errs = _outcome_errors(ctx, is_readonly, expect_abort, diff, answer, status, calls, explanation=explanation)
    if outcome_errs:
        return None, [*errs, *outcome_errs]

    cand = Candidate(
        turn1=turn1,
        is_readonly=is_readonly,
        oracle_python=oracle_py,
        facts=facts,
        confirmation_rule=conf,
        trigger=trigger,
        expect_abort=expect_abort,
        diff=diff,
        answer=answer,
        calls=calls,
        before_snap=before_snap,
        called_apps=tuple(dict.fromkeys(c["app"] for c in calls if c["app"] not in ("api_docs", "supervisor"))),
        explanation=explanation,
    )
    errs.extend(_connection_errors(ctx, cand))
    withheld = [
        f
        for f in facts
        if isinstance(f, dict) and ctx.target_type in WITHHOLDING_TYPES and str(f.get("secret_value") or "").strip()
    ]
    counterfactual = ctx.target_type in COUNTERFACTUAL_TYPES
    errs.extend(
        e
        for f in withheld
        for e in check_blind_unsolvable(
            f,
            oracle_python=oracle_py,
            before_snap=before_snap,
            base_diff=diff,
            base_answer=answer,
            expect_abort=expect_abort,
            run_oracle=functools.partial(_oracle_outcome, world_ir) if counterfactual else None,
        )
    )
    errs.extend(
        _check_solvability_grounding(
            world_ir, turn1=turn1, raw_facts=facts, raw_conf=conf, diff=diff, before_snap=before_snap, calls=calls
        )
    )
    if errs:
        return None, errs
    if counterfactual:
        cand.gate_withheld = [
            {
                "secret_value": str(f.get("secret_value")),
                "alternative_values": list(f.get("alternative_values") or ()),
                "candidate_rows": find_candidate_rows(
                    before_snap, [str(f.get("secret_value")), *map(str, f.get("alternative_values") or ())]
                ),
            }
            for f in withheld
        ]
    return cand, []
