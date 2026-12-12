"""Pure-Python Consistency Compiler and Formal State-Machine Verifier ($0)."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from projects.appworld_ul.compiler.emitter import (
    CompiledApiError,
    CompiledWorld,
    _style_name,
    compile_world,
    extract_records,
    is_api_error_result,
)
from projects.appworld_ul.compiler.schema import (
    APPWORLD_RESERVED_APPS,
    AppIR,
    ColumnIR,
    EndpointIR,
    StateMachineIR,
    TableIR,
    ValidatorRule,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import (
    blob_write_auto_filled_columns,
    build_table_map,
    endpoints_for_state_machine,
    find_state_machine,
    membership_auto_filled_columns,
    parse_foreign_key_ref,
    parse_iso_datetime,
    resolve_blob_target_table,
    resolve_membership_fk_target,
    resolve_membership_target_ref,
    resolve_table_ref,
    validator_capacity_column,
    validator_target_ref,
)

APPWORLD_CANONICAL_NAMES: frozenset[str] = APPWORLD_RESERVED_APPS
APPWORLD_ALIAS_NAMES: frozenset[str] = frozenset(
    {
        "simplenote", "simple-note", "filesystem", "file-system", "gmail_mail", "venmo_pay",
        "spotify_music", "todoist_tasks", "splitwise_bills", "amazon_shop", "phone_app",
    }
)
APPWORLD_BANLIST: frozenset[str] = APPWORLD_CANONICAL_NAMES | APPWORLD_ALIAS_NAMES
_NON_NEGATIVE_COLS = frozenset({"stock", "qty", "quantity", "price", "unit_price", "total", "amount", "fee", "budget", "limit", "remaining", "balance", "copay"})
_CHRONO_CHAIN = ("created_at", "updated_at", "scheduled_at", "delivered_at")
_HIST_DATE_COLS = frozenset({"created_at", "updated_at", "sent_at"})
_TABLE_BACKED_KINDS = frozenset({"list_paginated", "search", "get_by_id", "create", "update", "delete", "state_transition"})


@dataclass(frozen=True)
class ValidationIssue:
    """Single structured diagnostic emitted by the Consistency Compiler."""

    code: str
    path: str
    message: str


@dataclass
class ValidationReport:
    """Result of validating a ``WorldIR`` schema, seed rows, state machines, and runtime safety."""

    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def add(self, code: str, path: str, message: str) -> None:
        self.issues.append(ValidationIssue(code=code, path=path, message=message))


def _normalize_ban_token(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _matches_banlist(name: str, extra_banned: frozenset[str]) -> str | None:
    norm = _normalize_ban_token(name)
    compact = norm.replace("_", "")
    parts = norm.split("_")
    for banned in APPWORLD_BANLIST | extra_banned:
        bn = _normalize_ban_token(banned)
        if norm == bn or compact == bn.replace("_", "") or bn in parts:
            return banned
    return None


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _check_banlists(world_ir: WorldIR, report: ValidationReport, avoid_names: frozenset[str], avoid_eps: frozenset[str]) -> None:
    if hit := _matches_banlist(world_ir.domain, avoid_names):
        report.add("BANLIST_WORLD_DOMAIN", "world.domain", f"Domain {world_ir.domain!r} hits banned name {hit!r}.")
    for app in world_ir.apps:
        if hit := _matches_banlist(app.name, avoid_names):
            report.add("BANLIST_APP_NAME", f"apps.{app.name}", f"App name {app.name!r} hits banned name {hit!r}.")
        for ep in app.endpoints:
            en = _normalize_ban_token(ep.name)
            fn = f"{_normalize_ban_token(app.name)}.{en}"
            if en in avoid_eps or fn in avoid_eps:
                report.add("AVOID_ENDPOINT", f"apps.{app.name}.endpoints.{ep.name}", f"Endpoint {fn!r} is in avoid_endpoints.")


def _check_row_chronology(world_ir: WorldIR, tbl: TableIR, row: dict[str, Any], row_path: str, report: ValidationReport) -> None:
    now_dt = datetime.fromisoformat(world_ir.world_now)
    parsed: dict[str, datetime] = {}
    for col in tbl.columns:
        if col.col_type == "datetime" and (dt := parse_iso_datetime(row.get(col.name), default_tz=now_dt.tzinfo)):
            parsed[col.name] = dt
            if col.name in _HIST_DATE_COLS and dt > now_dt:
                report.add("HISTORICAL_DATE_AFTER_WORLD_NOW", f"{row_path}.{col.name}", f"{tbl.name}.{col.name}={row.get(col.name)!r} is after world_now.")
    chain = [(c, parsed[c]) for c in _CHRONO_CHAIN if c in parsed]
    for (c1, d1), (c2, d2) in zip(chain, chain[1:], strict=False):
        if d1 > d2:
            report.add("CHRONOLOGICAL_ORDER_VIOLATION", row_path, f"{tbl.name}.{c1} ({d1.isoformat()}) > {c2} ({d2.isoformat()}).")


def _check_tables_fks_dates_owners(world_ir: WorldIR, report: ValidationReport) -> None:
    table_lookup: dict[tuple[str, str], TableIR] = {}
    apps_seen: set[str] = set()
    for app in world_ir.apps:
        if app.name in apps_seen:
            report.add("DUPLICATE_APP_NAME", f"apps.{app.name}", f"Duplicate app name {app.name!r}.")
        apps_seen.add(app.name)
        tbls_seen: set[str] = set()
        for tbl in app.tables:
            if tbl.name in tbls_seen:
                report.add("DUPLICATE_TABLE_NAME", f"apps.{app.name}.{tbl.name}", f"Duplicate table {tbl.name!r}.")
            tbls_seen.add(tbl.name)
            table_lookup[(app.name, tbl.name)] = tbl

    row_by_pk: dict[tuple[str, str], dict[Any, dict[str, Any]]] = {}
    for (an, tn), tbl in table_lookup.items():
        pk_map: dict[Any, dict[str, Any]] = {}
        col_map = {c.name: c for c in tbl.columns}
        for idx, row in enumerate(tbl.seed_rows):
            rp = f"apps.{an}.tables.{tn}.seed_rows[{idx}]"
            pk = row.get(tbl.primary_key)
            if pk is None:
                report.add("MISSING_PK", rp, f"Seed row missing primary key {tbl.primary_key!r}.")
                continue
            if pk in pk_map:
                report.add("DUPLICATE_PK", rp, f"Duplicate primary key {pk!r} in {an}.{tn}.")
            pk_map[pk] = row
            for col in tbl.columns:
                val = row.get(col.name, col.default)
                if val is None:
                    if not col.nullable:
                        report.add("NULL_REQUIRED_COL", rp, f"Non-nullable column {col.name!r} is null.")
                    continue
                if col.col_type == "enum" and str(val) not in col.enum_values:
                    report.add("GHOST_ENUM_VALUE", f"{rp}.{col.name}", f"Seed value {val!r} not in enum {col.enum_values}.")
                elif col.col_type == "datetime" and _parse_iso(val) is None:
                    report.add("INVALID_DATETIME", f"{rp}.{col.name}", f"Invalid ISO datetime {val!r} in {tn}.{col.name}.")
                elif col.col_type in ("int", "float") and col.name in _NON_NEGATIVE_COLS and float(val) < 0:
                    report.add("NEGATIVE_NUMERIC", f"{rp}.{col.name}", f"Numeric column {tn}.{col.name}={val} must be non-negative.")
            if "remaining" in col_map and "limit" in col_map and row.get("remaining") is not None and row.get("limit") is not None and float(row["remaining"]) > float(row["limit"]):
                report.add("REMAINING_EXCEEDS_LIMIT", rp, f"Seed row remaining ({row['remaining']}) exceeds limit ({row['limit']}).")
            _check_row_chronology(world_ir, tbl, row, rp, report)
        row_by_pk[(an, tn)] = pk_map

    for (an, tn), tbl in table_lookup.items():
        for col in tbl.columns:
            if not col.foreign_key:
                continue
            ta, tt, tc = parse_foreign_key_ref(col.foreign_key, an)
            cp = f"apps.{an}.tables.{tn}.columns.{col.name}"
            if (ta, tt) not in table_lookup:
                report.add("MISSING_FK_TARGET_TABLE", cp, f"FK target table {ta}.{tt} does not exist.")
                continue
            target_tbl = table_lookup[(ta, tt)]
            if not any(c.name == tc for c in target_tbl.columns):
                report.add("MISSING_FK_TARGET_COLUMN", cp, f"FK target column {ta}.{tt}.{tc} does not exist.")
                continue
            target_vals = {r.get(tc): r for r in row_by_pk[(ta, tt)].values()}
            for idx, row in enumerate(tbl.seed_rows):
                fk_val = row.get(col.name)
                if fk_val is None:
                    continue
                trow = target_vals.get(fk_val)
                if trow is None:
                    report.add("BROKEN_FK_SEED", f"apps.{an}.tables.{tn}.seed_rows[{idx}].{col.name}", f"FK {col.name}={fk_val!r} missing in {ta}.{tt}.{tc}.")
                elif tbl.owner_column and target_tbl.owner_column:
                    o_src, o_dst = row.get(tbl.owner_column), trow.get(target_tbl.owner_column)
                    if o_src is not None and o_dst is not None and o_src != o_dst:
                        report.add("TRANSITIVE_OWNER_MISMATCH", f"apps.{an}.tables.{tn}.seed_rows[{idx}]", f"Owner {o_src!r} differs from linked {ta}.{tt} owner {o_dst!r}.")


_PROSE_NOTE_COL_NAMES = frozenset(
    {"body", "content", "note", "notes", "message", "comment", "comments", "description", "memo", "remarks"}
)


def _check_read_visibility(world_ir: WorldIR, report: ValidationReport) -> None:
    tmap = build_table_map(world_ir)
    readable: dict[tuple[str, str], set[str]] = {k: set() for k in tmap}
    for app in world_ir.apps:
        for ep in app.endpoints:
            if ep.kind in ("list_paginated", "search", "get_by_id") and (tbl := tmap.get((app.name, ep.table))):
                cols = {c.name for c in tbl.columns} - (set(tbl.prose_embedded_fields) if ep.hide_prose_embedded else set())
                if ep.kind in ("list_paginated", "search") and ep.summary_fields:
                    cols &= {tbl.primary_key, *ep.summary_fields}
                readable[(app.name, tbl.name)].update(cols)
                if tbl.prose_embedded_fields and tbl.prose_target_column in cols:
                    readable[(app.name, tbl.name)].update(tbl.prose_embedded_fields)
            if ep.kind == "get_by_id":
                for nc in ep.nested_children:
                    ca, ct = resolve_table_ref(world_ir, nc.table, app.name)
                    if target := tmap.get((ca, ct)):
                        readable.setdefault((ca, ct), set()).update({c.name for c in target.columns} - (set(target.prose_embedded_fields) if ep.hide_prose_embedded else set()))
            if ep.kind == "aggregate_compute" and ep.aggregate_spec:
                ta, tt = resolve_table_ref(world_ir, ep.aggregate_spec.table, app.name)
                readable.setdefault((ta, tt), set()).update({c for c in (ep.aggregate_spec.field, ep.aggregate_spec.secondary_field, ep.aggregate_spec.group_by, *ep.aggregate_spec.filter_columns) if c})
            if ep.kind == "blob_store" and ep.blob_spec and ep.blob_spec.action == "read" and (tbl := tmap.get((app.name, ep.blob_spec.table))):
                readable[(app.name, tbl.name)].add(ep.blob_spec.path_column)
                readable[(app.name, tbl.name)].add(ep.blob_spec.content_column)

    def _req(an: str, tn: str, cn: str, path: str) -> None:
        if cn and (tbl := tmap.get((an, tn))) and any(c.name == cn for c in tbl.columns) and cn not in readable.get((an, tn), set()):
            report.add("FIELD_NOT_READ_VISIBLE", path, f"{an}.{tn}.{cn} is referenced by logic/validators but no read endpoint exposes it.")

    def _chk_val(v: ValidatorRule, an: str, st: str, p: str) -> None:
        _req(an, st, v.field, p)
        if v.compare_field:
            ta, tt = resolve_table_ref(world_ir, v.target_table, an) if v.target_table else (an, st)
            _req(ta, tt, v.compare_field, p)
        if v.target_table and v.target_column:
            ta, tt = resolve_table_ref(world_ir, v.target_table, an)
            _req(ta, tt, v.target_column, p)

    def _chk_deltas(deltas: list[Any], an: str, p: str) -> None:
        for d in deltas:
            ta, tt = resolve_table_ref(world_ir, d.target_table, an)
            _req(ta, tt, d.target_column, p)
            _req(ta, tt, d.lookup_key_column, p)
            if d.max_field:
                _req(ta, tt, d.max_field, p)

    for app in world_ir.apps:
        for sm in app.state_machines:
            _req(app.name, sm.table, sm.status_column, f"apps.{app.name}.state_machines.{sm.name}")
            for tr in sm.transitions:
                p = f"apps.{app.name}.state_machines.{sm.name}.transitions[{tr.action_name}]"
                for g in tr.guards:
                    _chk_val(g, app.name, sm.table, p)
                _chk_deltas(tr.delta, app.name, p)
        for ep in app.endpoints:
            p = f"apps.{app.name}.endpoints.{ep.name}"
            for v in ep.validators:
                _chk_val(v, app.name, ep.table, p)
            _chk_deltas(ep.delta, app.name, p)

    # Every declared prose column or note/body prose column (excluding blob_store tables) must be read-visible.
    blob_tables = {
        (app.name, ep.blob_spec.table)
        for app in world_ir.apps
        for ep in app.endpoints
        if ep.kind == "blob_store" and ep.blob_spec and ep.blob_spec.table
    }
    for (an, tn), tbl in tmap.items():
        col_map = {c.name: c for c in tbl.columns}
        inferred_prose = (
            ()
            if (an, tn) in blob_tables
            else (
                c.name
                for c in tbl.columns
                if c.col_type == "str" and c.name.lower() in _PROSE_NOTE_COL_NAMES
            )
        )
        req_prose = list(
            dict.fromkeys(
                [
                    *tbl.prose_columns,
                    *([tbl.prose_target_column] if tbl.prose_target_column else []),
                    *inferred_prose,
                ]
            )
        )
        vis = readable.get((an, tn), set())
        for cn in req_prose:
            if cn in col_map and cn not in vis:
                report.add(
                    "PROSE_COLUMN_NOT_READABLE",
                    f"apps.{an}.tables.{tn}.{cn}",
                    f"Prose/note column {an}.{tn}.{cn} is not exposed by any read/get/list endpoint.",
                )


def _check_validators_integrity(world_ir: WorldIR, app: AppIR, src_table: str, validators: list[ValidatorRule], path: str, report: ValidationReport) -> None:
    tmap = build_table_map(world_ir)
    src_ir = tmap.get((app.name, src_table))
    src_cols = {c.name for c in src_ir.columns} if src_ir else set()
    for v in validators:
        fld = (v.field or "status") if v.kind == "immutable_if_status_in" else v.field
        if fld and src_ir is not None and fld not in src_cols:
            report.add("BAD_VALIDATOR_FIELD", path, f"Validator {v.kind} field {src_table}.{fld} does not exist.")
        if v.kind == "lte_field" and src_ir is not None and (not v.compare_field or v.compare_field not in src_cols):
            report.add("BAD_VALIDATOR_COMPARE_FIELD", path, f"Validator lte_field compare_field {src_table}.{v.compare_field} does not exist.")
        if v.kind in ("fk_exists", "budget_lte_limit", "qty_lte_stock"):
            ta, tt = validator_target_ref(world_ir, v, app.name, src_table)
            t_ir = tmap.get((ta, tt))
            if t_ir is None:
                report.add("BAD_VALIDATOR_TARGET_TABLE", path, f"Validator {v.kind} target table {ta}.{tt} missing.")
                continue
            t_cols = {c.name for c in t_ir.columns}
            if v.target_column and v.target_column not in t_cols:
                report.add("BAD_VALIDATOR_TARGET_COLUMN", path, f"Validator {v.kind} target column {ta}.{tt}.{v.target_column} missing.")
            if v.lookup_field and src_ir is not None and v.lookup_field not in src_cols:
                report.add("BAD_VALIDATOR_LOOKUP_FIELD", path, f"Validator {v.kind} lookup_field {src_table}.{v.lookup_field} missing.")
            if v.kind in ("budget_lte_limit", "qty_lte_stock") and (cap := validator_capacity_column(v)) not in t_cols:
                report.add("BAD_VALIDATOR_COMPARE_FIELD", path, f"Validator {v.kind} capacity column {ta}.{tt}.{cap} missing.")


def _check_side_effect_integrity(
    world_ir: WorldIR, app: AppIR, src_table: str, deltas: list[Any], also_updates: list[Any], emit_rows: list[Any], path: str, report: ValidationReport,
) -> None:
    tmap = build_table_map(world_ir)
    src_ir = tmap.get((app.name, src_table))
    src_map = {c.name: c for c in src_ir.columns} if src_ir else {}

    for d in deltas:
        ta, tt = resolve_table_ref(world_ir, d.target_table, app.name)
        t_ir = tmap.get((ta, tt))
        if t_ir is None:
            report.add("BAD_DELTA_TARGET_TABLE", path, f"Delta target table {ta}.{tt} missing.")
            continue
        cm = {c.name: c for c in t_ir.columns}
        if d.target_column not in cm:
            report.add("BAD_DELTA_COLUMN", path, f"Delta column {tt}.{d.target_column} missing.")
        elif cm[d.target_column].col_type not in ("int", "float"):
            report.add("NON_NUMERIC_DELTA_COLUMN", path, f"Delta column {tt}.{d.target_column} must be numeric.")
        if d.lookup_key_column not in cm:
            report.add("BAD_DELTA_LOOKUP", path, f"Delta lookup key {tt}.{d.lookup_key_column} missing.")
        if d.max_field and (d.max_field not in cm or cm[d.max_field].col_type not in ("int", "float")):
            report.add("BAD_DELTA_MAX_FIELD", path, f"Delta max_field {tt}.{d.max_field} must be numeric.")
        if src_ir is not None and d.source_key_field not in src_map:
            report.add("BAD_DELTA_SOURCE_KEY", path, f"Delta source_key_field {src_table}.{d.source_key_field} missing.")
        expr = d.amount_expr.strip().lstrip("+-").strip()
        if not expr:
            report.add("BAD_DELTA_AMOUNT_EXPR", path, f"Empty delta amount_expr {d.amount_expr!r}.")
        else:
            for part in (p.strip() for p in (expr.split("*", 1) if "*" in expr else [expr])):
                if not part:
                    report.add("BAD_DELTA_AMOUNT_EXPR", path, f"Invalid delta amount_expr {d.amount_expr!r}.")
                    break
                try:
                    float(part)
                    continue
                except ValueError:
                    pass
                if src_ir is not None and (part not in src_map or src_map[part].col_type not in ("int", "float")):
                    report.add("BAD_DELTA_AMOUNT_EXPR", path, f"Delta amount_expr {d.amount_expr!r} invalid column {src_table}.{part}.")
                    break
                if src_ir is None and not part.isidentifier():
                    report.add("BAD_DELTA_AMOUNT_EXPR", path, f"Invalid delta amount_expr {d.amount_expr!r}.")
                    break

    for au in also_updates:
        if src_ir is not None and au.source_key_field not in src_map:
            report.add("BAD_ALSO_UPDATE_SOURCE_KEY", path, f"also_update source_key_field {src_table}.{au.source_key_field} missing.")
        ta, tt = resolve_table_ref(world_ir, au.target_table, app.name)
        t_ir = tmap.get((ta, tt))
        if t_ir is None:
            report.add("BAD_ALSO_UPDATE_TABLE", path, f"also_update target {ta}.{tt} missing.")
            continue
        cm = {c.name: c for c in t_ir.columns}
        if au.lookup_key_column not in cm:
            report.add("BAD_ALSO_UPDATE_LOOKUP", path, f"also_update lookup {tt}.{au.lookup_key_column} missing.")
        for k, v in au.set_fields.items():
            if k not in cm:
                report.add("BAD_ALSO_UPDATE_COLUMN", path, f"also_update column {tt}.{k} missing.")
            elif cm[k].col_type == "enum" and isinstance(v, str) and not v.startswith("$") and v not in cm[k].enum_values:
                report.add("BAD_ALSO_UPDATE_ENUM", path, f"also_update enum value {v!r} invalid for {tt}.{k}.")

    for er in emit_rows:
        ta, tt = resolve_table_ref(world_ir, er.target_table, app.name)
        t_ir = tmap.get((ta, tt))
        if t_ir is None:
            report.add("BAD_EMIT_ROW_TABLE", path, f"emit_row target {ta}.{tt} missing.")
            continue
        cm = {c.name: c for c in t_ir.columns}
        for k in er.row_template:
            if k not in cm:
                report.add("BAD_EMIT_ROW_COLUMN", path, f"emit_row column {tt}.{k} does not exist.")
        for col in t_ir.columns:
            if col.name != t_ir.primary_key and not col.nullable and col.default is None and col.name not in er.row_template:
                report.add("INCOMPLETE_EMIT_ROW", path, f"emit_row for {ta}.{tt} omits required non-null column {col.name!r}.")


def _bfs(starts: list[str], adj: dict[str, set[str]]) -> set[str]:
    visited, q = set(starts), deque(starts)
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return visited


def _verify_state_machine_static(world_ir: WorldIR, app: AppIR, sm: StateMachineIR, report: ValidationReport) -> None:
    path = f"apps.{app.name}.state_machines.{sm.name}"
    tbl = next((t for t in app.tables if t.name == sm.table), None)
    if tbl is None:
        report.add("SM_MISSING_TABLE", path, f"State machine table {sm.table!r} missing in {app.name}.")
        return
    col = next((c for c in tbl.columns if c.name == sm.status_column), None)
    if col is None:
        report.add("SM_MISSING_STATUS_COLUMN", path, f"Status column {sm.table}.{sm.status_column} missing.")
        return

    sm_states = set(sm.states)
    if col.col_type != "enum":
        report.add("SM_STATUS_NOT_ENUM", path, f"Status column {sm.table}.{sm.status_column} must have col_type='enum'.")
    elif sm_states != set(col.enum_values):
        report.add("SM_ENUM_MISMATCH", path, f"StateMachine states {sorted(sm_states)} != enum_values {sorted(col.enum_values)}.")

    for idx, row in enumerate(tbl.seed_rows):
        if row.get(sm.status_column) not in sm_states:
            report.add("SM_SEED_GHOST_STATE", f"{path}.seed_rows[{idx}]", f"Seed status {row.get(sm.status_column)!r} not in {sm.states}.")
    if not set(sm.initial_states).issubset(sm_states):
        report.add("SM_BAD_INITIAL_STATE", path, f"initial_states {sm.initial_states} contains undeclared state.")
    term_set = set(sm.terminal_states)
    if not term_set.issubset(sm_states):
        report.add("SM_BAD_TERMINAL_STATE", path, f"terminal_states {sm.terminal_states} contains undeclared state.")

    seen4: set[tuple[str, str, str, str]] = set()
    by_src: dict[tuple[str, str, str], set[str]] = {}
    adj, rev_adj, non_self = ({s: set() for s in sm_states} for _ in range(3))
    for tr in sm.transitions:
        if tr.from_state not in sm_states or tr.to_state not in sm_states:
            report.add("UNDECLARED_TRANSITION_STATE", path, f"Transition {tr.action_name}: {tr.from_state!r} -> {tr.to_state!r} uses undeclared state.")
            continue
        if tr.from_state == tr.to_state and not tr.allow_self_loop:
            report.add("ILLEGAL_SELF_LOOP", path, f"Self-loop {tr.from_state!r} ({tr.action_name}) rejected.")
        if tr.from_state in term_set and tr.to_state != tr.from_state:
            report.add("TERMINAL_HAS_OUTGOING_EDGE", path, f"Terminal state {tr.from_state!r} has outgoing edge to {tr.to_state!r}.")
        k4 = (sm.table, tr.from_state, tr.to_state, tr.action_name)
        if k4 in seen4:
            report.add("DUPLICATE_TRANSITION", path, f"Duplicate transition rule {k4}.")
        seen4.add(k4)
        k3 = (sm.table, tr.from_state, tr.action_name)
        by_src.setdefault(k3, set()).add(tr.to_state)
        if len(by_src[k3]) > 1:
            report.add("CONFLICTING_TRANSITION", path, f"Conflicting transitions for {k3}: {sorted(by_src[k3])}.")
        adj[tr.from_state].add(tr.to_state)
        rev_adj[tr.to_state].add(tr.from_state)
        if tr.to_state != tr.from_state:
            non_self[tr.from_state].add(tr.to_state)
        _check_validators_integrity(world_ir, app, sm.table, tr.guards, f"{path}.{tr.action_name}", report)
        _check_side_effect_integrity(world_ir, app, sm.table, tr.delta, tr.also_update, tr.emit_row, f"{path}.{tr.action_name}", report)

    for s in sorted(sm_states - _bfs([x for x in sm.initial_states if x in sm_states], adj)):
        report.add("UNREACHABLE_STATE", path, f"State {s!r} is unreachable from {sm.initial_states}.")
    for s in sorted(sm_states - term_set):
        if not non_self.get(s):
            report.add("DEADLOCK_STATE", path, f"Non-terminal state {s!r} has zero outgoing non-self transitions.")
    for s in sorted(sm_states - _bfs([x for x in sm.terminal_states if x in sm_states], rev_adj)):
        report.add("LIVELOCK_TRAP_CYCLE", path, f"State {s!r} cannot reach any terminal state in {sm.terminal_states}.")


def _check_endpoint_wiring(world_ir: WorldIR, app: AppIR, report: ValidationReport) -> None:
    sms_by_tbl: dict[str, list[StateMachineIR]] = defaultdict(list)
    for sm in app.state_machines:
        sms_by_tbl[sm.table].append(sm)
    tables = {t.name: t for t in app.tables}
    tmap = build_table_map(world_ir)
    eps_seen: set[str] = set()

    for ep in app.endpoints:
        path = f"apps.{app.name}.endpoints.{ep.name}"
        if ep.name in eps_seen:
            report.add("DUPLICATE_ENDPOINT_NAME", path, f"Duplicate endpoint name {ep.name!r}.")
        eps_seen.add(ep.name)
        if (ep.kind in _TABLE_BACKED_KINDS and not ep.table) or (ep.table and ep.table not in tables):
            report.add("ENDPOINT_MISSING_TABLE", path, f"Endpoint {ep.name!r} missing/unknown table {ep.table!r}.")
        if ep.table:
            _check_validators_integrity(world_ir, app, ep.table, ep.validators, path, report)
            _check_side_effect_integrity(world_ir, app, ep.table, ep.delta, ep.also_update, ep.emit_row, path, report)

        if ep.kind == "collection_membership":
            if ep.membership_spec is None:
                report.add("MISSING_MEMBERSHIP_SPEC", path, f"Endpoint {ep.name!r} requires membership_spec.")
            elif ep.membership_spec.table not in tables:
                report.add("ENDPOINT_MISSING_TABLE", f"{path}.membership_spec", f"membership_spec missing table {ep.membership_spec.table!r}.")
            else:
                ms = ep.membership_spec
                tbl = tables[ms.table]
                cm = {c.name: c for c in tbl.columns}
                if tbl.primary_key in (ms.container_fk, ms.member_fk):
                    report.add(
                        "INVALID_MEMBERSHIP_SPEC",
                        f"{path}.membership_spec",
                        f"Membership FKs ({ms.container_fk!r}, {ms.member_fk!r}) on {ms.table!r} must not equal primary_key {tbl.primary_key!r}; use a dedicated primary_key plus two distinct non-PK FK columns.",
                    )
                elif ms.container_fk not in cm or ms.member_fk not in cm or ms.container_fk == ms.member_fk:
                    report.add("INVALID_MEMBERSHIP_SPEC", f"{path}.membership_spec", f"Invalid membership FKs ({ms.container_fk!r}, {ms.member_fk!r}) on {ms.table!r}.")
                for tref in (ms.container_target_table, ms.member_target_table):
                    if tref and ((res := resolve_membership_target_ref(world_ir, app.name, tref)) is None or res[:2] == (app.name, ms.table)):
                        report.add("INVALID_MEMBERSHIP_SPEC", f"{path}.membership_spec", f"membership_spec target {tref!r} invalid.")
                for fk, tref in ((ms.container_fk, ms.container_target_table), (ms.member_fk, ms.member_target_table)):
                    if fk in cm and (ft := resolve_membership_fk_target(world_ir, app.name, cm[fk], tref, table_map=tmap)):
                        ttbl = tmap.get((ft[0], ft[1]))
                        tcol = next((c for c in ttbl.columns if c.name == ft[2]), None) if ttbl else None
                        if tcol and cm[fk].col_type != tcol.col_type:
                            report.add("INVALID_MEMBERSHIP_SPEC", f"{path}.membership_spec", f"FK {fk!r} type mismatch with {ft}.")
                if ms.action == "add":
                    auto = membership_auto_filled_columns(tbl, ms)
                    for c in tbl.columns:
                        if c.name not in auto and not c.nullable and c.default is None:
                            report.add("MEMBERSHIP_UNFILLED_REQUIRED_COLUMN", f"{path}.membership_spec", f"membership add on {ms.table!r} leaves {c.name!r} unfilled.")

        if ep.kind == "blob_store":
            if ep.blob_spec is None:
                report.add("MISSING_BLOB_SPEC", path, f"Endpoint {ep.name!r} requires blob_spec.")
            elif ep.blob_spec.table not in tables:
                report.add("ENDPOINT_MISSING_TABLE", f"{path}.blob_spec", f"blob_spec missing table {ep.blob_spec.table!r}.")
            else:
                bs = ep.blob_spec
                tbl = tables[bs.table]
                cm = {c.name: c for c in tbl.columns}
                if bs.path_column not in cm or bs.content_column not in cm:
                    report.add("INVALID_BLOB_SPEC", f"{path}.blob_spec", f"blob_spec columns missing in {bs.table!r}.")
                if bs.attachment_table and bs.attachment_table not in tables:
                    report.add("INVALID_BLOB_SPEC", f"{path}.blob_spec", f"blob_spec attachment_table {bs.attachment_table!r} missing.")
                if bs.action == "write":
                    auto = blob_write_auto_filled_columns(tbl, bs)
                    for c in tbl.columns:
                        if c.name not in auto and not c.nullable and c.default is None:
                            report.add("BLOB_UNFILLED_REQUIRED_COLUMN", f"{path}.blob_spec", f"blob write on {bs.table!r} leaves {c.name!r} unfilled.")

        if ep.batch_spec:
            bs = ep.batch_spec
            _check_validators_integrity(world_ir, app, bs.collection_table, bs.per_item_validators, f"{path}.batch_spec", report)
            _check_validators_integrity(world_ir, app, bs.parent_table, bs.parent_validators, f"{path}.batch_spec", report)
            _check_side_effect_integrity(world_ir, app, bs.collection_table, bs.per_item_delta, [], [], f"{path}.batch_spec", report)
            _check_side_effect_integrity(world_ir, app, bs.parent_table, bs.parent_delta, [], [], f"{path}.batch_spec", report)

        if ep.kind == "update" and ep.table in sms_by_tbl:
            exposed = set(ep.writable_fields) | set(ep.required_fields) | set(ep.optional_fields)
            for sm in sms_by_tbl[ep.table]:
                if not ep.writable_fields or sm.status_column in exposed:
                    report.add("CRUD_BYPASSES_STATE_MACHINE", path, f"Update {ep.name!r} can mutate {ep.table}.{sm.status_column}.")
        if ep.kind == "create" and ep.table in sms_by_tbl:
            exposed = set(ep.required_fields) | set(ep.optional_fields) | set(ep.writable_fields)
            tbl = tables.get(ep.table)
            for sm in sms_by_tbl[ep.table]:
                if sm.status_column in exposed:
                    if not any(v.kind == "status_in" and v.field == sm.status_column and v.allowed_values and set(v.allowed_values).issubset(sm.initial_states) for v in ep.validators):
                        report.add("CRUD_CREATE_BYPASSES_STATE_MACHINE", path, f"Create {ep.name!r} exposes {ep.table}.{sm.status_column} without initial_states guard.")
                elif tbl and (sc := next((c for c in tbl.columns if c.name == sm.status_column), None)) and sc.default is not None and str(sc.default) not in sm.initial_states:
                    report.add("CRUD_CREATE_BAD_INITIAL_STATE", path, f"Create {ep.name!r} defaults {sm.status_column} to {sc.default!r} outside initial_states.")
        if ep.summary_fields:
            if ep.kind not in ("list_paginated", "search"):
                report.add("INVALID_SUMMARY_ENDPOINT", path, f"Endpoint {ep.name!r} of kind {ep.kind!r} cannot declare summary_fields.")
            elif ep.table in tables:
                tbl = tables[ep.table]
                col_set = {c.name for c in tbl.columns}
                if bad := [f for f in ep.summary_fields if f not in col_set]:
                    report.add("INVALID_SUMMARY_FIELD", path, f"summary_fields {bad} do not exist in table {ep.table!r}.")
                if not any(e.kind == "get_by_id" and e.table == ep.table for e in app.endpoints):
                    report.add(
                        "SUMMARY_WITHOUT_DETAIL_ENDPOINT",
                        path,
                        f"Endpoint {ep.name!r} uses summary_fields on {ep.table!r} without a paired get_by_id endpoint.",
                    )
        if ep.kind == "state_transition":
            sm = find_state_machine(app, ep)
            if sm is None or (ep.action_name and ep.action_name not in {tr.action_name for tr in sm.transitions}):
                report.add("UNWIRED_TRANSITION_ENDPOINT", path, f"state_transition {ep.name!r} unwired or unknown action.")

    for sm in app.state_machines:
        st_eps = endpoints_for_state_machine(app, sm, strict=True)
        has_generic = any(ep.action_name is None for ep in st_eps)
        wired = {ep.action_name for ep in st_eps if ep.action_name}
        for tr in sm.transitions:
            if tr.from_state != tr.to_state and not has_generic and tr.action_name not in wired:
                report.add("UNWIRED_TRANSITION_ACTION", f"apps.{app.name}.state_machines.{sm.name}", f"Transition {tr.action_name!r} has no callable endpoint.")


def _login_app_if_needed(cw: CompiledWorld, app_name: str) -> dict[str, Any]:
    app_obj = cw.apps[app_name]
    if not app_obj.app_ir.requires_login:
        return {}
    login_ep = next((ep for ep in app_obj.app_ir.endpoints if ep.kind == "login"), None)
    if login_ep is None:
        return {}
    creds = app_obj.credentials
    lid = app_obj.app_ir.login_identifier
    if lid == "phone_number":
        uname = cw.world_ir.owner_profile.to_supervisor_dict(world_id=cw.world_ir.world_id)["phone_number"]
    elif lid == "username":
        uname = cw.world_ir.owner_profile.handle
    else:
        uname = cw.world_ir.owner_profile.email
    res = app_obj.call(login_ep.name, username=uname, password=creds["password"])
    tk = _style_name("access_token", cw.world_ir.naming_style)
    return {tk: res["data"][tk] if isinstance(res, dict) and isinstance(res.get("data"), dict) else res[tk]}


def _call_expect_error_and_rollback(cw: CompiledWorld, app_name: str, ep_name: str, kwargs: dict[str, Any]) -> tuple[bool, bool]:
    pre = cw.dump_canonical_bytes()
    try:
        errored = is_api_error_result(cw.apps[app_name].call(ep_name, **kwargs))
    except CompiledApiError:
        errored = True
    return errored, cw.dump_canonical_bytes() == pre


def _prepare_smoke_preconditions(cw: CompiledWorld, app_name: str, sm: StateMachineIR, tr: Any, ep: EndpointIR, tbl: TableIR, row: dict[str, Any]) -> dict[str, Any]:
    pk = row[tbl.primary_key]
    if str(row[sm.status_column]) != tr.from_state:
        row = cw._update_row(app_name, sm.table, pk, {sm.status_column: tr.from_state})
    now_dt = datetime.fromisoformat(cw.world_ir.world_now)
    for v in (*ep.validators, *tr.guards):
        if v.kind == "datetime_must_be_future":
            dt = parse_iso_datetime(row.get(v.field), default_tz=now_dt.tzinfo)
            if dt is None or dt <= now_dt:
                row = cw._update_row(app_name, sm.table, pk, {v.field: (now_dt + timedelta(days=2)).isoformat()})
        elif v.kind == "lte_field" and v.compare_field and float(row.get(v.field, 0.0)) > float(row.get(v.compare_field, 0.0)):
            row = cw._update_row(app_name, sm.table, pk, {v.field: row[v.compare_field]})
        elif v.kind in ("budget_lte_limit", "qty_lte_stock"):
            ta, tt = validator_target_ref(cw.world_ir, v, app_name, sm.table)
            t_ir = cw._table_ir(ta, tt)
            hits = cw._fetch_rows(ta, tt, where={v.target_column or t_ir.primary_key: row.get(v.lookup_field or v.field)})
            if hits:
                cap_col, needed = validator_capacity_column(v), float(row.get(v.field, 0.0))
                if float(hits[0].get(cap_col, 0.0)) < needed:
                    cw._update_row(ta, tt, hits[0][t_ir.primary_key], {cap_col: needed + 100.0})
    return row


def _missing_fk_sentinel(col: ColumnIR | None, default_str: str) -> Any:
    if col and col.col_type == "int":
        return -999999
    if col and col.col_type == "float":
        return -999999.0
    return default_str


def _run_runtime_smoke_and_determinism(world_ir: WorldIR, report: ValidationReport) -> None:
    style = world_ir.naming_style

    def _expect_fail(cw: CompiledWorld, app_n: str, ep_n: str, kw: dict[str, Any], code: str, path: str, msg: str) -> None:
        err, unch = _call_expect_error_and_rollback(cw, app_n, ep_n, kw)
        if not err or not unch:
            report.add(code, path, msg)

    # 0. api_docs parameters must map to runtime parameter aliases
    cw_docs = compile_world(world_ir.model_copy(deep=True))
    try:
        for app in world_ir.apps:
            ao = cw_docs.apps[app.name]
            for en in ao.endpoint_names():
                aliases = ao.get_param_aliases(en)
                for p in ao.get_doc(en).get("parameters", []):
                    if (pn := p.get("name", "")) and pn not in aliases:
                        report.add("API_DOC_PARAM_UNMAPPED", f"apps.{app.name}.endpoints.{en}", f"Param {pn!r} unmapped.")
    finally:
        cw_docs.close()

    # 1. State-machine runtime transitions + invalid/terminal rollback checks
    for app in world_ir.apps:
        for sm in app.state_machines:
            st_eps = endpoints_for_state_machine(app, sm, strict=False)
            if not st_eps:
                continue
            tbl = next(t for t in app.tables if t.name == sm.table)
            pk_p, act_p = _style_name(tbl.primary_key, style), _style_name("action_name", style)
            sm_path = f"apps.{app.name}.state_machines.{sm.name}"
            for tr in sm.transitions:
                if tr.from_state == tr.to_state:
                    continue
                ep = next((e for e in st_eps if e.action_name == tr.action_name), None) or next((e for e in st_eps if e.action_name is None), None)
                if ep is None:
                    continue
                cw = compile_world(world_ir.model_copy(deep=True))
                try:
                    auth = _login_app_if_needed(cw, app.name)
                    rows = cw._fetch_rows(app.name, sm.table)
                    if not rows:
                        continue
                    row = _prepare_smoke_preconditions(cw, app.name, sm, tr, ep, tbl, next((r for r in rows if str(r[sm.status_column]) == tr.from_state), rows[0]))
                    kw = {**auth, pk_p: row[tbl.primary_key], **({act_p: tr.action_name} if ep.action_name is None else {})}
                    try:
                        if is_api_error_result(res := cw.apps[app.name].call(ep.name, **kw)):
                            report.add("SM_SMOKE_STEP_FAILED", sm_path, f"Transition {tr.action_name} returned error {res!r}.")
                    except CompiledApiError as exc:
                        report.add("SM_SMOKE_STEP_FAILED", sm_path, f"Transition {tr.action_name} raised {exc}.")
                finally:
                    cw.close()

            cw_inv = compile_world(world_ir.model_copy(deep=True))
            try:
                auth = _login_app_if_needed(cw_inv, app.name)
                if rows := cw_inv._fetch_rows(app.name, sm.table):
                    row, cur = rows[0], str(rows[0][sm.status_column])
                    bad_ep, bad_act = st_eps[0], "__invalid_action__"
                    for tr in sm.transitions:
                        if (
                            tr.from_state != cur
                            and not (tr.to_state == cur and tr.idempotent)
                            and (mep := next((e for e in st_eps if e.action_name in (None, tr.action_name)), None))
                        ):
                            bad_ep, bad_act = mep, tr.action_name
                            break
                    if bad_act != "__invalid_action__" or bad_ep.action_name is None:
                        _expect_fail(cw_inv, app.name, bad_ep.name, {**auth, pk_p: row[tbl.primary_key], **({act_p: bad_act} if bad_ep.action_name is None else {})}, "ROLLBACK_FAILED", sm_path, "Invalid transition failed rollback.")
                    term = sm.terminal_states[0]
                    cw_inv._update_row(app.name, sm.table, row[tbl.primary_key], {sm.status_column: term})
                    exit_ep = next((e for e in st_eps if e.action_name is None or not any(tr.action_name == e.action_name and tr.to_state == term and tr.idempotent for tr in sm.transitions)), None)
                    if exit_ep:
                        exit_act = next((tr.action_name for tr in sm.transitions if tr.to_state != term), "__exit_terminal__")
                        _expect_fail(cw_inv, app.name, exit_ep.name, {**auth, pk_p: row[tbl.primary_key], **({act_p: exit_act} if exit_ep.action_name is None else {})}, "TERMINAL_EXIT_NOT_BLOCKED", sm_path, "Terminal exit not blocked.")
            finally:
                cw_inv.close()

    # 2. Complex primitives safety smoke: batch, membership, blob
    for app in world_ir.apps:
        m_groups: dict[str, dict[str, EndpointIR]] = {}
        for ep in app.endpoints:
            ep_p = f"apps.{app.name}.endpoints.{ep.name}"
            if ep.kind == "batch_from_collection" and ep.batch_spec:
                bs = ep.batch_spec
                owner_p = _style_name(bs.collection_owner_column, style)
                cw = compile_world(world_ir.model_copy(deep=True))
                try:
                    auth = _login_app_if_needed(cw, app.name)
                    _expect_fail(cw, app.name, ep.name, {**auth, owner_p: "__missing_owner__"}, "BATCH_ROLLBACK_FAILED", ep_p, "batch empty-owner rollback failed.")
                    col_rows = cw._fetch_rows(app.name, bs.collection_table)
                    if col_rows and bs.per_item_validators and bs.per_item_validators[0].kind in ("qty_lte_stock", "budget_lte_limit"):
                        v0 = bs.per_item_validators[0]
                        cw._update_row(app.name, bs.collection_table, col_rows[-1][cw._table_ir(app.name, bs.collection_table).primary_key], {v0.field: 999_999})
                        _expect_fail(cw, app.name, ep.name, {**auth, owner_p: col_rows[-1][bs.collection_owner_column]}, "BATCH_CHILD_ROLLBACK_FAILED", ep_p, "batch child rollback failed.")
                finally:
                    cw.close()
            elif ep.kind == "collection_membership" and ep.membership_spec:
                m_groups.setdefault(ep.membership_spec.table, {})[ep.membership_spec.action] = ep
            elif ep.kind == "blob_store" and ep.blob_spec:
                cw = compile_world(world_ir.model_copy(deep=True))
                try:
                    auth, act = _login_app_if_needed(cw, app.name), ep.blob_spec.action
                    bad: dict[str, Any] = dict(auth)
                    if act == "list_path":
                        bad["prefix"] = "/docs/../secret"
                    elif act == "move":
                        bad.update({_style_name("src_path", style): "/docs/../secret", _style_name("dst_path", style): "/docs/out.txt"})
                    elif act == "write":
                        bad.update({"path": "/docs/../secret", "content": "bad"})
                    elif act == "attach_to_record":
                        _, tt, _, pk_ir = resolve_blob_target_table(world_ir, app.name, ep.blob_spec)
                        bad.update({"path": "/docs/../secret", _style_name("target_table", style): tt, _style_name("target_id", style): _missing_fk_sentinel(pk_ir, "__missing__")})
                    else:
                        bad["path"] = "/docs/../secret"
                    _expect_fail(cw, app.name, ep.name, bad, "BLOB_PATH_TRAVERSAL_UNBLOCKED", ep_p, "blob traversal unblocked.")
                    if act == "attach_to_record" and (brows := cw._fetch_rows(app.name, ep.blob_spec.table)):
                        _, tt, _, pk_ir = resolve_blob_target_table(world_ir, app.name, ep.blob_spec)
                        _expect_fail(cw, app.name, ep.name, {**auth, "path": brows[0][ep.blob_spec.path_column], _style_name("target_table", style): tt, _style_name("target_id", style): _missing_fk_sentinel(pk_ir, "__nonexistent_fk_target__")}, "BLOB_ATTACH_FK_UNBLOCKED", ep_p, "blob attach FK unblocked.")
                finally:
                    cw.close()

        for m_tbl, eps_by_act in m_groups.items():
            cm = {c.name: c for t in app.tables if t.name == m_tbl for c in t.columns}
            cw = compile_world(world_ir.model_copy(deep=True))
            try:
                auth = _login_app_if_needed(cw, app.name)
                if add_ep := eps_by_act.get("add"):
                    ms = add_ep.membership_spec
                    assert ms is not None
                    cfk_p, mfk_p = _style_name(ms.container_fk, style), _style_name(ms.member_fk, style)
                    _expect_fail(cw, app.name, add_ep.name, {**auth, cfk_p: _missing_fk_sentinel(cm.get(ms.container_fk), "__missing_c__"), mfk_p: _missing_fk_sentinel(cm.get(ms.member_fk), "__missing_m__")}, "MEMBERSHIP_FK_UNBLOCKED", f"apps.{app.name}.endpoints.{add_ep.name}", "membership FK unblocked.")
                    if ex := cw._fetch_rows(app.name, ms.table):
                        _expect_fail(cw, app.name, add_ep.name, {**auth, cfk_p: ex[0][ms.container_fk], mfk_p: ex[0][ms.member_fk]}, "MEMBERSHIP_DUPLICATE_UNBLOCKED", f"apps.{app.name}.endpoints.{add_ep.name}", "duplicate membership unblocked.")
                if rm_ep := eps_by_act.get("remove"):
                    ms = rm_ep.membership_spec
                    assert ms is not None
                    cfk_p, mfk_p = _style_name(ms.container_fk, style), _style_name(ms.member_fk, style)
                    _expect_fail(cw, app.name, rm_ep.name, {**auth, cfk_p: _missing_fk_sentinel(cm.get(ms.container_fk), "__missing_c__"), mfk_p: _missing_fk_sentinel(cm.get(ms.member_fk), "__missing_m__")}, "MEMBERSHIP_MISSING_REMOVE_UNBLOCKED", f"apps.{app.name}.endpoints.{rm_ep.name}", "missing remove unblocked.")
            finally:
                cw.close()

    # 3. Double-execution byte determinism
    cw1, cw2 = compile_world(world_ir.model_copy(deep=True)), compile_world(world_ir.model_copy(deep=True))
    try:
        outs1, outs2 = [], []
        for app in world_ir.apps:
            a1, a2 = _login_app_if_needed(cw1, app.name), _login_app_if_needed(cw2, app.name)
            eff_d = app.response_dialect or world_ir.response_dialect
            for ep in app.endpoints:
                ea1 = a1 if ep.requires_auth else {}
                ea2 = a2 if ep.requires_auth else {}
                if ep.kind in ("list_paginated", "search", "aggregate_compute"):
                    outs1.append((eff_d, cw1.apps[app.name].call(ep.name, **ea1)))
                    outs2.append((eff_d, cw2.apps[app.name].call(ep.name, **ea2)))
                elif ep.kind == "get_by_id" and ep.table and (rows1 := cw1._fetch_rows(app.name, ep.table)):
                    pk_c = cw1._table_ir(app.name, ep.table).primary_key
                    pk_p = _style_name(pk_c, style)
                    r1, r2 = cw1.apps[app.name].call(ep.name, **ea1, **{pk_p: rows1[0][pk_c]}), cw2.apps[app.name].call(ep.name, **ea2, **{pk_p: rows1[0][pk_c]})
                    if is_api_error_result(r1):
                        report.add("GET_BY_ID_STYLED_CALL_FAILED", f"apps.{app.name}.endpoints.{ep.name}", f"get_by_id failed: {r1!r}.")
                    outs1.append((eff_d, r1))
                    outs2.append((eff_d, r2))
        if outs1 != outs2 or cw1.dump_canonical_bytes() != cw2.dump_canonical_bytes():
            report.add("NONDETERMINISTIC_EXECUTION", "world", "Double-execution produced divergent outputs or DB bytes.")
        for eff_d, item in outs1:
            if item is not None and not is_api_error_result(item):
                extract_records(item, eff_d)
    finally:
        cw1.close()
        cw2.close()


def validate_world_ir(
    world_ir: WorldIR,
    *,
    avoid_names: tuple[str, ...] | set[str] | frozenset[str] = (),
    avoid_endpoints: tuple[str, ...] | set[str] | frozenset[str] = (),
    enforce_app_count: bool = True,
    min_apps: int = 3,
    max_apps: int = 5,
    run_runtime_smoke: bool = True,
) -> ValidationReport:
    """Run all static schema, FK, owner, date, read-visibility, state-machine, and runtime determinism checks."""
    report = ValidationReport()
    if enforce_app_count and not (min_apps <= len(world_ir.apps) <= max_apps):
        report.add("APP_COUNT_OUT_OF_RANGE", "world.apps", f"Expected {min_apps}..{max_apps} apps, got {len(world_ir.apps)}.")
    _check_banlists(world_ir, report, frozenset(_normalize_ban_token(x) for x in avoid_names), frozenset(_normalize_ban_token(x) for x in avoid_endpoints))
    _check_tables_fks_dates_owners(world_ir, report)
    _check_read_visibility(world_ir, report)
    for app in world_ir.apps:
        for sm in app.state_machines:
            _verify_state_machine_static(world_ir, app, sm, report)
        _check_endpoint_wiring(world_ir, app, report)
    if run_runtime_smoke and report.ok:
        _run_runtime_smoke_and_determinism(world_ir, report)
    return report
