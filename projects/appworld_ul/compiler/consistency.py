"""Pure-Python Consistency Compiler and Formal State-Machine Verifier ($0)."""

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
    resolve_table_ref,
)
from projects.appworld_ul.compiler.schema import (
    AppIR,
    ColumnIR,
    EndpointIR,
    StateMachineIR,
    TableIR,
    ValidatorRule,
    WorldIR,
)

APPWORLD_CANONICAL_NAMES: frozenset[str] = frozenset(
    {
        "spotify",
        "venmo",
        "amazon",
        "gmail",
        "phone",
        "simple_note",
        "splitwise",
        "todoist",
        "file_system",
    }
)

APPWORLD_ALIAS_NAMES: frozenset[str] = frozenset(
    {
        "simplenote",
        "simple-note",
        "filesystem",
        "file-system",
        "gmail_mail",
        "venmo_pay",
        "spotify_music",
        "todoist_tasks",
        "splitwise_bills",
        "amazon_shop",
        "phone_app",
    }
)

APPWORLD_BANLIST: frozenset[str] = APPWORLD_CANONICAL_NAMES | APPWORLD_ALIAS_NAMES

_NON_NEGATIVE_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "stock",
        "qty",
        "quantity",
        "price",
        "unit_price",
        "total",
        "amount",
        "fee",
        "budget",
        "limit",
        "remaining",
        "balance",
        "copay",
    }
)

_CHRONO_ORDER_CHAIN: tuple[str, ...] = ("created_at", "updated_at", "scheduled_at", "delivered_at")
_HISTORICAL_DATE_COLUMNS: frozenset[str] = frozenset({"created_at", "updated_at", "sent_at"})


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
        return len(self.issues) == 0

    def add(self, code: str, path: str, message: str) -> None:
        self.issues.append(ValidationIssue(code=code, path=path, message=message))


def _normalize_ban_token(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _matches_banlist(name: str, extra_banned: frozenset[str]) -> str | None:
    norm = _normalize_ban_token(name)
    compact = norm.replace("_", "")
    for banned in APPWORLD_BANLIST | extra_banned:
        b_norm = _normalize_ban_token(banned)
        b_compact = b_norm.replace("_", "")
        if norm == b_norm or compact == b_compact or b_norm in norm.split("_"):
            return banned
    return None


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _check_banlists(
    world_ir: WorldIR,
    report: ValidationReport,
    avoid_names: frozenset[str],
    avoid_endpoints: frozenset[str],
) -> None:
    if hit := _matches_banlist(world_ir.domain, avoid_names):
        report.add("BANLIST_WORLD_DOMAIN", "world.domain", f"Domain {world_ir.domain!r} hits banned name {hit!r}.")
    for app in world_ir.apps:
        if hit := _matches_banlist(app.name, avoid_names):
            report.add("BANLIST_APP_NAME", f"apps.{app.name}", f"App name {app.name!r} hits banned name {hit!r}.")
        for ep in app.endpoints:
            ep_norm = _normalize_ban_token(ep.name)
            full_norm = f"{_normalize_ban_token(app.name)}.{ep_norm}"
            if ep_norm in avoid_endpoints or full_norm in avoid_endpoints:
                report.add(
                    "AVOID_ENDPOINT",
                    f"apps.{app.name}.endpoints.{ep.name}",
                    f"Endpoint {full_norm!r} is listed in avoid_endpoints.",
                )


def _check_tables_fks_dates_owners(world_ir: WorldIR, report: ValidationReport) -> None:
    table_lookup: dict[tuple[str, str], TableIR] = {}
    app_names_seen: set[str] = set()
    for app in world_ir.apps:
        if app.name in app_names_seen:
            report.add("DUPLICATE_APP_NAME", f"apps.{app.name}", f"Duplicate app name {app.name!r}.")
        app_names_seen.add(app.name)
        tables_seen: set[str] = set()
        for tbl in app.tables:
            if tbl.name in tables_seen:
                report.add("DUPLICATE_TABLE_NAME", f"apps.{app.name}.{tbl.name}", f"Duplicate table {tbl.name!r}.")
            tables_seen.add(tbl.name)
            table_lookup[(app.name, tbl.name)] = tbl

    # Index seed rows by (app, table, col, val) for FK and transitive owner checks.
    row_by_pk: dict[tuple[str, str], dict[Any, dict[str, Any]]] = {}
    for (app_name, tbl_name), tbl in table_lookup.items():
        pk_map: dict[Any, dict[str, Any]] = {}
        col_map = {c.name: c for c in tbl.columns}
        for idx, row in enumerate(tbl.seed_rows):
            row_path = f"apps.{app_name}.tables.{tbl_name}.seed_rows[{idx}]"
            pk_val = row.get(tbl.primary_key)
            if pk_val is None:
                report.add("MISSING_PK", row_path, f"Seed row missing primary key {tbl.primary_key!r}.")
                continue
            if pk_val in pk_map:
                report.add("DUPLICATE_PK", row_path, f"Duplicate primary key {pk_val!r} in {app_name}.{tbl_name}.")
            pk_map[pk_val] = row

            for col in tbl.columns:
                val = row.get(col.name, col.default)
                if val is None:
                    if not col.nullable:
                        report.add("NULL_REQUIRED_COL", row_path, f"Non-nullable column {col.name!r} is null.")
                    continue
                if col.col_type == "enum" and str(val) not in col.enum_values:
                    report.add(
                        "GHOST_ENUM_VALUE",
                        f"{row_path}.{col.name}",
                        f"Seed value {val!r} not in enum {col.enum_values}.",
                    )
                elif col.col_type == "datetime" and _parse_iso(val) is None:
                    report.add(
                        "INVALID_DATETIME",
                        f"{row_path}.{col.name}",
                        f"Invalid ISO datetime {val!r} in {tbl_name}.{col.name}.",
                    )
                elif (col.col_type in ("int", "float")) and col.name in _NON_NEGATIVE_COLUMN_NAMES and float(val) < 0:
                    report.add(
                        "NEGATIVE_NUMERIC",
                        f"{row_path}.{col.name}",
                        f"Numeric column {tbl_name}.{col.name}={val} must be non-negative.",
                    )

            if "remaining" in col_map and "limit" in col_map:
                rem = row.get("remaining")
                lim = row.get("limit")
                if rem is not None and lim is not None and float(rem) > float(lim):
                    report.add(
                        "REMAINING_EXCEEDS_LIMIT",
                        row_path,
                        f"Seed row remaining ({rem}) exceeds limit ({lim}).",
                    )

            _check_row_chronology(world_ir, tbl, row, row_path, report)
        row_by_pk[(app_name, tbl_name)] = pk_map

    # FK integrity + transitive shared-owner consistency.
    for (app_name, tbl_name), tbl in table_lookup.items():
        for col in tbl.columns:
            if not col.foreign_key:
                continue
            parts = col.foreign_key.split(".")
            if len(parts) == 2:
                t_app, t_tbl, t_col = app_name, parts[0], parts[1]
            else:
                t_app, t_tbl, t_col = parts[0], parts[1], parts[2]
            if (t_app, t_tbl) not in table_lookup:
                report.add(
                    "MISSING_FK_TARGET_TABLE",
                    f"apps.{app_name}.tables.{tbl_name}.columns.{col.name}",
                    f"FK target table {t_app}.{t_tbl} does not exist.",
                )
                continue
            target_tbl = table_lookup[(t_app, t_tbl)]
            if not any(c.name == t_col for c in target_tbl.columns):
                report.add(
                    "MISSING_FK_TARGET_COLUMN",
                    f"apps.{app_name}.tables.{tbl_name}.columns.{col.name}",
                    f"FK target column {t_app}.{t_tbl}.{t_col} does not exist.",
                )
                continue

            target_rows = row_by_pk[(t_app, t_tbl)].values()
            target_vals = {r.get(t_col): r for r in target_rows}
            for idx, row in enumerate(tbl.seed_rows):
                fk_val = row.get(col.name)
                if fk_val is None:
                    continue
                target_row = target_vals.get(fk_val)
                if target_row is None:
                    report.add(
                        "BROKEN_FK_SEED",
                        f"apps.{app_name}.tables.{tbl_name}.seed_rows[{idx}].{col.name}",
                        f"FK {col.name}={fk_val!r} missing in {t_app}.{t_tbl}.{t_col}.",
                    )
                    continue
                if tbl.owner_column and target_tbl.owner_column:
                    o_src = row.get(tbl.owner_column)
                    o_dst = target_row.get(target_tbl.owner_column)
                    if o_src is not None and o_dst is not None and o_src != o_dst:
                        report.add(
                            "TRANSITIVE_OWNER_MISMATCH",
                            f"apps.{app_name}.tables.{tbl_name}.seed_rows[{idx}]",
                            f"Owner {o_src!r} differs from linked {t_app}.{t_tbl} owner {o_dst!r}.",
                        )


def _check_row_chronology(
    world_ir: WorldIR,
    tbl: TableIR,
    row: dict[str, Any],
    row_path: str,
    report: ValidationReport,
) -> None:
    world_now_dt = datetime.fromisoformat(world_ir.world_now)
    parsed: dict[str, datetime] = {}
    for col in tbl.columns:
        if col.col_type != "datetime":
            continue
        dt = _parse_iso(row.get(col.name))
        if dt is None:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=world_now_dt.tzinfo)
        parsed[col.name] = dt
        if col.name in _HISTORICAL_DATE_COLUMNS and dt > world_now_dt:
            report.add(
                "HISTORICAL_DATE_AFTER_WORLD_NOW",
                f"{row_path}.{col.name}",
                f"{tbl.name}.{col.name}={row.get(col.name)!r} is after world_now {world_ir.world_now!r}.",
            )

    chain_dts = [(col_name, parsed[col_name]) for col_name in _CHRONO_ORDER_CHAIN if col_name in parsed]
    for (c1, d1), (c2, d2) in zip(chain_dts, chain_dts[1:], strict=False):
        if d1 > d2:
            report.add(
                "CHRONOLOGICAL_ORDER_VIOLATION",
                row_path,
                f"{tbl.name}.{c1} ({d1.isoformat()}) > {c2} ({d2.isoformat()}).",
            )


def _readable_columns_by_table(world_ir: WorldIR) -> dict[tuple[str, str], set[str]]:
    readable: dict[tuple[str, str], set[str]] = {}
    for app in world_ir.apps:
        tbl_map = {t.name: t for t in app.tables}
        for t in app.tables:
            readable[(app.name, t.name)] = set()
        for ep in app.endpoints:
            if ep.kind in ("list_paginated", "search", "get_by_id") and ep.table in tbl_map:
                tbl = tbl_map[ep.table]
                cols = {c.name for c in tbl.columns}
                if ep.hide_prose_embedded:
                    cols -= set(tbl.prose_embedded_fields)
                readable[(app.name, tbl.name)].update(cols)
                if tbl.prose_embedded_fields and tbl.prose_target_column in cols:
                    readable[(app.name, tbl.name)].update(tbl.prose_embedded_fields)
            if ep.kind == "get_by_id":
                for nc in ep.nested_children:
                    c_app, c_tbl = resolve_table_ref(world_ir, nc.table, app.name)
                    target = next(
                        (t for a in world_ir.apps if a.name == c_app for t in a.tables if t.name == c_tbl),
                        None,
                    )
                    if target is not None:
                        cols = {c.name for c in target.columns}
                        if ep.hide_prose_embedded:
                            cols -= set(target.prose_embedded_fields)
                        readable.setdefault((c_app, c_tbl), set()).update(cols)
            if ep.kind == "aggregate_compute" and ep.aggregate_spec is not None:
                t_app, t_tbl = resolve_table_ref(world_ir, ep.aggregate_spec.table, app.name)
                agg_cols = {
                    c
                    for c in (
                        ep.aggregate_spec.field,
                        ep.aggregate_spec.secondary_field,
                        ep.aggregate_spec.group_by,
                        *ep.aggregate_spec.filter_columns,
                    )
                    if c
                }
                readable.setdefault((t_app, t_tbl), set()).update(agg_cols)
    return readable


def _check_read_visibility(world_ir: WorldIR, report: ValidationReport) -> None:
    readable = _readable_columns_by_table(world_ir)
    table_lookup = {(a.name, t.name): t for a in world_ir.apps for t in a.tables}

    def require_readable(app_name: str, tbl_name: str, col_name: str, path: str) -> None:
        if not col_name:
            return
        if (app_name, tbl_name) not in table_lookup:
            return
        tbl = table_lookup[(app_name, tbl_name)]
        if not any(c.name == col_name for c in tbl.columns):
            return
        if col_name not in readable.get((app_name, tbl_name), set()):
            report.add(
                "FIELD_NOT_READ_VISIBLE",
                path,
                f"{app_name}.{tbl_name}.{col_name} is referenced by logic/validators but no read endpoint exposes it.",
            )

    def check_validator(v: ValidatorRule, app_name: str, src_tbl: str, path: str) -> None:
        require_readable(app_name, src_tbl, v.field, path)
        if v.compare_field and v.target_table:
            t_app, t_tbl = resolve_table_ref(world_ir, v.target_table, app_name)
            require_readable(t_app, t_tbl, v.compare_field, path)
        elif v.compare_field:
            require_readable(app_name, src_tbl, v.compare_field, path)
        if v.target_table and v.target_column:
            t_app, t_tbl = resolve_table_ref(world_ir, v.target_table, app_name)
            require_readable(t_app, t_tbl, v.target_column, path)

    for app in world_ir.apps:
        for sm in app.state_machines:
            require_readable(app.name, sm.table, sm.status_column, f"apps.{app.name}.state_machines.{sm.name}")
            for tr in sm.transitions:
                p = f"apps.{app.name}.state_machines.{sm.name}.transitions[{tr.action_name}]"
                for g in tr.guards:
                    check_validator(g, app.name, sm.table, p)
                for d in tr.delta:
                    t_app, t_tbl = resolve_table_ref(world_ir, d.target_table, app.name)
                    require_readable(t_app, t_tbl, d.target_column, p)
                    require_readable(t_app, t_tbl, d.lookup_key_column, p)
                    if d.max_field:
                        require_readable(t_app, t_tbl, d.max_field, p)
        for ep in app.endpoints:
            p = f"apps.{app.name}.endpoints.{ep.name}"
            for v in ep.validators:
                check_validator(v, app.name, ep.table, p)
            for d in ep.delta:
                t_app, t_tbl = resolve_table_ref(world_ir, d.target_table, app.name)
                require_readable(t_app, t_tbl, d.target_column, p)
                require_readable(t_app, t_tbl, d.lookup_key_column, p)
                if d.max_field:
                    require_readable(t_app, t_tbl, d.max_field, p)


def _check_validators_integrity(
    world_ir: WorldIR,
    app: AppIR,
    src_table: str,
    validators: list[ValidatorRule],
    path: str,
    report: ValidationReport,
) -> None:
    table_lookup = {(a.name, t.name): t for a in world_ir.apps for t in a.tables}
    src_ir = table_lookup.get((app.name, src_table))
    src_cols = {c.name for c in src_ir.columns} if src_ir else set()

    for v in validators:
        if v.kind == "immutable_if_status_in":
            status_fld = v.field or "status"
            if src_ir is not None and status_fld not in src_cols:
                report.add(
                    "BAD_VALIDATOR_FIELD",
                    path,
                    f"Validator {v.kind} field {src_table}.{status_fld} does not exist.",
                )
        elif v.field and src_ir is not None and v.field not in src_cols:
            report.add(
                "BAD_VALIDATOR_FIELD",
                path,
                f"Validator {v.kind} field {src_table}.{v.field} does not exist.",
            )

        if v.kind == "lte_field" and src_ir is not None and (not v.compare_field or v.compare_field not in src_cols):
            report.add(
                "BAD_VALIDATOR_COMPARE_FIELD",
                path,
                f"Validator lte_field compare_field {src_table}.{v.compare_field} does not exist.",
            )

        if v.kind in ("fk_exists", "budget_lte_limit", "qty_lte_stock"):
            t_app, t_tbl = resolve_table_ref(world_ir, v.target_table or src_table, app.name)
            t_ir = table_lookup.get((t_app, t_tbl))
            if t_ir is None:
                report.add(
                    "BAD_VALIDATOR_TARGET_TABLE",
                    path,
                    f"Validator {v.kind} target table {t_app}.{t_tbl} missing.",
                )
                continue
            t_cols = {c.name for c in t_ir.columns}
            if v.target_column and v.target_column not in t_cols:
                report.add(
                    "BAD_VALIDATOR_TARGET_COLUMN",
                    path,
                    f"Validator {v.kind} target column {t_app}.{t_tbl}.{v.target_column} missing.",
                )
            if v.lookup_field and src_ir is not None and v.lookup_field not in src_cols:
                report.add(
                    "BAD_VALIDATOR_LOOKUP_FIELD",
                    path,
                    f"Validator {v.kind} lookup_field {src_table}.{v.lookup_field} missing.",
                )
            if v.kind in ("budget_lte_limit", "qty_lte_stock"):
                cap_col = v.compare_field or ("remaining" if v.kind == "budget_lte_limit" else "stock")
                if cap_col not in t_cols:
                    report.add(
                        "BAD_VALIDATOR_COMPARE_FIELD",
                        path,
                        f"Validator {v.kind} capacity column {t_app}.{t_tbl}.{cap_col} missing.",
                    )


def _check_side_effect_integrity(
    world_ir: WorldIR,
    app: AppIR,
    src_table: str,
    deltas: list[Any],
    also_updates: list[Any],
    emit_rows: list[Any],
    path: str,
    report: ValidationReport,
) -> None:
    table_lookup = {(a.name, t.name): t for a in world_ir.apps for t in a.tables}
    src_ir = table_lookup.get((app.name, src_table))
    src_cols = {c.name for c in src_ir.columns} if src_ir else set()
    src_col_map = {c.name: c for c in src_ir.columns} if src_ir else {}

    for d in deltas:
        t_app, t_tbl = resolve_table_ref(world_ir, d.target_table, app.name)
        t_ir = table_lookup.get((t_app, t_tbl))
        if t_ir is None:
            report.add("BAD_DELTA_TARGET_TABLE", path, f"Delta target table {t_app}.{t_tbl} missing.")
            continue
        col_map = {c.name: c for c in t_ir.columns}
        if d.target_column not in col_map:
            report.add("BAD_DELTA_COLUMN", path, f"Delta column {t_tbl}.{d.target_column} missing.")
        elif col_map[d.target_column].col_type not in ("int", "float"):
            report.add(
                "NON_NUMERIC_DELTA_COLUMN",
                path,
                f"Delta target column {t_tbl}.{d.target_column} must be numeric, got {col_map[d.target_column].col_type!r}.",
            )
        if d.lookup_key_column not in col_map:
            report.add("BAD_DELTA_LOOKUP", path, f"Delta lookup key {t_tbl}.{d.lookup_key_column} missing.")
        if d.max_field and (d.max_field not in col_map or col_map[d.max_field].col_type not in ("int", "float")):
            report.add("BAD_DELTA_MAX_FIELD", path, f"Delta max_field {t_tbl}.{d.max_field} must be numeric.")
        if src_ir is not None and d.source_key_field not in src_cols:
            report.add(
                "BAD_DELTA_SOURCE_KEY", path, f"Delta source_key_field {src_table}.{d.source_key_field} missing."
            )
        expr = d.amount_expr.strip()
        if expr.startswith(("+", "-")):
            expr = expr[1:].strip()
        if not expr:
            report.add("BAD_DELTA_AMOUNT_EXPR", path, f"Empty delta amount_expr {d.amount_expr!r}.")
        else:
            parts = [p.strip() for p in expr.split("*", 1)] if "*" in expr else [expr]
            for part in parts:
                if not part:
                    report.add("BAD_DELTA_AMOUNT_EXPR", path, f"Invalid delta amount_expr {d.amount_expr!r}.")
                    break
                try:
                    float(part)
                    continue
                except ValueError:
                    pass
                if src_ir is not None:
                    if part not in src_col_map:
                        report.add(
                            "BAD_DELTA_AMOUNT_EXPR",
                            path,
                            f"Delta amount_expr {d.amount_expr!r} references missing column {src_table}.{part}.",
                        )
                        break
                    if src_col_map[part].col_type not in ("int", "float"):
                        report.add(
                            "BAD_DELTA_AMOUNT_EXPR",
                            path,
                            f"Delta amount_expr {d.amount_expr!r} column {src_table}.{part} must be numeric.",
                        )
                        break
                elif not part.isidentifier():
                    report.add("BAD_DELTA_AMOUNT_EXPR", path, f"Invalid delta amount_expr {d.amount_expr!r}.")
                    break

    for au in also_updates:
        if src_ir is not None and au.source_key_field not in src_cols:
            report.add(
                "BAD_ALSO_UPDATE_SOURCE_KEY",
                path,
                f"also_update source_key_field {src_table}.{au.source_key_field} missing.",
            )
        t_app, t_tbl = resolve_table_ref(world_ir, au.target_table, app.name)
        t_ir = table_lookup.get((t_app, t_tbl))
        if t_ir is None:
            report.add("BAD_ALSO_UPDATE_TABLE", path, f"also_update target {t_app}.{t_tbl} missing.")
            continue
        col_map = {c.name: c for c in t_ir.columns}
        if au.lookup_key_column not in col_map:
            report.add("BAD_ALSO_UPDATE_LOOKUP", path, f"also_update lookup {t_tbl}.{au.lookup_key_column} missing.")
        for k, v in au.set_fields.items():
            if k not in col_map:
                report.add("BAD_ALSO_UPDATE_COLUMN", path, f"also_update column {t_tbl}.{k} missing.")
            elif (
                col_map[k].col_type == "enum"
                and isinstance(v, str)
                and not v.startswith("$")
                and v not in col_map[k].enum_values
            ):
                report.add("BAD_ALSO_UPDATE_ENUM", path, f"also_update enum value {v!r} invalid for {t_tbl}.{k}.")

    for er in emit_rows:
        t_app, t_tbl = resolve_table_ref(world_ir, er.target_table, app.name)
        t_ir = table_lookup.get((t_app, t_tbl))
        if t_ir is None:
            report.add("BAD_EMIT_ROW_TABLE", path, f"emit_row target {t_app}.{t_tbl} missing.")
            continue
        col_map = {c.name: c for c in t_ir.columns}
        for k in er.row_template:
            if k not in col_map:
                report.add("BAD_EMIT_ROW_COLUMN", path, f"emit_row column {t_tbl}.{k} does not exist.")
        for col in t_ir.columns:
            if col.name == t_ir.primary_key or col.nullable or col.default is not None:
                continue
            if col.name not in er.row_template:
                report.add(
                    "INCOMPLETE_EMIT_ROW",
                    path,
                    f"emit_row for {t_app}.{t_tbl} omits required non-null column {col.name!r}.",
                )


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
    if col.col_type == "enum":
        enum_set = set(col.enum_values)
        if sm_states != enum_set:
            report.add(
                "SM_ENUM_MISMATCH",
                path,
                f"StateMachine states {sorted(sm_states)} do not match enum_values {sorted(enum_set)}.",
            )
    else:
        report.add(
            "SM_STATUS_NOT_ENUM", path, f"Status column {sm.table}.{sm.status_column} must have col_type='enum'."
        )

    for idx, row in enumerate(tbl.seed_rows):
        st = row.get(sm.status_column)
        if st not in sm_states:
            report.add("SM_SEED_GHOST_STATE", f"{path}.seed_rows[{idx}]", f"Seed status {st!r} not in {sm.states}.")

    init_set = set(sm.initial_states)
    term_set = set(sm.terminal_states)
    if not init_set.issubset(sm_states):
        report.add("SM_BAD_INITIAL_STATE", path, f"initial_states {sm.initial_states} contains undeclared state.")
    if not term_set.issubset(sm_states):
        report.add("SM_BAD_TERMINAL_STATE", path, f"terminal_states {sm.terminal_states} contains undeclared state.")

    seen_exact: set[tuple[str, str, str, str]] = set()
    by_src_action: dict[tuple[str, str, str], set[str]] = {}
    adj: dict[str, set[str]] = {s: set() for s in sm_states}
    rev_adj: dict[str, set[str]] = {s: set() for s in sm_states}
    non_self_out: dict[str, set[str]] = {s: set() for s in sm_states}

    for tr in sm.transitions:
        if tr.from_state not in sm_states or tr.to_state not in sm_states:
            report.add(
                "UNDECLARED_TRANSITION_STATE",
                path,
                f"Transition {tr.action_name}: {tr.from_state!r} -> {tr.to_state!r} uses undeclared state.",
            )
            continue
        if tr.from_state == tr.to_state and not tr.allow_self_loop:
            report.add(
                "ILLEGAL_SELF_LOOP",
                path,
                f"Self-loop {tr.from_state!r} -> {tr.to_state!r} ({tr.action_name}) rejected without allow_self_loop.",
            )
        if tr.from_state in term_set and tr.to_state != tr.from_state:
            report.add(
                "TERMINAL_HAS_OUTGOING_EDGE",
                path,
                f"Terminal state {tr.from_state!r} has outgoing edge to {tr.to_state!r} ({tr.action_name}).",
            )
        key4 = (sm.table, tr.from_state, tr.to_state, tr.action_name)
        if key4 in seen_exact:
            report.add("DUPLICATE_TRANSITION", path, f"Duplicate transition rule {key4}.")
        seen_exact.add(key4)

        key3 = (sm.table, tr.from_state, tr.action_name)
        by_src_action.setdefault(key3, set()).add(tr.to_state)
        if len(by_src_action[key3]) > 1:
            report.add(
                "CONFLICTING_TRANSITION",
                path,
                f"Conflicting transitions for {key3}: targets {sorted(by_src_action[key3])}.",
            )

        adj[tr.from_state].add(tr.to_state)
        rev_adj[tr.to_state].add(tr.from_state)
        if tr.to_state != tr.from_state:
            non_self_out[tr.from_state].add(tr.to_state)

        _check_validators_integrity(world_ir, app, sm.table, tr.guards, f"{path}.{tr.action_name}", report)
        _check_side_effect_integrity(
            world_ir,
            app,
            sm.table,
            tr.delta,
            tr.also_update,
            tr.emit_row,
            f"{path}.{tr.action_name}",
            report,
        )

    # BFS reachability from initial_states
    visited: set[str] = set()
    q: deque[str] = deque(s for s in sm.initial_states if s in sm_states)
    visited.update(q)
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    for unreachable in sorted(sm_states - visited):
        report.add("UNREACHABLE_STATE", path, f"State {unreachable!r} is unreachable from {sm.initial_states}.")

    # Deadlock check on non-terminal states
    for s in sorted(sm_states - term_set):
        if not non_self_out.get(s):
            report.add("DEADLOCK_STATE", path, f"Non-terminal state {s!r} has zero outgoing non-self transitions.")

    # Reverse BFS from terminal_states -> detect livelock trap cycles
    can_reach_terminal: set[str] = set()
    rq: deque[str] = deque(s for s in sm.terminal_states if s in sm_states)
    can_reach_terminal.update(rq)
    while rq:
        cur = rq.popleft()
        for prev in rev_adj.get(cur, ()):
            if prev not in can_reach_terminal:
                can_reach_terminal.add(prev)
                rq.append(prev)
    for trapped in sorted(sm_states - can_reach_terminal):
        report.add(
            "LIVELOCK_TRAP_CYCLE",
            path,
            f"State {trapped!r} cannot reach any terminal state in {sm.terminal_states}.",
        )


def _resolve_membership_target_table(
    world_ir: WorldIR,
    app: AppIR,
    ref: str,
) -> tuple[str, str] | None:
    app_tables = {(a.name, t.name) for a in world_ir.apps for t in a.tables}
    parts = [p.strip() for p in ref.split(".") if p.strip()]
    if len(parts) == 1:
        if (app.name, parts[0]) in app_tables:
            return (app.name, parts[0])
        matches = [(a.name, t.name) for a in world_ir.apps for t in a.tables if t.name == parts[0]]
        return matches[0] if len(matches) == 1 else None
    if len(parts) == 2:
        if (parts[0], parts[1]) in app_tables:
            return (parts[0], parts[1])
        if (app.name, parts[0]) in app_tables:
            t_ir = next(t for t in app.tables if t.name == parts[0])
            if any(c.name == parts[1] for c in t_ir.columns):
                return (app.name, parts[0])
        return None
    if len(parts) == 3 and (parts[0], parts[1]) in app_tables:
        t_ir = next(t for a in world_ir.apps if a.name == parts[0] for t in a.tables if t.name == parts[1])
        if any(c.name == parts[2] for c in t_ir.columns):
            return (parts[0], parts[1])
    return None


def _check_endpoint_wiring(world_ir: WorldIR, app: AppIR, report: ValidationReport) -> None:
    sm_by_name = {sm.name: sm for sm in app.state_machines}
    sm_by_table = {sm.table: sm for sm in app.state_machines}
    sms_by_table: dict[str, list[StateMachineIR]] = defaultdict(list)
    for sm in app.state_machines:
        sms_by_table[sm.table].append(sm)
    tables_by_name = {t.name: t for t in app.tables}
    eps_seen: set[str] = set()
    table_backed_kinds = {
        "list_paginated",
        "search",
        "get_by_id",
        "create",
        "update",
        "delete",
        "state_transition",
    }
    for ep in app.endpoints:
        path = f"apps.{app.name}.endpoints.{ep.name}"
        if ep.name in eps_seen:
            report.add("DUPLICATE_ENDPOINT_NAME", path, f"Duplicate endpoint name {ep.name!r}.")
        eps_seen.add(ep.name)
        if ep.kind in table_backed_kinds and not ep.table:
            report.add(
                "ENDPOINT_MISSING_TABLE",
                path,
                f"Endpoint {ep.name!r} of kind {ep.kind!r} must specify a non-empty table.",
            )
        if ep.table and ep.table not in tables_by_name:
            report.add("ENDPOINT_MISSING_TABLE", path, f"Endpoint {ep.name!r} references missing table {ep.table!r}.")
        if ep.table:
            _check_validators_integrity(world_ir, app, ep.table, ep.validators, path, report)
            _check_side_effect_integrity(world_ir, app, ep.table, ep.delta, ep.also_update, ep.emit_row, path, report)
        if ep.kind == "collection_membership":
            if ep.membership_spec is None:
                report.add(
                    "MISSING_MEMBERSHIP_SPEC",
                    path,
                    f"Endpoint {ep.name!r} of kind 'collection_membership' requires membership_spec.",
                )
            else:
                ms = ep.membership_spec
                if ms.table not in tables_by_name:
                    report.add(
                        "ENDPOINT_MISSING_TABLE",
                        f"{path}.membership_spec",
                        f"membership_spec references missing table {ms.table!r}.",
                    )
                else:
                    tbl = tables_by_name[ms.table]
                    col_map = {c.name: c for c in tbl.columns}
                    if ms.container_fk not in col_map or ms.member_fk not in col_map:
                        report.add(
                            "INVALID_MEMBERSHIP_SPEC",
                            f"{path}.membership_spec",
                            f"membership_spec FKs ({ms.container_fk!r}, {ms.member_fk!r}) must exist in {ms.table!r}.",
                        )
                    elif (
                        ms.container_fk == ms.member_fk
                        or ms.container_fk == tbl.primary_key
                        or ms.member_fk == tbl.primary_key
                    ):
                        report.add(
                            "INVALID_MEMBERSHIP_SPEC",
                            f"{path}.membership_spec",
                            f"membership_spec container_fk={ms.container_fk!r} and member_fk={ms.member_fk!r} must be distinct non-PK columns.",
                        )
                    for target_ref in (ms.container_target_table, ms.member_target_table):
                        if target_ref:
                            resolved = _resolve_membership_target_table(world_ir, app, target_ref)
                            if resolved is None or resolved == (app.name, ms.table):
                                report.add(
                                    "INVALID_MEMBERSHIP_SPEC",
                                    f"{path}.membership_spec",
                                    f"membership_spec target table {target_ref!r} must resolve to another existing table (not {ms.table!r}).",
                                )
                    if ms.action == "add":
                        auto_filled = {
                            tbl.primary_key,
                            ms.container_fk,
                            ms.member_fk,
                            tbl.owner_column,
                            "created_at",
                            "added_at",
                            "updated_at",
                            *ms.extra_fields,
                        }
                        for c in tbl.columns:
                            if c.name not in auto_filled and not c.nullable and c.default is None:
                                report.add(
                                    "MEMBERSHIP_UNFILLED_REQUIRED_COLUMN",
                                    f"{path}.membership_spec",
                                    f"collection_membership add on {ms.table!r} leaves required non-null column {c.name!r} unfilled.",
                                )
        if ep.kind == "blob_store":
            if ep.blob_spec is None:
                report.add(
                    "MISSING_BLOB_SPEC",
                    path,
                    f"Endpoint {ep.name!r} of kind 'blob_store' requires blob_spec.",
                )
            else:
                bs = ep.blob_spec
                if bs.table not in tables_by_name:
                    report.add(
                        "ENDPOINT_MISSING_TABLE",
                        f"{path}.blob_spec",
                        f"blob_spec references missing table {bs.table!r}.",
                    )
                else:
                    tbl = tables_by_name[bs.table]
                    col_map = {c.name: c for c in tbl.columns}
                    if bs.path_column not in col_map or bs.content_column not in col_map:
                        report.add(
                            "INVALID_BLOB_SPEC",
                            f"{path}.blob_spec",
                            f"blob_spec columns ({bs.path_column!r}, {bs.content_column!r}) must exist in {bs.table!r}.",
                        )
                    if bs.attachment_table and bs.attachment_table not in tables_by_name:
                        report.add(
                            "INVALID_BLOB_SPEC",
                            f"{path}.blob_spec",
                            f"blob_spec attachment_table {bs.attachment_table!r} missing from {app.name!r}.",
                        )
                    if bs.action == "write":
                        auto_filled = {
                            tbl.primary_key,
                            bs.path_column,
                            bs.content_column,
                            tbl.owner_column,
                            "created_at",
                            "updated_at",
                        }
                        for c in tbl.columns:
                            if c.name not in auto_filled and not c.nullable and c.default is None:
                                report.add(
                                    "BLOB_UNFILLED_REQUIRED_COLUMN",
                                    f"{path}.blob_spec",
                                    f"blob_store write on {bs.table!r} leaves required non-null column {c.name!r} unfilled.",
                                )
        if ep.batch_spec is not None:
            bs = ep.batch_spec
            _check_validators_integrity(
                world_ir, app, bs.collection_table, bs.per_item_validators, f"{path}.batch_spec", report
            )
            _check_validators_integrity(
                world_ir, app, bs.parent_table, bs.parent_validators, f"{path}.batch_spec", report
            )
            _check_side_effect_integrity(
                world_ir, app, bs.collection_table, bs.per_item_delta, [], [], f"{path}.batch_spec", report
            )
            _check_side_effect_integrity(
                world_ir, app, bs.parent_table, bs.parent_delta, [], [], f"{path}.batch_spec", report
            )
        if ep.kind == "update" and ep.table in sms_by_table:
            exposed = set(ep.writable_fields) | set(ep.required_fields) | set(ep.optional_fields)
            for sm in sms_by_table[ep.table]:
                if not ep.writable_fields or sm.status_column in exposed:
                    report.add(
                        "CRUD_BYPASSES_STATE_MACHINE",
                        path,
                        f"Update endpoint {ep.name!r} can mutate StateMachineIR column "
                        f"{ep.table}.{sm.status_column} outside state_transition.",
                    )
        if ep.kind == "create" and ep.table in sms_by_table:
            exposed = set(ep.required_fields) | set(ep.optional_fields) | set(ep.writable_fields)
            tbl = tables_by_name.get(ep.table)
            for sm in sms_by_table[ep.table]:
                if sm.status_column in exposed:
                    has_init_guard = any(
                        v.kind == "status_in"
                        and v.field == sm.status_column
                        and v.allowed_values
                        and set(v.allowed_values).issubset(set(sm.initial_states))
                        for v in ep.validators
                    )
                    if not has_init_guard:
                        report.add(
                            "CRUD_CREATE_BYPASSES_STATE_MACHINE",
                            path,
                            f"Create endpoint {ep.name!r} exposes {ep.table}.{sm.status_column} "
                            f"without restricting it to initial_states {sm.initial_states}.",
                        )
                elif tbl is not None:
                    st_col = next((c for c in tbl.columns if c.name == sm.status_column), None)
                    if (
                        st_col is not None
                        and st_col.default is not None
                        and str(st_col.default) not in sm.initial_states
                    ):
                        report.add(
                            "CRUD_CREATE_BAD_INITIAL_STATE",
                            path,
                            f"Create endpoint {ep.name!r} defaults {ep.table}.{sm.status_column} "
                            f"to {st_col.default!r} outside initial_states {sm.initial_states}.",
                        )
        if ep.kind == "state_transition":
            sm = sm_by_name.get(ep.state_machine or "") or sm_by_table.get(ep.table)
            if sm is None:
                report.add("UNWIRED_TRANSITION_ENDPOINT", path, f"state_transition {ep.name!r} has no StateMachineIR.")
                continue
            declared_actions = {tr.action_name for tr in sm.transitions}
            if ep.action_name and ep.action_name not in declared_actions:
                report.add(
                    "UNWIRED_TRANSITION_ENDPOINT",
                    path,
                    f"Endpoint action_name {ep.action_name!r} not declared in StateMachineIR {sm.name!r}.",
                )

    for sm in app.state_machines:
        st_eps = [
            ep
            for ep in app.endpoints
            if ep.kind == "state_transition"
            and (ep.state_machine == sm.name or (not ep.state_machine and ep.table == sm.table))
        ]
        has_generic = any(ep.action_name is None for ep in st_eps)
        wired_actions = {ep.action_name for ep in st_eps if ep.action_name}
        for tr in sm.transitions:
            if tr.from_state != tr.to_state and not has_generic and tr.action_name not in wired_actions:
                report.add(
                    "UNWIRED_TRANSITION_ACTION",
                    f"apps.{app.name}.state_machines.{sm.name}",
                    f"Transition {tr.action_name!r} ({tr.from_state!r} -> {tr.to_state!r}) "
                    "has no callable state_transition endpoint.",
                )


def _login_app_if_needed(cw: CompiledWorld, app_name: str) -> dict[str, Any]:
    app_obj = cw.apps[app_name]
    if not app_obj.app_ir.requires_login:
        return {}
    login_ep = next((ep for ep in app_obj.app_ir.endpoints if ep.kind == "login"), None)
    if login_ep is None:
        return {}
    creds = app_obj.credentials
    res = app_obj.call(login_ep.name, username=creds["email"], password=creds["password"])
    tok_key = _style_name("access_token", cw.world_ir.naming_style)
    if isinstance(res, dict) and "data" in res and isinstance(res["data"], dict):
        tok = res["data"][tok_key]
    else:
        tok = res[tok_key]
    return {tok_key: tok}


def _call_expect_error_and_rollback(
    cw: CompiledWorld,
    app_name: str,
    ep_name: str,
    kwargs: dict[str, Any],
) -> tuple[bool, bool]:
    """Invoke endpoint expecting error; return ``(errored, bytes_unchanged)``."""
    pre_snap = cw.dump_canonical_bytes()
    errored = False
    try:
        res = cw.apps[app_name].call(ep_name, **kwargs)
        errored = is_api_error_result(res)
    except CompiledApiError:
        errored = True
    return errored, cw.dump_canonical_bytes() == pre_snap


def _prepare_smoke_transition_preconditions(
    cw: CompiledWorld,
    app_name: str,
    sm: StateMachineIR,
    tr: Any,
    ep: EndpointIR,
    tbl: TableIR,
    row: dict[str, Any],
) -> dict[str, Any]:
    """Ensure a cloned row and its linked targets satisfy guards/deltas for smoke execution."""
    pk_val = row[tbl.primary_key]
    if str(row[sm.status_column]) != tr.from_state:
        row = cw._update_row(app_name, sm.table, pk_val, {sm.status_column: tr.from_state})
    world_now_dt = datetime.fromisoformat(cw.world_ir.world_now)
    for v in list(ep.validators) + list(tr.guards):
        if v.kind == "datetime_must_be_future":
            dt = _parse_iso(row.get(v.field))
            if dt is not None and dt.tzinfo is None:
                dt = dt.replace(tzinfo=world_now_dt.tzinfo)
            if dt is None or dt <= world_now_dt:
                row = cw._update_row(
                    app_name, sm.table, pk_val, {v.field: (world_now_dt + timedelta(days=2)).isoformat()}
                )
        elif v.kind == "lte_field" and v.compare_field:
            if float(row.get(v.field, 0.0)) > float(row.get(v.compare_field, 0.0)):
                row = cw._update_row(app_name, sm.table, pk_val, {v.field: row[v.compare_field]})
        elif v.kind in ("budget_lte_limit", "qty_lte_stock"):
            t_app, t_tbl = resolve_table_ref(cw.world_ir, v.target_table or sm.table, app_name)
            t_ir = cw._table_ir(t_app, t_tbl)
            lookup_val = row.get(v.lookup_field or v.field)
            lookup_col = v.target_column or t_ir.primary_key
            hits = cw._fetch_rows(t_app, t_tbl, where={lookup_col: lookup_val})
            if hits:
                cap_col = v.compare_field or ("remaining" if v.kind == "budget_lte_limit" else "stock")
                needed = float(row.get(v.field, 0.0))
                if float(hits[0].get(cap_col, 0.0)) < needed:
                    cw._update_row(t_app, t_tbl, hits[0][t_ir.primary_key], {cap_col: needed + 100.0})
    return row


def _missing_fk_sentinel(col: ColumnIR | None, default_str: str) -> Any:
    if col is not None:
        if col.col_type == "int":
            return -999999
        if col.col_type == "float":
            return -999999.0
    return default_str


def _run_runtime_smoke_and_determinism(world_ir: WorldIR, report: ValidationReport) -> None:
    style = world_ir.naming_style
    # 0. Verify api_docs parameters match runtime parameter aliases across all apps/endpoints
    cw_docs = compile_world(world_ir.model_copy(deep=True))
    try:
        for app in world_ir.apps:
            app_obj = cw_docs.apps[app.name]
            for ep_name in app_obj.endpoint_names():
                doc = app_obj.get_doc(ep_name)
                aliases = app_obj.get_param_aliases(ep_name)
                for p in doc.get("parameters", []):
                    pname = p.get("name", "")
                    if pname and pname not in aliases:
                        report.add(
                            "API_DOC_PARAM_UNMAPPED",
                            f"apps.{app.name}.endpoints.{ep_name}",
                            f"api_docs parameter {pname!r} is not registered in runtime parameter aliases.",
                        )
    finally:
        cw_docs.close()

    # 1. State-machine runtime walk (every non-self transition, including guarded & side-effect) + rollback
    for app in world_ir.apps:
        for sm in app.state_machines:
            st_eps = [
                ep
                for ep in app.endpoints
                if ep.kind == "state_transition" and (ep.state_machine == sm.name or ep.table == sm.table)
            ]
            if not st_eps:
                continue
            tbl = next(t for t in app.tables if t.name == sm.table)
            pk_param = _style_name(tbl.primary_key, style)
            act_param = _style_name("action_name", style)

            for tr in sm.transitions:
                if tr.from_state == tr.to_state:
                    continue
                ep = next((e for e in st_eps if e.action_name == tr.action_name), None) or next(
                    (e for e in st_eps if e.action_name is None), None
                )
                if ep is None:
                    continue
                cw = compile_world(world_ir.model_copy(deep=True))
                try:
                    auth = _login_app_if_needed(cw, app.name)
                    rows = cw._fetch_rows(app.name, sm.table)
                    if not rows:
                        continue
                    row = next((r for r in rows if str(r[sm.status_column]) == tr.from_state), rows[0])
                    row = _prepare_smoke_transition_preconditions(cw, app.name, sm, tr, ep, tbl, row)
                    call_kwargs: dict[str, Any] = {**auth, pk_param: row[tbl.primary_key]}
                    if ep.action_name is None:
                        call_kwargs[act_param] = tr.action_name
                    try:
                        res = cw.apps[app.name].call(ep.name, **call_kwargs)
                        if is_api_error_result(res):
                            report.add(
                                "SM_SMOKE_STEP_FAILED",
                                f"apps.{app.name}.state_machines.{sm.name}",
                                f"Transition {tr.action_name} returned error {res!r}.",
                            )
                    except CompiledApiError as exc:
                        report.add(
                            "SM_SMOKE_STEP_FAILED",
                            f"apps.{app.name}.state_machines.{sm.name}",
                            f"Transition {tr.action_name} raised {exc}.",
                        )
                finally:
                    cw.close()

            # Invalid jump & terminal-exit rollback checks on fresh compiled world
            cw_inv = compile_world(world_ir.model_copy(deep=True))
            try:
                auth_inv = _login_app_if_needed(cw_inv, app.name)
                inv_rows = cw_inv._fetch_rows(app.name, sm.table)
                if inv_rows:
                    row = inv_rows[0]
                    cur_state = str(row[sm.status_column])
                    bad_ep = st_eps[0]
                    bad_action = "__invalid_action__"
                    for tr in sm.transitions:
                        if tr.from_state != cur_state and not (tr.to_state == cur_state and tr.idempotent):
                            matched_ep = next((e for e in st_eps if e.action_name in (None, tr.action_name)), None)
                            if matched_ep is not None:
                                bad_ep = matched_ep
                                bad_action = tr.action_name
                                break
                    if bad_action != "__invalid_action__" or bad_ep.action_name is None:
                        call_kw = {**auth_inv, pk_param: row[tbl.primary_key]}
                        if bad_ep.action_name is None:
                            call_kw[act_param] = bad_action
                        errored, unchanged = _call_expect_error_and_rollback(cw_inv, app.name, bad_ep.name, call_kw)
                        if not errored or not unchanged:
                            report.add(
                                "ROLLBACK_FAILED",
                                f"apps.{app.name}.state_machines.{sm.name}",
                                "Invalid state transition did not fail cleanly or failed rollback.",
                            )

                    # Force clone row into terminal state and verify exit attempt fails & rolls back
                    term_state = sm.terminal_states[0]
                    cw_inv._update_row(app.name, sm.table, row[tbl.primary_key], {sm.status_column: term_state})
                    exit_ep = next(
                        (
                            e
                            for e in st_eps
                            if e.action_name is None
                            or not any(
                                tr.action_name == e.action_name and tr.to_state == term_state and tr.idempotent
                                for tr in sm.transitions
                            )
                        ),
                        None,
                    )
                    if exit_ep is not None:
                        term_kw = {**auth_inv, pk_param: row[tbl.primary_key]}
                        if exit_ep.action_name is None:
                            term_kw[act_param] = next(
                                (tr.action_name for tr in sm.transitions if tr.to_state != term_state),
                                "__exit_terminal__",
                            )
                        errored, unchanged = _call_expect_error_and_rollback(cw_inv, app.name, exit_ep.name, term_kw)
                        if not errored or not unchanged:
                            report.add(
                                "TERMINAL_EXIT_NOT_BLOCKED",
                                f"apps.{app.name}.state_machines.{sm.name}",
                                "Transition from terminal state was not rejected or mutated DB.",
                            )
            finally:
                cw_inv.close()

    # 2. Complex primitives safety smoke: batch_from_collection, collection_membership, blob_store
    for app in world_ir.apps:
        membership_groups: dict[str, dict[str, EndpointIR]] = {}
        for ep in app.endpoints:
            if ep.kind == "batch_from_collection" and ep.batch_spec is not None:
                bs = ep.batch_spec
                cw = compile_world(world_ir.model_copy(deep=True))
                try:
                    auth = _login_app_if_needed(cw, app.name)
                    errored, unchanged = _call_expect_error_and_rollback(
                        cw, app.name, ep.name, {**auth, bs.collection_owner_column: "__missing_owner__"}
                    )
                    if not errored or not unchanged:
                        report.add(
                            "BATCH_ROLLBACK_FAILED",
                            f"apps.{app.name}.endpoints.{ep.name}",
                            "batch_from_collection failed empty-owner rollback check.",
                        )
                    # Also verify child validator/delta failure triggers full rollback
                    col_rows = cw._fetch_rows(app.name, bs.collection_table)
                    if col_rows and bs.per_item_validators:
                        v0 = bs.per_item_validators[0]
                        if v0.kind in ("qty_lte_stock", "budget_lte_limit"):
                            owner_v = col_rows[-1][bs.collection_owner_column]
                            cw._update_row(
                                app.name,
                                bs.collection_table,
                                col_rows[-1][cw._table_ir(app.name, bs.collection_table).primary_key],
                                {v0.field: 999_999},
                            )
                            errored2, unchanged2 = _call_expect_error_and_rollback(
                                cw, app.name, ep.name, {**auth, bs.collection_owner_column: owner_v}
                            )
                            if not errored2 or not unchanged2:
                                report.add(
                                    "BATCH_CHILD_ROLLBACK_FAILED",
                                    f"apps.{app.name}.endpoints.{ep.name}",
                                    "batch_from_collection failed child validator atomic rollback check.",
                                )
                finally:
                    cw.close()

            if ep.kind == "collection_membership" and ep.membership_spec is not None:
                membership_groups.setdefault(ep.membership_spec.table, {})[ep.membership_spec.action] = ep

            if ep.kind == "blob_store" and ep.blob_spec is not None:
                cw = compile_world(world_ir.model_copy(deep=True))
                try:
                    auth = _login_app_if_needed(cw, app.name)
                    action = ep.blob_spec.action
                    bad_args: dict[str, Any] = dict(auth)
                    if action == "list_path":
                        bad_args["prefix"] = "/docs/../secret"
                    elif action == "move":
                        bad_args["src_path"] = "/docs/../secret"
                        bad_args["dst_path"] = "/docs/out.txt"
                    elif action == "write":
                        bad_args["path"] = "/docs/../secret"
                        bad_args["content"] = "bad"
                    elif action == "attach_to_record":
                        tgt_tbl_trav = (
                            ep.blob_spec.allowed_target_tables[0]
                            if ep.blob_spec.allowed_target_tables
                            else ep.blob_spec.table
                        )
                        tgt_ir_trav = next((t for t in app.tables if t.name == tgt_tbl_trav), None)
                        pk_ir_trav = (
                            next((c for c in tgt_ir_trav.columns if c.name == tgt_ir_trav.primary_key), None)
                            if tgt_ir_trav is not None
                            else None
                        )
                        bad_args["path"] = "/docs/../secret"
                        bad_args["target_table"] = tgt_tbl_trav
                        bad_args["target_id"] = _missing_fk_sentinel(pk_ir_trav, "__missing__")
                    else:
                        bad_args["path"] = "/docs/../secret"
                    trav_blocked, unchanged = _call_expect_error_and_rollback(cw, app.name, ep.name, bad_args)
                    if not trav_blocked or not unchanged:
                        report.add(
                            "BLOB_PATH_TRAVERSAL_UNBLOCKED",
                            f"apps.{app.name}.endpoints.{ep.name}",
                            "blob_store failed '..' path traversal block or mutated DB.",
                        )
                    if action == "attach_to_record":
                        blob_rows = cw._fetch_rows(app.name, ep.blob_spec.table)
                        if blob_rows:
                            tgt_tbl = (
                                ep.blob_spec.allowed_target_tables[0]
                                if ep.blob_spec.allowed_target_tables
                                else ep.blob_spec.table
                            )
                            tgt_ir = next((t for t in app.tables if t.name == tgt_tbl), None)
                            pk_ir = (
                                next((c for c in tgt_ir.columns if c.name == tgt_ir.primary_key), None)
                                if tgt_ir is not None
                                else None
                            )
                            errored_fk, unchanged_fk = _call_expect_error_and_rollback(
                                cw,
                                app.name,
                                ep.name,
                                {
                                    **auth,
                                    "path": blob_rows[0][ep.blob_spec.path_column],
                                    "target_table": tgt_tbl,
                                    "target_id": _missing_fk_sentinel(pk_ir, "__nonexistent_fk_target__"),
                                },
                            )
                            if not errored_fk or not unchanged_fk:
                                report.add(
                                    "BLOB_ATTACH_FK_UNBLOCKED",
                                    f"apps.{app.name}.endpoints.{ep.name}",
                                    "attach_to_record did not reject missing target_id FK cleanly.",
                                )
                finally:
                    cw.close()

        for m_tbl_name, eps_by_act in membership_groups.items():
            m_tbl_ir = next((t for t in app.tables if t.name == m_tbl_name), None)
            m_col_map = {c.name: c for c in m_tbl_ir.columns} if m_tbl_ir is not None else {}
            cw = compile_world(world_ir.model_copy(deep=True))
            try:
                auth = _login_app_if_needed(cw, app.name)
                if "add" in eps_by_act:
                    add_ep = eps_by_act["add"]
                    ms = add_ep.membership_spec
                    assert ms is not None
                    c_miss = _missing_fk_sentinel(m_col_map.get(ms.container_fk), "__missing_c__")
                    m_miss = _missing_fk_sentinel(m_col_map.get(ms.member_fk), "__missing_m__")
                    errored, unchanged = _call_expect_error_and_rollback(
                        cw,
                        app.name,
                        add_ep.name,
                        {**auth, ms.container_fk: c_miss, ms.member_fk: m_miss},
                    )
                    if not errored or not unchanged:
                        report.add(
                            "MEMBERSHIP_FK_UNBLOCKED",
                            f"apps.{app.name}.endpoints.{add_ep.name}",
                            "collection_membership add did not reject missing FK.",
                        )
                    # If existing memberships exist, verify duplicate add rejection
                    existing = cw._fetch_rows(app.name, ms.table)
                    if existing:
                        dup_err, dup_unchanged = _call_expect_error_and_rollback(
                            cw,
                            app.name,
                            add_ep.name,
                            {
                                **auth,
                                ms.container_fk: existing[0][ms.container_fk],
                                ms.member_fk: existing[0][ms.member_fk],
                            },
                        )
                        if not dup_err or not dup_unchanged:
                            report.add(
                                "MEMBERSHIP_DUPLICATE_UNBLOCKED",
                                f"apps.{app.name}.endpoints.{add_ep.name}",
                                "collection_membership add did not reject duplicate membership.",
                            )
                if "remove" in eps_by_act:
                    rm_ep = eps_by_act["remove"]
                    ms = rm_ep.membership_spec
                    assert ms is not None
                    c_miss_rm = _missing_fk_sentinel(m_col_map.get(ms.container_fk), "__missing_c__")
                    m_miss_rm = _missing_fk_sentinel(m_col_map.get(ms.member_fk), "__missing_m__")
                    errored, unchanged = _call_expect_error_and_rollback(
                        cw,
                        app.name,
                        rm_ep.name,
                        {**auth, ms.container_fk: c_miss_rm, ms.member_fk: m_miss_rm},
                    )
                    if not errored or not unchanged:
                        report.add(
                            "MEMBERSHIP_MISSING_REMOVE_UNBLOCKED",
                            f"apps.{app.name}.endpoints.{rm_ep.name}",
                            "collection_membership remove did not fail cleanly on missing entry.",
                        )
            finally:
                cw.close()

    # 3. Double-execution byte determinism
    cw1 = compile_world(world_ir.model_copy(deep=True))
    cw2 = compile_world(world_ir.model_copy(deep=True))
    try:
        outs1: list[Any] = []
        outs2: list[Any] = []
        for app in world_ir.apps:
            a1 = _login_app_if_needed(cw1, app.name)
            a2 = _login_app_if_needed(cw2, app.name)
            for ep in app.endpoints:
                if ep.kind in ("list_paginated", "search"):
                    outs1.append(cw1.apps[app.name].call(ep.name, **a1))
                    outs2.append(cw2.apps[app.name].call(ep.name, **a2))
                elif ep.kind == "get_by_id" and ep.table:
                    rows1 = cw1._fetch_rows(app.name, ep.table)
                    if rows1:
                        pk_col = cw1._table_ir(app.name, ep.table).primary_key
                        pk_param = _style_name(pk_col, style)
                        pk_val = rows1[0][pk_col]
                        res1 = cw1.apps[app.name].call(ep.name, **a1, **{pk_param: pk_val})
                        res2 = cw2.apps[app.name].call(ep.name, **a2, **{pk_param: pk_val})
                        if is_api_error_result(res1):
                            report.add(
                                "GET_BY_ID_STYLED_CALL_FAILED",
                                f"apps.{app.name}.endpoints.{ep.name}",
                                f"get_by_id with styled {pk_param}={pk_val!r} failed: {res1!r}.",
                            )
                        outs1.append(res1)
                        outs2.append(res2)
                elif ep.kind == "aggregate_compute":
                    outs1.append(cw1.apps[app.name].call(ep.name, **a1))
                    outs2.append(cw2.apps[app.name].call(ep.name, **a2))
        if outs1 != outs2 or cw1.dump_canonical_bytes() != cw2.dump_canonical_bytes():
            report.add(
                "NONDETERMINISTIC_EXECUTION",
                "world",
                "Double-execution across deep-copied SQLite worlds produced divergent outputs or DB bytes.",
            )
        # Verify extract_records helper sanity on list outputs
        for item in outs1:
            if item is not None and not is_api_error_result(item):
                _ = extract_records(item, world_ir.response_dialect)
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
    extra_names = frozenset(_normalize_ban_token(x) for x in avoid_names)
    extra_eps = frozenset(_normalize_ban_token(x) for x in avoid_endpoints)

    if enforce_app_count and not (min_apps <= len(world_ir.apps) <= max_apps):
        report.add(
            "APP_COUNT_OUT_OF_RANGE",
            "world.apps",
            f"Expected {min_apps}..{max_apps} apps, got {len(world_ir.apps)}.",
        )

    _check_banlists(world_ir, report, extra_names, extra_eps)
    _check_tables_fks_dates_owners(world_ir, report)
    _check_read_visibility(world_ir, report)

    for app in world_ir.apps:
        for sm in app.state_machines:
            _verify_state_machine_static(world_ir, app, sm, report)
        _check_endpoint_wiring(world_ir, app, report)

    if run_runtime_smoke and report.ok:
        _run_runtime_smoke_and_determinism(world_ir, report)

    return report
