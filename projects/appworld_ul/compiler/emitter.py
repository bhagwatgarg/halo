"""Deterministic compiler from typed WorldIR into :memory: SQLite + Python APIs + AppWorld api_docs."""

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from projects.appworld_ul.compiler.schema import (
    AlsoUpdateRule,
    AppIR,
    ColumnIR,
    DeltaRule,
    EmitRowRule,
    EndpointIR,
    ErrorDialect,
    NamingStyle,
    ResponseDialect,
    StateMachineIR,
    TableIR,
    TransitionRule,
    ValidatorRule,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import (
    extract_pk_arg as _extract_pk_arg,
)
from projects.appworld_ul.compiler.schema_helpers import (
    find_state_machine as _find_state_machine_ir,
)
from projects.appworld_ul.compiler.schema_helpers import (
    get_pk_column,
    is_mutating_endpoint,
    parse_iso_datetime,
    resolve_blob_target_table,
    resolve_membership_fk_target,
    resolve_table_ref,
    validator_capacity_column,
    validator_target_ref,
)

_SQL_TYPE_MAP: dict[str, str] = {
    "str": "TEXT",
    "enum": "TEXT",
    "datetime": "TEXT",
    "int": "INTEGER",
    "float": "REAL",
    "bool": "INTEGER",
}

_UNGUARDED_READ_KINDS = frozenset(
    {
        "list_paginated",
        "search",
        "get_by_id",
        "aggregate_compute",
    }
)


class CompiledApiError(ValueError):
    """Structured API error emitted by compiled endpoints."""

    def __init__(self, code: str, status_code: int, message: str, *, hint: str = "") -> None:
        self.code = code
        self.status_code = status_code
        self.raw_message = message
        self.hint = hint
        super().__init__(message)


def _quote_ident(name: str) -> str:
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return f'"{name}"'


def _to_camel(name: str) -> str:
    parts = name.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def _style_name(name: str, style: NamingStyle) -> str:
    return _to_camel(name) if style == "camelCase" else name


def _normalize_kwargs(kwargs: dict[str, Any], aliases: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in kwargs.items():
        canon = aliases.get(k, k)
        if canon not in out:
            out[canon] = v
    return out


def is_api_error_result(res: Any) -> bool:
    """Return True when a dialect-formatted return payload represents an HTTP/domain error."""
    if isinstance(res, dict):
        status_code = res.get("status_code")
        if isinstance(status_code, int) and status_code >= 400 and "error" in res:
            return True
        if res.get("ok") is False and "error" in res:
            return True
    return False


def extract_records(payload: Any, dialect: ResponseDialect | None = None) -> list[dict[str, Any]]:
    """Extract row dicts uniformly from any of the 4 supported response dialects."""
    del dialect
    if payload is None or is_api_error_result(payload):
        return []
    if isinstance(payload, list):
        return [dict(x) for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        if "items" in payload and isinstance(payload["items"], list):
            return [dict(x) for x in payload["items"] if isinstance(x, dict)]
        if "records" in payload and isinstance(payload["records"], list):
            return [dict(x) for x in payload["records"] if isinstance(x, dict)]
        if "data" in payload:
            inner = payload["data"]
            if isinstance(inner, list):
                return [dict(x) for x in inner if isinstance(x, dict)]
            if isinstance(inner, dict):
                return [dict(inner)]
        return [dict(payload)]
    return []


def extract_record(payload: Any, dialect: ResponseDialect | None = None) -> dict[str, Any] | None:
    """Extract a single record dict from any dialect or return None on empty/error payload."""
    del dialect
    if payload is None or is_api_error_result(payload):
        return None
    if isinstance(payload, dict):
        if "data" in payload and "status" in payload:
            inner = payload["data"]
            return dict(inner) if isinstance(inner, dict) else None
        return dict(payload)
    return None


def _coerce_for_sqlite(col: ColumnIR, value: Any) -> Any:
    if value is None:
        return None
    if col.col_type == "bool":
        return 1 if bool(value) else 0
    if col.col_type == "int":
        return int(value)
    if col.col_type == "float":
        return float(value)
    return str(value)


def _decode_from_sqlite(col: ColumnIR, value: Any) -> Any:
    if value is None:
        return None
    if col.col_type == "bool":
        return bool(value)
    if col.col_type == "int":
        return int(value)
    if col.col_type == "float":
        return float(value)
    return str(value)


def _parse_iso_dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _eval_amount_expr(expr: str, row_ctx: dict[str, Any]) -> float:
    cleaned = expr.strip()
    sign = 1.0
    if cleaned.startswith("-"):
        sign = -1.0
        cleaned = cleaned[1:].strip()
    elif cleaned.startswith("+"):
        cleaned = cleaned[1:].strip()

    if "*" in cleaned:
        left, right = [p.strip() for p in cleaned.split("*", 1)]
        lv = float(row_ctx[left]) if left in row_ctx else float(left)
        rv = float(row_ctx[right]) if right in row_ctx else float(right)
        return sign * lv * rv
    if cleaned in row_ctx:
        return sign * float(row_ctx[cleaned])
    return sign * float(cleaned)


def _resolve_template_value(
    val: Any,
    *,
    world_now: str,
    row_ctx: dict[str, Any],
    args_ctx: dict[str, Any],
    next_id_fn: Callable[[], str],
    agg_rows: Sequence[dict[str, Any]] = (),
) -> Any:
    if not isinstance(val, str):
        return val
    if val == "$now":
        return world_now
    if val == "$auto_id":
        return next_id_fn()
    if val == "$count":
        return len(agg_rows)
    if val.startswith("$sum:"):
        col = val.split(":", 1)[1]
        return sum(float(r.get(col) or 0.0) for r in agg_rows)
    if val.startswith("$record."):
        return row_ctx.get(val.split(".", 1)[1])
    if val.startswith("$item."):
        return row_ctx.get(val.split(".", 1)[1])
    if val.startswith("$arg."):
        return args_ctx.get(val.split(".", 1)[1])
    return val


def _check_safe_blob_path(raw_path: str) -> str:
    path = str(raw_path).strip()
    if not path or "\x00" in path or "\\" in path:
        raise CompiledApiError(
            "ERR_PATH_TRAVERSAL",
            400,
            f"Invalid blob path {raw_path!r}.",
            hint="Use clean forward-slash relative paths without backslashes or null bytes.",
        )
    parts = [p for p in path.split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise CompiledApiError(
            "ERR_PATH_TRAVERSAL",
            403,
            f"Path traversal blocked for {raw_path!r}.",
            hint="Remove '.' and '..' path segments.",
        )
    return "/" + "/".join(parts)


class CompiledApp:
    """Single compiled application backed by shared SQLite connection."""

    def __init__(
        self,
        *,
        app_ir: AppIR,
        world: "CompiledWorld",
        credentials: dict[str, str],
    ) -> None:
        self.app_ir = app_ir
        self.app_name = app_ir.name
        self._world = world
        self._credentials = credentials
        self._tokens: set[str] = set()
        self._endpoints: dict[str, tuple[dict[str, Any], Callable[..., Any], bool]] = {}
        self._endpoint_aliases: dict[str, dict[str, str]] = {}

    @property
    def credentials(self) -> dict[str, str]:
        return dict(self._credentials)

    def endpoint_names(self) -> list[str]:
        return list(self._endpoints.keys())

    def is_mutating(self, endpoint_name: str) -> bool:
        return self._endpoints[endpoint_name][2]

    def describe_endpoints(self) -> list[dict[str, str]]:
        return [
            {"name": name, "description": doc["description"]} for name, (doc, _fn, _mut) in self._endpoints.items()
        ]

    def get_doc(self, endpoint_name: str) -> dict[str, Any]:
        if endpoint_name not in self._endpoints:
            raise ValueError(f"App {self.app_name!r} has no endpoint {endpoint_name!r}")
        return json.loads(json.dumps(self._endpoints[endpoint_name][0]))

    def register(
        self,
        name: str,
        doc: dict[str, Any],
        fn: Callable[..., Any],
        *,
        is_mutating: bool,
        aliases: dict[str, str] | None = None,
    ) -> None:
        self._endpoints[name] = (doc, fn, is_mutating)
        self._endpoint_aliases[name] = dict(aliases or {})

    def get_param_aliases(self, endpoint_name: str) -> dict[str, str]:
        if endpoint_name not in self._endpoints:
            raise ValueError(f"App {self.app_name!r} has no endpoint {endpoint_name!r}")
        return dict(self._endpoint_aliases.get(endpoint_name, {}))

    def call(self, endpoint_name: str, **kwargs: Any) -> Any:
        if endpoint_name not in self._endpoints:
            raise AttributeError(f"App {self.app_name!r} has no endpoint {endpoint_name!r}")
        return self._endpoints[endpoint_name][1](**kwargs)

    def __getattr__(self, endpoint_name: str) -> Any:
        if endpoint_name.startswith("_"):
            raise AttributeError(endpoint_name)
        if endpoint_name not in self._endpoints:
            raise AttributeError(f"App {self.app_name!r} has no endpoint {endpoint_name!r}")
        return self._endpoints[endpoint_name][1]

    def __dir__(self) -> list[str]:
        return sorted(self._endpoints.keys())


class CompiledWorld:
    """Compiled in-memory SQLite world exposing callable apps and AppWorld-compatible docs."""

    def __init__(self, world_ir: WorldIR) -> None:
        self.world_ir = world_ir
        self.conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.table_map: dict[tuple[str, str], TableIR] = {}
        self.physical_names: dict[tuple[str, str], str] = {}
        self.apps: dict[str, CompiledApp] = {}
        self._savepoint_seq = 0
        self._id_counters: dict[tuple[str, str], int] = {}
        self._build_schema_and_seed()
        self._build_apps()

    def _next_savepoint(self) -> str:
        self._savepoint_seq += 1
        return f"sp_{self._savepoint_seq}"

    @contextmanager
    def _savepoint(self) -> Iterator[None]:
        sp = self._next_savepoint()
        counters_snapshot = dict(self._id_counters)
        self.conn.execute(f"SAVEPOINT {sp}")
        try:
            yield
        except Exception:
            self.conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
            self._id_counters = counters_snapshot
            self.conn.execute(f"RELEASE SAVEPOINT {sp}")
            raise
        else:
            self.conn.execute(f"RELEASE SAVEPOINT {sp}")

    def _phys(self, app_name: str, table_name: str) -> str:
        key = (app_name, table_name)
        if key not in self.physical_names:
            raise CompiledApiError("ERR_UNKNOWN_TABLE", 400, f"Unknown table {app_name}.{table_name}.")
        return self.physical_names[key]

    def _table_ir(self, app_name: str, table_name: str) -> TableIR:
        key = (app_name, table_name)
        if key not in self.table_map:
            raise CompiledApiError("ERR_UNKNOWN_TABLE", 400, f"Unknown table {app_name}.{table_name}.")
        return self.table_map[key]

    def _generate_id(self, app_name: str, table_name: str, prefix: str = "") -> str:
        tbl = self._table_ir(app_name, table_name)
        pk_col = get_pk_column(tbl)
        key = (app_name, table_name)
        self._id_counters[key] = self._id_counters.get(key, 1000) + 1
        seq = self._id_counters[key]
        if pk_col.col_type == "int":
            return str(seq)
        pref = prefix or table_name[:3].upper()
        if self.world_ir.id_style == "numeric":
            return str(seq)
        if self.world_ir.id_style == "slug":
            digest = hashlib.sha256(f"{app_name}:{table_name}:{seq}".encode()).hexdigest()[:6]
            return f"{pref.lower()}-{seq}-{digest}"
        return f"{pref}-{seq}"

    def _build_schema_and_seed(self) -> None:
        for app in self.world_ir.apps:
            for table in app.tables:
                phys = f"{app.name}__{table.name}"
                self.table_map[(app.name, table.name)] = table
                self.physical_names[(app.name, table.name)] = phys
                col_defs: list[str] = []
                for col in table.columns:
                    sql_type = _SQL_TYPE_MAP[col.col_type]
                    pk_part = " PRIMARY KEY" if col.name == table.primary_key else ""
                    null_part = "" if col.nullable else " NOT NULL"
                    col_defs.append(f"{_quote_ident(col.name)} {sql_type}{pk_part}{null_part}")
                ddl = f"CREATE TABLE {_quote_ident(phys)} ({', '.join(col_defs)})"
                self.conn.execute(ddl)

                col_names = [c.name for c in table.columns]
                placeholders = ", ".join("?" for _ in col_names)
                col_list = ", ".join(_quote_ident(c) for c in col_names)
                insert_sql = f"INSERT INTO {_quote_ident(phys)} ({col_list}) VALUES ({placeholders})"
                for row in table.seed_rows:
                    vals = [_coerce_for_sqlite(col, row.get(col.name, col.default)) for col in table.columns]
                    self.conn.execute(insert_sql, vals)
                self._id_counters[(app.name, table.name)] = 1000 + len(table.seed_rows)

    def _fetch_rows(
        self,
        app_name: str,
        table_name: str,
        *,
        where: dict[str, Any] | None = None,
        order_by_pk: bool = True,
    ) -> list[dict[str, Any]]:
        tbl = self._table_ir(app_name, table_name)
        phys = self._phys(app_name, table_name)
        sql = f"SELECT * FROM {_quote_ident(phys)}"
        params: list[Any] = []
        if where:
            clauses: list[str] = []
            col_map = {c.name: c for c in tbl.columns}
            for k, v in where.items():
                if k not in col_map:
                    continue
                clauses.append(f"{_quote_ident(k)} = ?")
                params.append(_coerce_for_sqlite(col_map[k], v))
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
        if order_by_pk:
            sql += f" ORDER BY {_quote_ident(tbl.primary_key)} ASC"
        cur = self.conn.execute(sql, params)
        rows = cur.fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            decoded: dict[str, Any] = {}
            for col in tbl.columns:
                decoded[col.name] = _decode_from_sqlite(col, r[col.name])
            out.append(decoded)
        return out

    def _project_row(self, tbl: TableIR, row: dict[str, Any], *, hide_prose_embedded: bool) -> dict[str, Any]:
        if not hide_prose_embedded or not tbl.prose_embedded_fields:
            return dict(row)
        hidden = set(tbl.prose_embedded_fields)
        return {k: v for k, v in row.items() if k not in hidden}

    def _insert_row(self, app_name: str, table_name: str, row_data: dict[str, Any]) -> dict[str, Any]:
        tbl = self._table_ir(app_name, table_name)
        phys = self._phys(app_name, table_name)
        col_names = [c.name for c in tbl.columns]
        vals = [_coerce_for_sqlite(col, row_data.get(col.name, col.default)) for col in tbl.columns]
        placeholders = ", ".join("?" for _ in col_names)
        col_list = ", ".join(_quote_ident(c) for c in col_names)
        try:
            self.conn.execute(f"INSERT INTO {_quote_ident(phys)} ({col_list}) VALUES ({placeholders})", vals)
        except sqlite3.IntegrityError as exc:
            raise CompiledApiError(
                "ERR_INTEGRITY", 409, f"Integrity error inserting into {table_name}: {exc}"
            ) from exc
        pk_val = row_data[tbl.primary_key]
        return self._fetch_rows(app_name, table_name, where={tbl.primary_key: pk_val})[0]

    def _update_row(self, app_name: str, table_name: str, pk_val: Any, updates: dict[str, Any]) -> dict[str, Any]:
        tbl = self._table_ir(app_name, table_name)
        phys = self._phys(app_name, table_name)
        col_map = {c.name: c for c in tbl.columns}
        assigns: list[str] = []
        params: list[Any] = []
        for k, v in updates.items():
            if k not in col_map or k == tbl.primary_key:
                continue
            col = col_map[k]
            if col.col_type == "enum" and v is not None and str(v) not in col.enum_values:
                raise CompiledApiError(
                    "ERR_INVALID_ENUM",
                    400,
                    f"Value {v!r} not in allowed enum {col.enum_values} for {table_name}.{k}.",
                )
            assigns.append(f"{_quote_ident(k)} = ?")
            params.append(_coerce_for_sqlite(col, v))
        if assigns:
            pk_col = col_map[tbl.primary_key]
            params.append(_coerce_for_sqlite(pk_col, pk_val))
            self.conn.execute(
                f"UPDATE {_quote_ident(phys)} SET {', '.join(assigns)} WHERE {_quote_ident(tbl.primary_key)} = ?",
                params,
            )
        return self._fetch_rows(app_name, table_name, where={tbl.primary_key: pk_val})[0]

    def _delete_row(self, app_name: str, table_name: str, pk_val: Any) -> None:
        tbl = self._table_ir(app_name, table_name)
        phys = self._phys(app_name, table_name)
        pk_col = get_pk_column(tbl)
        self.conn.execute(
            f"DELETE FROM {_quote_ident(phys)} WHERE {_quote_ident(tbl.primary_key)} = ?",
            [_coerce_for_sqlite(pk_col, pk_val)],
        )

    def _run_validators(
        self,
        validators: Sequence[ValidatorRule],
        *,
        app_name: str,
        table_name: str,
        row_ctx: dict[str, Any],
        existing_row: dict[str, Any] | None = None,
    ) -> None:
        world_now_dt = _parse_iso_dt(self.world_ir.world_now)
        for v in validators:
            if v.kind == "fk_exists":
                val = row_ctx.get(v.field)
                if val is None:
                    continue
                t_app, t_tbl = validator_target_ref(self.world_ir, v, app_name, table_name)
                t_ir = self._table_ir(t_app, t_tbl)
                t_col = v.target_column or t_ir.primary_key
                hits = self._fetch_rows(t_app, t_tbl, where={t_col: val})
                if not hits:
                    raise CompiledApiError(
                        "ERR_FK_NOT_FOUND",
                        404,
                        v.message or f"Referenced {t_app}.{t_tbl}.{t_col}={val!r} does not exist.",
                        hint=f"Verify {v.field} against {t_app}.{t_tbl}.",
                    )
            elif v.kind == "datetime_must_be_future":
                val = row_ctx.get(v.field)
                if val is None:
                    raise CompiledApiError("ERR_MISSING_DATETIME", 400, f"Missing datetime field {v.field!r}.")
                dt = parse_iso_datetime(str(val), default_tz=world_now_dt.tzinfo)
                if dt is None:
                    dt = _parse_iso_dt(str(val))
                if dt <= world_now_dt:
                    raise CompiledApiError(
                        "ERR_PAST_DATETIME",
                        422,
                        v.message
                        or f"{v.field}={val!r} must be strictly after world_now {self.world_ir.world_now!r}.",
                        hint="Pick a timestamp strictly in the future relative to world_now.",
                    )
            elif v.kind == "lte_field":
                lhs = float(row_ctx[v.field])
                rhs = float(row_ctx[v.compare_field or ""])
                if lhs > rhs:
                    raise CompiledApiError(
                        "ERR_LIMIT_EXCEEDED",
                        422,
                        v.message or f"{v.field} ({lhs}) exceeds {v.compare_field} ({rhs}).",
                    )
            elif v.kind in ("budget_lte_limit", "qty_lte_stock"):
                amt = float(row_ctx[v.field])
                t_app, t_tbl = validator_target_ref(self.world_ir, v, app_name, table_name)
                t_ir = self._table_ir(t_app, t_tbl)
                lookup_val = row_ctx.get(v.lookup_field or v.field)
                lookup_col = v.target_column or t_ir.primary_key
                hits = self._fetch_rows(t_app, t_tbl, where={lookup_col: lookup_val})
                if not hits:
                    raise CompiledApiError("ERR_FK_NOT_FOUND", 404, f"Target row {lookup_val!r} missing in {t_tbl}.")
                cap_col = validator_capacity_column(v)
                cap = float(hits[0][cap_col])
                if amt > cap:
                    err_code = "ERR_BUDGET_EXCEEDED" if v.kind == "budget_lte_limit" else "ERR_OUT_OF_STOCK"
                    raise CompiledApiError(
                        err_code,
                        409,
                        v.message or f"{v.field}={amt} exceeds available {t_tbl}.{cap_col}={cap}.",
                        hint=f"Available {cap_col} is {cap}.",
                    )
            elif v.kind == "unique_key":
                val = row_ctx.get(v.field)
                hits = self._fetch_rows(app_name, table_name, where={v.field: val})
                cur_pk = existing_row.get(self._table_ir(app_name, table_name).primary_key) if existing_row else None
                pk_name = self._table_ir(app_name, table_name).primary_key
                if any(h[pk_name] != cur_pk for h in hits):
                    raise CompiledApiError(
                        "ERR_DUPLICATE_KEY",
                        409,
                        v.message or f"Duplicate value {val!r} for unique key {table_name}.{v.field}.",
                    )
            elif v.kind == "status_in":
                cur_val = str(row_ctx.get(v.field, ""))
                if cur_val not in v.allowed_values:
                    raise CompiledApiError(
                        "ERR_INVALID_STATUS",
                        409,
                        v.message or f"{table_name}.{v.field}={cur_val!r} must be one of {v.allowed_values}.",
                    )
            elif v.kind == "immutable_if_status_in":
                src = existing_row if existing_row is not None else row_ctx
                status_field = v.field or "status"
                if str(src.get(status_field, "")) in v.allowed_values:
                    raise CompiledApiError(
                        "ERR_IMMUTABLE_STATE",
                        409,
                        v.message or f"Record is immutable when {status_field}={src.get(status_field)!r}.",
                    )

    def _apply_side_effects(
        self,
        *,
        app_name: str,
        deltas: Sequence[DeltaRule],
        also_updates: Sequence[AlsoUpdateRule],
        emit_rows: Sequence[EmitRowRule],
        row_ctx: dict[str, Any],
        args_ctx: dict[str, Any],
    ) -> None:
        for d in deltas:
            t_app, t_tbl = resolve_table_ref(self.world_ir, d.target_table, app_name)
            t_ir = self._table_ir(t_app, t_tbl)
            key_val = row_ctx.get(d.source_key_field, args_ctx.get(d.source_key_field))
            hits = self._fetch_rows(t_app, t_tbl, where={d.lookup_key_column: key_val})
            if not hits:
                raise CompiledApiError(
                    "ERR_DELTA_TARGET_NOT_FOUND",
                    404,
                    f"Delta target {t_app}.{t_tbl} ({d.lookup_key_column}={key_val!r}) not found.",
                )
            target_row = hits[0]
            delta_val = _eval_amount_expr(d.amount_expr, row_ctx)
            new_val = float(target_row[d.target_column]) + delta_val
            if d.min_value is not None and new_val < d.min_value:
                raise CompiledApiError(
                    "ERR_NEGATIVE_BALANCE",
                    409,
                    f"{t_tbl}.{d.target_column} would drop to {new_val} (< {d.min_value}).",
                )
            if d.max_field is not None and new_val > float(target_row[d.max_field]):
                raise CompiledApiError(
                    "ERR_EXCEEDS_MAX",
                    409,
                    f"{t_tbl}.{d.target_column} would reach {new_val} (> {target_row[d.max_field]}).",
                )
            t_col = next(c for c in t_ir.columns if c.name == d.target_column)
            stored = int(round(new_val)) if t_col.col_type == "int" else round(new_val, 6)
            self._update_row(t_app, t_tbl, target_row[t_ir.primary_key], {d.target_column: stored})

        for au in also_updates:
            t_app, t_tbl = resolve_table_ref(self.world_ir, au.target_table, app_name)
            t_ir = self._table_ir(t_app, t_tbl)
            key_val = row_ctx.get(au.source_key_field, args_ctx.get(au.source_key_field))
            hits = self._fetch_rows(t_app, t_tbl, where={au.lookup_key_column: key_val})
            if not hits:
                raise CompiledApiError(
                    "ERR_LINKED_TARGET_NOT_FOUND",
                    404,
                    f"Linked target {t_app}.{t_tbl} ({au.lookup_key_column}={key_val!r}) not found.",
                )
            resolved_updates = {
                k: _resolve_template_value(
                    v,
                    world_now=self.world_ir.world_now,
                    row_ctx=row_ctx,
                    args_ctx=args_ctx,
                    next_id_fn=lambda app_n=t_app, tbl_n=t_tbl: self._generate_id(app_n, tbl_n),
                )
                for k, v in au.set_fields.items()
            }
            self._update_row(t_app, t_tbl, hits[0][t_ir.primary_key], resolved_updates)

        for er in emit_rows:
            t_app, t_tbl = resolve_table_ref(self.world_ir, er.target_table, app_name)
            new_row = {
                k: _resolve_template_value(
                    v,
                    world_now=self.world_ir.world_now,
                    row_ctx=row_ctx,
                    args_ctx=args_ctx,
                    next_id_fn=lambda app_n=t_app, tbl_n=t_tbl: self._generate_id(app_n, tbl_n),
                )
                for k, v in er.row_template.items()
            }
            t_ir = self._table_ir(t_app, t_tbl)
            if t_ir.primary_key not in new_row or new_row[t_ir.primary_key] is None or new_row[t_ir.primary_key] == "":
                new_row[t_ir.primary_key] = self._generate_id(t_app, t_tbl)
            self._insert_row(t_app, t_tbl, new_row)

    def _app_response_dialect(self, app_ir: AppIR | None) -> ResponseDialect:
        if app_ir is not None and app_ir.response_dialect is not None:
            return app_ir.response_dialect
        return self.world_ir.response_dialect

    def _app_error_dialect(self, app_ir: AppIR | None) -> ErrorDialect:
        if app_ir is not None and app_ir.error_dialect is not None:
            return app_ir.error_dialect
        return self.world_ir.error_dialect

    def _app_api_messiness(self, app_ir: AppIR | None) -> str:
        if app_ir is not None and app_ir.api_messiness is not None:
            return app_ir.api_messiness
        return self.world_ir.api_messiness

    def _app_page_size(self, app_ir: AppIR | None) -> int:
        if app_ir is not None and app_ir.page_size is not None:
            return int(app_ir.page_size)
        return int(self.world_ir.page_size)

    def _format_success(
        self,
        payload: Any,
        *,
        app_ir: AppIR | None = None,
        is_list: bool = False,
        has_more: bool = False,
        next_page: int | None = None,
    ) -> Any:
        dialect = self._app_response_dialect(app_ir)
        if is_list:
            rows = list(payload)
            if dialect == "bare_list_dict":
                return rows
            if dialect == "paginated_items_has_more":
                return {"items": rows, "has_more": has_more}
            if dialect == "status_data_envelope":
                return {"status": "ok", "data": rows, "has_more": has_more}
            if dialect == "records_next_page":
                return {"records": rows, "next_page": next_page}
        if dialect == "status_data_envelope":
            return {"status": "ok", "data": payload}
        return payload

    def _raise_or_format_error(
        self,
        exc: CompiledApiError,
        *,
        app_ir: AppIR | None = None,
        is_not_found: bool = False,
    ) -> Any:
        ed: ErrorDialect = self._app_error_dialect(app_ir)
        if ed == "http_status_dict":
            return {
                "status_code": exc.status_code,
                "error": exc.code,
                "message": exc.raw_message,
            }
        if ed == "empty_result" and is_not_found:
            return None
        if ed == "terse_code":
            raise CompiledApiError(exc.code, exc.status_code, f"ERR:{exc.code}") from None
        hint_suffix = f" Hint: {exc.hint}" if exc.hint and self._app_api_messiness(app_ir) != "unguarded" else ""
        raise CompiledApiError(
            exc.code,
            exc.status_code,
            f"[{exc.code}] {exc.raw_message}{hint_suffix}",
            hint=exc.hint,
        ) from None

    def _make_credentials(self, app: AppIR) -> dict[str, str]:
        owner = self.world_ir.owner_profile
        raw = f"{self.world_ir.world_id}:{app.name}:{owner.email}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        return {
            "account_name": app.name,
            "email": owner.email,
            "password": f"pw_{app.name}_{digest}",
        }

    def _require_auth(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> None:
        if not ep.requires_auth or not app_obj.app_ir.requires_login:
            return
        if self._app_api_messiness(app_obj.app_ir) == "unguarded" and ep.kind in _UNGUARDED_READ_KINDS:
            return
        token_key = _style_name("access_token", self.world_ir.naming_style)
        tok = args.get("access_token") or args.get(token_key)
        if not tok or str(tok) not in app_obj._tokens:
            raise CompiledApiError(
                "ERR_UNAUTHORIZED",
                401,
                f"Invalid or missing session token for {app_obj.app_name}.{ep.name}.",
                hint=f"Call apis.{app_obj.app_name}.login(...) using credentials from show_account_passwords().",
            )

    def _build_apps(self) -> None:
        for app_ir in self.world_ir.apps:
            creds = self._make_credentials(app_ir)
            app_obj = CompiledApp(app_ir=app_ir, world=self, credentials=creds)
            for ep in app_ir.endpoints:
                self._compile_endpoint(app_obj, ep)
                if self._app_api_messiness(app_ir) == "bundled_overlapping" and ep.kind in (
                    "list_paginated",
                    "search",
                ):
                    alias_ep = ep.model_copy(update={"name": f"{ep.name}_bundled", "is_decoy": True})
                    self._compile_endpoint(app_obj, alias_ep)
            self.apps[app_ir.name] = app_obj

    def _build_endpoint_aliases(self, app_obj: CompiledApp, ep: EndpointIR) -> dict[str, str]:
        aliases: dict[str, str] = {}

        def _register_pair(raw_name: str) -> None:
            aliases[raw_name] = raw_name
            aliases[_to_camel(raw_name)] = raw_name

        standard_params = (
            "access_token",
            "page_index",
            "page_limit",
            "date_from",
            "date_to",
            "sort_by",
            "record_id",
            "group_by",
            "target_table",
            "target_id",
            "src_path",
            "dst_path",
            "action_name",
            "query",
            "tag",
            "prefix",
            "path",
            "content",
            "username",
            "password",
            "email",
        )
        for p in standard_params:
            _register_pair(p)

        if ep.table and (app_obj.app_name, ep.table) in self.table_map:
            tbl = self._table_ir(app_obj.app_name, ep.table)
            _register_pair(tbl.primary_key)
            for c in tbl.columns:
                _register_pair(c.name)

        for col in (
            ep.filterable_columns + ep.required_fields + ep.optional_fields + ep.writable_fields + ep.search_columns
        ):
            _register_pair(col)

        if ep.aggregate_spec is not None:
            for col in ep.aggregate_spec.filter_columns:
                _register_pair(col)
            if ep.aggregate_spec.group_by:
                _register_pair(ep.aggregate_spec.group_by)

        if ep.batch_spec is not None:
            _register_pair(ep.batch_spec.collection_owner_column)
            for mapping in (ep.batch_spec.parent_field_mapping, ep.batch_spec.child_field_mapping):
                for val in mapping.values():
                    if isinstance(val, str) and val.startswith("$arg."):
                        _register_pair(val.split(".", 1)[1])

        if ep.membership_spec is not None:
            _register_pair(ep.membership_spec.container_fk)
            _register_pair(ep.membership_spec.member_fk)
            for ef in ep.membership_spec.extra_fields:
                _register_pair(ef)

        if ep.blob_spec is not None:
            _register_pair(ep.blob_spec.path_column)
            _register_pair(ep.blob_spec.content_column)

        for alias, target in ep.legacy_param_aliases.items():
            aliases[alias] = target
            aliases.setdefault(_to_camel(alias), target)

        if self._app_api_messiness(app_obj.app_ir) == "legacy_quirky":
            if ep.kind in ("list_paginated", "search"):
                aliases.setdefault("page", "page_index")
                aliases.setdefault("limit", "page_limit")
            if ep.kind == "search":
                aliases.setdefault("q_text", "query")
        return aliases

    def _build_api_doc(self, app_obj: CompiledApp, ep: EndpointIR, is_mutating: bool) -> dict[str, Any]:
        style = self.world_ir.naming_style

        def p_dict(
            raw_name: str,
            ptype: str = "string",
            *,
            required: bool = False,
            desc: str = "",
            default: Any = None,
        ) -> dict[str, Any]:
            return {
                "name": _style_name(raw_name, style),
                "type": ptype,
                "required": required,
                "description": desc,
                "default": default,
                "constraints": [],
            }

        ep_desc = ep.description or f"{ep.kind} on {ep.table or app_obj.app_name}"
        app_mess = self._app_api_messiness(app_obj.app_ir)
        app_ps = self._app_page_size(app_obj.app_ir)
        params: list[dict[str, Any]] = []
        if ep.kind != "login" and ep.requires_auth and app_obj.app_ir.requires_login:
            tok_required = not (app_mess == "unguarded" and ep.kind in _UNGUARDED_READ_KINDS)
            params.append(
                p_dict(
                    "access_token",
                    "string",
                    required=tok_required,
                    desc=f"Session token from {app_obj.app_name}.login().",
                )
            )

        if ep.kind == "login":
            params.extend(
                [
                    p_dict("username", "string", required=False, desc="User email or handle."),
                    p_dict("password", "string", required=True, desc="Account password."),
                ]
            )
            method = "POST"
        elif ep.kind == "list_paginated":
            for col in ep.filterable_columns:
                params.append(p_dict(col, "string", required=False, desc=f"Optional filter on {col}."))
            if ep.date_column:
                params.append(p_dict("date_from", "string", required=False, desc="Inclusive ISO start datetime."))
                params.append(p_dict("date_to", "string", required=False, desc="Inclusive ISO end datetime."))
            params.append(
                p_dict(
                    "sort_by",
                    "string",
                    required=False,
                    desc="Optional sort column (prefix '-' for descending).",
                )
            )
            params.append(p_dict("page_index", "integer", required=False, desc="0-based page index.", default=0))
            params.append(
                p_dict(
                    "page_limit",
                    "integer",
                    required=False,
                    desc=f"Page size (default {app_ps}).",
                    default=app_ps,
                )
            )
            method = "GET"
        elif ep.kind == "search":
            params.append(p_dict("query", "string", required=False, desc="Substring query across searchable columns."))
            if ep.tag_column:
                params.append(p_dict("tag", "string", required=False, desc=f"Optional filter on {ep.tag_column}."))
            for col in ep.filterable_columns:
                params.append(p_dict(col, "string", required=False, desc=f"Exact filter on {col}."))
            if ep.date_column:
                params.append(p_dict("date_from", "string", required=False, desc="Inclusive ISO start datetime."))
                params.append(p_dict("date_to", "string", required=False, desc="Inclusive ISO end datetime."))
            params.append(
                p_dict(
                    "sort_by",
                    "string",
                    required=False,
                    desc="Optional sort column (prefix '-' for descending).",
                )
            )
            params.append(p_dict("page_index", "integer", required=False, desc="0-based page index.", default=0))
            params.append(
                p_dict(
                    "page_limit",
                    "integer",
                    required=False,
                    desc=f"Page size (default {app_ps}).",
                    default=app_ps,
                )
            )
            method = "GET"
        elif ep.kind == "get_by_id":
            tbl = self._table_ir(app_obj.app_name, ep.table)
            params.append(p_dict(tbl.primary_key, "string", required=True, desc=f"Primary key {tbl.primary_key}."))
            method = "GET"
        elif ep.kind == "aggregate_compute":
            spec = ep.aggregate_spec
            if spec:
                for col in spec.filter_columns:
                    params.append(p_dict(col, "string", required=False, desc=f"Optional filter on {col}."))
            method = "GET"
        elif ep.kind in ("create", "update", "delete"):
            tbl = self._table_ir(app_obj.app_name, ep.table)
            if ep.kind in ("update", "delete"):
                params.append(p_dict(tbl.primary_key, "string", required=True, desc=f"Target {tbl.primary_key}."))
            seen_f = set(ep.required_fields) | ({tbl.primary_key} if ep.kind in ("update", "delete") else set())
            for f in ep.required_fields:
                params.append(p_dict(f, "any", required=True, desc=f"Required field {f}."))
            for f in ep.writable_fields:
                if f not in seen_f:
                    params.append(p_dict(f, "any", required=False, desc=f"Optional field {f}."))
                    seen_f.add(f)
            for f in ep.optional_fields:
                if f not in seen_f:
                    params.append(p_dict(f, "any", required=False, desc=f"Optional field {f}."))
                    seen_f.add(f)
            method = "DELETE" if ep.kind == "delete" else ("POST" if ep.kind == "create" else "PATCH")
        elif ep.kind == "state_transition":
            tbl = self._table_ir(app_obj.app_name, ep.table)
            params.append(p_dict(tbl.primary_key, "string", required=True, desc=f"Target {tbl.primary_key}."))
            try:
                sm = self._find_state_machine(app_obj.app_ir, ep)
            except CompiledApiError:
                sm = None
            if sm is not None:
                relevant = (
                    [r for r in sm.transitions if r.action_name == ep.action_name]
                    if ep.action_name
                    else list(sm.transitions)
                )
                valid_actions = list(dict.fromkeys(r.action_name for r in relevant))
                edge_strs = [f"{r.action_name} ({r.from_state} -> {r.to_state})" for r in relevant]
            else:
                valid_actions = []
                edge_strs = []
            if not ep.action_name:
                action_desc = (
                    f"Transition action name. Valid actions: {', '.join(edge_strs)}."
                    if edge_strs
                    else "Transition action name."
                )
                action_param = p_dict("action_name", "string", required=True, desc=action_desc)
                if valid_actions:
                    action_param["constraints"] = [f"value in {valid_actions!r}"]
                params.append(action_param)
            if edge_strs:
                edge_summary = f"Transitions: {', '.join(edge_strs)}."
                if edge_summary not in ep_desc:
                    ep_desc = f"{ep_desc.rstrip()} {edge_summary}".strip()
            for f in ep.optional_fields:
                params.append(p_dict(f, "any", required=False, desc=f"Optional field {f}."))
            method = "POST"
        elif ep.kind == "batch_from_collection":
            spec = ep.batch_spec
            if spec:
                params.append(
                    p_dict(
                        spec.collection_owner_column,
                        "string",
                        required=False,
                        desc=f"Owner key for {spec.collection_table}.",
                    )
                )
            for f in ep.required_fields:
                params.append(p_dict(f, "any", required=True, desc=f"Required field {f}."))
            for f in ep.optional_fields:
                params.append(p_dict(f, "any", required=False, desc=f"Optional field {f}."))
            method = "POST"
        elif ep.kind == "collection_membership":
            mspec = ep.membership_spec
            if mspec:
                params.append(p_dict(mspec.container_fk, "string", required=True, desc="Container identifier."))
                if mspec.action != "list":
                    params.append(p_dict(mspec.member_fk, "string", required=True, desc="Member identifier."))
                for ef in mspec.extra_fields:
                    params.append(p_dict(ef, "any", required=False, desc=f"Optional field {ef}."))
                method = "GET" if mspec.action == "list" else ("DELETE" if mspec.action == "remove" else "POST")
            else:
                method = "POST"
        else:
            bspec = ep.blob_spec
            method = "GET" if (bspec and bspec.action in ("list_path", "read")) else "POST"
            if bspec:
                if bspec.action == "list_path":
                    params.append(p_dict("prefix", "string", required=False, desc="Directory prefix.", default="/"))
                elif bspec.action in ("read", "delete"):
                    params.append(p_dict("path", "string", required=True, desc="Blob path."))
                elif bspec.action == "write":
                    params.append(p_dict("path", "string", required=True, desc="Blob path."))
                    params.append(p_dict("content", "string", required=True, desc="Blob text content."))
                elif bspec.action == "move":
                    params.append(p_dict("src_path", "string", required=True, desc="Source blob path."))
                    params.append(p_dict("dst_path", "string", required=True, desc="Destination blob path."))
                elif bspec.action == "attach_to_record":
                    params.append(p_dict("path", "string", required=True, desc="Blob path to attach."))
                    params.append(p_dict("target_table", "string", required=True, desc="Target table name."))
                    params.append(p_dict("target_id", "string", required=True, desc="Target record ID."))

        if app_mess == "legacy_quirky" and ep.legacy_param_aliases:
            existing_names = {p["name"] for p in params}
            for alias, target in sorted(ep.legacy_param_aliases.items()):
                if alias not in existing_names:
                    params.append(
                        {
                            "name": alias,
                            "type": "any",
                            "required": False,
                            "description": f"Legacy alias for {target}.",
                            "default": None,
                            "constraints": [],
                        }
                    )

        return {
            "app_name": app_obj.app_name,
            "api_name": ep.name,
            "path": f"/{app_obj.app_name}/{ep.name}",
            "method": method,
            "description": ep_desc,
            "parameters": params,
            "response_schemas": {
                "dialect": self._app_response_dialect(app_obj.app_ir),
                "error_dialect": self._app_error_dialect(app_obj.app_ir),
                "page_size": app_ps,
                "is_mutating": is_mutating,
            },
        }

    def _compile_endpoint(self, app_obj: CompiledApp, ep: EndpointIR) -> None:
        aliases = self._build_endpoint_aliases(app_obj, ep)
        is_mutating = is_mutating_endpoint(ep)
        doc = self._build_api_doc(app_obj, ep, is_mutating)

        def endpoint_fn(**raw_kwargs: Any) -> Any:
            args = _normalize_kwargs(raw_kwargs, aliases)
            try:
                if ep.kind == "login":
                    return self._exec_login(app_obj, args)
                self._require_auth(app_obj, ep, args)
                if ep.kind == "list_paginated":
                    return self._exec_list_paginated(app_obj, ep, args)
                if ep.kind == "search":
                    return self._exec_search(app_obj, ep, args)
                if ep.kind == "get_by_id":
                    return self._exec_get_by_id(app_obj, ep, args)
                if ep.kind == "aggregate_compute":
                    return self._exec_aggregate(app_obj, ep, args)
                if ep.kind in ("create", "update", "delete"):
                    return self._exec_crud(app_obj, ep, args)
                if ep.kind == "state_transition":
                    return self._exec_state_transition(app_obj, ep, args)
                if ep.kind == "batch_from_collection":
                    return self._exec_batch(app_obj, ep, args)
                if ep.kind == "collection_membership":
                    return self._exec_membership(app_obj, ep, args)
                if ep.kind == "blob_store":
                    return self._exec_blob(app_obj, ep, args)
                raise CompiledApiError("ERR_UNSUPPORTED_ENDPOINT", 500, f"Unsupported endpoint kind {ep.kind!r}.")
            except CompiledApiError as exc:
                is_nf = exc.status_code == 404 and ep.kind in ("get_by_id", "list_paginated", "search")
                return self._raise_or_format_error(exc, app_ir=app_obj.app_ir, is_not_found=is_nf)

        app_obj.register(ep.name, doc, endpoint_fn, is_mutating=is_mutating, aliases=aliases)

    def _exec_login(self, app_obj: CompiledApp, args: dict[str, Any]) -> Any:
        creds = app_obj.credentials
        username = args.get("username") or args.get("email") or creds["email"]
        password = args.get("password")
        valid_users = {creds["email"], self.world_ir.owner_profile.handle, self.world_ir.owner_profile.name}
        if str(username) not in valid_users or str(password) != creds["password"]:
            raise CompiledApiError(
                "ERR_INVALID_CREDENTIALS",
                401,
                f"Invalid login credentials for {app_obj.app_name}.",
                hint="Read credentials via apis.supervisor.show_account_passwords() and profile via show_profile().",
            )
        digest = hashlib.sha256(f"{app_obj.app_name}:{len(app_obj._tokens)}:{creds['password']}".encode()).hexdigest()[
            :16
        ]
        token = f"tok_{app_obj.app_name}_{digest}"
        app_obj._tokens.add(token)
        tok_key = _style_name("access_token", self.world_ir.naming_style)
        return self._format_success({tok_key: token}, app_ir=app_obj.app_ir)

    def _filter_rows_common(
        self,
        app_obj: CompiledApp,
        ep: EndpointIR,
        args: dict[str, Any],
    ) -> tuple[TableIR, list[dict[str, Any]]]:
        tbl = self._table_ir(app_obj.app_name, ep.table)
        where = {col: args[col] for col in ep.filterable_columns if col in args and args[col] is not None}
        rows = self._fetch_rows(app_obj.app_name, ep.table, where=where)
        if ep.date_column:
            world_tz = _parse_iso_dt(self.world_ir.world_now).tzinfo

            def _normalize_dt(raw: Any, *, end_of_day_if_date_only: bool = False) -> datetime:
                s = str(raw).strip()
                dt = _parse_iso_dt(s)
                if end_of_day_if_date_only and len(s) == 10 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
                    dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
                if dt.tzinfo is None and world_tz is not None:
                    dt = dt.replace(tzinfo=world_tz)
                return dt

            date_from = args.get("date_from")
            date_to = args.get("date_to")
            if date_from is not None:
                df = _normalize_dt(date_from)
                rows = [r for r in rows if r.get(ep.date_column) and _normalize_dt(r[ep.date_column]) >= df]
            if date_to is not None:
                dt_end = _normalize_dt(date_to, end_of_day_if_date_only=True)
                rows = [r for r in rows if r.get(ep.date_column) and _normalize_dt(r[ep.date_column]) <= dt_end]
        raw_sort = args.get("sort_by")
        if raw_sort is not None and str(raw_sort).strip():
            sort_spec = str(raw_sort).strip()
            descending = sort_spec.startswith("-")
            sort_col_raw = sort_spec[1:] if sort_spec[0] in ("-", "+") else sort_spec
            col_names = {c.name for c in tbl.columns}
            sort_col = (
                sort_col_raw
                if sort_col_raw in col_names
                else next((c.name for c in tbl.columns if _to_camel(c.name) == sort_col_raw), None)
            )
            if sort_col is not None and not (ep.hide_prose_embedded and sort_col in tbl.prose_embedded_fields):
                rows = sorted(
                    rows,
                    key=lambda r: (
                        r.get(sort_col) is None,
                        ""
                        if r.get(sort_col) is None
                        else str(r.get(sort_col))
                        if isinstance(r.get(sort_col), str)
                        else r.get(sort_col),
                    ),
                    reverse=descending,
                )
        return tbl, rows

    def _paginate_and_format(
        self,
        app_obj: CompiledApp,
        tbl: TableIR,
        ep: EndpointIR,
        rows: list[dict[str, Any]],
        args: dict[str, Any],
    ) -> Any:
        page_index = max(0, int(args.get("page_index") or 0))
        app_ps = self._app_page_size(app_obj.app_ir)
        req_limit = int(args.get("page_limit") or app_ps)
        limit = max(1, min(req_limit, app_ps))
        start = page_index * limit
        end = start + limit
        sliced = [self._project_row(tbl, r, hide_prose_embedded=ep.hide_prose_embedded) for r in rows[start:end]]
        has_more = end < len(rows)
        next_page = (page_index + 1) if has_more else None
        return self._format_success(
            sliced, app_ir=app_obj.app_ir, is_list=True, has_more=has_more, next_page=next_page
        )

    def _exec_list_paginated(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        tbl, rows = self._filter_rows_common(app_obj, ep, args)
        return self._paginate_and_format(app_obj, tbl, ep, rows, args)

    def _exec_search(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        tbl, rows = self._filter_rows_common(app_obj, ep, args)
        tag = args.get("tag")
        if tag is not None and ep.tag_column:
            tag_l = str(tag).strip().lower()
            rows = [r for r in rows if tag_l in str(r.get(ep.tag_column, "")).lower()]
        query = args.get("query")
        if query is not None and str(query).strip():
            q_l = str(query).strip().lower()
            search_cols = ep.search_columns or tuple(
                c.name for c in tbl.columns if c.col_type in ("str", "enum", "datetime")
            )
            rows = [
                r
                for r in rows
                if any(
                    q_l in str(r.get(col, "")).lower() for col in search_cols if col not in tbl.prose_embedded_fields
                )
            ]
        return self._paginate_and_format(app_obj, tbl, ep, rows, args)

    def _exec_get_by_id(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        tbl = self._table_ir(app_obj.app_name, ep.table)
        pk_val = _extract_pk_arg(args, tbl.primary_key)
        if pk_val is None:
            raise CompiledApiError("ERR_MISSING_ID", 400, f"Missing primary key argument {tbl.primary_key!r}.")
        hits = self._fetch_rows(app_obj.app_name, ep.table, where={tbl.primary_key: pk_val})
        if not hits:
            raise CompiledApiError(
                "ERR_NOT_FOUND",
                404,
                f"No record found in {app_obj.app_name}.{ep.table} for {tbl.primary_key}={pk_val!r}.",
                hint=f"List records from {app_obj.app_name} first.",
            )
        out = self._project_row(tbl, hits[0], hide_prose_embedded=ep.hide_prose_embedded)
        for nc in ep.nested_children:
            c_app, c_tbl = resolve_table_ref(self.world_ir, nc.table, app_obj.app_name)
            c_ir = self._table_ir(c_app, c_tbl)
            children = self._fetch_rows(c_app, c_tbl, where={nc.fk_column: hits[0][tbl.primary_key]})
            out[nc.alias] = [
                self._project_row(c_ir, ch, hide_prose_embedded=ep.hide_prose_embedded) for ch in children
            ]
        return self._format_success(out, app_ir=app_obj.app_ir)

    def _exec_aggregate(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        spec = ep.aggregate_spec
        if spec is None:
            raise CompiledApiError("ERR_BAD_CONFIG", 500, f"aggregate_compute {ep.name} missing aggregate_spec.")
        t_app, t_tbl = resolve_table_ref(self.world_ir, spec.table, app_obj.app_name)
        where = {col: args[col] for col in spec.filter_columns if col in args and args[col] is not None}
        rows = self._fetch_rows(t_app, t_tbl, where=where)

        def compute_group(group_rows: list[dict[str, Any]]) -> Any:
            if spec.op == "count":
                return len(group_rows)
            if not group_rows:
                return 0.0
            if spec.op == "sum":
                return round(sum(float(r[spec.field]) for r in group_rows), 6)
            if spec.op == "avg":
                return round(sum(float(r[spec.field]) for r in group_rows) / len(group_rows), 6)
            if spec.op == "min":
                return min(float(r[spec.field]) for r in group_rows)
            if spec.op == "max":
                return max(float(r[spec.field]) for r in group_rows)
            if spec.op == "diff":
                sec = spec.secondary_field or spec.field
                return round(sum(float(r[spec.field]) - float(r[sec]) for r in group_rows), 6)
            if spec.op == "rate_formula":
                total = sum(float(r[spec.field]) for r in group_rows)
                return round(spec.rate * total + spec.flat_fee, 6)
            return 0

        if spec.group_by:
            grouped: dict[Any, list[dict[str, Any]]] = {}
            for r in rows:
                grouped.setdefault(r.get(spec.group_by), []).append(r)
            out_dict = {str(k): compute_group(v) for k, v in sorted(grouped.items(), key=lambda kv: str(kv[0]))}
            return self._format_success({"groups": out_dict, "count": len(rows)}, app_ir=app_obj.app_ir)
        return self._format_success({spec.result_key: compute_group(rows), "count": len(rows)}, app_ir=app_obj.app_ir)

    def _exec_crud(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        tbl = self._table_ir(app_obj.app_name, ep.table)
        table_sms = [sm for sm in app_obj.app_ir.state_machines if sm.table == ep.table]
        sm_status_cols = {sm.status_column for sm in table_sms}
        with self._savepoint():
            if ep.kind == "create":
                if self._app_api_messiness(app_obj.app_ir) != "unguarded":
                    missing = [f for f in ep.required_fields if f not in args or args[f] is None]
                    if missing:
                        raise CompiledApiError(
                            "ERR_MISSING_FIELDS",
                            400,
                            f"Missing required fields: {', '.join(missing)}.",
                        )
                row_data: dict[str, Any] = {}
                for col in tbl.columns:
                    if col.name in args:
                        row_data[col.name] = args[col.name]
                    elif col.name == tbl.primary_key:
                        row_data[col.name] = self._generate_id(app_obj.app_name, ep.table, prefix=ep.id_prefix)
                    elif col.name in ("created_at", "updated_at") and col.col_type == "datetime":
                        row_data[col.name] = self.world_ir.world_now
                    elif col.name == tbl.owner_column:
                        row_data[col.name] = self.world_ir.owner_profile.email
                    else:
                        row_data[col.name] = col.default
                pk_col_ir = get_pk_column(tbl)
                if pk_col_ir.col_type == "int":
                    row_data[tbl.primary_key] = int(row_data[tbl.primary_key])
                for sm in table_sms:
                    raw_st = row_data.get(sm.status_column)
                    if raw_st is None:
                        row_data[sm.status_column] = sm.initial_states[0]
                    elif str(raw_st) not in sm.initial_states:
                        raise CompiledApiError(
                            "ERR_STATE_MACHINE_BYPASS",
                            409,
                            f"Cannot create {ep.table} in state {raw_st!r}; allowed initial states: {sm.initial_states}.",
                        )
                for col in tbl.columns:
                    if (
                        col.col_type == "enum"
                        and row_data.get(col.name) is not None
                        and str(row_data[col.name]) not in col.enum_values
                    ):
                        raise CompiledApiError(
                            "ERR_INVALID_ENUM",
                            400,
                            f"Invalid enum value {row_data[col.name]!r} for {col.name}.",
                        )
                self._run_validators(
                    ep.validators,
                    app_name=app_obj.app_name,
                    table_name=ep.table,
                    row_ctx=row_data,
                )
                created = self._insert_row(app_obj.app_name, ep.table, row_data)
                self._apply_side_effects(
                    app_name=app_obj.app_name,
                    deltas=ep.delta,
                    also_updates=ep.also_update,
                    emit_rows=ep.emit_row,
                    row_ctx=created,
                    args_ctx=args,
                )
                result_payload: Any = self._project_row(tbl, created, hide_prose_embedded=ep.hide_prose_embedded)
            else:
                pk_val = _extract_pk_arg(args, tbl.primary_key)
                if pk_val is None:
                    raise CompiledApiError("ERR_MISSING_ID", 400, f"Missing primary key {tbl.primary_key!r}.")
                hits = self._fetch_rows(app_obj.app_name, ep.table, where={tbl.primary_key: pk_val})
                if not hits:
                    raise CompiledApiError(
                        "ERR_NOT_FOUND",
                        404,
                        f"Record {pk_val!r} not found in {app_obj.app_name}.{ep.table}.",
                    )
                existing = hits[0]
                if ep.kind == "update":
                    for status_col in sm_status_cols:
                        if status_col in args and args[status_col] is not None:
                            raise CompiledApiError(
                                "ERR_STATE_MACHINE_BYPASS",
                                409,
                                f"Generic update endpoint {ep.name!r} cannot mutate StateMachineIR column "
                                f"{ep.table}.{status_col}.",
                            )
                    allowed_w = (
                        set(ep.writable_fields or tuple(c.name for c in tbl.columns if c.name != tbl.primary_key))
                        - sm_status_cols
                    )
                    updates = {k: v for k, v in args.items() if k in allowed_w}
                    merged = {**existing, **updates}
                    self._run_validators(
                        ep.validators,
                        app_name=app_obj.app_name,
                        table_name=ep.table,
                        row_ctx=merged,
                        existing_row=existing,
                    )
                    updated = self._update_row(app_obj.app_name, ep.table, existing[tbl.primary_key], updates)
                    self._apply_side_effects(
                        app_name=app_obj.app_name,
                        deltas=ep.delta,
                        also_updates=ep.also_update,
                        emit_rows=ep.emit_row,
                        row_ctx=updated,
                        args_ctx=args,
                    )
                    result_payload = self._project_row(tbl, updated, hide_prose_embedded=ep.hide_prose_embedded)
                    if isinstance(result_payload, dict):
                        for k in updates:
                            if k in updated:
                                result_payload[k] = updated[k]
                else:
                    self._run_validators(
                        ep.validators,
                        app_name=app_obj.app_name,
                        table_name=ep.table,
                        row_ctx=existing,
                        existing_row=existing,
                    )
                    self._apply_side_effects(
                        app_name=app_obj.app_name,
                        deltas=ep.delta,
                        also_updates=ep.also_update,
                        emit_rows=ep.emit_row,
                        row_ctx=existing,
                        args_ctx=args,
                    )
                    self._delete_row(app_obj.app_name, ep.table, existing[tbl.primary_key])
                    result_payload = {"deleted": True, tbl.primary_key: existing[tbl.primary_key]}
        return self._format_success(result_payload, app_ir=app_obj.app_ir)

    def _find_state_machine(self, app_ir: AppIR, ep: EndpointIR) -> StateMachineIR:
        sm = _find_state_machine_ir(app_ir, ep)
        if sm is not None:
            return sm
        raise CompiledApiError("ERR_MISSING_STATE_MACHINE", 500, f"No StateMachineIR bound to {ep.name!r}.")

    def _exec_state_transition(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        sm = self._find_state_machine(app_obj.app_ir, ep)
        tbl = self._table_ir(app_obj.app_name, sm.table)
        pk_val = _extract_pk_arg(args, tbl.primary_key)
        if pk_val is None:
            raise CompiledApiError("ERR_MISSING_ID", 400, f"Missing {tbl.primary_key!r}.")
        action = str(ep.action_name or args.get("action_name") or args.get("action") or "").strip()
        if not action:
            raise CompiledApiError("ERR_MISSING_ACTION", 400, "Missing state transition action_name.")

        with self._savepoint():
            hits = self._fetch_rows(app_obj.app_name, sm.table, where={tbl.primary_key: pk_val})
            if not hits:
                raise CompiledApiError("ERR_NOT_FOUND", 404, f"Record {pk_val!r} not found in {sm.table}.")
            existing = hits[0]
            cur_state = str(existing[sm.status_column])

            matching_rules: list[TransitionRule] = [
                r for r in sm.transitions if r.action_name == action and r.from_state == cur_state
            ]
            if not matching_rules:
                idemp_target = next(
                    (
                        r
                        for r in sm.transitions
                        if r.action_name == action and r.to_state == cur_state and r.idempotent
                    ),
                    None,
                )
                if idemp_target is not None:
                    return self._format_success(
                        self._project_row(tbl, existing, hide_prose_embedded=ep.hide_prose_embedded),
                        app_ir=app_obj.app_ir,
                    )
                if cur_state in sm.terminal_states:
                    raise CompiledApiError(
                        "ERR_TERMINAL_STATE",
                        409,
                        f"Record {pk_val!r} is already in terminal state {cur_state!r}; cannot execute {action!r}.",
                    )
                raise CompiledApiError(
                    "ERR_INVALID_TRANSITION",
                    409,
                    f"Cannot perform {action!r} from state {cur_state!r} on {sm.table}.",
                )

            rule = matching_rules[0]
            updates = {k: v for k, v in args.items() if k in ep.optional_fields}
            updates[sm.status_column] = rule.to_state
            if any(c.name == "updated_at" for c in tbl.columns) and "updated_at" not in updates:
                updates["updated_at"] = self.world_ir.world_now
            merged = {**existing, **updates}

            self._run_validators(
                list(ep.validators) + list(rule.guards),
                app_name=app_obj.app_name,
                table_name=sm.table,
                row_ctx=merged,
                existing_row=existing,
            )
            updated = self._update_row(app_obj.app_name, sm.table, existing[tbl.primary_key], updates)
            self._apply_side_effects(
                app_name=app_obj.app_name,
                deltas=list(ep.delta) + list(rule.delta),
                also_updates=list(ep.also_update) + list(rule.also_update),
                emit_rows=list(ep.emit_row) + list(rule.emit_row),
                row_ctx=updated,
                args_ctx=args,
            )
        return self._format_success(
            self._project_row(tbl, updated, hide_prose_embedded=ep.hide_prose_embedded),
            app_ir=app_obj.app_ir,
        )

    def _exec_batch(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        spec = ep.batch_spec
        if spec is None:
            raise CompiledApiError("ERR_BAD_CONFIG", 500, f"batch_from_collection {ep.name} missing batch_spec.")
        raw_owner = args.get(spec.collection_owner_column)
        owner_val = self.world_ir.owner_profile.email if (raw_owner is None or raw_owner == "") else raw_owner
        col_tbl = self._table_ir(app_obj.app_name, spec.collection_table)
        parent_tbl = self._table_ir(app_obj.app_name, spec.parent_table)
        child_tbl = self._table_ir(app_obj.app_name, spec.child_table)

        with self._savepoint():
            items = self._fetch_rows(
                app_obj.app_name,
                spec.collection_table,
                where={spec.collection_owner_column: owner_val},
            )
            if not items:
                raise CompiledApiError(
                    "ERR_EMPTY_COLLECTION",
                    400,
                    f"Collection {spec.collection_table} is empty for {owner_val!r}.",
                )

            parent_id = self._generate_id(app_obj.app_name, spec.parent_table, prefix=spec.parent_id_prefix)
            parent_row: dict[str, Any] = {parent_tbl.primary_key: parent_id}
            if parent_tbl.owner_column:
                parent_row[parent_tbl.owner_column] = owner_val
            for col in parent_tbl.columns:
                if col.name in parent_row:
                    continue
                if col.name in spec.parent_field_mapping:
                    parent_row[col.name] = _resolve_template_value(
                        spec.parent_field_mapping[col.name],
                        world_now=self.world_ir.world_now,
                        row_ctx=args,
                        args_ctx=args,
                        next_id_fn=lambda: parent_id,
                        agg_rows=items,
                    )
                elif col.name in args:
                    parent_row[col.name] = args[col.name]
                else:
                    parent_row[col.name] = col.default

            self._run_validators(
                list(ep.validators) + list(spec.parent_validators),
                app_name=app_obj.app_name,
                table_name=spec.parent_table,
                row_ctx=parent_row,
            )
            inserted_parent = self._insert_row(app_obj.app_name, spec.parent_table, parent_row)

            inserted_children: list[dict[str, Any]] = []
            for item in items:
                item_ctx = {**args, **item}
                self._run_validators(
                    spec.per_item_validators,
                    app_name=app_obj.app_name,
                    table_name=spec.child_table,
                    row_ctx=item_ctx,
                )
                self._apply_side_effects(
                    app_name=app_obj.app_name,
                    deltas=spec.per_item_delta,
                    also_updates=(),
                    emit_rows=(),
                    row_ctx=item_ctx,
                    args_ctx=args,
                )
                child_id = self._generate_id(app_obj.app_name, spec.child_table, prefix=spec.child_id_prefix)
                child_row: dict[str, Any] = {
                    child_tbl.primary_key: child_id,
                    spec.child_parent_fk: parent_id,
                }
                for col in child_tbl.columns:
                    if col.name in child_row:
                        continue
                    if col.name in spec.child_field_mapping:
                        child_row[col.name] = _resolve_template_value(
                            spec.child_field_mapping[col.name],
                            world_now=self.world_ir.world_now,
                            row_ctx=item,
                            args_ctx=args,
                            next_id_fn=lambda cid=child_id: cid,
                            agg_rows=items,
                        )
                    elif col.name in item:
                        child_row[col.name] = item[col.name]
                    else:
                        child_row[col.name] = col.default
                inserted_children.append(self._insert_row(app_obj.app_name, spec.child_table, child_row))

            self._apply_side_effects(
                app_name=app_obj.app_name,
                deltas=list(ep.delta) + list(spec.parent_delta),
                also_updates=ep.also_update,
                emit_rows=ep.emit_row,
                row_ctx=inserted_parent,
                args_ctx=args,
            )

            if spec.clear_collection:
                for item in items:
                    self._delete_row(app_obj.app_name, spec.collection_table, item[col_tbl.primary_key])
        out = self._project_row(parent_tbl, inserted_parent, hide_prose_embedded=ep.hide_prose_embedded)
        out["items"] = [
            self._project_row(child_tbl, ch, hide_prose_embedded=ep.hide_prose_embedded) for ch in inserted_children
        ]
        return self._format_success(out, app_ir=app_obj.app_ir)

    def _check_membership_fks(self, app_obj: CompiledApp, spec: Any, container_id: Any, member_id: Any) -> None:
        tbl = self._table_ir(app_obj.app_name, spec.table)
        col_map = {c.name: c for c in tbl.columns}
        for fk_col_name, val, override_tbl in (
            (spec.container_fk, container_id, spec.container_target_table),
            (spec.member_fk, member_id, spec.member_target_table),
        ):
            if val is None:
                continue
            target = resolve_membership_fk_target(
                self.world_ir,
                app_obj.app_name,
                col_map[fk_col_name],
                override_tbl,
                table_map=self.table_map,
            )
            if target is None:
                continue
            t_app, t_tbl, t_col = target
            try:
                hits = self._fetch_rows(t_app, t_tbl, where={t_col: val})
            except (ValueError, TypeError) as exc:
                raise CompiledApiError(
                    "ERR_INVALID_FK_TYPE",
                    400,
                    f"Invalid type for {t_app}.{t_tbl}.{t_col}={val!r}: {exc}",
                ) from exc
            if not hits:
                raise CompiledApiError(
                    "ERR_FK_NOT_FOUND",
                    404,
                    f"Target {t_app}.{t_tbl}.{t_col}={val!r} does not exist.",
                )

    def _exec_membership(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        spec = ep.membership_spec
        if spec is None:
            raise CompiledApiError("ERR_BAD_CONFIG", 500, f"collection_membership {ep.name} missing membership_spec.")
        tbl = self._table_ir(app_obj.app_name, spec.table)
        container_id = args.get(spec.container_fk)
        if container_id is None or container_id == "":
            raise CompiledApiError("ERR_MISSING_CONTAINER", 400, f"Missing {spec.container_fk!r}.")

        if spec.action == "list":
            self._check_membership_fks(app_obj, spec, container_id, None)
            rows = self._fetch_rows(app_obj.app_name, spec.table, where={spec.container_fk: container_id})
            return self._paginate_and_format(app_obj, tbl, ep, rows, args)

        member_id = args.get(spec.member_fk)
        if member_id is None or member_id == "":
            raise CompiledApiError("ERR_MISSING_MEMBER", 400, f"Missing {spec.member_fk!r}.")

        with self._savepoint():
            self._check_membership_fks(app_obj, spec, container_id, member_id)
            existing = self._fetch_rows(
                app_obj.app_name,
                spec.table,
                where={spec.container_fk: container_id, spec.member_fk: member_id},
            )
            if spec.action == "add":
                if existing:
                    raise CompiledApiError(
                        "ERR_DUPLICATE_MEMBERSHIP",
                        409,
                        f"Membership ({container_id}, {member_id}) already exists in {spec.table}.",
                    )
                row_data: dict[str, Any] = {
                    tbl.primary_key: self._generate_id(app_obj.app_name, spec.table, prefix="MEM"),
                    spec.container_fk: container_id,
                    spec.member_fk: member_id,
                }
                for col in tbl.columns:
                    if col.name in row_data:
                        continue
                    if col.name in args:
                        row_data[col.name] = args[col.name]
                    elif col.col_type == "datetime" and col.name in ("created_at", "added_at", "updated_at"):
                        row_data[col.name] = self.world_ir.world_now
                    elif col.name == tbl.owner_column:
                        row_data[col.name] = self.world_ir.owner_profile.email
                    else:
                        row_data[col.name] = col.default
                inserted = self._insert_row(app_obj.app_name, spec.table, row_data)
                return self._format_success(
                    self._project_row(tbl, inserted, hide_prose_embedded=ep.hide_prose_embedded),
                    app_ir=app_obj.app_ir,
                )

            if not existing:
                raise CompiledApiError(
                    "ERR_MEMBERSHIP_NOT_FOUND",
                    404,
                    f"Membership ({container_id}, {member_id}) not found in {spec.table}.",
                )
            self._delete_row(app_obj.app_name, spec.table, existing[0][tbl.primary_key])
            return self._format_success(
                {"removed": True, spec.container_fk: container_id, spec.member_fk: member_id},
                app_ir=app_obj.app_ir,
            )

    def _exec_blob(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        spec = ep.blob_spec
        if spec is None:
            raise CompiledApiError("ERR_BAD_CONFIG", 500, f"blob_store {ep.name} missing blob_spec.")
        tbl = self._table_ir(app_obj.app_name, spec.table)

        if spec.action == "list_path":
            prefix = _check_safe_blob_path(str(args.get("prefix") or "/"))
            rows = self._fetch_rows(app_obj.app_name, spec.table)
            filtered = [r for r in rows if str(r[spec.path_column]).startswith(prefix)]
            return self._paginate_and_format(app_obj, tbl, ep, filtered, args)

        if spec.action == "read":
            path = _check_safe_blob_path(str(args.get("path") or ""))
            hits = self._fetch_rows(app_obj.app_name, spec.table, where={spec.path_column: path})
            if not hits:
                raise CompiledApiError("ERR_BLOB_NOT_FOUND", 404, f"Blob {path!r} not found.")
            return self._format_success(
                self._project_row(tbl, hits[0], hide_prose_embedded=ep.hide_prose_embedded),
                app_ir=app_obj.app_ir,
            )

        with self._savepoint():
            if spec.action == "write":
                path = _check_safe_blob_path(str(args.get("path") or ""))
                content = str(args.get("content") or "")
                hits = self._fetch_rows(app_obj.app_name, spec.table, where={spec.path_column: path})
                if hits:
                    updates: dict[str, Any] = {spec.content_column: content}
                    if any(c.name == "updated_at" for c in tbl.columns):
                        updates["updated_at"] = self.world_ir.world_now
                    res_row = self._update_row(app_obj.app_name, spec.table, hits[0][tbl.primary_key], updates)
                else:
                    row_data: dict[str, Any] = {
                        tbl.primary_key: self._generate_id(app_obj.app_name, spec.table, prefix="BLOB"),
                        spec.path_column: path,
                        spec.content_column: content,
                    }
                    for col in tbl.columns:
                        if col.name in row_data:
                            continue
                        if col.col_type == "datetime" and col.name in ("created_at", "updated_at"):
                            row_data[col.name] = self.world_ir.world_now
                        elif col.name == tbl.owner_column:
                            row_data[col.name] = self.world_ir.owner_profile.email
                        else:
                            row_data[col.name] = col.default
                    res_row = self._insert_row(app_obj.app_name, spec.table, row_data)
                return self._format_success(
                    self._project_row(tbl, res_row, hide_prose_embedded=ep.hide_prose_embedded),
                    app_ir=app_obj.app_ir,
                )

            if spec.action == "move":
                src = _check_safe_blob_path(str(args.get("src_path") or ""))
                dst = _check_safe_blob_path(str(args.get("dst_path") or ""))
                hits = self._fetch_rows(app_obj.app_name, spec.table, where={spec.path_column: src})
                if not hits:
                    raise CompiledApiError("ERR_BLOB_NOT_FOUND", 404, f"Source blob {src!r} not found.")
                if self._fetch_rows(app_obj.app_name, spec.table, where={spec.path_column: dst}):
                    raise CompiledApiError("ERR_BLOB_EXISTS", 409, f"Destination blob {dst!r} already exists.")
                updates = {spec.path_column: dst}
                if any(c.name == "updated_at" for c in tbl.columns):
                    updates["updated_at"] = self.world_ir.world_now
                moved = self._update_row(app_obj.app_name, spec.table, hits[0][tbl.primary_key], updates)
                return self._format_success(
                    self._project_row(tbl, moved, hide_prose_embedded=ep.hide_prose_embedded),
                    app_ir=app_obj.app_ir,
                )

            if spec.action == "delete":
                path = _check_safe_blob_path(str(args.get("path") or ""))
                hits = self._fetch_rows(app_obj.app_name, spec.table, where={spec.path_column: path})
                if not hits:
                    raise CompiledApiError("ERR_BLOB_NOT_FOUND", 404, f"Blob {path!r} not found.")
                self._delete_row(app_obj.app_name, spec.table, hits[0][tbl.primary_key])
                return self._format_success({"deleted": True, "path": path}, app_ir=app_obj.app_ir)

            if spec.action == "attach_to_record":
                path = _check_safe_blob_path(str(args.get("path") or ""))
                target_table = str(args.get("target_table") or "")
                target_id = args.get("target_id")
                hits = self._fetch_rows(app_obj.app_name, spec.table, where={spec.path_column: path})
                if not hits:
                    raise CompiledApiError("ERR_BLOB_NOT_FOUND", 404, f"Blob {path!r} not found.")
                if spec.allowed_target_tables and target_table not in spec.allowed_target_tables:
                    raise CompiledApiError(
                        "ERR_INVALID_TARGET_TABLE",
                        400,
                        f"Target table {target_table!r} is not allowed for attachments.",
                    )
                t_app, t_tbl, t_ir, _ = resolve_blob_target_table(
                    self.world_ir,
                    app_obj.app_name,
                    spec,
                    target_table=target_table,
                    table_map=self.table_map,
                )
                if t_ir is None:
                    raise CompiledApiError("ERR_UNKNOWN_TABLE", 400, f"Unknown table {t_app}.{t_tbl}.")
                if not self._fetch_rows(t_app, t_tbl, where={t_ir.primary_key: target_id}):
                    raise CompiledApiError(
                        "ERR_FK_NOT_FOUND",
                        404,
                        f"Attachment target {t_app}.{t_tbl}={target_id!r} does not exist.",
                    )
                if spec.attachment_table:
                    a_app, a_tbl = resolve_table_ref(self.world_ir, spec.attachment_table, app_obj.app_name)
                    a_ir = self._table_ir(a_app, a_tbl)
                    att_row: dict[str, Any] = {
                        a_ir.primary_key: self._generate_id(a_app, a_tbl, prefix="ATT"),
                    }
                    fk_col = spec.target_fk_columns.get(target_table)
                    for col in a_ir.columns:
                        if col.name in att_row:
                            continue
                        targets_blob_table = False
                        if col.foreign_key:
                            fk_app, fk_tbl = resolve_table_ref(
                                self.world_ir,
                                col.foreign_key.rsplit(".", 1)[0],
                                a_app,
                            )
                            targets_blob_table = (fk_app, fk_tbl) == (app_obj.app_name, spec.table)
                        if col.name in ("blob_id", "file_id", tbl.primary_key) or targets_blob_table:
                            att_row[col.name] = hits[0][tbl.primary_key]
                        elif col.name == spec.path_column:
                            att_row[col.name] = path
                        elif col.name == "target_table":
                            att_row[col.name] = target_table
                        elif col.name in ("target_id", fk_col):
                            att_row[col.name] = target_id
                        elif col.col_type == "datetime" and col.name in ("created_at", "attached_at"):
                            att_row[col.name] = self.world_ir.world_now
                        else:
                            att_row[col.name] = col.default
                    res_att = self._insert_row(a_app, a_tbl, att_row)
                    return self._format_success(
                        self._project_row(a_ir, res_att, hide_prose_embedded=ep.hide_prose_embedded),
                        app_ir=app_obj.app_ir,
                    )
                updates = {}
                if any(c.name == "attached_table" for c in tbl.columns):
                    updates["attached_table"] = target_table
                if any(c.name == "attached_id" for c in tbl.columns):
                    updates["attached_id"] = target_id
                if updates:
                    res_blob = self._update_row(app_obj.app_name, spec.table, hits[0][tbl.primary_key], updates)
                else:
                    res_blob = hits[0]
                return self._format_success(
                    self._project_row(tbl, res_blob, hide_prose_embedded=ep.hide_prose_embedded),
                    app_ir=app_obj.app_ir,
                )

            raise CompiledApiError("ERR_UNSUPPORTED_BLOB_ACTION", 400, f"Unknown blob action {spec.action!r}.")

    def snapshot_tables(self) -> dict[str, list[dict[str, Any]]]:
        """Return deterministic snapshot of all physical tables sorted by primary key."""
        out: dict[str, list[dict[str, Any]]] = {}
        for (app_name, table_name), phys in sorted(self.physical_names.items()):
            out[f"{app_name}.{table_name}"] = self._fetch_rows(app_name, table_name, order_by_pk=True)
            del phys
        return out

    def dump_canonical_bytes(self) -> bytes:
        """Return canonical UTF-8 JSON bytes over all SQLite rows for rollback & determinism checks."""
        return json.dumps(self.snapshot_tables(), sort_keys=True, ensure_ascii=True).encode("utf-8")

    def close(self) -> None:
        self.conn.close()


def compile_world(world_ir: WorldIR) -> CompiledWorld:
    """Compile a validated ``WorldIR`` into an executable in-memory SQLite ``CompiledWorld``."""
    return CompiledWorld(world_ir)
