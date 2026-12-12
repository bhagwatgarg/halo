"""Deterministic compiler from typed WorldIR into :memory: SQLite + Python APIs + AppWorld api_docs."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from projects.appworld_ul.compiler.api_docs import (
    UNGUARDED_READ_KINDS as _UNGUARDED_READ_KINDS,
)
from projects.appworld_ul.compiler.api_docs import (
    CompiledApiError,
    _endpoint_col_map,
    app_opt,
    build_allowed_params,
    build_api_doc,
    build_endpoint_aliases,
    extract_record,
    extract_records,
    format_success,
    is_api_error_result,
    normalize_kwargs,
    raise_or_format_error,
    style_name,
    to_camel,
)
from projects.appworld_ul.compiler.schema import (
    AlsoUpdateRule,
    AppIR,
    ColumnIR,
    DeltaRule,
    EmitRowRule,
    EndpointIR,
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

__all__ = [
    "CompiledApiError",
    "CompiledApp",
    "CompiledWorld",
    "compile_world",
    "extract_record",
    "extract_records",
    "is_api_error_result",
]

_style_name = style_name
_SQL_TYPE_MAP = {"str": "TEXT", "enum": "TEXT", "datetime": "TEXT", "int": "INTEGER", "float": "REAL", "bool": "INTEGER"}


def _quote_ident(name: str) -> str:
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return f'"{name}"'


def _coerce_sqlite(col: ColumnIR, value: Any, *, encode: bool) -> Any:
    if value is None:
        return None
    if col.col_type == "bool":
        return (1 if bool(value) else 0) if encode else bool(value)
    if col.col_type == "int":
        return int(value)
    if col.col_type == "float":
        return float(value)
    return str(value)


def _eval_amount_expr(expr: str, row_ctx: dict[str, Any]) -> float:
    cleaned = expr.strip()
    sign = -1.0 if cleaned.startswith("-") else 1.0
    cleaned = cleaned.lstrip("+-").strip()
    if "*" in cleaned:
        left, right = (p.strip() for p in cleaned.split("*", 1))
        return sign * (float(row_ctx[left]) if left in row_ctx else float(left)) * (float(row_ctx[right]) if right in row_ctx else float(right))
    return sign * (float(row_ctx[cleaned]) if cleaned in row_ctx else float(cleaned))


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
    if val.startswith(("$record.", "$item.")):
        return row_ctx.get(val.split(".", 1)[1])
    if val.startswith("$arg."):
        return args_ctx.get(val.split(".", 1)[1])
    return val


def _check_safe_blob_path(raw_path: str) -> str:
    path = str(raw_path).strip()
    if not path or "\x00" in path or "\\" in path:
        raise CompiledApiError("ERR_PATH_TRAVERSAL", 400, f"Invalid blob path {raw_path!r}.", hint="Use clean forward-slash paths.")
    parts = [p for p in path.split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise CompiledApiError("ERR_PATH_TRAVERSAL", 403, f"Path traversal blocked for {raw_path!r}.", hint="Remove '.' and '..' segments.")
    return "/" + "/".join(parts)


class CompiledApp:
    """Single compiled application backed by shared SQLite connection."""

    def __init__(self, *, app_ir: AppIR, world: CompiledWorld, credentials: dict[str, str]) -> None:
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
        return [{"name": n, "description": doc["description"]} for n, (doc, _, _) in self._endpoints.items()]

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
        if endpoint_name.startswith("_") or endpoint_name not in self._endpoints:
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

    @contextmanager
    def _savepoint(self) -> Iterator[None]:
        self._savepoint_seq += 1
        sp = f"sp_{self._savepoint_seq}"
        counters_snap = dict(self._id_counters)
        self.conn.execute(f"SAVEPOINT {sp}")
        try:
            yield
        except Exception:
            self.conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
            self._id_counters = counters_snap
            self.conn.execute(f"RELEASE SAVEPOINT {sp}")
            raise
        self.conn.execute(f"RELEASE SAVEPOINT {sp}")

    def _phys(self, app_name: str, table_name: str) -> str:
        if (app_name, table_name) not in self.physical_names:
            raise CompiledApiError("ERR_UNKNOWN_TABLE", 400, f"Unknown table {app_name}.{table_name}.")
        return self.physical_names[(app_name, table_name)]

    def _table_ir(self, app_name: str, table_name: str) -> TableIR:
        if (app_name, table_name) not in self.table_map:
            raise CompiledApiError("ERR_UNKNOWN_TABLE", 400, f"Unknown table {app_name}.{table_name}.")
        return self.table_map[(app_name, table_name)]

    def _app_opt(self, app_ir: AppIR | None, attr: str) -> Any:
        return app_opt(self.world_ir, app_ir, attr)

    def _generate_id(self, app_name: str, table_name: str, prefix: str = "") -> str:
        tbl = self._table_ir(app_name, table_name)
        key = (app_name, table_name)
        self._id_counters[key] = self._id_counters.get(key, 1000) + 1
        seq = self._id_counters[key]
        if get_pk_column(tbl).col_type == "int":
            return str(seq)
        if self.world_ir.strict_contract:
            return hashlib.sha256(f"{self.world_ir.world_id}:{app_name}:{table_name}:{seq}".encode()).hexdigest()[:16]
        if self.world_ir.id_style == "numeric":
            return str(seq)
        pref = prefix or table_name[:3].upper()
        if self.world_ir.id_style == "slug":
            digest = hashlib.sha256(f"{app_name}:{table_name}:{seq}".encode()).hexdigest()[:6]
            return f"{pref.lower()}-{seq}-{digest}"
        return f"{pref}-{seq}"

    def _build_schema_and_seed(self) -> None:
        for app in self.world_ir.apps:
            for tbl in app.tables:
                phys = f"{app.name}__{tbl.name}"
                self.table_map[(app.name, tbl.name)] = tbl
                self.physical_names[(app.name, tbl.name)] = phys
                col_defs = [
                    f"{_quote_ident(c.name)} {_SQL_TYPE_MAP[c.col_type]}"
                    f"{' PRIMARY KEY' if c.name == tbl.primary_key else ''}"
                    f"{'' if c.nullable else ' NOT NULL'}"
                    for c in tbl.columns
                ]
                self.conn.execute(f"CREATE TABLE {_quote_ident(phys)} ({', '.join(col_defs)})")
                cols_sql = ", ".join(_quote_ident(c.name) for c in tbl.columns)
                ins_sql = f"INSERT INTO {_quote_ident(phys)} ({cols_sql}) VALUES ({', '.join('?' for _ in tbl.columns)})"
                for row in tbl.seed_rows:
                    self.conn.execute(ins_sql, [_coerce_sqlite(c, row.get(c.name, c.default), encode=True) for c in tbl.columns])
                self._id_counters[(app.name, tbl.name)] = 1000 + len(tbl.seed_rows)

    def _fetch_rows(
        self,
        app_name: str,
        table_name: str,
        *,
        where: dict[str, Any] | None = None,
        order_by_pk: bool = True,
    ) -> list[dict[str, Any]]:
        tbl = self._table_ir(app_name, table_name)
        sql = f"SELECT * FROM {_quote_ident(self._phys(app_name, table_name))}"
        params: list[Any] = []
        if where:
            col_map = {c.name: c for c in tbl.columns}
            clauses = []
            for k, v in where.items():
                if k in col_map:
                    clauses.append(f"{_quote_ident(k)} = ?")
                    params.append(_coerce_sqlite(col_map[k], v, encode=True))
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
        if order_by_pk:
            sql += f" ORDER BY {_quote_ident(tbl.primary_key)} ASC"
        return [
            {c.name: _coerce_sqlite(c, r[c.name], encode=False) for c in tbl.columns}
            for r in self.conn.execute(sql, params).fetchall()
        ]

    def _project_row(
        self,
        tbl: TableIR,
        row: dict[str, Any],
        *,
        hide_prose_embedded: bool,
        summary_fields: Sequence[str] = (),
    ) -> dict[str, Any]:
        hidden = set(tbl.prose_embedded_fields) if (hide_prose_embedded and tbl.prose_embedded_fields) else set()
        allowed = {tbl.primary_key, *summary_fields} if summary_fields else None
        return {k: v for k, v in row.items() if k not in hidden and (allowed is None or k in allowed)}

    def _ok_row(self, app_obj: CompiledApp, tbl: TableIR, ep: EndpointIR, row: dict[str, Any]) -> Any:
        return self._format_success(self._project_row(tbl, row, hide_prose_embedded=ep.hide_prose_embedded), app_ir=app_obj.app_ir)

    def _fill_row_defaults(
        self,
        tbl: TableIR,
        seed: dict[str, Any],
        args: dict[str, Any] | None = None,
        *,
        dt_names: tuple[str, ...] = ("created_at", "updated_at"),
    ) -> dict[str, Any]:
        row = dict(seed)
        arg_src = args or {}
        for col in tbl.columns:
            if col.name in row:
                continue
            if col.name in arg_src:
                row[col.name] = arg_src[col.name]
            elif col.col_type == "datetime" and col.name in dt_names:
                row[col.name] = self.world_ir.world_now
            elif col.name == tbl.owner_column:
                row[col.name] = self.world_ir.owner_profile.email
            else:
                row[col.name] = col.default
        return row

    def _insert_row(self, app_name: str, table_name: str, row_data: dict[str, Any]) -> dict[str, Any]:
        tbl = self._table_ir(app_name, table_name)
        phys = self._phys(app_name, table_name)
        cols_sql = ", ".join(_quote_ident(c.name) for c in tbl.columns)
        vals = [_coerce_sqlite(c, row_data.get(c.name, c.default), encode=True) for c in tbl.columns]
        try:
            self.conn.execute(f"INSERT INTO {_quote_ident(phys)} ({cols_sql}) VALUES ({', '.join('?' for _ in tbl.columns)})", vals)
        except sqlite3.IntegrityError as exc:
            raise CompiledApiError("ERR_INTEGRITY", 409, f"Integrity error inserting into {table_name}: {exc}") from exc
        return self._fetch_rows(app_name, table_name, where={tbl.primary_key: row_data[tbl.primary_key]})[0]

    def _update_row(self, app_name: str, table_name: str, pk_val: Any, updates: dict[str, Any]) -> dict[str, Any]:
        tbl = self._table_ir(app_name, table_name)
        col_map = {c.name: c for c in tbl.columns}
        assigns, params = [], []
        for k, v in updates.items():
            if k not in col_map or k == tbl.primary_key:
                continue
            col = col_map[k]
            if col.col_type == "enum" and v is not None and str(v) not in col.enum_values:
                raise CompiledApiError("ERR_INVALID_ENUM", 400, f"Value {v!r} not in allowed enum {col.enum_values} for {table_name}.{k}.")
            assigns.append(f"{_quote_ident(k)} = ?")
            params.append(_coerce_sqlite(col, v, encode=True))
        if assigns:
            params.append(_coerce_sqlite(col_map[tbl.primary_key], pk_val, encode=True))
            self.conn.execute(
                f"UPDATE {_quote_ident(self._phys(app_name, table_name))} SET {', '.join(assigns)} WHERE {_quote_ident(tbl.primary_key)} = ?",
                params,
            )
        return self._fetch_rows(app_name, table_name, where={tbl.primary_key: pk_val})[0]

    def _delete_row(self, app_name: str, table_name: str, pk_val: Any) -> None:
        tbl = self._table_ir(app_name, table_name)
        self.conn.execute(
            f"DELETE FROM {_quote_ident(self._phys(app_name, table_name))} WHERE {_quote_ident(tbl.primary_key)} = ?",
            [_coerce_sqlite(get_pk_column(tbl), pk_val, encode=True)],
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
        world_now_dt = datetime.fromisoformat(self.world_ir.world_now)
        for v in validators:
            if v.kind == "fk_exists":
                val = row_ctx.get(v.field)
                if val is None:
                    continue
                t_app, t_tbl = validator_target_ref(self.world_ir, v, app_name, table_name)
                t_col = v.target_column or self._table_ir(t_app, t_tbl).primary_key
                if not self._fetch_rows(t_app, t_tbl, where={t_col: val}):
                    raise CompiledApiError("ERR_FK_NOT_FOUND", 404, v.message or f"Referenced {t_app}.{t_tbl}.{t_col}={val!r} does not exist.", hint=f"Verify {v.field} against {t_app}.{t_tbl}.")
            elif v.kind == "datetime_must_be_future":
                val = row_ctx.get(v.field)
                if val is None:
                    raise CompiledApiError("ERR_MISSING_DATETIME", 400, f"Missing datetime field {v.field!r}.")
                dt = parse_iso_datetime(str(val), default_tz=world_now_dt.tzinfo) or datetime.fromisoformat(str(val))
                if dt <= world_now_dt:
                    raise CompiledApiError("ERR_PAST_DATETIME", 422, v.message or f"{v.field}={val!r} must be strictly after world_now {self.world_ir.world_now!r}.", hint="Pick a timestamp strictly in the future relative to world_now.")
            elif v.kind == "lte_field":
                lhs, rhs = float(row_ctx[v.field]), float(row_ctx[v.compare_field or ""])
                if lhs > rhs:
                    raise CompiledApiError("ERR_LIMIT_EXCEEDED", 422, v.message or f"{v.field} ({lhs}) exceeds {v.compare_field} ({rhs}).")
            elif v.kind == "lte_value" and v.max_value is not None:
                lhs = float(row_ctx[v.field])
                if lhs > float(v.max_value):
                    raise CompiledApiError("ERR_OUT_OF_STOCK", 409, v.message or f"{v.field} ({lhs}) exceeds available limit ({v.max_value}).", hint=f"Maximum allowed {v.field} is {v.max_value}.")
            elif v.kind in ("budget_lte_limit", "qty_lte_stock"):
                amt = float(row_ctx[v.field])
                t_app, t_tbl = validator_target_ref(self.world_ir, v, app_name, table_name)
                t_ir = self._table_ir(t_app, t_tbl)
                lookup_val = row_ctx.get(v.lookup_field or v.field)
                hits = self._fetch_rows(t_app, t_tbl, where={v.target_column or t_ir.primary_key: lookup_val})
                if not hits:
                    raise CompiledApiError("ERR_FK_NOT_FOUND", 404, f"Target row {lookup_val!r} missing in {t_tbl}.")
                cap_col = validator_capacity_column(v)
                cap = float(hits[0][cap_col])
                if amt > cap:
                    code = "ERR_BUDGET_EXCEEDED" if v.kind == "budget_lte_limit" else "ERR_OUT_OF_STOCK"
                    raise CompiledApiError(code, 409, v.message or f"{v.field}={amt} exceeds available {t_tbl}.{cap_col}={cap}.", hint=f"Available {cap_col} is {cap}.")
            elif v.kind == "unique_key":
                val = row_ctx.get(v.field)
                pk_name = self._table_ir(app_name, table_name).primary_key
                cur_pk = existing_row.get(pk_name) if existing_row else None
                if any(h[pk_name] != cur_pk for h in self._fetch_rows(app_name, table_name, where={v.field: val})):
                    raise CompiledApiError("ERR_DUPLICATE_KEY", 409, v.message or f"Duplicate value {val!r} for unique key {table_name}.{v.field}.")
            elif v.kind == "status_in":
                cur_val = str(row_ctx.get(v.field, ""))
                if cur_val not in v.allowed_values:
                    raise CompiledApiError("ERR_INVALID_STATUS", 409, v.message or f"{table_name}.{v.field}={cur_val!r} must be one of {v.allowed_values}.")
            elif v.kind == "immutable_if_status_in":
                src = existing_row if existing_row is not None else row_ctx
                sf = v.field or "status"
                if str(src.get(sf, "")) in v.allowed_values:
                    raise CompiledApiError("ERR_IMMUTABLE_STATE", 409, v.message or f"Record is immutable when {sf}={src.get(sf)!r}.")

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
        def _resolve_map(mapping: dict[str, Any], t_app: str, t_tbl: str) -> dict[str, Any]:
            return {
                k: _resolve_template_value(
                    v, world_now=self.world_ir.world_now, row_ctx=row_ctx, args_ctx=args_ctx,
                    next_id_fn=lambda a=t_app, t=t_tbl: self._generate_id(a, t),
                )
                for k, v in mapping.items()
            }

        for d in deltas:
            t_app, t_tbl = resolve_table_ref(self.world_ir, d.target_table, app_name)
            t_ir = self._table_ir(t_app, t_tbl)
            key_val = row_ctx.get(d.source_key_field, args_ctx.get(d.source_key_field))
            hits = self._fetch_rows(t_app, t_tbl, where={d.lookup_key_column: key_val})
            if not hits:
                raise CompiledApiError("ERR_DELTA_TARGET_NOT_FOUND", 404, f"Delta target {t_app}.{t_tbl} ({d.lookup_key_column}={key_val!r}) not found.")
            target_row = hits[0]
            new_val = float(target_row[d.target_column]) + _eval_amount_expr(d.amount_expr, row_ctx)
            if d.min_value is not None and new_val < d.min_value:
                raise CompiledApiError("ERR_NEGATIVE_BALANCE", 409, f"{t_tbl}.{d.target_column} would drop to {new_val} (< {d.min_value}).")
            if d.max_field is not None and new_val > float(target_row[d.max_field]):
                raise CompiledApiError("ERR_EXCEEDS_MAX", 409, f"{t_tbl}.{d.target_column} would reach {new_val} (> {target_row[d.max_field]}).")
            t_col = next(c for c in t_ir.columns if c.name == d.target_column)
            stored = int(round(new_val)) if t_col.col_type == "int" else round(new_val, 6)
            self._update_row(t_app, t_tbl, target_row[t_ir.primary_key], {d.target_column: stored})

        for au in also_updates:
            t_app, t_tbl = resolve_table_ref(self.world_ir, au.target_table, app_name)
            t_ir = self._table_ir(t_app, t_tbl)
            key_val = row_ctx.get(au.source_key_field, args_ctx.get(au.source_key_field))
            hits = self._fetch_rows(t_app, t_tbl, where={au.lookup_key_column: key_val})
            if not hits:
                raise CompiledApiError("ERR_LINKED_TARGET_NOT_FOUND", 404, f"Linked target {t_app}.{t_tbl} ({au.lookup_key_column}={key_val!r}) not found.")
            self._update_row(t_app, t_tbl, hits[0][t_ir.primary_key], _resolve_map(au.set_fields, t_app, t_tbl))

        for er in emit_rows:
            t_app, t_tbl = resolve_table_ref(self.world_ir, er.target_table, app_name)
            t_ir = self._table_ir(t_app, t_tbl)
            new_row = _resolve_map(er.row_template, t_app, t_tbl)
            if not new_row.get(t_ir.primary_key):
                new_row[t_ir.primary_key] = self._generate_id(t_app, t_tbl)
            self._insert_row(t_app, t_tbl, new_row)

    def _format_success(
        self, payload: Any, *, app_ir: AppIR | None = None, is_list: bool = False, has_more: bool = False, next_page: int | None = None
    ) -> Any:
        return format_success(self.world_ir, payload, app_ir=app_ir, is_list=is_list, has_more=has_more, next_page=next_page)

    def _raise_or_format_error(self, exc: CompiledApiError, *, app_ir: AppIR | None = None, is_not_found: bool = False) -> Any:
        return raise_or_format_error(self.world_ir, exc, app_ir=app_ir, is_not_found=is_not_found)

    def _make_credentials(self, app: AppIR) -> dict[str, str]:
        owner = self.world_ir.owner_profile
        digest = hashlib.sha256(f"{self.world_ir.world_id}:{app.name}:{owner.email}".encode()).hexdigest()[:12]
        return {"account_name": app.name, "password": f"pw_{app.name}_{digest}"}

    def _require_auth(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> None:
        if not ep.requires_auth or not app_obj.app_ir.requires_login:
            return
        if not self.world_ir.strict_contract and self._app_opt(app_obj.app_ir, "api_messiness") == "unguarded" and ep.kind in _UNGUARDED_READ_KINDS:
            return
        tok = args.get("access_token") if self.world_ir.strict_contract else (args.get("access_token") or args.get(style_name("access_token", self.world_ir.naming_style)))
        if self.world_ir.strict_contract:
            if not isinstance(tok, str) or not tok or tok.startswith("Bearer ") or tok not in app_obj._tokens:
                msg = (
                    f"Do not prefix access_token with 'Bearer ' for {app_obj.app_name}.{ep.name}; pass the raw token string."
                    if isinstance(tok, str) and tok.startswith("Bearer ")
                    else f"Invalid or missing session token for {app_obj.app_name}.{ep.name}."
                )
                raise CompiledApiError(
                    "ERR_UNAUTHORIZED",
                    401,
                    msg,
                    hint=f"Call apis.{app_obj.app_name}.login(...) and store res['{style_name('access_token', self.world_ir.naming_style)}'] in a variable.",
                )
            return
        if not tok or str(tok) not in app_obj._tokens:
            raise CompiledApiError("ERR_UNAUTHORIZED", 401, f"Invalid or missing session token for {app_obj.app_name}.{ep.name}.", hint=f"Call apis.{app_obj.app_name}.login(...) using credentials from show_account_passwords().")

    def _validate_typed_args(
        self,
        app_obj: CompiledApp,
        ep: EndpointIR,
        doc: dict[str, Any],
        args: dict[str, Any],
        aliases: dict[str, str],
    ) -> None:
        params = doc.get("parameters") or ()
        col_map = _endpoint_col_map(app_obj.app_ir, ep, self.table_map)
        missing: list[str] = []
        for p in params:
            raw_name = str(p["name"])
            canon = aliases.get(raw_name, raw_name)
            if p.get("required") and canon != "access_token":
                val = args.get(canon)
                if canon not in args or val is None or (isinstance(val, str) and not val.strip() and canon != "content"):
                    missing.append(raw_name)
        if missing:
            raise CompiledApiError(
                "ERR_MISSING_REQUIRED",
                422,
                f"Missing required parameter(s) {missing} for {app_obj.app_name}.{ep.name}.",
                hint=f"Inspect apis.api_docs.show_api_doc({app_obj.app_name!r}, {ep.name!r}).",
            )
        for p in params:
            raw_name = str(p["name"])
            canon = aliases.get(raw_name, raw_name)
            if canon not in args or args[canon] is None:
                continue
            val = args[canon]
            ptype = p.get("type", "string")
            bad_type = (
                (ptype == "integer" and (isinstance(val, bool) or not isinstance(val, int)))
                or (ptype == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))))
                or (ptype == "boolean" and not isinstance(val, bool))
                or (ptype == "string" and not isinstance(val, str))
            )
            if bad_type:
                raise CompiledApiError(
                    "ERR_SCHEMA_VALIDATION",
                    422,
                    f"Parameter {raw_name!r} expects type {ptype}, got {type(val).__name__} ({val!r}).",
                    hint=f"Inspect apis.api_docs.show_api_doc({app_obj.app_name!r}, {ep.name!r}).",
                )
            col = col_map.get(canon)
            if col is not None and col.col_type == "enum" and col.enum_values and str(val) not in col.enum_values:
                raise CompiledApiError(
                    "ERR_SCHEMA_VALIDATION",
                    422,
                    f"Parameter {raw_name!r}={val!r} must be one of {list(col.enum_values)}.",
                )
            if (col is not None and col.col_type == "datetime") or canon in ("date_from", "date_to"):
                try:
                    datetime.fromisoformat(str(val).strip())
                except ValueError:
                    raise CompiledApiError(
                        "ERR_SCHEMA_VALIDATION",
                        422,
                        f"Parameter {raw_name!r}={val!r} must be a valid ISO-8601 datetime.",
                    ) from None
        app_ps = int(self._app_opt(app_obj.app_ir, "page_size"))
        if "page_index" in args and args["page_index"] is not None and args["page_index"] < 0:
            raise CompiledApiError("ERR_INVALID_PARAM", 422, f"page_index must be >= 0; got {args['page_index']!r}.")
        if "page_limit" in args and args["page_limit"] is not None and not (1 <= args["page_limit"] <= app_ps):
            raise CompiledApiError("ERR_INVALID_PARAM", 422, f"page_limit must be between 1 and {app_ps}; got {args['page_limit']!r}.")
        if "sort_by" in args and args["sort_by"] is not None and str(args["sort_by"]).strip() and ep.table:
            tbl = self._table_ir(app_obj.app_name, ep.table)
            ss = str(args["sort_by"]).strip()
            raw_col = ss[1:] if ss[0] in ("-", "+") else ss
            visible = {c.name for c in tbl.columns} - (set(tbl.prose_embedded_fields) if ep.hide_prose_embedded else set())
            if ep.summary_fields:
                visible &= {tbl.primary_key, *ep.summary_fields}
            if raw_col not in visible:
                raise CompiledApiError("ERR_INVALID_PARAM", 422, f"Invalid sort_by column {raw_col!r}; allowed: {sorted(visible)}.")
        if ep.kind == "blob_store" and not (ep.blob_spec and ep.blob_spec.hierarchical):
            for pk in ("prefix", "path", "src_path", "dst_path"):
                v = args.get(pk)
                if isinstance(v, str) and (v.strip().startswith("~") or "/~" in v):
                    raise CompiledApiError(
                        "ERR_INVALID_PATH",
                        422,
                        f"Invalid blob path {v!r}: '~' home shortcuts are not supported; use absolute '/' paths.",
                        hint="Pass an absolute path starting with '/'.",
                    )

    def _build_apps(self) -> None:
        for app_ir in self.world_ir.apps:
            app_obj = CompiledApp(app_ir=app_ir, world=self, credentials=self._make_credentials(app_ir))
            mess = self._app_opt(app_ir, "api_messiness")
            for ep in app_ir.endpoints:
                self._compile_endpoint(app_obj, ep)
                if mess == "bundled_overlapping" and ep.kind in ("list_paginated", "search"):
                    self._compile_endpoint(app_obj, ep.model_copy(update={"name": f"{ep.name}_bundled", "is_decoy": True}))
            self.apps[app_ir.name] = app_obj

    def _compile_endpoint(self, app_obj: CompiledApp, ep: EndpointIR) -> None:
        aliases = build_endpoint_aliases(self.world_ir, app_obj.app_ir, ep, self.table_map)
        is_mut = is_mutating_endpoint(ep)
        doc = build_api_doc(self.world_ir, app_obj.app_ir, ep, is_mutating=is_mut, table_map=self.table_map)
        allowed_params = build_allowed_params(doc, app_obj.app_ir, ep, aliases, strict_contract=self.world_ir.strict_contract)
        dispatch: dict[str, Callable[[CompiledApp, EndpointIR, dict[str, Any]], Any]] = {
            "list_paginated": self._exec_list_paginated, "search": self._exec_search, "get_by_id": self._exec_get_by_id,
            "aggregate_compute": self._exec_aggregate, "create": self._exec_crud, "update": self._exec_crud,
            "delete": self._exec_crud, "state_transition": self._exec_state_transition,
            "batch_from_collection": self._exec_batch, "collection_membership": self._exec_membership, "blob_store": self._exec_blob,
        }

        def endpoint_fn(**raw_kwargs: Any) -> Any:
            args = normalize_kwargs(raw_kwargs, aliases)
            try:
                extra_params = sorted(k for k in args if k not in allowed_params)
                if extra_params:
                    raise CompiledApiError(
                        "ERR_EXTRA_PARAM",
                        422,
                        f"Unexpected parameter(s) {extra_params} for {app_obj.app_name}.{ep.name}.",
                        hint=f"Allowed parameters: {sorted(allowed_params)}. Inspect apis.api_docs.show_api_doc({app_obj.app_name!r}, {ep.name!r}).",
                    )
                if ep.kind == "login":
                    if self.world_ir.strict_contract:
                        self._validate_typed_args(app_obj, ep, doc, args, aliases)
                    return self._exec_login(app_obj, args)
                self._require_auth(app_obj, ep, args)
                if self.world_ir.strict_contract:
                    self._validate_typed_args(app_obj, ep, doc, args, aliases)
                handler = dispatch.get(ep.kind)
                if handler is None:
                    raise CompiledApiError("ERR_UNSUPPORTED_ENDPOINT", 500, f"Unsupported endpoint kind {ep.kind!r}.")
                return handler(app_obj, ep, args)
            except CompiledApiError as exc:
                is_nf = exc.status_code == 404 and ep.kind in ("get_by_id", "list_paginated", "search")
                return self._raise_or_format_error(exc, app_ir=app_obj.app_ir, is_not_found=is_nf)

        app_obj.register(ep.name, doc, endpoint_fn, is_mutating=is_mut, aliases=aliases)

    def _make_opaque_token(self, app_obj: CompiledApp, password: str) -> str:
        hdr = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode("ascii").rstrip("=")
        seq = len(app_obj._tokens)
        p_bytes = (
            hashlib.sha256(f"p:{self.world_ir.world_id}:{app_obj.app_name}:{seq}:{password}".encode()).digest()
            + hashlib.sha256(f"q:{app_obj.app_name}:{seq}:{password}".encode()).digest()[:12]
        )
        s_bytes = hashlib.sha256(f"s:{self.world_ir.world_id}:{app_obj.app_name}:{seq}:{password}".encode()).digest()
        pay = base64.urlsafe_b64encode(p_bytes).decode("ascii").rstrip("=")
        sig = base64.urlsafe_b64encode(s_bytes).decode("ascii").rstrip("=")
        return f"{hdr}.{pay}.{sig}"

    def _exec_login(self, app_obj: CompiledApp, args: dict[str, Any]) -> Any:
        creds = app_obj.credentials
        owner_email = self.world_ir.owner_profile.email
        if self.world_ir.strict_contract:
            lid = app_obj.app_ir.login_identifier
            if lid == "phone_number":
                expected_user = self.world_ir.owner_profile.to_supervisor_dict(world_id=self.world_ir.world_id)["phone_number"]
            elif lid == "username":
                expected_user = self.world_ir.owner_profile.handle
            else:
                expected_user = owner_email
            if str(args.get("username", "")) != expected_user or str(args.get("password", "")) != creds["password"]:
                raise CompiledApiError(
                    "ERR_INVALID_CREDENTIALS",
                    401,
                    f"Invalid login credentials for {app_obj.app_name} (expected {lid} as username).",
                    hint="Read credentials via apis.supervisor.show_account_passwords() and profile via show_profile().",
                )
            token = self._make_opaque_token(app_obj, creds["password"])
        else:
            username = args.get("username") or args.get("email") or owner_email
            valid_users = {owner_email, self.world_ir.owner_profile.handle, self.world_ir.owner_profile.name}
            if str(username) not in valid_users or str(args.get("password")) != creds["password"]:
                raise CompiledApiError("ERR_INVALID_CREDENTIALS", 401, f"Invalid login credentials for {app_obj.app_name}.", hint="Read credentials via apis.supervisor.show_account_passwords() and profile via show_profile().")
            digest = hashlib.sha256(f"{app_obj.app_name}:{len(app_obj._tokens)}:{creds['password']}".encode()).hexdigest()[:16]
            token = f"tok_{app_obj.app_name}_{digest}"
        app_obj._tokens.add(token)
        return self._format_success({style_name("access_token", self.world_ir.naming_style): token}, app_ir=app_obj.app_ir)

    def _filter_rows_common(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> tuple[TableIR, list[dict[str, Any]]]:
        tbl = self._table_ir(app_obj.app_name, ep.table)
        where = {col: args[col] for col in ep.filterable_columns if args.get(col) is not None}
        rows = self._fetch_rows(app_obj.app_name, ep.table, where=where)
        if ep.date_column:
            world_tz = datetime.fromisoformat(self.world_ir.world_now).tzinfo

            def _norm_dt(raw: Any, *, eod: bool = False) -> datetime:
                s = str(raw).strip()
                dt = datetime.fromisoformat(s)
                if eod and len(s) == 10 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
                    dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
                return dt.replace(tzinfo=world_tz) if (dt.tzinfo is None and world_tz is not None) else dt

            if args.get("date_from") is not None:
                df = _norm_dt(args["date_from"])
                rows = [r for r in rows if r.get(ep.date_column) and _norm_dt(r[ep.date_column]) >= df]
            if args.get("date_to") is not None:
                dt_end = _norm_dt(args["date_to"], eod=True)
                rows = [r for r in rows if r.get(ep.date_column) and _norm_dt(r[ep.date_column]) <= dt_end]

        if (raw_sort := args.get("sort_by")) is not None and str(raw_sort).strip():
            ss = str(raw_sort).strip()
            desc, raw_col = ss.startswith("-"), (ss[1:] if ss[0] in ("-", "+") else ss)
            col_names = {c.name for c in tbl.columns}
            scol = raw_col if raw_col in col_names else next((c.name for c in tbl.columns if to_camel(c.name) == raw_col), None)
            if (
                scol
                and not (ep.hide_prose_embedded and scol in tbl.prose_embedded_fields)
                and (not ep.summary_fields or scol == tbl.primary_key or scol in ep.summary_fields)
            ):
                rows = sorted(
                    rows,
                    key=lambda r: (r.get(scol) is None, "" if r.get(scol) is None else str(r.get(scol)) if isinstance(r.get(scol), str) else r.get(scol)),
                    reverse=desc,
                )
        return tbl, rows

    def _attach_inline_member_ids(
        self, app_obj: CompiledApp, tbl: TableIR, ep: EndpointIR, raw_row: dict[str, Any], projected: dict[str, Any]
    ) -> dict[str, Any]:
        if not ep.inline_member_ids:
            return projected
        join_ref, container_fk, member_fk = ep.inline_member_ids
        j_app, j_tbl = resolve_table_ref(self.world_ir, join_ref, app_obj.app_name)
        pk_val = raw_row.get(tbl.primary_key)
        links = self._fetch_rows(j_app, j_tbl, where={container_fk: pk_val})
        out = dict(projected)
        out["member_ids"] = [ch[member_fk] for ch in links if member_fk in ch]
        return out

    def _paginate_and_format(self, app_obj: CompiledApp, tbl: TableIR, ep: EndpointIR, rows: list[dict[str, Any]], args: dict[str, Any]) -> Any:
        raw_pidx = args.get("page_index")
        raw_plim = args.get("page_limit")
        pidx = max(0, 0 if raw_pidx is None else int(raw_pidx))
        app_ps = int(self._app_opt(app_obj.app_ir, "page_size"))
        limit = max(1, min(app_ps if raw_plim is None else int(raw_plim), app_ps))
        start, end = pidx * limit, (pidx + 1) * limit
        sliced = [
            self._attach_inline_member_ids(
                app_obj,
                tbl,
                ep,
                r,
                self._project_row(tbl, r, hide_prose_embedded=ep.hide_prose_embedded, summary_fields=ep.summary_fields),
            )
            for r in rows[start:end]
        ]
        has_more = end < len(rows)
        return self._format_success(sliced, app_ir=app_obj.app_ir, is_list=True, has_more=has_more, next_page=(pidx + 1) if has_more else None)

    def _exec_list_paginated(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        tbl, rows = self._filter_rows_common(app_obj, ep, args)
        return self._paginate_and_format(app_obj, tbl, ep, rows, args)

    def _exec_search(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        tbl, rows = self._filter_rows_common(app_obj, ep, args)
        if args.get("tag") is not None and ep.tag_column:
            tl = str(args["tag"]).strip().lower()
            rows = [r for r in rows if tl in str(r.get(ep.tag_column, "")).lower()]
        if (q := args.get("query")) is not None and str(q).strip():
            ql = str(q).strip().lower()
            if ep.summary_fields:
                visible_summary = {tbl.primary_key, *ep.summary_fields}
                scols = tuple(c for c in (ep.search_columns or tuple(col.name for col in tbl.columns if col.col_type in ("str", "enum", "datetime"))) if c in visible_summary)
            else:
                scols = ep.search_columns or tuple(c.name for c in tbl.columns if c.col_type in ("str", "enum", "datetime"))
            rows = [r for r in rows if any(ql in str(r.get(c, "")).lower() for c in scols if c not in tbl.prose_embedded_fields)]
        return self._paginate_and_format(app_obj, tbl, ep, rows, args)

    def _exec_get_by_id(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        tbl = self._table_ir(app_obj.app_name, ep.table)
        pk_val = _extract_pk_arg(args, tbl.primary_key)
        if pk_val is None:
            raise CompiledApiError("ERR_MISSING_ID", 400, f"Missing primary key argument {tbl.primary_key!r}.")
        hits = self._fetch_rows(app_obj.app_name, ep.table, where={tbl.primary_key: pk_val})
        if not hits:
            raise CompiledApiError("ERR_NOT_FOUND", 404, f"No record found in {app_obj.app_name}.{ep.table} for {tbl.primary_key}={pk_val!r}.", hint=f"List records from {app_obj.app_name} first.")
        out = self._attach_inline_member_ids(
            app_obj, tbl, ep, hits[0], self._project_row(tbl, hits[0], hide_prose_embedded=ep.hide_prose_embedded)
        )
        for nc in ep.nested_children:
            c_app, c_tbl = resolve_table_ref(self.world_ir, nc.table, app_obj.app_name)
            c_ir = self._table_ir(c_app, c_tbl)
            children = self._fetch_rows(c_app, c_tbl, where={nc.fk_column: hits[0][tbl.primary_key]})
            out[nc.alias] = [self._project_row(c_ir, ch, hide_prose_embedded=ep.hide_prose_embedded) for ch in children]
        return self._format_success(out, app_ir=app_obj.app_ir)

    def _exec_aggregate(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        spec = ep.aggregate_spec
        if spec is None:
            raise CompiledApiError("ERR_BAD_CONFIG", 500, f"aggregate_compute {ep.name} missing aggregate_spec.")
        t_app, t_tbl = resolve_table_ref(self.world_ir, spec.table, app_obj.app_name)
        rows = self._fetch_rows(t_app, t_tbl, where={c: args[c] for c in spec.filter_columns if args.get(c) is not None})

        def _agg(grp: list[dict[str, Any]]) -> Any:
            if spec.op == "count":
                return len(grp)
            if not grp:
                return 0.0
            vals = [float(r[spec.field]) for r in grp]
            if spec.op == "sum":
                return round(sum(vals), 6)
            if spec.op == "avg":
                return round(sum(vals) / len(vals), 6)
            if spec.op == "min":
                return min(vals)
            if spec.op == "max":
                return max(vals)
            if spec.op == "diff":
                sec = spec.secondary_field or spec.field
                return round(sum(float(r[spec.field]) - float(r[sec]) for r in grp), 6)
            return round(spec.rate * sum(vals) + spec.flat_fee, 6) if spec.op == "rate_formula" else 0

        if spec.group_by:
            grouped: dict[Any, list[dict[str, Any]]] = {}
            for r in rows:
                grouped.setdefault(r.get(spec.group_by), []).append(r)
            return self._format_success({"groups": {str(k): _agg(v) for k, v in sorted(grouped.items(), key=lambda kv: str(kv[0]))}, "count": len(rows)}, app_ir=app_obj.app_ir)
        return self._format_success({spec.result_key: _agg(rows), "count": len(rows)}, app_ir=app_obj.app_ir)

    def _exec_crud(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        tbl = self._table_ir(app_obj.app_name, ep.table)
        table_sms = [sm for sm in app_obj.app_ir.state_machines if sm.table == ep.table]
        sm_cols = {sm.status_column for sm in table_sms}
        with self._savepoint():
            if ep.kind == "create":
                if self._app_opt(app_obj.app_ir, "api_messiness") != "unguarded":
                    missing = [f for f in ep.required_fields if args.get(f) is None]
                    if missing:
                        raise CompiledApiError("ERR_MISSING_FIELDS", 400, f"Missing required fields: {', '.join(missing)}.")
                pk_val = args.get(tbl.primary_key) or self._generate_id(app_obj.app_name, ep.table, prefix=ep.id_prefix)
                row_data = self._fill_row_defaults(tbl, {tbl.primary_key: int(pk_val) if get_pk_column(tbl).col_type == "int" else pk_val}, args)
                for sm in table_sms:
                    raw_st = row_data.get(sm.status_column)
                    if raw_st is None:
                        row_data[sm.status_column] = sm.initial_states[0]
                    elif str(raw_st) not in sm.initial_states:
                        raise CompiledApiError("ERR_STATE_MACHINE_BYPASS", 409, f"Cannot create {ep.table} in state {raw_st!r}; allowed initial states: {sm.initial_states}.")
                for col in tbl.columns:
                    if col.col_type == "enum" and row_data.get(col.name) is not None and str(row_data[col.name]) not in col.enum_values:
                        raise CompiledApiError("ERR_INVALID_ENUM", 400, f"Invalid enum value {row_data[col.name]!r} for {col.name}.")
                self._run_validators(ep.validators, app_name=app_obj.app_name, table_name=ep.table, row_ctx=row_data)
                created = self._insert_row(app_obj.app_name, ep.table, row_data)
                self._apply_side_effects(app_name=app_obj.app_name, deltas=ep.delta, also_updates=ep.also_update, emit_rows=ep.emit_row, row_ctx=created, args_ctx=args)
                return self._ok_row(app_obj, tbl, ep, created)

            pk_val = _extract_pk_arg(args, tbl.primary_key)
            if pk_val is None:
                raise CompiledApiError("ERR_MISSING_ID", 400, f"Missing primary key {tbl.primary_key!r}.")
            hits = self._fetch_rows(app_obj.app_name, ep.table, where={tbl.primary_key: pk_val})
            if not hits:
                raise CompiledApiError("ERR_NOT_FOUND", 404, f"Record {pk_val!r} not found in {app_obj.app_name}.{ep.table}.")
            existing = hits[0]
            if ep.kind == "update":
                for sc in sm_cols:
                    if args.get(sc) is not None:
                        raise CompiledApiError("ERR_STATE_MACHINE_BYPASS", 409, f"Generic update endpoint {ep.name!r} cannot mutate StateMachineIR column {ep.table}.{sc}.")
                allowed_w = set(ep.writable_fields or tuple(c.name for c in tbl.columns if c.name != tbl.primary_key)) - sm_cols
                updates = {k: v for k, v in args.items() if k in allowed_w}
                self._run_validators(ep.validators, app_name=app_obj.app_name, table_name=ep.table, row_ctx={**existing, **updates}, existing_row=existing)
                updated = self._update_row(app_obj.app_name, ep.table, existing[tbl.primary_key], updates)
                self._apply_side_effects(app_name=app_obj.app_name, deltas=ep.delta, also_updates=ep.also_update, emit_rows=ep.emit_row, row_ctx=updated, args_ctx=args)
                out = self._project_row(tbl, updated, hide_prose_embedded=ep.hide_prose_embedded)
                for k in updates:
                    if k in updated:
                        out[k] = updated[k]
                return self._format_success(out, app_ir=app_obj.app_ir)

            self._run_validators(ep.validators, app_name=app_obj.app_name, table_name=ep.table, row_ctx=existing, existing_row=existing)
            self._apply_side_effects(app_name=app_obj.app_name, deltas=ep.delta, also_updates=ep.also_update, emit_rows=ep.emit_row, row_ctx=existing, args_ctx=args)
            self._delete_row(app_obj.app_name, ep.table, existing[tbl.primary_key])
            return self._format_success({"deleted": True, tbl.primary_key: existing[tbl.primary_key]}, app_ir=app_obj.app_ir)

    def _find_state_machine(self, app_ir: AppIR, ep: EndpointIR) -> StateMachineIR:
        sm = _find_state_machine_ir(app_ir, ep)
        if sm is None:
            raise CompiledApiError("ERR_MISSING_STATE_MACHINE", 500, f"No StateMachineIR bound to {ep.name!r}.")
        return sm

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
            matches: list[TransitionRule] = [r for r in sm.transitions if r.action_name == action and r.from_state == cur_state]
            if not matches:
                if any(r.action_name == action and r.to_state == cur_state and r.idempotent for r in sm.transitions):
                    return self._ok_row(app_obj, tbl, ep, existing)
                if cur_state in sm.terminal_states:
                    raise CompiledApiError("ERR_TERMINAL_STATE", 409, f"Record {pk_val!r} is already in terminal state {cur_state!r}; cannot execute {action!r}.")
                raise CompiledApiError("ERR_INVALID_TRANSITION", 409, f"Cannot perform {action!r} from state {cur_state!r} on {sm.table}.")

            rule = matches[0]
            updates = {k: v for k, v in args.items() if k in ep.optional_fields}
            updates[sm.status_column] = rule.to_state
            if any(c.name == "updated_at" for c in tbl.columns) and "updated_at" not in updates:
                updates["updated_at"] = self.world_ir.world_now
            self._run_validators([*ep.validators, *rule.guards], app_name=app_obj.app_name, table_name=sm.table, row_ctx={**existing, **updates}, existing_row=existing)
            updated = self._update_row(app_obj.app_name, sm.table, existing[tbl.primary_key], updates)
            self._apply_side_effects(
                app_name=app_obj.app_name, deltas=[*ep.delta, *rule.delta],
                also_updates=[*ep.also_update, *rule.also_update], emit_rows=[*ep.emit_row, *rule.emit_row],
                row_ctx=updated, args_ctx=args,
            )
        return self._ok_row(app_obj, tbl, ep, updated)

    def _exec_batch(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        spec = ep.batch_spec
        if spec is None:
            raise CompiledApiError("ERR_BAD_CONFIG", 500, f"batch_from_collection {ep.name} missing batch_spec.")
        raw_owner = args.get(spec.collection_owner_column)
        owner_val = self.world_ir.owner_profile.email if raw_owner in (None, "") else raw_owner
        col_tbl, parent_tbl, child_tbl = (
            self._table_ir(app_obj.app_name, spec.collection_table),
            self._table_ir(app_obj.app_name, spec.parent_table),
            self._table_ir(app_obj.app_name, spec.child_table),
        )
        with self._savepoint():
            items = self._fetch_rows(app_obj.app_name, spec.collection_table, where={spec.collection_owner_column: owner_val})
            if not items:
                raise CompiledApiError("ERR_EMPTY_COLLECTION", 400, f"Collection {spec.collection_table} is empty for {owner_val!r}.")
            parent_id = self._generate_id(app_obj.app_name, spec.parent_table, prefix=spec.parent_id_prefix)
            p_seed: dict[str, Any] = {parent_tbl.primary_key: parent_id, **({parent_tbl.owner_column: owner_val} if parent_tbl.owner_column else {})}
            for col in parent_tbl.columns:
                if col.name not in p_seed and col.name in spec.parent_field_mapping:
                    p_seed[col.name] = _resolve_template_value(spec.parent_field_mapping[col.name], world_now=self.world_ir.world_now, row_ctx=args, args_ctx=args, next_id_fn=lambda: parent_id, agg_rows=items)
            parent_row = self._fill_row_defaults(parent_tbl, p_seed, args, dt_names=())
            self._run_validators([*ep.validators, *spec.parent_validators], app_name=app_obj.app_name, table_name=spec.parent_table, row_ctx=parent_row)
            inserted_parent = self._insert_row(app_obj.app_name, spec.parent_table, parent_row)

            inserted_children: list[dict[str, Any]] = []
            for item in items:
                item_ctx = {**args, **item}
                self._run_validators(spec.per_item_validators, app_name=app_obj.app_name, table_name=spec.child_table, row_ctx=item_ctx)
                self._apply_side_effects(app_name=app_obj.app_name, deltas=spec.per_item_delta, also_updates=(), emit_rows=(), row_ctx=item_ctx, args_ctx=args)
                cid = self._generate_id(app_obj.app_name, spec.child_table, prefix=spec.child_id_prefix)
                c_seed: dict[str, Any] = {child_tbl.primary_key: cid, spec.child_parent_fk: parent_id}
                for col in child_tbl.columns:
                    if col.name not in c_seed and col.name in spec.child_field_mapping:
                        c_seed[col.name] = _resolve_template_value(spec.child_field_mapping[col.name], world_now=self.world_ir.world_now, row_ctx=item, args_ctx=args, next_id_fn=lambda c=cid: c, agg_rows=items)
                inserted_children.append(self._insert_row(app_obj.app_name, spec.child_table, self._fill_row_defaults(child_tbl, c_seed, item, dt_names=())))

            self._apply_side_effects(app_name=app_obj.app_name, deltas=[*ep.delta, *spec.parent_delta], also_updates=ep.also_update, emit_rows=ep.emit_row, row_ctx=inserted_parent, args_ctx=args)
            if spec.clear_collection:
                for item in items:
                    self._delete_row(app_obj.app_name, spec.collection_table, item[col_tbl.primary_key])
        out = self._project_row(parent_tbl, inserted_parent, hide_prose_embedded=ep.hide_prose_embedded)
        out["items"] = [self._project_row(child_tbl, ch, hide_prose_embedded=ep.hide_prose_embedded) for ch in inserted_children]
        return self._format_success(out, app_ir=app_obj.app_ir)

    def _check_membership_fks(self, app_obj: CompiledApp, spec: Any, container_id: Any, member_id: Any) -> None:
        col_map = {c.name: c for c in self._table_ir(app_obj.app_name, spec.table).columns}
        for fk_col, val, ov_tbl in ((spec.container_fk, container_id, spec.container_target_table), (spec.member_fk, member_id, spec.member_target_table)):
            if val is None:
                continue
            target = resolve_membership_fk_target(self.world_ir, app_obj.app_name, col_map[fk_col], ov_tbl, table_map=self.table_map)
            if target is None:
                continue
            t_app, t_tbl, t_col = target
            try:
                hits = self._fetch_rows(t_app, t_tbl, where={t_col: val})
            except (ValueError, TypeError) as exc:
                raise CompiledApiError("ERR_INVALID_FK_TYPE", 400, f"Invalid type for {t_app}.{t_tbl}.{t_col}={val!r}: {exc}") from exc
            if not hits:
                raise CompiledApiError("ERR_FK_NOT_FOUND", 404, f"Target {t_app}.{t_tbl}.{t_col}={val!r} does not exist.")

    def _exec_membership(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        spec = ep.membership_spec
        if spec is None:
            raise CompiledApiError("ERR_BAD_CONFIG", 500, f"collection_membership {ep.name} missing membership_spec.")
        tbl = self._table_ir(app_obj.app_name, spec.table)
        cid = args.get(spec.container_fk)
        if cid in (None, ""):
            raise CompiledApiError("ERR_MISSING_CONTAINER", 400, f"Missing {spec.container_fk!r}.")
        if spec.action == "list":
            self._check_membership_fks(app_obj, spec, cid, None)
            return self._paginate_and_format(app_obj, tbl, ep, self._fetch_rows(app_obj.app_name, spec.table, where={spec.container_fk: cid}), args)
        mid = args.get(spec.member_fk)
        if mid in (None, ""):
            raise CompiledApiError("ERR_MISSING_MEMBER", 400, f"Missing {spec.member_fk!r}.")
        with self._savepoint():
            self._check_membership_fks(app_obj, spec, cid, mid)
            existing = self._fetch_rows(app_obj.app_name, spec.table, where={spec.container_fk: cid, spec.member_fk: mid})
            if spec.action == "add":
                if existing:
                    raise CompiledApiError("ERR_DUPLICATE_MEMBERSHIP", 409, f"Membership ({cid}, {mid}) already exists in {spec.table}.")
                row_data = self._fill_row_defaults(
                    tbl,
                    {tbl.primary_key: self._generate_id(app_obj.app_name, spec.table, prefix="MEM"), spec.container_fk: cid, spec.member_fk: mid},
                    args, dt_names=("created_at", "added_at", "updated_at"),
                )
                return self._ok_row(app_obj, tbl, ep, self._insert_row(app_obj.app_name, spec.table, row_data))
            if not existing:
                raise CompiledApiError("ERR_MEMBERSHIP_NOT_FOUND", 404, f"Membership ({cid}, {mid}) not found in {spec.table}.")
            self._delete_row(app_obj.app_name, spec.table, existing[0][tbl.primary_key])
            return self._format_success({"removed": True, spec.container_fk: cid, spec.member_fk: mid}, app_ir=app_obj.app_ir)

    def _owner_home_prefix(self) -> str:
        raw_handle = str(self.world_ir.owner_profile.handle or "user").strip().lower()
        clean_handle = re.sub(r"[^a-z0-9_]+", "_", raw_handle).strip("_") or "user"
        return f"/home/{clean_handle}"

    def _resolve_blob_path(self, raw_path: str, *, hierarchical: bool) -> str:
        s = str(raw_path).strip()
        if hierarchical and (s == "~" or s.startswith("~/")):
            home = self._owner_home_prefix()
            s = home if s == "~" else f"{home}/{s[2:]}"
        return _check_safe_blob_path(s)

    def _exec_blob(self, app_obj: CompiledApp, ep: EndpointIR, args: dict[str, Any]) -> Any:
        spec = ep.blob_spec
        if spec is None:
            raise CompiledApiError("ERR_BAD_CONFIG", 500, f"blob_store {ep.name} missing blob_spec.")
        tbl = self._table_ir(app_obj.app_name, spec.table)
        is_hier = bool(spec.hierarchical)

        def _require_blob(p: str) -> dict[str, Any]:
            hits = self._fetch_rows(app_obj.app_name, spec.table, where={spec.path_column: p})
            if not hits:
                raise CompiledApiError("ERR_BLOB_NOT_FOUND", 404, f"Blob {p!r} not found.")
            return hits[0]

        if spec.action == "list_path":
            prefix = self._resolve_blob_path(str(args.get("prefix") or "/"), hierarchical=is_hier)
            all_rows = self._fetch_rows(app_obj.app_name, spec.table)
            if not is_hier:
                return self._paginate_and_format(
                    app_obj, tbl, ep, [r for r in all_rows if str(r[spec.path_column]).startswith(prefix)], args
                )
            entry_type = str(args.get("entry_type") or "all").strip().lower()
            if entry_type not in ("all", "files", "dirs"):
                raise CompiledApiError(
                    "ERR_INVALID_PARAM", 422, f"entry_type must be 'all', 'files', or 'dirs'; got {entry_type!r}."
                )
            recursive = bool(args.get("recursive", False))
            base_dir = prefix.rstrip("/")
            dir_prefix = "/" if not base_dir else (base_dir + "/")
            dir_paths: set[str] = set()
            file_entries: list[dict[str, Any]] = []
            for r in all_rows:
                p = str(r[spec.path_column])
                if not p.startswith(dir_prefix):
                    continue
                rel = p[len(dir_prefix) :]
                if not rel:
                    continue
                parts = rel.split("/")
                if recursive:
                    for depth in range(1, len(parts)):
                        dir_paths.add(dir_prefix + "/".join(parts[:depth]) + "/")
                    proj = self._project_row(tbl, r, hide_prose_embedded=ep.hide_prose_embedded, summary_fields=ep.summary_fields)
                    file_entries.append({"entry_type": "file", **proj})
                else:
                    if len(parts) == 1:
                        proj = self._project_row(tbl, r, hide_prose_embedded=ep.hide_prose_embedded, summary_fields=ep.summary_fields)
                        file_entries.append({"entry_type": "file", **proj})
                    else:
                        dir_paths.add(dir_prefix + parts[0] + "/")
            dir_entries = [{"path": dp, "entry_type": "dir"} for dp in sorted(dir_paths)]
            if entry_type == "files":
                combined = file_entries
            elif entry_type == "dirs":
                combined = dir_entries
            else:
                combined = dir_entries + file_entries
            raw_pidx = args.get("page_index")
            raw_plim = args.get("page_limit")
            pidx = max(0, 0 if raw_pidx is None else int(raw_pidx))
            app_ps = int(self._app_opt(app_obj.app_ir, "page_size"))
            limit = max(1, min(app_ps if raw_plim is None else int(raw_plim), app_ps))
            start, end = pidx * limit, (pidx + 1) * limit
            has_more = end < len(combined)
            return self._format_success(
                combined[start:end],
                app_ir=app_obj.app_ir,
                is_list=True,
                has_more=has_more,
                next_page=(pidx + 1) if has_more else None,
            )
        if spec.action == "read":
            return self._ok_row(
                app_obj, tbl, ep, _require_blob(self._resolve_blob_path(str(args.get("path") or ""), hierarchical=is_hier))
            )

        with self._savepoint():
            if spec.action == "write":
                path = self._resolve_blob_path(str(args.get("path") or ""), hierarchical=is_hier)
                content = str(args.get("content") or "")
                hits = self._fetch_rows(app_obj.app_name, spec.table, where={spec.path_column: path})
                if hits:
                    upd = {spec.content_column: content, **({"updated_at": self.world_ir.world_now} if any(c.name == "updated_at" for c in tbl.columns) else {})}
                    res_row = self._update_row(app_obj.app_name, spec.table, hits[0][tbl.primary_key], upd)
                else:
                    row_data = self._fill_row_defaults(tbl, {tbl.primary_key: self._generate_id(app_obj.app_name, spec.table, prefix="BLOB"), spec.path_column: path, spec.content_column: content})
                    res_row = self._insert_row(app_obj.app_name, spec.table, row_data)
                return self._ok_row(app_obj, tbl, ep, res_row)
            if spec.action == "move":
                src = self._resolve_blob_path(str(args.get("src_path") or ""), hierarchical=is_hier)
                dst = self._resolve_blob_path(str(args.get("dst_path") or ""), hierarchical=is_hier)
                blob = _require_blob(src)
                if self._fetch_rows(app_obj.app_name, spec.table, where={spec.path_column: dst}):
                    raise CompiledApiError("ERR_BLOB_EXISTS", 409, f"Destination blob {dst!r} already exists.")
                upd = {spec.path_column: dst, **({"updated_at": self.world_ir.world_now} if any(c.name == "updated_at" for c in tbl.columns) else {})}
                return self._ok_row(app_obj, tbl, ep, self._update_row(app_obj.app_name, spec.table, blob[tbl.primary_key], upd))
            if spec.action == "delete":
                path = self._resolve_blob_path(str(args.get("path") or ""), hierarchical=is_hier)
                self._delete_row(app_obj.app_name, spec.table, _require_blob(path)[tbl.primary_key])
                return self._format_success({"deleted": True, "path": path}, app_ir=app_obj.app_ir)
            if spec.action == "attach_to_record":
                path = self._resolve_blob_path(str(args.get("path") or ""), hierarchical=is_hier)
                target_table, target_id = str(args.get("target_table") or ""), args.get("target_id")
                blob = _require_blob(path)
                if spec.allowed_target_tables and target_table not in spec.allowed_target_tables:
                    raise CompiledApiError("ERR_INVALID_TARGET_TABLE", 400, f"Target table {target_table!r} is not allowed for attachments.")
                t_app, t_tbl, t_ir, _ = resolve_blob_target_table(self.world_ir, app_obj.app_name, spec, target_table=target_table, table_map=self.table_map)
                if t_ir is None:
                    raise CompiledApiError("ERR_UNKNOWN_TABLE", 400, f"Unknown table {t_app}.{t_tbl}.")
                if not self._fetch_rows(t_app, t_tbl, where={t_ir.primary_key: target_id}):
                    raise CompiledApiError("ERR_FK_NOT_FOUND", 404, f"Attachment target {t_app}.{t_tbl}={target_id!r} does not exist.")
                if spec.attachment_table:
                    a_app, a_tbl = resolve_table_ref(self.world_ir, spec.attachment_table, app_obj.app_name)
                    a_ir = self._table_ir(a_app, a_tbl)
                    att_row: dict[str, Any] = {a_ir.primary_key: self._generate_id(a_app, a_tbl, prefix="ATT")}
                    fk_col = spec.target_fk_columns.get(target_table)
                    for col in a_ir.columns:
                        if col.name in att_row:
                            continue
                        is_blob_fk = bool(col.foreign_key and resolve_table_ref(self.world_ir, col.foreign_key.rsplit(".", 1)[0], a_app) == (app_obj.app_name, spec.table))
                        if col.name in ("blob_id", "file_id", tbl.primary_key) or is_blob_fk:
                            att_row[col.name] = blob[tbl.primary_key]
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
                    return self._ok_row(app_obj, a_ir, ep, self._insert_row(a_app, a_tbl, att_row))
                upd = {k: v for k, v in (("attached_table", target_table), ("attached_id", target_id)) if any(c.name == k for c in tbl.columns)}
                res_blob = self._update_row(app_obj.app_name, spec.table, blob[tbl.primary_key], upd) if upd else blob
                return self._ok_row(app_obj, tbl, ep, res_blob)
            raise CompiledApiError("ERR_UNSUPPORTED_BLOB_ACTION", 400, f"Unknown blob action {spec.action!r}.")

    def snapshot_tables(self) -> dict[str, list[dict[str, Any]]]:
        """Return deterministic snapshot of all physical tables sorted by primary key."""
        return {f"{a}.{t}": self._fetch_rows(a, t, order_by_pk=True) for a, t in sorted(self.physical_names)}

    def dump_canonical_bytes(self) -> bytes:
        """Return canonical UTF-8 JSON bytes over all SQLite rows for rollback & determinism checks."""
        return json.dumps(self.snapshot_tables(), sort_keys=True, ensure_ascii=True).encode("utf-8")

    def close(self) -> None:
        self.conn.close()


def compile_world(world_ir: WorldIR) -> CompiledWorld:
    """Compile a validated ``WorldIR`` into an executable in-memory SQLite ``CompiledWorld``."""
    return CompiledWorld(world_ir)
