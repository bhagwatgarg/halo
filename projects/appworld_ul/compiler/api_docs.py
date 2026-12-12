"""Response/error dialect formatting, parameter aliasing, and AppWorld api_docs builder for CompiledWorld."""

from __future__ import annotations

from typing import Any

from projects.appworld_ul.compiler.schema import (
    AppIR,
    ColumnIR,
    EndpointIR,
    ErrorDialect,
    NamingStyle,
    ResponseDialect,
    TableIR,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import find_state_machine as _find_state_machine_ir

UNGUARDED_READ_KINDS = frozenset({"list_paginated", "search", "get_by_id", "aggregate_compute"})
_COL_TYPE_TO_JSON: dict[str, str] = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "datetime": "string",
    "enum": "string",
}
_ISO_DT_CONSTRAINT = "ISO-8601 datetime (YYYY-MM-DDTHH:MM:SS)"
_STD_PARAMS = (
    "access_token", "page_index", "page_limit", "date_from", "date_to", "sort_by", "record_id", "group_by",
    "target_table", "target_id", "src_path", "dst_path", "action_name", "query", "tag", "prefix", "path",
    "content", "username", "password", "email", "entry_type", "recursive",
)
_BLOB_DOC_PARAMS: dict[str, tuple[tuple[str, str, bool, str, Any], ...]] = {
    "list_path": (("prefix", "string", False, "Directory prefix.", "/"),),
    "read": (("path", "string", True, "Blob path.", None),),
    "delete": (("path", "string", True, "Blob path.", None),),
    "write": (("path", "string", True, "Blob path.", None), ("content", "string", True, "Blob text content.", None)),
    "move": (("src_path", "string", True, "Source blob path.", None), ("dst_path", "string", True, "Destination blob path.", None)),
    "attach_to_record": (
        ("path", "string", True, "Blob path to attach.", None),
        ("target_table", "string", True, "Target table name.", None),
        ("target_id", "string", True, "Target record ID.", None),
    ),
}


class CompiledApiError(ValueError):
    """Structured API error emitted by compiled endpoints."""

    def __init__(self, code: str, status_code: int, message: str, *, hint: str = "") -> None:
        self.code = code
        self.status_code = status_code
        self.raw_message = message
        self.hint = hint
        super().__init__(message)


def to_camel(name: str) -> str:
    parts = name.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def style_name(name: str, style: NamingStyle) -> str:
    return to_camel(name) if style == "camelCase" else name


def normalize_kwargs(kwargs: dict[str, Any], aliases: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in kwargs.items():
        out.setdefault(aliases.get(k, k), v)
    return out


def is_api_error_result(res: Any) -> bool:
    """Return True when a dialect-formatted return payload represents an HTTP/domain error."""
    if not isinstance(res, dict):
        return False
    sc = res.get("status_code")
    return (isinstance(sc, int) and sc >= 400 and "error" in res) or (res.get("ok") is False and "error" in res)


def extract_records(payload: Any, dialect: ResponseDialect | None = None) -> list[dict[str, Any]]:
    """Extract row dicts uniformly from any of the 4 supported response dialects."""
    del dialect
    if payload is None or is_api_error_result(payload):
        return []
    if isinstance(payload, list):
        return [dict(x) for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ("items", "records"):
            if isinstance(payload.get(key), list):
                return [dict(x) for x in payload[key] if isinstance(x, dict)]
        if "data" in payload:
            inner = payload["data"]
            if isinstance(inner, list):
                return [dict(x) for x in inner if isinstance(x, dict)]
            return [dict(inner)] if isinstance(inner, dict) else []
        return [dict(payload)]
    return []


def extract_record(payload: Any, dialect: ResponseDialect | None = None) -> dict[str, Any] | None:
    """Extract a single record dict from any dialect or return None on empty/error payload."""
    del dialect
    if not isinstance(payload, dict) or is_api_error_result(payload):
        return None
    if "data" in payload and "status" in payload:
        return dict(payload["data"]) if isinstance(payload["data"], dict) else None
    return dict(payload)


def app_opt(world_ir: WorldIR, app_ir: AppIR | None, attr: str) -> Any:
    val = getattr(app_ir, attr, None) if app_ir is not None else None
    return getattr(world_ir, attr) if val is None else val


def format_success(
    world_ir: WorldIR,
    payload: Any,
    *,
    app_ir: AppIR | None = None,
    is_list: bool = False,
    has_more: bool = False,
    next_page: int | None = None,
) -> Any:
    dialect: ResponseDialect = app_opt(world_ir, app_ir, "response_dialect")
    if is_list:
        rows = list(payload)
        if dialect == "paginated_items_has_more":
            return {"items": rows, "has_more": has_more}
        if dialect == "status_data_envelope":
            return {"status": "ok", "data": rows, "has_more": has_more}
        if dialect == "records_next_page":
            return {"records": rows, "next_page": next_page}
        return rows
    return {"status": "ok", "data": payload} if dialect == "status_data_envelope" else payload


def raise_or_format_error(
    world_ir: WorldIR,
    exc: CompiledApiError,
    *,
    app_ir: AppIR | None = None,
    is_not_found: bool = False,
) -> Any:
    if world_ir.strict_contract and exc.status_code in (401, 422):
        hint_suffix = f" Hint: {exc.hint}" if exc.hint else ""
        raise CompiledApiError(
            exc.code,
            exc.status_code,
            f"HTTP {exc.status_code} [{exc.code}] {exc.raw_message}{hint_suffix}",
            hint=exc.hint,
        ) from None
    ed: ErrorDialect = app_opt(world_ir, app_ir, "error_dialect")
    if ed == "http_status_dict":
        return {"status_code": exc.status_code, "error": exc.code, "message": exc.raw_message}
    if ed == "empty_result" and is_not_found:
        return None
    if ed == "terse_code":
        raise CompiledApiError(exc.code, exc.status_code, f"ERR:{exc.code}") from None
    hint_suffix = f" Hint: {exc.hint}" if exc.hint and app_opt(world_ir, app_ir, "api_messiness") != "unguarded" else ""
    raise CompiledApiError(exc.code, exc.status_code, f"[{exc.code}] {exc.raw_message}{hint_suffix}", hint=exc.hint) from None


def _col_param_schema(col: ColumnIR | None, default_type: str = "string") -> tuple[str, list[str]]:
    if col is None:
        return default_type, []
    if col.col_type == "enum":
        return "string", [f"value in {list(col.enum_values)!r}"]
    if col.col_type == "datetime":
        return "string", [_ISO_DT_CONSTRAINT]
    return _COL_TYPE_TO_JSON.get(col.col_type, default_type), []


def _endpoint_col_map(app_ir: AppIR, ep: EndpointIR, table_map: dict[tuple[str, str], TableIR]) -> dict[str, ColumnIR]:
    cols: dict[str, ColumnIR] = {}
    t_names: list[str] = []
    if ep.table:
        t_names.append(ep.table)
    if ep.batch_spec:
        t_names.extend([ep.batch_spec.parent_table, ep.batch_spec.child_table, ep.batch_spec.collection_table])
    if ep.membership_spec:
        t_names.append(ep.membership_spec.table)
    if ep.blob_spec:
        t_names.append(ep.blob_spec.table)
    if ep.aggregate_spec:
        t_names.append(ep.aggregate_spec.table)
    for tn in t_names:
        tbl = table_map.get((app_ir.name, tn))
        if tbl is not None:
            for c in tbl.columns:
                cols.setdefault(c.name, c)
    return cols


def build_endpoint_aliases(
    world_ir: WorldIR,
    app_ir: AppIR,
    ep: EndpointIR,
    table_map: dict[tuple[str, str], TableIR],
) -> dict[str, str]:
    aliases: dict[str, str] = {}
    strict = bool(world_ir.strict_contract)
    style = world_ir.naming_style

    def _reg(name: str) -> None:
        if strict:
            aliases[style_name(name, style)] = name
        else:
            aliases[name] = name
            aliases[to_camel(name)] = name

    for p in _STD_PARAMS:
        if strict and p in ("email", "record_id"):
            continue
        _reg(p)
    if ep.table and (app_ir.name, ep.table) in table_map:
        tbl = table_map[(app_ir.name, ep.table)]
        _reg(tbl.primary_key)
        for c in tbl.columns:
            _reg(c.name)
    for col in (*ep.filterable_columns, *ep.required_fields, *ep.optional_fields, *ep.writable_fields, *ep.search_columns):
        _reg(col)
    if ep.aggregate_spec:
        for col in (*ep.aggregate_spec.filter_columns, *((ep.aggregate_spec.group_by,) if ep.aggregate_spec.group_by else ())):
            _reg(col)
    if ep.batch_spec:
        _reg(ep.batch_spec.collection_owner_column)
        for mapping in (ep.batch_spec.parent_field_mapping, ep.batch_spec.child_field_mapping):
            for val in mapping.values():
                if isinstance(val, str) and val.startswith("$arg."):
                    _reg(val.split(".", 1)[1])
    if ep.membership_spec:
        for name in (ep.membership_spec.container_fk, ep.membership_spec.member_fk, *ep.membership_spec.extra_fields):
            _reg(name)
    if ep.blob_spec:
        _reg(ep.blob_spec.path_column)
        _reg(ep.blob_spec.content_column)
    for alias, target in ep.legacy_param_aliases.items():
        aliases[alias] = target
        if not strict:
            aliases.setdefault(to_camel(alias), target)
    if not strict and app_opt(world_ir, app_ir, "api_messiness") == "legacy_quirky":
        if ep.kind in ("list_paginated", "search"):
            aliases.setdefault("page", "page_index")
            aliases.setdefault("limit", "page_limit")
        if ep.kind == "search":
            aliases.setdefault("q_text", "query")
    return aliases


def _endpoint_returned_fields(tbl: TableIR, ep: EndpointIR) -> list[str]:
    hidden = set(tbl.prose_embedded_fields) if ep.hide_prose_embedded else set()
    summary = {tbl.primary_key, *ep.summary_fields} if ep.summary_fields else None
    return [c.name for c in tbl.columns if c.name not in hidden and (summary is None or c.name in summary)]


def build_api_doc(
    world_ir: WorldIR,
    app_ir: AppIR,
    ep: EndpointIR,
    *,
    is_mutating: bool,
    table_map: dict[tuple[str, str], TableIR],
) -> dict[str, Any]:
    style = world_ir.naming_style
    strict = bool(world_ir.strict_contract)
    app_mess, app_ps = app_opt(world_ir, app_ir, "api_messiness"), int(app_opt(world_ir, app_ir, "page_size"))
    ep_desc = ep.description or f"{ep.kind} on {ep.table or app_ir.name}"
    col_map = _endpoint_col_map(app_ir, ep, table_map)

    def p_dict(
        name: str,
        ptype: str = "string",
        required: bool = False,
        desc: str = "",
        default: Any = None,
        constraints: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "name": style_name(name, style),
            "type": ptype,
            "required": required,
            "description": desc,
            "default": default,
            "constraints": list(constraints or ()),
        }

    def col_p(name: str, required: bool, desc: str, default: Any = None) -> dict[str, Any]:
        ptype, constraints = _col_param_schema(col_map.get(name))
        return p_dict(name, ptype, required, desc, default, constraints)

    def page_params() -> list[dict[str, Any]]:
        return [
            p_dict("page_index", "integer", False, "0-based page index.", 0, ["value >= 0"]),
            p_dict("page_limit", "integer", False, f"Page size (default {app_ps}, max {app_ps}).", app_ps, [f"1 <= value <= {app_ps}"]),
        ]

    params: list[dict[str, Any]] = []
    if ep.kind != "login" and ep.requires_auth and app_ir.requires_login:
        tok_req = True if strict else not (app_mess == "unguarded" and ep.kind in UNGUARDED_READ_KINDS)
        params.append(p_dict("access_token", "string", tok_req, f"Session token from {app_ir.name}.login()."))

    method = "POST"
    if ep.kind == "login":
        id_desc = {
            "email": "Account email address.",
            "phone_number": "Account phone number from supervisor.show_profile().",
            "username": "Account username handle.",
        }[app_ir.login_identifier]
        params.extend([
            p_dict("username", "string", strict, id_desc if strict else "User email or handle."),
            p_dict("password", "string", True, "Account password."),
        ])
    elif ep.kind in ("list_paginated", "search"):
        method = "GET"
        if ep.kind == "search":
            params.append(p_dict("query", "string", False, "Substring query across searchable columns."))
            if ep.tag_column:
                params.append(col_p(ep.tag_column if ep.tag_column == "tag" else "tag", False, f"Optional filter on {ep.tag_column}."))
        params.extend(col_p(c, False, f"Optional filter on {c}.") for c in ep.filterable_columns)
        if ep.date_column:
            params.extend([
                p_dict("date_from", "string", False, "Inclusive ISO start datetime.", constraints=[_ISO_DT_CONSTRAINT]),
                p_dict("date_to", "string", False, "Inclusive ISO end datetime.", constraints=[_ISO_DT_CONSTRAINT]),
            ])
        params.append(p_dict("sort_by", "string", False, "Optional sort column (prefix '-' for descending)."))
        params.extend(page_params())
    elif ep.kind == "get_by_id":
        pk = table_map[(app_ir.name, ep.table)].primary_key
        params.append(col_p(pk, True, f"Primary key {pk}."))
        method = "GET"
    elif ep.kind == "aggregate_compute":
        method = "GET"
        if ep.aggregate_spec:
            params.extend(col_p(c, False, f"Optional filter on {c}.") for c in ep.aggregate_spec.filter_columns)
    elif ep.kind in ("create", "update", "delete"):
        pk = table_map[(app_ir.name, ep.table)].primary_key
        seen = set(ep.required_fields)
        if ep.kind in ("update", "delete"):
            params.append(col_p(pk, True, f"Target {pk}."))
            seen.add(pk)
        params.extend(
            col_p(f, True, f"Required field {f}.")
            for f in ep.required_fields
            if not (ep.kind in ("update", "delete") and f == pk)
        )
        for f in (*ep.writable_fields, *ep.optional_fields):
            if f not in seen:
                params.append(col_p(f, False, f"Optional field {f}."))
                seen.add(f)
        method = {"create": "POST", "update": "PATCH", "delete": "DELETE"}[ep.kind]
    elif ep.kind == "state_transition":
        pk = table_map[(app_ir.name, ep.table)].primary_key
        params.append(col_p(pk, True, f"Target {pk}."))
        sm = _find_state_machine_ir(app_ir, ep)
        rel = ([r for r in sm.transitions if r.action_name == ep.action_name] if ep.action_name else list(sm.transitions)) if sm else []
        valid_actions = list(dict.fromkeys(r.action_name for r in rel))
        edges = [f"{r.action_name} ({r.from_state} -> {r.to_state})" for r in rel]
        if not ep.action_name:
            ap = p_dict("action_name", "string", True, f"Transition action name. Valid actions: {', '.join(edges)}." if edges else "Transition action name.")
            if valid_actions:
                ap["constraints"] = [f"value in {valid_actions!r}"]
            params.append(ap)
        if edges and (summary := f"Transitions: {', '.join(edges)}.") not in ep_desc:
            ep_desc = f"{ep_desc.rstrip()} {summary}".strip()
        params.extend(col_p(f, False, f"Optional field {f}.") for f in ep.optional_fields)
    elif ep.kind == "batch_from_collection":
        if ep.batch_spec:
            params.append(col_p(ep.batch_spec.collection_owner_column, False, f"Owner key for {ep.batch_spec.collection_table}."))
        params.extend(col_p(f, True, f"Required field {f}.") for f in ep.required_fields)
        params.extend(col_p(f, False, f"Optional field {f}.") for f in ep.optional_fields)
    elif ep.kind == "collection_membership" and ep.membership_spec:
        ms = ep.membership_spec
        params.append(col_p(ms.container_fk, True, "Container identifier."))
        if ms.action != "list":
            params.append(col_p(ms.member_fk, True, "Member identifier."))
        params.extend(col_p(ef, False, f"Optional field {ef}.") for ef in ms.extra_fields)
        if ms.action == "list":
            params.extend(page_params())
        method = {"list": "GET", "remove": "DELETE", "add": "POST"}[ms.action]
    elif ep.blob_spec:
        method = "GET" if ep.blob_spec.action in ("list_path", "read") else "POST"
        for name, ptype, req, desc, default in _BLOB_DOC_PARAMS.get(ep.blob_spec.action, ()):
            params.append(p_dict(name, ptype, req, desc, default))
        if ep.blob_spec.action == "list_path":
            if ep.blob_spec.hierarchical:
                params.append(
                    p_dict(
                        "entry_type",
                        "string",
                        False,
                        "Filter listed entries ('all', 'files', or 'dirs').",
                        "all",
                        constraints=["value in ['all', 'files', 'dirs']"],
                    )
                )
                params.append(p_dict("recursive", "boolean", False, "Traverse subdirectories recursively.", False))
                h_note = (
                    "Returns mixed directory and file entries when entry_type='all'. "
                    "'~/' prefixes are accepted and resolved to canonical '/home/<handle>/' paths."
                )
                if h_note not in ep_desc:
                    ep_desc = f"{ep_desc.rstrip()} {h_note}".strip()
            params.extend(page_params())

    if app_mess == "legacy_quirky" and ep.legacy_param_aliases:
        existing = {p["name"] for p in params}
        for alias, target in sorted(ep.legacy_param_aliases.items()):
            if alias not in existing:
                ptype, constraints = _col_param_schema(col_map.get(target))
                params.append({"name": alias, "type": ptype, "required": False, "description": f"Legacy alias for {target}.", "default": None, "constraints": constraints})

    resp_extra: dict[str, Any] = {}
    if ep.table and (tbl := table_map.get((app_ir.name, ep.table))) is not None:
        if ep.kind in ("list_paginated", "search") and ep.summary_fields:
            returned = _endpoint_returned_fields(tbl, ep)
            detail_ep = next((e for e in app_ir.endpoints if e.kind == "get_by_id" and e.table == ep.table), None)
            full_cols = _endpoint_returned_fields(tbl, detail_ep) if detail_ep is not None else [
                c.name for c in tbl.columns if not (ep.hide_prose_embedded and c.name in tbl.prose_embedded_fields)
            ]
            detail_only = [c for c in full_cols if c not in set(returned)]
            resp_extra["returned_fields"] = returned
            if detail_only:
                resp_extra["detail_only_fields"] = detail_only
                if detail_ep is not None:
                    resp_extra["detail_endpoint"] = detail_ep.name
                    note = f"Returns summary fields only ({', '.join(returned)}); call {detail_ep.name} for full details ({', '.join(detail_only)})."
                else:
                    note = f"Returns summary fields only ({', '.join(returned)})."
                if note not in ep_desc:
                    ep_desc = f"{ep_desc.rstrip()} {note}".strip()
        elif ep.kind == "get_by_id" and any(
            e.kind in ("list_paginated", "search") and e.table == ep.table and e.summary_fields for e in app_ir.endpoints
        ):
            full_cols = _endpoint_returned_fields(tbl, ep)
            resp_extra["returned_fields"] = full_cols
            note = f"Returns full record details ({', '.join(full_cols)})."
            if note not in ep_desc:
                ep_desc = f"{ep_desc.rstrip()} {note}".strip()
        if ep.kind in ("list_paginated", "search") and ep.date_column is None:
            returned_set = set(_endpoint_returned_fields(tbl, ep))
            if any(c.col_type == "datetime" and c.name in returned_set for c in tbl.columns):
                resp_extra["client_side_date_filter"] = True
                date_note = "Does not support server-side date_from/date_to; filter ISO timestamps client-side."
                if date_note not in ep_desc:
                    ep_desc = f"{ep_desc.rstrip()} {date_note}".strip()
        if ep.inline_member_ids and ep.kind in ("list_paginated", "search", "get_by_id"):
            resp_extra["inline_member_ids_field"] = "member_ids"
            mid_note = "Includes 'member_ids' array of linked record IDs; call the item detail endpoint per ID for full attributes."
            if mid_note not in ep_desc:
                ep_desc = f"{ep_desc.rstrip()} {mid_note}".strip()

    return {
        "app_name": app_ir.name, "api_name": ep.name, "path": f"/{app_ir.name}/{ep.name}",
        "method": method, "description": ep_desc, "parameters": params,
        "response_schemas": {
            "dialect": app_opt(world_ir, app_ir, "response_dialect"),
            "error_dialect": app_opt(world_ir, app_ir, "error_dialect"),
            "page_size": app_ps, "is_mutating": is_mutating,
            **resp_extra,
        },
    }


def build_allowed_params(
    doc: dict[str, Any],
    app_ir: AppIR,
    ep: EndpointIR,
    aliases: dict[str, str],
    *,
    strict_contract: bool = False,
) -> frozenset[str]:
    """Return canonical allowed keyword parameter names for ``ep`` matching ``build_api_doc``."""
    allowed: set[str] = set()
    for p in doc.get("parameters") or ():
        if isinstance(p, dict) and p.get("name"):
            raw_name = str(p["name"])
            allowed.add(aliases.get(raw_name, raw_name))
    if ep.kind != "login" and ep.requires_auth and app_ir.requires_login:
        allowed.add("access_token")
    if not strict_contract:
        if ep.kind == "login":
            allowed.add("email")
        if ep.kind in ("get_by_id", "update", "delete", "state_transition"):
            allowed.add("record_id")
    return frozenset(allowed)
