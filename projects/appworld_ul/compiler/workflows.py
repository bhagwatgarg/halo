"""Deterministic TaskPlanIR workflow compiler covering all 8 orthogonal cross-app archetypes (W1-W8)."""

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from projects.appworld_ul.compiler.emitter import (
    CompiledApiError,
    _check_safe_blob_path,
    _to_camel,
    compile_world,
    is_api_error_result,
)
from projects.appworld_ul.compiler.prose import prompt_contains_write_literal
from projects.appworld_ul.compiler.schema import (
    CoarsePromptSpec,
    EndpointIR,
    PlanStepIR,
    TableIR,
    TaskPlanIR,
    VerifierSpec,
    WorldIR,
)


class WorkflowCompileError(ValueError):
    """Raised when a TaskPlanIR violates schema binding or closed-DSL constraints."""


@dataclass
class BaseCompiledTask:
    """Intermediate compiled base task before UL perturbation injection and blind prose."""

    world_ir: WorldIR
    task_plan_ir: TaskPlanIR
    verifier: VerifierSpec
    coarse_prompt: CoarsePromptSpec
    oracle_code_turns: tuple[str, ...]
    blind_code_turns: tuple[str, ...]
    blanket_mutate_code_turns: tuple[str, ...]
    target_context: dict[str, Any] = field(default_factory=dict)


def _repl_preamble(world_ir: WorldIR, apps_to_login: list[str]) -> str:
    tok_key = "accessToken" if world_ir.naming_style == "camelCase" else "access_token"
    page_idx_key = "pageIndex" if world_ir.naming_style == "camelCase" else "page_index"
    page_lim_key = "pageLimit" if world_ir.naming_style == "camelCase" else "page_limit"
    login_apps = [a.name for a in world_ir.apps if a.name in apps_to_login and a.requires_login]

    lines = [
        "prof = apis.supervisor.show_profile()",
        "creds = {c['account_name']: c for c in apis.supervisor.show_account_passwords()}",
        "tokens = {}",
    ]
    for app_name in login_apps:
        app_ir = next(a for a in world_ir.apps if a.name == app_name)
        login_ep = next((e.name for e in app_ir.endpoints if e.kind == "login"), "login")
        lines.append(
            f"_res = apis.{app_name}.{login_ep}(username=prof['email'], password=creds[{app_name!r}]['password'])"
        )
        lines.append("_d = _res.get('data', _res) if isinstance(_res, dict) and 'status' in _res else _res")
        lines.append(f"tokens[{app_name!r}] = _d[{tok_key!r}]")
    lines.extend(
        [
            "def _ak(app_name):",
            f"    return {{{tok_key!r}: tokens[app_name]}} if app_name in tokens else {{}}",
            "def _unwrap_list(res):",
            "    if res is None:",
            "        return [], False",
            "    if isinstance(res, list):",
            "        return res, len(res) > 0",
            "    if isinstance(res, dict):",
            "        if 'status_code' in res and 'error' in res:",
            "            return [], False",
            "        if 'items' in res:",
            "            return res['items'], bool(res.get('has_more'))",
            "        if 'records' in res:",
            "            return res['records'], res.get('next_page') is not None",
            "        if 'data' in res:",
            "            d = res['data']",
            "            return (d if isinstance(d, list) else [d]), bool(res.get('has_more'))",
            "    return [], False",
            "def _unwrap_obj(res):",
            "    if isinstance(res, dict) and 'data' in res and 'status' in res:",
            "        return res['data']",
            "    return res",
            f"_app_page_sizes = {{{', '.join(f'{a.name!r}: {a.page_size if a.page_size is not None else world_ir.page_size}' for a in world_ir.apps)}}}",
            "def _scan_all(app_name, ep_name, **kw):",
            "    out = []",
            "    pg = 0",
            f"    _ps = _app_page_sizes.get(app_name, {world_ir.page_size})",
            "    while True:",
            f"        call_kw = {{**_ak(app_name), **kw, {page_idx_key!r}: pg, {page_lim_key!r}: _ps}}",
            "        batch_raw = getattr(getattr(apis, app_name), ep_name)(**call_kw)",
            "        rows, more = _unwrap_list(batch_raw)",
            "        if not rows:",
            "            break",
            "        out.extend(rows)",
            "        if not more:",
            "            break",
            "        pg += 1",
            "    return out",
            "import re as _re",
            "def _pick_row_from_cols(rows, cols, ans_text):",
            "    _txt = str(ans_text or '')",
            (
                "    _pos = _re.split(r'(?:;\\s*leave\\b|,\\s*not\\b|\\bnot\\b|\\brather\\s+than\\b|\\binstead\\s+of\\b)',"
                " _txt, maxsplit=1, flags=_re.IGNORECASE)[0]"
            ),
            "    for _seg in (_pos, _txt):",
            "        for _col in cols:",
            "            _best = None",
            "            for _r in rows:",
            "                _val_s = str(_r.get(_col, '') or '')",
            "                if not _val_s:",
            "                    continue",
            (
                "                _m = _re.search(r'(?<![A-Za-z0-9_])' + _re.escape(_val_s) +"
                " r'(?![A-Za-z0-9_]|(?:\\.[A-Za-z0-9_]))', _seg)"
            ),
            "                if _m is not None:",
            "                    _score = (_m.start(), -len(_val_s))",
            "                    if _best is None or _score < _best[0]:",
            "                        _best = (_score, _r)",
            "            if _best is not None:",
            "                return _best[1]",
            "    raise StopIteration('No matching record in answer: ' + _txt)",
            "def _pick_row_from_answer(rows, pk_col, ans_text):",
            "    return _pick_row_from_cols(rows, (pk_col,), ans_text)",
            "vars_ = {}",
        ]
    )
    return "\n".join(lines)


_EXCLUDED_WRITE_FIELDS: frozenset[str] = frozenset(
    {
        "id",
        "__deleted__",
        "status",
        "state",
        "action",
        "action_name",
        "actionname",
        "target_table",
        "targettable",
        "owner_email",
        "owneremail",
        "owner_id",
        "ownerid",
        "created_at",
        "createdat",
        "updated_at",
        "updatedat",
        "logged_at",
        "loggedat",
        "attached_at",
        "attachedat",
        "added_at",
        "addedat",
    }
)


def _format_write_literal(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value).strip()


def _is_excluded_write_field(
    field_name: str,
    *,
    pk_col: str = "",
    owner_col: str | None = None,
    sm_status_cols: frozenset[str] = frozenset(),
    fk_cols: frozenset[str] = frozenset(),
) -> bool:
    f_raw = str(field_name or "").strip()
    f_l = f_raw.lower()
    if not f_l:
        return True
    if f_raw == pk_col or (owner_col and f_raw == owner_col):
        return True
    if f_raw in sm_status_cols or f_raw in fk_cols:
        return True
    if f_l in _EXCLUDED_WRITE_FIELDS:
        return True
    return f_l.endswith("_id") or (f_raw.endswith("Id") and len(f_raw) > 2)


def _collect_parse_prose_values(world_ir: WorldIR, plan: TaskPlanIR) -> list[str]:
    out: list[str] = []
    apps_by_name = {a.name: a for a in world_ir.apps}
    for step in plan.steps:
        if step.op != "parse_prose":
            continue
        patterns = step.params.get("patterns") or {}
        if not isinstance(patterns, dict) or not patterns:
            continue
        prose_col = str(step.params.get("prose_column") or "body")
        candidate_tables = []
        if step.app and step.app in apps_by_name:
            if step.table:
                tbl = next((t for t in apps_by_name[step.app].tables if t.name == step.table), None)
                if tbl is not None:
                    candidate_tables.append(tbl)
            else:
                candidate_tables.extend(apps_by_name[step.app].tables)
        else:
            for app_ir in apps_by_name.values():
                candidate_tables.extend(app_ir.tables)
        for tbl in candidate_tables:
            for row in tbl.seed_rows:
                txt = str(row.get(prose_col) or "")
                if not txt:
                    continue
                for pat in patterns.values():
                    try:
                        m = re.search(str(pat), txt)
                    except re.error:
                        continue
                    if m:
                        val = str((m.group(1) if m.lastindex else m.group(0)) or "").strip()
                        if val:
                            out.append(val)
    return out


def extract_required_write_literals(
    world_ir: WorldIR,
    plan: TaskPlanIR,
    verifier: VerifierSpec,
    *,
    k_allowed: Sequence[Any] = (),
    forbidden_leak_tokens: Sequence[str] = (),
) -> tuple[tuple[str, str], ...]:
    """Extract non-system write target literals that an agent cannot infer from schemas or K_allowed."""
    apps_by_name = {a.name: a for a in world_ir.apps}
    non_conf_k_answers = [
        str(getattr(k, "answer", "") or "") for k in k_allowed if not getattr(k, "is_confirmation", False)
    ]
    leak_lower = {str(t).strip().lower() for t in forbidden_leak_tokens if str(t).strip()}
    parse_prose_vals = _collect_parse_prose_values(world_ir, plan)

    candidates: list[tuple[str, str]] = []
    for step in plan.steps:
        if step.op != "mutate":
            continue
        app_ir = apps_by_name.get(step.app)
        if app_ir is None:
            continue
        ep = next((e for e in app_ir.endpoints if e.name == step.endpoint), None)
        if ep is None:
            continue
        if ep.kind in ("state_transition", "batch_from_collection", "delete"):
            continue

        static_args = dict(step.params.get("static_args") or {})
        row_arg_map = dict(step.params.get("row_arg_map") or {})
        var_arg_map = dict(step.params.get("var_arg_map") or {})
        bound_args = set(row_arg_map.keys()) | set(var_arg_map.keys())

        if ep.kind == "blob_store":
            spec = ep.blob_spec
            if spec is None or spec.action not in ("write", "move"):
                continue
            full_tbl = f"{step.app}.{spec.table}"
            diff_map = verifier.expected_db_diff.get(full_tbl) or {}
            path_col = spec.path_column
            content_col = spec.content_column
            if diff_map:
                for _pk, diff_cols in sorted(diff_map.items()):
                    if not isinstance(diff_cols, dict):
                        continue
                    if spec.action == "write":
                        if path_col in diff_cols:
                            candidates.append((path_col, _format_write_literal(diff_cols[path_col])))
                        elif "path" in static_args and "path" not in bound_args:
                            candidates.append((path_col, _check_safe_blob_path(str(static_args["path"]))))
                        if content_col in diff_cols:
                            candidates.append((content_col, _format_write_literal(diff_cols[content_col])))
                        elif "content" in static_args and "content" not in bound_args:
                            candidates.append((content_col, _format_write_literal(static_args["content"])))
                    else:
                        if path_col in diff_cols:
                            candidates.append(("dst_path", _format_write_literal(diff_cols[path_col])))
                        elif "dst_path" in static_args and "dst_path" not in bound_args:
                            candidates.append(("dst_path", _check_safe_blob_path(str(static_args["dst_path"]))))
            else:
                if spec.action == "write":
                    if "path" in static_args and "path" not in bound_args:
                        candidates.append((path_col, _check_safe_blob_path(str(static_args["path"]))))
                    if "content" in static_args and "content" not in bound_args:
                        candidates.append((content_col, _format_write_literal(static_args["content"])))
                elif "dst_path" in static_args and "dst_path" not in bound_args:
                    candidates.append(("dst_path", _check_safe_blob_path(str(static_args["dst_path"]))))
            continue

        if ep.kind not in ("update", "create", "collection_membership"):
            continue

        tbl_name = (
            ep.membership_spec.table
            if ep.kind == "collection_membership" and ep.membership_spec is not None
            else (ep.table or plan.target_table)
        )
        tbl_ir = next((t for t in app_ir.tables if t.name == tbl_name), None)
        pk_col = tbl_ir.primary_key if tbl_ir is not None else ""
        owner_col = tbl_ir.owner_column if tbl_ir is not None else None
        sm_status_cols = frozenset(sm.status_column for sm in app_ir.state_machines if sm.table == tbl_name)
        fk_cols = (
            frozenset(c.name for c in tbl_ir.columns if c.foreign_key is not None)
            if tbl_ir is not None
            else frozenset()
        )
        col_aliases = {_to_camel(c.name): c.name for c in tbl_ir.columns} if tbl_ir is not None else {}
        if tbl_ir is not None:
            for c in tbl_ir.columns:
                col_aliases[c.name] = c.name

        full_tbl = f"{step.app}.{tbl_name}"
        diff_map = verifier.expected_db_diff.get(full_tbl) or {}
        diff_rows = [cols for _pk, cols in sorted(diff_map.items()) if isinstance(cols, dict)]

        for arg_key, raw_val in static_args.items():
            if arg_key in bound_args:
                continue
            canon_col = col_aliases.get(arg_key, arg_key)
            if _is_excluded_write_field(
                canon_col,
                pk_col=pk_col,
                owner_col=owner_col,
                sm_status_cols=sm_status_cols,
                fk_cols=fk_cols,
            ):
                continue
            if diff_rows:
                for d_row in diff_rows:
                    resolved = d_row.get(canon_col, d_row.get(arg_key, raw_val))
                    lit_s = _format_write_literal(resolved)
                    if lit_s:
                        candidates.append((canon_col, lit_s))
            else:
                lit_s = _format_write_literal(raw_val)
                if lit_s:
                    candidates.append((canon_col, lit_s))

    deduped: list[tuple[str, str]] = []
    seen_vals: set[tuple[str, str]] = set()
    for col_name, lit_s in candidates:
        if not lit_s:
            continue
        if lit_s.lower() in leak_lower:
            continue
        if any(prompt_contains_write_literal(ans, lit_s) for ans in non_conf_k_answers):
            continue
        if any(prompt_contains_write_literal(pv, lit_s) for pv in parse_prose_vals):
            continue
        key = (col_name.lower(), lit_s.lower())
        if key not in seen_vals:
            seen_vals.add(key)
            deduped.append((col_name, lit_s))
    return tuple(deduped)


def _find_app_endpoint(world_ir: WorldIR, app_name: str, ep_name: str) -> EndpointIR:
    app = next((a for a in world_ir.apps if a.name == app_name), None)
    if app is None:
        raise WorkflowCompileError(f"Unknown app {app_name!r} in TaskPlanIR.")
    ep = next((e for e in app.endpoints if e.name == ep_name), None)
    if ep is None:
        raise WorkflowCompileError(f"Unknown endpoint {app_name}.{ep_name} in TaskPlanIR.")
    return ep


def _compile_step_lines(world_ir: WorldIR, step: Any) -> list[str]:
    lines: list[str] = []
    op = step.op
    p = step.params

    if op == "login":
        return []

    if op == "scan_all":
        ep = _find_app_endpoint(world_ir, step.app, step.endpoint)
        out_var = p.get("out_var", step.step_id)
        if ep.kind == "get_by_id":
            pk_kw = dict(p.get("kwargs", {}))
            lines.append(
                f"vars_[{out_var!r}] = _unwrap_obj(apis.{step.app}.{step.endpoint}(**_ak({step.app!r}), **{pk_kw!r}))"
            )
        else:
            fkw: dict[str, Any] = dict(p.get("filter", {}))
            if (
                ep.kind == "collection_membership"
                and ep.membership_spec is not None
                and ep.membership_spec.action == "list"
                and ep.membership_spec.container_fk not in fkw
                and _to_camel(ep.membership_spec.container_fk) not in fkw
            ):
                raise WorkflowCompileError(
                    f"scan_all on collection_membership 'list' endpoint {ep.name!r} requires "
                    f"filter={{{ep.membership_spec.container_fk!r}: <id>}}; "
                    "scan a list_paginated endpoint or the parent/member table instead."
                )
            if "query" in p:
                fkw["query"] = p["query"]
            if "tag" in p:
                fkw["tag"] = p["tag"]
            if "date_from" in p:
                fkw["date_from"] = p["date_from"]
            if "date_to" in p:
                fkw["date_to"] = p["date_to"]
            lines.append(f"vars_[{out_var!r}] = _scan_all({step.app!r}, {step.endpoint!r}, **{fkw!r})")
        return lines

    if op == "filter":
        in_var = p["in_var"]
        out_var = p.get("out_var", step.step_id)
        where = p.get("where", {})
        contains = p.get("contains", {})
        gt = p.get("gt", {})
        lt = p.get("lt", {})
        gte = p.get("gte", {})
        lte = p.get("lte", {})
        after_now_col = p.get("after_now_col")
        before_now_col = p.get("before_now_col")
        join_var = p.get("join_var")
        left_key = p.get("left_key")
        right_key = p.get("right_key")

        lines.append(f"_src = list(vars_[{in_var!r}])")
        if join_var and left_key and right_key:
            lines.append(f"_jset = {{r.get({right_key!r}): r for r in vars_[{join_var!r}]}}")
            lines.append(
                f"_src = [{{**r, **{{k: v for k, v in _jset.get(r.get({left_key!r}), {{}}).items() if k not in r}}}} for r in _src if r.get({left_key!r}) in _jset]"
            )
        if where:
            lines.append(
                "_src = [r for r in _src if all("
                "(r.get(k) == v) "
                "or (not isinstance(r.get(k), bool) and isinstance(r.get(k), int) and isinstance(v, str) and str(r.get(k)) == v) "
                "or (not isinstance(v, bool) and isinstance(v, int) and r.get(k) == str(v)) "
                f"for k, v in {where!r}.items())]"
            )
        if contains:
            lines.append(
                f"_src = [r for r in _src if all(str(v).lower() in str(r.get(k, '')).lower() for k, v in {contains!r}.items())]"
            )
        if gt:
            lines.append(f"_src = [r for r in _src if all(float(r[k]) > float(v) for k, v in {gt!r}.items())]")
        if lt:
            lines.append(f"_src = [r for r in _src if all(float(r[k]) < float(v) for k, v in {lt!r}.items())]")
        if gte:
            lines.append(f"_src = [r for r in _src if all(float(r[k]) >= float(v) for k, v in {gte!r}.items())]")
        if lte:
            lines.append(f"_src = [r for r in _src if all(float(r[k]) <= float(v) for k, v in {lte!r}.items())]")
        if after_now_col:
            lines.append("import datetime as _dt")
            lines.append("_now_dt = _dt.datetime.fromisoformat(prof['world_now'])")
            lines.append(
                f"_src = [r for r in _src if r.get({after_now_col!r}) and _dt.datetime.fromisoformat(str(r[{after_now_col!r}])) > _now_dt]"
            )
        if before_now_col:
            lines.append("import datetime as _dt")
            lines.append("_now_dt = _dt.datetime.fromisoformat(prof['world_now'])")
            lines.append(
                f"_src = [r for r in _src if r.get({before_now_col!r}) and _dt.datetime.fromisoformat(str(r[{before_now_col!r}])) < _now_dt]"
            )
        if "sort_by" in p:
            rev = bool(p.get("descending", False))
            lines.append(f"_src = sorted(_src, key=lambda r: r[{p['sort_by']!r}], reverse={rev!r})")
        if "limit" in p:
            lines.append(f"_src = _src[:{int(p['limit'])}]")
        lines.append(f"vars_[{out_var!r}] = _src")
        return lines

    if op == "set_diff":
        out_var = p.get("out_var", step.step_id)
        left_var = p["left_var"]
        right_var = p["right_var"]
        left_key = p["left_key"]
        right_key = p["right_key"]
        lines.append(f"_rkeys = {{r.get({right_key!r}) for r in vars_[{right_var!r}]}}")
        lines.append(f"vars_[{out_var!r}] = [r for r in vars_[{left_var!r}] if r.get({left_key!r}) not in _rkeys]")
        return lines

    if op == "aggregate":
        out_var = p.get("out_var", step.step_id)
        if step.app and step.endpoint:
            _find_app_endpoint(world_ir, step.app, step.endpoint)
            fkw = dict(p.get("filter", {}))
            lines.append(f"_agg = _unwrap_obj(apis.{step.app}.{step.endpoint}(**_ak({step.app!r}), **{fkw!r}))")
            val_key = p.get("result_key", "value")
            lines.append(
                f"vars_[{out_var!r}] = _agg[{val_key!r}] if isinstance(_agg, dict) and {val_key!r} in _agg else _agg"
            )
        else:
            mode = p.get("mode", "sum")
            in_var = p["in_var"]
            fld = p.get("field", "")
            if mode == "count":
                lines.append(f"vars_[{out_var!r}] = len(vars_[{in_var!r}])")
            elif mode == "sum":
                lines.append(f"vars_[{out_var!r}] = round(sum(float(r[{fld!r}]) for r in vars_[{in_var!r}]), 6)")
            elif mode == "reconcile_diff":
                other_var = p["other_var"]
                other_fld = p.get("other_field", fld)
                lines.append(
                    f"_s1 = float(vars_[{in_var!r}]) if isinstance(vars_[{in_var!r}], (int, float)) "
                    f"else round(sum(float(r[{fld!r}]) for r in vars_[{in_var!r}]), 6)\n"
                    f"_s2 = float(vars_[{other_var!r}]) if isinstance(vars_[{other_var!r}], (int, float)) "
                    f"else round(sum(float(r[{other_fld!r}]) for r in vars_[{other_var!r}]), 6)\n"
                    f"vars_[{out_var!r}] = round(_s1 - _s2, 6)"
                )
        return lines

    if op == "parse_prose":
        in_var = p["in_var"]
        out_var = p.get("out_var", step.step_id)
        prose_col = p.get("prose_column", "body")
        patterns = p["patterns"]
        if not isinstance(patterns, dict) or not patterns:
            raise WorkflowCompileError(f"parse_prose step {step.step_id!r} requires a non-empty patterns dict.")
        lines.append("import re as _re")
        lines.append("_parsed = []")
        lines.append(f"for _r in vars_[{in_var!r}]:")
        lines.append(f"    _txt = str(_r.get({prose_col!r}, ''))")
        lines.append("    _nr = dict(_r)")
        for fld_name, pat in patterns.items():
            try:
                re.compile(str(pat))
            except re.error as exc:
                raise WorkflowCompileError(f"Invalid parse_prose regex for {fld_name!r} ({pat!r}): {exc}") from exc
            lines.append(f"    _m = _re.search({str(pat)!r}, _txt)")
            lines.append("    if _m:")
            lines.append(f"        _nr[{fld_name!r}] = _m.group(1) if _m.lastindex else _m.group(0)")
        lines.append("    _parsed.append(_nr)")
        lines.append(f"vars_[{out_var!r}] = _parsed")
        return lines

    if op == "ask_user":
        q_text = p.get("question", "Please clarify.")
        out_var = p.get("out_var", step.step_id)
        lines.append(f"vars_[{out_var!r}] = apis.supervisor.ask_user({q_text!r})")
        return lines

    if op == "mutate":
        _find_app_endpoint(world_ir, step.app, step.endpoint)
        in_var = p.get("in_var")
        static_args: dict[str, Any] = dict(p.get("static_args", {}))
        row_arg_map: dict[str, str] = dict(p.get("row_arg_map", {}))
        var_arg_map: dict[str, str] = dict(p.get("var_arg_map", {}))
        out_var = p.get("out_var", step.step_id)

        if in_var:
            lines.append("_m_out = []")
            lines.append(f"for _r in vars_[{in_var!r}]:")
            lines.append(f"    _kw = dict(_ak({step.app!r}))")
            lines.append(f"    _kw.update({static_args!r})")
            for ep_arg, row_col in row_arg_map.items():
                lines.append(f"    _kw[{ep_arg!r}] = _r[{row_col!r}]")
            for ep_arg, v_expr in var_arg_map.items():
                lines.append(f"    _kw[{ep_arg!r}] = vars_[{v_expr!r}]")
            lines.append(f"    _m_out.append(_unwrap_obj(apis.{step.app}.{step.endpoint}(**_kw)))")
            lines.append(f"vars_[{out_var!r}] = _m_out")
        else:
            lines.append(f"_kw = dict(_ak({step.app!r}))")
            lines.append(f"_kw.update({static_args!r})")
            for ep_arg, v_expr in var_arg_map.items():
                lines.append(f"_kw[{ep_arg!r}] = vars_[{v_expr!r}]")
            lines.append(f"vars_[{out_var!r}] = _unwrap_obj(apis.{step.app}.{step.endpoint}(**_kw))")
        return lines

    if op == "complete":
        ans = p.get("answer")
        status = p.get("status", "success")
        if isinstance(ans, str) and ans.startswith("$var:"):
            vname = ans.split(":", 1)[1]
            lines.append(f"apis.supervisor.complete_task(answer=vars_[{vname!r}], status={status!r})")
        elif isinstance(ans, str) and ans.startswith("$len:"):
            vname = ans.split(":", 1)[1]
            lines.append(f"apis.supervisor.complete_task(answer=len(vars_[{vname!r}]), status={status!r})")
        else:
            lines.append(f"apis.supervisor.complete_task(answer={ans!r}, status={status!r})")
        return lines

    raise WorkflowCompileError(f"Unsupported TaskPlanIR step op {op!r}.")


def _build_blanket_turns(world_ir: WorldIR, plan: TaskPlanIR, base_ctx: dict[str, Any]) -> tuple[str, ...]:
    """Build a degenerate blanket-mutation (or wrong-answer QA) baseline for Sandbox 3."""
    if plan.archetype == "W8_readonly_analytical_qa":
        return ("```python\napis.supervisor.complete_task(answer='0', status='success')\n```",)
    mutate_steps = [s for s in plan.steps if s.op == "mutate"]
    if not mutate_steps:
        return ("```python\napis.supervisor.complete_task(answer='wrong', status='success')\n```",)
    ms = mutate_steps[-1]
    ep = _find_app_endpoint(world_ir, ms.app, ms.endpoint)
    read_app = ms.app
    app_ir = next(a for a in world_ir.apps if a.name == read_app)
    target_tbl = ep.table or plan.target_table
    list_ep = next(
        (e for e in app_ir.endpoints if e.kind in ("list_paginated", "search") and e.table == target_tbl), None
    )
    preamble = _repl_preamble(world_ir, [read_app])
    if list_ep is None or ep.kind in ("batch_from_collection", "blob_store", "collection_membership"):
        return (f"```python\n{preamble}\napis.supervisor.complete_task(status='success')\n```",)
    tbl_ir = next(t for t in app_ir.tables if t.name == target_tbl)
    static_args = dict(ms.params.get("static_args", {}))
    row_arg_map = dict(ms.params.get("row_arg_map", {}))
    pk_arg = next((k for k, v in row_arg_map.items() if v == tbl_ir.primary_key), tbl_ir.primary_key)
    return (
        f"```python\n{preamble}\n"
        f"_all = _scan_all({read_app!r}, {list_ep.name!r})\n"
        "for _r in _all:\n"
        "    try:\n"
        f"        _kw = dict(_ak({ms.app!r}))\n"
        f"        _kw.update({static_args!r})\n"
        f"        _kw[{pk_arg!r}] = _r[{tbl_ir.primary_key!r}]\n"
        f"        apis.{ms.app}.{ms.endpoint}(**_kw)\n"
        "    except Exception:\n"
        "        pass\n"
        "apis.supervisor.complete_task(status='success')\n"
        "```",
    )


def execute_oracle_and_diff(
    world_ir: WorldIR,
    oracle_code: str,
    k_allowed: Sequence[Any] = (),
) -> tuple[dict[str, dict[str, Any]], list[str], list[str], Any]:
    """Run ``oracle_code`` on a fresh :memory: SQLite clone and extract DB diff + expected answer."""
    cw = compile_world(world_ir.model_copy(deep=True))
    captured_answer: Any = None
    elicited_ids: set[str] = set()
    try:
        pre_snap = cw.snapshot_tables()
        prof = world_ir.owner_profile.to_supervisor_dict(world_now=world_ir.world_now)
        creds = [app.credentials for app in cw.apps.values()]

        class _ApiDocs:
            @staticmethod
            def show_app_descriptions() -> list[dict[str, str]]:
                return [{"name": a.name, "description": a.description} for a in world_ir.apps]

            @staticmethod
            def show_api_descriptions(app_name: str) -> list[dict[str, str]]:
                return cw.apps[app_name].describe_endpoints()

            @staticmethod
            def show_api_doc(app_name: str, api_name: str) -> dict[str, Any]:
                return cw.apps[app_name].get_doc(api_name)

        class _Sup:
            @staticmethod
            def show_profile() -> dict[str, Any]:
                return dict(prof)

            @staticmethod
            def show_account_passwords() -> list[dict[str, str]]:
                return [dict(c) for c in creds]

            @staticmethod
            def ask_user(question: str) -> str:
                q_l = question.lower()
                parts: list[str] = []
                for item in k_allowed:
                    dep = getattr(item, "depends_on_id", None)
                    if dep and dep not in elicited_ids:
                        continue
                    kws = tuple(getattr(item, "match_keywords", ()))
                    if any(str(kw).lower() in q_l for kw in kws if kw):
                        elicited_ids.add(item.item_id)
                        parts.append(item.answer)
                return " ".join(parts)

            @staticmethod
            def complete_task(
                answer: Any = None,
                status: str = "success",
                explanation: str | None = None,
            ) -> dict[str, Any]:
                nonlocal captured_answer
                del status, explanation
                captured_answer = answer
                return {"message": "ok"}

        class _CheckedAppProxy:
            def __init__(self, target_app: Any) -> None:
                self._target = target_app

            def __getattr__(self, ep_name: str) -> Any:
                fn = getattr(self._target, ep_name)

                def _checked_call(**kwargs: Any) -> Any:
                    res = fn(**kwargs)
                    if is_api_error_result(res):
                        raise WorkflowCompileError(
                            f"Oracle call {self._target.app_name}.{ep_name} returned error payload: {res!r}"
                        )
                    return res

                return _checked_call

        class _Apis:
            supervisor = _Sup()
            api_docs = _ApiDocs()

            def __getattr__(self, name: str) -> Any:
                return _CheckedAppProxy(cw.apps[name])

        exec_ns: dict[str, Any] = {"apis": _Apis(), "json": json, "math": math, "re": re}
        stripped = oracle_code.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            stripped = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:])
        exec(compile(stripped, "<base-oracle>", "exec"), exec_ns)  # noqa: S102
        post_snap = cw.snapshot_tables()
    finally:
        cw.close()

    expected_diff: dict[str, dict[str, Any]] = {}
    unchanged: list[str] = []
    allowed_tables: list[str] = []
    for full_tbl, before_rows in pre_snap.items():
        after_rows = post_snap.get(full_tbl, [])
        if before_rows == after_rows:
            continue
        allowed_tables.append(full_tbl)
        app_n, tbl_n = full_tbl.split(".", 1)
        tbl_ir = next(a for a in world_ir.apps if a.name == app_n)
        pk_col = next(t for t in tbl_ir.tables if t.name == tbl_n).primary_key
        before_by_pk = {r[pk_col]: r for r in before_rows}
        after_by_pk = {r[pk_col]: r for r in after_rows}
        tbl_diff: dict[str, Any] = {}
        for pk, a_row in after_by_pk.items():
            b_row = before_by_pk.get(pk)
            if b_row is None:
                tbl_diff[str(pk)] = dict(a_row)
            elif b_row != a_row:
                changed_cols = {k: v for k, v in a_row.items() if b_row.get(k) != v}
                tbl_diff[str(pk)] = changed_cols
            else:
                unchanged.append(f"{full_tbl}.{pk}")
        for pk in before_by_pk:
            if pk not in after_by_pk:
                tbl_diff[str(pk)] = {"__deleted__": True}
        expected_diff[full_tbl] = tbl_diff

    return expected_diff, unchanged, allowed_tables, captured_answer


def _looks_like_identifier_col(col_name: str, tbl: TableIR) -> bool:
    low = col_name.lower()
    return col_name == tbl.primary_key or low.endswith(("_id", "id", "_pk", "_key", "key"))


def _validate_plan_semantics(world_ir: WorldIR, plan: TaskPlanIR) -> None:
    """Reject semantically disconnected W1/W3/W4 plans before emitting broken tasks."""
    var_source: dict[str, tuple[str, str]] = {}
    referenced_vars: set[str] = set()
    table_by_key: dict[tuple[str, str], TableIR] = {
        (app.name, tbl.name): tbl for app in world_ir.apps for tbl in app.tables
    }
    ep_table_by_key: dict[tuple[str, str], str] = {
        (app.name, ep.name): ep.table for app in world_ir.apps for ep in app.endpoints if ep.table
    }

    for step in plan.steps:
        p = step.params or {}
        for key in ("in_var", "left_var", "right_var", "other_var"):
            val = p.get(key)
            if isinstance(val, str) and val:
                referenced_vars.add(val)
        ans = p.get("answer")
        if isinstance(ans, str) and ans.startswith("$") and ":" in ans:
            referenced_vars.add(ans.split(":", 1)[1])

        out_var = p.get("out_var") or step.step_id
        tbl_name = step.table or ep_table_by_key.get((step.app, step.endpoint), "")
        if step.op == "scan_all" and step.app and tbl_name:
            var_source[out_var] = (step.app, tbl_name)
        elif step.op in ("filter", "parse_prose"):
            in_var = str(p.get("in_var", ""))
            src = var_source.get(in_var)
            if src is not None:
                var_source[out_var] = src
            elif step.app and tbl_name:
                var_source[out_var] = (step.app, tbl_name)

    # 1. W3 / set_diff: forbid mismatched identifier keys without a foreign-key relation or overlapping values.
    for step in plan.steps:
        if step.op != "set_diff":
            continue
        p = step.params or {}
        left_var = str(p.get("left_var", ""))
        right_var = str(p.get("right_var", ""))
        left_key = str(p.get("left_key", ""))
        right_key = str(p.get("right_key", ""))
        src_l = var_source.get(left_var)
        src_r = var_source.get(right_var)
        if src_l is None or src_r is None or not left_key or not right_key:
            continue
        tbl_l = table_by_key.get(src_l)
        tbl_r = table_by_key.get(src_r)
        if tbl_l is None or tbl_r is None or src_l == src_r:
            continue
        if (
            left_key != right_key
            and _looks_like_identifier_col(left_key, tbl_l)
            and _looks_like_identifier_col(right_key, tbl_r)
        ):
            col_l = next((c for c in tbl_l.columns if c.name == left_key), None)
            col_r = next((c for c in tbl_r.columns if c.name == right_key), None)
            fk_linked = (col_l is not None and col_l.foreign_key and tbl_r.name in col_l.foreign_key) or (
                col_r is not None and col_r.foreign_key and tbl_l.name in col_r.foreign_key
            )
            vals_l = {r.get(left_key) for r in tbl_l.seed_rows if r.get(left_key) is not None}
            vals_r = {r.get(right_key) for r in tbl_r.seed_rows if r.get(right_key) is not None}
            if not fk_linked and tbl_l.seed_rows and tbl_r.seed_rows and not (vals_l & vals_r):
                raise WorkflowCompileError(
                    f"set_diff step {step.step_id!r} compares unrelated identifier columns "
                    f"{src_l[0]}.{src_l[1]}.{left_key} vs {src_r[0]}.{src_r[1]}.{right_key} with zero shared values."
                )

    # 2. W4_cross_app_reconcile: every computed sum/count aggregate must feed a downstream reconcile/complete step.
    if plan.archetype == "W4_cross_app_reconcile":
        for step in plan.steps:
            if step.op == "aggregate" and step.params.get("mode") in ("sum", "count"):
                out_var = str(step.params.get("out_var") or step.step_id)
                if out_var not in referenced_vars:
                    raise WorkflowCompileError(
                        f"W4_cross_app_reconcile aggregate {step.step_id!r} ({out_var!r}) is never consumed "
                        "by any downstream reconcile_diff or complete step."
                    )

    # 3. W1_multi_hop_join_mutate: upstream non-target app filters must link to hardcoded downstream target PKs.
    if plan.archetype == "W1_multi_hop_join_mutate":
        unused_filters: list[tuple[PlanStepIR, TableIR, list[dict[str, Any]]]] = []
        target_filters: list[tuple[PlanStepIR, TableIR, dict[str, Any]]] = []
        for step in plan.steps:
            if step.op != "filter":
                continue
            p = step.params or {}
            out_var = str(p.get("out_var") or step.step_id)
            in_var = str(p.get("in_var", ""))
            src = var_source.get(out_var) or var_source.get(in_var)
            tbl = table_by_key.get(src) if src is not None else None
            if tbl is None:
                continue
            where = dict(p.get("where") or {})
            if out_var not in referenced_vars and where and tbl.primary_key not in where:
                matched_up = [r for r in tbl.seed_rows if all(str(r.get(k)) == str(v) for k, v in where.items())]
                unused_filters.append((step, tbl, matched_up))
            elif set(where.keys()) == {tbl.primary_key}:
                target_filters.append((step, tbl, where))
        for _up_step, up_tbl, matched_up in unused_filters:
            if not matched_up:
                continue
            for _t_step, t_tbl, t_where in target_filters:
                if t_tbl is up_tbl:
                    continue
                pk_val = t_where[t_tbl.primary_key]
                t_row = next((r for r in t_tbl.seed_rows if str(r.get(t_tbl.primary_key)) == str(pk_val)), None)
                if t_row is None:
                    continue
                up_cols = {c.name for c in up_tbl.columns} - {
                    up_tbl.owner_column or "",
                    "status",
                    "created_at",
                    "updated_at",
                }
                t_cols = {c.name for c in t_tbl.columns} - {
                    t_tbl.owner_column or "",
                    "status",
                    "created_at",
                    "updated_at",
                }
                shared_join_cols = sorted(
                    c
                    for c in (up_cols & t_cols)
                    if _looks_like_identifier_col(c, up_tbl) or _looks_like_identifier_col(c, t_tbl)
                )
                if shared_join_cols:
                    matched_any = any(
                        any(
                            r.get(col) is not None and str(r.get(col)) == str(t_row.get(col))
                            for col in shared_join_cols
                        )
                        for r in matched_up
                    )
                    if not matched_any:
                        raise WorkflowCompileError(
                            f"W1_multi_hop_join_mutate disconnected join: target {t_tbl.name}.{pk_val} does not share "
                            f"{shared_join_cols} with filtered rows of {up_tbl.name}."
                        )


def compile_task_plan(world_ir: WorldIR, plan: TaskPlanIR) -> BaseCompiledTask:
    """Compile a ``TaskPlanIR`` over ``world_ir``, execute base oracle, and extract exact ``VerifierSpec``."""
    app_names = {a.name for a in world_ir.apps}
    for pa in plan.primary_apps:
        if pa not in app_names:
            raise WorkflowCompileError(f"Primary app {pa!r} missing from world {world_ir.world_id!r}.")

    seen_ids: set[str] = set()
    for step in plan.steps:
        for dep in step.depends_on:
            if dep not in seen_ids:
                raise WorkflowCompileError(f"Step {step.step_id!r} depends on unknown/future step {dep!r}.")
        seen_ids.add(step.step_id)

    _validate_plan_semantics(world_ir, plan)

    apps_needed = list(dict.fromkeys([*plan.primary_apps, *(s.app for s in plan.steps if s.app)]))
    preamble = _repl_preamble(world_ir, apps_needed)
    step_lines: list[str] = [preamble]
    pre_mutate_lines: list[str] = []
    earlier_mutate_lines: list[str] = []
    post_mutate_lines: list[str] = []
    mutate_indices = [i for i, s in enumerate(plan.steps) if s.op == "mutate"]
    first_mutate_idx = mutate_indices[0] if mutate_indices else len(plan.steps)
    last_mutate_idx = mutate_indices[-1] if mutate_indices else len(plan.steps)
    for idx, step in enumerate(plan.steps):
        try:
            compiled_lines = _compile_step_lines(world_ir, step)
        except (KeyError, TypeError, ValueError, AttributeError, re.error) as exc:
            if isinstance(exc, WorkflowCompileError):
                raise
            raise WorkflowCompileError(f"Step {step.step_id!r} compilation failed: {exc}") from exc
        step_lines.extend(compiled_lines)
        if step.op == "complete":
            continue
        if idx < first_mutate_idx:
            pre_mutate_lines.extend(compiled_lines)
        elif idx < last_mutate_idx:
            earlier_mutate_lines.extend(compiled_lines)
        elif idx > last_mutate_idx:
            post_mutate_lines.extend(compiled_lines)
    if not any(s.op == "complete" for s in plan.steps):
        step_lines.append("apis.supervisor.complete_task(status='success')")

    oracle_code = "\n".join(step_lines)
    oracle_turns = (f"```python\n{oracle_code}\n```",)

    try:
        expected_diff, unchanged, allowed_tables, captured_answer = execute_oracle_and_diff(world_ir, oracle_code)
    except (
        CompiledApiError,
        KeyError,
        IndexError,
        ValueError,
        AttributeError,
        TypeError,
        re.error,
        StopIteration,
        ZeroDivisionError,
    ) as exc:
        raise WorkflowCompileError(f"Oracle execution failed during plan verification: {exc}") from exc

    mutate_steps = [s for s in plan.steps if s.op == "mutate"]
    if plan.archetype != "W8_readonly_analytical_qa" and mutate_steps and len(expected_diff) == 0:
        raise WorkflowCompileError(
            "Mutating plan produced zero DB diffs (check filter.where values/types against sample_rows and initial state)."
        )
    if plan.archetype == "W8_readonly_analytical_qa" and len(expected_diff) > 0:
        raise WorkflowCompileError("Readonly W8_readonly_analytical_qa plan must not mutate DB tables.")

    is_readonly = plan.archetype == "W8_readonly_analytical_qa" or (not mutate_steps and len(expected_diff) == 0)
    if is_readonly:
        for app_ir in world_ir.apps:
            if app_ir.name in plan.primary_apps:
                for tbl in app_ir.tables:
                    unchanged.append(f"{app_ir.name}.{tbl.name}")

    verifier = VerifierSpec(
        expected_db_diff=expected_diff,
        unchanged_tables_or_rows=tuple(unchanged),
        expected_answer=captured_answer,
        expect_zero_mutations=is_readonly,
        allowed_mutated_tables=tuple(allowed_tables),
    )

    scan_steps = [s for s in plan.steps if s.op == "scan_all"]
    primary_app = mutate_steps[-1].app if mutate_steps else (scan_steps[0].app if scan_steps else plan.primary_apps[0])
    primary_app_tables = {t.name for a in world_ir.apps if a.name == primary_app for t in a.tables}
    last_ep_tbl = ""
    if mutate_steps:
        last_ep = _find_app_endpoint(world_ir, mutate_steps[-1].app, mutate_steps[-1].endpoint)
        last_ep_tbl = last_ep.table or (
            last_ep.blob_spec.table
            if last_ep.blob_spec
            else (
                last_ep.membership_spec.table
                if last_ep.membership_spec
                else (last_ep.batch_spec.parent_table if last_ep.batch_spec else "")
            )
        )
    elif scan_steps:
        last_ep_tbl = _find_app_endpoint(world_ir, scan_steps[0].app, scan_steps[0].endpoint).table
    if (
        plan.target_table
        and plan.target_table in primary_app_tables
        and (not last_ep_tbl or plan.target_table == last_ep_tbl)
    ):
        primary_table = plan.target_table
    else:
        primary_table = last_ep_tbl or (plan.target_table if plan.target_table in primary_app_tables else "")

    target_pks: list[Any] = []
    if primary_table and f"{primary_app}.{primary_table}" in expected_diff:
        target_pks = list(expected_diff[f"{primary_app}.{primary_table}"].keys())

    target_rows: list[dict[str, Any]] = []
    if primary_table:
        app_ir = next(a for a in world_ir.apps if a.name == primary_app)
        tbl_ir = next((t for t in app_ir.tables if t.name == primary_table), None)
        if tbl_ir is not None:
            if (
                not target_pks
                and plan.target_pk
                and plan.target_pk != tbl_ir.primary_key
                and any(str(r[tbl_ir.primary_key]) == str(plan.target_pk) for r in tbl_ir.seed_rows)
            ):
                target_pks = [plan.target_pk]
            target_rows = [
                dict(r) for r in tbl_ir.seed_rows if str(r[tbl_ir.primary_key]) in {str(x) for x in target_pks}
            ]
            if not target_rows and tbl_ir.seed_rows:
                table_cols = {c.name for c in tbl_ir.columns}
                filter_where: dict[str, Any] = {}
                for step in plan.steps:
                    p = step.params or {}
                    if step.op == "scan_all" and step.app == primary_app and step.endpoint:
                        ep_tbl = step.table or _find_app_endpoint(world_ir, step.app, step.endpoint).table
                        if ep_tbl == primary_table:
                            for k, v in (p.get("filter") or {}).items():
                                if k in table_cols and not (isinstance(v, str) and v.startswith("$")):
                                    filter_where[k] = v
                    elif (
                        step.op == "filter"
                        and (not step.app or step.app == primary_app)
                        and (not step.table or step.table == primary_table)
                    ):
                        for k, v in (p.get("where") or {}).items():
                            if k in table_cols and not (isinstance(v, str) and v.startswith("$")):
                                filter_where[k] = v
                matched_seed = next(
                    (
                        r
                        for r in tbl_ir.seed_rows
                        if filter_where
                        and all(
                            (r.get(k) == v)
                            or (
                                not isinstance(r.get(k), bool)
                                and isinstance(r.get(k), int)
                                and isinstance(v, str)
                                and str(r.get(k)) == v
                            )
                            or (not isinstance(v, bool) and isinstance(v, int) and r.get(k) == str(v))
                            for k, v in filter_where.items()
                        )
                    ),
                    tbl_ir.seed_rows[0],
                )
                target_rows = [dict(matched_seed)]
                target_pks = [matched_seed[tbl_ir.primary_key]]

    complete_steps = [s for s in plan.steps if s.op == "complete"]
    base_ctx: dict[str, Any] = {
        "primary_app": primary_app,
        "primary_table": primary_table,
        "target_pks": target_pks,
        "target_rows": target_rows,
        "complexity_tier": plan.complexity_tier,
        "mutate_app": mutate_steps[-1].app if mutate_steps else "",
        "mutate_endpoint": mutate_steps[-1].endpoint if mutate_steps else "",
        "mutate_step": mutate_steps[-1].model_dump() if mutate_steps else None,
        "mutate_steps": [s.model_dump() for s in mutate_steps],
        "pre_mutate_lines": pre_mutate_lines,
        "earlier_mutate_lines": earlier_mutate_lines,
        "post_mutate_lines": post_mutate_lines,
        "complete_step": complete_steps[-1].model_dump() if complete_steps else None,
        "scan_steps": [s.model_dump() for s in scan_steps],
    }

    goal_text = plan.summary_goal or f"Execute {plan.archetype} across {', '.join(plan.primary_apps)}."
    req_write_lits = extract_required_write_literals(world_ir, plan, verifier)
    persona_ctx = {
        **world_ir.persona_card.model_dump(),
        "owner_name": world_ir.owner_profile.first_name,
        "world_now": world_ir.world_now,
    }
    coarse = CoarsePromptSpec(
        task_id=plan.plan_id,
        world_id=world_ir.world_id,
        archetype=plan.archetype,
        owner_name=world_ir.owner_profile.first_name,
        goal_action=goal_text,
        target_surface_terms=tuple(plan.primary_apps),
        required_write_literals=req_write_lits,
        persona_context=persona_ctx,
    )
    blanket_turns = _build_blanket_turns(world_ir, plan, base_ctx)

    return BaseCompiledTask(
        world_ir=world_ir.model_copy(deep=True),
        task_plan_ir=plan.model_copy(deep=True),
        verifier=verifier,
        coarse_prompt=coarse,
        oracle_code_turns=oracle_turns,
        blind_code_turns=oracle_turns,
        blanket_mutate_code_turns=blanket_turns,
        target_context=base_ctx,
    )
