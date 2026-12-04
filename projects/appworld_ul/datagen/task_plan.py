"""Typed TaskPlanIR workflow compiler (W1-W8) executing against :memory: SQLite for exact DB diffs."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from projects.appworld_ul.compiler.emitter import CompiledApiError, compile_world, is_api_error_result
from projects.appworld_ul.compiler.schema import (
    ALL_COMPLEXITY_TIERS,
    ALL_WORKFLOW_ARCHETYPES,
    CoarsePromptSpec,
    ComplexityTier,
    EndpointIR,
    PlanStepIR,
    TableIR,
    TaskPlanIR,
    VerifierSpec,
    WorkflowArchetype,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import humanize_identifier
from projects.appworld_ul.datagen.personas import sample_complexity_bucket
from projects.appworld_ul.llm.client import ChatClient

_EXCLUDED_WRITE_COLS = frozenset(
    {
        "id",
        "__deleted__",
        "status",
        "state",
        "action",
        "action_name",
        "actionname",
        "owner_email",
        "owneremail",
        "owner_id",
        "ownerid",
        "created_at",
        "createdat",
        "updated_at",
        "updatedat",
        "logged_at",
        "attached_at",
        "added_at",
    }
)

_PLAN_SYSTEM_PROMPT = (
    "You are TaskPlanner for AppWorld-UL. Output ONE valid JSON object matching TaskPlanIR.\n"
    "Fields: plan_id, archetype (exact requested), complexity_tier ('single_write'|'multi_app_write'|'batch_multi_row'), "
    "primary_apps (list[str]), target_table, target_pk (exact PK value from sample_rows, NOT column name), "
    "ul_slots ([]), summary_goal (1 concise plain-English sentence naming concrete write values, zero snake_case/camelCase "
    "identifiers or pagination/exclusion hints), steps (list[PlanStepIR]).\n"
    "PlanStepIR: {step_id, op, app, endpoint, table, params, depends_on}.\n"
    "Ops & params:\n"
    "  - login: app='<app>', params={}\n"
    "  - scan_all: app='<app>', endpoint='<list_paginated|search ep>', params={'out_var': '...', 'filter': {}}\n"
    "  - filter: params={'in_var': '...', 'out_var': '...', 'where': {'<col>': '<val>'}, optional 'gte'/'lte'/'gt'/'lt'/'after_now_col'/'before_now_col'}\n"
    "  - set_diff: params={'out_var': '...', 'left_var': '...', 'right_var': '...', 'left_key': '...', 'right_key': '...'}\n"
    "  - aggregate: params={'out_var': '...', 'in_var': '...', 'mode': 'count'|'sum'|'reconcile_diff', 'field': '...', 'other_var': '...', 'other_field': '...'}\n"
    "  - parse_prose: params={'in_var': '...', 'out_var': '...', 'prose_column': 'body', 'patterns': {'val': '([A-Za-z0-9_-]+)'}}\n"
    "  - mutate: app='<app>', endpoint='<ep>', params={'in_var': '...', 'row_arg_map': {'<pk_col>': '<pk_col>'}, 'static_args': {}, 'out_var': '...'}\n"
    "  - complete: params={'answer': null | '$var:<v>' | '$len:<v>', 'status': 'success'}\n"
    "Rules:\n"
    "1. Never mutate all rows of a table (keep >=1 mutable sibling row untouched). Never use ask_user.\n"
    "2. For state_transition, filter ONLY rows matching that action's from_state and include action_name in static_args.\n"
    "3. For W8_readonly_analytical_qa, emit ZERO mutate steps and set answer='$var:...' or '$len:...'.\n"
    "4. For multi_app_write, emit 2 mutate steps across 2 distinct apps/tables with non-empty diffs.\n"
    "5. For batch_multi_row, choose a filter matching 2-4 rows (prefer batch_filter_candidates) leaving >=1 mutable row.\n"
    "6. For W6_container_lifecycle, use mutating blob_store or collection_membership (add a NEW pair or remove an EXISTING pair)."
)


class WorkflowCompileError(ValueError):
    """Raised when a ``TaskPlanIR`` fails binding, semantic, or SQLite execution checks."""


@dataclass
class BaseCompiledTask:
    """Intermediate compiled base task before UL perturbation injection and authoring."""

    world_ir: WorldIR
    task_plan_ir: TaskPlanIR
    verifier: VerifierSpec
    coarse_prompt: CoarsePromptSpec
    oracle_code_turns: tuple[str, ...]
    blind_code_turns: tuple[str, ...]
    blanket_mutate_code_turns: tuple[str, ...]
    target_context: dict[str, Any] = field(default_factory=dict)


def _to_camel(snake: str) -> str:
    parts = snake.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def _find_ep(world_ir: WorldIR, app_name: str, ep_name: str) -> EndpointIR:
    app = next((a for a in world_ir.apps if a.name == app_name), None)
    if app is None:
        raise WorkflowCompileError(f"Unknown app {app_name!r} in TaskPlanIR.")
    ep = next((e for e in app.endpoints if e.name == ep_name), None)
    if ep is None:
        raise WorkflowCompileError(f"Unknown endpoint {app_name}.{ep_name} in TaskPlanIR.")
    return ep


def _repl_preamble(world_ir: WorldIR, apps_to_login: list[str]) -> str:
    tok_key = "accessToken" if world_ir.naming_style == "camelCase" else "access_token"
    pidx_key = "pageIndex" if world_ir.naming_style == "camelCase" else "page_index"
    plim_key = "pageLimit" if world_ir.naming_style == "camelCase" else "page_limit"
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
    ps_map = ", ".join(
        f"{a.name!r}: {a.page_size if a.page_size is not None else world_ir.page_size}" for a in world_ir.apps
    )
    lines.extend(
        [
            f"def _ak(app_name): return {{{tok_key!r}: tokens[app_name]}} if app_name in tokens else {{}}",
            "def _unwrap_list(res):",
            "    if isinstance(res, list): return res, len(res) > 0",
            "    if isinstance(res, dict) and not ('status_code' in res and 'error' in res):",
            "        if 'items' in res: return res['items'], bool(res.get('has_more'))",
            "        if 'records' in res: return res['records'], res.get('next_page') is not None",
            "        if 'data' in res:",
            "            d = res['data']",
            "            return (d if isinstance(d, list) else [d]), bool(res.get('has_more'))",
            "    return [], False",
            "def _unwrap_obj(res): return res['data'] if isinstance(res, dict) and 'data' in res and 'status' in res else res",
            f"_app_ps = {{{ps_map}}}",
            "def _scan_all(app_name, ep_name, **kw):",
            "    out, pg = [], 0",
            f"    ps = _app_ps.get(app_name, {world_ir.page_size})",
            "    while True:",
            f"        raw = getattr(getattr(apis, app_name), ep_name)(**{{**_ak(app_name), **kw, {pidx_key!r}: pg, {plim_key!r}: ps}})",
            "        rows, more = _unwrap_list(raw)",
            "        if not rows: break",
            "        out.extend(rows)",
            "        if not more: break",
            "        pg += 1",
            "    return out",
            "import re as _re",
            "def _pick_row_from_cols(rows, cols, ans_text):",
            "    txt = str(ans_text or '')",
            "    pos = _re.split(r'(?:;\\s*leave\\b|,\\s*not\\b|\\bnot\\b|\\brather\\s+than\\b|\\binstead\\s+of\\b)', txt, maxsplit=1, flags=_re.IGNORECASE)[0]",
            "    for seg in (pos, txt):",
            "        for col in cols:",
            "            best = None",
            "            for r in rows:",
            "                vs = str(r.get(col, '') or '')",
            "                if not vs: continue",
            "                m = _re.search(r'(?<![A-Za-z0-9_])' + _re.escape(vs) + r'(?![A-Za-z0-9_]|(?:\\.[A-Za-z0-9_]))', seg)",
            "                if m and (best is None or (m.start(), -len(vs)) < best[0]): best = ((m.start(), -len(vs)), r)",
            "            if best is not None: return best[1]",
            "    raise StopIteration('No matching record in answer: ' + txt)",
            "def _pick_row_from_answer(rows, pk_col, ans_text): return _pick_row_from_cols(rows, (pk_col,), ans_text)",
            "vars_ = {}",
        ]
    )
    return "\n".join(lines)


def _compile_step(world_ir: WorldIR, step: PlanStepIR) -> list[str]:
    op, p = step.op, step.params
    if op == "login":
        return []
    if op == "scan_all":
        ep = _find_ep(world_ir, step.app, step.endpoint)
        out_var = p.get("out_var", step.step_id)
        if ep.kind == "get_by_id":
            return [f"vars_[{out_var!r}] = _unwrap_obj(apis.{step.app}.{step.endpoint}(**_ak({step.app!r}), **{dict(p.get('kwargs', {}))!r}))"]
        fkw = dict(p.get("filter", {}))
        if (
            ep.kind == "collection_membership"
            and ep.membership_spec is not None
            and ep.membership_spec.action == "list"
            and ep.membership_spec.container_fk not in fkw
            and _to_camel(ep.membership_spec.container_fk) not in fkw
        ):
            raise WorkflowCompileError("scan_all on collection_membership 'list' requires container_fk filter.")
        for k in ("query", "tag", "date_from", "date_to"):
            if k in p:
                fkw[k] = p[k]
        return [f"vars_[{out_var!r}] = _scan_all({step.app!r}, {step.endpoint!r}, **{fkw!r})"]

    if op == "filter":
        in_var, out_var = p["in_var"], p.get("out_var", step.step_id)
        lines = [f"_src = list(vars_[{in_var!r}])"]
        if p.get("join_var") and p.get("left_key") and p.get("right_key"):
            lines.append(f"_jset = {{r.get({p['right_key']!r}): r for r in vars_[{p['join_var']!r}]}}")
            lines.append(f"_src = [{{**r, **{{k: v for k, v in _jset.get(r.get({p['left_key']!r}), {{}}).items() if k not in r}}}} for r in _src if r.get({p['left_key']!r}) in _jset]")
        if p.get("where"):
            lines.append(
                "_src = [r for r in _src if all("
                "(r.get(k) == v) or (not isinstance(r.get(k), bool) and isinstance(r.get(k), int) and str(r.get(k)) == str(v)) "
                "or (not isinstance(v, bool) and isinstance(v, int) and r.get(k) == str(v)) "
                f"for k, v in {p['where']!r}.items())]"
            )
        if p.get("contains"):
            lines.append(f"_src = [r for r in _src if all(str(v).lower() in str(r.get(k, '')).lower() for k, v in {p['contains']!r}.items())]")
        for cmp_key, sym in (("gt", ">"), ("lt", "<"), ("gte", ">="), ("lte", "<=")):
            if p.get(cmp_key):
                lines.append(f"_src = [r for r in _src if all(float(r[k]) {sym} float(v) for k, v in {p[cmp_key]!r}.items())]")
        if p.get("after_now_col") or p.get("before_now_col"):
            lines.extend(["import datetime as _dt", "_now_dt = _dt.datetime.fromisoformat(prof['world_now'])"])
            if p.get("after_now_col"):
                col = p["after_now_col"]
                lines.append(f"_src = [r for r in _src if r.get({col!r}) and _dt.datetime.fromisoformat(str(r[{col!r}])) > _now_dt]")
            if p.get("before_now_col"):
                col = p["before_now_col"]
                lines.append(f"_src = [r for r in _src if r.get({col!r}) and _dt.datetime.fromisoformat(str(r[{col!r}])) < _now_dt]")
        if "sort_by" in p:
            lines.append(f"_src = sorted(_src, key=lambda r: r[{p['sort_by']!r}], reverse={bool(p.get('descending', False))!r})")
        if "limit" in p:
            lines.append(f"_src = _src[:{int(p['limit'])}]")
        lines.append(f"vars_[{out_var!r}] = _src")
        return lines

    if op == "set_diff":
        out_var = p.get("out_var", step.step_id)
        return [
            f"_rkeys = {{r.get({p['right_key']!r}) for r in vars_[{p['right_var']!r}]}}",
            f"vars_[{out_var!r}] = [r for r in vars_[{p['left_var']!r}] if r.get({p['left_key']!r}) not in _rkeys]",
        ]

    if op == "aggregate":
        out_var = p.get("out_var", step.step_id)
        if step.app and step.endpoint:
            _find_ep(world_ir, step.app, step.endpoint)
            val_key = p.get("result_key", "value")
            return [
                f"_agg = _unwrap_obj(apis.{step.app}.{step.endpoint}(**_ak({step.app!r}), **{dict(p.get('filter', {}))!r}))",
                f"vars_[{out_var!r}] = _agg[{val_key!r}] if isinstance(_agg, dict) and {val_key!r} in _agg else _agg",
            ]
        mode, in_var, fld = p.get("mode", "sum"), p["in_var"], p.get("field", "")
        if mode == "count":
            return [f"vars_[{out_var!r}] = len(vars_[{in_var!r}])"]
        if mode == "sum":
            return [f"vars_[{out_var!r}] = round(sum(float(r[{fld!r}]) for r in vars_[{in_var!r}]), 6)"]
        other_var, other_fld = p["other_var"], p.get("other_field", fld)
        return [
            f"_s1 = float(vars_[{in_var!r}]) if isinstance(vars_[{in_var!r}], (int, float)) else round(sum(float(r[{fld!r}]) for r in vars_[{in_var!r}]), 6)",
            f"_s2 = float(vars_[{other_var!r}]) if isinstance(vars_[{other_var!r}], (int, float)) else round(sum(float(r[{other_fld!r}]) for r in vars_[{other_var!r}]), 6)",
            f"vars_[{out_var!r}] = round(_s1 - _s2, 6)",
        ]

    if op == "parse_prose":
        in_var, out_var, prose_col = p["in_var"], p.get("out_var", step.step_id), p.get("prose_column", "body")
        patterns = p["patterns"]
        if not isinstance(patterns, dict) or not patterns:
            raise WorkflowCompileError(f"parse_prose {step.step_id!r} requires non-empty patterns dict.")
        lines = ["import re as _re", "_parsed = []", f"for _r in vars_[{in_var!r}]:", f"    _txt, _nr = str(_r.get({prose_col!r}, '')), dict(_r)"]
        for fn, pat in patterns.items():
            re.compile(str(pat))
            lines.extend([f"    _m = _re.search({str(pat)!r}, _txt)", f"    if _m: _nr[{fn!r}] = _m.group(1) if _m.lastindex else _m.group(0)"])
        lines.extend(["    _parsed.append(_nr)", f"vars_[{out_var!r}] = _parsed"])
        return lines

    if op == "mutate":
        _find_ep(world_ir, step.app, step.endpoint)
        in_var = p.get("in_var")
        static_args = dict(p.get("static_args", {}))
        row_map = dict(p.get("row_arg_map", {}))
        var_map = dict(p.get("var_arg_map", {}))
        out_var = p.get("out_var", step.step_id)
        if in_var:
            lines = ["_m_out = []", f"for _r in vars_[{in_var!r}]:", f"    _kw = {{**_ak({step.app!r}), **{static_args!r}}}"]
            for ea, rc in row_map.items():
                lines.append(f"    _kw[{ea!r}] = _r[{rc!r}]")
            for ea, ve in var_map.items():
                lines.append(f"    _kw[{ea!r}] = vars_[{ve!r}]")
            lines.extend([f"    _m_out.append(_unwrap_obj(apis.{step.app}.{step.endpoint}(**_kw)))", f"vars_[{out_var!r}] = _m_out"])
            return lines
        lines = [f"_kw = {{**_ak({step.app!r}), **{static_args!r}}}"]
        for ea, ve in var_map.items():
            lines.append(f"_kw[{ea!r}] = vars_[{ve!r}]")
        lines.append(f"vars_[{out_var!r}] = _unwrap_obj(apis.{step.app}.{step.endpoint}(**_kw))")
        return lines

    if op == "complete":
        ans, status = p.get("answer"), p.get("status", "success")
        if isinstance(ans, str) and ans.startswith("$var:"):
            return [f"apis.supervisor.complete_task(answer=vars_[{ans.split(':', 1)[1]!r}], status={status!r})"]
        if isinstance(ans, str) and ans.startswith("$len:"):
            return [f"apis.supervisor.complete_task(answer=len(vars_[{ans.split(':', 1)[1]!r}]), status={status!r})"]
        return [f"apis.supervisor.complete_task(answer={ans!r}, status={status!r})"]

    raise WorkflowCompileError(f"Unsupported TaskPlanIR op {op!r}.")


def execute_oracle_and_diff(
    world_ir: WorldIR,
    oracle_code: str,
    k_allowed: Sequence[Any] = (),
) -> tuple[dict[str, dict[str, Any]], list[str], list[str], Any, dict[str, list[dict[str, Any]]]]:
    """Run ``oracle_code`` against fresh :memory: SQLite and return DB diff + captured vars."""
    cw = compile_world(world_ir.model_copy(deep=True))
    captured_answer: Any = None
    elicited: set[str] = set()
    captured_vars: dict[str, Any] = {}
    try:
        pre_snap = cw.snapshot_tables()
        prof = world_ir.owner_profile.to_supervisor_dict(world_now=world_ir.world_now)
        creds = [app.credentials for app in cw.apps.values()]

        class _Docs:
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
                ql = question.lower()
                parts = []
                for it in k_allowed:
                    dep = getattr(it, "depends_on_id", None)
                    if dep and dep not in elicited:
                        continue
                    if any(str(kw).lower() in ql for kw in getattr(it, "match_keywords", ()) if kw):
                        elicited.add(it.item_id)
                        parts.append(it.answer)
                return " ".join(parts)

            @staticmethod
            def complete_task(answer: Any = None, status: str = "success", explanation: str | None = None) -> dict[str, str]:
                nonlocal captured_answer
                del status, explanation
                captured_answer = answer
                return {"message": "ok"}

        class _Proxy:
            def __init__(self, target: Any) -> None:
                self._t = target

            def __getattr__(self, ep_name: str) -> Any:
                fn = getattr(self._t, ep_name)

                def _call(**kw: Any) -> Any:
                    res = fn(**kw)
                    if is_api_error_result(res):
                        raise WorkflowCompileError(f"{self._t.app_name}.{ep_name} error: {res!r}")
                    return res

                return _call

        class _Apis:
            supervisor = _Sup()
            api_docs = _Docs()

            def __getattr__(self, name: str) -> Any:
                return _Proxy(cw.apps[name])

        code = oracle_code.strip()
        if code.startswith("```"):
            lines = code.splitlines()
            code = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:])
        ns: dict[str, Any] = {"apis": _Apis(), "json": json, "re": re}
        exec(compile(code, "<oracle>", "exec"), ns)  # noqa: S102
        captured_vars = dict(ns.get("vars_") or {})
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
        pk_col = next(t for a in world_ir.apps if a.name == app_n for t in a.tables if t.name == tbl_n).primary_key
        b_map, a_map = {r[pk_col]: r for r in before_rows}, {r[pk_col]: r for r in after_rows}
        diff: dict[str, Any] = {}
        for pk, ar in a_map.items():
            br = b_map.get(pk)
            if br is None:
                diff[str(pk)] = dict(ar)
            elif br != ar:
                diff[str(pk)] = {k: v for k, v in ar.items() if br.get(k) != v}
            else:
                unchanged.append(f"{full_tbl}.{pk}")
        for pk in b_map:
            if pk not in a_map:
                diff[str(pk)] = {"__deleted__": True}
        expected_diff[full_tbl] = diff

    var_rows = {k: v for k, v in captured_vars.items() if isinstance(v, list)}
    return expected_diff, unchanged, allowed_tables, captured_answer, var_rows


def _validate_plan_semantics(world_ir: WorldIR, plan: TaskPlanIR) -> dict[str, tuple[str, str]]:
    """Reject disconnected W1/W3/W4 plans and return ``var_name -> (app, table)`` provenance."""
    var_source: dict[str, tuple[str, str]] = {}
    referenced: set[str] = set()
    table_map = {(a.name, t.name): t for a in world_ir.apps for t in a.tables}
    ep_tbl = {(a.name, e.name): e.table for a in world_ir.apps for e in a.endpoints if e.table}

    for step in plan.steps:
        p = step.params or {}
        for k in ("in_var", "left_var", "right_var", "other_var"):
            if isinstance(p.get(k), str) and p[k]:
                referenced.add(p[k])
        if isinstance(p.get("answer"), str) and p["answer"].startswith("$") and ":" in p["answer"]:
            referenced.add(p["answer"].split(":", 1)[1])
        out_var = str(p.get("out_var") or step.step_id)
        tname = step.table or ep_tbl.get((step.app, step.endpoint), "")
        if step.op == "scan_all" and step.app and tname:
            var_source[out_var] = (step.app, tname)
        elif step.op in ("filter", "parse_prose"):
            src = var_source.get(str(p.get("in_var", "")))
            if src:
                var_source[out_var] = src
            elif step.app and tname:
                var_source[out_var] = (step.app, tname)

    for step in plan.steps:
        if step.op == "set_diff":
            p = step.params or {}
            sl, sr = var_source.get(str(p.get("left_var", ""))), var_source.get(str(p.get("right_var", "")))
            lk, rk = str(p.get("left_key", "")), str(p.get("right_key", ""))
            if sl and sr and sl != sr and lk and rk and lk != rk:
                tl, tr = table_map.get(sl), table_map.get(sr)
                if tl and tr:
                    vl = {r.get(lk) for r in tl.seed_rows if r.get(lk) is not None}
                    vr = {r.get(rk) for r in tr.seed_rows if r.get(rk) is not None}
                    if not (vl & vr):
                        raise WorkflowCompileError(f"set_diff {sl[1]}.{lk} vs {sr[1]}.{rk} shares zero values.")
        if plan.archetype == "W4_cross_app_reconcile" and step.op == "aggregate" and step.params.get("mode") in ("sum", "count"):
            out_v = str(step.params.get("out_var") or step.step_id)
            if out_v not in referenced:
                raise WorkflowCompileError(f"W4 aggregate {out_v!r} is never consumed by downstream reconcile/complete.")
    return var_source


def _extract_write_literals(world_ir: WorldIR, plan: TaskPlanIR) -> tuple[tuple[str, str], ...]:
    apps = {a.name: a for a in world_ir.apps}
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for step in plan.steps:
        if step.op != "mutate":
            continue
        app = apps.get(step.app)
        if app is None:
            continue
        ep = next((e for e in app.endpoints if e.name == step.endpoint), None)
        tbl = next((t for t in app.tables if t.name == (ep.table if ep else plan.target_table)), None)
        sm_cols = frozenset(sm.status_column for sm in app.state_machines)
        fk_cols = frozenset(c.name for c in tbl.columns if c.foreign_key) if tbl else frozenset()
        pk_col = tbl.primary_key if tbl else ""
        owner_col = tbl.owner_column if tbl else None
        for raw_k, raw_v in (step.params.get("static_args") or {}).items():
            if raw_v is None or isinstance(raw_v, bool) or (isinstance(raw_v, str) and raw_v.startswith("$")):
                continue
            low = raw_k.lower()
            if raw_k in (pk_col, owner_col) or raw_k in sm_cols or raw_k in fk_cols or low in _EXCLUDED_WRITE_COLS or low.endswith("_id"):
                continue
            lit = str(int(round(raw_v))) if isinstance(raw_v, float) and abs(raw_v - round(raw_v)) < 1e-9 else str(raw_v).strip()
            key = (low, lit.lower())
            if lit and key not in seen:
                seen.add(key)
                out.append((raw_k, lit))
    return tuple(out)


def compile_task_plan(world_ir: WorldIR, plan: TaskPlanIR) -> BaseCompiledTask:
    """Compile ``plan`` over ``world_ir``, run :memory: SQLite oracle, and extract exact target/cross-app context."""
    app_names = {a.name for a in world_ir.apps}
    for pa in plan.primary_apps:
        if pa not in app_names:
            raise WorkflowCompileError(f"Primary app {pa!r} missing from world.")
    var_source = _validate_plan_semantics(world_ir, plan)

    apps_needed = list(dict.fromkeys([*plan.primary_apps, *(s.app for s in plan.steps if s.app)]))
    preamble = _repl_preamble(world_ir, apps_needed)
    step_lines, pre_mutate, earlier_mutate, post_mutate = [preamble], [], [], []
    mut_idxs = [i for i, s in enumerate(plan.steps) if s.op == "mutate"]
    first_m, last_m = (mut_idxs[0], mut_idxs[-1]) if mut_idxs else (len(plan.steps), len(plan.steps))

    for i, step in enumerate(plan.steps):
        compiled = _compile_step(world_ir, step)
        step_lines.extend(compiled)
        if step.op == "complete":
            continue
        if i < first_m:
            pre_mutate.extend(compiled)
        elif i < last_m:
            earlier_mutate.extend(compiled)
        elif i > last_m:
            post_mutate.extend(compiled)
    if not any(s.op == "complete" for s in plan.steps):
        step_lines.append("apis.supervisor.complete_task(status='success')")

    oracle_code = "\n".join(step_lines)
    oracle_turns = (f"```python\n{oracle_code}\n```",)
    try:
        expected_diff, unchanged, allowed_tables, captured_answer, var_rows = execute_oracle_and_diff(world_ir, oracle_code)
    except (CompiledApiError, KeyError, IndexError, ValueError, AttributeError, TypeError, re.error, StopIteration, ZeroDivisionError) as exc:
        raise WorkflowCompileError(f"Oracle failed during TaskPlan verification: {exc}") from exc

    mutate_steps = [s for s in plan.steps if s.op == "mutate"]
    if plan.archetype != "W8_readonly_analytical_qa" and mutate_steps and not expected_diff:
        raise WorkflowCompileError("Mutating plan produced zero DB diffs.")
    if plan.archetype == "W8_readonly_analytical_qa" and expected_diff:
        raise WorkflowCompileError("W8_readonly_analytical_qa must not mutate DB tables.")

    is_readonly = plan.archetype == "W8_readonly_analytical_qa" or (not mutate_steps and not expected_diff)
    if is_readonly:
        for app_ir in world_ir.apps:
            if app_ir.name in plan.primary_apps:
                unchanged.extend(f"{app_ir.name}.{t.name}" for t in app_ir.tables)

    verifier = VerifierSpec(
        expected_db_diff=expected_diff,
        unchanged_tables_or_rows=tuple(dict.fromkeys(unchanged)),
        expected_answer=captured_answer,
        expect_zero_mutations=is_readonly,
        allowed_mutated_tables=tuple(allowed_tables),
    )

    scan_steps = [s for s in plan.steps if s.op == "scan_all"]
    primary_app = mutate_steps[-1].app if mutate_steps else (scan_steps[0].app if scan_steps else plan.primary_apps[0])
    last_ep = _find_ep(world_ir, mutate_steps[-1].app, mutate_steps[-1].endpoint) if mutate_steps else (
        _find_ep(world_ir, scan_steps[0].app, scan_steps[0].endpoint) if scan_steps else None
    )
    primary_table = (last_ep.table if last_ep else "") or plan.target_table
    app_ir = next(a for a in world_ir.apps if a.name == primary_app)
    tbl_ir: TableIR | None = next((t for t in app_ir.tables if t.name == primary_table), None)
    if tbl_ir is None:
        tbl_ir = app_ir.tables[0]
        primary_table = tbl_ir.name

    target_pks = list(expected_diff.get(f"{primary_app}.{primary_table}", {}).keys())
    if not target_pks and plan.target_pk and any(str(r[tbl_ir.primary_key]) == str(plan.target_pk) for r in tbl_ir.seed_rows):
        target_pks = [plan.target_pk]
    target_rows = [dict(r) for r in tbl_ir.seed_rows if str(r[tbl_ir.primary_key]) in {str(x) for x in target_pks}]
    if not target_rows and tbl_ir.seed_rows:
        target_rows = [dict(tbl_ir.seed_rows[0])]
    primary_pk = str(target_rows[0][tbl_ir.primary_key]) if target_rows else ""

    read_ep = next((e.name for e in app_ir.endpoints if e.kind == "list_paginated" and e.table == primary_table), "")
    if not read_ep:
        read_ep = next((e.name for e in app_ir.endpoints if e.kind in ("search", "get_by_id") and e.table == primary_table), "")
    mutate_ep = mutate_steps[-1].endpoint if mutate_steps else ""

    # Record ONLY explicitly bound cross-app pairs traversed by this plan (reconcile_diff or scanned secondary apps).
    bound_pairs: list[dict[str, Any]] = []
    for step in plan.steps:
        if step.op == "aggregate" and step.params.get("mode") == "reconcile_diff":
            lv, rv = str(step.params.get("in_var", "")), str(step.params.get("other_var", ""))
            sl = var_source.get(lv)
            sr = var_source.get(rv)
            # Also recover source if lv/rv came from sum aggregates
            for prev in plan.steps:
                if prev.op == "aggregate" and str(prev.params.get("out_var", prev.step_id)) == lv:
                    sl = var_source.get(str(prev.params.get("in_var", "")))
                if prev.op == "aggregate" and str(prev.params.get("out_var", prev.step_id)) == rv:
                    sr = var_source.get(str(prev.params.get("in_var", "")))
            if sl and sr and sl != sr:
                bound_pairs.append(
                    {
                        "kind": "reconcile_diff",
                        "left": sl,
                        "right": sr,
                        "left_field": str(step.params.get("field") or ""),
                        "right_field": str(step.params.get("other_field") or step.params.get("field") or ""),
                    }
                )
    for app_t in dict.fromkeys(var_source.values()):
        if app_t != (primary_app, primary_table):
            bound_pairs.append({"kind": "scanned_secondary", "left": (primary_app, primary_table), "right": app_t})

    write_lits = _extract_write_literals(world_ir, plan)
    blind_turns = oracle_turns if is_readonly else (f"```python\n{preamble}\napis.supervisor.complete_task(status='success')\n```",)
    m_ep_ir = next((e for e in app_ir.endpoints if e.name == mutate_ep), None) if mutate_ep else None
    if is_readonly:
        blanket_turns: tuple[str, ...] = ("```python\napis.supervisor.complete_task(answer='0', status='success')\n```",)
    elif read_ep and mutate_ep and m_ep_ir is not None and m_ep_ir.kind not in ("blob_store", "collection_membership", "batch_from_collection"):
        blanket_turns = (
            f"```python\n{preamble}\n_rows = _scan_all({primary_app!r}, {read_ep!r})\n"
            f"for _r in _rows:\n    try: apis.{primary_app}.{mutate_ep}(**_ak({primary_app!r}), **{dict(mutate_steps[-1].params.get('static_args', {}))!r}, {tbl_ir.primary_key}=_r[{tbl_ir.primary_key!r}])\n    except Exception: pass\n"
            "apis.supervisor.complete_task(status='success')\n```",
        )
    else:
        blanket_turns = ("```python\napis.supervisor.complete_task(status='success')\n```",)

    target_context: dict[str, Any] = {
        "primary_app": primary_app,
        "primary_table": primary_table,
        "primary_pk": primary_pk,
        "pk_col": tbl_ir.primary_key,
        "target_row": target_rows[0] if target_rows else {},
        "target_rows": target_rows,
        "read_ep": read_ep,
        "mutate_ep": mutate_ep,
        "static_args": dict(mutate_steps[-1].params.get("static_args", {})) if mutate_steps else {},
        "row_arg_map": dict(mutate_steps[-1].params.get("row_arg_map", {})) if mutate_steps else {},
        "is_readonly": is_readonly,
        "is_batch": len(target_rows) > 1 or plan.complexity_tier == "batch_multi_row",
        "preamble": preamble,
        "pre_mutate_lines": pre_mutate,
        "earlier_mutate_lines": earlier_mutate,
        "post_mutate_lines": post_mutate,
        "bound_secondary_pairs": bound_pairs,
        "var_rows": var_rows,
        "active_where": {
            k: v
            for s in plan.steps
            if s.op == "filter"
            for k, v in (s.params.get("where") or {}).items()
            if k != tbl_ir.primary_key
        },
    }
    coarse = CoarsePromptSpec(
        task_id=f"{world_ir.world_id}__{plan.plan_id}",
        world_id=world_ir.world_id,
        archetype=plan.archetype,
        owner_name=world_ir.owner_profile.name,
        goal_action=plan.summary_goal or f"Complete the {humanize_identifier(plan.archetype)} task.",
        target_surface_terms=tuple(
            term for term in (primary_pk,) if term
        ),
        required_write_literals=write_lits,
        persona_context=world_ir.persona_card.model_dump(),
    )
    return BaseCompiledTask(
        world_ir=world_ir,
        task_plan_ir=plan,
        verifier=verifier,
        coarse_prompt=coarse,
        oracle_code_turns=oracle_turns,
        blind_code_turns=blind_turns,
        blanket_mutate_code_turns=blanket_turns,
        target_context=target_context,
    )


def _summarize_world(world_ir: WorldIR, *, exclude_apps: Sequence[str] = ()) -> dict[str, Any]:
    excluded = set(exclude_apps)
    apps_out: list[dict[str, Any]] = []
    for app in [a for a in world_ir.apps if a.name not in excluded][:5]:
        tables_out = []
        for tbl in app.tables:
            page_sz = app.page_size if app.page_size is not None else world_ir.page_size
            # Include both early rows and Page 2+ rows so tasks exercise pagination naturally.
            sample_rows = list(tbl.seed_rows[:2]) + list(tbl.seed_rows[page_sz : page_sz + 3])
            tables_out.append(
                {
                    "name": tbl.name,
                    "primary_key": tbl.primary_key,
                    "columns": [{"name": c.name, "col_type": c.col_type, "enum_values": list(c.enum_values), "foreign_key": c.foreign_key} for c in tbl.columns],
                    "prose_columns": list(tbl.prose_columns),
                    "prose_embedded_fields": list(tbl.prose_embedded_fields),
                    "sample_rows": sample_rows,
                }
            )
        apps_out.append(
            {
                "name": app.name,
                "state_machines": [
                    {
                        "name": sm.name,
                        "table": sm.table,
                        "status_column": sm.status_column,
                        "transitions": [{"action": t.action_name, "from": t.from_state, "to": t.to_state} for t in sm.transitions],
                    }
                    for sm in app.state_machines
                ],
                "endpoints": [
                    {
                        "name": e.name,
                        "kind": e.kind,
                        "table": e.table,
                        "writable_fields": list(e.writable_fields),
                        "required_fields": list(e.required_fields),
                        "membership_spec": e.membership_spec.model_dump() if e.membership_spec else None,
                        "blob_spec": e.blob_spec.model_dump() if e.blob_spec else None,
                    }
                    for e in app.endpoints
                ],
                "tables": tables_out,
            }
        )
    return {"world_id": world_ir.world_id, "world_now": world_ir.world_now, "apps": apps_out}


def sample_plan_specs(
    world_ir: WorldIR,
    count: int,
    seed: int,
    *,
    exclude_apps: Sequence[str] = (),
) -> list[tuple[WorkflowArchetype, ComplexityTier, str]]:
    """Sample ``count`` ``(archetype, complexity_tier, mix_bucket)`` tuples using ``datagen.complexity_mix``."""
    rng = random.Random(abs(seed) * 193 + 11)
    excluded = set(exclude_apps)
    core_apps = [a for a in world_ir.apps if a.name not in excluded] or list(world_ir.apps)
    has_multi_app = len(core_apps) >= 2
    has_multi_table = sum(len(a.tables) for a in core_apps) >= 2
    has_prose = any(t.prose_embedded_fields for a in core_apps for t in a.tables)
    has_dt = any(
        c.col_type == "datetime" and "created" not in c.name.lower() and "updated" not in c.name.lower()
        for a in core_apps
        for t in a.tables
        for c in t.columns
    )
    has_container = any(
        (e.kind == "blob_store" and e.blob_spec and e.blob_spec.action != "list_path")
        or (e.kind == "collection_membership" and e.membership_spec and e.membership_spec.action in ("add", "remove"))
        for a in core_apps
        for e in a.endpoints
    )
    eligible: list[WorkflowArchetype] = [
        arch
        for arch in ALL_WORKFLOW_ARCHETYPES
        if (arch != "W4_cross_app_reconcile" or has_multi_app)
        and (arch not in ("W1_multi_hop_join_mutate", "W3_set_difference_gap") or has_multi_table)
        and (arch != "W5_temporal_arithmetic" or has_dt)
        and (arch != "W6_container_lifecycle" or has_container)
        and (arch != "W7_prose_extraction_action" or has_prose)
    ]
    single_arches = [a for a in ("W2_paginated_scan_batch", "W5_temporal_arithmetic", "W6_container_lifecycle", "W7_prose_extraction_action") if a in eligible] or [a for a in eligible if a != "W8_readonly_analytical_qa"] or eligible
    multi_arches = [a for a in ("W1_multi_hop_join_mutate", "W4_cross_app_reconcile", "W3_set_difference_gap") if a in eligible]

    out: list[tuple[WorkflowArchetype, ComplexityTier, str]] = []
    for idx in range(count):
        bucket = sample_complexity_bucket(seed + idx * 31)
        if bucket == "readonly_qa":
            arch: WorkflowArchetype = "W8_readonly_analytical_qa"
            tier: ComplexityTier = "single_write"
        elif bucket == "simple_single_app":
            arch = single_arches[(idx + rng.randrange(len(single_arches))) % len(single_arches)]
            tier = "single_write"
        elif bucket == "hard_compositional" and has_multi_app and multi_arches:
            arch = multi_arches[(idx + seed) % len(multi_arches)]
            tier = "multi_app_write" if arch != "W3_set_difference_gap" else rng.choice(("single_write", "multi_app_write"))
        else:
            pool = [a for a in eligible if a != "W8_readonly_analytical_qa"] or eligible
            arch = pool[(idx + rng.randrange(len(pool))) % len(pool)]
            tiers: tuple[ComplexityTier, ...] = ALL_COMPLEXITY_TIERS if has_multi_app else ("single_write", "batch_multi_row")
            tier = "single_write" if arch == "W8_readonly_analytical_qa" else tiers[(idx + seed) % len(tiers)]
        out.append((arch, tier, bucket))
    return out


def generate_task_plan(
    client: ChatClient,
    world_ir: WorldIR,
    *,
    archetype: WorkflowArchetype,
    complexity_tier: ComplexityTier = "single_write",
    seed: int = 0,
    exclude_apps: Sequence[str] = (),
    max_attempts: int = 3,
) -> BaseCompiledTask:
    """Generate and compile a verified ``BaseCompiledTask`` via ``ChatClient`` with repair retries."""
    summary = _summarize_world(world_ir, exclude_apps=exclude_apps)
    last_err = ""
    for attempt in range(max_attempts):
        payload = {
            "world_summary": summary,
            "plan_id": f"{archetype[:2].lower()}_{complexity_tier}_{seed}_{attempt}",
            "archetype": archetype,
            "complexity_tier": complexity_tier,
            **({"previous_error": last_err} if last_err else {}),
        }
        raw, _ = client.complete_json(
            [
                {"role": "system", "content": _PLAN_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            stage="TASK_PLAN",
            trace_meta={"world_id": world_ir.world_id, "archetype": archetype, "attempt": attempt + 1},
        )
        try:
            plan = TaskPlanIR.model_validate(raw)
            return compile_task_plan(world_ir, plan)
        except (ValidationError, WorkflowCompileError, KeyError, TypeError, ValueError) as exc:
            last_err = str(exc)[:400]
    raise WorkflowCompileError(f"generate_task_plan failed after {max_attempts} attempts: {last_err}")
