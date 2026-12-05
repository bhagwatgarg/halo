"""Typed TaskPlanIR workflow compiler (W1-W8) executing against :memory: SQLite for exact DB diffs."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from projects.appworld_ul.compiler.emitter import CompiledApiError, compile_world, is_api_error_result
from projects.appworld_ul.compiler.runtime import _build_supervisor_addresses, _build_supervisor_payment_cards
from projects.appworld_ul.compiler.sandbox import _build_frozen_datetime_module
from projects.appworld_ul.compiler.schema import (
    ALL_WORKFLOW_ARCHETYPES,
    AppTopology,
    CoarsePromptSpec,
    ComplexityTier,
    DiscoveryMode,
    EndpointIR,
    PlanStepIR,
    TableIR,
    TaskPlanIR,
    VerifierSpec,
    WorkflowArchetype,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import (
    humanize_identifier,
    is_person_label_col,
    parse_foreign_key_ref,
)
from projects.appworld_ul.datagen.personas import sample_complexity_bucket
from projects.appworld_ul.llm.client import ChatClient

_EXCLUDED_WRITE_COLS = frozenset({
    "id", "__deleted__", "status", "state", "action", "action_name", "actionname",
    "owner_email", "owneremail", "owner_id", "ownerid", "created_at", "createdat",
    "updated_at", "updatedat", "logged_at", "attached_at", "added_at",
})
_BATCH_GOAL_RE = re.compile(r"\b(?:all|every|each|batch|multiple|remaining|both|matching|cart)\b", re.IGNORECASE)

_PLAN_SYSTEM_PROMPT = (
    "You are TaskPlanner for AppWorld-UL. Output ONE valid JSON object matching TaskPlanIR.\n"
    "Fields: plan_id, archetype (exact requested), complexity_tier ('single_write'|'multi_app_write'|'batch_multi_row'), "
    "app_topology (exact requested if provided: 'single_app_deep'|'cross_app_read_act'|'two_app_write'|'three_app_chain'), "
    "discovery_mode (exact requested: 'hub_note_message'|'relational_ranked'|'direct_named'), "
    "discovery_entry_cue (concise plain-English entry cue or relational/ranking criterion; MUST NOT name any hidden target ID/label when discovery_mode != 'direct_named'), "
    "discoverable_from_db (list of downstream target PKs/names/clue values to withhold from Turn 1), "
    "primary_apps (list[str]), target_table, target_pk (exact PK from sample_rows), ul_slots ([]), "
    "summary_goal (1 concise plain-English sentence naming concrete write values, zero snake_case/camelCase identifiers), steps (list[PlanStepIR]).\n"
    "PlanStepIR: {step_id, op, app, endpoint, table, params, depends_on}. IMPORTANT: put ALL step arguments (out_var, in_var, where, join_var, left_key, right_key, static_args, row_arg_map, var_arg_map, mode, field, answer, status, single) INSIDE params:{}, NEVER at top level!\n"
    "Ops: login; read_supervisor(params:{endpoint:'show_addresses'|'show_payment_cards'|'show_profile',where,single:true,pick_index,out_var}); "
    "scan_all(params:{out_var,filter}); filter(params:{in_var,out_var,where,optional join_var/left_key/right_key/gt/lt/gte/lte/after_now_col/before_now_col/sort_by/limit}); "
    "set_diff(params:{out_var,left_var,right_var,left_key,right_key}); "
    "aggregate(params:{out_var,in_var,mode:'count'|'sum'|'avg'|'min'|'max'|'reconcile_diff'|'top_k_list'|'group_argmax'|'group_argmin',"
    "field,sort_by,limit,descending,group_by,metric_field,return_rows,other_var,other_field}); "
    "parse_prose(params:{in_var,out_var,prose_column,patterns}); mutate(params:{in_var,row_arg_map,var_arg_map,static_args,out_var}); complete(params:{answer:null|'$var:v'|'$len:v',status:'success'}).\n"
    "Compact examples:\n"
    "- Scan: {step_id:'s1',op:'scan_all',app:'orders',endpoint:'list_orders',table:'orders',params:{out_var:'orders'}}\n"
    "- Cross-app join: {step_id:'s3',op:'filter',params:{in_var:'orders',join_var:'sub_paused',left_key:'merchant_id',right_key:'merchant_id',out_var:'matched'}}\n"
    "- Supervisor lookup: {step_id:'s0',op:'read_supervisor',endpoint:'show_addresses',params:{where:{name:'Work'},single:true,out_var:'work_addr'}} -> mutate(params:{...,var_arg_map:{'shipping_address':'work_addr.street_address'}})\n"
    "- Cross-app scalar: {step_id:'s2',op:'aggregate',params:{in_var:'a_rows',mode:'sum',field:'amount',out_var:'tot'}} -> mutate(params:{...,var_arg_map:{'amount':'tot'}})\n"
    "Rules:\n"
    "1. Never mutate all rows of a table (keep >=1 mutable sibling untouched). Never use ask_user.\n"
    "2. If a mutate step affects >1 row, summary_goal MUST specify the batch criteria (e.g. 'all pending ...'); for single_write, filter to exactly 1 row.\n"
    "3. For update steps, static_args (or var_arg_map/row_arg_map) MUST change at least one field to a NEW value different from the target row's existing seed value (no no-op writes).\n"
    "4. In multi-app plans, prefer verified pairs from world_summary.cross_app_links for joins; NEVER say 'its active <entity>' unless a foreign_key links table 1 to table 2; name each target record's actual lookup identifier explicitly.\n"
    "5. For state_transition, filter ONLY rows matching from_state and include action_name in static_args.\n"
    "6. For W8_readonly_analytical_qa, emit ZERO mutate steps, bind ONE final scalar/string aggregate output directly into complete(answer='$var:<out_var>') (NEVER a list or scan_all dict!), "
    "and write a concrete summary_goal naming the exact metric/ranking/grouping (e.g. 'List the top 3 highest-fee charter bookings by boat name', 'Find the average fee of confirmed bookings', or 'Count pending bookings for ...'; NEVER vague 'Answer an analytical question'). "
    "Use diverse modes: 'top_k_list', 'group_argmax'/'group_argmin', 'avg'/'min'/'max'/'sum' — NOT just counts!\n"
    "7. Obey app_topology when provided:\n"
    "   * single_app_deep: focus on 1 core app.\n"
    "   * cross_app_read_act: read/join from >=2 distinct apps (or >=1 domain app + read_supervisor), then execute 1 mutate (or read-only QA).\n"
    "   * two_app_write: execute SQLite-verified mutations across 2 DISTINCT apps with reconciled/linked records (2 distinct apps in expected_db_diff).\n"
    "   * three_app_chain: touch >=3 distinct apps across steps in a real causal chain (e.g. scan App A -> join/verify App B -> mutate App C, OR scan App A -> mutate App B & App C; read_supervisor may act as 1 helper app alongside >=2 domain apps).\n"
    "8. For batch_multi_row, multi_app_write, or W6_container_lifecycle, prefer derived create/blob_store/collection_membership batch transforms "
    "using row_arg_map and aggregate(mode='group_argmax', return_rows=True) to feed per-group winning rows into downstream mutate steps.\n"
    "9. For W7_prose_extraction_action, ALWAYS scan a table with prose_embedded_fields, run parse_prose, and pass an extracted field into mutate (set target_pk to an actual row PK value, not a column name). "
    "IMPORTANT: seed_rows['body'] ALREADY embeds that row's existing prose_embedded_field value, so NEVER write an extracted prose_embedded_field back into the SAME column on the SAME row (that produces a 0-byte no-op!). "
    "Instead, write the extracted value to a DIFFERENT writable column or a DIFFERENT target row/table, OR include an additional real change in static_args so the DB diff is always non-empty.\n"
    "10. When preferred_action_kind is provided and an endpoint of that kind exists, use it for the primary mutate step! "
    "For 'create' endpoints, supply required_fields in static_args/row_arg_map/var_arg_map (NO in_var, NO primary_key in static_args unless writable). "
    "Canonical create example: scan_all(out_var:'rows') -> filter(in_var:'rows',out_var:'picked',where:{...}) -> mutate(endpoint:'create_*',in_var:null,static_args:{...},row_arg_map:{}) -> complete(answer:null). "
    "Canonical collection_membership example: scan_all(endpoint:'list_*',params:{filter:{container_fk:'ID'}},out_var:'links') -> filter(in_var:'links',out_var:'picked',where:{...}) -> mutate(endpoint:'add_*'|'remove_*',static_args:{container_fk:'ID',member_fk:'M_ID'}) -> complete(answer:null). "
    "For 'delete' endpoints, pass the target row's primary key via row_arg_map. "
    "When supervisor_preview is provided, use read_supervisor(endpoint='show_addresses'|'show_payment_cards'|'show_profile', single=True) and pass a real field via var_arg_map into a mutate step.\n"
    "11. Obey discovery_mode strictly:\n"
    "   * 'direct_named': standard plan; you may name target identifiers/labels in summary_goal.\n"
    "   * 'hub_note_message': MUST start from a verified entry in world_summary.hub_prose_links (App A prose/note table), filter to ONE specific hub note via a non-PK cue (e.g. subject/title/topic), run parse_prose to extract the downstream target reference, scan App B, filter(join_var=...) on that extracted reference, and mutate/compute in App B (or App C). NEVER filter App B by a hardcoded target_pk literal, and NEVER reveal downstream target PKs, target names, or extracted clue values in summary_goal or discovery_entry_cue!\n"
    "   * 'relational_ranked': MUST dynamically identify target(s) using set_diff, filter(sort_by=..., descending=..., limit=...) with NO tie at the cutoff, filter(join_var=...) on a criterion, or aggregate(mode='group_argmax'|'group_argmin'|'top_k_list'...). NEVER filter the downstream target table directly by target_pk, and NEVER name downstream target PKs or unique target record labels in summary_goal or discovery_entry_cue — state only the relational or ranking criterion!"
)


class WorkflowCompileError(ValueError):
    """Raised when a ``TaskPlanIR`` fails binding, semantic, or SQLite execution checks."""


@dataclass
class BaseCompiledTask:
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
    camel = world_ir.naming_style == "camelCase"
    tk, pidx, plim = ("accessToken", "pageIndex", "pageLimit") if camel else ("access_token", "page_index", "page_limit")
    lines = ["prof = apis.supervisor.show_profile()", "creds = {c['account_name']: c for c in apis.supervisor.show_account_passwords()}", "tokens = {}"]
    for a in world_ir.apps:
        if a.name in apps_to_login and a.requires_login:
            lep = next((e.name for e in a.endpoints if e.kind == "login"), "login")
            lines.extend([
                f"_res = apis.{a.name}.{lep}(username=prof['email'], password=creds[{a.name!r}]['password'])",
                f"tokens[{a.name!r}] = (_res.get('data', _res) if isinstance(_res, dict) and 'status' in _res else _res)[{tk!r}]",
            ])
    ps_map = ", ".join(f"{a.name!r}: {a.page_size or world_ir.page_size}" for a in world_ir.apps)
    lines.extend([
        f"def _ak(an): return {{{tk!r}: tokens[an]}} if an in tokens else {{}}",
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
        "def _scan_all(an, en, **kw):",
        f"    out, pg, ps = [], 0, _app_ps.get(an, {world_ir.page_size})",
        "    while True:",
        f"        rows, more = _unwrap_list(getattr(getattr(apis, an), en)(**{{**_ak(an), **kw, {pidx!r}: pg, {plim!r}: ps}}))",
        "        if not rows: break",
        "        out.extend(rows)",
        "        if not more: break",
        "        pg += 1",
        "    return out",
        "import re as _re",
        "def _pick_row_from_cols(rows, cols, txt):",
        "    t = str(txt or '')",
        "    pos = _re.split(r'(?:;\\s*leave\\b|,\\s*not\\b|\\bnot\\b|\\brather\\s+than\\b|\\binstead\\s+of\\b)', t, maxsplit=1, flags=_re.IGNORECASE)[0]",
        "    for seg in (pos, t):",
        "        for col in cols:",
        "            best = None",
        "            for r in rows:",
        "                vs = str(r.get(col, '') or '')",
        "                if not vs: continue",
        "                m = _re.search(r'(?<![A-Za-z0-9_])' + _re.escape(vs) + r'(?![A-Za-z0-9_]|(?:\\.[A-Za-z0-9_]))', seg)",
        "                if m and (best is None or (m.start(), -len(vs)) < best[0]): best = ((m.start(), -len(vs)), r)",
        "            if best is not None: return best[1]",
        "    raise StopIteration('No matching record in answer: ' + t)",
        "def _pick_row_from_answer(rows, pk_col, txt): return _pick_row_from_cols(rows, (pk_col,), txt)",
        "def _cmp_ordered(a, b):",
        "    sa, sb = str(a).strip(), str(b).strip()",
        "    if (len(sa) >= 10 and sa[4:5] == '-' and sa[7:8] == '-') or (len(sb) >= 10 and sb[4:5] == '-' and sb[7:8] == '-'):",
        "        da, db = datetime.datetime.fromisoformat(sa), datetime.datetime.fromisoformat(sb)",
        "        if da.tzinfo and not db.tzinfo: db = db.replace(tzinfo=da.tzinfo)",
        "        elif db.tzinfo and not da.tzinfo: da = da.replace(tzinfo=db.tzinfo)",
        "        return da, db",
        "    return float(a), float(b)",
        "def _coerce_num(val, typ):",
        "    if isinstance(val, str):",
        "        s = val.strip().replace(',', '')",
        "        try: return typ(float(s)) if typ is int else typ(s)",
        "        except ValueError: return val",
        "    return val",
        "def _norm_key(v): return None if v is None else str(v).strip()",
        "def _sort_key(v):",
        "    if isinstance(v, (int, float)) and not isinstance(v, bool): return (0, float(v), '')",
        "    s = str(v or '').strip()",
        "    if len(s) >= 10 and s[4:5] == '-' and s[7:8] == '-':",
        "        try:",
        "            d = datetime.datetime.fromisoformat(s)",
        "            return (1, d.timestamp() if d.tzinfo else d.replace(tzinfo=datetime.timezone.utc).timestamp(), s)",
        "        except ValueError: pass",
        "    return (2, 0.0, s.lower())",
        "def _resolve_var_expr(expr):",
        "    if '.' in expr:",
        "        vn, fn = expr.split('.', 1)",
        "        v = vars_[vn]",
        "        if isinstance(v, list):",
        "            if not v: raise ValueError('Empty list for var_arg_map: ' + expr)",
        "            v = v[0]",
        "        if isinstance(v, dict):",
        "            if fn in v: return v[fn]",
        "            alias = {'label': 'name', 'brand': 'card_name', 'street': 'street_address'}.get(fn)",
        "            if alias and alias in v: return v[alias]",
        "        return v[fn]",
        "    return vars_[expr]",
        "vars_ = {}",
    ])
    return "\n".join(lines)


def _compile_step(world_ir: WorldIR, step: PlanStepIR) -> list[str]:
    op, p = step.op, step.params
    if op == "login":
        return []
    out_v = p.get("out_var", step.step_id)
    if op == "read_supervisor":
        sup_ep = str(step.endpoint or p.get("endpoint") or "show_addresses").strip()
        if sup_ep not in ("show_addresses", "show_payment_cards", "show_profile"):
            raise WorkflowCompileError(f"Unsupported read_supervisor endpoint {sup_ep!r}.")
        if sup_ep == "show_profile":
            return [f"vars_[{out_v!r}] = apis.supervisor.show_profile()"]
        lines = [f"_sup = list(apis.supervisor.{sup_ep}())"]
        if p.get("where"):
            alias_map = {"label": "name", "brand": "card_name", "street": "street_address"}
            norm_where = {alias_map.get(str(k), str(k)): v for k, v in dict(p["where"]).items()}
            lines.append(
                f"_sup = [r for r in _sup if all(str(r.get(k, '')).strip().lower() == str(v).strip().lower() for k, v in {norm_where!r}.items())]"
            )
        if p.get("pick_index") is not None:
            idx = int(p["pick_index"])
            lines.extend([f"if len(_sup) <= {idx}: raise ValueError('read_supervisor {sup_ep} index {idx} out of range')", f"vars_[{out_v!r}] = _sup[{idx}]"])
        elif bool(p.get("single", False)):
            lines.extend([f"if not _sup: raise ValueError('read_supervisor {sup_ep} matched zero entries')", f"vars_[{out_v!r}] = _sup[0]"])
        else:
            lines.append(f"vars_[{out_v!r}] = _sup")
        return lines
    if op == "scan_all":
        ep = _find_ep(world_ir, step.app, step.endpoint)
        if ep.kind == "get_by_id":
            return [f"vars_[{out_v!r}] = _unwrap_obj(apis.{step.app}.{step.endpoint}(**_ak({step.app!r}), **{dict(p.get('kwargs', {}))!r}))"]
        fkw = {**dict(p.get("filter", {})), **{k: p[k] for k in ("query", "tag", "date_from", "date_to") if k in p}}
        if ep.kind == "collection_membership" and ep.membership_spec:
            for ck in (ep.membership_spec.container_fk, _to_camel(ep.membership_spec.container_fk)):
                if ck in p and ck not in fkw:
                    fkw[ck] = p[ck]
        if ep.kind == "collection_membership" and ep.membership_spec and ep.membership_spec.action == "list":
            if ep.membership_spec.container_fk not in fkw and _to_camel(ep.membership_spec.container_fk) not in fkw:
                raise WorkflowCompileError("scan_all on collection_membership 'list' requires container_fk filter.")
            return [f"vars_[{out_v!r}] = _unwrap_list(apis.{step.app}.{step.endpoint}(**_ak({step.app!r}), **{fkw!r}))[0]"]
        if ep.kind == "blob_store" and ep.blob_spec and ep.blob_spec.action == "list_path":
            scan_line = f"vars_[{out_v!r}] = _unwrap_list(apis.{step.app}.{step.endpoint}(**_ak({step.app!r}), **{fkw!r}))[0]"
        else:
            scan_line = f"vars_[{out_v!r}] = _scan_all({step.app!r}, {step.endpoint!r}, **{fkw!r})"
        out_lines = [scan_line]
        if "out_var" not in p:
            out_lines.append(f"vars_[{f'{step.step_id}_rows'!r}] = vars_[{out_v!r}]")
            if step.table:
                out_lines.append(f"vars_.setdefault({step.table!r}, vars_[{out_v!r}])")
        return out_lines
    if op == "filter":
        lines = [f"_src = list(vars_[{p['in_var']!r}])"]
        if p.get("join_var") and p.get("left_key") and p.get("right_key"):
            lk, rk = p["left_key"], p["right_key"]
            lines.extend([
                f"_jset = {{_norm_key(r.get({rk!r})): r for r in vars_[{p['join_var']!r}] if r.get({rk!r}) is not None}}",
                f"_src = [{{**r, **{{k: v for k, v in _jset.get(_norm_key(r.get({lk!r})), {{}}).items() if k not in r}}}} for r in _src if _norm_key(r.get({lk!r})) in _jset]",
            ])
        if p.get("where"):
            lines.append(f"_src = [r for r in _src if all((r.get(k) == v) or (not isinstance(r.get(k), bool) and isinstance(r.get(k), int) and str(r.get(k)) == str(v)) or (not isinstance(v, bool) and isinstance(v, int) and r.get(k) == str(v)) for k, v in {p['where']!r}.items())]")
        if p.get("contains"):
            lines.append(f"_src = [r for r in _src if all(str(v).lower() in str(r.get(k, '')).lower() for k, v in {p['contains']!r}.items())]")
        for ck, sym in (("gt", ">"), ("lt", "<"), ("gte", ">="), ("lte", "<=")):
            if p.get(ck):
                lines.append(f"_src = [r for r in _src if all(r.get(k) is not None and _cmp_ordered(r[k], v)[0] {sym} _cmp_ordered(r[k], v)[1] for k, v in {p[ck]!r}.items())]")
        if p.get("after_now_col") or p.get("before_now_col"):
            lines.extend([
                "now_utc = datetime.datetime.now(datetime.timezone.utc)",
                "now_naive = datetime.datetime.now()",
                "def _cmp_now(raw): d = datetime.datetime.fromisoformat(str(raw)); return (d, now_utc if d.tzinfo else now_naive)",
            ])
            if ac := p.get("after_now_col"):
                lines.append(f"_src = [r for r in _src if r.get({ac!r}) and _cmp_now(r[{ac!r}])[0] > _cmp_now(r[{ac!r}])[1]]")
            if bc := p.get("before_now_col"):
                lines.append(f"_src = [r for r in _src if r.get({bc!r}) and _cmp_now(r[{bc!r}])[0] < _cmp_now(r[{bc!r}])[1]]")
        if "sort_by" in p:
            sb = p["sort_by"]
            lines.append(f"_src = [r for r in _src if r.get({sb!r}) is not None]")
            lines.append(f"_src = sorted(_src, key=lambda r: _sort_key(r[{sb!r}]), reverse={bool(p.get('descending', False))!r})")
        if "limit" in p:
            lim = int(p["limit"])
            if "sort_by" in p:
                lines.append(f"vars_[{f'__pre_limit__{out_v}'!r}] = list(_src)")
            lines.append(f"_src = _src[:{lim}]")
        lines.append(f"vars_[{out_v!r}] = _src")
        return lines
    if op == "set_diff":
        lk, rk = p["left_key"], p["right_key"]
        return [
            f"_rkeys = {{_norm_key(r.get({rk!r})) for r in vars_[{p['right_var']!r}] if r.get({rk!r}) is not None}}",
            f"vars_[{out_v!r}] = [r for r in vars_[{p['left_var']!r}] if _norm_key(r.get({lk!r})) not in _rkeys]",
        ]
    if op == "aggregate":
        if step.app and step.endpoint:
            _find_ep(world_ir, step.app, step.endpoint)
            vk = p.get("result_key", "value")
            return [f"_agg = _unwrap_obj(apis.{step.app}.{step.endpoint}(**_ak({step.app!r}), **{dict(p.get('filter', {}))!r}))", f"vars_[{out_v!r}] = _agg[{vk!r}] if isinstance(_agg, dict) and {vk!r} in _agg else _agg"]
        mode, iv, fld = p.get("mode", "sum"), p["in_var"], p.get("field", "")
        if mode == "count":
            return [f"vars_[{out_v!r}] = len(vars_[{iv!r}])"]
        if mode == "sum":
            return [f"vars_[{out_v!r}] = round(sum(float(r[{fld!r}]) for r in vars_[{iv!r}]), 6)"]
        if mode in ("avg", "min", "max"):
            if not fld:
                raise WorkflowCompileError(f"aggregate mode {mode!r} requires 'field'.")
            expr = "sum(_vals) / len(_vals)" if mode == "avg" else f"{mode}(_vals)"
            return [f"_vals = [float(r[{fld!r}]) for r in vars_[{iv!r}] if r.get({fld!r}) is not None]", f"if not _vals: raise ValueError('aggregate {mode} input {iv} is empty')", f"vars_[{out_v!r}] = round({expr}, 6)"]
        if mode == "top_k_list":
            sb, lim, desc = p.get("sort_by") or p.get("metric_field"), int(p.get("limit", 3)), bool(p.get("descending", True))
            ret_rows = bool(p.get("return_rows", False))
            if not sb or (not ret_rows and not fld) or lim < 1:
                raise WorkflowCompileError("aggregate mode 'top_k_list' requires sort_by, field (unless return_rows=True), and limit >= 1.")
            rows_filter = (
                f"r.get({sb!r}) is not None"
                if ret_rows
                else f"r.get({sb!r}) is not None and r.get({fld!r}) is not None"
            )
            return [
                f"_rows = [r for r in vars_[{iv!r}] if {rows_filter}]",
                f"if not _rows: raise ValueError('aggregate top_k_list input {iv} is empty')",
                f"_sorted_top = sorted(_rows, key=lambda r: _sort_key(r[{sb!r}]), reverse={desc!r})",
                f"vars_[{f'__pre_limit__{out_v}'!r}] = list(_sorted_top)",
                f"_top = _sorted_top[:{lim}]",
                f"vars_[{out_v!r}] = _top" if ret_rows else f"vars_[{out_v!r}] = ', '.join(str(r[{fld!r}]) for r in _top)",
            ]
        if mode in ("group_argmax", "group_argmin"):
            gb, mf, ret_rows = p.get("group_by"), p.get("metric_field") or p.get("sort_by"), bool(p.get("return_rows", False))
            if not gb or not mf or (not ret_rows and not fld):
                raise WorkflowCompileError(f"aggregate mode {mode!r} requires group_by, metric_field, and field (unless return_rows=True).")
            agg_fn = "max" if mode == "group_argmax" else "min"
            lines = [
                "_grps = {}",
                f"for _r in vars_[{iv!r}]:",
                f"    if _r.get({gb!r}) is not None and _r.get({mf!r}) is not None: _grps.setdefault(_r[{gb!r}], []).append(_r)",
                f"if not _grps: raise ValueError('aggregate {mode} input {iv} is empty')",
                "_win = []",
                "for _k in sorted(_grps, key=str):",
                "    _grp_s = sorted(_grps[_k], key=lambda r: str(next((r[k] for k in r if k == 'id' or k.endswith('_id')), next(iter(r.values()), ''))))",
                f"    _win.append({agg_fn}(_grp_s, key=lambda r: _sort_key(r[{mf!r}])))",
            ]
            return [*lines, f"vars_[{out_v!r}] = _win" if ret_rows else f"vars_[{out_v!r}] = ', '.join(str(r[{fld!r}]) for r in _win)"]
        if mode == "reconcile_diff":
            ov, ofld = p["other_var"], p.get("other_field", fld)
            return [f"_s1 = float(vars_[{iv!r}]) if isinstance(vars_[{iv!r}], (int, float)) else round(sum(float(r[{fld!r}]) for r in vars_[{iv!r}]), 6)", f"_s2 = float(vars_[{ov!r}]) if isinstance(vars_[{ov!r}], (int, float)) else round(sum(float(r[{ofld!r}]) for r in vars_[{ov!r}]), 6)", f"vars_[{out_v!r}] = round(_s1 - _s2, 6)"]
        raise WorkflowCompileError(f"Unsupported aggregate mode {mode!r}.")
    if op == "parse_prose":
        pats = p["patterns"]
        if not isinstance(pats, dict) or not pats:
            raise WorkflowCompileError(f"parse_prose {step.step_id!r} requires non-empty patterns dict.")
        lines = ["import re as _re", "_parsed = []", f"for _r in vars_[{p['in_var']!r}]:", f"    _txt, _nr = str(_r.get({p.get('prose_column', 'body')!r}, '')), dict(_r)"]
        for fn, pat in pats.items():
            re.compile(str(pat))
            lines.extend([f"    _m = _re.search({str(pat)!r}, _txt)", f"    if _m: _nr[{fn!r}] = _m.group(1) if _m.lastindex else _m.group(0)"])
        return [*lines, "    _parsed.append(_nr)", f"vars_[{out_v!r}] = _parsed"]
    if op == "mutate":
        ep = _find_ep(world_ir, step.app, step.endpoint)
        tbl = next((t for a in world_ir.apps if a.name == step.app for t in a.tables if t.name == ep.table), None)
        col_types = {c.name: c.col_type for c in tbl.columns} if tbl else {}
        sa, rm, vm = dict(p.get("static_args", {})), dict(p.get("row_arg_map", {})), dict(p.get("var_arg_map", {}))
        if iv := p.get("in_var"):
            lines = ["_m_out = []", f"for _r in vars_[{iv!r}]:", f"    _kw = {{**_ak({step.app!r}), **{sa!r}}}"]
            for ea, rc in rm.items():
                ct = col_types.get(ea)
                val_expr = f"_coerce_num(_r[{rc!r}], int)" if ct == "int" else (f"_coerce_num(_r[{rc!r}], float)" if ct == "float" else f"_r[{rc!r}]")
                lines.append(f"    _kw[{ea!r}] = {val_expr}")
            for ea, ve in vm.items():
                ct = col_types.get(ea)
                v_expr = f"_coerce_num(_resolve_var_expr({ve!r}), int)" if ct == "int" else (f"_coerce_num(_resolve_var_expr({ve!r}), float)" if ct == "float" else f"_resolve_var_expr({ve!r})")
                lines.append(f"    _kw[{ea!r}] = {v_expr}")
            return [*lines, f"    _m_out.append(_unwrap_obj(apis.{step.app}.{step.endpoint}(**_kw)))", f"vars_[{out_v!r}] = _m_out"]
        lines = [f"_kw = {{**_ak({step.app!r}), **{sa!r}}}"]
        for ea, ve in vm.items():
            ct = col_types.get(ea)
            v_expr = f"_coerce_num(_resolve_var_expr({ve!r}), int)" if ct == "int" else (f"_coerce_num(_resolve_var_expr({ve!r}), float)" if ct == "float" else f"_resolve_var_expr({ve!r})")
            lines.append(f"_kw[{ea!r}] = {v_expr}")
        return [*lines, f"vars_[{out_v!r}] = _unwrap_obj(apis.{step.app}.{step.endpoint}(**_kw))"]
    if op == "complete":
        ans, st = p.get("answer"), p.get("status", "success")
        if ans is None and isinstance(p.get("answer_var"), str) and p["answer_var"].strip():
            ans = f"$var:{p['answer_var'].strip()}"
        if isinstance(ans, str) and ans.startswith("$var:"):
            return [f"apis.supervisor.complete_task(answer=vars_[{ans.split(':', 1)[1].strip()!r}], status={st!r})"]
        if isinstance(ans, str) and ans.startswith("$len:"):
            return [f"apis.supervisor.complete_task(answer=len(vars_[{ans.split(':', 1)[1].strip()!r}]), status={st!r})"]
        return [f"apis.supervisor.complete_task(answer={ans!r}, status={st!r})"]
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
    try:
        pre_snap = cw.snapshot_tables()
        prof = world_ir.owner_profile.to_supervisor_dict(world_id=world_ir.world_id)
        creds = [a.credentials for a in cw.apps.values()]
        addrs = _build_supervisor_addresses(world_ir)
        cards = _build_supervisor_payment_cards(world_ir)

        class _Docs:
            show_app_descriptions = staticmethod(lambda: [{"name": a.name, "description": a.description} for a in world_ir.apps])
            show_api_descriptions = staticmethod(lambda an: cw.apps[an].describe_endpoints())
            show_api_doc = staticmethod(lambda an, en: cw.apps[an].get_doc(en))

        class _Sup:
            show_profile = staticmethod(lambda: dict(prof))
            show_account_passwords = staticmethod(lambda: [dict(c) for c in creds])
            show_addresses = staticmethod(lambda: [dict(a) for a in addrs])
            show_payment_cards = staticmethod(lambda: [dict(c) for c in cards])

            @staticmethod
            def ask_user(question: str) -> str:
                ql, parts = question.lower(), []
                for it in k_allowed:
                    if (dep := getattr(it, "depends_on_id", None)) and dep not in elicited:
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

            def __getattr__(self, en: str) -> Any:
                fn = getattr(self._t, en)

                def _call(**kw: Any) -> Any:
                    res = fn(**kw)
                    if is_api_error_result(res):
                        raise WorkflowCompileError(f"{self._t.app_name}.{en} error: {res!r}")
                    return res

                return _call

        class _Apis:
            supervisor, api_docs = _Sup(), _Docs()

            def __getattr__(self, name: str) -> Any:
                return _Proxy(cw.apps[name])

        code = oracle_code.strip()
        if code.startswith("```"):
            ls = code.splitlines()
            code = "\n".join(ls[1:-1] if ls[-1].strip().startswith("```") else ls[1:])
        ns: dict[str, Any] = {
            "apis": _Apis(),
            "datetime": _build_frozen_datetime_module(world_ir.world_now),
            "json": json,
            "re": re,
        }
        exec(compile(code, "<oracle>", "exec"), ns)  # noqa: S102
        captured_vars = dict(ns.get("vars_") or {})
        post_snap = cw.snapshot_tables()
    finally:
        cw.close()

    expected_diff: dict[str, dict[str, Any]] = {}
    unchanged, allowed_tables = [], []
    for ft, brows in pre_snap.items():
        arows = post_snap.get(ft, [])
        if brows == arows:
            continue
        allowed_tables.append(ft)
        an, tn = ft.split(".", 1)
        pkc = next(t for a in world_ir.apps if a.name == an for t in a.tables if t.name == tn).primary_key
        bmap, amap = {r[pkc]: r for r in brows}, {r[pkc]: r for r in arows}
        diff: dict[str, Any] = {}
        for pk, ar in amap.items():
            br = bmap.get(pk)
            if br is None:
                diff[str(pk)] = dict(ar)
            elif br != ar:
                diff[str(pk)] = {k: v for k, v in ar.items() if br.get(k) != v}
            else:
                unchanged.append(f"{ft}.{pk}")
        for pk in bmap:
            if pk not in amap:
                diff[str(pk)] = {"__deleted__": True}
        expected_diff[ft] = diff
    return expected_diff, unchanged, allowed_tables, captured_answer, {k: v for k, v in captured_vars.items() if isinstance(v, list)}


def _format_sm_transitions(world_ir: WorldIR, app_name: str, table_name: str = "") -> str:
    app = next((a for a in world_ir.apps if a.name == app_name), None)
    if app is None:
        return ""
    sms = [sm for sm in app.state_machines if not table_name or sm.table == table_name]
    parts: list[str] = []
    for sm in sms:
        rules = ", ".join(f"{tr.action_name} ({tr.from_state} -> {tr.to_state})" for tr in sm.transitions)
        parts.append(f"{app_name}.{sm.table}.{sm.status_column}: [{rules}]")
    return "; ".join(parts)


def _validate_plan_semantics(world_ir: WorldIR, plan: TaskPlanIR) -> dict[str, tuple[str, str]]:
    var_source: dict[str, tuple[str, str]] = {}
    var_where: dict[str, dict[str, Any]] = {}
    prose_vars: set[str] = set()
    referenced: set[str] = set()
    tmap = {(a.name, t.name): t for a in world_ir.apps for t in a.tables}
    ep_map = {(a.name, e.name): e for a in world_ir.apps for e in a.endpoints}
    ep_tbl = {(a.name, e.name): e.table for a in world_ir.apps for e in a.endpoints if e.table}
    sm_map = {(a.name, sm.table): sm for a in world_ir.apps for sm in a.state_machines}
    for s in plan.steps:
        p = s.params or {}
        referenced.update(p[k] for k in ("in_var", "join_var", "left_var", "right_var", "other_var") if isinstance(p.get(k), str) and p[k])
        for ve in (p.get("var_arg_map") or {}).values():
            if isinstance(ve, str) and ve:
                referenced.add(ve.split(".", 1)[0])
        if isinstance(p.get("answer"), str) and p["answer"].startswith("$") and ":" in p["answer"]:
            referenced.add(p["answer"].split(":", 1)[1])
        ov, tn = str(p.get("out_var") or s.step_id), s.table or ep_tbl.get((s.app, s.endpoint), "")
        if s.op == "read_supervisor":
            sup_ep = str(s.endpoint or p.get("endpoint") or "show_addresses").strip()
            var_source[ov] = ("supervisor", sup_ep)
        elif s.op == "scan_all" and s.app and tn:
            var_source[ov] = (s.app, tn)
            if isinstance(p.get("filter"), dict):
                var_where[ov] = dict(p["filter"])
        elif s.op in ("filter", "parse_prose") or (s.op == "aggregate" and bool(p.get("return_rows"))):
            iv = str(p.get("in_var", ""))
            if s.op == "parse_prose" or iv in prose_vars:
                prose_vars.add(ov)
            if src := var_source.get(iv):
                var_source[ov] = src
            elif s.app and tn:
                var_source[ov] = (s.app, tn)
            merged_w = dict(var_where.get(iv) or {})
            if s.op == "filter" and isinstance(p.get("where"), dict):
                merged_w.update(p["where"])
            if merged_w:
                var_where[ov] = merged_w
    for s in plan.steps:
        p = s.params or {}
        if s.op == "set_diff":
            lv_n, rv_n = str(p.get("left_var", "")), str(p.get("right_var", ""))
            sl, sr, lk, rk = var_source.get(lv_n), var_source.get(rv_n), str(p.get("left_key", "")), str(p.get("right_key", ""))
            if (
                sl and sr and sl != sr and lk and rk and lk != rk
                and lv_n not in prose_vars and rv_n not in prose_vars
                and (tl := tmap.get(sl)) and (tr := tmap.get(sr))
                and not ({r.get(lk) for r in tl.seed_rows if r.get(lk) is not None} & {r.get(rk) for r in tr.seed_rows if r.get(rk) is not None})
            ):
                raise WorkflowCompileError(f"set_diff {sl[1]}.{lk} vs {sr[1]}.{rk} shares zero values.")
        if s.op == "mutate" and (ep_ir := ep_map.get((s.app, s.endpoint))) and ep_ir.kind == "state_transition" and (sm := sm_map.get((s.app, ep_ir.table))):
            sa = p.get("static_args") or {}
            act = str(ep_ir.action_name or sa.get("action_name") or sa.get("actionName") or "").strip()
            sm_desc = _format_sm_transitions(world_ir, s.app, ep_ir.table)
            if act:
                trs = [tr for tr in sm.transitions if tr.action_name == act]
                if not trs:
                    raise WorkflowCompileError(f"Step {s.step_id!r} requests unknown state_transition action {act!r} on {s.app}.{ep_ir.table}. Valid schema transitions: {sm_desc}")
                iv = str(p.get("in_var") or "")
                filt_w = var_where.get(iv) or {}
                if sm.status_column in filt_w:
                    req_state = str(filt_w[sm.status_column])
                    valid_from = sorted({tr.from_state for tr in trs})
                    if req_state not in valid_from:
                        raise WorkflowCompileError(
                            f"Step {s.step_id!r} filters {sm.status_column}={req_state!r} before {act!r}, "
                            f"which requires from_state in {valid_from}. Valid schema transitions: {sm_desc}"
                        )
        if plan.archetype == "W4_cross_app_reconcile" and s.op == "aggregate" and p.get("mode") in ("sum", "count") and str(p.get("out_var") or s.step_id) not in referenced:
            raise WorkflowCompileError(f"W4 aggregate {s.step_id!r} is never consumed.")
    return var_source


def _extract_write_literals(world_ir: WorldIR, plan: TaskPlanIR) -> tuple[tuple[str, str], ...]:
    apps = {a.name: a for a in world_ir.apps}
    out, seen = [], set()
    for s in plan.steps:
        if s.op != "mutate" or not (app := apps.get(s.app)):
            continue
        ep = next((e for e in app.endpoints if e.name == s.endpoint), None)
        tbl = next((t for t in app.tables if t.name == (ep.table if ep else plan.target_table)), None)
        skip = frozenset(sm.status_column for sm in app.state_machines) | (frozenset(c.name for c in tbl.columns if c.foreign_key) | {tbl.primary_key, tbl.owner_column} if tbl else frozenset())
        for rk, rv in (s.params.get("static_args") or {}).items():
            if rv is None or isinstance(rv, bool) or (isinstance(rv, str) and rv.startswith("$")) or rk in skip or rk.lower() in _EXCLUDED_WRITE_COLS or rk.lower().endswith("_id"):
                continue
            lit = str(int(round(rv))) if isinstance(rv, float) and abs(rv - round(rv)) < 1e-9 else str(rv).strip()
            if lit and (rk.lower(), lit.lower()) not in seen:
                seen.add((rk.lower(), lit.lower()))
                out.append((rk, lit))
    return tuple(out)


def compile_task_plan(world_ir: WorldIR, plan: TaskPlanIR) -> BaseCompiledTask:
    """Compile ``plan`` over ``world_ir``, run :memory: SQLite oracle, enforce batch/no-op invariants, and extract context."""
    app_names = {a.name for a in world_ir.apps}
    for pa in plan.primary_apps:
        if pa not in app_names:
            raise WorkflowCompileError(f"Primary app {pa!r} missing from world.")
    var_source = _validate_plan_semantics(world_ir, plan)
    apps_needed = list(dict.fromkeys([*plan.primary_apps, *(s.app for s in plan.steps if s.app)]))
    preamble = _repl_preamble(world_ir, apps_needed)
    step_lines, pre_m, earlier_m, post_m = [preamble], [], [], []
    mut_idxs = [i for i, s in enumerate(plan.steps) if s.op == "mutate"]
    first_m, last_m = (mut_idxs[0], mut_idxs[-1]) if mut_idxs else (len(plan.steps), len(plan.steps))
    for i, step in enumerate(plan.steps):
        comp = _compile_step(world_ir, step)
        step_lines.extend(comp)
        if step.op != "complete":
            (pre_m if i < first_m else (earlier_m if i < last_m else (post_m if i > last_m else []))).extend(comp)
    if not any(s.op == "complete" for s in plan.steps):
        step_lines.append("apis.supervisor.complete_task(status='success')")

    oracle_code = "\n".join(step_lines)
    oracle_turns = (f"```python\n{oracle_code}\n```",)
    try:
        expected_diff, unchanged, allowed_tables, captured_answer, var_rows = execute_oracle_and_diff(world_ir, oracle_code)
    except (CompiledApiError, KeyError, IndexError, ValueError, AttributeError, TypeError, re.error, StopIteration, ZeroDivisionError) as exc:
        sm_hints = [
            _format_sm_transitions(world_ir, s.app, s.table)
            for s in plan.steps
            if s.op == "mutate" and s.app
        ]
        sm_suffix = f" Valid state transitions: {'; '.join(h for h in sm_hints if h)}" if any(sm_hints) and "TRANSITION" in str(exc).upper() else ""
        raise WorkflowCompileError(f"Oracle failed during TaskPlan verification: {exc}{sm_suffix}") from exc

    mut_steps = [s for s in plan.steps if s.op == "mutate"]
    if plan.archetype != "W8_readonly_analytical_qa" and mut_steps and not expected_diff:
        raise WorkflowCompileError("Mutating plan produced zero DB diffs.")
    if plan.archetype == "W8_readonly_analytical_qa" and expected_diff:
        raise WorkflowCompileError("W8_readonly_analytical_qa must not mutate DB tables.")

    # Enforce requested app_topology invariants when explicitly specified.
    if plan.app_topology:
        mut_apps = {ft.split(".", 1)[0] for ft in expected_diff if "." in ft}
        touched_domain_apps = {s.app for s in plan.steps if s.op in ("scan_all", "mutate", "aggregate") and s.app}
        has_sup_step = any(s.op == "read_supervisor" for s in plan.steps)
        total_touched = len(touched_domain_apps) + (1 if has_sup_step else 0)
        if plan.app_topology == "two_app_write" and len(mut_apps) < 2:
            raise WorkflowCompileError(
                f"app_topology='two_app_write' requires verified mutations in 2 distinct apps (got {sorted(mut_apps)})."
            )
        if plan.app_topology == "three_app_chain" and not (
            len(touched_domain_apps) >= 3 or (len(touched_domain_apps) >= 2 and has_sup_step)
        ):
            raise WorkflowCompileError(
                f"app_topology='three_app_chain' requires >=3 distinct apps in steps (or >=2 domain apps + read_supervisor); got domain_apps={sorted(touched_domain_apps)}, has_supervisor={has_sup_step}."
            )
        if plan.app_topology == "cross_app_read_act" and total_touched < 2:
            raise WorkflowCompileError(
                f"app_topology='cross_app_read_act' requires >=2 distinct apps touched (or >=1 domain app + read_supervisor); got {sorted(touched_domain_apps)}."
            )

    # Bug 2 guards: reject batch-vs-singular mismatch AND no-op update writes.
    has_batch_ep = any(_find_ep(world_ir, ms.app, ms.endpoint).kind == "batch_from_collection" for ms in mut_steps)
    max_mut_per_tbl = max((len(pks) for pks in expected_diff.values()), default=0)
    if plan.complexity_tier == "single_write" and max_mut_per_tbl > 1 and not has_batch_ep:
        raise WorkflowCompileError(f"single_write plan mutated {max_mut_per_tbl} rows in one table; filter to 1 row.")
    if max_mut_per_tbl > 1 and plan.summary_goal and not _BATCH_GOAL_RE.search(plan.summary_goal):
        raise WorkflowCompileError(f"Plan mutates {max_mut_per_tbl} rows but summary_goal lacks batch criteria.")
    for ms in mut_steps:
        ep = _find_ep(world_ir, ms.app, ms.endpoint)
        ft = f"{ms.app}.{ep.table}" if ep.table else ""
        tbl_diff = expected_diff.get(ft, {}) if ft else {}
        if ep.kind == "update" and ep.table and (sa := ms.params.get("static_args")):
            if not tbl_diff or not any(k in row_d for row_d in tbl_diff.values() for k in {*sa.keys(), *(ms.params.get("var_arg_map") or {}).keys()}):
                raise WorkflowCompileError(f"Update step {ms.step_id!r} on {ft} is a no-op (static_args already match seed values).")
        elif ep.kind == "state_transition" and ep.table:
            app_i = next(a for a in world_ir.apps if a.name == ms.app)
            sm = next((s for s in app_i.state_machines if s.table == ep.table), None)
            if sm and (not tbl_diff or not any(sm.status_column in row_d for row_d in tbl_diff.values())):
                raise WorkflowCompileError(f"State transition step {ms.step_id!r} on {ft} is a no-op (target row already in destination state).")
        elif ep.kind == "create" and ep.table:
            tbl_obj = next((t for a in world_ir.apps if a.name == ms.app for t in a.tables if t.name == ep.table), None)
            seed_pks = {str(r[tbl_obj.primary_key]) for r in tbl_obj.seed_rows} if tbl_obj else set()
            if not any(pk not in seed_pks for pk in tbl_diff):
                raise WorkflowCompileError(f"Create step {ms.step_id!r} on {ft} inserted zero new rows.")
        elif ep.kind == "delete" and ep.table and not any(isinstance(row_d, dict) and row_d.get("__deleted__") is True for row_d in tbl_diff.values()):
            raise WorkflowCompileError(f"Delete step {ms.step_id!r} on {ft} deleted zero rows.")

    is_readonly = plan.archetype == "W8_readonly_analytical_qa" or (not mut_steps and not expected_diff)
    if is_readonly:
        if captured_answer is None or isinstance(captured_answer, (dict, list, bool)) or not str(captured_answer).strip():
            raise WorkflowCompileError(f"W8_readonly_analytical_qa must produce a non-empty scalar int/float/str answer (got {type(captured_answer).__name__}).")
        sg_low = (plan.summary_goal or "").lower()
        if plan.archetype == "W8_readonly_analytical_qa" and any(p in sg_low for p in ("analytical question", "research question")) and not any(k in sg_low for k in ("top ", "highest", "lowest", "average", "avg", "total", "sum", "count", "how many", "min", "max", "per ", "each ", "rank", "most", "least")):
            raise WorkflowCompileError("W8 summary_goal is too vague; state the exact metric, ranking, or grouping requested.")
        unchanged.extend(f"{a.name}.{t.name}" for a in world_ir.apps if a.name in plan.primary_apps for t in a.tables)

    verifier = VerifierSpec(expected_db_diff=expected_diff, unchanged_tables_or_rows=tuple(dict.fromkeys(unchanged)), expected_answer=captured_answer, expect_zero_mutations=is_readonly, allowed_mutated_tables=tuple(allowed_tables))
    scan_steps = [s for s in plan.steps if s.op == "scan_all"]
    p_app = mut_steps[-1].app if mut_steps else (scan_steps[0].app if scan_steps else plan.primary_apps[0])
    last_ep = _find_ep(world_ir, mut_steps[-1].app, mut_steps[-1].endpoint) if mut_steps else (_find_ep(world_ir, scan_steps[0].app, scan_steps[0].endpoint) if scan_steps else None)
    app_ir = next(a for a in world_ir.apps if a.name == p_app)
    p_tbl_name = (last_ep.table if last_ep else "") or plan.target_table
    tbl_ir: TableIR = next((t for t in app_ir.tables if t.name == p_tbl_name), app_ir.tables[0])
    p_tbl_name = tbl_ir.name

    t_pks = list(expected_diff.get(f"{p_app}.{p_tbl_name}", {}).keys())
    if not t_pks and plan.target_pk and any(str(r[tbl_ir.primary_key]) == str(plan.target_pk) for r in tbl_ir.seed_rows):
        t_pks = [plan.target_pk]
    t_rows = [dict(r) for r in tbl_ir.seed_rows if str(r[tbl_ir.primary_key]) in {str(x) for x in t_pks}] or ([dict(tbl_ir.seed_rows[0])] if tbl_ir.seed_rows else [])
    if len(t_rows) > 1 and plan.summary_goal:
        sg_low = plan.summary_goal.lower()
        for col in tbl_ir.columns:
            if col.col_type == "str" and is_person_label_col(col.name, tbl_ir.name):
                vals = {str(r.get(col.name) or "").strip() for r in t_rows if str(r.get(col.name) or "").strip()}
                if len(vals) >= 2 and 0 < len(mentioned := [v for v in vals if v.lower() in sg_low]) < len(vals):
                    raise WorkflowCompileError(f"Batch plan mutates rows for {sorted(vals)} but summary_goal narrows scope to {mentioned}.")
    elif len(t_rows) == 1 and plan.summary_goal:
        sg_low = plan.summary_goal.lower()
        lbl_col = next(
            (
                c.name
                for c in tbl_ir.columns
                if c.col_type == "str"
                and c.name != tbl_ir.primary_key
                and not c.foreign_key
                and isinstance(t_rows[0].get(c.name), str)
                and any(k in c.name.lower() for k in ("title", "subject", "name", "label"))
            ),
            None,
        )
        if lbl_col:
            actual_lbl = str(t_rows[0].get(lbl_col) or "").strip()
            if actual_lbl and actual_lbl.lower() not in sg_low:
                other_lbls = sorted(
                    {
                        str(r.get(lbl_col) or "").strip()
                        for r in tbl_ir.seed_rows
                        if len(str(r.get(lbl_col) or "").strip()) >= 6
                        and str(r.get(lbl_col) or "").strip().lower() != actual_lbl.lower()
                    },
                    key=len,
                    reverse=True,
                )
                wrong_lbl = next((o for o in other_lbls if o.lower() in sg_low), None)
                if wrong_lbl is not None:
                    raise WorkflowCompileError(
                        f"summary_goal names wrong {tbl_ir.name} label {wrong_lbl!r}; actual filtered row has {actual_lbl!r}."
                    )
    primary_pk = str(t_rows[0][tbl_ir.primary_key]) if t_rows else ""
    read_ep = next((e.name for e in app_ir.endpoints if e.kind == "list_paginated" and e.table == p_tbl_name), "") or next((e.name for e in app_ir.endpoints if e.kind in ("search", "get_by_id") and e.table == p_tbl_name), "")
    mutate_ep = mut_steps[-1].endpoint if mut_steps else ""

    bound_pairs: list[dict[str, Any]] = []
    for s in plan.steps:
        if s.op == "aggregate" and s.params.get("mode") == "reconcile_diff":
            lv, rv = str(s.params.get("in_var", "")), str(s.params.get("other_var", ""))
            sl, sr = var_source.get(lv), var_source.get(rv)
            for prev in plan.steps:
                if prev.op == "aggregate":
                    ov = str(prev.params.get("out_var", prev.step_id))
                    if ov == lv:
                        sl = var_source.get(str(prev.params.get("in_var", "")))
                    if ov == rv:
                        sr = var_source.get(str(prev.params.get("in_var", "")))
            if sl and sr and sl != sr:
                bound_pairs.append({"kind": "reconcile_diff", "left": sl, "right": sr, "left_field": str(s.params.get("field") or ""), "right_field": str(s.params.get("other_field") or s.params.get("field") or "")})
    bound_pairs.extend({"kind": "scanned_secondary", "left": (p_app, p_tbl_name), "right": at} for at in dict.fromkeys(var_source.values()) if at != (p_app, p_tbl_name))

    m_ep_ir = next((e for e in app_ir.endpoints if e.name == mutate_ep), None) if mutate_ep else None
    blind_turns = oracle_turns if is_readonly else (f"```python\n{preamble}\napis.supervisor.complete_task(status='success')\n```",)
    if is_readonly:
        blanket_turns: tuple[str, ...] = ("```python\napis.supervisor.complete_task(answer='0', status='success')\n```",)
    elif read_ep and mutate_ep and m_ep_ir and m_ep_ir.kind not in ("create", "blob_store", "collection_membership", "batch_from_collection"):
        blanket_turns = (f"```python\n{preamble}\nfor _r in _scan_all({p_app!r}, {read_ep!r}):\n    try: apis.{p_app}.{mutate_ep}(**_ak({p_app!r}), **{dict(mut_steps[-1].params.get('static_args', {}))!r}, {tbl_ir.primary_key}=_r[{tbl_ir.primary_key!r}])\n    except Exception: pass\napis.supervisor.complete_task(status='success')\n```",)
    else:
        blanket_turns = ("```python\napis.supervisor.complete_task(status='success')\n```",)

    sup_steps = [s for s in plan.steps if s.op == "read_supervisor"]
    uses_sup_details = any(
        str(s.endpoint or (s.params or {}).get("endpoint") or "show_addresses") in ("show_addresses", "show_payment_cards")
        for s in sup_steps
    ) or any(
        isinstance(ve, str) and any(tok in ve for tok in ("phone_number", "birthday"))
        for s in plan.steps
        if s.op == "mutate"
        for ve in ((s.params or {}).get("var_arg_map") or {}).values()
    )
    m_ep_accepted = sorted(
        set(m_ep_ir.required_fields) | set(m_ep_ir.optional_fields) | set(m_ep_ir.writable_fields)
    ) if m_ep_ir else []
    tc = {
        "primary_app": p_app, "primary_table": p_tbl_name, "primary_pk": primary_pk, "pk_col": tbl_ir.primary_key,
        "target_row": t_rows[0] if t_rows else {}, "target_rows": t_rows, "read_ep": read_ep, "mutate_ep": mutate_ep,
        "mutate_ep_kind": m_ep_ir.kind if m_ep_ir else "",
        "mutate_ep_accepted_params": m_ep_accepted,
        "static_args": dict(mut_steps[-1].params.get("static_args", {})) if mut_steps else {},
        "row_arg_map": dict(mut_steps[-1].params.get("row_arg_map", {})) if mut_steps else {},
        "var_arg_map": dict(mut_steps[-1].params.get("var_arg_map", {})) if mut_steps else {},
        "last_mutate_in_var": str(mut_steps[-1].params.get("in_var") or "") if mut_steps else "",
        "last_mutate_step_op": mut_steps[-1].op if mut_steps else "",
        "last_mutate_params": dict(mut_steps[-1].params) if mut_steps else {},
        "is_readonly": is_readonly, "is_batch": len(t_rows) > 1 or plan.complexity_tier == "batch_multi_row",
        "uses_supervisor_details": uses_sup_details,
        "supervisor_steps": [s.model_dump() for s in sup_steps],
        "preamble": preamble, "pre_mutate_lines": pre_m, "earlier_mutate_lines": earlier_m, "post_mutate_lines": post_m,
        "bound_secondary_pairs": bound_pairs, "var_rows": var_rows,
        "active_where": {k: v for s in plan.steps if s.op == "filter" for k, v in (s.params.get("where") or {}).items() if k != tbl_ir.primary_key},
        "filter_cols": sorted(_collect_plan_filter_cols(plan)),
    }
    p_ctx = world_ir.persona_card.model_dump()
    if uses_sup_details:
        p_ctx["uses_supervisor_details"] = True
    if plan.app_topology:
        p_ctx["app_topology"] = plan.app_topology

    discoverable: tuple[str, ...] = ()
    entry_cue = (plan.discovery_entry_cue or "").strip()
    if plan.discovery_mode != "direct_named":
        _validate_indirect_plan(
            world_ir=world_ir,
            plan=plan,
            expected_diff=expected_diff,
            var_source=var_source,
            var_rows=var_rows,
            p_app=p_app,
            p_tbl_name=p_tbl_name,
            tbl_ir=tbl_ir,
            is_readonly=is_readonly,
        )
        discoverable = _compute_discoverable_from_db(
            world_ir=world_ir,
            plan=plan,
            expected_diff=expected_diff,
            t_rows=t_rows,
            tbl_ir=tbl_ir,
            var_rows=var_rows,
            var_source=var_source,
            captured_answer=captured_answer,
            is_readonly=is_readonly,
        )
        if not discoverable:
            raise WorkflowCompileError(
                f"Indirect {plan.discovery_mode} plan produced zero discoverable_from_db targets."
            )
        goal_txt = plan.summary_goal or ""
        leaked = [tok for tok in discoverable if _boundary_contains(goal_txt, tok)]
        if leaked:
            raise WorkflowCompileError(
                f"Indirect {plan.discovery_mode} summary_goal leaks discoverable_from_db target(s) {leaked[:4]}; "
                "state ONLY the indirect entry cue or relational/ranking criterion."
            )
        if not entry_cue or any(_boundary_contains(entry_cue, tok) for tok in discoverable):
            entry_cue = goal_txt
        plan = plan.model_copy(
            update={"discoverable_from_db": discoverable, "discovery_entry_cue": entry_cue}
        )

    p_ctx["discovery_mode"] = plan.discovery_mode
    if discoverable:
        p_ctx["discoverable_from_db"] = list(discoverable)
    surface_terms = () if plan.discovery_mode != "direct_named" else ((primary_pk,) if primary_pk else ())
    entity_ref_mode: Any = "partial_clue" if plan.discovery_mode != "direct_named" else "natural_label"
    coarse = CoarsePromptSpec(
        task_id=f"{world_ir.world_id}__{plan.plan_id}", world_id=world_ir.world_id, archetype=plan.archetype,
        owner_name=world_ir.owner_profile.name, goal_action=plan.summary_goal or f"Complete the {humanize_identifier(plan.archetype)} task.",
        target_surface_terms=surface_terms, required_write_literals=_extract_write_literals(world_ir, plan),
        persona_context=p_ctx,
        natural_target_hints={"target_entity_kind": humanize_identifier(tbl_ir.name)},
        entity_ref_mode=entity_ref_mode,
        discovery_mode=plan.discovery_mode,
        discoverable_from_db=discoverable,
        discovery_entry_cue=entry_cue,
    )
    return BaseCompiledTask(world_ir=world_ir, task_plan_ir=plan, verifier=verifier, coarse_prompt=coarse, oracle_code_turns=oracle_turns, blind_code_turns=blind_turns, blanket_mutate_code_turns=blanket_turns, target_context=tc)


_PROSE_COL_HINTS = frozenset("body content note notes message comment description memo details".split())


def _collect_plan_filter_cols(plan: TaskPlanIR) -> set[str]:
    """Collect all column names referenced in filter/where/comparison/sort clauses across ``plan.steps``."""
    cols: set[str] = set()
    for s in plan.steps:
        p = s.params or {}
        for dict_k in ("filter", "where", "contains", "gt", "lt", "gte", "lte"):
            d = p.get(dict_k)
            if isinstance(d, dict):
                cols.update(str(k) for k in d if k)
        for col_k in ("sort_by", "after_now_col", "before_now_col", "metric_field", "group_by"):
            v = p.get(col_k)
            if isinstance(v, str) and v.strip():
                cols.add(v.strip())
    return cols


def _plan_sort_key(v: Any) -> tuple[int, float, str]:
    """Mirror ``_sort_key`` in the compiled REPL preamble for deterministic offline equivalence checks."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return (0, float(v), "")
    s = str(v or "").strip()
    if len(s) >= 10 and s[4:5] == "-" and s[7:8] == "-":
        try:
            d = datetime.fromisoformat(s)
            return (1, d.timestamp() if d.tzinfo else d.replace(tzinfo=UTC).timestamp(), s)
        except ValueError:
            pass
    return (2, 0.0, s.lower())


def _apply_local_filters(rows: Sequence[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply non-join filter predicates whose keys exist on ``rows`` (used for sort-first equivalence checks)."""
    out = [dict(r) for r in rows]
    if not out:
        return out
    row_keys = set(out[0].keys())
    if isinstance(params.get("where"), dict):
        local_w = {k: v for k, v in params["where"].items() if k in row_keys}
        if local_w:
            out = [
                r
                for r in out
                if all(
                    (r.get(k) == v)
                    or (not isinstance(r.get(k), bool) and isinstance(r.get(k), int) and str(r.get(k)) == str(v))
                    or (not isinstance(v, bool) and isinstance(v, int) and r.get(k) == str(v))
                    for k, v in local_w.items()
                )
            ]
    if isinstance(params.get("contains"), dict):
        local_c = {k: v for k, v in params["contains"].items() if k in row_keys}
        if local_c:
            out = [r for r in out if all(str(v).lower() in str(r.get(k, "")).lower() for k, v in local_c.items())]
    return out


def _check_relational_ranked_join_sort_equivalence(
    *,
    world_ir: WorldIR,
    plan: TaskPlanIR,
    var_source: dict[str, tuple[str, str]],
    var_rows: dict[str, list[dict[str, Any]]],
) -> None:
    """Layer-1 Check B: verify sort-first vs join-first equivalence on multi-table relational_ranked plans."""
    tmap = {(a.name, t.name): t for a in world_ir.apps for t in a.tables}
    step_by_out: dict[str, PlanStepIR] = {}
    for s in plan.steps:
        ov = str((s.params or {}).get("out_var") or s.step_id)
        step_by_out[ov] = s

    cue_text = f"{plan.discovery_entry_cue or ''} {plan.summary_goal or ''}".lower()

    def _has_explicit_join_qualifier(right_var: str) -> bool:
        r_src = var_source.get(right_var)
        r_tbl_name = r_src[1] if r_src else ""
        r_stems = {
            tok.rstrip("s")
            for tok in re.findall(r"[a-z]{3,}", humanize_identifier(r_tbl_name).lower())
            if len(tok.rstrip("s")) >= 3
        }
        r_step = step_by_out.get(right_var)
        r_filter_vals: list[str] = []
        if r_step is not None:
            rp = r_step.params or {}
            for dk in ("where", "filter", "contains"):
                if isinstance(rp.get(dk), dict):
                    for v in rp[dk].values():
                        sv = str(v or "").strip().lower()
                        if len(sv) >= 3:
                            r_filter_vals.append(sv)
        mentions_tbl = any(st in cue_text for st in r_stems) if r_stems else False
        if r_filter_vals:
            mentions_val = any(v in cue_text for v in r_filter_vals)
            return mentions_val and (mentions_tbl or any(w in cue_text for w in ("with ", "having ", "that has ", "who has ", "entry", "record")))
        has_rel_phrase = any(
            w in cue_text
            for w in ("with ", "having ", "that has ", "who has ", "linked ", "matching ", "assigned ", "associated ", "has an ", "has a ")
        )
        return mentions_tbl and has_rel_phrase

    for s in plan.steps:
        p = s.params or {}
        is_ranked_filter = s.op == "filter" and "sort_by" in p and "limit" in p
        is_ranked_agg = s.op == "aggregate" and str(p.get("mode") or "") in ("top_k_list", "group_argmax", "group_argmin")
        if not (is_ranked_filter or is_ranked_agg):
            continue

        ov = str(p.get("out_var") or s.step_id)
        iv = str(p.get("in_var") or "")
        actual_rows = var_rows.get(ov) or []
        if (is_ranked_filter or bool(p.get("return_rows"))) and not actual_rows:
            raise WorkflowCompileError(
                f"relational_ranked step {s.step_id!r} produced 0 rows on the base world state."
            )

        # Case 1: Ranked step itself has join_var, OR its input came from a join_var step.
        join_step: PlanStepIR | None = None
        if s.op == "filter" and p.get("join_var") and p.get("left_key") and p.get("right_key"):
            join_step = s
        elif iv in step_by_out:
            prev = step_by_out[iv]
            pp = prev.params or {}
            if prev.op == "filter" and pp.get("join_var") and pp.get("left_key") and pp.get("right_key"):
                join_step = prev

        if join_step is None or not is_ranked_filter:
            continue

        jp = join_step.params or {}
        left_var = str(jp.get("in_var") or "")
        right_var = str(jp.get("join_var") or "")
        lk, rk = str(jp.get("left_key") or ""), str(jp.get("right_key") or "")
        left_rows = var_rows.get(left_var) or []
        right_rows = var_rows.get(right_var) or []
        if not left_rows or not right_rows:
            continue

        sb = str(p.get("sort_by") or "")
        lim = int(p.get("limit", 1))
        desc = bool(p.get("descending", False))
        # Simulate alternative natural order: apply local Table-A filters -> sort/limit Table A -> then join Table B.
        cand_a = _apply_local_filters(left_rows, jp)
        if join_step is not s:
            cand_a = _apply_local_filters(cand_a, p)
        cand_a = [r for r in cand_a if r.get(sb) is not None]
        cand_a_sorted = sorted(cand_a, key=lambda r: _plan_sort_key(r[sb]), reverse=desc)
        top_a = cand_a_sorted[:lim]

        right_keys = {str(r.get(rk)).strip() for r in right_rows if r.get(rk) is not None}
        alt_joined = [r for r in top_a if r.get(lk) is not None and str(r.get(lk)).strip() in right_keys]

        src_a = var_source.get(left_var) or var_source.get(ov)
        pk_col = tmap[src_a].primary_key if (src_a and src_a in tmap) else lk
        actual_pks = [str(r.get(pk_col)) for r in actual_rows if r.get(pk_col) is not None]
        alt_pks = [str(r.get(pk_col)) for r in alt_joined if r.get(pk_col) is not None]

        if (len(alt_joined) < len(actual_rows) or alt_pks != actual_pks) and not _has_explicit_join_qualifier(right_var):
            r_src = var_source.get(right_var)
            r_name = f"{r_src[0]}.{r_src[1]}" if r_src else right_var
            raise WorkflowCompileError(
                f"relational_ranked filter-vs-sort ambiguity on step {s.step_id!r}: sorting Table A by {sb!r} first "
                f"picks {len(alt_joined)}/{len(actual_rows)} matching rows (alt_pks={alt_pks} vs join-first {actual_pks}) "
                f"because Table A's standalone winner lacks a matching {r_name} entry. "
                f"Either add an explicit qualifying clause in discovery_entry_cue/summary_goal naming the required {r_name} condition, "
                "or pick a ranking where sort-first and join-first agree."
            )


def _boundary_contains(text: str, token: str) -> bool:
    tok = str(token or "").strip()
    if not text or not tok:
        return False
    return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(tok.lower())}(?![A-Za-z0-9_])", text.lower()))


def _validate_indirect_plan(
    *,
    world_ir: WorldIR,
    plan: TaskPlanIR,
    expected_diff: dict[str, dict[str, Any]],
    var_source: dict[str, tuple[str, str]],
    var_rows: dict[str, list[dict[str, Any]]],
    p_app: str,
    p_tbl_name: str,
    tbl_ir: TableIR,
    is_readonly: bool,
) -> None:
    """Verify schema-agnostic structural & non-hardcoded-PK invariants for indirect discovery plans."""
    tmap = {(a.name, t.name): t for a in world_ir.apps for t in a.tables}
    ep_tbl = {(a.name, e.name): e.table for a in world_ir.apps for e in a.endpoints if e.table}
    mut_steps = [s for s in plan.steps if s.op == "mutate"]

    for s in plan.steps:
        p = s.params or {}
        if (s.op == "filter" and "sort_by" in p and "limit" in p) or (s.op == "aggregate" and p.get("mode") == "top_k_list"):
            ov = str(p.get("out_var") or s.step_id)
            sb = str(p.get("sort_by") or p.get("metric_field") or "")
            lim = int(p.get("limit", 3))
            pre = var_rows.get(f"__pre_limit__{ov}")
            if pre is not None and sb and len(pre) > lim >= 1:
                v_cut, v_next = pre[lim - 1].get(sb), pre[lim].get(sb)
                if v_cut == v_next or (
                    v_cut is not None and v_next is not None and str(v_cut).strip().lower() == str(v_next).strip().lower()
                ):
                    raise WorkflowCompileError(
                        f"Ranked step {s.step_id!r} has an ambiguous tie on {sb!r} ({v_cut!r}) at limit={lim}; pick a tie-free ranking criterion."
                    )

    if plan.discovery_mode == "hub_note_message":
        prose_steps = [s for s in plan.steps if s.op == "parse_prose"]
        if not prose_steps:
            raise WorkflowCompileError("hub_note_message requires at least one parse_prose step.")
        prose_vars = {str((s.params or {}).get("out_var") or s.step_id) for s in prose_steps}
        for s in plan.steps:
            if s.op == "filter" and str((s.params or {}).get("in_var") or "") in prose_vars:
                prose_vars.add(str((s.params or {}).get("out_var") or s.step_id))

        extracted_any = any(
            str(r.get(fn) or "").strip()
            for ps_step in prose_steps
            for r in (var_rows.get(str((ps_step.params or {}).get("out_var") or ps_step.step_id)) or ())
            for fn in ((ps_step.params or {}).get("patterns") or {})
        )
        if not extracted_any:
            raise WorkflowCompileError("hub_note_message parse_prose step extracted zero non-empty clue values.")

        consumed_downstream = False
        for s in plan.steps:
            if s.op == "parse_prose":
                continue
            p = s.params or {}
            if any(str(p.get(k) or "") in prose_vars for k in ("in_var", "join_var", "left_var", "right_var")):
                consumed_downstream = True
            for ve in (p.get("var_arg_map") or {}).values():
                if isinstance(ve, str) and ve.split(".", 1)[0] in prose_vars:
                    consumed_downstream = True
            ans = p.get("answer")
            if isinstance(ans, str) and ans.startswith("$") and ":" in ans and ans.split(":", 1)[1].strip() in prose_vars:
                consumed_downstream = True
        if not consumed_downstream:
            raise WorkflowCompileError("hub_note_message parse_prose output is never consumed by a downstream step.")

        prose_tables = {
            var_source[str((s.params or {}).get("out_var") or s.step_id)]
            for s in prose_steps
            if str((s.params or {}).get("out_var") or s.step_id) in var_source
        }
        prose_apps = {a for a, _ in prose_tables}
        if len(world_ir.apps) >= 2 and prose_apps:
            if mut_steps and not any(pa != ms.app for pa in prose_apps for ms in mut_steps):
                raise WorkflowCompileError(
                    "hub_note_message on a multi-app world must read prose from one app and mutate a distinct target app."
                )
            if is_readonly:
                scanned_apps = {s.app for s in plan.steps if s.op in ("scan_all", "aggregate") and s.app}
                if not any(sa != pa for sa in scanned_apps for pa in prose_apps):
                    raise WorkflowCompileError(
                        "hub_note_message read-only plan on a multi-app world must span at least two distinct apps."
                    )

        for s in plan.steps:
            p = s.params or {}
            if s.op == "scan_all" and s.app:
                tn = s.table or ep_tbl.get((s.app, s.endpoint), "")
                if (s.app, tn) not in prose_tables and (t_obj := tmap.get((s.app, tn))) and t_obj.primary_key in (p.get("filter") or {}):
                    raise WorkflowCompileError(
                        f"hub_note_message must NOT filter downstream {s.app}.{tn} by primary key {t_obj.primary_key!r}."
                    )
            if s.op == "filter":
                src = var_source.get(str(p.get("in_var") or ""))
                if src and src not in prose_tables and (t_obj := tmap.get(src)) and t_obj.primary_key in (p.get("where") or {}):
                    raise WorkflowCompileError(
                        f"hub_note_message must NOT filter downstream {src[0]}.{src[1]} by primary key {t_obj.primary_key!r}."
                    )

        # Unambiguous single-target hub_note_message check: reject if a hub note body mentions
        # multiple distinct target-table PKs without an explicit disambiguating filter/cue.
        max_mut_pks = max((len(pks) for pks in expected_diff.values()), default=0)
        is_single_target = plan.complexity_tier != "batch_multi_row" and max_mut_pks <= 1
        if is_single_target:
            target_pk_vals = list(
                dict.fromkeys(
                    str(r[tbl_ir.primary_key]).strip()
                    for r in tbl_ir.seed_rows
                    if r.get(tbl_ir.primary_key) is not None and len(str(r[tbl_ir.primary_key]).strip()) >= 2
                )
            )
            has_downstream_disambig = any(
                s.op == "filter"
                and var_source.get(str((s.params or {}).get("in_var") or "")) == (p_app, p_tbl_name)
                and (
                    any(k != tbl_ir.primary_key for k in ((s.params or {}).get("where") or {}))
                    or any((s.params or {}).get(k) for k in ("gt", "lt", "gte", "lte", "sort_by", "after_now_col", "before_now_col", "contains"))
                )
                for s in plan.steps
            )
            for ps_step in prose_steps:
                pp = ps_step.params or {}
                prose_col = str(pp.get("prose_column") or "body")
                in_rows = var_rows.get(str(pp.get("in_var") or "")) or var_rows.get(str(pp.get("out_var") or ps_step.step_id)) or ()
                for row in in_rows:
                    body_txt = str(row.get(prose_col) or "")
                    if not body_txt:
                        continue
                    mentioned_pks = [pk for pk in target_pk_vals if _boundary_contains(body_txt, pk)]
                    if len(mentioned_pks) >= 2 and not has_downstream_disambig:
                        raise WorkflowCompileError(
                            f"Ambiguous single-target hub_note_message: hub note body mentions multiple distinct "
                            f"{p_app}.{p_tbl_name} primary keys ({mentioned_pks}) without an explicit disambiguating "
                            "filter/cue in the prompt and plan."
                        )

    elif plan.discovery_mode == "relational_ranked":
        has_rel_prim = any(
            s.op == "set_diff"
            or (
                s.op == "filter"
                and (
                    ("sort_by" in (s.params or {}) and "limit" in (s.params or {}))
                    or bool((s.params or {}).get("join_var"))
                    or any((s.params or {}).get(k) for k in ("gt", "lt", "gte", "lte", "after_now_col", "before_now_col"))
                )
            )
            or (
                s.op == "aggregate"
                and (
                    bool(s.endpoint)
                    or str((s.params or {}).get("mode") or "")
                    in ("group_argmax", "group_argmin", "top_k_list", "min", "max", "avg", "sum", "count", "reconcile_diff")
                )
            )
            for s in plan.steps
        )
        if not has_rel_prim:
            raise WorkflowCompileError(
                "relational_ranked requires set_diff, sort_by+limit, join_var, comparison filter, or aggregate discovery."
            )
        target_pairs = {(p_app, p_tbl_name)} | {
            (ft.split(".", 1)[0], ft.split(".", 1)[1]) for ft in expected_diff if "." in ft
        }
        for s in plan.steps:
            p = s.params or {}
            if s.op == "scan_all" and s.app:
                tn = s.table or ep_tbl.get((s.app, s.endpoint), "")
                if (s.app, tn) in target_pairs and (t_obj := tmap.get((s.app, tn))) and t_obj.primary_key in (p.get("filter") or {}):
                    raise WorkflowCompileError(
                        f"relational_ranked must NOT filter target {s.app}.{tn} directly by primary key {t_obj.primary_key!r}."
                    )
            if s.op == "filter":
                src = var_source.get(str(p.get("in_var") or ""))
                if src in target_pairs and (t_obj := tmap.get(src)) and t_obj.primary_key in (p.get("where") or {}):
                    raise WorkflowCompileError(
                        f"relational_ranked must NOT filter target {src[0]}.{src[1]} directly by primary key {t_obj.primary_key!r}."
                    )
        _check_relational_ranked_join_sort_equivalence(
            world_ir=world_ir,
            plan=plan,
            var_source=var_source,
            var_rows=var_rows,
        )
        _ = tbl_ir


def _compute_discoverable_from_db(
    *,
    world_ir: WorldIR,
    plan: TaskPlanIR,
    expected_diff: dict[str, dict[str, Any]],
    t_rows: Sequence[dict[str, Any]],
    tbl_ir: TableIR,
    var_rows: dict[str, list[dict[str, Any]]],
    var_source: dict[str, tuple[str, str]],
    captured_answer: Any,
    is_readonly: bool,
) -> tuple[str, ...]:
    """Collect downstream target PKs, unique labels, and prose-extracted values withheld from Turn 1."""
    table_map = {(a.name, t.name): t for a in world_ir.apps for t in a.tables}
    criterion_literals: set[str] = set()
    limit_vals: set[str] = set()
    for s in plan.steps:
        p = s.params or {}
        if s.op == "scan_all":
            for v in (p.get("filter") or {}).values():
                if v is not None:
                    criterion_literals.add(str(v).strip().lower())
        elif s.op == "filter":
            for d_name in ("where", "contains"):
                for v in (p.get(d_name) or {}).values():
                    if v is not None:
                        criterion_literals.add(str(v).strip().lower())
            if "limit" in p:
                limit_vals.add(str(int(p["limit"])))
        elif s.op == "aggregate" and "limit" in p:
            limit_vals.add(str(int(p["limit"])))
        elif s.op == "mutate":
            for v in (p.get("static_args") or {}).values():
                if v is not None and not isinstance(v, bool) and not (isinstance(v, str) and v.startswith("$")):
                    criterion_literals.add(str(v).strip().lower())

    out: list[str] = []

    def _add(tok: Any) -> None:
        s = str(tok or "").strip()
        if not s or s.lower() in criterion_literals:
            return
        if s.isdigit() and int(s) <= 20 and s in limit_vals:
            s = f"#{s}"
        out.append(s)

    def _add_row_targets(t_obj: TableIR, row: dict[str, Any]) -> None:
        _add(row.get(t_obj.primary_key))
        for c in t_obj.columns:
            if (
                c.col_type == "str"
                and c.name != t_obj.primary_key
                and not c.foreign_key
                and (
                    any(k in c.name.lower() for k in ("title", "subject", "name", "label", "code", "sku"))
                    or is_person_label_col(c.name, t_obj.name)
                )
            ):
                val = str(row.get(c.name) or "").strip()
                if len(val) >= 3 and sum(
                    1 for r0 in t_obj.seed_rows if str(r0.get(c.name) or "").strip().lower() == val.lower()
                ) <= 2:
                    _add(val)

    # 1. Existing target rows in expected_diff (across all mutated tables) or primary t_rows.
    if expected_diff:
        for ft, pk_map in expected_diff.items():
            if "." not in ft:
                continue
            an, tn = ft.split(".", 1)
            if t_obj := table_map.get((an, tn)):
                by_pk = {str(r[t_obj.primary_key]): r for r in t_obj.seed_rows}
                for pk_k in pk_map:
                    if str(pk_k) in by_pk:
                        _add_row_targets(t_obj, by_pk[str(pk_k)])
    elif (not is_readonly) or plan.target_pk:
        for r in t_rows:
            _add_row_targets(tbl_ir, r)

    # 2. Values extracted by parse_prose on active/joined rows.
    prose_fields: list[str] = []
    for s in plan.steps:
        if s.op == "parse_prose":
            pats = list(((s.params or {}).get("patterns") or {}).keys())
            prose_fields.extend(pats)
            ov = str((s.params or {}).get("out_var") or s.step_id)
            rows = var_rows.get(ov) or []
            if len(rows) <= 4:
                for r in rows:
                    for fn in pats:
                        if len(str(r.get(fn) or "").strip()) >= 2:
                            _add(r[fn])
    if prose_fields:
        for s in plan.steps:
            if s.op in ("filter", "set_diff"):
                ov = str((s.params or {}).get("out_var") or s.step_id)
                rows = var_rows.get(ov) or []
                if len(rows) <= 4:
                    for r in rows:
                        for fn in prose_fields:
                            if len(str(r.get(fn) or "").strip()) >= 2:
                                _add(r[fn])

    # 3. Dynamically discovered intermediate rows (join_var / set_diff / ranked filter) for read-only or indirect selection.
    for s in plan.steps:
        p = s.params or {}
        if s.op == "set_diff" or (
            s.op == "filter" and (bool(p.get("join_var")) or ("sort_by" in p and "limit" in p))
        ):
            ov = str(p.get("out_var") or s.step_id)
            src = var_source.get(ov)
            if src and (t_obj := table_map.get(src)):
                for r in (var_rows.get(ov) or ())[:4]:
                    _add_row_targets(t_obj, r)

    # 4. Read-only W8 scalar/list string answer tokens (non-numeric).
    if is_readonly and isinstance(captured_answer, str):
        for part in captured_answer.split(","):
            ps = part.strip()
            if len(ps) < 3:
                continue
            try:
                float(ps.replace(",", ""))
            except ValueError:
                _add(ps)

    # 5. Any planner-supplied discoverable_from_db tokens (filtered against criterion_literals).
    for tok in plan.discoverable_from_db:
        _add(tok)

    return tuple(dict.fromkeys(out))


def discover_hub_prose_links(
    world_ir: WorldIR,
    *,
    exclude_apps: Sequence[str] = (),
    max_links: int = 8,
) -> list[dict[str, Any]]:
    """Discover schema-driven cross-app prose-to-target extraction links with verified regex patterns."""
    excl = set(exclude_apps)
    apps = [a for a in world_ir.apps if a.name not in excl][:5]
    hubs: list[tuple[int, Any, TableIR, str, str]] = []
    targets: list[tuple[int, Any, TableIR, str]] = []

    for app in apps:
        read_eps = {ep.table: ep.name for ep in app.endpoints if ep.table and ep.kind in ("list_paginated", "search")}
        mut_tbls = {
            ep.table
            for ep in app.endpoints
            if ep.table and ep.kind in ("update", "state_transition", "delete", "create")
        }
        for tbl in app.tables:
            r_ep = read_eps.get(tbl.name)
            if not r_ep or not tbl.seed_rows:
                continue
            col_names = {c.name for c in tbl.columns}
            p_col = tbl.prose_target_column if (tbl.prose_target_column in col_names) else (
                tbl.prose_columns[0] if (tbl.prose_columns and tbl.prose_columns[0] in col_names) else next(
                    (
                        c.name
                        for c in tbl.columns
                        if c.col_type == "str" and set(humanize_identifier(c.name).split()) & _PROSE_COL_HINTS
                    ),
                    None,
                )
            )
            if p_col is not None:
                hub_prio = 0 if (tbl.prose_columns or tbl.prose_target_column) else 1
                hubs.append((hub_prio, app, tbl, r_ep, p_col))
            targets.append((0 if tbl.name in mut_tbls else 1, app, tbl, r_ep))

    if not hubs or not targets:
        return []

    _anchor_stop = frozenset({
        "id", "ids", "key", "ref", "code", "num", "number", "no",
        "item", "items", "record", "records", "entry", "entries", "row", "rows",
        "for", "the", "and", "app", "note", "notes",
    })

    def _singular_tok(word: str) -> str:
        w = word.lower()
        if w.endswith("ies") and len(w) > 4:
            return w[:-3] + "y"
        if re.search(r"(?:ch|sh|x|s|z)es$", w) and len(w) > 4:
            return w[:-2]
        if w.endswith("s") and not w.endswith("ss") and len(w) > 2:
            return w[:-1]
        return w

    def _target_anchor_stems(t_tbl_name: str, t_col_name: str, t_app_name: str) -> set[str]:
        stems: set[str] = set()
        for src in (
            humanize_identifier(t_tbl_name),
            humanize_identifier(t_col_name),
            humanize_identifier(t_app_name),
        ):
            for tok in re.findall(r"[a-z]{3,}", src.lower()):
                if tok not in _anchor_stop:
                    stems.add(tok)
                    sing = _singular_tok(tok)
                    if len(sing) >= 3 and sing not in _anchor_stop:
                        stems.add(sing)
        return stems

    def _matches_anchor(word: str, stems: set[str]) -> bool:
        w = word.lower().strip()
        if not w:
            return False
        sing = _singular_tok(w)
        if w in stems or sing in stems:
            return True
        for form in (w, sing):
            if len(form) >= 4 and any(len(st) >= 4 and (form.startswith(st) or st.startswith(form)) for st in stems):
                return True
        return False

    def _synthesize_pattern(body: str, val: str, target_stems: set[str]) -> str | None:
        if val.isdigit():
            val_cls = r"(\d+)"
        elif re.fullmatch(r"[A-Za-z]+[-_][A-Za-z0-9_-]+", val):
            val_cls = r"([A-Za-z]+[-_][A-Za-z0-9_-]+)"
        else:
            val_cls = r"([A-Za-z0-9_-]+)"
        for m in re.finditer(rf"(?<![A-Za-z0-9_]){re.escape(val)}(?![A-Za-z0-9_])", body):
            prefix = body[: m.start()]
            prev_words = re.findall(r"[A-Za-z0-9_]+", prefix)[-2:]
            if not prev_words:
                continue
            if val.isdigit() and not any(_matches_anchor(w.lower(), target_stems) for w in prev_words):
                continue
            cands: list[str] = []
            if len(prev_words) >= 2 and (
                not val.isdigit()
                or _matches_anchor(prev_words[-2].lower(), target_stems)
                or _matches_anchor(prev_words[-1].lower(), target_stems)
            ):
                cands.append(rf"(?i){re.escape(prev_words[-2])}\s+{re.escape(prev_words[-1])}\s*[:#-]?\s*{val_cls}")
            if not val.isdigit() or _matches_anchor(prev_words[-1].lower(), target_stems):
                cands.append(rf"(?i){re.escape(prev_words[-1])}\s*[:#-]?\s*{val_cls}")
            for pat in cands:
                pm = re.search(pat, body)
                if pm is not None and pm.lastindex == 1 and pm.group(1) == val:
                    return pat
        return None

    def _pick_hub_cue(tbl: TableIR, row: dict[str, Any], p_col: str, target_val: str) -> tuple[str, Any, bool]:
        cue_cols = [
            c.name
            for c in tbl.columns
            if c.col_type in ("str", "enum")
            and c.name not in {tbl.primary_key, p_col, tbl.owner_column or ""}
            and not c.foreign_key
        ]
        cue_cols.sort(
            key=lambda cn: (
                0 if any(k in cn.lower() for k in ("title", "subject", "name", "label", "topic")) else 1,
                cn,
            )
        )
        for cn in cue_cols:
            v = str(row.get(cn) or "").strip()
            if len(v) >= 3 and target_val.lower() not in v.lower():
                cnt = sum(1 for r0 in tbl.seed_rows if str(r0.get(cn) or "").strip().lower() == v.lower())
                if cnt == 1:
                    return cn, row[cn], True
        for cn in cue_cols:
            v = str(row.get(cn) or "").strip()
            if v and target_val.lower() not in v.lower():
                return cn, row[cn], False
        return tbl.primary_key, row[tbl.primary_key], True

    raw_links: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    seen_keys: set[tuple[str, str, str, str, str]] = set()
    for hub_prio, h_app, h_tbl, h_read, p_col in hubs:
        for tgt_prio, t_app, t_tbl, t_read in targets:
            if h_app.name == t_app.name:
                continue
            sm = next((s for s in t_app.state_machines if s.table == t_tbl.name), None)
            term_states = set(sm.terminal_states) if sm else set()
            init_states = set(sm.initial_states) if sm else set()
            t_cols = [t_tbl.primary_key]
            for c in t_tbl.columns:
                if (
                    c.name != t_tbl.primary_key
                    and c.col_type == "str"
                    and c.name != (t_tbl.owner_column or "")
                    and c.name not in t_tbl.prose_columns
                    and not c.foreign_key
                ):
                    vals = [str(r.get(c.name) or "").strip() for r in t_tbl.seed_rows]
                    if vals and len(set(vals)) == len(vals) and all(len(v) >= 4 for v in vals):
                        t_cols.append(c.name)
            t_rows_ord = sorted(
                t_tbl.seed_rows,
                key=lambda r: (
                    0 if (sm and r.get(sm.status_column) in init_states) else (1 if (not sm or r.get(sm.status_column) not in term_states) else 2),
                    str(r.get(t_tbl.primary_key, "")),
                ),
            )
            for row_a in h_tbl.seed_rows:
                body = str(row_a.get(p_col) or "").strip()
                if not body:
                    continue
                for t_col in t_cols:
                    target_stems = _target_anchor_stems(t_tbl.name, t_col, t_app.name)
                    for row_b in t_rows_ord:
                        val_raw = row_b.get(t_col)
                        val = str(val_raw or "").strip()
                        if not val or (not isinstance(val_raw, int) and len(val) < 2):
                            continue
                        pat = _synthesize_pattern(body, val, target_stems)
                        if not pat:
                            continue
                        cue_col, cue_val, cue_unique = _pick_hub_cue(h_tbl, row_a, p_col, val)
                        dedup_k = (h_app.name, h_tbl.name, t_app.name, t_tbl.name, val)
                        if dedup_k in seen_keys:
                            continue
                        seen_keys.add(dedup_k)
                        non_term = 0 if (not sm or row_b.get(sm.status_column) not in term_states) else 1
                        score = (tgt_prio, hub_prio, non_term, 0 if cue_unique else 1, h_app.name, t_app.name, val)
                        raw_links.append((
                            score,
                            {
                                "hub_app": h_app.name,
                                "hub_table": h_tbl.name,
                                "hub_read_ep": h_read,
                                "prose_column": p_col,
                                "hub_cue_col": cue_col,
                                "hub_cue_value": cue_val,
                                "target_app": t_app.name,
                                "target_table": t_tbl.name,
                                "target_read_ep": t_read,
                                "target_col": t_col,
                                "extract_pattern": pat,
                                "sample_extracted": val,
                            },
                        ))
                        break

    raw_links.sort(key=lambda item: item[0])
    return [entry for _, entry in raw_links[:max_links]]


def has_hub_prose_capability(world_ir: WorldIR, *, exclude_apps: Sequence[str] = ()) -> bool:
    """Return True when ``world_ir`` contains at least one verified cross-app hub prose link."""
    return bool(discover_hub_prose_links(world_ir, exclude_apps=exclude_apps, max_links=1))


_GENERIC_JOIN_EXCLUDE = frozenset({"status", "state", "priority", "active", "enabled", "deleted", "created_at", "updated_at", "notes", "note", "body", "description"})


def discover_cross_app_links(world_ir: WorldIR, *, exclude_apps: Sequence[str] = (), max_links: int = 8) -> list[dict[str, Any]]:
    """Discover verified cross-app foreign keys and non-empty shared-value join columns across distinct apps."""
    excl = set(exclude_apps)
    apps = [a for a in world_ir.apps if a.name not in excl][:5]
    links: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    tmap = {(a.name, t.name): t for a in apps for t in a.tables}

    # 1. Explicit cross-app foreign_key references.
    for a in apps:
        for t in a.tables:
            for c in t.columns:
                if not c.foreign_key:
                    continue
                ta, tt, tc = parse_foreign_key_ref(c.foreign_key, a.name)
                if ta == a.name or (ta, tt) not in tmap:
                    continue
                lhs, rhs = f"{a.name}.{t.name}.{c.name}", f"{ta}.{tt}.{tc}"
                key = (min(lhs, rhs), max(lhs, rhs))
                if key in seen:
                    continue
                s1 = {r.get(c.name) for r in t.seed_rows if r.get(c.name) not in (None, "")}
                s2 = {r.get(tc) for r in tmap[(ta, tt)].seed_rows if r.get(tc) not in (None, "")}
                shared = sorted((str(v) for v in (s1 & s2)), key=str)
                if shared:
                    seen.add(key)
                    links.append({"left": lhs, "right": rhs, "kind": "fk", "sample_values": shared[:3]})
                    if len(links) >= max_links:
                        return links

    # 2. Shared-value join columns across pairs of distinct apps.
    candidates: list[tuple[int, dict[str, Any]]] = []
    for i, a1 in enumerate(apps):
        for a2 in apps[i + 1 :]:
            for t1 in a1.tables:
                for c1 in t1.columns:
                    if c1.col_type == "bool" or c1.name.lower() in _GENERIC_JOIN_EXCLUDE:
                        continue
                    s1 = {
                        r.get(c1.name)
                        for r in t1.seed_rows
                        if r.get(c1.name) not in (None, "") and not isinstance(r.get(c1.name), bool)
                    }
                    if not s1:
                        continue
                    n1 = humanize_identifier(c1.name)
                    for t2 in a2.tables:
                        for c2 in t2.columns:
                            if c2.col_type == "bool" or c2.name.lower() in _GENERIC_JOIN_EXCLUDE or c1.col_type != c2.col_type:
                                continue
                            lhs, rhs = f"{a1.name}.{t1.name}.{c1.name}", f"{a2.name}.{t2.name}.{c2.name}"
                            key = (min(lhs, rhs), max(lhs, rhs))
                            if key in seen:
                                continue
                            s2 = {
                                r.get(c2.name)
                                for r in t2.seed_rows
                                if r.get(c2.name) not in (None, "") and not isinstance(r.get(c2.name), bool)
                            }
                            inter = s1 & s2
                            if not inter:
                                continue
                            if c1.col_type == "str":
                                inter = {v for v in inter if len(str(v).strip()) >= 3}
                            if not inter:
                                continue
                            n2 = humanize_identifier(c2.name)
                            same_name = n1 == n2 or c1.name.lower() == c2.name.lower()
                            if not same_name and c1.col_type != "str":
                                continue
                            prio = 0 if same_name else 1
                            seen.add(key)
                            candidates.append(
                                (
                                    prio,
                                    {
                                        "left": lhs,
                                        "right": rhs,
                                        "kind": "shared_value",
                                        "sample_values": sorted((str(v) for v in inter), key=str)[:3],
                                    },
                                )
                            )
    candidates.sort(key=lambda x: (x[0], x[1]["left"], x[1]["right"]))
    for _, entry in candidates:
        links.append(entry)
        if len(links) >= max_links:
            break
    return links


def _summarize_world(
    world_ir: WorldIR,
    *,
    exclude_apps: Sequence[str] = (),
    include_supervisor_preview: bool = False,
) -> dict[str, Any]:
    excl = set(exclude_apps)
    apps_out = []
    for app in [a for a in world_ir.apps if a.name not in excl][:5]:
        ps = app.page_size or world_ir.page_size
        apps_out.append({
            "name": app.name,
            "state_machines": [{"name": sm.name, "table": sm.table, "status_column": sm.status_column, "transitions": [{"action": t.action_name, "from": t.from_state, "to": t.to_state} for t in sm.transitions]} for sm in app.state_machines],
            "endpoints": [{"name": e.name, "kind": e.kind, "table": e.table, "writable_fields": list(e.writable_fields), "required_fields": list(e.required_fields), "membership_spec": e.membership_spec.model_dump() if e.membership_spec else None, "blob_spec": e.blob_spec.model_dump() if e.blob_spec else None} for e in app.endpoints],
            "tables": [{"name": t.name, "primary_key": t.primary_key, "columns": [{"name": c.name, "col_type": c.col_type, "enum_values": list(c.enum_values), "foreign_key": c.foreign_key} for c in t.columns], "prose_columns": list(t.prose_columns), "prose_embedded_fields": list(t.prose_embedded_fields), "sample_rows": list(t.seed_rows[:2]) + list(t.seed_rows[ps : ps + 3])} for t in app.tables],
        })
    hub_links = discover_hub_prose_links(world_ir, exclude_apps=exclude_apps)
    out: dict[str, Any] = {
        "world_id": world_ir.world_id,
        "world_now": world_ir.world_now,
        "apps": apps_out,
        "cross_app_links": discover_cross_app_links(world_ir, exclude_apps=exclude_apps),
        **({"hub_prose_links": hub_links} if hub_links else {}),
    }
    if include_supervisor_preview:
        out["supervisor_preview"] = {
            "owner_profile": world_ir.owner_profile.to_supervisor_dict(world_id=world_ir.world_id),
            "show_addresses": _build_supervisor_addresses(world_ir),
            "show_payment_cards": _build_supervisor_payment_cards(world_ir),
        }
    return out


def sample_plan_specs(
    world_ir: WorldIR,
    count: int,
    seed: int,
    *,
    exclude_apps: Sequence[str] = (),
    balancer: Any | None = None,
) -> list[tuple[WorkflowArchetype, ComplexityTier, str]]:
    """Sample ``count`` ``(archetype, complexity_tier, mix_bucket)`` tuples using ``datagen.complexity_mix`` (or ``balancer``)."""
    rng = random.Random(abs(seed) * 193 + 11)
    core = [a for a in world_ir.apps if a.name not in set(exclude_apps)] or list(world_ir.apps)
    has_ma, has_mt = len(core) >= 2, sum(len(a.tables) for a in core) >= 2
    has_prose = any(t.prose_embedded_fields for a in core for t in a.tables)
    has_dt = any(c.col_type == "datetime" and "created" not in c.name.lower() and "updated" not in c.name.lower() for a in core for t in a.tables for c in t.columns)
    has_cont = any((e.kind == "blob_store" and e.blob_spec and e.blob_spec.action != "list_path") or (e.kind == "collection_membership" and e.membership_spec and e.membership_spec.action in ("add", "remove")) for a in core for e in a.endpoints)
    eligible = [a for a in ALL_WORKFLOW_ARCHETYPES if (a != "W4_cross_app_reconcile" or has_ma) and (a not in ("W1_multi_hop_join_mutate", "W3_set_difference_gap") or has_mt) and (a != "W5_temporal_arithmetic" or has_dt) and (a != "W6_container_lifecycle" or has_cont) and (a != "W7_prose_extraction_action" or has_prose)]
    singles = [a for a in ("W2_paginated_scan_batch", "W5_temporal_arithmetic", "W6_container_lifecycle", "W7_prose_extraction_action") if a in eligible] or [a for a in eligible if a != "W8_readonly_analytical_qa"] or eligible
    multis = [a for a in ("W1_multi_hop_join_mutate", "W4_cross_app_reconcile", "W3_set_difference_gap") if a in eligible]
    is_personal = str(world_ir.persona_card.setting_kind or "") == "personal"

    def _pick_tier(bucket: str, arch: WorkflowArchetype) -> ComplexityTier:
        if arch == "W8_readonly_analytical_qa" or bucket == "simple_single_app":
            return "single_write"
        if not has_ma:
            return rng.choices(("batch_multi_row", "single_write"), weights=(0.75, 0.25) if bucket == "hard_compositional" else (0.60, 0.40))[0]
        if is_personal and balancer is not None and balancer.needs_multi_app_personal() and arch in ("W1_multi_hop_join_mutate", "W4_cross_app_reconcile", "W3_set_difference_gap"):
            return "multi_app_write"
        w = (0.50, 0.35, 0.15) if (bucket == "hard_compositional" and arch == "W3_set_difference_gap") else ((0.35, 0.55, 0.10) if bucket == "hard_compositional" else (0.45, 0.35, 0.20))
        return rng.choices(("batch_multi_row", "multi_app_write", "single_write"), weights=w)[0]

    out: list[tuple[WorkflowArchetype, ComplexityTier, str]] = []
    if balancer is not None:
        picked_arches = balancer.pick_archetypes(eligible, count, seed)
        for i, arch in enumerate(picked_arches):
            bucket = "readonly_qa" if arch == "W8_readonly_analytical_qa" else sample_complexity_bucket(seed + i * 31)
            if bucket == "readonly_qa" and arch != "W8_readonly_analytical_qa":
                bucket = "medium_multi_hop"
            out.append((arch, _pick_tier(bucket, arch), bucket))
        return out

    for i in range(count):
        bucket = sample_complexity_bucket(seed + i * 31)
        pool = [a for a in eligible if a != "W8_readonly_analytical_qa"] or eligible
        arch: WorkflowArchetype = "W8_readonly_analytical_qa" if bucket == "readonly_qa" else (singles[(i + rng.randrange(len(singles))) % len(singles)] if bucket == "simple_single_app" else (multis[(i + seed) % len(multis)] if (bucket == "hard_compositional" and has_ma and multis) else pool[(i + rng.randrange(len(pool))) % len(pool)]))
        out.append((arch, _pick_tier(bucket, arch), bucket))

    if count >= 2:
        pinned: set[int] = set()
        for req in [a for ok, a in ((has_cont, "W6_container_lifecycle"), (has_prose, "W7_prose_extraction_action")) if ok]:
            if (ex := next((idx for idx, (a, _, _) in enumerate(out) if a == req), None)) is not None:
                pinned.add(ex)
                continue
            cand = [idx for idx, (a, _, _) in enumerate(out) if idx not in pinned and a != "W8_readonly_analytical_qa"] or [idx for idx in range(count) if idx not in pinned]
            if cand:
                idx = cand[-1]
                nb = "medium_multi_hop" if out[idx][2] == "readonly_qa" else out[idx][2]
                out[idx] = (req, _pick_tier(nb, req), nb)
                pinned.add(idx)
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
    preferred_action_kind: str | None = None,
    include_supervisor_lookup: bool = False,
    app_topology: AppTopology | None = None,
    discovery_mode: DiscoveryMode = "direct_named",
) -> BaseCompiledTask:
    """Generate and compile a verified ``BaseCompiledTask`` via ``ChatClient`` with repair retries."""
    summary = _summarize_world(
        world_ir,
        exclude_apps=exclude_apps,
        include_supervisor_preview=True,
    )
    if discovery_mode == "hub_note_message" and not summary.get("hub_prose_links"):
        raise WorkflowCompileError("hub_note_message requested but world has zero verified cross-app hub_prose_links.")
    static_world_msg = json.dumps({"world_summary": summary}, ensure_ascii=False, sort_keys=True)
    last_err = ""
    sup_details: dict[str, Any] | None = None
    if include_supervisor_lookup:
        sup_details = {
            "owner_profile": world_ir.owner_profile.to_supervisor_dict(world_id=world_ir.world_id),
            "saved_addresses": _build_supervisor_addresses(world_ir),
            "saved_payment_cards": _build_supervisor_payment_cards(world_ir),
        }
    retry_temps = (0.2, 0.45, 0.65)
    for attempt in range(max_attempts):
        task_req: dict[str, Any] = {
            "plan_id": f"{archetype[:2].lower()}_{complexity_tier}_{seed}_{attempt}",
            "archetype": archetype,
            "complexity_tier": complexity_tier,
            "discovery_mode": discovery_mode,
            "include_supervisor_lookup": bool(include_supervisor_lookup),
        }
        if app_topology is not None:
            task_req["app_topology"] = app_topology
        if preferred_action_kind and archetype != "W8_readonly_analytical_qa":
            task_req["preferred_action_kind"] = preferred_action_kind
        if last_err:
            task_req["previous_error"] = last_err
        trailing_content = json.dumps(task_req, ensure_ascii=False, sort_keys=True)
        if last_err:
            link_hint = ""
            if discovery_mode == "hub_note_message" and summary.get("hub_prose_links"):
                link_hint = f" Verified hub_prose_links: {json.dumps(summary['hub_prose_links'][:3], ensure_ascii=False)}."
            elif summary.get("cross_app_links"):
                link_hint = f" Verified cross_app_links: {json.dumps(summary['cross_app_links'][:4], ensure_ascii=False)}."
            ind_hint = (
                " For indirect discovery, NEVER filter target tables by primary key and NEVER reveal downstream target IDs/labels in summary_goal."
                if discovery_mode != "direct_named"
                else ""
            )
            trailing_content = (
                f"{trailing_content}\n\n"
                "[RETRY CORRECTION]\n"
                f"Your previous TaskPlanIR failed compilation with: {last_err}\n"
                f"Fix the failing step/filter/mutation/topology directly (avoid no-op writes, ensure non-empty filter results, "
                f"use valid endpoint/column names, satisfy app_topology={app_topology!r}, and obey discovery_mode={discovery_mode!r}).{ind_hint}{link_hint} "
                "Output one valid TaskPlanIR JSON object."
            )
        raw, _ = client.complete_json(
            [
                {"role": "system", "content": _PLAN_SYSTEM_PROMPT},
                {"role": "user", "content": static_world_msg},
                {"role": "user", "content": trailing_content},
            ],
            temperature=retry_temps[min(attempt, len(retry_temps) - 1)],
            stage="TASK_PLAN",
            trace_meta={
                "world_id": world_ir.world_id,
                "archetype": archetype,
                "app_topology": app_topology,
                "discovery_mode": discovery_mode,
                "attempt": attempt + 1,
                "preferred_action_kind": preferred_action_kind,
            },
            session_affinity=f"world:{world_ir.world_id}",
        )
        try:
            if isinstance(raw, dict) and isinstance(raw.get("steps"), list):
                _STEP_KEYS = {"step_id", "op", "app", "endpoint", "table", "params", "depends_on"}
                for st in raw["steps"]:
                    if isinstance(st, dict):
                        p_dict = dict(st.get("params") or {}) if isinstance(st.get("params"), dict) else {}
                        for extra_k in [k for k in list(st.keys()) if k not in _STEP_KEYS]:
                            p_dict.setdefault(extra_k, st.pop(extra_k))
                        st["params"] = p_dict
            plan_obj = TaskPlanIR.model_validate(raw)
            updates: dict[str, Any] = {}
            if app_topology is not None and plan_obj.app_topology != app_topology:
                updates["app_topology"] = app_topology
            if plan_obj.discovery_mode != discovery_mode:
                updates["discovery_mode"] = discovery_mode
            if updates:
                plan_obj = plan_obj.model_copy(update=updates)
            compiled = compile_task_plan(world_ir, plan_obj)
            if sup_details is not None:
                oracle_str = "\n".join(compiled.oracle_code_turns)
                goal_str = compiled.coarse_prompt.goal_action.lower()
                addr_toks = [
                    str(a.get("street_address", ""))
                    for a in sup_details["saved_addresses"]
                ] + [str(a.get("zip_code", "")) for a in sup_details["saved_addresses"]]
                card_toks = [
                    str(c.get("card_number", ""))[-4:]
                    for c in sup_details["saved_payment_cards"]
                ]
                sup_tokens = [
                    *addr_toks,
                    *card_toks,
                    str(sup_details["owner_profile"].get("phone_number", "")),
                ]
                if (
                    "show_addresses" in oracle_str
                    or "show_payment_cards" in oracle_str
                    or any(tok and len(tok) >= 4 and (tok.lower() in goal_str or tok in oracle_str) for tok in sup_tokens)
                ):
                    compiled.coarse_prompt.persona_context["uses_supervisor_details"] = True
                    compiled.target_context["uses_supervisor_details"] = True
            return compiled
        except (ValidationError, WorkflowCompileError, KeyError, TypeError, ValueError) as exc:
            last_err = str(exc)[:400]
    raise WorkflowCompileError(f"generate_task_plan failed after {max_attempts} attempts: {last_err}")
