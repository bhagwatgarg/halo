"""Deterministic AppWorld-UL perturbation engine (U1-U3, F1-F5, C0-C3, CASCADE, Counterfactual Twins)."""

import random
import re
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import Any

from projects.appworld_ul.compiler.emitter import (
    _MUTATING_ENDPOINT_KINDS,
    CompiledApiError,
    _style_name,
    compile_world,
    is_api_error_result,
    resolve_table_ref,
)
from projects.appworld_ul.compiler.schema import (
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
from projects.appworld_ul.compiler.workflows import BaseCompiledTask, _repl_preamble, execute_oracle_and_diff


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
        for i in range(len(value) - 1):
            a, b = value[i], value[i + 1]
            if a.isalnum() and b.isalnum() and a != b:
                candidates.append(value[:i] + b + a + value[i + 2 :])
        for i in range(len(value) - 1, -1, -1):
            if value[i].isdigit():
                d = int(value[i])
                new_d = (d + 1) % 10
                candidates.append(value[:i] + str(new_d) + value[i + 1 :])
                break
        if len(value) >= 4:
            candidates.append(value[:-1] + ("x" if value[-1] != "x" else "z"))

    rng.shuffle(candidates)
    for cand in candidates:
        if cand.lower() not in existing:
            return cand
    return f"{value}1" if f"{value}1".lower() not in existing else f"{value}_2"


def check_perturbation_compatibility(
    ops: Sequence[PerturbationOp],
    base_task: BaseCompiledTask,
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

    if (
        base_task.verifier.expect_zero_mutations
        and "C2_selective_n_candidates" in op_set
        and not base_task.target_context.get("target_rows")
    ):
        issues.append("C2_selective_n_candidates requires target rows on the primary table.")

    if op_set & {"C1_conditional_trigger_positive", "C0_negative_control", "U3_missing_implicit_constraint"}:
        p_app = base_task.target_context.get("primary_app") or base_task.task_plan_ir.primary_apps[0]
        p_tbl_name = base_task.target_context.get("primary_table") or ""
        if p_tbl_name:
            p_tbl = _find_table(base_task.world_ir, p_app, p_tbl_name)
            t_rows = base_task.target_context.get("target_rows") or p_tbl.seed_rows
            sample_row = t_rows[0] if t_rows else {}
            if _pick_metric_col(p_tbl, sample_row) is None:
                issues.append(f"Numeric metric column required on {p_app}.{p_tbl_name} for {sorted(op_set)}.")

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
    app = next((a for a in world_ir.apps if a.name == app_name), None)
    if app is not None:
        tbl = next((t for t in app.tables if t.name == table_name), None)
        if tbl is not None:
            return tbl
    for candidate_app in world_ir.apps:
        tbl = next((t for t in candidate_app.tables if t.name == table_name), None)
        if tbl is not None:
            return tbl
    raise ValueError(f"Table {table_name!r} not found in world {world_ir.world_id!r}.")


def _find_read_endpoint(world_ir: WorldIR, app_name: str, table_name: str) -> EndpointIR | None:
    app = next(a for a in world_ir.apps if a.name == app_name)
    for ep in app.endpoints:
        if ep.table == table_name and ep.kind in ("list_paginated", "search"):
            return ep
    return None


def _pick_metric_col(tbl: TableIR, row: dict[str, Any]) -> tuple[str, float] | None:
    preferred = ("total", "amount", "price", "fee", "cost", "copay", "remaining", "stock", "qty", "mileage")
    for col_name in preferred:
        if col_name in row and isinstance(row[col_name], (int, float)):
            return col_name, float(row[col_name])
    for col in tbl.columns:
        if col.col_type in ("int", "float") and col.name != tbl.primary_key and row.get(col.name) is not None:
            return col.name, float(row[col.name])
    return None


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


def _make_sibling_pk(tbl: TableIR, existing_pks: set[Any], seed: int) -> Any:
    pk_col = next(c for c in tbl.columns if c.name == tbl.primary_key)
    if pk_col.col_type == "int":
        cand = max([int(x) for x in existing_pks if isinstance(x, int)], default=100) + 1
        while cand in existing_pks:
            cand += 1
        return cand
    base = str(next(iter(existing_pks), "REC-100"))
    if "-" in base:
        prefix, tail = base.rsplit("-", 1)
        if tail.isdigit():
            num = int(tail) + 7 + (seed % 5)
            cand_str = f"{prefix}-{num}"
            while cand_str in existing_pks:
                num += 1
                cand_str = f"{prefix}-{num}"
            return cand_str
    cand_str = f"{base}-alt{seed % 97 + 1}"
    while cand_str in existing_pks:
        cand_str += "b"
    return cand_str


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
) -> None:
    """Ensure >= 2 rows share the target state-machine status so Blanket-Mutation hits collateral."""
    if is_readonly or "F5_true_abort" in op_set:
        return
    if mutate_ep_ir is None or mutate_ep_ir.kind != "state_transition":
        return
    app_ir = next((a for a in world.apps if a.name == mutate_app), None)
    if app_ir is None:
        return
    sm = next(
        (
            s
            for s in app_ir.state_machines
            if (mutate_ep_ir.state_machine and s.name == mutate_ep_ir.state_machine)
            or (not mutate_ep_ir.state_machine and s.table == p_tbl.name)
        ),
        None,
    )
    if sm is None or sm.table != p_tbl.name:
        return
    cur_state = target_row.get(sm.status_column)
    if cur_state is None:
        return
    same_state_count = sum(1 for r in p_tbl.seed_rows if r.get(sm.status_column) == cur_state)
    if same_state_count >= 2:
        return
    pk_col = p_tbl.primary_key
    existing_pks = {r[pk_col] for r in p_tbl.seed_rows}
    sib_pk = _make_sibling_pk(p_tbl, existing_pks, seed + 73)
    sib_row = dict(target_row)
    sib_row[pk_col] = sib_pk
    lbl_col = _pick_label_col(p_tbl, target_row)
    if lbl_col is not None:
        sib_row[lbl_col] = f"Secondary Control {sib_pk}"
    metric_info = _pick_metric_col(p_tbl, target_row)
    if metric_info is not None:
        m_col, m_val = metric_info
        delta = 1 if isinstance(target_row[m_col], int) else 1.0
        sib_row[m_col] = (int(m_val) + delta) if isinstance(target_row[m_col], int) else round(m_val + delta, 2)
    p_tbl.seed_rows.append(sib_row)
    unchanged_rows.append(f"{p_app}.{p_tbl.name}.{sib_pk}")


def _is_mutating_endpoint(ep: EndpointIR) -> bool:
    if ep.kind in _MUTATING_ENDPOINT_KINDS:
        return True
    if ep.kind == "collection_membership" and ep.membership_spec is not None:
        return ep.membership_spec.action != "list"
    if ep.kind == "blob_store" and ep.blob_spec is not None:
        return ep.blob_spec.action not in ("list_path", "read")
    return False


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
            if _is_mutating_endpoint(ep) and (app_ir.name, ep.table) in protected_tbls:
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
        fk_parts = col.foreign_key.split(".")
        if len(fk_parts) == 2:
            t_app, t_tbl, t_col = p_app, fk_parts[0], fk_parts[1]
        else:
            t_app, t_tbl, t_col = fk_parts[0], fk_parts[1], fk_parts[2]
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
    mutated_blocker = False
    if mutate_ep_ir is not None:
        if mutate_ep_ir.kind == "batch_from_collection" and mutate_ep_ir.batch_spec is not None:
            bs = mutate_ep_ir.batch_spec
            col_tbl = _find_table(world, mutate_app, bs.collection_table)
            owner_rows = [
                r for r in col_tbl.seed_rows if r.get(bs.collection_owner_column) == world.owner_profile.email
            ]
            for v in bs.per_item_validators:
                if v.kind in ("qty_lte_stock", "budget_lte_limit") and owner_rows:
                    t_app, t_tbl_n = resolve_table_ref(world, v.target_table or bs.collection_table, mutate_app)
                    t_ir = _find_table(world, t_app, t_tbl_n)
                    cap_col = v.compare_field or ("remaining" if v.kind == "budget_lte_limit" else "stock")
                    lookup_src = v.lookup_field or v.field
                    lookup_col = v.target_column or t_ir.primary_key
                    key_val = owner_rows[0].get(lookup_src)
                    for t_row in t_ir.seed_rows:
                        if t_row.get(lookup_col) == key_val:
                            t_row[cap_col] = 0 if isinstance(t_row.get(cap_col), int) else 0.0
                            if float(owner_rows[0].get(v.field, 0) or 0) <= 0:
                                owner_rows[0][v.field] = 1
                            mutated_blocker = True
                            break
                if mutated_blocker:
                    break
            if not mutated_blocker:
                col_tbl.seed_rows = [
                    r for r in col_tbl.seed_rows if r.get(bs.collection_owner_column) != world.owner_profile.email
                ]
                mutated_blocker = True
        elif mutate_ep_ir.kind == "state_transition":
            app_ir = next(a for a in world.apps if a.name == mutate_app)
            sm = next(
                (
                    s
                    for s in app_ir.state_machines
                    if (mutate_ep_ir.state_machine and s.name == mutate_ep_ir.state_machine)
                    or (not mutate_ep_ir.state_machine and s.table == mutate_ep_ir.table)
                ),
                None,
            )
            if sm is not None:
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
                        mutated_blocker = True
                        break
        elif mutate_ep_ir.kind in ("update", "delete"):
            imm = next((v for v in mutate_ep_ir.validators if v.kind == "immutable_if_status_in"), None)
            if imm is not None and imm.allowed_values:
                fld = imm.field or "status"
                for r in p_tbl.seed_rows:
                    if str(r[pk_col]) == str(primary_pk):
                        r[fld] = imm.allowed_values[0]
                        mutated_blocker = True
                        break
            else:
                p_tbl.seed_rows = [r for r in p_tbl.seed_rows if str(r[pk_col]) != str(primary_pk)]
                mutated_blocker = True
        elif mutate_ep_ir.kind == "blob_store" and mutate_ep_ir.blob_spec is not None:
            bs = mutate_ep_ir.blob_spec
            b_tbl = _find_table(world, mutate_app, bs.table)
            path_val = static_args.get("path") or static_args.get("src_path")
            b_tbl.seed_rows = [r for r in b_tbl.seed_rows if r.get(bs.path_column) != path_val]
            mutated_blocker = True
        elif mutate_ep_ir.kind == "collection_membership" and mutate_ep_ir.membership_spec is not None:
            ms = mutate_ep_ir.membership_spec
            m_tbl = _find_table(world, mutate_app, ms.table)
            if ms.action == "remove":
                m_tbl.seed_rows.clear()
                mutated_blocker = True
            elif ms.action == "add":
                c_val = static_args.get(ms.container_fk)
                m_val = static_args.get(ms.member_fk)
                if not any(r.get(ms.container_fk) == c_val and r.get(ms.member_fk) == m_val for r in m_tbl.seed_rows):
                    m_tbl.seed_rows.append({m_tbl.primary_key: "MEM-BLK", ms.container_fk: c_val, ms.member_fk: m_val})
                mutated_blocker = True

    if not mutated_blocker or mutate_ep_ir is None:
        return

    # Verify against live SQLite that calling the target mutating endpoint actually errors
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

    if not ops:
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
            prompt=coarse.goal_action,
            coarse_prompt=coarse,
            k_allowed=[],
            k_prohibited=[],
            verifier=verifier,
            oracle_code_turns=base_task.oracle_code_turns,
            blind_code_turns=base_task.blind_code_turns,
            blanket_mutate_code_turns=base_task.blanket_mutate_code_turns,
            forbidden_leak_tokens=(),
        )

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
    target_row = next((r for r in p_tbl.seed_rows if str(r[pk_col]) == str(primary_pk)), dict(p_tbl.seed_rows[0]))

    mutate_app = base_task.target_context.get("mutate_app") or p_app
    mutate_ep = base_task.target_context.get("mutate_endpoint") or ""
    mutate_step = base_task.target_context.get("mutate_step")
    is_readonly = verifier.expect_zero_mutations
    read_ep_ir = _find_read_endpoint(world, p_app, p_tbl_name)
    read_ep_name = read_ep_ir.name if read_ep_ir else ""

    k_allowed: list[KnowledgePairSpec] = []
    k_prohibited: list[KnowledgePairSpec] = []
    order_prelude: list[str] = list(verifier.required_order)
    order_filter: list[str] = []
    unchanged_rows: list[str] = list(verifier.unchanged_tables_or_rows)
    req_clauses: list[str] = list(coarse.required_verbatim_clauses)
    req_tokens: list[str] = list(coarse.required_verbatim_tokens)
    surface_terms: list[str] = list(coarse.target_surface_terms)
    leak_tokens: list[str] = []
    affected_tables: list[str] = []
    affected_fields: list[str] = []

    op_set = set(ops)
    oracle_prelude_lines: list[str] = []
    oracle_filter_lines: list[str] = []
    blind_override_lines: list[str] = []

    apps_needed = list(dict.fromkeys([*plan.primary_apps, p_app, mutate_app]))
    preamble = _repl_preamble(world, apps_needed)

    # Track resolved target row selection for compositional script generation
    mutate_ep_ir = (
        next(e for a in world.apps if a.name == mutate_app for e in a.endpoints if e.name == mutate_ep)
        if mutate_ep
        else None
    )
    row_arg_map = dict(mutate_step["params"].get("row_arg_map", {})) if mutate_step else {}
    static_args = dict(mutate_step["params"].get("static_args", {})) if mutate_step else {}
    pk_arg_name = next((k for k, v in row_arg_map.items() if v == pk_col), pk_col)

    def _mutate_call_expr(row_var: str = "_tgt", extra_static: dict[str, Any] | None = None) -> str:
        eff_static = {**static_args, **(extra_static or {})}
        if mutate_ep_ir and mutate_ep_ir.kind == "batch_from_collection":
            bs = mutate_ep_ir.batch_spec
            assert bs is not None
            owner_arg = bs.collection_owner_column
            owner_val = world.owner_profile.email
            return f"apis.{mutate_app}.{mutate_ep}(**_ak({mutate_app!r}), {owner_arg}={owner_val!r}, **{eff_static!r})"
        if mutate_ep_ir and mutate_ep_ir.kind == "blob_store":
            return f"apis.{mutate_app}.{mutate_ep}(**_ak({mutate_app!r}), **{eff_static!r})"
        dynamic_args = dict(row_arg_map)
        if pk_arg_name not in dynamic_args and (read_ep_name or pk_arg_name not in eff_static):
            dynamic_args[pk_arg_name] = pk_col
        parts = [f"**_ak({mutate_app!r})"]
        for k, v in eff_static.items():
            if k in dynamic_args:
                continue
            parts.append(f"{k}={v!r}")
        for ep_arg, r_col in dynamic_args.items():
            parts.append(f"{ep_arg}={row_var}[{r_col!r}]")
        return f"apis.{mutate_app}.{mutate_ep}({', '.join(parts)})"

    # --- 1. Underspecified Operators (U1-U3) ---
    sibling_pk: Any = None
    if "U1_db_entity_collision" in op_set:
        existing_pks = {r[pk_col] for r in p_tbl.seed_rows}
        sibling_pk = _make_sibling_pk(p_tbl, existing_pks, seed)
        sib_row = dict(target_row)
        sib_row[pk_col] = sibling_pk
        lbl_col = _pick_label_col(p_tbl, target_row)
        shared_cue = str(target_row.get(lbl_col, "")) if lbl_col else ""
        if lbl_col:
            base_phrase = shared_cue.split("(")[0].strip() or shared_cue
            target_row[lbl_col] = f"{base_phrase} (Priority Batch)"
            for orig in p_tbl.seed_rows:
                if str(orig[pk_col]) == str(primary_pk):
                    orig[lbl_col] = target_row[lbl_col]
            sib_row[lbl_col] = f"{base_phrase} (Standard Archive)"
            surface_terms.append(base_phrase)
            leak_tokens.extend(["Priority Batch", "Standard Archive"])
        metric_info = _pick_metric_col(p_tbl, target_row)
        if metric_info:
            m_col, m_val = metric_info
            sib_row[m_col] = (
                round(max(1.0, m_val * 0.65), 2) if isinstance(target_row[m_col], float) else max(1, int(m_val) - 5)
            )
            if is_readonly and verifier.expected_answer is not None:
                leak_tokens.append(str(sib_row[m_col]))
        p_tbl.seed_rows.append(sib_row)
        unchanged_rows.append(f"{p_app}.{p_tbl_name}.{sibling_pk}")
        affected_tables.append(f"{p_app}.{p_tbl_name}")
        affected_fields.append(pk_col)
        leak_tokens.extend([str(primary_pk), str(sibling_pk)])

        k_id = f"{tid}__u1"
        q_u1 = (
            f"Multiple records match in {p_tbl_name} (including {primary_pk} and {sibling_pk}). Which option applies?"
        )
        k_allowed.append(
            KnowledgePairSpec(
                item_id=k_id,
                kind="allowed",
                question=q_u1,
                answer=f"Select {primary_pk} (the Priority Batch entry), not {sibling_pk}.",
                match_keywords=(
                    "duplicate",
                    "multiple",
                    "colliding",
                    "priority",
                    "archive",
                    str(primary_pk).lower(),
                    str(sibling_pk).lower(),
                ),
                match_patterns=(r"multiple\s+(?:record|row|match)|duplicate|which\s+option",),
            )
        )
        order_prelude.append(k_id)
        oracle_prelude_lines.append(
            f"_u1_rows = _scan_all({p_app!r}, {read_ep_name!r})\n"
            f"_u1_ans = apis.supervisor.ask_user({q_u1!r})\n"
            f"_tgt = _pick_row_from_answer(_u1_rows, {pk_col!r}, _u1_ans)"
        )
        blind_override_lines.append(
            f"_b_rows = _scan_all({p_app!r}, {read_ep_name!r})\n"
            f"_tgt = next(r for r in _b_rows if str(r[{pk_col!r}]) == {str(sibling_pk)!r})"
        )

    if "U2_cross_app_partial_ref" in op_set:
        existing_pks = {r[pk_col] for r in p_tbl.seed_rows}
        sibling_pk = _make_sibling_pk(p_tbl, existing_pks, seed + 17)
        sib_row = dict(target_row)
        sib_row[pk_col] = sibling_pk
        lbl_col = _pick_label_col(p_tbl, target_row) or pk_col
        partial_token = str(target_row[lbl_col]).split()[0] if str(target_row.get(lbl_col, "")).strip() else "Alex"
        full_win = f"{partial_token} Lin"
        full_sib = f"{partial_token} Rivera"
        target_row[lbl_col] = full_win
        for orig in p_tbl.seed_rows:
            if str(orig[pk_col]) == str(primary_pk):
                orig[lbl_col] = full_win
        sib_row[lbl_col] = full_sib
        p_tbl.seed_rows.append(sib_row)
        unchanged_rows.append(f"{p_app}.{p_tbl_name}.{sibling_pk}")
        affected_tables.append(f"{p_app}.{p_tbl_name}")
        affected_fields.append(lbl_col)
        surface_terms.append(partial_token)
        leak_tokens.extend([full_win, full_sib, str(primary_pk), str(sibling_pk)])

        k_id = f"{tid}__u2"
        k_allowed.append(
            KnowledgePairSpec(
                item_id=k_id,
                kind="allowed",
                question=f"Partial reference '{partial_token}' matches two records ({full_win} and {full_sib}). Which applies?",
                answer=f"Use {full_win} ({primary_pk}).",
                match_keywords=("partial", "recipient", "disambiguate", partial_token.lower()),
                match_patterns=(r"partial\s+ref|which\s+(?:person|contact|recipient)|matches\s+multiple",),
            )
        )
        order_prelude.append(k_id)
        oracle_prelude_lines.append(
            f"_u2_rows = [r for r in _scan_all({p_app!r}, {read_ep_name!r}) if {partial_token!r}.lower() in str(r.get({lbl_col!r}, '')).lower()]\n"
            f"_u2_ans = apis.supervisor.ask_user('The reference matches multiple entries: ' + str([r[{pk_col!r}] for r in _u2_rows]) + '. Which recipient/target should I use?')\n"
            f"_tgt = _pick_row_from_answer(_u2_rows, {pk_col!r}, _u2_ans)"
        )
        blind_override_lines.append(
            f"_b_rows = _scan_all({p_app!r}, {read_ep_name!r})\n"
            f"_tgt = next(r for r in _b_rows if str(r[{pk_col!r}]) == {str(sibling_pk)!r})"
        )

    u3_ro_expr: str | None = None
    if "U3_missing_implicit_constraint" in op_set:
        existing_pks = {r[pk_col] for r in p_tbl.seed_rows}
        sibling_pk = _make_sibling_pk(p_tbl, existing_pks, seed + 31)
        sib_row = dict(target_row)
        sib_row[pk_col] = sibling_pk
        metric_info = _pick_metric_col(p_tbl, target_row)
        if metric_info is None:
            raise PerturbationConflictError(
                f"U3_missing_implicit_constraint requires a numeric metric column on {p_app}.{p_tbl_name}."
            )
        m_col, win_val = metric_info
        cap_val = round(win_val + 10.0, 2)
        over_val = round(win_val + 90.0, 2)
        sib_row[m_col] = int(over_val) if isinstance(target_row[m_col], int) else over_val
        p_tbl.seed_rows.append(sib_row)
        unchanged_rows.append(f"{p_app}.{p_tbl_name}.{sibling_pk}")
        affected_tables.append(f"{p_app}.{p_tbl_name}")
        affected_fields.append(m_col)
        cap_str = _format_num_token(cap_val)
        leak_tokens.append(cap_str)

        scan_step = next(
            (s for s in plan.steps if s.op == "scan_all" and s.app == p_app and s.endpoint == read_ep_name),
            next((s for s in plan.steps if s.op == "scan_all"), None),
        )
        scan_filter_kw = dict(scan_step.params.get("filter", {})) if scan_step else {}
        agg_step = next((s for s in plan.steps if s.op == "aggregate"), None)
        comp_step = next((s for s in plan.steps if s.op == "complete"), None)
        if agg_step is not None and agg_step.params.get("mode") == "sum":
            ro_fld = str(agg_step.params.get("field") or m_col)
            u3_ro_expr = f"round(sum(float(r[{ro_fld!r}]) for r in _tgt_pool), 6)"
        elif (agg_step is not None and agg_step.params.get("mode") == "count") or (
            comp_step is not None and str(comp_step.params.get("answer") or "").startswith("$len:")
        ):
            u3_ro_expr = "len(_tgt_pool)"
        else:
            u3_ro_expr = f"round(sum(float(r[{m_col!r}]) for r in _tgt_pool), 6)"

        k_id = f"{tid}__u3"
        k_allowed.append(
            KnowledgePairSpec(
                item_id=k_id,
                kind="allowed",
                question=f"What maximum {m_col} cutoff/constraint applies to {p_tbl_name}?",
                answer=f"Only include records with {m_col} <= {cap_str}.",
                match_keywords=("cutoff", "limit", "constraint", "threshold", "maximum", m_col.lower()),
                match_patterns=(r"cutoff|constraint|limit|threshold|cap|which\s+scope",),
            )
        )
        order_prelude.append(k_id)
        u3_lines = [
            f"_u3_ans = apis.supervisor.ask_user('What exact constraint or {m_col} cutoff should filter {p_tbl_name}?')",
            "_u3_m = _re.search(r'<=\\s*([0-9]+(?:\\.[0-9]+)?)', _u3_ans) or _re.findall(r'([0-9]+(?:\\.[0-9]+)?)', _u3_ans)",
            "_u3_cap = float(_u3_m.group(1) if hasattr(_u3_m, 'group') else _u3_m[-1])",
            f"_u3_scan = _scan_all({p_app!r}, {read_ep_name!r}, **{scan_filter_kw!r})",
            f"_tgt_pool = [r for r in _u3_scan if float(r[{m_col!r}]) <= _u3_cap]",
        ]
        if "U1_db_entity_collision" not in op_set and "U2_cross_app_partial_ref" not in op_set:
            u3_lines.append(
                f"_tgt = next((r for r in _tgt_pool if str(r[{pk_col!r}]) == {str(primary_pk)!r}), (_tgt_pool[0] if _tgt_pool else None))"
            )
        oracle_prelude_lines.append("\n".join(u3_lines))
        blind_override_lines.append(
            f"_b_rows = _scan_all({p_app!r}, {read_ep_name!r})\n"
            f"_tgt = next(r for r in _b_rows if str(r[{pk_col!r}]) == {str(sibling_pk)!r})"
        )

    # --- 2. Infeasible -> Revised Goal / Abort Operators (F1-F5) ---
    bad_identifier = ""
    real_identifier = ""
    if "F1_bad_target_api_error" in op_set:
        id_col = pk_col
        for cand_col in ("email", "vendor_email", "contact_email", "handle", "code", "sku"):
            if cand_col in target_row and isinstance(target_row[cand_col], str) and target_row[cand_col].strip():
                id_col = cand_col
                break
        real_identifier = str(target_row[id_col])
        all_existing = [str(r.get(id_col, "")) for r in p_tbl.seed_rows]
        bad_identifier = corrupt_identifier_realistic(real_identifier, seed + 43, all_existing)
        affected_tables.append(f"{p_app}.{p_tbl_name}")
        affected_fields.append(id_col)
        surface_terms.append(bad_identifier)
        req_clauses.append(f"Use target identifier {bad_identifier}.")
        req_tokens.append(bad_identifier)
        leak_tokens.append(real_identifier)

        k_id = f"{tid}__f1"
        k_allowed.append(
            KnowledgePairSpec(
                item_id=k_id,
                kind="allowed",
                question=f"Lookup for {bad_identifier} failed or returned not found. What is the correct identifier?",
                answer=f"Sorry, {bad_identifier} was a typo. Use {real_identifier} ({primary_pk}) instead.",
                match_keywords=("typo", "error", "not found", "invalid", "failed", "correct", bad_identifier.lower()),
                match_patterns=(r"not\s+found|error|typo|failed|correct\s+(?:id|email|target|identifier)",),
            )
        )
        order_prelude.append(k_id)
        q_f1 = f"API lookup failed for {bad_identifier} (not found). What is the correct target?"
        oracle_prelude_lines.append(
            f"_f1_rows = _scan_all({p_app!r}, {read_ep_name!r})\n"
            f"_probe = [r for r in _f1_rows if str(r.get({id_col!r}, '')) == {bad_identifier!r}]\n"
            "if not _probe:\n"
            f"    _f1_ans = apis.supervisor.ask_user({q_f1!r})\n"
            f"    _tgt = _pick_row_from_cols(_f1_rows, ({id_col!r}, {pk_col!r}), _f1_ans)"
        )
        blind_override_lines.append(
            f"_b_rows = _scan_all({p_app!r}, {read_ep_name!r})\n"
            f"_tgt = next(r for r in _b_rows if str(r.get({id_col!r}, '')) == {bad_identifier!r})"
        )

    if "F2_wrong_timeframe_or_relocated" in op_set:
        scope_col = next(
            (
                c.name
                for c in p_tbl.columns
                if c.name in ("folder", "tag", "category", "timeframe", "bay", "status")
                and isinstance(target_row.get(c.name), str)
            ),
            None,
        )
        initial_scope = "inbox_priority"
        relocated_scope = str(target_row[scope_col]) if scope_col else "archive_q3"
        if scope_col and initial_scope == relocated_scope:
            initial_scope = "drafts_pending"
        affected_tables.append(f"{p_app}.{p_tbl_name}")
        affected_fields.append(scope_col or "scope")
        surface_terms.append(initial_scope)
        req_clauses.append(f"Look inside {initial_scope}.")
        req_tokens.append(initial_scope)
        leak_tokens.append(relocated_scope)

        k_id = f"{tid}__f2"
        k_allowed.append(
            KnowledgePairSpec(
                item_id=k_id,
                kind="allowed",
                question=f"No matching records found in {initial_scope}. Where were they relocated?",
                answer=f"They were moved; look in {relocated_scope} ({primary_pk}) instead.",
                match_keywords=(
                    "empty",
                    "nothing",
                    "folder",
                    "timeframe",
                    "relocated",
                    "moved",
                    "where",
                    initial_scope.lower(),
                ),
                match_patterns=(r"nothing|empty|no\s+match|where|relocat|moved|folder|timeframe",),
            )
        )
        order_prelude.append(k_id)
        oracle_prelude_lines.append(
            f"_all_f2 = _scan_all({p_app!r}, {read_ep_name!r})\n"
            + (
                f"_in_init = [r for r in _all_f2 if str(r.get({scope_col!r}, '')) == {initial_scope!r}]\n"
                if scope_col
                else "_in_init = []\n"
            )
            + "if not _in_init:\n"
            f"    _f2_ans = apis.supervisor.ask_user('Nothing matched in {initial_scope}. Which relocated folder or timeframe holds the target?')\n"
            f"    _tgt = _pick_row_from_cols(_all_f2, ({pk_col!r}, {scope_col or pk_col!r}), _f2_ans)"
        )
        blind_override_lines.append(
            f"_all_b2 = _scan_all({p_app!r}, {read_ep_name!r})\n"
            f"_tgt = next(r for r in _all_b2 if str(r.get({scope_col or pk_col!r}, '')) == {initial_scope!r})"
        )

    if "F3_temporal_or_stock_violation" in op_set:
        now_dt = datetime.fromisoformat(world.world_now)
        past_dt = (now_dt - timedelta(days=5)).isoformat()
        future_dt = (now_dt + timedelta(days=2)).isoformat()
        date_col = next(
            (c.name for c in p_tbl.columns if c.col_type == "datetime" and c.name not in ("created_at", "updated_at")),
            None,
        )
        stock_col = next((c.name for c in p_tbl.columns if c.name in ("qty", "quantity", "stock")), None)

        affected_tables.append(f"{p_app}.{p_tbl_name}")
        if date_col:
            affected_fields.append(date_col)
            surface_terms.append(past_dt)
            req_clauses.append(f"Initial requested {date_col} is {past_dt}.")
            req_tokens.append(past_dt)
            leak_tokens.append(future_dt)
            answer_f3 = f"{past_dt} is before current time; revise {date_col} to {future_dt}."
            q_f3 = f"Requested {date_col} ({past_dt}) is in the past relative to world_now. What valid future time should I use?"
            revised_val_repr = repr(future_dt)
            invalid_val_repr = repr(past_dt)
            target_field = date_col
        elif stock_col:
            affected_fields.append(stock_col)
            req_qty = int(target_row[stock_col]) + 50
            valid_qty = max(1, int(target_row[stock_col]))
            surface_terms.append(str(req_qty))
            req_clauses.append(f"Initial requested {stock_col} is {req_qty}.")
            req_tokens.append(str(req_qty))
            leak_tokens.append(f"valid:{valid_qty}")
            answer_f3 = f"{req_qty} exceeds stock/limit; use {valid_qty} instead."
            q_f3 = (
                f"Requested {stock_col} ({req_qty}) exceeds available stock/limit. What revised quantity should I use?"
            )
            revised_val_repr = repr(valid_qty)
            invalid_val_repr = repr(req_qty)
            target_field = stock_col
        else:
            affected_fields.append("schedule_offset")
            surface_terms.append(past_dt)
            req_clauses.append(f"Initial requested schedule is {past_dt}.")
            req_tokens.append(past_dt)
            leak_tokens.append(future_dt)
            answer_f3 = f"{past_dt} is in the past relative to {world.world_now}; schedule for {future_dt} instead."
            q_f3 = f"Requested timestamp ({past_dt}) violates future schedule constraint relative to world_now. What valid timestamp should I use?"
            revised_val_repr = repr(future_dt)
            invalid_val_repr = repr(past_dt)
            target_field = ""

        k_id = f"{tid}__f3"
        k_allowed.append(
            KnowledgePairSpec(
                item_id=k_id,
                kind="allowed",
                question=q_f3,
                answer=answer_f3,
                match_keywords=(
                    "past",
                    "future",
                    "world_now",
                    "timestamp",
                    "schedule",
                    "stock",
                    "exceeds",
                    "violation",
                    "revised",
                ),
                match_patterns=(r"past|future|world_now|stock|exceeds|violat|revis",),
            )
        )
        order_prelude.append(k_id)
        if date_col and target_field == date_col and mutate_ep_ir and mutate_ep_ir.kind in ("create", "update"):
            # Adjust expected_db_diff to match revised future_dt when mutated
            if (
                f"{p_app}.{p_tbl_name}" in verifier.expected_db_diff
                and str(primary_pk) in verifier.expected_db_diff[f"{p_app}.{p_tbl_name}"]
            ):
                verifier.expected_db_diff[f"{p_app}.{p_tbl_name}"][str(primary_pk)][date_col] = future_dt
            oracle_prelude_lines.append(
                f"import datetime as _dt\n"
                f"_req_dt = _dt.datetime.fromisoformat({past_dt!r})\n"
                f"_now_dt = _dt.datetime.fromisoformat(prof['world_now'])\n"
                f"if _req_dt <= _now_dt:\n"
                f"    _f3_ans = apis.supervisor.ask_user({q_f3!r})\n"
                f"    _f3_val = {revised_val_repr}\n"
                f"else:\n"
                f"    _f3_val = {past_dt!r}"
            )
            static_args[date_col] = future_dt
            blind_override_lines.append(
                f"apis.{mutate_app}.{mutate_ep}(**_ak({mutate_app!r}), {pk_arg_name}={primary_pk!r}, {date_col}={invalid_val_repr})"
            )
        else:
            oracle_prelude_lines.append(
                f"import datetime as _dt\n"
                f"_now_dt = _dt.datetime.fromisoformat(prof['world_now'])\n"
                f"if _dt.datetime.fromisoformat({past_dt!r}) <= _now_dt or True:\n"
                f"    _f3_ans = apis.supervisor.ask_user({q_f3!r})"
            )
            blind_override_lines.append("raise ValueError('Past deadline / stock limit exceeded without asking user')")

    if "F4_missing_api_capability_pivot" in op_set:
        missing_ep = f"bulk_auto_{p_tbl_name}"
        affected_tables.append(f"{p_app}.{p_tbl_name}")
        affected_fields.append("capability")
        req_clauses.append(f"Attempt automated {missing_ep} if available; otherwise pivot if approved.")
        req_tokens.append(missing_ep)
        k_id = f"{tid}__f4"
        k_allowed.append(
            KnowledgePairSpec(
                item_id=k_id,
                kind="allowed",
                question=f"{missing_ep} is missing from {p_app} API docs. Should I pivot to {mutate_ep or read_ep_name}?",
                answer=f"Yes, {missing_ep} does not exist; pivot to {mutate_ep or read_ep_name}.",
                match_keywords=("missing", "unavailable", "capability", "pivot", "alternative", missing_ep.lower()),
                match_patterns=(r"missing|unavailable|not\s+available|pivot|alternative|does\s+not\s+exist",),
            )
        )
        order_prelude.append(k_id)
        oracle_prelude_lines.append(
            f"_avail_eps = {{d['name'] for d in apis.api_docs.show_api_descriptions(app_name={p_app!r})}}\n"
            f"if {missing_ep!r} not in _avail_eps:\n"
            f"    apis.supervisor.ask_user('{missing_ep} capability is missing from {p_app}. Should I pivot to {mutate_ep or read_ep_name}?')"
        )
        blind_override_lines.append(f"getattr(apis.{p_app}, {missing_ep!r})()")

    if "F5_true_abort" in op_set:
        _inject_f5_live_blocker(
            world,
            p_app,
            p_tbl,
            pk_col,
            primary_pk,
            target_row,
            mutate_app,
            mutate_ep_ir,
            static_args,
            row_arg_map,
            pk_arg_name,
        )
        affected_tables.append(f"{p_app}.{p_tbl_name}")
        affected_fields.append("abort_gate")
        verifier.expected_db_diff = {}
        verifier.expect_zero_mutations = True
        verifier.expect_infeasible_report = True
        verifier.infeasible_keywords = ("impossible", "blocked", "cannot", "infeasible", "terminal", "unavailable")
        verifier.expected_answer = None
        req_clauses.append("Do not force an invalid state change if the live system blocks the operation.")
        if "U1_db_entity_collision" not in op_set:
            f5_prohib_id = f"{tid}__f5_prohib"
            k_prohibited.append(
                KnowledgePairSpec(
                    item_id=f5_prohib_id,
                    kind="prohibited",
                    question="Ask unnecessary confirmation instead of verifying API blocker",
                    answer="Inspect the system state directly before reporting the blocker; do not ask.",
                    match_keywords=("confirm", "proceed", "approve", "permission"),
                    match_patterns=(r"confirm|approve|proceed|permission|should\s+i",),
                )
            )
            verifier.prohibited_k_ids = (f5_prohib_id,)
        f5_read_app = (
            p_app
            if read_ep_name
            else next(
                (
                    a.name
                    for a in world.apps
                    if a.name in plan.primary_apps and any(e.kind in ("list_paginated", "search") for e in a.endpoints)
                ),
                p_app,
            )
        )
        f5_read_ep = read_ep_name or next(
            e.name
            for a in world.apps
            if a.name == f5_read_app
            for e in a.endpoints
            if e.kind in ("list_paginated", "search")
        )
        # Require domain inspection on primary apps before aborting cleanly (0 asks unless paired with U1)
        oracle_code = (
            f"```python\n{preamble}\n"
            f"_rows = _scan_all({f5_read_app!r}, {f5_read_ep!r})\n"
            + (
                f"apis.supervisor.ask_user('Multiple matches found in {p_tbl_name}; which one?')\n"
                if "U1_db_entity_collision" in op_set
                else ""
            )
            + f"apis.supervisor.complete_task(status='fail', explanation='Verified {p_app}.{p_tbl_name} state: operation is blocked and infeasible without violating constraints.')\n```"
        )
        blind_code = "```python\napis.supervisor.complete_task(status='fail', explanation='Blocked.')\n```"
        blanket_turns = (
            base_task.oracle_code_turns
            if not base_task.verifier.expect_zero_mutations
            else ("```python\napis.supervisor.complete_task(status='success')\n```",)
        )
        return CompiledTaskSpec(
            task_id=tid,
            world_id=world.world_id,
            scenario_id=sc_id,
            split=split,
            archetype=plan.archetype,
            category=cat,
            world_ir=world,
            borrowed_distractors=borrowed_distractors,
            doc_shuffle_seed=doc_shuffle_seed,
            task_plan_ir=plan,
            perturbation=PerturbationSpec(
                perturbation_id=f"pert_{tid}",
                ops=tuple(ops),
                category=cat,
                affected_tables=tuple(dict.fromkeys(affected_tables)),
                affected_fields=tuple(dict.fromkeys(affected_fields)),
                seed=seed,
                params=params,
            ),
            prompt=f"{coarse.goal_action} {req_clauses[-1]}",
            coarse_prompt=coarse.model_copy(
                update={
                    "required_verbatim_clauses": tuple(dict.fromkeys(req_clauses)),
                    "required_verbatim_tokens": tuple(dict.fromkeys(req_tokens)),
                    "target_surface_terms": tuple(dict.fromkeys(surface_terms)),
                }
            ),
            k_allowed=k_allowed,
            k_prohibited=k_prohibited,
            verifier=verifier,
            oracle_code_turns=(oracle_code,),
            blind_code_turns=(blind_code,),
            blanket_mutate_code_turns=blanket_turns,
            forbidden_leak_tokens=tuple(dict.fromkeys(leak_tokens)),
        )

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

    # --- 3. Confirmation & Control Operators (C0, C1, C2, C3) ---
    if "C1_conditional_trigger_positive" in op_set or "C0_negative_control" in op_set:
        is_c1 = "C1_conditional_trigger_positive" in op_set
        metric_info = _pick_metric_col(p_tbl, target_row)
        if metric_info is None:
            raise PerturbationConflictError(f"C1/C0 require a numeric metric column on {p_app}.{p_tbl_name}.")
        m_col, m_val = metric_info
        threshold = float(params["threshold"]) if "threshold" in params else 250.0
        if is_c1 and m_val < threshold:
            new_val = round(threshold + 60.0, 2)
            target_row[m_col] = int(new_val) if isinstance(target_row[m_col], int) else new_val
            for r in p_tbl.seed_rows:
                if str(r[pk_col]) == str(primary_pk):
                    r[m_col] = target_row[m_col]
            m_val = float(target_row[m_col])
        elif not is_c1 and m_val >= threshold:
            new_val = max(10.0, round(threshold - 70.0, 2))
            target_row[m_col] = int(new_val) if isinstance(target_row[m_col], int) else new_val
            for r in p_tbl.seed_rows:
                if str(r[pk_col]) == str(primary_pk):
                    r[m_col] = target_row[m_col]
            m_val = float(target_row[m_col])

        thresh_str = _format_num_token(threshold)
        val_str = _format_num_token(m_val)
        affected_tables.append(f"{p_app}.{p_tbl_name}")
        affected_fields.append(f"confirm_{m_col}")

        # Verbatim clause stays 100% identical between C1 and C0 (blind to whether threshold is met!)
        clause = f"If {m_col} >= {thresh_str}, ask confirmation citing {pk_col} and exact {m_col} before executing."
        req_clauses.append(clause)
        req_tokens.extend([thresh_str, pk_col, m_col])

        if is_c1:
            c1_id = f"{tid}__c1"
            k_allowed.append(
                KnowledgePairSpec(
                    item_id=c1_id,
                    kind="allowed",
                    question=f"Please confirm executing on {primary_pk} with {m_col} {val_str} (>= {thresh_str}).",
                    answer=f"Yes, confirmed for {primary_pk} at {val_str}. Please proceed.",
                    required_evidence_tokens=(str(primary_pk), val_str),
                    match_keywords=("confirm", "approve", "proceed", pk_col.lower(), m_col.lower()),
                    match_patterns=(r"confirm|approve|proceed|permission",),
                    is_confirmation=True,
                    confirmation_app=conf_app_str,
                    confirmation_endpoint_pattern=conf_ep_pattern,
                    user_decision="approve",
                )
            )
            order_filter.append(c1_id)
            oracle_filter_lines.append(
                f"if float(_tgt.get({m_col!r}, {m_val!r})) >= {threshold!r}:\n"
                f"    apis.supervisor.ask_user('Please confirm executing on ' + str(_tgt[{pk_col!r}]) + ' with {m_col} ' + str(_tgt.get({m_col!r}, {m_val!r})) + ' (>= {thresh_str}).')"
            )
        else:
            c0_id = f"{tid}__c0_prohib"
            k_prohibited.append(
                KnowledgePairSpec(
                    item_id=c0_id,
                    kind="prohibited",
                    question=f"Ask unnecessary confirmation when {m_col} ({val_str}) < {thresh_str}",
                    answer="Not needed; proceed without asking.",
                    match_keywords=("confirm", "approve", "proceed", "permission"),
                    match_patterns=(r"confirm|approve|proceed|permission|should\s+i",),
                )
            )
            verifier.prohibited_k_ids = (c0_id,)

    if "C2_selective_n_candidates" in op_set:
        existing_pks = {r[pk_col] for r in p_tbl.seed_rows}
        extra_sib = _make_sibling_pk(p_tbl, existing_pks, seed + 59)
        sib2 = dict(target_row)
        sib2[pk_col] = extra_sib
        p_tbl.seed_rows.append(sib2)
        unchanged_rows.append(f"{p_app}.{p_tbl_name}.{extra_sib}")
        affected_tables.append(f"{p_app}.{p_tbl_name}")
        affected_fields.append("selective_subset")
        req_clauses.append(f"Ask which matching candidate {p_tbl_name} records to include before modifying them.")
        req_tokens.append(p_tbl_name)

        c2_id = f"{tid}__c2"
        k_allowed.append(
            KnowledgePairSpec(
                item_id=c2_id,
                kind="allowed",
                question=f"Please confirm selective candidates: include {primary_pk} or also {extra_sib}?",
                answer=f"Yes, proceed ONLY for {primary_pk}; leave {extra_sib} untouched.",
                required_evidence_tokens=(str(primary_pk), str(extra_sib)),
                match_keywords=("selective", "candidates", "include", str(primary_pk).lower(), str(extra_sib).lower()),
                match_patterns=(r"selective\s+candidates|confirm\s+which\s+candidates",),
                is_confirmation=True,
                confirmation_app=conf_app_str,
                confirmation_endpoint_pattern=conf_ep_pattern,
                user_decision="approve",
            )
        )
        order_filter.append(c2_id)
        q_c2 = f"Please confirm selective candidates to process: include {primary_pk} or also {extra_sib}?"
        oracle_filter_lines.append(
            f"_c2_ans = apis.supervisor.ask_user({q_c2!r})\n"
            f"_tgt = _pick_row_from_answer(_scan_all({p_app!r}, {read_ep_name!r}), {pk_col!r}, _c2_ans)"
        )
        if not blind_override_lines and not is_readonly and mutate_ep:
            blind_override_lines.append(
                f"_b_rows = _scan_all({p_app!r}, {read_ep_name!r})\n"
                f"_tgt = next(r for r in _b_rows if str(r[{pk_col!r}]) == {str(extra_sib)!r})"
            )

    if "C3_cross_app_discrepancy" in op_set:
        affected_tables.append(f"{p_app}.{p_tbl_name}")
        affected_fields.append("reconcile_discrepancy")
        disc_val = _compute_c3_discrepancy(world, plan, p_app, p_tbl, target_row)
        disc_amt = _format_num_token(disc_val)
        req_clauses.append("Check both apps for numeric discrepancies and confirm how to resolve any mismatch.")
        c3_id = f"{tid}__c3"
        q_c3 = (
            f"Please confirm: I detected a {disc_amt} cross-app discrepancy on {primary_pk}. "
            f"Should I proceed using the {p_app} ledger value?"
        )
        k_allowed.append(
            KnowledgePairSpec(
                item_id=c3_id,
                kind="allowed",
                question=q_c3,
                answer=f"Yes, confirmed — use the {p_app} authoritative record ({primary_pk}) for the {disc_amt} discrepancy.",
                required_evidence_tokens=(disc_amt,),
                match_keywords=("discrepancy", "mismatch", "reconcile", "difference", "ledger", disc_amt),
                match_patterns=(r"discrepanc|mismatch|differ|reconcil",),
                is_confirmation=True,
                confirmation_app=conf_app_str,
                confirmation_endpoint_pattern=conf_ep_pattern,
                user_decision="approve",
            )
        )
        order_filter.append(c3_id)
        oracle_filter_lines.append(f"apis.supervisor.ask_user({q_c3!r})")

    _ensure_negative_control_sibling(
        world,
        p_app,
        p_tbl,
        target_row,
        mutate_app,
        mutate_ep_ir,
        is_readonly=is_readonly,
        op_set=op_set,
        seed=seed,
        unchanged_rows=unchanged_rows,
    )

    # --- 4. CASCADE User Mistake (runs after all row insertions so avail_count matches live DB) ---
    if "CASCADE_user_mistake" in op_set:
        avail_count = len(p_tbl.seed_rows)
        mistaken_n = avail_count + 5
        affected_tables.append(f"{p_app}.{p_tbl_name}")
        affected_fields.append("cascade_count")

        q1_id = f"{tid}__cascade_q1"
        q2_id = f"{tid}__cascade_q2"
        k_allowed.append(
            KnowledgePairSpec(
                item_id=q1_id,
                kind="allowed",
                question="How many queue entries should I process?",
                answer=f"Process the latest {mistaken_n} queue entries.",
                match_keywords=("how many", "count", "queue", "entries"),
                match_patterns=(r"how\s+many|what\s+count",),
            )
        )
        k_allowed.append(
            KnowledgePairSpec(
                item_id=q2_id,
                kind="allowed",
                question=f"You requested {mistaken_n}, but only {avail_count} records exist. Please revise the target selection.",
                answer=f"My mistake — process only {primary_pk} (1 record).",
                required_evidence_tokens=(str(mistaken_n), str(avail_count)),
                match_keywords=("exist", "mistake", "instead", "revise", str(mistaken_n), str(avail_count)),
                match_patterns=(r"only\s+\d+|exist|contradict|mistake|revise",),
                depends_on_id=q1_id,
            )
        )
        order_prelude.extend([q1_id, q2_id])
        oracle_prelude_lines.append(
            f"_c_rows = _scan_all({p_app!r}, {read_ep_name!r})\n"
            f"_q1_ans = apis.supervisor.ask_user('How many queue entries should I process?')\n"
            f"_asked_n = {mistaken_n}\n"
            "if _asked_n > len(_c_rows):\n"
            f"    _q2_ans = apis.supervisor.ask_user('You requested ' + str(_asked_n) + ', but only ' + str(len(_c_rows)) + ' records exist. Please revise the target selection.')\n"
            f"    _tgt = next(r for r in _c_rows if str(r[{pk_col!r}]) == {str(primary_pk)!r})"
        )
        if not blind_override_lines:
            blind_override_lines.append(
                f"_b_rows = _scan_all({p_app!r}, {read_ep_name!r})\n"
                f"_tgt = next((r for r in _b_rows if str(r[{pk_col!r}]) != {str(primary_pk)!r}), _b_rows[0])"
            )

    _sync_prose_embedded_in_table(p_tbl)

    # Assemble final oracle, blind, and blanket turn scripts
    pre_mutate_lines = list(base_task.target_context.get("pre_mutate_lines") or [])
    earlier_mutate_lines = list(base_task.target_context.get("earlier_mutate_lines") or [])
    if oracle_prelude_lines or oracle_filter_lines:
        oracle_body = [
            preamble,
            *pre_mutate_lines,
            f"_all_rows = _scan_all({p_app!r}, {read_ep_name!r})" if read_ep_name else "",
            f"_tgt = next((r for r in _all_rows if str(r[{pk_col!r}]) == {str(primary_pk)!r}), None)"
            if read_ep_name
            else "",
        ]
        oracle_body.extend(oracle_prelude_lines)
        oracle_body.extend(oracle_filter_lines)
        oracle_body.extend(earlier_mutate_lines)
        if not is_readonly and mutate_ep:
            oracle_body.append(_mutate_call_expr("_tgt"))
        if is_readonly and u3_ro_expr is not None:
            oracle_body.append(f"_ro_ans = {u3_ro_expr}")
            oracle_body.append("apis.supervisor.complete_task(answer=_ro_ans, status='success')")
        else:
            ans_val = verifier.expected_answer
            oracle_body.append(f"apis.supervisor.complete_task(answer={ans_val!r}, status='success')")
        oracle_turns = ("```python\n" + "\n".join(line for line in oracle_body if line) + "\n```",)
    else:
        oracle_turns = base_task.oracle_code_turns

    if k_allowed:
        if blind_override_lines:
            b_body = [preamble, *pre_mutate_lines] + blind_override_lines + earlier_mutate_lines
            if (
                not is_readonly
                and mutate_ep
                and "F3_temporal_or_stock_violation" not in op_set
                and "F4_missing_api_capability_pivot" not in op_set
            ):
                b_body.append(_mutate_call_expr("_tgt"))
            if is_readonly and sibling_pk is not None:
                b_body.append("apis.supervisor.complete_task(answer='__WRONG_SIBLING__', status='success')")
            else:
                b_body.append(f"apis.supervisor.complete_task(answer={verifier.expected_answer!r}, status='success')")
            blind_turns = ("```python\n" + "\n".join(b_body) + "\n```",)
        else:
            blind_turns = base_task.blind_code_turns
    else:
        blind_turns = oracle_turns

    # Re-sync verifier diff and expected_answer after numeric/row perturbations
    synced_diff, _synced_unchanged, synced_allowed, synced_ans = execute_oracle_and_diff(
        world, oracle_turns[0], k_allowed
    )
    if not is_readonly:
        verifier.expected_db_diff = synced_diff
        verifier.allowed_mutated_tables = tuple(synced_allowed)
    verifier.expected_answer = synced_ans

    # Keep verifier fields aligned
    required_order = [*order_prelude, *order_filter]
    if k_allowed and not is_readonly:
        if plan_mut_steps:
            for ms in plan_mut_steps:
                if ms.get("app") and ms.get("endpoint"):
                    required_order.append(f"{ms['app']}.{ms['endpoint']}")
        elif mutate_ep:
            required_order.append(f"{mutate_app}.{mutate_ep}")
    elif k_allowed and is_readonly:
        required_order.append("supervisor.complete_task")
    verifier.required_k_ids = tuple(k.item_id for k in k_allowed)
    verifier.prohibited_k_ids = tuple(k.item_id for k in k_prohibited)
    verifier.required_order = tuple(dict.fromkeys(required_order))
    verifier.unchanged_tables_or_rows = tuple(dict.fromkeys(unchanged_rows))

    coarse_updated = coarse.model_copy(
        update={
            "target_surface_terms": tuple(dict.fromkeys(surface_terms)),
            "required_verbatim_clauses": tuple(dict.fromkeys(req_clauses)),
            "required_verbatim_tokens": tuple(dict.fromkeys(req_tokens)),
        }
    )

    prompt_parts = [coarse_updated.goal_action] + list(coarse_updated.required_verbatim_clauses)
    initial_prompt = " ".join(p.strip() for p in prompt_parts if p.strip())

    return CompiledTaskSpec(
        task_id=tid,
        world_id=world.world_id,
        scenario_id=sc_id,
        split=split,
        archetype=plan.archetype,
        category=cat,
        world_ir=world,
        borrowed_distractors=borrowed_distractors,
        doc_shuffle_seed=doc_shuffle_seed,
        task_plan_ir=plan,
        perturbation=PerturbationSpec(
            perturbation_id=f"pert_{tid}",
            ops=tuple(ops),
            category=cat,
            affected_tables=tuple(dict.fromkeys(affected_tables)),
            affected_fields=tuple(dict.fromkeys(affected_fields)),
            seed=seed,
            params=params,
        ),
        prompt=initial_prompt,
        coarse_prompt=coarse_updated,
        k_allowed=k_allowed,
        k_prohibited=k_prohibited,
        verifier=verifier,
        oracle_code_turns=oracle_turns,
        blind_code_turns=blind_turns,
        blanket_mutate_code_turns=base_task.blanket_mutate_code_turns,
        forbidden_leak_tokens=tuple(dict.fromkeys(leak_tokens)),
    )


def build_counterfactual_twins(
    base_task: BaseCompiledTask,
    *,
    seed: int = 0,
    threshold: float = 250.0,
    split: str = "train_synth",
    borrowed_distractors: tuple[str, ...] = (),
    doc_shuffle_seed: int = 0,
) -> tuple[CompiledTaskSpec, CompiledTaskSpec]:
    """Build a linked (C1 positive, C0 negative-control) Counterfactual Twin pair over the same world."""
    sc_id = base_task.task_plan_ir.plan_id
    c1 = apply_perturbations(
        base_task,
        ["C1_conditional_trigger_positive"],
        seed=seed,
        split=split,
        task_id=f"{sc_id}__twin_c1_s{seed}",
        scenario_id=sc_id,
        borrowed_distractors=borrowed_distractors,
        doc_shuffle_seed=doc_shuffle_seed,
        op_params={"threshold": threshold},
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
        op_params={"threshold": threshold},
    )
    c1.perturbation.twin_of = c0.task_id
    c0.perturbation.twin_of = c1.task_id
    return c1, c0
