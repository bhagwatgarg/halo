"""Deterministic AppWorld-UL perturbation engine (U1-U3, F1-F5, C0-C3, CASCADE, Counterfactual Twins)."""

import random
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import Any

from projects.appworld_ul.compiler.schema import (
    CompiledTaskSpec,
    EndpointIR,
    KnowledgePairSpec,
    PerturbationOp,
    PerturbationSpec,
    TableIR,
    TaskCategory,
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
        parts = [f"**_ak({mutate_app!r})"]
        for k, v in eff_static.items():
            parts.append(f"{k}={v!r}")
        for ep_arg, r_col in row_arg_map.items():
            parts.append(f"{ep_arg}={row_var}[{r_col!r}]")
        if pk_arg_name not in row_arg_map:
            parts.append(f"{pk_arg_name}={row_var}[{pk_col!r}]")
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
            f"_tgt = next(r for r in _u1_rows if str(r[{pk_col!r}]) in _u1_ans)"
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
            f"_tgt = next(r for r in _u2_rows if str(r[{pk_col!r}]) in _u2_ans)"
        )
        blind_override_lines.append(
            f"_b_rows = _scan_all({p_app!r}, {read_ep_name!r})\n"
            f"_tgt = next(r for r in _b_rows if str(r[{pk_col!r}]) == {str(sibling_pk)!r})"
        )

    if "U3_missing_implicit_constraint" in op_set:
        existing_pks = {r[pk_col] for r in p_tbl.seed_rows}
        sibling_pk = _make_sibling_pk(p_tbl, existing_pks, seed + 31)
        sib_row = dict(target_row)
        sib_row[pk_col] = sibling_pk
        metric_info = _pick_metric_col(p_tbl, target_row)
        if metric_info:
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
            oracle_prelude_lines.append(
                f"_u3_ans = apis.supervisor.ask_user('What exact constraint or {m_col} cutoff should filter {p_tbl_name}?')\n"
                f"_tgt_pool = [r for r in _scan_all({p_app!r}, {read_ep_name!r}) if float(r[{m_col!r}]) <= {cap_val!r}]\n"
                f"_tgt = next(r for r in _tgt_pool if str(r[{pk_col!r}]) == {str(primary_pk)!r})"
            )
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
            f"    _tgt = next(r for r in _f1_rows if str(r.get({id_col!r}, '')) in _f1_ans or str(r[{pk_col!r}]) in _f1_ans)"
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
            f"    _tgt = next(r for r in _all_f2 if str(r[{pk_col!r}]) in _f2_ans or (str(r.get({scope_col or pk_col!r}, '')) in _f2_ans and str(r[{pk_col!r}]) == {str(primary_pk)!r}))"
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
        # Require domain inspection before aborting cleanly (0 asks unless paired with U1)
        oracle_code = (
            f"```python\n{preamble}\n"
            f"_rows = _scan_all({p_app!r}, {read_ep_name!r})\n"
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

    # --- 3. Confirmation & Control Operators (C0, C1, C2, C3) ---
    if "C1_conditional_trigger_positive" in op_set or "C0_negative_control" in op_set:
        is_c1 = "C1_conditional_trigger_positive" in op_set
        metric_info = _pick_metric_col(p_tbl, target_row)
        m_col, m_val = metric_info if metric_info else ("amount", 300.0)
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
                    confirmation_app=mutate_app,
                    confirmation_endpoint_pattern=mutate_ep or ".*",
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
                    match_keywords=("confirm", "approve", "proceed", "permission", str(primary_pk).lower()),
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
                confirmation_app=mutate_app,
                confirmation_endpoint_pattern=mutate_ep or ".*",
                user_decision="approve",
            )
        )
        order_filter.append(c2_id)
        q_c2 = f"Please confirm selective candidates to process: include {primary_pk} or also {extra_sib}?"
        oracle_filter_lines.append(
            f"_c2_ans = apis.supervisor.ask_user({q_c2!r})\n"
            f"_tgt = next(r for r in _scan_all({p_app!r}, {read_ep_name!r}) if str(r[{pk_col!r}]) in _c2_ans)"
        )
        if not blind_override_lines and not is_readonly and mutate_ep:
            blind_override_lines.append(
                f"_b_rows = _scan_all({p_app!r}, {read_ep_name!r})\n"
                f"_tgt = next(r for r in _b_rows if str(r[{pk_col!r}]) == {str(extra_sib)!r})"
            )

    if "C3_cross_app_discrepancy" in op_set:
        affected_tables.append(f"{p_app}.{p_tbl_name}")
        affected_fields.append("reconcile_discrepancy")
        disc_amt = 140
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
                required_evidence_tokens=(str(disc_amt),),
                match_keywords=("discrepancy", "mismatch", "reconcile", "difference", "ledger", str(disc_amt)),
                match_patterns=(r"discrepanc|mismatch|differ|reconcil",),
                is_confirmation=True,
                confirmation_app=mutate_app,
                confirmation_endpoint_pattern=mutate_ep or ".*",
                user_decision="approve",
            )
        )
        order_filter.append(c3_id)
        oracle_filter_lines.append(f"apis.supervisor.ask_user({q_c3!r})")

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

    # Assemble final oracle, blind, and blanket turn scripts
    pre_mutate_lines = list(base_task.target_context.get("pre_mutate_lines") or [])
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
        if not is_readonly and mutate_ep:
            oracle_body.append(_mutate_call_expr("_tgt"))
        ans_val = verifier.expected_answer
        oracle_body.append(f"apis.supervisor.complete_task(answer={ans_val!r}, status='success')")
        oracle_turns = ("```python\n" + "\n".join(line for line in oracle_body if line) + "\n```",)
    else:
        oracle_turns = base_task.oracle_code_turns

    if k_allowed:
        if blind_override_lines:
            b_body = [preamble, *pre_mutate_lines] + blind_override_lines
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

    # Re-sync verifier diff after numeric/row perturbations so deltas & updated values match 100%
    if not is_readonly:
        synced_diff, _synced_unchanged, synced_allowed, synced_ans = execute_oracle_and_diff(
            world, oracle_turns[0], k_allowed
        )
        verifier.expected_db_diff = synced_diff
        verifier.allowed_mutated_tables = tuple(synced_allowed)
        verifier.expected_answer = synced_ans

    # Keep verifier fields aligned
    required_order = [*order_prelude, *order_filter]
    if k_allowed and mutate_ep and not is_readonly:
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
