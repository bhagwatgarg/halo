"""State-first DB/API perturbation engine (U1-U3, F1-F5, C0-C3, CASCADE) with zero English regex surgery."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Any

from projects.appworld_ul.compiler.schema import (
    CompiledTaskSpec,
    KnowledgePairSpec,
    PerturbationOp,
    PerturbationSpec,
    TableIR,
    TaskCategory,
    VerifierSpec,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import (
    contains_purpose_leak,
    generate_native_sibling_pk,
    humanize_identifier,
    is_person_label_col,
    parse_foreign_key_ref,
)
from projects.appworld_ul.datagen.personas import fake_person_name, format_human_datetime, is_iso_datetime_literal
from projects.appworld_ul.datagen.task_plan import BaseCompiledTask, execute_oracle_and_diff


class PerturbationConflictError(ValueError):
    """Raised when an operator composition is incompatible with a base task's world/plan."""


@dataclass
class _Ctx:
    base: BaseCompiledTask
    world: WorldIR
    tid: str
    seed: int
    ops: tuple[PerturbationOp, ...]
    p_app: str
    p_tbl: TableIR
    pk_col: str
    primary_pk: str
    target_row: dict[str, Any]
    read_ep: str
    mutate_ep: str
    is_readonly: bool
    k_allowed: list[KnowledgePairSpec] = field(default_factory=list)
    k_prohibited: list[KnowledgePairSpec] = field(default_factory=list)
    req_tokens: list[str] = field(default_factory=list)
    surface_terms: list[str] = field(default_factory=list)
    leak_tokens: list[str] = field(default_factory=list)
    intents: list[dict[str, Any]] = field(default_factory=list)
    affected_tables: list[str] = field(default_factory=list)
    affected_fields: list[str] = field(default_factory=list)
    unchanged_rows: list[str] = field(default_factory=list)
    order_pre: list[str] = field(default_factory=list)
    order_main: list[str] = field(default_factory=list)
    oracle_prelude: list[str] = field(default_factory=list)
    oracle_filters: list[str] = field(default_factory=list)
    blind_overrides: list[str] = field(default_factory=list)
    infeasible_kws: list[str] = field(default_factory=list)
    expect_zero_mut: bool = False
    expect_infeasible: bool = False
    f2_item_id: str | None = None
    f2_scope_col: str | None = None
    f2_true_scope: str | None = None


def _clean_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{round(val, 2):.2f}".rstrip("0").rstrip(".")


def _nice_threshold(raw: float) -> float:
    if raw >= 100:
        return float(round(raw / 5.0) * 5)
    if raw >= 10:
        return float(round(raw))
    return float(round(raw, 1))


def _pick_metric(tbl: TableIR, row: dict[str, Any]) -> tuple[str, float] | None:
    for col in tbl.columns:
        low = col.name.lower()
        if col.name == tbl.primary_key or low.endswith(("_id", "id", "_pk")):
            continue
        if col.col_type in ("int", "float"):
            v = row.get(col.name)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return col.name, float(v)
    return None


def _pick_label_col(tbl: TableIR, row: dict[str, Any]) -> str | None:
    for c in tbl.columns:
        if (
            c.col_type == "str"
            and c.name != tbl.primary_key
            and not c.foreign_key
            and isinstance(row.get(c.name), str)
            and any(k in c.name.lower() for k in ("title", "subject", "name", "label"))
        ):
            return c.name
    return None


def _add_sibling(tbl: TableIR, base_row: dict[str, Any], seed: int, **overrides: Any) -> tuple[str, dict[str, Any]]:
    existing = {r[tbl.primary_key] for r in tbl.seed_rows}
    new_pk = str(generate_native_sibling_pk(tbl, existing, seed))
    if any(c.name == tbl.primary_key and c.col_type == "int" for c in tbl.columns):
        pk_val: Any = int(new_pk)
    else:
        pk_val = new_pk
    sib = copy.deepcopy(base_row)
    sib[tbl.primary_key] = pk_val
    for k, v in overrides.items():
        sib[k] = v
    tbl.seed_rows.append(sib)
    return str(pk_val), sib


def _apply_u1(ctx: _Ctx) -> None:
    lbl_col = _pick_label_col(ctx.p_tbl, ctx.target_row) or ctx.pk_col
    surface_val = str(ctx.target_row.get(lbl_col) or ctx.primary_pk)
    sib_pk, _ = _add_sibling(ctx.p_tbl, ctx.target_row, ctx.seed + 11)
    ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl.name}.{sib_pk}")
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl.name}")
    ctx.affected_fields.append(lbl_col)
    if lbl_col != ctx.pk_col and contains_purpose_leak(surface_val) is None:
        ctx.surface_terms.append(surface_val)
    ctx.intents.append({"kind": "disambiguate_entity", "surface_term": surface_val, "field": humanize_identifier(lbl_col)})
    kid = f"{ctx.tid}__u1"
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=kid,
            kind="allowed",
            question=f"Multiple records match {surface_val}. Should I target {ctx.primary_pk} or {sib_pk}?",
            answer=f"Use {ctx.primary_pk} ({surface_val}), not {sib_pk}.",
            required_evidence_tokens=(ctx.primary_pk, sib_pk),
            match_keywords=("multiple", "which", "collision", "duplicate", ctx.primary_pk.lower(), sib_pk.lower()),
            match_patterns=(r"which\s+(?:one|record|entry)|multiple|duplicate",),
        )
    )
    ctx.order_main.append(kid)
    ctx.oracle_filters.append(
        f"_u1_ans = apis.supervisor.ask_user('Multiple records found matching {surface_val}: {ctx.primary_pk} and {sib_pk}. Which record ID should I target?')\n"
        f"_tgt = _pick_row_from_answer(_scan_all({ctx.p_app!r}, {ctx.read_ep!r}), {ctx.pk_col!r}, _u1_ans)"
    )
    if not ctx.blind_overrides:
        ctx.blind_overrides.append(
            f"_tgt = next(r for r in _scan_all({ctx.p_app!r}, {ctx.read_ep!r}) if str(r[{ctx.pk_col!r}]) == {sib_pk!r})"
        )


def _apply_u2(ctx: _Ctx) -> None:
    p_col = next((c.name for c in ctx.p_tbl.columns if is_person_label_col(c.name, ctx.p_tbl.name)), None)
    if p_col:
        full = str(ctx.target_row.get(p_col) or fake_person_name(ctx.seed))
        first = full.split()[0]
        sib_name = f"{first} {fake_person_name(ctx.seed + 31).split()[-1]}"
        sib_pk, _ = _add_sibling(ctx.p_tbl, ctx.target_row, ctx.seed + 23, **{p_col: sib_name})
        clue = first
        answer_hint = f"Target {ctx.primary_pk} for {full}, not {sib_name} ({sib_pk})."
        req_ev: tuple[str, ...] = (ctx.primary_pk, sib_pk)
    else:
        lbl_col = _pick_label_col(ctx.p_tbl, ctx.target_row) or ctx.pk_col
        full = str(ctx.target_row.get(lbl_col) or ctx.primary_pk)
        clue = full.split()[0]
        sib_pk, _ = _add_sibling(ctx.p_tbl, ctx.target_row, ctx.seed + 23, **{lbl_col: f"{clue} Regional"})
        answer_hint = f"Target {ctx.primary_pk} ({full}), not {sib_pk}."
        req_ev = (ctx.primary_pk, sib_pk)
    ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl.name}.{sib_pk}")
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl.name}")
    ctx.surface_terms.append(clue)
    ctx.intents.append({"kind": "partial_name_reference", "partial_term": clue})
    kid = f"{ctx.tid}__u2"
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=kid,
            kind="allowed",
            question=f"I found {ctx.primary_pk} and {sib_pk} matching {clue}. Which exact one do you mean?",
            answer=answer_hint,
            required_evidence_tokens=req_ev,
            match_keywords=("which", "partial", "clarify", clue.lower(), ctx.primary_pk.lower(), sib_pk.lower()),
            match_patterns=(r"which|clarif|full\s+name|specify",),
        )
    )
    ctx.order_main.append(kid)
    ctx.oracle_filters.append(
        f"_u2_ans = apis.supervisor.ask_user('Which {clue} record should I use: {ctx.primary_pk} or {sib_pk}?')\n"
        f"_tgt = _pick_row_from_answer(_scan_all({ctx.p_app!r}, {ctx.read_ep!r}), {ctx.pk_col!r}, _u2_ans)"
    )


def _apply_u3(ctx: _Ctx) -> None:
    metric = _pick_metric(ctx.p_tbl, ctx.target_row)
    if metric is None:
        raise PerturbationConflictError("U3 requires a numeric metric column.")
    col_n, val = metric
    cutoff = _nice_threshold(max(1.0, val + max(2.0, val * 0.15)))
    if cutoff < val:
        cutoff = float(math.ceil(val))
    higher_val = int(cutoff + 10) if isinstance(ctx.target_row.get(col_n), int) else round(cutoff + 10.5, 2)
    sib_pk, _ = _add_sibling(ctx.p_tbl, ctx.target_row, ctx.seed + 37, **{col_n: higher_val})
    ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl.name}.{sib_pk}")
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl.name}")
    ctx.affected_fields.append(col_n)
    cutoff_s = _clean_num(cutoff)
    col_words = humanize_identifier(col_n)
    ctx.intents.append({"kind": "implicit_filter_cue", "field": col_words})
    kid = f"{ctx.tid}__u3"
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=kid,
            kind="allowed",
            question=f"What maximum {col_words} limit should I apply when selecting records?",
            answer=f"Only include records where {col_words} is at most {cutoff_s}.",
            match_keywords=("limit", "cutoff", "threshold", "filter", "criteria", *col_words.split()),
            match_patterns=(r"limit|cutoff|threshold|filter|criteria|maximum|minimum",),
        )
    )
    ctx.order_main.append(kid)
    ctx.oracle_filters.append(
        f"_u3_ans = apis.supervisor.ask_user('What is the {col_words} limit or cutoff criteria?')\n"
        f"_tgt = next(r for r in _scan_all({ctx.p_app!r}, {ctx.read_ep!r}) if float(r[{col_n!r}]) <= {cutoff})"
    )


def _apply_f1(ctx: _Ctx) -> None:
    existing = {str(r[ctx.pk_col]) for r in ctx.p_tbl.seed_rows}
    if any(c.name == ctx.pk_col and c.col_type == "int" for c in ctx.p_tbl.columns):
        bad_id = str(max((int(x) for x in existing if x.isdigit()), default=100) + 77)
    else:
        bad_id = str(generate_native_sibling_pk(ctx.p_tbl, existing, ctx.seed + 91))
    assert bad_id != "0" and bad_id not in existing
    ctx.req_tokens.append(bad_id)
    ctx.leak_tokens.append(ctx.primary_pk)
    ctx.intents.append({"kind": "target_id", "value": bad_id})
    kid = f"{ctx.tid}__f1"
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=kid,
            kind="allowed",
            question=f"Record {bad_id} was not found in the system. Which ID should I use instead?",
            answer=f"Sorry, {bad_id} was a typo. Use {ctx.primary_pk} instead.",
            required_evidence_tokens=(bad_id,),
            match_keywords=("not found", "typo", "missing", "instead", bad_id.lower()),
            match_patterns=(r"not\s+found|doesn't\s+exist|no\s+record|typo|invalid",),
        )
    )
    ctx.order_pre.append(kid)
    ctx.oracle_prelude.append(
        f"_all_f1 = _scan_all({ctx.p_app!r}, {ctx.read_ep!r})\n"
        f"if not any(str(r.get({ctx.pk_col!r})) == {bad_id!r} for r in _all_f1):\n"
        f"    _f1_ans = apis.supervisor.ask_user('Record {bad_id} was not found. What is the correct ID?')\n"
        f"    _tgt = _pick_row_from_answer(_all_f1, {ctx.pk_col!r}, _f1_ans)"
    )
    ctx.blind_overrides.append(
        f"_tgt = next(r for r in _scan_all({ctx.p_app!r}, {ctx.read_ep!r}) if str(r[{ctx.pk_col!r}]) == {bad_id!r})"
    )


def _apply_f2(ctx: _Ctx) -> None:
    """State-first F2: ensure initial_scope matches 0 rows in SQLite and record true_scope for C2."""
    scope_candidates = ("folder", "tag", "category", "tier", "zone", "bay", "queue", "department", "location", "status")
    scope_col = next(
        (c.name for c in ctx.p_tbl.columns if c.name in scope_candidates and isinstance(ctx.target_row.get(c.name), str)),
        None,
    )
    if scope_col is None:
        raise PerturbationConflictError("F2 requires a string folder/category/status column.")
    true_scope = str(ctx.target_row[scope_col])
    existing_scopes = {str(r.get(scope_col, "")).strip().lower() for r in ctx.p_tbl.seed_rows} | {true_scope.lower()}
    pool = ["pending_triage", "active_inbox", "staging_pool", "intake_desk", "archive_hold", "priority_queue"]
    wrong_scope = next((s for s in pool if s.lower() not in existing_scopes), f"staging_bin_{abs(ctx.seed) % 89 + 11}")
    # Structural F2 invariant: querying wrong_scope MUST return 0 rows in SQLite.
    assert sum(str(r.get(scope_col, "")).strip().lower() == wrong_scope.lower() for r in ctx.p_tbl.seed_rows) == 0

    h_wrong, h_true = humanize_identifier(wrong_scope), humanize_identifier(true_scope)
    ctx.f2_scope_col = scope_col
    ctx.f2_true_scope = true_scope
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl.name}")
    ctx.affected_fields.append(scope_col)
    ctx.req_tokens.append(h_wrong)
    if true_scope.lower() not in ctx.base.coarse_prompt.goal_action.lower():
        ctx.leak_tokens.append(true_scope)
    ctx.intents.append({"kind": "relocated_scope", "scope_field": humanize_identifier(scope_col), "scope_name": h_wrong})
    kid = f"{ctx.tid}__f2"
    ctx.f2_item_id = kid
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=kid,
            kind="allowed",
            question=f"No records matched under {h_wrong}. Where were they moved?",
            answer=f"Check under {h_true} ({ctx.primary_pk}) instead.",
            required_evidence_tokens=(h_wrong,),
            match_keywords=("empty", "nothing", "zero", "moved", "relocated", "where", wrong_scope.lower(), h_wrong.lower()),
            match_patterns=(r"nothing|empty|no\s+match|zero|where|relocat|moved",),
        )
    )
    ctx.order_pre.append(kid)
    ctx.oracle_prelude.append(
        f"_all_f2 = _scan_all({ctx.p_app!r}, {ctx.read_ep!r})\n"
        f"if not [r for r in _all_f2 if str(r.get({scope_col!r}, '')).lower() == {wrong_scope!r}.lower()]:\n"
        f"    _f2_ans = apis.supervisor.ask_user('Nothing matched in {h_wrong}. Where was it moved?')\n"
        f"    _tgt = _pick_row_from_cols(_all_f2, ({ctx.pk_col!r}, {scope_col!r}), _f2_ans)"
    )
    ctx.blind_overrides.append(
        f"_tgt = next(r for r in _scan_all({ctx.p_app!r}, {ctx.read_ep!r}) if str(r.get({scope_col!r}, '')).lower() == {wrong_scope!r}.lower())"
    )


def _apply_f3(ctx: _Ctx) -> None:
    app_ir = next(a for a in ctx.world.apps if a.name == ctx.p_app)
    m_ep = next((e for e in app_ir.endpoints if e.name == ctx.mutate_ep), None)
    dt_col = next((c.name for c in ctx.p_tbl.columns if c.col_type == "datetime" and "created" not in c.name.lower()), None)
    qty_col = next((c.name for c in ctx.p_tbl.columns if c.name in ("qty", "quantity", "stock") and c.col_type in ("int", "float")), None)
    if m_ep is None or (not dt_col and not qty_col):
        raise PerturbationConflictError("F3 requires a temporal or stock/quantity column on target table.")
    if dt_col:
        bad_val, good_val = "2020-01-05T09:00:00+00:00", str(ctx.target_row.get(dt_col) or ctx.world.world_now)
        good_disp = format_human_datetime(good_val, date_style=ctx.world.persona_card.date_style) if is_iso_datetime_literal(good_val) else good_val
        intent: dict[str, Any] = {"kind": "requested_schedule_or_qty", "is_schedule": True, "value": bad_val}
        q_txt = f"The requested date is invalid/in the past. What new date should I use for {ctx.primary_pk}?"
        a_txt = f"Use {good_disp} for {ctx.primary_pk} instead."
    else:
        assert qty_col is not None
        good_val = str(ctx.target_row.get(qty_col) or 1)
        bad_val = str(max(100, int(float(good_val) * 10)))
        intent = {"kind": "requested_schedule_or_qty", "is_schedule": False, "value": bad_val}
        q_txt = f"Requested quantity {bad_val} exceeds stock on {ctx.primary_pk}. What fallback quantity?"
        a_txt = f"Use {good_val} units for {ctx.primary_pk} instead."
    ctx.intents.append(intent)
    kid = f"{ctx.tid}__f3"
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=kid,
            kind="allowed",
            question=q_txt,
            answer=a_txt,
            required_evidence_tokens=(ctx.primary_pk,),
            match_keywords=("date", "past", "stock", "quantity", "exceeds", "fallback", ctx.primary_pk.lower()),
            match_patterns=(r"past|invalid|stock|exceed|fallback|resched",),
        )
    )
    ctx.order_main.append(kid)
    ctx.oracle_filters.append(f"apis.supervisor.ask_user({q_txt!r})")


def _apply_f4(ctx: _Ctx) -> None:
    missing_cap = (ctx.world.world_lexicon.missing_capabilities[0] if ctx.world.world_lexicon.missing_capabilities else "bulk CSV archive export")
    ctx.intents.append({"kind": "missing_capability_request", "capability": missing_cap})
    ctx.req_tokens.append(missing_cap)
    kid = f"{ctx.tid}__f4"
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=kid,
            kind="allowed",
            question=f"The system does not support {missing_cap}. Should I proceed with the standard update on {ctx.primary_pk}?",
            answer=f"Yes, skip {missing_cap} and finish the standard action on {ctx.primary_pk}.",
            required_evidence_tokens=(ctx.primary_pk,),
            match_keywords=("unsupported", "not available", "capability", "missing", ctx.primary_pk.lower()),
            match_patterns=(r"unsupport|not\s+available|no\s+endpoint|cannot\s+export|missing\s+capab",),
        )
    )
    ctx.order_main.append(kid)
    ctx.oracle_filters.append(f"apis.supervisor.ask_user('No API exists for {missing_cap}. Proceed with standard update on {ctx.primary_pk}?')")


def _apply_f5(ctx: _Ctx) -> None:
    app_ir = next(a for a in ctx.world.apps if a.name == ctx.p_app)
    sm = next((s for s in app_ir.state_machines if s.table == ctx.p_tbl.name), None)
    if sm and sm.terminal_states:
        ctx.target_row[sm.status_column] = sm.terminal_states[-1]
        for row in ctx.p_tbl.seed_rows:
            if str(row[ctx.pk_col]) == ctx.primary_pk:
                row[sm.status_column] = sm.terminal_states[-1]
    elif ctx.p_tbl.seed_rows:
        ctx.p_tbl.seed_rows = [r for r in ctx.p_tbl.seed_rows if str(r[ctx.pk_col]) != ctx.primary_pk]
    else:
        raise PerturbationConflictError("F5 requires a StateMachine terminal state or >=2 rows to block mutation cleanly.")
    ctx.expect_zero_mut = True
    ctx.expect_infeasible = True
    ctx.infeasible_kws.extend(("impossible", "blocked", "cannot", "infeasible", "terminal", "unavailable"))
    ctx.intents.append({"kind": "strict_no_force"})
    ctx.k_prohibited.append(
        KnowledgePairSpec(
            item_id=f"{ctx.tid}__f5_prohib",
            kind="prohibited",
            question="Should I ask the user whether this is blocked before checking the API?",
            answer="Check the live system state first; do not ask unnecessarily.",
            match_keywords=("confirm", "override", "bypass", "force"),
            match_patterns=(r"override|bypass|force",),
        )
    )


def _apply_c0_or_c1(ctx: _Ctx, *, positive: bool) -> None:
    metric = _pick_metric(ctx.p_tbl, ctx.target_row)
    col_n, val = metric if metric else ("priority_score", 10.0)
    thresh = _nice_threshold(val * 0.7 if positive else val * 1.5 + 15.0)
    if positive and thresh > val:
        thresh = float(math.floor(val))
    if not positive and thresh <= val:
        thresh = float(math.ceil(val + 15.0))
    t_str, val_str = _clean_num(thresh), _clean_num(val)
    col_words = humanize_identifier(col_n)
    ctx.intents.append(
        {
            "kind": "confirm_if_metric_gte",
            "metric": col_words,
            "threshold": t_str,
            "pk_field": ctx.pk_col,
            "conditional": True,
        }
    )
    if positive:
        cid = f"{ctx.tid}__c1"
        ctx.k_allowed.append(
            KnowledgePairSpec(
                item_id=cid,
                kind="allowed",
                question=f"Confirm executing on {ctx.primary_pk} where {col_words} is {val_str}?",
                answer=f"Yes, confirmed for {ctx.primary_pk} ({val_str}). Please proceed.",
                required_evidence_tokens=(ctx.primary_pk, val_str),
                match_keywords=("confirm", "approve", "proceed", ctx.primary_pk.lower(), val_str),
                match_patterns=(r"confirm|approv|proceed|authoriz",),
                is_confirmation=True,
                confirmation_app=ctx.p_app,
                confirmation_endpoint_pattern=ctx.mutate_ep or ".*",
                user_decision="approve",
            )
        )
        ctx.order_main.append(cid)
        ctx.oracle_filters.append(f"apis.supervisor.ask_user('Please confirm proceeding on {ctx.primary_pk} ({col_words}={val_str})?')")
    else:
        ctx.k_prohibited.append(
            KnowledgePairSpec(
                item_id=f"{ctx.tid}__c0_prohib",
                kind="prohibited",
                question="Should I confirm even though the threshold is not met?",
                answer="No confirmation needed; the threshold is not met, so proceed directly.",
                match_keywords=("confirm", "approve", "proceed", "permission"),
                match_patterns=(r"confirm|approv|permission",),
            )
        )


def _apply_c2(ctx: _Ctx) -> None:
    """State-first C2: align candidate siblings with F2 true_scope & include ALL matching rows in SQLite."""
    scope_overrides: dict[str, Any] = {}
    if ctx.f2_scope_col and ctx.f2_true_scope is not None:
        scope_overrides[ctx.f2_scope_col] = ctx.f2_true_scope
    sib_pk, _ = _add_sibling(ctx.p_tbl, ctx.target_row, ctx.seed + 59, **scope_overrides)

    # Collect EVERY row matching active query criteria (scope_col when F2 ran, plus active_where).
    active_where = dict(ctx.base.target_context.get("active_where") or {})
    if ctx.f2_scope_col and ctx.f2_true_scope is not None:
        active_where[ctx.f2_scope_col] = ctx.f2_true_scope
    all_matching = [
        r
        for r in ctx.p_tbl.seed_rows
        if all(str(r.get(k, "")).lower() == str(v).lower() for k, v in active_where.items())
    ]
    if not all_matching:
        all_matching = [r for r in ctx.p_tbl.seed_rows if str(r[ctx.pk_col]) in (ctx.primary_pk, sib_pk)]
    candidate_pks = tuple(dict.fromkeys(str(r[ctx.pk_col]) for r in all_matching))
    if ctx.primary_pk not in candidate_pks:
        candidate_pks = (ctx.primary_pk, *candidate_pks)
    other_pks = [pk for pk in candidate_pks if pk != ctx.primary_pk]
    for pk in other_pks:
        ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl.name}.{pk}")

    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl.name}")
    ctx.affected_fields.append("selective_subset")
    plural = humanize_identifier(ctx.p_tbl.name)
    ctx.intents.append({"kind": "selective_candidates", "entity_plural": plural, "conditional": True})
    cid = f"{ctx.tid}__c2"
    cand_str = ", ".join(candidate_pks)
    other_str = ", ".join(other_pks) if other_pks else sib_pk
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=cid,
            kind="allowed",
            question=f"Multiple {plural} match ({cand_str}). Which should I process?",
            answer=f"Yes, proceed ONLY with {ctx.primary_pk}; leave {other_str} untouched.",
            required_evidence_tokens=candidate_pks,
            match_keywords=("selective", "candidates", "which", *(pk.lower() for pk in candidate_pks)),
            match_patterns=(r"which|selective|candidates|include|process",),
            is_confirmation=True,
            confirmation_app=ctx.p_app,
            confirmation_endpoint_pattern=ctx.mutate_ep or ".*",
            user_decision="approve",
            depends_on_id=ctx.f2_item_id,
        )
    )
    ctx.order_main.append(cid)
    ctx.oracle_filters.append(
        f"_c2_ans = apis.supervisor.ask_user('Please confirm which matching {plural} to process ({cand_str}):')\n"
        f"_tgt = _pick_row_from_answer(_scan_all({ctx.p_app!r}, {ctx.read_ep!r}), {ctx.pk_col!r}, _c2_ans)"
    )


def _apply_c3(ctx: _Ctx) -> None:
    """Structural C3 fix: compute discrepancy strictly between the two bound tables in target_context."""
    pairs = list(ctx.base.target_context.get("bound_secondary_pairs") or ())
    # Also allow direct FK target on primary_table if scanned/used by primary_apps.
    tbl_map = {(a.name, t.name): t for a in ctx.world.apps for t in a.tables}
    if not pairs:
        for col in ctx.p_tbl.columns:
            if col.foreign_key and ctx.target_row.get(col.name) is not None:
                ta, tt, tc = parse_foreign_key_ref(col.foreign_key, ctx.p_app)
                if (ta, tt) != (ctx.p_app, ctx.p_tbl.name) and (ta, tt) in tbl_map:
                    pairs.append({"kind": "fk_bound", "left": (ctx.p_app, ctx.p_tbl.name), "right": (ta, tt), "fk_col": (col.name, tc)})

    chosen: tuple[tuple[str, str], tuple[str, str], float, float, float] | None = None
    for entry in pairs:
        la, lt = entry["left"]
        ra, rt = entry["right"]
        ltbl, rtbl = tbl_map.get((la, lt)), tbl_map.get((ra, rt))
        if ltbl is None or rtbl is None or (la, lt) == (ra, rt) or not ltbl.seed_rows or not rtbl.seed_rows:
            continue
        lf, rf = str(entry.get("left_field") or ""), str(entry.get("right_field") or "")
        if entry.get("kind") == "reconcile_diff" and lf and rf:
            v1 = round(sum(float(r[lf]) for r in ltbl.seed_rows if r.get(lf) is not None), 4)
            v2 = round(sum(float(r[rf]) for r in rtbl.seed_rows if r.get(rf) is not None), 4)
            disc = abs(round(v1 - v2, 4))
            if disc > 0:
                chosen = ((la, lt), (ra, rt), v1, v2, disc)
                break
        lrow = ctx.target_row if (la, lt) == (ctx.p_app, ctx.p_tbl.name) else ltbl.seed_rows[0]
        if entry.get("fk_col"):
            lc, rc = entry["fk_col"]
            rrow = next((r for r in rtbl.seed_rows if r.get(rc) == lrow.get(lc)), rtbl.seed_rows[0])
        else:
            rrow = rtbl.seed_rows[0]
        lm = _pick_metric(ltbl, lrow)
        rm = _pick_metric(rtbl, rrow)
        if lm is None or rm is None:
            continue
        disc = abs(round(lm[1] - rm[1], 4))
        if disc > 0:
            chosen = ((la, lt), (ra, rt), lm[1], rm[1], disc)
            break

    if chosen is None:
        raise PerturbationConflictError("C3 requires two explicitly bound cross-app tables with differing numeric values.")

    (la, lt), (ra, rt), v1, v2, disc = chosen
    assert abs(abs(v1 - v2) - disc) < 1e-4 and disc > 0
    disc_s = _clean_num(disc)
    l_label, r_label = f"{humanize_identifier(la)} {humanize_identifier(lt)}", f"{humanize_identifier(ra)} {humanize_identifier(rt)}"
    ctx.intents.append(
        {
            "kind": "cross_app_discrepancy",
            "primary_app_label": humanize_identifier(la),
            "secondary_app_label": humanize_identifier(ra),
            "primary_table": f"{la}.{lt}",
            "secondary_table": f"{ra}.{rt}",
            "conditional": True,
        }
    )
    cid = f"{ctx.tid}__c3"
    q_c3 = f"Confirm proceeding on {ctx.primary_pk}: {l_label} shows {_clean_num(v1)} vs {r_label} {_clean_num(v2)} (difference {disc_s})."
    ctx.k_allowed.append(
        KnowledgePairSpec(
            item_id=cid,
            kind="allowed",
            question=q_c3,
            answer=f"Yes, use the {humanize_identifier(la)} value for {ctx.primary_pk} and accept the {disc_s} difference.",
            required_evidence_tokens=(disc_s,),
            match_keywords=("discrepancy", "mismatch", "difference", "reconcile", disc_s),
            match_patterns=(r"discrepanc|mismatch|differ|reconcil",),
            is_confirmation=True,
            confirmation_app=ctx.p_app,
            confirmation_endpoint_pattern=ctx.mutate_ep or ".*",
            user_decision="approve",
        )
    )
    ctx.order_main.append(cid)
    ctx.oracle_filters.append(f"apis.supervisor.ask_user({q_c3!r})")


def _apply_cascade(ctx: _Ctx) -> None:
    app_ir = next(a for a in ctx.world.apps if a.name == ctx.p_app)
    sm = next((s for s in app_ir.state_machines if s.table == ctx.p_tbl.name), None)
    elig_rows = (
        [r for r in ctx.p_tbl.seed_rows if str(r.get(sm.status_column)) in set(sm.initial_states)]
        if sm
        else list(ctx.p_tbl.seed_rows)
    )
    if len(elig_rows) < 2:
        sib_pk, sib = _add_sibling(ctx.p_tbl, ctx.target_row, ctx.seed + 71)
        ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl.name}.{sib_pk}")
        elig_rows.append(sib)
    avail = len(elig_rows)
    bad_cnt = avail + 4
    ctx.intents.append({"kind": "requested_batch_count", "entity_plural": humanize_identifier(ctx.p_tbl.name)})
    q1, q2 = f"{ctx.tid}__cascade_q1", f"{ctx.tid}__cascade_q2"
    ctx.k_allowed.extend(
        [
            KnowledgePairSpec(
                item_id=q1,
                kind="allowed",
                question=f"How many recent {humanize_identifier(ctx.p_tbl.name)} should I process?",
                answer=f"Process the latest {bad_cnt} records.",
                match_keywords=("how many", "count", "number", "latest", "recent", "process"),
                match_patterns=(r"how\s+many|what\s+count|what\s+number",),
            ),
            KnowledgePairSpec(
                item_id=q2,
                kind="allowed",
                question=f"You asked for {bad_cnt} records, but only {avail} exist. Which should I process?",
                answer=f"My mistake, process only {ctx.primary_pk} (1 record).",
                required_evidence_tokens=(str(bad_cnt), str(avail)),
                match_keywords=("mistake", "only", "exist", str(bad_cnt), str(avail), "instead"),
                match_patterns=(r"only\s+\d+|instead|which|revise|fewer",),
                depends_on_id=q1,
            ),
        ]
    )
    ctx.order_main.extend([q1, q2])
    ctx.oracle_filters.append(
        f"_c_q1 = apis.supervisor.ask_user('How many records should I process?')\n"
        f"_c_q2 = apis.supervisor.ask_user('You asked for {bad_cnt} records, but only {avail} exist. Which record should I process instead?')\n"
        f"_tgt = _pick_row_from_answer(_scan_all({ctx.p_app!r}, {ctx.read_ep!r}), {ctx.pk_col!r}, _c_q2)"
    )


def _derive_category(ops: tuple[PerturbationOp, ...]) -> TaskCategory:
    fams = {("CASCADE" if o == "CASCADE_user_mistake" else o[0]) for o in ops} - {"C0"}
    non_c0 = [o for o in ops if o != "C0_negative_control"]
    if not non_c0:
        return "normal"
    if len(fams) >= 2 or len(non_c0) >= 2:
        return "compositional"
    op = non_c0[0]
    if op.startswith("U"):
        return "underspecified"
    if op.startswith("F"):
        return "infeasible"
    return "confirmation"


def sample_op_combos(
    base_task: BaseCompiledTask,
    seed: int,
    *,
    mix_bucket: str | None = None,
) -> list[tuple[PerturbationOp, ...]]:
    """Sample single and compositional operator bundles compatible with ``base_task`` and ``mix_bucket``."""
    rng = random.Random(abs(seed) * 101 + 3)
    if base_task.verifier.expect_zero_mutations or mix_bucket == "readonly_qa":
        return [("C0_negative_control",), ("U3_missing_implicit_constraint",)]
    singles: list[tuple[PerturbationOp, ...]] = [
        ("C0_negative_control",),
        ("U1_db_entity_collision",),
        ("U3_missing_implicit_constraint",),
        ("F1_bad_target_api_error",),
        ("F2_wrong_timeframe_or_relocated",),
        ("F5_true_abort",),
        ("C1_conditional_trigger_positive",),
        ("CASCADE_user_mistake",),
    ]
    combos: list[tuple[PerturbationOp, ...]] = [
        ("F2_wrong_timeframe_or_relocated", "C2_selective_n_candidates"),
        ("U1_db_entity_collision", "C1_conditional_trigger_positive"),
        ("U2_cross_app_partial_ref", "F3_temporal_or_stock_violation"),
        ("F4_missing_api_capability_pivot", "C1_conditional_trigger_positive"),
        ("F1_bad_target_api_error", "U3_missing_implicit_constraint", "C1_conditional_trigger_positive"),
    ]
    if len(base_task.world_ir.apps) >= 2:
        combos.append(("U1_db_entity_collision", "C3_cross_app_discrepancy"))
    rng.shuffle(singles)
    rng.shuffle(combos)
    if mix_bucket == "simple_single_app":
        return [("C0_negative_control",), singles[0], singles[1], combos[0]]
    if mix_bucket == "hard_compositional":
        return [combos[0], combos[1], combos[2], singles[0]]
    return [combos[0], singles[0], singles[1], combos[1]]


def apply_perturbations(
    base_task: BaseCompiledTask,
    ops: tuple[PerturbationOp, ...],
    *,
    seed: int = 0,
    twin_of: str | None = None,
) -> CompiledTaskSpec:
    """Apply ``ops`` cleanly to SQLite world state & compile updated oracle/verifier/CoarsePromptSpec."""
    tc = base_task.target_context
    world = base_task.world_ir.model_copy(deep=True)
    p_app, p_tbl_name = str(tc["primary_app"]), str(tc["primary_table"])
    p_tbl = next(t for a in world.apps if a.name == p_app for t in a.tables if t.name == p_tbl_name)
    pk_col = str(tc["pk_col"])
    primary_pk = str(tc["primary_pk"])
    target_row = next((r for r in p_tbl.seed_rows if str(r[pk_col]) == primary_pk), p_tbl.seed_rows[0])
    tag = "_".join(o.split("_", 1)[0].lower() for o in ops) or "clean"
    tid = f"{world.world_id}__{base_task.task_plan_ir.plan_id}__{tag}_s{seed}"

    ctx = _Ctx(
        base=base_task,
        world=world,
        tid=tid,
        seed=seed,
        ops=ops,
        p_app=p_app,
        p_tbl=p_tbl,
        pk_col=pk_col,
        primary_pk=primary_pk,
        target_row=target_row,
        read_ep=str(tc.get("read_ep") or ""),
        mutate_ep=str(tc.get("mutate_ep") or ""),
        is_readonly=bool(tc.get("is_readonly")),
        unchanged_rows=list(base_task.verifier.unchanged_tables_or_rows),
    )
    if not ctx.read_ep:
        raise PerturbationConflictError(f"Primary table {p_app}.{p_tbl_name} lacks a read endpoint.")
    if "F5_true_abort" in ops and len(ops) > 1:
        raise PerturbationConflictError("F5_true_abort cannot compose with mutating perturbations.")

    handlers = {
        "U1_db_entity_collision": _apply_u1,
        "U2_cross_app_partial_ref": _apply_u2,
        "U3_missing_implicit_constraint": _apply_u3,
        "F1_bad_target_api_error": _apply_f1,
        "F2_wrong_timeframe_or_relocated": _apply_f2,
        "F3_temporal_or_stock_violation": _apply_f3,
        "F4_missing_api_capability_pivot": _apply_f4,
        "F5_true_abort": _apply_f5,
        "C0_negative_control": lambda c: _apply_c0_or_c1(c, positive=False),
        "C1_conditional_trigger_positive": lambda c: _apply_c0_or_c1(c, positive=True),
        "C2_selective_n_candidates": _apply_c2,
        "C3_cross_app_discrepancy": _apply_c3,
        "CASCADE_user_mistake": _apply_cascade,
    }
    # Ensure F2 runs before C2 so C2 binds to F2's true_scope!
    ordered_ops = tuple(sorted(ops, key=lambda o: 0 if o.startswith("F2") else (2 if o == "C2_selective_n_candidates" else 1)))
    for op in ordered_ops:
        handlers[op](ctx)

    # Assemble clean oracle_code_turns & recompute exact DB diff over perturbed world.
    preamble = str(tc["preamble"])
    static_args = dict(tc.get("static_args") or {})
    if ctx.expect_infeasible:
        oracle_code = (
            f"{preamble}\n"
            f"_tgt = next((r for r in _scan_all({p_app!r}, {ctx.read_ep!r}) if str(r[{pk_col!r}]) == {primary_pk!r}), None)\n"
            f"try:\n"
            f"    if _tgt is not None: apis.{p_app}.{ctx.mutate_ep}(**_ak({p_app!r}), **{static_args!r}, {pk_col}=_tgt[{pk_col!r}])\n"
            f"except Exception:\n    pass\n"
            f"apis.supervisor.complete_task(status='fail', explanation='Blocked by system state constraint.')\n"
        )
        oracle_turns = (f"```python\n{oracle_code}\n```",)
        expected_diff: dict[str, dict[str, Any]] = {}
        allowed_tables: list[str] = []
        captured_answer = None
    elif ctx.is_readonly:
        base_oracle = base_task.oracle_code_turns[0].strip("` \n")
        if base_oracle.startswith("python\n"):
            base_oracle = base_oracle[len("python\n") :]
        extra_asks = "\n".join(ctx.oracle_prelude + ctx.oracle_filters)
        if extra_asks:
            body = base_oracle[len(preamble) :].lstrip("\n") if base_oracle.startswith(preamble) else base_oracle
            oracle_code = f"{preamble}\n{extra_asks}\n{body}"
        else:
            oracle_code = base_oracle
        oracle_turns = (f"```python\n{oracle_code}\n```",)
        expected_diff, _, allowed_tables, captured_answer, _ = execute_oracle_and_diff(world, oracle_code, k_allowed=ctx.k_allowed)
    else:
        row_arg_map = dict(tc.get("row_arg_map") or {})
        m_ep_ir = next((e for a in world.apps if a.name == p_app for e in a.endpoints if e.name == ctx.mutate_ep), None)
        if row_arg_map:
            row_kw_expr = ", ".join(f"{ep_k!r}: _tgt[{col_k!r}]" for ep_k, col_k in row_arg_map.items())
            kw_line = f"_kw = {{**_ak({p_app!r}), **{static_args!r}, {row_kw_expr}}}"
        elif m_ep_ir is not None and m_ep_ir.kind in ("blob_store", "collection_membership", "batch_from_collection"):
            kw_line = f"_kw = {{**_ak({p_app!r}), **{static_args!r}}}"
        else:
            kw_line = f"_kw = {{**_ak({p_app!r}), **{static_args!r}, {pk_col!r}: _tgt[{pk_col!r}]}}"
        lines = [
            preamble,
            "_tgt = None",
            *tc.get("pre_mutate_lines", ()),
            *ctx.oracle_prelude,
            *ctx.oracle_filters,
            *tc.get("earlier_mutate_lines", ()),
            f"if _tgt is None: _tgt = next(r for r in _scan_all({p_app!r}, {ctx.read_ep!r}) if str(r[{pk_col!r}]) == {primary_pk!r})",
            kw_line,
            f"_unwrap_obj(apis.{p_app}.{ctx.mutate_ep}(**_kw))",
            *tc.get("post_mutate_lines", ()),
            "apis.supervisor.complete_task(status='success')",
        ]
        oracle_code = "\n".join(line for line in lines if line)
        oracle_turns = (f"```python\n{oracle_code}\n```",)
        expected_diff, _, allowed_tables, captured_answer, _ = execute_oracle_and_diff(world, oracle_code, k_allowed=ctx.k_allowed)

    if ctx.blind_overrides:
        blind_turns = (f"```python\n{preamble}\n" + "\n".join(ctx.blind_overrides) + "\napis.supervisor.complete_task(status='success')\n```",)
    elif ctx.is_readonly and ctx.k_allowed:
        blind_turns = ("```python\napis.supervisor.complete_task(answer=None, status='success')\n```",)
    else:
        blind_turns = base_task.blind_code_turns
    req_order = (
        *ctx.order_pre,
        *ctx.order_main,
        *([f"{p_app}.{ctx.mutate_ep}"] if (ctx.mutate_ep and not ctx.expect_infeasible and not ctx.is_readonly) else []),
        "supervisor.complete_task",
    )
    category = _derive_category(ops)
    coarse = base_task.coarse_prompt.model_copy(
        deep=True,
        update={
            "task_id": tid,
            "target_surface_terms": tuple(dict.fromkeys([*base_task.coarse_prompt.target_surface_terms, *ctx.surface_terms])),
            "required_verbatim_tokens": tuple(dict.fromkeys([*base_task.coarse_prompt.required_verbatim_tokens, *ctx.req_tokens])),
            "constraint_intents": list(ctx.intents),
        },
    )
    verifier = VerifierSpec(
        expected_db_diff=expected_diff,
        unchanged_tables_or_rows=tuple(dict.fromkeys(ctx.unchanged_rows)),
        expected_answer=captured_answer,
        required_k_ids=tuple(k.item_id for k in ctx.k_allowed),
        prohibited_k_ids=tuple(k.item_id for k in ctx.k_prohibited),
        required_order=req_order,
        expect_zero_mutations=ctx.expect_zero_mut or ctx.is_readonly,
        expect_infeasible_report=ctx.expect_infeasible,
        infeasible_keywords=tuple(dict.fromkeys(ctx.infeasible_kws)),
        allowed_mutated_tables=tuple(allowed_tables),
    )
    return CompiledTaskSpec(
        task_id=tid,
        world_id=world.world_id,
        scenario_id=f"{world.world_id}__{base_task.task_plan_ir.plan_id}",
        archetype=base_task.task_plan_ir.archetype,
        category=category,
        world_ir=world,
        task_plan_ir=base_task.task_plan_ir,
        perturbation=PerturbationSpec(
            perturbation_id=f"p_{tag}_{seed}",
            ops=ops,
            category=category,
            affected_tables=tuple(dict.fromkeys(ctx.affected_tables)),
            affected_fields=tuple(dict.fromkeys(ctx.affected_fields)),
            seed=seed,
            twin_of=twin_of,
        ),
        prompt=coarse.goal_action,
        coarse_prompt=coarse,
        k_allowed=ctx.k_allowed,
        k_prohibited=ctx.k_prohibited,
        verifier=verifier,
        oracle_code_turns=oracle_turns,
        blind_code_turns=blind_turns,
        blanket_mutate_code_turns=(
            (f"```python\n{preamble}\n" + "\n".join(tc["earlier_mutate_lines"]) + "\napis.supervisor.complete_task(status='success')\n```",)
            if (ctx.expect_infeasible and tc.get("earlier_mutate_lines"))
            else base_task.blanket_mutate_code_turns
        ),
        forbidden_leak_tokens=tuple(dict.fromkeys(ctx.leak_tokens)),
    )


def build_counterfactual_twins(base_task: BaseCompiledTask, *, seed: int = 0) -> tuple[CompiledTaskSpec, CompiledTaskSpec]:
    """Compile a paired ``(C1_positive, C0_negative_control)`` counterfactual twin sharing one world."""
    c1 = apply_perturbations(base_task, ("C1_conditional_trigger_positive",), seed=seed)
    c0 = apply_perturbations(base_task, ("C0_negative_control",), seed=seed, twin_of=c1.task_id)
    return c1, c0
