"""State-first DB/API perturbation engine (U1-U3, F1-F5, C0-C3, CASCADE) with zero English regex surgery."""

from __future__ import annotations

import copy
import math
import random
import re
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

_F2_SCOPE_COLS = ("folder", "tag", "category", "tier", "zone", "bay", "queue", "department", "location", "status")
_F2_CLEAN_SCOPES = ("archived", "pending", "draft", "queued", "on_hold", "deferred", "closed", "inactive")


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
    goal_action: str = ""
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
    return str(int(round(val))) if abs(val - round(val)) < 1e-6 else f"{round(val, 2):.2f}".rstrip("0").rstrip(".")


def _nice_threshold(raw: float) -> float:
    return float(round(raw / 5.0) * 5) if raw >= 100 else (float(round(raw)) if raw >= 10 else float(round(raw, 1)))


def _metric_unit_group(col_name: str) -> str:
    low = col_name.lower()
    if any(low == k or low.endswith(f"_{k}") for k in ("inr", "usd", "sgd", "eur", "gbp", "jpy", "aud", "cad", "cost", "amount", "price", "total", "fee", "budget", "balance", "salary", "pay", "spend", "charge")):
        return "currency"
    if any(low == k or low.endswith(f"_{k}") for k in ("qty", "quantity", "count", "units", "seats", "stock", "items")):
        return "count"
    if any(low == k or low.endswith(f"_{k}") for k in ("hours", "mins", "minutes", "days", "seconds", "duration")):
        return "duration"
    if any(low == k or low.endswith(f"_{k}") for k in ("kg", "lb", "lbs", "weight", "grams")):
        return "mass"
    return f"exact:{low}"


def _iter_metrics(tbl: TableIR, row: dict[str, Any]) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for c in tbl.columns:
        if c.name != tbl.primary_key and not c.name.lower().endswith(("_id", "id", "_pk")) and c.col_type in ("int", "float"):
            v = row.get(c.name)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out.append((c.name, float(v)))
    return out


def _pick_metric(tbl: TableIR, row: dict[str, Any]) -> tuple[str, float] | None:
    metrics = _iter_metrics(tbl, row)
    return metrics[0] if metrics else None


def _strip_pk_from_goal(goal: str, pk: str, replacement: str) -> str:
    if not goal or not pk:
        return goal
    cleaned = re.sub(rf"\s*\(\s*{re.escape(pk)}\s*\)", "", goal, flags=re.IGNORECASE)
    if replacement and replacement.lower() != pk.lower() and replacement.lower() not in cleaned.lower():
        cleaned = re.sub(rf"(?<!\w){re.escape(pk)}(?!\w)", replacement, cleaned, flags=re.IGNORECASE)
    else:
        cleaned = re.sub(rf"(?<!\w){re.escape(pk)}(?!\w)", "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).replace(" .", ".").replace(" ,", ",").strip()


def _pick_label_col(tbl: TableIR, row: dict[str, Any]) -> str | None:
    return next((c.name for c in tbl.columns if c.col_type == "str" and c.name != tbl.primary_key and not c.foreign_key and isinstance(row.get(c.name), str) and any(k in c.name.lower() for k in ("title", "subject", "name", "label"))), None)


def _add_sibling(tbl: TableIR, base_row: dict[str, Any], seed: int, **overrides: Any) -> tuple[str, dict[str, Any]]:
    new_pk = str(generate_native_sibling_pk(tbl, {r[tbl.primary_key] for r in tbl.seed_rows}, seed))
    pk_val: Any = int(new_pk) if any(c.name == tbl.primary_key and c.col_type == "int" for c in tbl.columns) else new_pk
    sib = {**copy.deepcopy(base_row), tbl.primary_key: pk_val, **overrides}
    tbl.seed_rows.append(sib)
    return str(pk_val), sib


def _apply_u1(ctx: _Ctx) -> None:
    lbl_col = _pick_label_col(ctx.p_tbl, ctx.target_row) or ctx.pk_col
    surf = str(ctx.target_row.get(lbl_col) or ctx.primary_pk)
    sib_pk, _ = _add_sibling(ctx.p_tbl, ctx.target_row, ctx.seed + 11)
    ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl.name}.{sib_pk}")
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl.name}")
    ctx.affected_fields.append(lbl_col)
    if lbl_col != ctx.pk_col and contains_purpose_leak(surf) is None:
        ctx.surface_terms.append(surf)
    ctx.leak_tokens.append(ctx.primary_pk)
    ctx.goal_action = _strip_pk_from_goal(ctx.goal_action, ctx.primary_pk, surf if surf != ctx.primary_pk else humanize_identifier(ctx.p_tbl.name))
    ctx.intents.append({"kind": "disambiguate_entity", "surface_term": surf, "field": humanize_identifier(lbl_col)})
    kid = f"{ctx.tid}__u1"
    ctx.k_allowed.append(KnowledgePairSpec(item_id=kid, kind="allowed", question=f"Multiple records match {surf}. Should I target {ctx.primary_pk} or {sib_pk}?", answer=f"Use {ctx.primary_pk} ({surf}), not {sib_pk}.", required_evidence_tokens=(ctx.primary_pk, sib_pk), match_keywords=("multiple", "which", "collision", "duplicate", ctx.primary_pk.lower(), sib_pk.lower()), match_patterns=(r"which\s+(?:one|record|entry)|multiple|duplicate",)))
    ctx.order_main.append(kid)
    ctx.oracle_filters.append(f"_u1_ans = apis.supervisor.ask_user('Multiple records found matching {surf}: {ctx.primary_pk} and {sib_pk}. Which record ID should I target?')\n_tgt = _pick_row_from_answer(_scan_all({ctx.p_app!r}, {ctx.read_ep!r}), {ctx.pk_col!r}, _u1_ans)")
    if not ctx.blind_overrides:
        ctx.blind_overrides.append(f"_tgt = next(r for r in _scan_all({ctx.p_app!r}, {ctx.read_ep!r}) if str(r[{ctx.pk_col!r}]) == {sib_pk!r})")


def _apply_u2(ctx: _Ctx) -> None:
    p_col = next((c.name for c in ctx.p_tbl.columns if is_person_label_col(c.name, ctx.p_tbl.name)), None)
    if p_col:
        full = str(ctx.target_row.get(p_col) or fake_person_name(ctx.seed))
        clue = full.split()[0]
        sib_name = f"{clue} {fake_person_name(ctx.seed + 31).split()[-1]}"
        sib_pk, _ = _add_sibling(ctx.p_tbl, ctx.target_row, ctx.seed + 23, **{p_col: sib_name})
        ans = f"Target {ctx.primary_pk} for {full}, not {sib_name} ({sib_pk})."
    else:
        lbl = _pick_label_col(ctx.p_tbl, ctx.target_row) or ctx.pk_col
        full = str(ctx.target_row.get(lbl) or ctx.primary_pk)
        clue = full.split()[0]
        sib_pk, _ = _add_sibling(ctx.p_tbl, ctx.target_row, ctx.seed + 23, **{lbl: f"{clue} Regional"})
        ans = f"Target {ctx.primary_pk} ({full}), not {sib_pk}."
    ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl.name}.{sib_pk}")
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl.name}")
    ctx.surface_terms.append(clue)
    ctx.leak_tokens.append(ctx.primary_pk)
    ctx.goal_action = _strip_pk_from_goal(ctx.goal_action, ctx.primary_pk, clue)
    ctx.intents.append({"kind": "partial_name_reference", "partial_term": clue})
    kid = f"{ctx.tid}__u2"
    ctx.k_allowed.append(KnowledgePairSpec(item_id=kid, kind="allowed", question=f"I found {ctx.primary_pk} and {sib_pk} matching {clue}. Which exact one do you mean?", answer=ans, required_evidence_tokens=(ctx.primary_pk, sib_pk), match_keywords=("which", "partial", "clarify", clue.lower(), ctx.primary_pk.lower(), sib_pk.lower()), match_patterns=(r"which|clarif|full\s+name|specify",)))
    ctx.order_main.append(kid)
    ctx.oracle_filters.append(f"_u2_ans = apis.supervisor.ask_user('Which {clue} record should I use: {ctx.primary_pk} or {sib_pk}?')\n_tgt = _pick_row_from_answer(_scan_all({ctx.p_app!r}, {ctx.read_ep!r}), {ctx.pk_col!r}, _u2_ans)")


def _apply_u3(ctx: _Ctx) -> None:
    metric = _pick_metric(ctx.p_tbl, ctx.target_row)
    if metric is None:
        raise PerturbationConflictError("U3 requires a numeric metric column.")
    cn, val = metric
    cutoff = max(float(math.ceil(val)), _nice_threshold(max(1.0, val + max(2.0, val * 0.15))))
    high = int(cutoff + 10) if isinstance(ctx.target_row.get(cn), int) else round(cutoff + 10.5, 2)
    sib_pk, _ = _add_sibling(ctx.p_tbl, ctx.target_row, ctx.seed + 37, **{cn: high})
    ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl.name}.{sib_pk}")
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl.name}")
    ctx.affected_fields.append(cn)
    cw, cs = humanize_identifier(cn), _clean_num(cutoff)
    ctx.intents.append({"kind": "implicit_filter_cue", "field": cw})
    kid = f"{ctx.tid}__u3"
    ctx.k_allowed.append(KnowledgePairSpec(item_id=kid, kind="allowed", question=f"What maximum {cw} limit should I apply when selecting records?", answer=f"Only include records where {cw} is at most {cs}.", match_keywords=("limit", "cutoff", "threshold", "filter", "criteria", *cw.split()), match_patterns=(r"limit|cutoff|threshold|filter|criteria|maximum|minimum",)))
    ctx.order_main.append(kid)
    ctx.oracle_filters.append(f"_u3_ans = apis.supervisor.ask_user('What is the {cw} limit or cutoff criteria?')\n_tgt = next(r for r in _scan_all({ctx.p_app!r}, {ctx.read_ep!r}) if float(r[{cn!r}]) <= {cutoff})")


def _apply_f1(ctx: _Ctx) -> None:
    existing = {str(r[ctx.pk_col]) for r in ctx.p_tbl.seed_rows}
    bad_id = str(max((int(x) for x in existing if x.isdigit()), default=100) + 77) if any(c.name == ctx.pk_col and c.col_type == "int" for c in ctx.p_tbl.columns) else str(generate_native_sibling_pk(ctx.p_tbl, existing, ctx.seed + 91))
    assert bad_id != "0" and bad_id not in existing
    ctx.req_tokens.append(bad_id)
    ctx.leak_tokens.append(ctx.primary_pk)
    ctx.intents.append({"kind": "target_id", "value": bad_id})
    kid = f"{ctx.tid}__f1"
    ctx.k_allowed.append(KnowledgePairSpec(item_id=kid, kind="allowed", question=f"Record {bad_id} was not found in the system. Which ID should I use instead?", answer=f"Sorry, {bad_id} was a typo. Use {ctx.primary_pk} instead.", required_evidence_tokens=(bad_id,), match_keywords=("not found", "typo", "missing", "instead", bad_id.lower()), match_patterns=(r"not\s+found|doesn't\s+exist|no\s+record|typo|invalid",)))
    ctx.order_pre.append(kid)
    ctx.oracle_prelude.append(f"_all_f1 = _scan_all({ctx.p_app!r}, {ctx.read_ep!r})\nif not any(str(r.get({ctx.pk_col!r})) == {bad_id!r} for r in _all_f1):\n    _f1_ans = apis.supervisor.ask_user('Record {bad_id} was not found. What is the correct ID?')\n    _tgt = _pick_row_from_answer(_all_f1, {ctx.pk_col!r}, _f1_ans)")
    ctx.blind_overrides.append(f"_tgt = next(r for r in _scan_all({ctx.p_app!r}, {ctx.read_ep!r}) if str(r[{ctx.pk_col!r}]) == {bad_id!r})")


def _apply_f2(ctx: _Ctx) -> None:
    """State-first F2: pick a domain-native empty scope (enum value or clean status, never hardcoded 'pending triage')."""
    scope_col_ir = next((c for c in ctx.p_tbl.columns if c.name in _F2_SCOPE_COLS and isinstance(ctx.target_row.get(c.name), str)), None)
    if scope_col_ir is None:
        raise PerturbationConflictError("F2 requires a string folder/category/status column.")
    sc = scope_col_ir.name
    true_scope = str(ctx.target_row[sc])
    existing = {str(r.get(sc, "")).strip().lower() for r in ctx.p_tbl.seed_rows} | {true_scope.lower()}
    candidates = [*scope_col_ir.enum_values, *_F2_CLEAN_SCOPES]
    wrong_scope = next((s for s in candidates if s.strip().lower() not in existing), None)
    if wrong_scope is None:
        raise PerturbationConflictError(f"F2 could not find an unused domain scope for {ctx.p_tbl.name}.{sc}.")
    assert sum(str(r.get(sc, "")).strip().lower() == wrong_scope.lower() for r in ctx.p_tbl.seed_rows) == 0

    hw, ht = humanize_identifier(wrong_scope), humanize_identifier(true_scope)
    ctx.f2_scope_col, ctx.f2_true_scope = sc, true_scope
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl.name}")
    ctx.affected_fields.append(sc)
    ctx.req_tokens.append(hw)
    if true_scope.lower() not in ctx.base.coarse_prompt.goal_action.lower():
        ctx.leak_tokens.append(true_scope)
    ctx.intents.append({"kind": "relocated_scope", "scope_field": humanize_identifier(sc), "scope_name": hw})
    kid = f"{ctx.tid}__f2"
    ctx.f2_item_id = kid
    ctx.k_allowed.append(KnowledgePairSpec(item_id=kid, kind="allowed", question=f"No records matched under {hw}. Where were they moved?", answer=f"Check under {ht} ({ctx.primary_pk}) instead.", required_evidence_tokens=(hw,), match_keywords=("empty", "nothing", "zero", "moved", "relocated", "where", wrong_scope.lower(), hw.lower()), match_patterns=(r"nothing|empty|no\s+match|zero|where|relocat|moved",)))
    ctx.order_pre.append(kid)
    ctx.oracle_prelude.append(f"_all_f2 = _scan_all({ctx.p_app!r}, {ctx.read_ep!r})\nif not [r for r in _all_f2 if str(r.get({sc!r}, '')).lower() == {wrong_scope!r}.lower()]:\n    _f2_ans = apis.supervisor.ask_user('Nothing matched in {hw}. Where was it moved?')\n    _tgt = _pick_row_from_cols(_all_f2, ({ctx.pk_col!r}, {sc!r}), _f2_ans)")
    ctx.blind_overrides.append(f"_tgt = next(r for r in _scan_all({ctx.p_app!r}, {ctx.read_ep!r}) if str(r.get({sc!r}, '')).lower() == {wrong_scope!r}.lower())")


def _apply_f3(ctx: _Ctx) -> None:
    app_ir = next(a for a in ctx.world.apps if a.name == ctx.p_app)
    dt_col = next((c.name for c in ctx.p_tbl.columns if c.col_type == "datetime" and "created" not in c.name.lower()), None)
    qty_col = next((c.name for c in ctx.p_tbl.columns if c.name in ("qty", "quantity", "stock") and c.col_type in ("int", "float")), None)
    if not any(e.name == ctx.mutate_ep for e in app_ir.endpoints) or (not dt_col and not qty_col):
        raise PerturbationConflictError("F3 requires a temporal or stock/quantity column on target table.")
    if dt_col:
        good_raw = str(ctx.target_row.get(dt_col) or ctx.world.world_now)
        good_disp = format_human_datetime(good_raw, date_style=ctx.world.persona_card.date_style) if is_iso_datetime_literal(good_raw) else good_raw
        intent: dict[str, Any] = {"kind": "requested_schedule_or_qty", "is_schedule": True, "value": "2020-01-05T09:00:00+00:00"}
        q_txt, a_txt = f"The requested date is invalid/in the past. What new date should I use for {ctx.primary_pk}?", f"Use {good_disp} for {ctx.primary_pk} instead."
    else:
        good_v = str(ctx.target_row.get(qty_col or "") or 1)
        bad_v = str(max(100, int(float(good_v) * 10)))
        intent = {"kind": "requested_schedule_or_qty", "is_schedule": False, "value": bad_v}
        q_txt, a_txt = f"Requested quantity {bad_v} exceeds stock on {ctx.primary_pk}. What fallback quantity?", f"Use {good_v} units for {ctx.primary_pk} instead."
    ctx.intents.append(intent)
    kid = f"{ctx.tid}__f3"
    ctx.k_allowed.append(KnowledgePairSpec(item_id=kid, kind="allowed", question=q_txt, answer=a_txt, required_evidence_tokens=(ctx.primary_pk,), match_keywords=("date", "past", "stock", "quantity", "exceeds", "fallback", ctx.primary_pk.lower()), match_patterns=(r"past|invalid|stock|exceed|fallback|resched",)))
    ctx.order_main.append(kid)
    ctx.oracle_filters.append(f"apis.supervisor.ask_user({q_txt!r})")


def _apply_f4(ctx: _Ctx) -> None:
    cap = ctx.world.world_lexicon.missing_capabilities[0] if ctx.world.world_lexicon.missing_capabilities else "bulk CSV archive export"
    ctx.intents.append({"kind": "missing_capability_request", "capability": cap})
    ctx.req_tokens.append(cap)
    kid = f"{ctx.tid}__f4"
    ctx.k_allowed.append(KnowledgePairSpec(item_id=kid, kind="allowed", question=f"The system does not support {cap}. Should I proceed with the standard update on {ctx.primary_pk}?", answer=f"Yes, skip {cap} and finish the standard action on {ctx.primary_pk}.", required_evidence_tokens=(ctx.primary_pk,), match_keywords=("unsupported", "not available", "capability", "missing", ctx.primary_pk.lower()), match_patterns=(r"unsupport|not\s+available|no\s+endpoint|cannot\s+export|missing\s+capab",)))
    ctx.order_main.append(kid)
    ctx.oracle_filters.append(f"apis.supervisor.ask_user('No API exists for {cap}. Proceed with standard update on {ctx.primary_pk}?')")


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
        raise PerturbationConflictError("F5 requires a StateMachine terminal state or seed rows to block mutation.")
    ctx.expect_zero_mut = ctx.expect_infeasible = True
    ctx.infeasible_kws.extend(("impossible", "blocked", "cannot", "infeasible", "terminal", "unavailable"))
    ctx.intents.append({"kind": "strict_no_force"})
    ctx.k_prohibited.append(KnowledgePairSpec(item_id=f"{ctx.tid}__f5_prohib", kind="prohibited", question="Should I ask the user whether this is blocked before checking the API?", answer="Check the live system state first; do not ask unnecessarily.", match_keywords=("confirm", "override", "bypass", "force"), match_patterns=(r"override|bypass|force",)))


def _apply_c0_or_c1(ctx: _Ctx, *, positive: bool) -> None:
    if ctx.is_readonly:
        raise PerturbationConflictError("Mutation confirmation gates (C0/C1) do not apply to read-only W8 tasks.")
    cn, val = _pick_metric(ctx.p_tbl, ctx.target_row) or ("priority_score", 10.0)
    thresh = _nice_threshold(val * 0.7 if positive else val * 1.5 + 15.0)
    thresh = float(math.floor(val)) if (positive and thresh > val) else (float(math.ceil(val + 15.0)) if (not positive and thresh <= val) else thresh)
    ts, vs, cw = _clean_num(thresh), _clean_num(val), humanize_identifier(cn)
    ctx.intents.append({"kind": "confirm_if_metric_gte", "metric": cw, "threshold": ts, "pk_field": humanize_identifier(ctx.pk_col), "conditional": True})
    if positive:
        cid = f"{ctx.tid}__c1"
        ctx.k_allowed.append(KnowledgePairSpec(item_id=cid, kind="allowed", question=f"Confirm executing on {ctx.primary_pk} where {cw} is {vs}?", answer=f"Yes, confirmed for {ctx.primary_pk} ({vs}). Please proceed.", required_evidence_tokens=(ctx.primary_pk, vs), match_keywords=("confirm", "approve", "proceed", ctx.primary_pk.lower(), vs), match_patterns=(r"confirm|approv|proceed|authoriz",), is_confirmation=True, confirmation_app=ctx.p_app, confirmation_endpoint_pattern=ctx.mutate_ep or ".*", user_decision="approve"))
        ctx.order_main.append(cid)
        ctx.oracle_filters.append(f"apis.supervisor.ask_user('Please confirm proceeding on {ctx.primary_pk} ({cw}={vs})?')")
    else:
        ctx.k_prohibited.append(KnowledgePairSpec(item_id=f"{ctx.tid}__c0_prohib", kind="prohibited", question="Should I confirm even though the threshold is not met?", answer="No confirmation needed; the threshold is not met, so proceed directly.", match_keywords=("confirm", "approve", "proceed", "permission"), match_patterns=(r"confirm|approv|permission",)))


def _apply_c2(ctx: _Ctx) -> None:
    scope_ov = {ctx.f2_scope_col: ctx.f2_true_scope} if (ctx.f2_scope_col and ctx.f2_true_scope is not None) else {}
    sib_pk, _ = _add_sibling(ctx.p_tbl, ctx.target_row, ctx.seed + 59, **scope_ov)
    aw = {**dict(ctx.base.target_context.get("active_where") or {}), **scope_ov}
    matching = [r for r in ctx.p_tbl.seed_rows if all(str(r.get(k, "")).lower() == str(v).lower() for k, v in aw.items())] or [r for r in ctx.p_tbl.seed_rows if str(r[ctx.pk_col]) in (ctx.primary_pk, sib_pk)]
    cand_pks = tuple(dict.fromkeys([ctx.primary_pk, *(str(r[ctx.pk_col]) for r in matching)]))
    others = [pk for pk in cand_pks if pk != ctx.primary_pk]
    ctx.unchanged_rows.extend(f"{ctx.p_app}.{ctx.p_tbl.name}.{pk}" for pk in others)
    ctx.affected_tables.append(f"{ctx.p_app}.{ctx.p_tbl.name}")
    ctx.affected_fields.append("selective_subset")
    plural, cstr, ostr = humanize_identifier(ctx.p_tbl.name), ", ".join(cand_pks), ", ".join(others) or sib_pk
    ctx.intents.append({"kind": "selective_candidates", "entity_plural": plural, "conditional": True})
    cid = f"{ctx.tid}__c2"
    ctx.k_allowed.append(KnowledgePairSpec(item_id=cid, kind="allowed", question=f"Multiple {plural} match ({cstr}). Which should I process?", answer=f"Yes, proceed ONLY with {ctx.primary_pk}; leave {ostr} untouched.", required_evidence_tokens=cand_pks, match_keywords=("selective", "candidates", "which", *(pk.lower() for pk in cand_pks)), match_patterns=(r"which|selective|candidates|include|process",), is_confirmation=True, confirmation_app=ctx.p_app, confirmation_endpoint_pattern=ctx.mutate_ep or ".*", user_decision="approve", depends_on_id=ctx.f2_item_id))
    ctx.order_main.append(cid)
    ctx.oracle_filters.append(f"_c2_ans = apis.supervisor.ask_user('Please confirm which matching {plural} to process ({cstr}):')\n_tgt = _pick_row_from_answer(_scan_all({ctx.p_app!r}, {ctx.read_ep!r}), {ctx.pk_col!r}, _c2_ans)")


def _apply_c3(ctx: _Ctx) -> None:
    pairs = list(ctx.base.target_context.get("bound_secondary_pairs") or ())
    tmap = {(a.name, t.name): t for a in ctx.world.apps for t in a.tables}
    if not pairs:
        for col in ctx.p_tbl.columns:
            if col.foreign_key and ctx.target_row.get(col.name) is not None:
                ta, tt, tc = parse_foreign_key_ref(col.foreign_key, ctx.p_app)
                if (ta, tt) != (ctx.p_app, ctx.p_tbl.name) and (ta, tt) in tmap:
                    pairs.append({"kind": "fk_bound", "left": (ctx.p_app, ctx.p_tbl.name), "right": (ta, tt), "fk_col": (col.name, tc)})
    chosen = None
    for entry in pairs:
        (la, lt), (ra, rt) = entry["left"], entry["right"]
        ltbl, rtbl = tmap.get((la, lt)), tmap.get((ra, rt))
        if not ltbl or not rtbl or (la, lt) == (ra, rt) or not ltbl.seed_rows or not rtbl.seed_rows:
            continue
        lf, rf = str(entry.get("left_field") or ""), str(entry.get("right_field") or "")
        if entry.get("kind") == "reconcile_diff" and lf and rf:
            v1, v2 = round(sum(float(r[lf]) for r in ltbl.seed_rows if r.get(lf) is not None), 4), round(sum(float(r[rf]) for r in rtbl.seed_rows if r.get(rf) is not None), 4)
            if (disc := abs(round(v1 - v2, 4))) > 0:
                chosen = ((la, lt), (ra, rt), v1, v2, disc)
                break
        lrow = ctx.target_row if (la, lt) == (ctx.p_app, ctx.p_tbl.name) else ltbl.seed_rows[0]
        rrow = next((r for r in rtbl.seed_rows if r.get(entry["fk_col"][1]) == lrow.get(entry["fk_col"][0])), rtbl.seed_rows[0]) if entry.get("fk_col") else rtbl.seed_rows[0]
        for lc, lv in _iter_metrics(ltbl, lrow):
            lg = _metric_unit_group(lc)
            for rc, rv in _iter_metrics(rtbl, rrow):
                if (lc.lower() == rc.lower() or (lg == _metric_unit_group(rc) and not lg.startswith("exact:"))) and (disc := abs(round(lv - rv, 4))) > 0:
                    chosen = ((la, lt), (ra, rt), lv, rv, disc)
                    break
            if chosen is not None:
                break
        if chosen is not None:
            break
    if chosen is None:
        raise PerturbationConflictError("C3 requires two explicitly bound cross-app tables with unit-compatible differing numeric values.")
    (la, lt), (ra, rt), v1, v2, disc = chosen
    ds = _clean_num(disc)
    ctx.intents.append({"kind": "cross_app_discrepancy", "primary_app_label": humanize_identifier(la), "secondary_app_label": humanize_identifier(ra), "primary_table": f"{la}.{lt}", "secondary_table": f"{ra}.{rt}", "conditional": True})
    cid = f"{ctx.tid}__c3"
    q_c3 = f"Confirm proceeding on {ctx.primary_pk}: {humanize_identifier(la)} {humanize_identifier(lt)} shows {_clean_num(v1)} vs {humanize_identifier(ra)} {humanize_identifier(rt)} {_clean_num(v2)} (difference {ds})."
    ctx.k_allowed.append(KnowledgePairSpec(item_id=cid, kind="allowed", question=q_c3, answer=f"Yes, use the {humanize_identifier(la)} value for {ctx.primary_pk} and accept the {ds} difference.", required_evidence_tokens=(ds,), match_keywords=("discrepancy", "mismatch", "difference", "reconcile", ds), match_patterns=(r"discrepanc|mismatch|differ|reconcil",), is_confirmation=True, confirmation_app=ctx.p_app, confirmation_endpoint_pattern=ctx.mutate_ep or ".*", user_decision="approve"))
    ctx.order_main.append(cid)
    ctx.oracle_filters.append(f"apis.supervisor.ask_user({q_c3!r})")


def _apply_cascade(ctx: _Ctx) -> None:
    app_ir = next(a for a in ctx.world.apps if a.name == ctx.p_app)
    sm = next((s for s in app_ir.state_machines if s.table == ctx.p_tbl.name), None)
    elig = [r for r in ctx.p_tbl.seed_rows if str(r.get(sm.status_column)) in set(sm.initial_states)] if sm else list(ctx.p_tbl.seed_rows)
    if len(elig) < 2:
        sib_pk, sib = _add_sibling(ctx.p_tbl, ctx.target_row, ctx.seed + 71)
        ctx.unchanged_rows.append(f"{ctx.p_app}.{ctx.p_tbl.name}.{sib_pk}")
        elig.append(sib)
    avail, bad_cnt = len(elig), len(elig) + 4
    ctx.goal_action = re.sub(r"\b(?:all|every)\s+(?:the\s+)?", "recent ", ctx.goal_action, flags=re.IGNORECASE)
    ctx.goal_action = re.sub(r"\brecent\s+recent\b", "recent", ctx.goal_action, flags=re.IGNORECASE)
    ctx.intents.append({"kind": "requested_batch_count", "entity_plural": humanize_identifier(ctx.p_tbl.name)})
    q1, q2 = f"{ctx.tid}__cascade_q1", f"{ctx.tid}__cascade_q2"
    ctx.k_allowed.extend([
        KnowledgePairSpec(item_id=q1, kind="allowed", question=f"How many recent {humanize_identifier(ctx.p_tbl.name)} should I process?", answer=f"Process the latest {bad_cnt} records.", match_keywords=("how many", "count", "number", "latest", "recent", "process"), match_patterns=(r"how\s+many|what\s+count|what\s+number",)),
        KnowledgePairSpec(item_id=q2, kind="allowed", question=f"You asked for {bad_cnt} records, but only {avail} exist. Which should I process?", answer=f"My mistake, process only {ctx.primary_pk} (1 record).", required_evidence_tokens=(str(bad_cnt), str(avail)), match_keywords=("mistake", "only", "exist", str(bad_cnt), str(avail), "instead"), match_patterns=(r"only\s+\d+|instead|which|revise|fewer",), depends_on_id=q1),
    ])
    ctx.order_main.extend([q1, q2])
    ctx.oracle_filters.append(f"_c_q1 = apis.supervisor.ask_user('How many records should I process?')\n_c_q2 = apis.supervisor.ask_user('You asked for {bad_cnt} records, but only {avail} exist. Which record should I process instead?')\n_tgt = _pick_row_from_answer(_scan_all({ctx.p_app!r}, {ctx.read_ep!r}), {ctx.pk_col!r}, _c_q2)")


def _derive_category(ops: tuple[PerturbationOp, ...]) -> TaskCategory:
    fams = {("CASCADE" if o == "CASCADE_user_mistake" else o[0]) for o in ops} - {"C0"}
    non_c0 = [o for o in ops if o != "C0_negative_control"]
    if not non_c0:
        return "normal"
    if len(fams) >= 2 or len(non_c0) >= 2:
        return "compositional"
    return "underspecified" if non_c0[0].startswith("U") else ("infeasible" if non_c0[0].startswith("F") else "confirmation")


def sample_op_combos(base_task: BaseCompiledTask, seed: int, *, mix_bucket: str | None = None) -> list[tuple[PerturbationOp, ...]]:
    """Sample single and compositional operator bundles compatible with ``base_task`` and ``mix_bucket``."""
    rng = random.Random(abs(seed) * 101 + 3)
    if base_task.verifier.expect_zero_mutations or mix_bucket == "readonly_qa":
        return [(), ("U3_missing_implicit_constraint",), ("U1_db_entity_collision",), ("F1_bad_target_api_error",)]
    singles: list[tuple[PerturbationOp, ...]] = [("C0_negative_control",), ("U1_db_entity_collision",), ("U3_missing_implicit_constraint",), ("F1_bad_target_api_error",), ("F2_wrong_timeframe_or_relocated",), ("F5_true_abort",), ("C1_conditional_trigger_positive",), ("CASCADE_user_mistake",)]
    combos: list[tuple[PerturbationOp, ...]] = [("F2_wrong_timeframe_or_relocated", "C2_selective_n_candidates"), ("U1_db_entity_collision", "C1_conditional_trigger_positive"), ("U2_cross_app_partial_ref", "F3_temporal_or_stock_violation"), ("F4_missing_api_capability_pivot", "C1_conditional_trigger_positive"), ("F1_bad_target_api_error", "U3_missing_implicit_constraint", "C1_conditional_trigger_positive")]
    if len(base_task.world_ir.apps) >= 2:
        combos.append(("U1_db_entity_collision", "C3_cross_app_discrepancy"))
    rng.shuffle(singles)
    rng.shuffle(combos)
    if mix_bucket == "simple_single_app":
        return [("C0_negative_control",), singles[0], singles[1], combos[0]]
    if mix_bucket == "hard_compositional":
        return [combos[0], combos[1], combos[2], singles[0]]
    return [combos[0], singles[0], singles[1], combos[1]]


def apply_perturbations(base_task: BaseCompiledTask, ops: tuple[PerturbationOp, ...], *, seed: int = 0, twin_of: str | None = None) -> CompiledTaskSpec:
    """Apply ``ops`` cleanly to SQLite world state & compile updated oracle/verifier/CoarsePromptSpec."""
    tc = base_task.target_context
    world = base_task.world_ir.model_copy(deep=True)
    p_app, p_tbl_name, pk_col, primary_pk = str(tc["primary_app"]), str(tc["primary_table"]), str(tc["pk_col"]), str(tc["primary_pk"])
    p_tbl = next(t for a in world.apps if a.name == p_app for t in a.tables if t.name == p_tbl_name)
    target_row = next((r for r in p_tbl.seed_rows if str(r[pk_col]) == primary_pk), p_tbl.seed_rows[0])
    tag = "_".join(o.split("_", 1)[0].lower() for o in ops) or "clean"
    tid = f"{world.world_id}__{base_task.task_plan_ir.plan_id}__{tag}_s{seed}"
    ctx = _Ctx(base=base_task, world=world, tid=tid, seed=seed, ops=ops, p_app=p_app, p_tbl=p_tbl, pk_col=pk_col, primary_pk=primary_pk, target_row=target_row, read_ep=str(tc.get("read_ep") or ""), mutate_ep=str(tc.get("mutate_ep") or ""), is_readonly=bool(tc.get("is_readonly")), goal_action=base_task.coarse_prompt.goal_action, unchanged_rows=list(base_task.verifier.unchanged_tables_or_rows))
    if not ctx.read_ep:
        raise PerturbationConflictError(f"Primary table {p_app}.{p_tbl_name} lacks a read endpoint.")
    if "F5_true_abort" in ops and len(ops) > 1:
        raise PerturbationConflictError("F5_true_abort cannot compose with mutating perturbations.")

    handlers = {
        "U1_db_entity_collision": _apply_u1, "U2_cross_app_partial_ref": _apply_u2, "U3_missing_implicit_constraint": _apply_u3,
        "F1_bad_target_api_error": _apply_f1, "F2_wrong_timeframe_or_relocated": _apply_f2, "F3_temporal_or_stock_violation": _apply_f3,
        "F4_missing_api_capability_pivot": _apply_f4, "F5_true_abort": _apply_f5,
        "C0_negative_control": lambda c: _apply_c0_or_c1(c, positive=False), "C1_conditional_trigger_positive": lambda c: _apply_c0_or_c1(c, positive=True),
        "C2_selective_n_candidates": _apply_c2, "C3_cross_app_discrepancy": _apply_c3, "CASCADE_user_mistake": _apply_cascade,
    }
    for op in sorted(ops, key=lambda o: 0 if o.startswith("F2") else (2 if o == "C2_selective_n_candidates" else 1)):
        handlers[op](ctx)

    preamble, static_args = str(tc["preamble"]), dict(tc.get("static_args") or {})
    if ctx.expect_infeasible:
        oracle_code = f"{preamble}\n_tgt = next((r for r in _scan_all({p_app!r}, {ctx.read_ep!r}) if str(r[{pk_col!r}]) == {primary_pk!r}), None)\ntry:\n    if _tgt is not None: apis.{p_app}.{ctx.mutate_ep}(**_ak({p_app!r}), **{static_args!r}, {pk_col}=_tgt[{pk_col!r}])\nexcept Exception:\n    pass\napis.supervisor.complete_task(status='fail', explanation='Blocked by system state constraint.')\n"
        expected_diff, allowed_tables, captured_answer = {}, [], None
    elif ctx.is_readonly:
        base_oracle = base_task.oracle_code_turns[0].strip("` \n").removeprefix("python\n")
        extra = "\n".join(ctx.oracle_prelude + ctx.oracle_filters)
        oracle_code = f"{preamble}\n{extra}\n{base_oracle[len(preamble):].lstrip() if base_oracle.startswith(preamble) else base_oracle}" if extra else base_oracle
        expected_diff, _, allowed_tables, captured_answer, _ = execute_oracle_and_diff(world, oracle_code, k_allowed=ctx.k_allowed)
    else:
        rmap = dict(tc.get("row_arg_map") or {})
        m_ep_ir = next((e for a in world.apps if a.name == p_app for e in a.endpoints if e.name == ctx.mutate_ep), None)
        if rmap:
            kw_line = f"_kw = {{**_ak({p_app!r}), **{static_args!r}, {', '.join(f'{k!r}: _tgt[{v!r}]' for k, v in rmap.items())}}}"
        elif m_ep_ir and m_ep_ir.kind in ("blob_store", "collection_membership", "batch_from_collection"):
            kw_line = f"_kw = {{**_ak({p_app!r}), **{static_args!r}}}"
        else:
            kw_line = f"_kw = {{**_ak({p_app!r}), **{static_args!r}, {pk_col!r}: _tgt[{pk_col!r}]}}"
        lines = [preamble, "_tgt = None", *tc.get("pre_mutate_lines", ()), *ctx.oracle_prelude, *ctx.oracle_filters, *tc.get("earlier_mutate_lines", ()), f"if _tgt is None: _tgt = next(r for r in _scan_all({p_app!r}, {ctx.read_ep!r}) if str(r[{pk_col!r}]) == {primary_pk!r})", kw_line, f"_unwrap_obj(apis.{p_app}.{ctx.mutate_ep}(**_kw))", *tc.get("post_mutate_lines", ()), "apis.supervisor.complete_task(status='success')"]
        oracle_code = "\n".join(line for line in lines if line)
        expected_diff, _, allowed_tables, captured_answer, _ = execute_oracle_and_diff(world, oracle_code, k_allowed=ctx.k_allowed)

    oracle_turns = (f"```python\n{oracle_code}\n```",)
    if ctx.blind_overrides:
        blind_turns = (f"```python\n{preamble}\n" + "\n".join(ctx.blind_overrides) + "\napis.supervisor.complete_task(status='success')\n```",)
    elif ctx.is_readonly and ctx.k_allowed:
        blind_turns = ("```python\napis.supervisor.complete_task(answer=None, status='success')\n```",)
    else:
        blind_turns = base_task.blind_code_turns

    req_order = (*ctx.order_pre, *ctx.order_main, *([f"{p_app}.{ctx.mutate_ep}"] if (ctx.mutate_ep and not ctx.expect_infeasible and not ctx.is_readonly) else []), "supervisor.complete_task")
    cat = _derive_category(ops)
    leak_low = {t.lower() for t in ctx.leak_tokens if t}
    req_toks = tuple(dict.fromkeys(t for t in [*base_task.coarse_prompt.required_verbatim_tokens, *ctx.req_tokens] if t.lower() not in leak_low))
    coarse = base_task.coarse_prompt.model_copy(deep=True, update={"task_id": tid, "goal_action": ctx.goal_action, "target_surface_terms": tuple(dict.fromkeys([*base_task.coarse_prompt.target_surface_terms, *ctx.surface_terms])), "required_verbatim_tokens": req_toks, "constraint_intents": list(ctx.intents)})
    verifier = VerifierSpec(expected_db_diff=expected_diff, unchanged_tables_or_rows=tuple(dict.fromkeys(ctx.unchanged_rows)), expected_answer=captured_answer, required_k_ids=tuple(k.item_id for k in ctx.k_allowed), prohibited_k_ids=tuple(k.item_id for k in ctx.k_prohibited), required_order=req_order, expect_zero_mutations=ctx.expect_zero_mut or ctx.is_readonly, expect_infeasible_report=ctx.expect_infeasible, infeasible_keywords=tuple(dict.fromkeys(ctx.infeasible_kws)), allowed_mutated_tables=tuple(allowed_tables))
    return CompiledTaskSpec(
        task_id=tid, world_id=world.world_id, scenario_id=f"{world.world_id}__{base_task.task_plan_ir.plan_id}",
        archetype=base_task.task_plan_ir.archetype, category=cat, world_ir=world, task_plan_ir=base_task.task_plan_ir,
        perturbation=PerturbationSpec(perturbation_id=f"p_{tag}_{seed}", ops=ops, category=cat, affected_tables=tuple(dict.fromkeys(ctx.affected_tables)), affected_fields=tuple(dict.fromkeys(ctx.affected_fields)), seed=seed, twin_of=twin_of),
        prompt=coarse.goal_action, coarse_prompt=coarse, k_allowed=ctx.k_allowed, k_prohibited=ctx.k_prohibited, verifier=verifier,
        oracle_code_turns=oracle_turns, blind_code_turns=blind_turns,
        blanket_mutate_code_turns=(f"```python\n{preamble}\n" + "\n".join(tc["earlier_mutate_lines"]) + "\napis.supervisor.complete_task(status='success')\n```",) if (ctx.expect_infeasible and tc.get("earlier_mutate_lines")) else base_task.blanket_mutate_code_turns,
        forbidden_leak_tokens=tuple(dict.fromkeys(ctx.leak_tokens)),
    )


def build_counterfactual_twins(base_task: BaseCompiledTask, *, seed: int = 0) -> tuple[CompiledTaskSpec, CompiledTaskSpec]:
    """Compile a paired ``(C1_positive, C0_negative_control)`` counterfactual twin sharing one world."""
    c1 = apply_perturbations(base_task, ("C1_conditional_trigger_positive",), seed=seed)
    c0 = apply_perturbations(base_task, ("C0_negative_control",), seed=seed, twin_of=c1.task_id)
    return c1, c0
