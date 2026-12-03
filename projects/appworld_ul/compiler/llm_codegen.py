"""Live-LLM WorldIR / TaskPlanIR generation orchestrator with iterative compiler repair loops."""

import json
import random
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import ValidationError

from projects.appworld_ul.compiler.axes import (
    sample_app_dialect_overrides,
    sample_occupation_and_city,
    sample_region,
    sample_setting_kind,
    sample_writing_profile,
)
from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST, validate_world_ir
from projects.appworld_ul.compiler.fake_data import (
    fake_email,
    fake_org_identity,
    fake_person_name,
    is_safe_synthetic_text,
    strip_trailing_parenthetical,
    to_ascii_slug,
    to_ascii_text,
)
from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.perturbations import (
    PerturbationConflictError,
    _is_identifier_column,
    apply_perturbations,
    build_counterfactual_twins,
)
from projects.appworld_ul.compiler.pool import CompiledAppPool
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import (
    LLMClient,
    ensure_required_verbatim_tokens_in_prompt,
    ensure_required_write_literals_in_prompt,
    extract_json_dict,
    hydrate_db_prose_6b,
    phrase_knowledge_6c,
    repair_prompt_identifiers,
    validate_and_repair_prompt_6a,
    write_prompt_6a,
)
from projects.appworld_ul.compiler.providers import BudgetExceededError
from projects.appworld_ul.compiler.row_expander import expand_world_rows
from projects.appworld_ul.compiler.schema import (
    ALL_API_MESSINESS,
    ALL_ERROR_DIALECTS,
    ALL_PAGE_SIZES,
    ALL_RESPONSE_DIALECTS,
    CompiledTaskSpec,
    ComplexityTier,
    PerturbationOp,
    TaskPlanIR,
    WorkflowArchetype,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import is_mutating_endpoint
from projects.appworld_ul.compiler.secrets import SecretNotFoundError
from projects.appworld_ul.compiler.workflows import WorkflowCompileError, compile_task_plan


@dataclass
class PipelineFunnelMetrics:
    """Per-stage pass/fail funnel telemetry across live compiler & validation iterations."""

    worlds_attempted: int = 0
    worlds_schema_valid: int = 0
    worlds_consistency_passed: int = 0
    prose_6b_attempted: int = 0
    prose_6b_passed: int = 0
    plans_attempted: int = 0
    plans_compiled: int = 0
    plans_proof_gate_passed: int = 0
    prose_6a_attempted: int = 0
    prose_6a_passed: int = 0
    prose_6c_attempted: int = 0
    prose_6c_passed: int = 0
    linter_attempted: int = 0
    linter_passed: int = 0
    usersim_checks_attempted: int = 0
    usersim_checks_passed: int = 0
    failure_events: list[dict[str, Any]] = field(default_factory=list)
    _lock: Any = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def inc(self, field_name: str, delta: int = 1) -> None:
        with self._lock:
            current = getattr(self, field_name)
            setattr(self, field_name, int(current) + int(delta))

    def record_failure(self, stage: str, detail: str, *, context: str = "") -> None:
        with self._lock:
            self.failure_events.append({"stage": stage, "context": context, "detail": detail[:600]})

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "worlds_attempted": self.worlds_attempted,
                "worlds_schema_valid": self.worlds_schema_valid,
                "worlds_consistency_passed": self.worlds_consistency_passed,
                "prose_6b_attempted": self.prose_6b_attempted,
                "prose_6b_passed": self.prose_6b_passed,
                "plans_attempted": self.plans_attempted,
                "plans_compiled": self.plans_compiled,
                "plans_proof_gate_passed": self.plans_proof_gate_passed,
                "prose_6a_attempted": self.prose_6a_attempted,
                "prose_6a_passed": self.prose_6a_passed,
                "prose_6c_attempted": self.prose_6c_attempted,
                "prose_6c_passed": self.prose_6c_passed,
                "linter_attempted": self.linter_attempted,
                "linter_passed": self.linter_passed,
                "usersim_checks_attempted": self.usersim_checks_attempted,
                "usersim_checks_passed": self.usersim_checks_passed,
                "failure_count": len(self.failure_events),
                "failure_events": list(self.failure_events),
            }


def _compute_batch_filter_candidates(app: Any, tbl: Any) -> list[dict[str, Any]]:
    """Find up to 3 compact 2-4 row batch predicates leaving >=1 mutable row untouched."""
    if len(tbl.seed_rows) < 4:
        return []
    sm = next((s for s in app.state_machines if s.table == tbl.name), None)
    init_set = set(sm.initial_states) if sm is not None else None
    mutable_rows = (
        [r for r in tbl.seed_rows if str(r.get(sm.status_column)) in init_set]
        if sm is not None and init_set is not None
        else list(tbl.seed_rows)
    )
    if len(mutable_rows) < 3:
        return []

    slices: list[tuple[dict[str, Any], list[dict[str, Any]]]] = (
        [
            ({sm.status_column: st}, [r for r in mutable_rows if r.get(sm.status_column) == st])
            for st in sm.initial_states
        ]
        if sm is not None
        else [({}, mutable_rows)]
    )
    prose_cols = set(tbl.prose_columns) | ({tbl.prose_target_column} if tbl.prose_target_column else set())
    seen_keys: set[str] = set()

    def _add_cand(bucket: list[tuple[int, dict[str, Any]]], cand: dict[str, Any], match_count: int) -> None:
        sig = json.dumps(cand, sort_keys=True)
        if sig not in seen_keys:
            seen_keys.add(sig)
            bucket.append((abs(match_count - 3), cand))

    discrete_cands: list[tuple[int, dict[str, Any]]] = []
    for col in tbl.columns:
        if (
            col.name in (tbl.primary_key, tbl.owner_column)
            or col.name in prose_cols
            or (sm is not None and col.name == sm.status_column)
            or col.col_type not in ("str", "enum", "bool")
        ):
            continue
        for base_where, slice_rows in slices:
            by_val: dict[Any, int] = {}
            for row in slice_rows:
                val = row.get(col.name)
                if val is not None and val != "" and not (isinstance(val, str) and len(val) > 40):
                    by_val[val] = by_val.get(val, 0) + 1
            for val, cnt in by_val.items():
                if 2 <= cnt <= 4 and cnt < len(slice_rows):
                    _add_cand(discrete_cands, {"where": {**base_where, col.name: val}, "match_count": cnt}, cnt)

    discrete_cands.sort(key=lambda item: (item[0], json.dumps(item[1], sort_keys=True)))
    out = [c for _, c in discrete_cands[:3]]
    if len(out) >= 2:
        return out

    numeric_cands: list[tuple[int, dict[str, Any]]] = []
    for col in tbl.columns:
        if col.col_type not in ("int", "float") or _is_identifier_column(col, tbl):
            continue
        for base_where, slice_rows in slices:
            pool_rows = [
                r
                for r in slice_rows
                if isinstance(r.get(col.name), (int, float)) and not isinstance(r.get(col.name), bool)
            ]
            if len(pool_rows) < 3:
                continue
            for cutoff in sorted({r[col.name] for r in pool_rows}):
                cnt = sum(1 for r in pool_rows if float(r[col.name]) >= float(cutoff))
                if 2 <= cnt <= 4 and cnt < len(pool_rows):
                    cand = {
                        **({"where": dict(base_where)} if base_where else {}),
                        "gte": {col.name: cutoff},
                        "match_count": cnt,
                    }
                    _add_cand(numeric_cands, cand, cnt)

    numeric_cands.sort(key=lambda item: (item[0], json.dumps(item[1], sort_keys=True)))
    out.extend(c for _, c in numeric_cands[: max(0, 3 - len(out))])
    return out


def _summarize_world_for_planner(world_ir: WorldIR) -> dict[str, Any]:
    """Build a compact grounded view of ``world_ir`` for TaskPlanIR generation (Call #2)."""
    apps_summary: list[dict[str, Any]] = []
    for app in world_ir.apps:
        tables_info = []
        for tbl in app.tables:
            tbl_entry: dict[str, Any] = {
                "name": tbl.name,
                "primary_key": tbl.primary_key,
                "owner_column": tbl.owner_column,
                "columns": [
                    {
                        "name": c.name,
                        "col_type": c.col_type,
                        "enum_values": list(c.enum_values),
                        "foreign_key": c.foreign_key,
                    }
                    for c in tbl.columns
                ],
                "numeric_metric_columns": [
                    c.name for c in tbl.columns if not _is_identifier_column(c, tbl) and c.col_type in ("int", "float")
                ],
                "prose_columns": list(tbl.prose_columns),
                "prose_embedded_fields": list(tbl.prose_embedded_fields),
                "prose_target_column": tbl.prose_target_column,
                "sample_pks": [r.get(tbl.primary_key) for r in tbl.seed_rows[:5]],
                "sample_rows": [dict(r) for r in tbl.seed_rows[:4]],
                "row_count": len(tbl.seed_rows),
            }
            batch_cands = _compute_batch_filter_candidates(app, tbl)
            if batch_cands:
                tbl_entry["batch_filter_candidates"] = batch_cands
            tables_info.append(tbl_entry)
        sms_info = [
            {
                "name": sm.name,
                "table": sm.table,
                "status_column": sm.status_column,
                "initial_states": list(sm.initial_states),
                "terminal_states": list(sm.terminal_states),
                "transitions": [
                    {"action": tr.action_name, "from": tr.from_state, "to": tr.to_state} for tr in sm.transitions
                ],
            }
            for sm in app.state_machines
        ]
        eps_info = [
            {
                "name": ep.name,
                "kind": ep.kind,
                "table": ep.table,
                "action_name": ep.action_name,
                "date_column": ep.date_column,
                "filterable_columns": list(ep.filterable_columns),
                "search_columns": list(ep.search_columns),
                "required_fields": list(ep.required_fields),
                "writable_fields": list(ep.writable_fields),
                "validators": [v.model_dump() for v in ep.validators],
                "membership_spec": ep.membership_spec.model_dump() if ep.membership_spec else None,
                "blob_spec": ep.blob_spec.model_dump() if ep.blob_spec else None,
                "batch_spec": ep.batch_spec.model_dump() if ep.batch_spec else None,
            }
            for ep in app.endpoints
        ]
        apps_summary.append(
            {
                "name": app.name,
                "description": app.description,
                "requires_login": app.requires_login,
                "response_dialect": (
                    app.response_dialect if app.response_dialect is not None else world_ir.response_dialect
                ),
                "page_size": app.page_size if app.page_size is not None else world_ir.page_size,
                "tables": tables_info,
                "state_machines": sms_info,
                "endpoints": eps_info,
            }
        )
    return {
        "world_id": world_ir.world_id,
        "domain": world_ir.domain,
        "world_now": world_ir.world_now,
        "owner_email": world_ir.owner_profile.email,
        "naming_style": world_ir.naming_style,
        "response_dialect": world_ir.response_dialect,
        "page_size": world_ir.page_size,
        "apps": apps_summary,
    }


def generate_world_persona(
    seed: int,
    domain_hint: str = "",
    *,
    b_task: int | None = None,
) -> dict[str, Any]:
    """Generate a deterministic, multi-region owner persona, Faker job/city, writing profile, and world_now clock."""
    persona_seed = seed * 7919 + sum(ord(c) for c in domain_hint)
    rng = random.Random(persona_seed)
    region = sample_region(persona_seed)
    setting_kind = sample_setting_kind(persona_seed)
    occupation, city = sample_occupation_and_city(persona_seed, region)
    writing_profile = sample_writing_profile(persona_seed, b_task=b_task)

    full_name = fake_person_name(persona_seed, locale=region.faker_locale)
    parts = full_name.split()
    first, last = parts[0], parts[-1]
    org_display, _org_slug, email_domain = fake_org_identity(persona_seed + 17, locale=region.faker_locale)

    base_dt = datetime(2024, 3, 1, 8, 0, tzinfo=timezone(timedelta(hours=region.tz_offset_hours)))
    offset_days = rng.randint(1, 820)
    offset_mins = rng.randint(0, 10) * 35 + rng.randint(0, 29)
    world_now = (base_dt + timedelta(days=offset_days, minutes=offset_mins)).isoformat()

    handle = to_ascii_slug(f"{first[0]}{last}") or "operator"
    email = fake_email(full_name, email_domain)
    persona_card = {
        "backstory": "",
        "setting_kind": setting_kind,
        "occupation": occupation,
        "region": region.code,
        "city": city,
        "currency": region.currency,
        "unit_system": region.unit_system,
        "date_style": region.date_style,
        **writing_profile,
    }
    return {
        "organization": org_display,
        "email_domain": email_domain,
        "world_now": world_now,
        "owner_profile": {
            "name": full_name,
            "email": email,
            "handle": handle,
            "role": occupation,
            "timezone": region.timezone,
        },
        "persona_card": persona_card,
    }


_GENERIC_STATUS_QUALIFIERS: frozenset[str] = frozenset(
    {
        "queued",
        "dispatched",
        "draft",
        "submitted",
        "approved",
        "rejected",
        "open",
        "closed",
        "pending",
        "active",
        "inactive",
        "cancelled",
        "canceled",
        "completed",
        "in_progress",
        "in progress",
        "triaged",
        "in_repair",
        "in repair",
        "planned",
        "en_route",
        "en route",
        "logged",
        "verified",
        "resolved",
        "scrapped",
        "delivered",
        "aborted",
        "scheduled",
        "passed",
        "failed",
    }
)


def _collect_world_status_terms(raw_world: Any) -> set[str]:
    """Collect all StateMachineIR state names from a raw WorldIR dict for qualifier filtering."""
    statuses: set[str] = set()
    if not isinstance(raw_world, dict):
        return statuses
    for app in raw_world.get("apps") or ():
        if not isinstance(app, dict):
            continue
        for sm in app.get("state_machines") or ():
            if not isinstance(sm, dict):
                continue
            for key in ("states", "initial_states", "terminal_states"):
                for st in sm.get(key) or ():
                    if isinstance(st, str) and st.strip():
                        statuses.add(st.strip().lower())
            for tr in sm.get("transitions") or ():
                if not isinstance(tr, dict):
                    continue
                for key in ("from_state", "to_state"):
                    val = tr.get(key)
                    if isinstance(val, str) and val.strip():
                        statuses.add(val.strip().lower())
    return statuses


def _is_status_qualifier(text: str, blocked_statuses: frozenset[str]) -> bool:
    norm_space = re.sub(r"[_\-\s]+", " ", text.strip().lower()).strip()
    norm_snake = norm_space.replace(" ", "_")
    if norm_space in blocked_statuses or norm_snake in blocked_statuses:
        return True
    return any(tok in blocked_statuses for tok in norm_space.split())


def normalize_world_lexicon(raw: Any, *, forbidden_statuses: Sequence[str] | set[str] = ()) -> dict[str, Any]:
    """Sanitize and normalize optional ``world_lexicon`` output from Call 1 into a strict WorldLexiconIR dict."""
    if not isinstance(raw, dict):
        return {"record_titles": [], "row_modifiers": [], "qualifier_pairs": [], "missing_capabilities": []}

    blocked_statuses = set(_GENERIC_STATUS_QUALIFIERS)
    for st in forbidden_statuses:
        clean_st = re.sub(r"[_\-\s]+", " ", str(st or "").strip().lower()).strip()
        if clean_st:
            blocked_statuses.add(clean_st)
            blocked_statuses.add(clean_st.replace(" ", "_"))
    blocked_frozen = frozenset(blocked_statuses)

    def _clean_list(items: Any, *, max_items: int, strip_parens: bool = False, snake: bool = False) -> list[str]:
        if not isinstance(items, (list, tuple)):
            return []
        out: list[str] = []
        seen: set[str] = set()
        for item in items:
            raw_text = to_ascii_text(item)
            if not raw_text or not is_safe_synthetic_text(raw_text):
                continue
            text = strip_trailing_parenthetical(raw_text).strip("()[] ") if strip_parens else raw_text
            if snake:
                text = to_ascii_slug(text, sep="_")
            if not text or not is_safe_synthetic_text(text):
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(text)
            if len(out) >= max_items:
                break
        return out

    pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    raw_pairs = raw.get("qualifier_pairs")
    if isinstance(raw_pairs, (list, tuple)):
        for entry in raw_pairs:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                continue
            a = strip_trailing_parenthetical(to_ascii_text(entry[0])).strip("()[] ")
            b = strip_trailing_parenthetical(to_ascii_text(entry[1])).strip("()[] ")
            if not a or not b or a.lower() == b.lower():
                continue
            if not (is_safe_synthetic_text(a) and is_safe_synthetic_text(b)):
                continue
            if _is_status_qualifier(a, blocked_frozen) or _is_status_qualifier(b, blocked_frozen):
                continue
            key = (a.lower(), b.lower())
            if key in seen_pairs or (key[1], key[0]) in seen_pairs:
                continue
            seen_pairs.add(key)
            pairs.append((a, b))
            if len(pairs) >= 12:
                break

    return {
        "record_titles": _clean_list(raw.get("record_titles"), max_items=16, strip_parens=True),
        "row_modifiers": _clean_list(raw.get("row_modifiers"), max_items=16, strip_parens=True),
        "qualifier_pairs": pairs,
        "missing_capabilities": _clean_list(raw.get("missing_capabilities"), max_items=8, snake=True),
    }


def _default_axes(seed: int) -> dict[str, Any]:
    return {
        "response_dialect": ALL_RESPONSE_DIALECTS[seed % len(ALL_RESPONSE_DIALECTS)],
        "error_dialect": ALL_ERROR_DIALECTS[(seed // 4) % len(ALL_ERROR_DIALECTS)],
        "api_messiness": ALL_API_MESSINESS[(seed // 16) % len(ALL_API_MESSINESS)],
        "page_size": ALL_PAGE_SIZES[(seed // 64) % len(ALL_PAGE_SIZES)],
        "naming_style": "camelCase" if (seed % 2 == 1) else "snake_case",
        "id_style": ("prefixed", "numeric", "slug")[seed % 3],
    }


_WORLD_IR_SYSTEM_MSG = (
    "You are Call #1 of the AppWorld-UL v2 World Compiler. Output ONE COMPACT single-line minified JSON object "
    "(NO pretty-printing newlines/indentation) matching WorldIR (schema_version='v2', extra keys FORBIDDEN).\n"
    "Exact WorldIR fields:\n"
    "  schema_version='v2', world_id, domain, domain_tags (list[str]), world_now (ISO-8601 with tz offset matching world_persona.world_now), "
    "owner_profile (copy world_persona.owner_profile {name, email, handle, role, timezone}; when world_persona.persona_card.setting_kind=='work', set BOTH owner_profile.role and persona_card.occupation to a realistic domain-native job title matching domain_hint instead of keeping an unrelated random job; when setting_kind=='personal', keep world_persona.persona_card.occupation verbatim), response_dialect, error_dialect, api_messiness, page_size (int in [3,5,8,10]), "
    "naming_style ('snake_case'|'camelCase'), id_style ('prefixed'|'numeric'|'slug'), apps (3 compact AppIR items), "
    "world_lexicon ({record_titles: ~12 domain-authentic record titles, row_modifiers: ~10 domain-authentic branch/tier/location/shift modifiers, "
    "qualifier_pairs: ~6 contrasting [a, b] 2-tuples of entity/location/segment/shift qualifiers for disambiguation "
    "(e.g. ['East Dock', 'West Dock'], ['Commercial', 'Residential'], ['Morning Crew', 'Night Crew']; "
    "NEVER workflow or state-machine statuses like open/closed/pending/approved/completed/queued/dispatched), "
    "missing_capabilities: ~4 plausible domain-native snake_case missing capability verbs/prefixes}), "
    "persona_card (copy world_persona.persona_card and write a coherent 2-3 sentence backstory tying together the user, their city/occupation/setting_kind, and the apps in this world).\n"
    "Exact AppIR fields: {name, description, domain_tags, requires_login (bool), tables (1-2 concise tables/app), state_machines, endpoints (<= 6 if 1 table, <= 8 if 2 tables)} — OMIT per-app dialect fields (the compiler assigns per-app dialect overrides automatically); NEVER emit an 'optional' key.\n"
    "Exact ColumnIR: {name, col_type ('str'|'int'|'float'|'bool'|'datetime'|'enum'), nullable (bool), enum_values ([] unless enum; NEVER null), foreign_key (null or 'table.col'|'app.table.col'), default}.\n"
    "Exact TableIR: {name, primary_key, columns (5-7 concise columns), owner_column ('owner_email' MUST be in columns, or null), prose_columns ([] unless world_features.require_prose_embedded), prose_embedded_fields ([] unless world_features.require_prose_embedded), prose_target_column (null unless prose_columns non-empty), seed_rows (3 compact rows)}.\n"
    "Exact StateMachineIR: {name, table, status_column (must match enum column), states, initial_states, terminal_states, "
    "transitions: [{from_state, to_state, action_name, allow_self_loop: false, guards: [], delta: [], also_update: [], emit_row: [], idempotent: false}]}.\n"
    "Exact ValidatorRule (only if needed; ALWAYS prefer validators: [] unless strictly needed; NEVER invent validator kinds like positive_amount/non_negative_amount/date_order): "
    "{kind ('fk_exists'|'datetime_must_be_future'|'lte_field'|'budget_lte_limit'|'qty_lte_stock'|'unique_key'|'status_in'|'immutable_if_status_in'), field, target_table: null, target_column: null, compare_field: null, lookup_field: null, allowed_values: [], message: ''}. "
    "NEVER use 'allowed', 'values', 'rule', or 'params' keys — use 'kind' and 'allowed_values'. For ANY cross-app target_table in ValidatorRule or membership_spec, ALWAYS qualify as 'app.table' (e.g. 'card_registry.member_cards').\n"
    "CRITICAL TYPE RULES: NEVER output null for list/str fields unless nullable (table='', enum_values=[], filterable_columns=[], required_fields=[], optional_fields=[], writable_fields=[], validators=[]). "
    "TransitionRule.guards, delta, also_update, emit_row MUST be JSON lists [] (NEVER strings, dicts, bools, or null).\n"
    "Exact EndpointIR: {name, kind ('login'|'list_paginated'|'search'|'get_by_id'|'aggregate_compute'|'create'|'update'|'delete'|'state_transition'|'collection_membership'|'blob_store'), "
    "description, table ('' ONLY for login; NON-EMPTY table name for all others), requires_auth, date_column (null or datetime column name), filterable_columns, search_columns, required_fields, optional_fields, writable_fields, validators, state_machine, action_name, membership_spec, blob_spec}.\n"
    "COMPACTNESS RULE (2000-3500 tokens total): Keep 1 primary table per app (add a 2nd table ONLY when needed for prose_embedded_fields, collection_membership join table, or blob_store). "
    "For each StateMachineIR, emit ONE generic 'state_transition' endpoint with action_name=null, state_machine='<sm_name>', table='<tbl>', and empty validators: [] — DO NOT emit 4 separate transition endpoints per action.\n"
    "Optional container endpoints when world_features.require_container_endpoint is true (prefer Pattern A, or Pattern B): \n"
    "  - Pattern A (blob_store, preferred): dedicated table [blob_id, path, content, owner_email, updated_at] (all extra cols nullable/defaulted) with 3 endpoints: action='list_path', 'read', 'write', blob_spec={table, action, path_column:'path', content_column:'content'}.\n"
    "  - Pattern B (collection_membership): dedicated 2-FK join table [mem_id, container_id, member_id, owner_email, added_at] (ZERO extra required non-null columns without defaults) where container_target_table and member_target_table reference OTHER existing tables using 'app.table' for cross-app refs (NEVER the join table itself), with a 'list_paginated' endpoint on the join table PLUS 'add' and 'remove' (and optionally 'list') collection_membership endpoints with membership_spec={table, action, container_fk, member_fk, container_target_table, member_target_table, extra_fields:[]}.\n"
    "Mandatory consistency invariants:\n"
    "1. NEVER use any name in banned_names. Include 3 domain-authentic apps (or min..max in app_count_range). Copy world_persona.owner_profile and world_persona.world_now verbatim.\n"
    "2. Every table has >= 3 seed_rows; every StateMachine table MUST have >= 2 seed_rows in an initial (non-terminal) state as negative-control siblings; every domain entity/actionable table (except minimal 2-FK join/blob tables) MUST have a string label column (title/subject/name) AND a non-negative domain numeric metric column (amount/total/price/fee/hours/points/stock/qty — NEVER just an ID/FK column).\n"
    "3. All historical dates (created_at, updated_at, sent_at) <= world_now, and created_at <= updated_at <= scheduled_at. When world_features.require_temporal_columns is true, include a non-historical datetime column (e.g. scheduled_at or due_at) with >= 1 future seed row (> world_now) and an update endpoint with writable_fields including ONLY mutable non-status columns.\n"
    "4. All foreign_key values must exist in target seed_rows, with matching owner_email (and if owner_column='owner_email', 'owner_email' MUST appear in columns). Cross-app foreign keys MUST use 'app.table.col'.\n"
    "5. Every AppIR MUST have 'login' plus 'list_paginated'/'get_by_id' covering all tables. If world_features.require_search_and_date is true, include at least one 'search' endpoint and set date_column on a list/search endpoint.\n"
    "6. Use ONE generic state_transition endpoint (action_name=null) per StateMachineIR so every non-self transition is callable. Every non-terminal state MUST reach a terminal state; terminal states MUST have NO outgoing non-self transitions. Every final state with NO outgoing transitions (e.g. 'paid', 'approved', 'completed', 'void', 'rejected') MUST be listed in terminal_states so DEADLOCK_STATE never fires.\n"
    "7. NEVER expose status_column in 'update' (always specify non-empty writable_fields omitting status_column), and OMIT status_column from 'create' required_fields/optional_fields/writable_fields so it auto-defaults cleanly to initial_states[0] without validators.\n"
    "8. If world_features.require_prose_embedded is true, pick 1 communication/note table, include 'list_paginated', 'get_by_id', AND an 'update' (or 'state_transition') endpoint on that table (NOT create-only), set prose_columns=['body'], prose_target_column='body', prose_embedded_fields=[1-2 hidden field names present in columns], and put '<FILL_PROSE>' on >= 2 rows (while keeping valid values in those hidden columns). Otherwise leave prose_columns=[] and prose_embedded_fields=[].\n"
    "9. Keep all seed_rows strings realistic and domain-natural; NEVER use synthetic/meta markers such as 'auto-generated', 'secondary control', 'priority batch', 'standard archive', 'decoy', 'dummy_', 'fake_target', or '-alt1' suffixes."
)

_TASK_PLAN_SYSTEM_MSG = (
    "You are Call #2 of the AppWorld-UL v2 World Compiler. Given world_summary, target archetype, and complexity_tier, output ONE valid JSON object matching TaskPlanIR "
    "(extra keys are FORBIDDEN).\n"
    "Exact TaskPlanIR fields:\n"
    "  plan_id (str), archetype (exact requested string), complexity_tier ('single_write'|'multi_app_write'|'batch_multi_row', matching requested complexity_tier), primary_apps (list[str]), target_table (str), target_pk (str PK value of the primary target row e.g. '1' or 'INV-101', NOT column name), "
    "ul_slots (list, keep empty []), summary_goal (natural 1-sentence plain-English goal using English domain words instead of raw camelCase/snake_case app/table identifiers and stating concrete non-status mutate static_args values explicitly for ALL mutate steps, without UL hints or meta labels such as 'auto-generated', 'secondary control', 'priority batch', 'standard archive', 'decoy', or 'dummy_'; NEVER include pagination hints such as 'the whole list, not just the first page', NEVER volunteer negative-exclusion hints such as 'skip X' or 'record Y is wrong, don't touch it', and keep any static string write values concise: <= 1 short phrase/sentence, never multi-sentence essays), steps (list[PlanStepIR]).\n"
    "Exact PlanStepIR fields: {step_id, op, app, endpoint, table, params, depends_on}.\n"
    "Closed DSL step ops & exact params:\n"
    "  - login: app='<app>', params={}\n"
    "  - scan_all: app='<app>', endpoint='<list_paginated|search ep>', params={'out_var': 'rows_v', 'filter': {}}\n"
    "  - filter: params={'in_var': 'rows_v', 'out_var': 'picked', 'where': {'<pk_or_col>': '<exact_val_from_sample_rows>'}, optional 'gte'/'lte'/'gt'/'lt': {'<col>': <val>}, optional 'after_now_col': '<dt_col>', optional 'before_now_col': '<dt_col>'}\n"
    "  - set_diff: params={'out_var': 'diff_v', 'left_var': '...', 'right_var': '...', 'left_key': '...', 'right_key': '...'}\n"
    "  - aggregate: params={'out_var': 'agg_v', 'in_var': '...', 'mode': 'count'|'sum'|'reconcile_diff', 'field': '...', 'other_var': '...' (required for reconcile_diff), 'other_field': '...'}\n"
    "  - parse_prose: params={'in_var': '...', 'out_var': 'parsed_v', 'prose_column': 'body', 'patterns': {'field': 'regex_with_1_group'}}\n"
    "  - mutate: app='<app>', endpoint='<state_transition|create|update|delete|collection_membership|blob_store ep>', params={'in_var': 'picked', 'row_arg_map': {'<pk_col>': '<pk_col>'}, 'static_args': {}, 'out_var': 'mut_res'}\n"
    "  - complete: params={'answer': null | '$var:agg_v' | '$len:picked', 'status': 'success'}\n"
    "Complexity tier guidance:\n"
    "  - single_write: for mutating archetypes (W1-W7), filter down to 1 target row via target_pk and execute 1 mutate step.\n"
    "  - multi_app_write: emit 2 sequential mutate steps touching 2 DISTINCT tables/apps (include BOTH apps in primary_apps, filter each target to 1 valid row, ensure BOTH mutate steps produce non-empty DB diffs, and state explicit concrete write values for BOTH writes in summary_goal; set target_table/target_pk to the final mutate step's target).\n"
    "  - batch_multi_row: filter 2 to 4 matching rows (prefer choosing a filter from tables[].batch_filter_candidates, or a non-PK filter leaving clean non-matching mutable rows untouched) and mutate all matched rows via ONE mutate step with in_var='<filtered_var>'; set target_pk to the first matched PK and state the group criteria naturally in summary_goal.\n"
    "Archetype-specific guidance:\n"
    "  - W5_temporal_arithmetic: check sample_rows datetimes vs world_summary.world_now — use after_now_col ONLY if >= 1 row has dt > world_now (otherwise before_now_col), filter to target row(s), and mutate a DIFFERENT value/state so DB diff is non-empty.\n"
    "  - W6_container_lifecycle: use a mutating blob_store (action='write'|'move'|'delete'|'attach_to_record') or collection_membership (action='add'|'remove') or batch_from_collection endpoint. NEVER call scan_all on a collection_membership(action='list') endpoint without filter[container_fk]; scan a list_paginated endpoint (e.g. on parent/container/member table) or omit in_var when passing complete static_args. For collection_membership 'add', pass a NEW (container_fk, member_fk) pair NOT already present in sample_rows; for 'remove', pass an EXISTING pair from sample_rows.\n"
    "  - W7_prose_extraction_action: scan_all the table with prose_target_column, run parse_prose (e.g. patterns={'val': '([A-Za-z0-9-]+)'}) on prose_target_column to find/identify the row, filter to target row(s), and mutate a DIFFERENT column (to a NEW value) or run state_transition with an 'update' or 'state_transition' endpoint (NEVER call 'create' on an existing seeded row, NEVER update a column back to its already-seeded value, and NEVER put '$var:...' inside static_args).\n"
    "Critical rules:\n"
    "1. Use ONLY real apps, tables, columns, endpoints, and sample_rows values from world_summary.\n"
    "2. Do NOT add ask_user steps or UL constraint text in TaskPlanIR (the perturbation engine injects those automatically).\n"
    "3. For mutating archetypes (W1-W7): never mutate all rows of a table (keep at least 1 mutable row untouched). Set complete.params.answer to null (or a scalar '$len:picked'/'$var:agg_v', NOT '$var:mut_res').\n"
    "4. For state_transition mutate steps: check state_machines[].transitions (action -> from) and filter ONLY rows whose status equals the transition's 'from' state.\n"
    "5. For W8_readonly_analytical_qa: include ZERO mutate steps and set complete.params.answer to '$var:agg_v' or '$len:picked' (non-null computed answer). reconcile_diff accepts both row-list vars and prior scalar sum vars."
)


def _check_world_features_and_persona(
    world_ir: WorldIR,
    world_features: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    errs: list[dict[str, Any]] = []
    owner_name_l = world_ir.owner_profile.name.strip().lower()
    owner_email_l = world_ir.owner_profile.email.strip().lower()
    if owner_name_l == "dana whitfield" or "northgate" in owner_email_l or "northgate" in world_ir.world_id.lower():
        errs.append(
            {
                "code": "STALE_DEFAULT_PERSONA",
                "path": "owner_profile",
                "message": "Do not recycle static placeholder persona/org names; use world_persona verbatim.",
            }
        )
    if not world_features:
        return errs
    if world_features.get("require_prose_embedded"):
        prose_tables = [
            (a, t) for a in world_ir.apps for t in a.tables if t.prose_embedded_fields and t.prose_target_column
        ]
        if not prose_tables:
            errs.append(
                {
                    "code": "MISSING_PROSE_EMBEDDED_TABLE",
                    "path": "apps.tables",
                    "message": "world_features.require_prose_embedded=true requires 1 table with prose_columns=['body'], prose_target_column='body', and non-empty prose_embedded_fields.",
                }
            )
        else:
            has_prose_mutate = any(
                ep.table == t.name and ep.kind in ("update", "delete", "state_transition")
                for a, t in prose_tables
                for ep in a.endpoints
            )
            if not has_prose_mutate:
                errs.append(
                    {
                        "code": "MISSING_PROSE_MUTATE_ENDPOINT",
                        "path": "apps.endpoints",
                        "message": "The prose_embedded table must include an 'update' or 'state_transition' endpoint (not create-only).",
                    }
                )
    if world_features.get("require_temporal_columns"):
        has_dt = any(
            c.col_type == "datetime"
            and c.name.strip().lower()
            not in {
                "created_at",
                "updated_at",
                "createdat",
                "updatedat",
                "created_time",
                "updated_time",
                "createdtime",
                "updatedtime",
                "sent_at",
                "sentat",
            }
            for a in world_ir.apps
            for t in a.tables
            for c in t.columns
        )
        if not has_dt:
            errs.append(
                {
                    "code": "MISSING_TEMPORAL_COLUMN",
                    "path": "apps.tables",
                    "message": "world_features.require_temporal_columns=true requires a datetime column such as scheduled_at or due_at with future rows.",
                }
            )
    if world_features.get("require_container_endpoint"):
        mutating_containers = [
            (a, ep)
            for a in world_ir.apps
            for ep in a.endpoints
            if (
                (
                    ep.kind == "blob_store"
                    and ep.blob_spec
                    and ep.blob_spec.action in ("write", "move", "delete", "attach_to_record")
                )
                or (
                    ep.kind == "collection_membership"
                    and ep.membership_spec
                    and ep.membership_spec.action in ("add", "remove")
                )
                or ep.kind == "batch_from_collection"
            )
        ]
        if not mutating_containers:
            errs.append(
                {
                    "code": "MISSING_MUTATING_CONTAINER_ENDPOINT",
                    "path": "apps.endpoints",
                    "message": "world_features.require_container_endpoint=true requires a mutating blob_store (write/move/delete) or collection_membership (add/remove) endpoint.",
                }
            )
        else:
            has_uncond_read = any(
                (
                    ep.kind in ("list_paginated", "search")
                    and ep.table
                    == (
                        c_ep.table
                        or (
                            c_ep.blob_spec.table
                            if c_ep.blob_spec
                            else (c_ep.membership_spec.table if c_ep.membership_spec else "")
                        )
                    )
                )
                or (ep.kind == "blob_store" and ep.blob_spec and ep.blob_spec.action == "list_path")
                for c_app, c_ep in mutating_containers
                for ep in c_app.endpoints
            )
            if not has_uncond_read:
                errs.append(
                    {
                        "code": "MISSING_CONTAINER_LIST_PAGINATED",
                        "path": "apps.endpoints",
                        "message": "Container/blob table must also include a list_paginated, search, or blob_store(list_path) read endpoint.",
                    }
                )
    if world_features.get("require_search_and_date"):
        has_search = any(ep.kind == "search" for a in world_ir.apps for ep in a.endpoints)
        has_date_ep = any(bool(ep.date_column) for a in world_ir.apps for ep in a.endpoints)
        if not has_search or not has_date_ep:
            errs.append(
                {
                    "code": "MISSING_SEARCH_OR_DATE_PARAM",
                    "path": "apps.endpoints",
                    "message": "world_features.require_search_and_date=true requires a 'search' endpoint and date_column on a read endpoint.",
                }
            )
    return errs


def generate_world_ir(
    llm: LLMClient,
    *,
    domain_hint: str = "operations",
    axes: dict[str, Any] | None = None,
    avoid_names: Sequence[str] = (),
    avoid_endpoints: Sequence[str] = (),
    enforce_app_count: bool = True,
    min_apps: int = 3,
    max_apps: int = 5,
    run_runtime_smoke: bool = True,
    max_attempts: int = 3,
    blueprint: dict[str, Any] | None = None,
    funnel: PipelineFunnelMetrics | None = None,
    seed: int = 0,
    persona: dict[str, Any] | None = None,
    world_features: dict[str, Any] | None = None,
) -> WorldIR:
    """Prompt an ``LLMClient`` for a ``WorldIR`` JSON and iteratively repair against ``validate_world_ir``."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1.")
    target_axes = dict(axes) if axes is not None else _default_axes(seed)
    world_persona = dict(persona) if persona is not None else generate_world_persona(seed, domain_hint)
    if funnel is not None:
        funnel.inc("worlds_attempted")

    previous_errors: list[dict[str, Any]] = []
    previous_draft: dict[str, Any] | None = None
    for attempt in range(1, max_attempts + 1):
        req_payload: dict[str, Any] = {
            "stage": "1_WORLD_IR_GEN",
            "attempt": attempt,
            "max_attempts": max_attempts,
            "domain_hint": domain_hint,
            "world_persona": world_persona,
            "axes": target_axes,
            "app_count_range": [min_apps, max_apps] if enforce_app_count else None,
            "banned_names": sorted(set(APPWORLD_BANLIST) | set(avoid_names)),
            "avoid_endpoints": list(avoid_endpoints),
            "previous_errors": previous_errors,
        }
        if world_features:
            req_payload["world_features"] = dict(world_features)
        if blueprint is not None:
            req_payload["domain_blueprint"] = blueprint
        if previous_draft is not None:
            draft_json = json.dumps(previous_draft, ensure_ascii=False)
            if len(draft_json) <= 10000:
                req_payload["previous_draft"] = previous_draft

        try:
            raw_text = llm.complete(
                system=_WORLD_IR_SYSTEM_MSG,
                user=json.dumps(req_payload, ensure_ascii=False, sort_keys=True),
                json_mode=True,
            )
            raw_dict = extract_json_dict(raw_text)
            if "world_lexicon" in raw_dict:
                raw_dict["world_lexicon"] = normalize_world_lexicon(
                    raw_dict.get("world_lexicon"),
                    forbidden_statuses=_collect_world_status_terms(raw_dict),
                )
            base_card = dict(world_persona.get("persona_card") or {})
            raw_card = raw_dict.get("persona_card")
            merged_card = {**base_card, **(raw_card if isinstance(raw_card, dict) else {})}
            setting_kind = str(base_card.get("setting_kind") or merged_card.get("setting_kind") or "").strip()
            raw_owner = raw_dict.get("owner_profile")
            if setting_kind == "work":
                cand_occ = ""
                if isinstance(raw_card, dict):
                    cand_occ = str(raw_card.get("occupation") or "").strip()
                if not cand_occ and isinstance(raw_owner, dict):
                    cand_occ = str(raw_owner.get("role") or "").strip()
                if cand_occ and 2 <= len(cand_occ) <= 80 and is_safe_synthetic_text(cand_occ):
                    merged_card["occupation"] = cand_occ
                    if isinstance(raw_owner, dict):
                        raw_owner["role"] = cand_occ
                elif base_card.get("occupation"):
                    merged_card["occupation"] = str(base_card["occupation"]).strip()
            else:
                if base_card.get("occupation"):
                    merged_card["occupation"] = str(base_card["occupation"]).strip()
                base_role = str((world_persona.get("owner_profile") or {}).get("role") or "").strip()
                if base_role and isinstance(raw_owner, dict):
                    raw_owner["role"] = base_role
            if not str(merged_card.get("backstory") or "").strip():
                owner_name = str(world_persona.get("owner_profile", {}).get("name") or "The user")
                occ = str(merged_card.get("occupation") or "coordinator")
                city = str(merged_card.get("city") or "the local office")
                setting_lbl = "personal errands" if merged_card.get("setting_kind") == "personal" else "daily work"
                app_names = ", ".join(
                    str(a.get("name", "")).replace("_", " ")
                    for a in (raw_dict.get("apps") or ())
                    if isinstance(a, dict) and a.get("name")
                )
                merged_card["backstory"] = (
                    f"{owner_name} is a {occ} based in {city} managing {setting_lbl} across {app_names or domain_hint}."
                )
            if merged_card:
                raw_dict["persona_card"] = merged_card
            if isinstance(raw_dict.get("apps"), list):
                for app_idx, app_entry in enumerate(raw_dict["apps"]):
                    if not isinstance(app_entry, dict):
                        continue
                    if app_entry.get("optional") is None:
                        app_entry.pop("optional", None)
                    has_override = any(
                        app_entry.get(k) is not None
                        for k in ("response_dialect", "error_dialect", "api_messiness", "page_size")
                    )
                    if not has_override:
                        overrides = sample_app_dialect_overrides(
                            seed,
                            app_index=app_idx,
                            world_axes=target_axes,
                        )
                        app_entry.update(overrides)
            world_ir = WorldIR.model_validate(raw_dict)
            if funnel is not None:
                funnel.inc("worlds_schema_valid")
        except (BudgetExceededError, SecretNotFoundError):
            raise
        except (ValueError, ValidationError) as exc:
            if isinstance(exc, ValidationError):
                concise_msg = "; ".join(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:10])
            else:
                concise_msg = str(exc)[:1000]
            err = {"code": "SCHEMA_OR_JSON_ERROR", "path": "world", "message": concise_msg}
            previous_errors = [err]
            if funnel is not None:
                funnel.record_failure(
                    "1_WORLD_IR_GEN",
                    concise_msg,
                    context=f"{domain_hint}:attempt={attempt}",
                )
            continue

        previous_draft = raw_dict
        report = validate_world_ir(
            world_ir,
            avoid_names=tuple(avoid_names),
            avoid_endpoints=tuple(avoid_endpoints),
            enforce_app_count=enforce_app_count,
            min_apps=min_apps,
            max_apps=max_apps,
            run_runtime_smoke=run_runtime_smoke,
        )
        feature_errs = _check_world_features_and_persona(world_ir, world_features)
        if report.ok and not feature_errs:
            if funnel is not None:
                funnel.inc("worlds_consistency_passed")
            return world_ir
        previous_errors = [
            *({"code": i.code, "path": i.path, "message": i.message} for i in report.issues),
            *feature_errs,
        ]
        if funnel is not None:
            err_msg = "; ".join(f"{e['code']}@{e['path']}: {e['message']}" for e in previous_errors[:6])
            funnel.record_failure(
                "CONSISTENCY_VERIFIER",
                err_msg,
                context=f"{world_ir.world_id}:attempt={attempt}",
            )

    raise RuntimeError(
        f"generate_world_ir failed after {max_attempts} attempts for domain_hint={domain_hint!r}: {previous_errors}"
    )


def _check_archetype_plan_contract(
    world_ir: WorldIR,
    plan: TaskPlanIR,
    archetype: WorkflowArchetype,
    *,
    complexity_tier: ComplexityTier = "single_write",
) -> str | None:
    if archetype == "W7_prose_extraction_action" and not any(s.op == "parse_prose" for s in plan.steps):
        return "W7_prose_extraction_action requires a parse_prose step over a prose_target_column."
    if archetype == "W5_temporal_arithmetic" and not any(
        s.op == "filter" and (s.params.get("after_now_col") or s.params.get("before_now_col")) for s in plan.steps
    ):
        return "W5_temporal_arithmetic requires a filter step with after_now_col or before_now_col."
    if archetype == "W6_container_lifecycle":
        has_container_eps = any(
            ep.kind in ("collection_membership", "blob_store", "batch_from_collection")
            for a in world_ir.apps
            for ep in a.endpoints
        )
        if has_container_eps:
            ep_kinds = {(a.name, ep.name): ep.kind for a in world_ir.apps for ep in a.endpoints}
            used_container = any(
                s.op == "mutate"
                and ep_kinds.get((s.app, s.endpoint))
                in ("collection_membership", "blob_store", "batch_from_collection")
                for s in plan.steps
            )
            if not used_container:
                return "W6_container_lifecycle must mutate a collection_membership, blob_store, or batch_from_collection endpoint when available."

    if archetype != "W8_readonly_analytical_qa":
        mutate_steps = [s for s in plan.steps if s.op == "mutate"]
        if complexity_tier == "multi_app_write":
            if len(mutate_steps) < 2:
                return "complexity_tier='multi_app_write' requires 2 sequential mutate steps across 2 distinct tables/apps."
            ep_tbls = {(a.name, ep.name): ep.table for a in world_ir.apps for ep in a.endpoints}
            targets = {(s.app, ep_tbls.get((s.app, s.endpoint)) or s.table) for s in mutate_steps}
            if len(targets) < 2:
                return "complexity_tier='multi_app_write' mutate steps must touch 2 distinct (app, table) targets."
            mut_capable_apps = {a.name for a in world_ir.apps if any(is_mutating_endpoint(e) for e in a.endpoints)}
            if len(mut_capable_apps) >= 2 and len({s.app for s in mutate_steps}) < 2:
                return "complexity_tier='multi_app_write' must touch 2 distinct apps when >=2 mutating apps exist."
            missing_pa = [s.app for s in mutate_steps if s.app and s.app not in plan.primary_apps]
            if missing_pa:
                return f"complexity_tier='multi_app_write' requires all mutated apps {missing_pa} in primary_apps."
        elif complexity_tier == "batch_multi_row":
            if not mutate_steps or not mutate_steps[-1].params.get("in_var"):
                return "complexity_tier='batch_multi_row' requires a mutate step iterating over a filtered 'in_var' of 2-4 rows."
    return None


def generate_task_plan_ir(
    llm: LLMClient,
    world_ir: WorldIR,
    *,
    archetype: WorkflowArchetype = "W1_multi_hop_join_mutate",
    ul_slots: Sequence[PerturbationOp] = (),
    complexity_tier: ComplexityTier = "single_write",
    seed: int = 0,
    op_params: dict[str, Any] | None = None,
    validate_proof_gate: bool = True,
    max_attempts: int = 3,
    funnel: PipelineFunnelMetrics | None = None,
) -> TaskPlanIR:
    """Prompt an ``LLMClient`` for a ``TaskPlanIR`` grounded in ``world_ir`` and repair via Proof Gate."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1.")
    if funnel is not None:
        funnel.inc("plans_attempted")
    eff_tier: ComplexityTier = "single_write" if archetype == "W8_readonly_analytical_qa" else complexity_tier
    world_summary = _summarize_world_for_planner(world_ir)
    previous_errors: list[dict[str, Any]] = []
    previous_draft: dict[str, Any] | None = None
    for attempt in range(1, max_attempts + 1):
        req_payload: dict[str, Any] = {
            "stage": "2_TASK_PLAN_IR_GEN",
            "attempt": attempt,
            "max_attempts": max_attempts,
            "archetype": archetype,
            "complexity_tier": eff_tier,
            "ul_slots": list(ul_slots),
            "world_summary": world_summary,
            "previous_errors": previous_errors,
        }
        constraints: list[str] = []
        if set(ul_slots) & {
            "U3_missing_implicit_constraint",
            "C1_conditional_trigger_positive",
            "C0_negative_control",
        }:
            constraints.append("target_table MUST have non-empty numeric_metric_columns in world_summary")
        if eff_tier == "multi_app_write":
            constraints.append(
                "Emit 2 sequential mutate steps touching 2 distinct tables/apps, both listed in primary_apps, "
                "both producing non-empty DB diffs; prefer update/state_transition as the FINAL mutate step on "
                "target_table (with list_paginated/search and numeric_metric_columns when ul_slots require one) "
                "rather than create/blob_store."
            )
        elif eff_tier == "batch_multi_row":
            constraints.append(
                "Filter 2-4 matching rows (prefer batch_filter_candidates) leaving clean non-matching mutable rows untouched, and mutate all matched rows via in_var."
            )
        if constraints:
            req_payload["constraints"] = constraints
        if previous_draft is not None and len(json.dumps(previous_draft, ensure_ascii=False)) <= 8000:
            req_payload["previous_draft"] = previous_draft

        try:
            raw_text = llm.complete(
                system=_TASK_PLAN_SYSTEM_MSG,
                user=json.dumps(req_payload, ensure_ascii=False, sort_keys=True),
                json_mode=True,
            )
            raw_dict = extract_json_dict(raw_text)
            previous_draft = raw_dict
            plan = TaskPlanIR.model_validate(raw_dict)
            if plan.complexity_tier != eff_tier:
                plan = plan.model_copy(update={"complexity_tier": eff_tier})
            arch_err = _check_archetype_plan_contract(world_ir, plan, archetype, complexity_tier=eff_tier)
            if arch_err is not None:
                previous_errors = [{"code": "ARCHETYPE_CONTRACT_ERROR", "path": "task_plan", "message": arch_err}]
                if funnel is not None:
                    funnel.record_failure(
                        "2_TASK_PLAN_IR_GEN",
                        arch_err,
                        context=f"{world_ir.world_id}:{archetype}:attempt={attempt}",
                    )
                continue
            base = compile_task_plan(world_ir, plan)
            if eff_tier == "multi_app_write" and len(base.verifier.expected_db_diff) < 2:
                msg = (
                    f"multi_app_write mutated only {len(base.verifier.expected_db_diff)} table(s) "
                    f"({list(base.verifier.expected_db_diff.keys())}); both mutate steps must produce non-empty DB diffs across 2 distinct tables."
                )
                previous_errors = [{"code": "MULTI_APP_WRITE_ERROR", "path": "task_plan", "message": msg}]
                if funnel is not None:
                    funnel.record_failure(
                        "2_TASK_PLAN_IR_GEN",
                        msg,
                        context=f"{world_ir.world_id}:{archetype}:attempt={attempt}",
                    )
                continue
            if eff_tier == "batch_multi_row":
                p_app = base.target_context.get("primary_app") or ""
                p_tbl_n = base.target_context.get("primary_table") or ""
                matched_pks = base.target_context.get("target_pks") or []
                p_tbl_ir = next(
                    (t for a in world_ir.apps if a.name == p_app for t in a.tables if t.name == p_tbl_n),
                    None,
                )
                total_rows = len(p_tbl_ir.seed_rows) if p_tbl_ir is not None else 0
                if not (2 <= len(matched_pks) <= 4) or (total_rows > 0 and len(matched_pks) >= total_rows):
                    msg = (
                        f"batch_multi_row matched {len(matched_pks)} row(s) out of {total_rows} in {p_app}.{p_tbl_n}; "
                        "must match 2-4 rows while leaving >=1 mutable row untouched (prefer batch_filter_candidates)."
                    )
                    previous_errors = [{"code": "BATCH_MULTI_ROW_ERROR", "path": "task_plan", "message": msg}]
                    if funnel is not None:
                        funnel.record_failure(
                            "2_TASK_PLAN_IR_GEN",
                            msg,
                            context=f"{world_ir.world_id}:{archetype}:attempt={attempt}",
                        )
                    continue
            if funnel is not None:
                funnel.inc("plans_compiled")
            cand = apply_perturbations(base, ul_slots, seed=seed, op_params=op_params)
            if validate_proof_gate:
                gate = run_proof_gate(cand)
                if not gate.passed:
                    previous_errors = [
                        {"code": "PROOF_GATE_FAILED", "path": "proof_gate", "message": "; ".join(gate.failures)}
                    ]
                    if funnel is not None:
                        funnel.record_failure(
                            "PROOF_GATE",
                            "; ".join(gate.failures),
                            context=f"{world_ir.world_id}:{archetype}:attempt={attempt}",
                        )
                    continue
                if funnel is not None:
                    funnel.inc("plans_proof_gate_passed")
            return plan
        except (BudgetExceededError, SecretNotFoundError):
            raise
        except (ValueError, ValidationError, WorkflowCompileError, PerturbationConflictError) as exc:
            previous_errors = [{"code": "PLAN_COMPILE_ERROR", "path": "task_plan", "message": str(exc)}]
            if funnel is not None:
                funnel.record_failure(
                    "2_TASK_PLAN_IR_GEN",
                    str(exc),
                    context=f"{world_ir.world_id}:{archetype}:attempt={attempt}",
                )

    raise RuntimeError(
        f"generate_task_plan_ir failed after {max_attempts} attempts for world={world_ir.world_id!r}: "
        f"{previous_errors}"
    )


def _coarse_prompt_signature(cand: CompiledTaskSpec) -> tuple[Any, ...]:
    cp = cand.coarse_prompt
    return (
        cand.task_plan_ir.plan_id,
        cp.goal_action,
        cp.required_verbatim_clauses,
        cp.required_verbatim_tokens,
        cp.required_write_literals,
        cp.style_persona,
        cp.style_clarity,
        cp.style_noise,
        json.dumps(cp.constraint_intents, sort_keys=True),
        json.dumps(cp.persona_context, sort_keys=True),
        json.dumps(cp.natural_target_hints, sort_keys=True),
    )


def _finalize_with_prose_and_lint(
    cand: CompiledTaskSpec,
    *,
    active_prose_llm: LLMClient,
    pre_6b: WorldIR,
    post_6b: WorldIR,
    funnel: PipelineFunnelMetrics | None = None,
    shared_prompt: str | None = None,
    prompt_cache: dict[tuple[Any, ...], str] | None = None,
    prompt_cache_lock: Any | None = None,
    decision_validator: Any | None = None,
) -> CompiledTaskSpec:
    sig = _coarse_prompt_signature(cand)
    cached_prompt: str | None = None
    if shared_prompt is None and prompt_cache is not None:
        if prompt_cache_lock is not None:
            with prompt_cache_lock:
                cached_prompt = prompt_cache.get(sig)
        else:
            cached_prompt = prompt_cache.get(sig)

    if shared_prompt is not None:
        prompt_text = shared_prompt
    elif cached_prompt is not None:
        prompt_text = cached_prompt
    else:
        if funnel is not None:
            funnel.inc("prose_6a_attempted")
        prompt_text = write_prompt_6a(cand.coarse_prompt, active_prose_llm)
        if decision_validator is not None:
            prompt_text = validate_and_repair_prompt_6a(
                prompt_text, cand.coarse_prompt, active_prose_llm, decision_validator
            )
        if funnel is not None:
            funnel.inc("prose_6a_passed")
        if prompt_cache is not None:
            if prompt_cache_lock is not None:
                with prompt_cache_lock:
                    prompt_cache[sig] = prompt_text
            else:
                prompt_cache[sig] = prompt_text

    schema_idents = [a.name for a in cand.world_ir.apps] + [t.name for a in cand.world_ir.apps for t in a.tables]
    preserve_toks = [
        *cand.coarse_prompt.required_verbatim_tokens,
        *(v for _, v in cand.coarse_prompt.required_write_literals),
    ]
    prompt_text = repair_prompt_identifiers(
        prompt_text,
        schema_identifiers=schema_idents,
        preserve_tokens=preserve_toks,
    )
    date_style = str((cand.coarse_prompt.persona_context or {}).get("date_style") or "MM/DD/YYYY")
    prompt_text = ensure_required_write_literals_in_prompt(
        prompt_text, cand.coarse_prompt.required_write_literals, date_style=date_style
    )
    prompt_text = ensure_required_verbatim_tokens_in_prompt(prompt_text, cand.coarse_prompt.required_verbatim_tokens)

    verifier_summary = {
        "expect_zero_mutations": cand.verifier.expect_zero_mutations,
        "expect_infeasible_report": cand.verifier.expect_infeasible_report,
    }
    combined_k = [*cand.k_allowed, *cand.k_prohibited]
    if funnel is not None and combined_k:
        funnel.inc("prose_6c_attempted")
    persona_6c = {
        **cand.world_ir.persona_card.model_dump(),
        **(cand.coarse_prompt.persona_context or {}),
        "owner_name": cand.world_ir.owner_profile.name,
    }
    phrased_all = (
        phrase_knowledge_6c(prompt_text, verifier_summary, combined_k, active_prose_llm, persona_card=persona_6c)
        if combined_k
        else []
    )
    n_allowed = len(cand.k_allowed)
    k_allowed_phrased = phrased_all[:n_allowed]
    k_prohib_phrased = phrased_all[n_allowed:]
    if funnel is not None and combined_k:
        funnel.inc("prose_6c_passed")

    final_task = cand.model_copy(
        update={
            "prompt": prompt_text,
            "k_allowed": k_allowed_phrased,
            "k_prohibited": k_prohib_phrased,
        }
    )
    if funnel is not None:
        funnel.inc("linter_attempted")
    lint = lint_compiled_task(
        final_task,
        pre_6b_world_ir=pre_6b,
        post_6b_world_ir=post_6b,
        rerun_oracle=True,
    )
    if not lint.ok:
        detail = "; ".join(f"{i.code}: {i.message}" for i in lint.issues)
        if funnel is not None:
            funnel.record_failure("LEAK_LINTER", detail, context=final_task.task_id)
        raise RuntimeError(f"Linter rejected {final_task.task_id}: {detail}")
    if funnel is not None:
        funnel.inc("linter_passed")
    return final_task


def compile_world_and_tasks_pipeline(
    llm: LLMClient,
    *,
    domain_hints: Sequence[str] = ("operations",),
    num_worlds: int | None = None,
    tasks_per_world: int = 1,
    archetypes: Sequence[WorkflowArchetype] = ("W1_multi_hop_join_mutate",),
    ul_op_schedules: Sequence[Sequence[PerturbationOp]] = ((),),
    pool: CompiledAppPool | None = None,
    distractor_count: int = 0,
    seed: int = 42,
    split: str = "train_synth",
    axes_list: Sequence[dict[str, Any]] | None = None,
    avoid_names: Sequence[str] = (),
    avoid_endpoints: Sequence[str] = (),
    enforce_app_count: bool = True,
    max_attempts: int = 3,
    prose_llm: LLMClient | None = None,
    blueprints: Sequence[dict[str, Any]] | None = None,
    funnel: PipelineFunnelMetrics | None = None,
    twin_task_indices: Sequence[int] = (),
    extra_variants_by_index: dict[int, Sequence[Sequence[PerturbationOp]]] | None = None,
    world_features_list: Sequence[dict[str, Any] | None] | None = None,
    target_rows_range: tuple[int, int] | None = None,
) -> list[CompiledTaskSpec]:
    """Run the end-to-end v2 LLM compiler pipeline from domain hints/blueprints through Proof Gate, 6A/6B/6C, and Linter."""
    active_prose_llm = prose_llm if prose_llm is not None else llm
    world_count = num_worlds if num_worlds is not None else len(domain_hints)
    active_pool = pool if pool is not None else CompiledAppPool()
    compiled_tasks: list[CompiledTaskSpec] = []
    twin_idx_set = set(twin_task_indices)
    prompt_cache: dict[tuple[Any, ...], str] = {}

    for w_idx in range(world_count):
        bp = blueprints[w_idx % len(blueprints)] if blueprints else None
        domain_hint = (
            str(bp.get("domain_archetype"))
            if bp and bp.get("domain_archetype")
            else domain_hints[w_idx % len(domain_hints)]
        )
        axes = dict(axes_list[w_idx % len(axes_list)]) if axes_list else _default_axes(seed + w_idx)
        w_feat = world_features_list[w_idx % len(world_features_list)] if world_features_list else None
        world_ir = generate_world_ir(
            llm,
            domain_hint=domain_hint,
            axes=axes,
            avoid_names=avoid_names,
            avoid_endpoints=avoid_endpoints,
            enforce_app_count=enforce_app_count,
            max_attempts=max_attempts,
            blueprint=bp,
            funnel=funnel,
            seed=seed + w_idx * 97 + 13,
            world_features=w_feat,
        )
        if target_rows_range is not None and target_rows_range[1] > 0:
            world_ir = expand_world_rows(
                world_ir,
                target_rows_range=target_rows_range,
                seed=seed + w_idx * 97 + 53,
                validate=True,
            )
        pre_6b = world_ir.model_copy(deep=True)
        if funnel is not None:
            funnel.inc("prose_6b_attempted")
        post_6b = hydrate_db_prose_6b(world_ir, active_prose_llm)
        if funnel is not None:
            funnel.inc("prose_6b_passed")
        active_pool.register_world(post_6b)

        if distractor_count > 0:
            mounted_world, borrowed = active_pool.mount_onto_world(
                post_6b,
                count=distractor_count,
                seed=seed + w_idx * 17,
                include_near_neighbor=True,
                inject_decoy_record=True,
            )
        else:
            mounted_world, borrowed = post_6b, ()

        for t_idx in range(tasks_per_world):
            arch = archetypes[t_idx % len(archetypes)]
            task_seed = seed + w_idx * 100 + t_idx * 7
            if t_idx in twin_idx_set:
                plan = generate_task_plan_ir(
                    llm,
                    mounted_world,
                    archetype=arch,
                    ul_slots=("C1_conditional_trigger_positive",),
                    seed=task_seed,
                    validate_proof_gate=True,
                    max_attempts=max_attempts,
                    funnel=funnel,
                )
                base = compile_task_plan(mounted_world, plan)
                c1_raw, c0_raw = build_counterfactual_twins(
                    base,
                    seed=task_seed,
                    split=split,
                    borrowed_distractors=borrowed,
                    doc_shuffle_seed=task_seed + 11,
                )
                for twin_cand in (c1_raw, c0_raw):
                    gate = run_proof_gate(twin_cand)
                    if not gate.passed:
                        detail = "; ".join(gate.failures)
                        if funnel is not None:
                            funnel.record_failure("PROOF_GATE_TWIN", detail, context=twin_cand.task_id)
                        raise RuntimeError(f"Proof gate failed on twin {twin_cand.task_id}: {gate.failures}")
                shared_prompt = write_prompt_6a(c1_raw.coarse_prompt, active_prose_llm)
                schema_idents_twin = [a.name for a in c1_raw.world_ir.apps] + [
                    t.name for a in c1_raw.world_ir.apps for t in a.tables
                ]
                shared_prompt = repair_prompt_identifiers(
                    shared_prompt,
                    schema_identifiers=schema_idents_twin,
                    preserve_tokens=[
                        *c1_raw.coarse_prompt.required_verbatim_tokens,
                        *(v for _, v in c1_raw.coarse_prompt.required_write_literals),
                    ],
                )
                shared_prompt = ensure_required_write_literals_in_prompt(
                    shared_prompt, c1_raw.coarse_prompt.required_write_literals
                )
                shared_prompt = ensure_required_verbatim_tokens_in_prompt(
                    shared_prompt, c1_raw.coarse_prompt.required_verbatim_tokens
                )
                if funnel is not None:
                    funnel.inc("prose_6a_attempted")
                    funnel.inc("prose_6a_passed")
                prompt_cache[_coarse_prompt_signature(c1_raw)] = shared_prompt
                for twin_cand in (c1_raw, c0_raw):
                    compiled_tasks.append(
                        _finalize_with_prose_and_lint(
                            twin_cand,
                            active_prose_llm=active_prose_llm,
                            pre_6b=pre_6b,
                            post_6b=post_6b,
                            funnel=funnel,
                            shared_prompt=shared_prompt,
                            prompt_cache=prompt_cache,
                        )
                    )
                for var_idx, var_ops in enumerate((extra_variants_by_index or {}).get(t_idx, ())):
                    var_seed = task_seed + 31 * (var_idx + 1)
                    var_cand = apply_perturbations(
                        base,
                        tuple(var_ops),
                        seed=var_seed,
                        split=split,
                        borrowed_distractors=borrowed,
                        doc_shuffle_seed=var_seed + 11,
                    )
                    v_gate = run_proof_gate(var_cand)
                    if not v_gate.passed:
                        detail = "; ".join(v_gate.failures)
                        if funnel is not None:
                            funnel.record_failure("PROOF_GATE_VARIANT", detail, context=var_cand.task_id)
                        raise RuntimeError(f"Proof gate failed on variant {var_cand.task_id}: {v_gate.failures}")
                    compiled_tasks.append(
                        _finalize_with_prose_and_lint(
                            var_cand,
                            active_prose_llm=active_prose_llm,
                            pre_6b=pre_6b,
                            post_6b=post_6b,
                            funnel=funnel,
                            prompt_cache=prompt_cache,
                        )
                    )
                continue

            ops = tuple(ul_op_schedules[t_idx % len(ul_op_schedules)])
            plan = generate_task_plan_ir(
                llm,
                mounted_world,
                archetype=arch,
                ul_slots=ops,
                seed=task_seed,
                validate_proof_gate=True,
                max_attempts=max_attempts,
                funnel=funnel,
            )
            base = compile_task_plan(mounted_world, plan)
            cand = apply_perturbations(
                base,
                ops,
                seed=task_seed,
                split=split,
                borrowed_distractors=borrowed,
                doc_shuffle_seed=task_seed + 11,
            )
            gate = run_proof_gate(cand)
            if not gate.passed:
                detail = "; ".join(gate.failures)
                if funnel is not None:
                    funnel.record_failure("PROOF_GATE", detail, context=cand.task_id)
                raise RuntimeError(f"Proof gate failed on {cand.task_id}: {gate.failures}")
            compiled_tasks.append(
                _finalize_with_prose_and_lint(
                    cand,
                    active_prose_llm=active_prose_llm,
                    pre_6b=pre_6b,
                    post_6b=post_6b,
                    funnel=funnel,
                    prompt_cache=prompt_cache,
                )
            )
            for var_idx, var_ops in enumerate((extra_variants_by_index or {}).get(t_idx, ())):
                var_seed = task_seed + 31 * (var_idx + 1)
                var_cand = apply_perturbations(
                    base,
                    tuple(var_ops),
                    seed=var_seed,
                    split=split,
                    borrowed_distractors=borrowed,
                    doc_shuffle_seed=var_seed + 11,
                )
                v_gate = run_proof_gate(var_cand)
                if not v_gate.passed:
                    detail = "; ".join(v_gate.failures)
                    if funnel is not None:
                        funnel.record_failure("PROOF_GATE_VARIANT", detail, context=var_cand.task_id)
                    raise RuntimeError(f"Proof gate failed on variant {var_cand.task_id}: {v_gate.failures}")
                compiled_tasks.append(
                    _finalize_with_prose_and_lint(
                        var_cand,
                        active_prose_llm=active_prose_llm,
                        pre_6b=pre_6b,
                        post_6b=post_6b,
                        funnel=funnel,
                        prompt_cache=prompt_cache,
                    )
                )

    return compiled_tasks
