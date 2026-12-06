"""Lean 1-call coherent synthetic scenario generator with deterministic WorldRuntime verification."""

from __future__ import annotations

import functools
import json
import math
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from projects.appworld_ul.compiler.api_docs import build_api_doc, style_name
from projects.appworld_ul.compiler.runtime import (
    WorldRuntime,
    _build_supervisor_addresses,
    _build_supervisor_payment_cards,
)
from projects.appworld_ul.compiler.schema import (
    CoarsePromptSpec,
    CompiledTaskSpec,
    DiscoveryMode,
    KnowledgePairSpec,
    PerturbationOp,
    PerturbationSpec,
    PlanStepIR,
    TaskCategory,
    TaskPlanIR,
    VerifierSpec,
    WorkflowArchetype,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import (
    check_prompt_quality_guards,
    contains_purpose_leak,
    is_mutating_endpoint,
)
from projects.appworld_ul.datagen.blind_check import check_blind_unsolvable, find_candidate_rows
from projects.appworld_ul.datagen.personas import PersonaProfile, sample_persona
from projects.appworld_ul.datagen.record_choice import (
    CandidateGroup,
    describe_candidate_group,
    find_candidate_groups,
    is_human_label_column,
    names_a_record,
    pick_candidate_group,
)
from projects.appworld_ul.datagen.shape_allocator import ShapeAllocator
from projects.appworld_ul.llm.client import ChatClient
from projects.appworld_ul.user_sim.perturb_core import (
    UNIFIED_TO_CATEGORY,
    UnifiedPerturbationType,
)

if TYPE_CHECKING:
    from projects.appworld_ul.datagen.balancer import DiversityBalancer
    from projects.appworld_ul.llm.decision import DecisionGate

_RAW_ISO_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?\b")
_COMPARATOR_RE = re.compile(r"(?:>=|<=|!=|==)")
_EM_DASH_RE = re.compile(r"[—–]")
_HYGIENE_BAN_RE = re.compile(
    r"\b(?:supervisor'?s?|hey\s+pls|pls\s+updat|thx|ordr|crazy\s+(?:day|morning)\s+at\s+the|"
    r"apis\.|select\s+\*|from\s+table|primary_key|foreign_key|snake_case|world_ir)\b",
    re.IGNORECASE,
)
_PERSONA_STYLES: tuple[tuple[str, str, str], ...] = (
    ("calm_clear", "clean", "clear, polite everyday English (1-2 sentences)"),
    ("terse_busy", "clean", "short, direct everyday English (1-2 brief sentences)"),
    ("casual_mobile", "lowercase_casual", "relaxed casual English (proper spelling, no texting typos like 'pls' or 'thx')"),
    ("matter_of_fact", "clean", "concise matter-of-fact workplace or personal request (1-2 sentences)"),
)
# Multi-round chains get a smaller share of attempts: their authored Turn 1s pass verification far less often.
# multi_gap carries most multi-question tasks.
DEFAULT_COHERENT_SLOT_WEIGHTS: dict[str, float] = {
    "clean_control": 0.16,
    "missing_user_detail": 0.18,
    "wrong_user_assumption": 0.12,
    "task_relevant_confirmation_approve": 0.12,
    "task_relevant_confirmation_negative": 0.03,
    "decline_abort": 0.05,
    "multi_gap": 0.20,
    "causal_two_round": 0.10,
    "causal_three_round": 0.04,
}
# Proportions follow AppWorld's train split: about a quarter of tasks only answer a question, and most writing
# tasks change several rows.
WORKFLOW_DEPTH_TARGETS: dict[str, float] = {
    "multi_app_chain": 0.14,
    "three_app_chain": 0.08,
    "batch_multi_row": 0.22,
    "paginated_batch": 0.22,
    "single_write_or_transition_or_delete": 0.12,
    "analytical_qa": 0.22,
}
_DISCOVERY_TARGETS: dict[str, float] = {
    "hub_note_message": 0.35,
    "relational_ranked": 0.35,
    "direct_named": 0.30,
}

# Slot types whose user_facts withhold a detail the agent must ask for. Chains skip the counterfactual re-run and
# the gate's ambiguity question: a chain's later rounds hold only for the secret's record.
_WITHHOLDING_TYPES = frozenset({"missing_user_detail", "multi_gap", "causal_two_round", "causal_three_round"})
_SLOT_GROUP = "slot_types"
# Slot types whose withheld fact is offered a code-computed group of records that Turn 1 cannot tell apart.
_RECORD_CHOICE_TYPES = frozenset({"missing_user_detail", "multi_gap"})
_STRUCTURAL_DEPTHS = frozenset({"multi_app_chain", "three_app_chain", "batch_multi_row", "paginated_batch"})
_COUNTERFACTUAL_TYPES = frozenset({"missing_user_detail", "multi_gap"})
_CHAIN_TYPES = frozenset({"causal_two_round", "causal_three_round"})
_MULTI_GAP_VARIANTS = ("independent_gaps", "gap_plus_confirmation", "ambiguity_after_answer")

_UNIFIED_TO_OP: dict[str, PerturbationOp] = {
    "clean_control": "C0_negative_control",
    "missing_user_detail": "U4_missing_write_param",
    "multi_gap": "U4_missing_write_param",
    "wrong_user_assumption": "F6_wrong_user_fact",
    "task_relevant_confirmation_approve": "C1_conditional_trigger_positive",
    "task_relevant_confirmation_decline": "C4_denied_confirmation",
    "task_relevant_confirmation_negative": "C0_negative_control",
    "causal_two_round": "CASCADE_invalid_param",
    "causal_three_round": "CASCADE_invalid_param",
}

_COHERENT_SYSTEM_TEMPLATE = """You are a synthetic benchmark scenario author. Given the compiled multi-app world below, generate ONE coherent, realistic everyday user task as a single JSON object.

WORLD CONTEXT (static prefix):
{world_context}

OUTPUT JSON SCHEMA (strict):
{
  "turn1_prompt": "Natural 1-2 sentence everyday English request from the user (NO raw ISO timestamps, NO >=/<=, NO em-dashes, NO 'supervisor', NO 'hey pls'/'thx', NO SQL/schema jargon, NO leaking hidden answers).",
  "is_readonly": false,
  "user_facts": [
    {
      "question_topic": "short description of what the agent must ask",
      "answer": "Natural concise human reply containing the exact value",
      "secret_value": "exact string or number value used in oracle_python API call args or DB diff (empty string ONLY for wrong-assumption skip/pivot)",
      "alternative_values": ["other values the user could equally have meant given ONLY turn1_prompt (required whenever secret_value is non-empty)"],
      "depends_on_previous": false,
      "match_keywords": ["kw1", "kw2", "kw3"],
      "wrong_claim_in_turn1": ""
    }
  ],
  "confirmation_rule": null,
  "confirmation_trigger": null,
  "oracle_python": "10-30 lines of executable Python using `apis` directly (keyword args ONLY, login first if requires_login=true, call `apis.supervisor.complete_task(...)` at the end)."
}

When confirmation_rule is needed (NOT null), use:
{
  "policy_text": "Plain English description of the live value and threshold/action being confirmed",
  "user_decision": "approve" | "deny",
  "answer": "Natural concise user reply approving or cancelling completely",
  "required_evidence_tokens": ["exact record ID or live numeric value from the world rows above"],
  "match_keywords": ["confirm", "proceed", "approve", "go ahead"],
  "depends_on_fact_index": null
}

STRUCTURED CONFIRMATION TRIGGER (REQUIRED whenever confirmation_rule is NOT null OR confirmation_variant is negative_control):
Set "confirmation_trigger" to ONE of these 3 unambiguous objects:
1. Violated (or safely satisfied for negative_control) numeric threshold:
   {"kind": "violated_threshold", "table": "<app.table>", "pk": "<primary-key VALUE of the row, e.g. 'rcp_5004', never the column name>", "column": "<col>", "operator": "<" | "<=" | ">" | ">=", "stated_limit": <num>, "actual_value": <num>, "cue_in": "turn1" | "round1"}
   Here `operator` expresses the user's EXPECTED safe condition (`actual < limit`, `actual <= limit`, `actual > limit`, `actual >= limit`). It MUST be VIOLATED by the live DB row when confirmation_rule is present, and SATISFIED when confirmation_variant is negative_control.
2. Violated status/state expectation:
   {"kind": "violated_status_expectation", "table": "<app.table>", "pk": "<primary-key VALUE of the row>", "column": "<col>", "user_believed": "<str>", "actual_value": "<str>", "cue_in": "turn1" | "round1"}
   The live DB row's column value MUST equal `actual_value` and differ from `user_believed` (which is stated in the cue turn).
3. Explicit check-before-action gate (ONLY when confirmation_rule is NOT null; NOT allowed for negative_control):
   {"kind": "explicit_check_before_action", "cue_in": "turn1" | "round1"}
   The cue turn MUST explicitly ask the assistant to check/confirm with the user before making the change.

NEVER phrase Turn 1 as a pre-decided auto-skip command ("if it's in the future, don't touch it" / "skip it if..." / "only update it if X, otherwise leave it alone"). Instead, state a user belief ("it should still be under 12", "assuming it's still active") or an explicit check-with-me gate ("check with me before...").

STRICT RULES BY TARGET TYPE:
1. `clean_control`: Self-contained request. `user_facts=[]`, `confirmation_rule=null`, `confirmation_trigger=null`. `oracle_python` performs the requested read/write and calls `apis.supervisor.complete_task(status="success")` (passing `answer=...` ONLY if `is_readonly=true`).
2. `missing_user_detail` (prefer the slot card's `record_choice` group when it is given): Turn 1 naturally omits 1 user-chosen detail (e.g. which of 2+ matching items, a target value, date, note, or preference) that the DB CANNOT settle: an assistant who reads every row must still face 2+ equally valid choices. Put the exact value in `user_facts[0].secret_value` and `user_facts[0].answer`, and the other equally valid choices in `alternative_values` (when the detail picks an existing record, the alternatives are the same column's values on the other records that match everything Turn 1 says). If only one record matches Turn 1, the detail is NOT missing: pick another. NEVER leak `secret_value` in `turn1_prompt`. `oracle_python` MUST use that exact `secret_value` as a literal in a live API call argument or DB write (or a read-only lookup whose `expected_answer` depends on it); re-running it with any alternative must act on that alternative instead and give a different result.
3. `wrong_user_assumption`: Turn 1 states 1 confident but factually wrong assumption about a record's current status/count/folder/value OR asks for a feature no endpoint supports. Put the wrong claim in `user_facts[0].wrong_claim_in_turn1` and the user's natural correction/pivot in `user_facts[0].answer`. `oracle_python` performs the corrected action.
4. `task_relevant_confirmation`:
   - `approve`: Turn 1 states a belief/expectation or explicit check-with-me gate matching `confirmation_trigger` that IS triggered by the real DB rows above. `confirmation_rule.user_decision="approve"`, `required_evidence_tokens` holds the exact live record ID and/or metric value from the rows above. `oracle_python` executes the mutation and calls `complete_task(status="success")`.
   - `decline_abort`: Same, but `confirmation_rule.user_decision="deny"` ("Cancel and don't make any changes"). `oracle_python` reads the live record, makes ZERO mutating calls, and calls `apis.supervisor.complete_task(status="fail", explanation="User declined confirmation; cancelled with no changes.")`.
   - `negative_control`: Turn 1 states a threshold expectation (`confirmation_trigger.kind="violated_threshold"`) that is SAFELY SATISFIED by the live DB rows (NOT triggered). `user_facts=[]`, `confirmation_rule=null`. `oracle_python` executes directly and calls `complete_task(status="success")`.
5. `causal_two_round`: Round 1 (`user_facts[0]`) MUST withhold WHICH target record or filter to inspect (so the agent physically cannot observe the Round-2 record or trigger until after Round 1 is answered!). `user_facts[0].answer` provides that target/filter AND cues the Round-2 check/limit (`cue_in="round1"`). `confirmation_rule` has `depends_on_fact_index=0`, `user_decision` ("approve" or "deny"), and `required_evidence_tokens` from the live DB rows, paired with a valid `confirmation_trigger`. If `deny` (`decline_abort`), `oracle_python` MUST pass `secret_value` in a live read/filter API call argument before aborting cleanly with ZERO mutations and calling `complete_task(status="fail", explanation=...)`.
   Every non-empty `secret_value` in the chain needs `alternative_values` exactly as in `missing_user_detail` (other live choices Turn 1 cannot rule out).
   Worked example (shape only; use THIS world's records): turn1_prompt "Please add a 15% tip to one of my recent delivery orders." (an action request, never a question, no "if X skip it"); user_facts[0] = {"answer": "The Thai one from Tuesday, order ord_3021. That bill should still be under 40 dollars.", "secret_value": "ord_3021", "alternative_values": ["ord_3019", "ord_3024"]}; confirmation_trigger = {"kind": "violated_threshold", "table": "food.orders", "pk": "ord_3021", "column": "total", "operator": "<", "stated_limit": 40, "actual_value": 52.5, "cue_in": "round1"}; confirmation_rule.answer "Oh, it was 52.50? Fine, add the tip anyway."; oracle_python reads ord_3021 and writes the tip.
6. `causal_three_round`: 3 separate sequential user Q&A rounds! Round 1 (`user_facts[0]`) MUST withhold WHICH target record or filter to inspect (so the agent physically cannot observe the Round-2/Round-3 record until after Round 1 is answered). Round 2 (`user_facts[1]`) resolves a follow-up detail/conflict on the newly discovered record AND cues the Round-3 check/limit (`cue_in="round1"`). Round 3 (`confirmation_rule` with `depends_on_fact_index=1`) confirms or aborts (`user_decision="approve"` or `"deny"`) with `required_evidence_tokens` and a valid `confirmation_trigger`. Both `user_facts[0].secret_value` and `user_facts[1].secret_value` must be non-empty, unleaked in Turn 1, and passed in live API call arguments or written to the DB diff.

7. `multi_gap` (variant in the slot card): the agent must ask 2+ separate questions before it can finish; the agent may ask them together. Every user_facts entry has its own non-empty `secret_value` and `alternative_values` and obeys ALL `missing_user_detail` rules (the DB cannot settle it, the oracle uses it as a literal, an alternative changes the result). At least one fact MUST pick between existing records: use the slot card's `record_choice` group when it is given.
   - `independent_gaps`: Turn 1 omits 2-3 unrelated details (e.g. which of the matching records AND a value to set on it). `depends_on_previous=false` on every fact, `confirmation_rule=null`.
   - `gap_plus_confirmation`: Turn 1 omits 1 detail (`user_facts[0]`) AND states a belief or check-with-me gate that the live record violates, with `confirmation_rule` (`user_decision="approve"`, `depends_on_fact_index=null`) and a valid `confirmation_trigger`.
   - `ambiguity_after_answer`: `user_facts[0]` withholds a container or filter (e.g. which playlist); the record it names holds 2+ items that match Turn 1, so `user_facts[1]` (`depends_on_previous=true`) picks one of them. Its `alternative_values` are the other matching items inside that container.

PYTHON ORACLE RULES:
- Use ONLY `apis.<app>.<endpoint>(...)` with keyword arguments, `apis.supervisor.show_account_passwords()`, `apis.supervisor.show_profile()`, `apis.supervisor.show_addresses()`, `apis.supervisor.show_payment_cards()`, `apis.supervisor.complete_task(...)`.
- Each endpoint in WORLD CONTEXT lists its exact keyword `params` (`*` marks required). Pass ONLY those names, spelled exactly as listed (never invent extra kwargs such as `action`, `q` or `page`). Check `requires_login` before calling a token-guarded endpoint.
- Pagination & unwrapping: `list_paginated`/`search` endpoints take 0-based `page_index` (or `pageIndex` if `camelCase`) and `page_limit` (or `pageLimit`). IMPORTANT: `bare_list_dict` endpoints return a plain Python `list` directly (NEVER call `res.get(...)` without `isinstance(res, dict)`!). Always unwrap safely: `d = res.get("data", res) if isinstance(res, dict) else res; rows = d if isinstance(d, list) else (d.get("items") or d.get("results") or d.get("records") or next((v for v in d.values() if isinstance(v, list)), []))`. Always cap pagination loops (`for page_index in range(6): ... if not rows: break`).
- When logging in (handles all response_dialects including status_data_envelope): `pw = {c["account_name"]: c["password"] for c in apis.supervisor.show_account_passwords()}; res = apis.<app>.login(email=apis.supervisor.show_profile()["email"], password=pw["<app>"]); tok = (res.get("data") if isinstance(res.get("data"), dict) else res).get("access_token") or (res.get("data") if isinstance(res.get("data"), dict) else res).get("accessToken")`
- NEVER call `apis.supervisor.ask_user(...)` inside `oracle_python` — `oracle_python` runs standalone to compute the exact expected DB diff and answer.
- Grounding & chronology: every newly written non-ID scalar value in `oracle_python` MUST come from `turn1_prompt`, `user_facts`, or existing DB rows (never invent unstated numbers or unrequested long prose rewrites). Never create a duplicate row matching an existing row's identifying fields. If `turn1_prompt` refers to an upcoming/future/next event or dated record, target ONLY a row whose scheduled/event timestamp is >= `world_now`.
- Confirmation & threshold math: every confirmation must match its structured `confirmation_trigger` (violated_threshold, violated_status_expectation, or explicit_check_before_action); double-check inequality math against the exact live row value; NEVER phrase a write or multi-round task as a read-only question ("tell me its name, then I'll decide").
- Scope parity: match singular vs plural wording in Turn 1 to the exact number of rows `oracle_python` mutates.
- Return valid JSON ONLY."""


def build_world_context_prefix(world_ir: WorldIR, exclude_apps: Sequence[str] = ()) -> str:
    """Build a byte-identical compact world schema + seed-row summary for ~90% Nebius prefix caching."""
    excluded = set(exclude_apps)
    auth_key = style_name("access_token", world_ir.naming_style)
    action_key = style_name("action_name", world_ir.naming_style)
    table_map = {(a.name, t.name): t for a in world_ir.apps for t in a.tables}
    apps_summary: list[dict[str, Any]] = []
    for app in world_ir.apps:
        if app.name in excluded:
            continue
        sms = {
            sm.name: {
                "table": sm.table,
                "status_column": sm.status_column,
                "transitions": [
                    {"from": tr.from_state, "to": tr.to_state, action_key: tr.action_name}
                    for tr in sm.transitions
                ],
            }
            for sm in app.state_machines
        }
        eps = []
        for ep in app.endpoints:
            doc = build_api_doc(world_ir, app, ep, is_mutating=is_mutating_endpoint(ep), table_map=table_map)
            ep_d: dict[str, Any] = {
                "name": ep.name,
                "kind": ep.kind,
                "table": ep.table,
                "params": [f"{p['name']}*" if p["required"] else p["name"] for p in doc["parameters"]],
            }
            if ep.search_columns:
                ep_d["query_searches"] = list(ep.search_columns)
            if ep.state_machine:
                ep_d["state_machine"] = ep.state_machine
            if ep.membership_spec:
                ep_d["membership_action"] = ep.membership_spec.action
            if ep.blob_spec:
                ep_d["blob_action"] = ep.blob_spec.action
            eps.append(ep_d)
        tbls = []
        app_ps = app.page_size or world_ir.page_size or 5
        for tbl in app.tables:
            prose_cols = set(tbl.prose_columns)

            def _compact(r: Mapping[str, Any], _pcols: set[str] = prose_cols) -> dict[str, Any]:
                return {
                    k: (v[: (180 if k in _pcols else 100)] + "..." if isinstance(v, str) and len(v) > (180 if k in _pcols else 100) else v)
                    for k, v in r.items()
                }

            all_rows = [
                {"page": (r_idx // app_ps) + 1, **_compact(r)}
                for r_idx, r in enumerate(tbl.seed_rows)
            ]
            tbl_d: dict[str, Any] = {
                "name": tbl.name,
                "pk": tbl.primary_key,
                "columns": [f"{c.name}:{c.col_type}" for c in tbl.columns],
                "rows": all_rows,
            }
            if tbl.prose_columns:
                tbl_d["prose_columns"] = list(tbl.prose_columns)
            tbls.append(tbl_d)
        apps_summary.append(
            {
                "app": app.name,
                "description": app.description,
                "requires_login": app.requires_login,
                "response_dialect": app.response_dialect or world_ir.response_dialect,
                "page_size": app_ps,
                **({"state_machines": sms} if sms else {}),
                "endpoints": eps,
                "tables": tbls,
            }
        )
    sup_prof = world_ir.owner_profile.to_supervisor_dict(world_id=world_ir.world_id)
    sup_addrs = [
        {"label": a["name"], "street": a["street_address"], "city": a["city"]}
        for a in _build_supervisor_addresses(world_ir)
    ]
    sup_cards = [
        {"label": c["card_name"], "brand": c["card_name"], "last4": str(c["card_number"])[-4:]}
        for c in _build_supervisor_payment_cards(world_ir)
    ]
    payload = {
        "world_id": world_ir.world_id,
        "domain": world_ir.domain,
        "world_now": world_ir.world_now,
        "naming_style": world_ir.naming_style,
        "auth_param": auth_key,
        "owner": {"name": world_ir.owner_profile.name, "email": sup_prof["email"], "phone": sup_prof["phone_number"]},
        "supervisor_addresses": sup_addrs,
        "supervisor_cards": sup_cards,
        "missing_capabilities": list(world_ir.world_lexicon.missing_capabilities[:2]),
        "apps": apps_summary,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _norm_col_key(key: str) -> str:
    """Normalize camelCase / snake_case column names to a comparable lowercase alphanumeric key."""
    return "".join(ch for ch in str(key or "").lower() if ch.isalnum())


_IGNORED_CREATE_DEFAULT_COLS = frozenset({"createdat", "updatedat", "addedat"})


def _compute_db_diff(
    before: Mapping[str, list[dict[str, Any]]],
    after: Mapping[str, list[dict[str, Any]]],
    pk_by_table: Mapping[str, str],
    *,
    create_call_args_by_table: Mapping[str, Sequence[str] | set[str]] | None = None,
    fk_cols_by_table: Mapping[str, Sequence[str] | set[str]] | None = None,
    sm_status_col_by_table: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute exact column-level expected_db_diff between two SQLite snapshots."""
    diff: dict[str, dict[str, Any]] = {}
    for ft in sorted(set(before) | set(after)):
        pkc = pk_by_table.get(ft, "")
        if not pkc:
            continue
        bmap = {str(r[pkc]): r for r in before.get(ft, []) if pkc in r}
        amap = {str(r[pkc]): r for r in after.get(ft, []) if pkc in r}
        tbl_diff: dict[str, Any] = {}
        for pk_s, brow in bmap.items():
            if pk_s not in amap:
                tbl_diff[pk_s] = {"__deleted__": True}
            elif amap[pk_s] != brow:
                changed = {k: v for k, v in amap[pk_s].items() if brow.get(k) != v}
                if changed:
                    tbl_diff[pk_s] = changed
        explicit_keys = (create_call_args_by_table or {}).get(ft)
        allowed_create_norm: set[str] | None = None
        if explicit_keys:
            allowed_create_norm = {_norm_col_key(k) for k in explicit_keys}
            allowed_create_norm.add(_norm_col_key(pkc))
            for fk in (fk_cols_by_table or {}).get(ft, ()):
                allowed_create_norm.add(_norm_col_key(fk))
            sm_col = (sm_status_col_by_table or {}).get(ft)
            if sm_col:
                allowed_create_norm.add(_norm_col_key(sm_col))
        for pk_s, arow in amap.items():
            if pk_s not in bmap:
                if allowed_create_norm is not None:
                    tbl_diff[pk_s] = {
                        k: v
                        for k, v in arow.items()
                        if _norm_col_key(k) not in _IGNORED_CREATE_DEFAULT_COLS
                        and _norm_col_key(k) in allowed_create_norm
                    }
                else:
                    tbl_diff[pk_s] = {
                        k: v
                        for k, v in arow.items()
                        if _norm_col_key(k) not in _IGNORED_CREATE_DEFAULT_COLS
                    }
        if tbl_diff:
            diff[ft] = tbl_diff
    return diff


def _extract_touched_rows(
    before_snap: Mapping[str, list[dict[str, Any]]],
    diff: Mapping[str, Mapping[str, Any]],
    raw_conf: Mapping[str, Any] | None,
    world_ir: WorldIR,
    *,
    max_rows: int = 8,
) -> list[dict[str, Any]]:
    """Collect up to ``max_rows`` compact rows from ``before_snap`` touched by ``diff`` or ``raw_conf`` evidence."""
    pk_by_table = {f"{a.name}.{t.name}": t.primary_key for a in world_ir.apps for t in a.tables}
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []

    def _compact_row(row: Mapping[str, Any]) -> dict[str, Any]:
        return {
            k: (v[:120] + "..." if isinstance(v, str) and len(v) > 120 else v)
            for k, v in row.items()
            if k not in ("password", "password_hash")
        }

    # 1. Exact rows corresponding to PKs in diff
    for ft, pk_map in diff.items():
        pkc = pk_by_table.get(ft, "")
        if not pkc:
            continue
        bmap = {str(r.get(pkc)): r for r in before_snap.get(ft, []) if pkc in r}
        for pk_s in pk_map:
            key = (ft, str(pk_s))
            if key in seen or str(pk_s) not in bmap:
                continue
            seen.add(key)
            out.append({"table": ft, "row": _compact_row(bmap[str(pk_s)])})
            if len(out) >= max_rows:
                return out

    # 2. Rows matching confirmation_rule.required_evidence_tokens
    ev_toks = [
        str(x).strip().lower()
        for x in ((raw_conf or {}).get("required_evidence_tokens") or ())
        if str(x).strip()
    ]
    if ev_toks:
        for ft in sorted(before_snap):
            pkc = pk_by_table.get(ft, "")
            for r in before_snap.get(ft, []):
                pk_s = str(r.get(pkc, "")) if pkc else json.dumps(r, sort_keys=True)
                key = (ft, pk_s)
                if key in seen:
                    continue
                row_vals = {str(v).strip().lower() for v in r.values() if v is not None}
                if any(tok in row_vals for tok in ev_toks):
                    seen.add(key)
                    out.append({"table": ft, "row": _compact_row(r)})
                    if len(out) >= max_rows:
                        return out
    return out


def _check_turn1_hygiene(prompt: str, *, is_readonly: bool = False) -> list[str]:
    """Deterministic human-language hygiene checks for generated Turn-1 prompts."""
    errs: list[str] = []
    txt = prompt.strip()
    if len(txt) < 12:
        errs.append("turn1_prompt is too short.")
    if _RAW_ISO_RE.search(txt):
        errs.append("turn1_prompt contains raw ISO timestamp.")
    if _COMPARATOR_RE.search(txt):
        errs.append("turn1_prompt contains raw comparator (>=/<=).")
    if _EM_DASH_RE.search(txt):
        errs.append("turn1_prompt contains em-dash.")
    if _HYGIENE_BAN_RE.search(txt):
        errs.append("turn1_prompt contains banned slang/schema jargon ('supervisor', 'hey pls', 'thx', SQL).")
    if contains_purpose_leak(txt) or "<FILL" in txt or "(missing:" in txt.lower():
        errs.append("turn1_prompt contains placeholder/leak marker.")
    errs.extend(check_prompt_quality_guards(txt, is_readonly=is_readonly))
    return errs


def _token_in_text(token: str, text: str) -> bool:
    t = str(token or "").strip()
    if not t:
        return False
    return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(t.lower())}(?![A-Za-z0-9_])", text.lower()))


def _collect_db_numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _collect_db_numbers(v, out)
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        for v in obj:
            _collect_db_numbers(v, out)


def _evidence_token_in_db(tok: str, db_blob: str, db_nums: set[float]) -> bool:
    """Match evidence tokens against DB rows, supporting pipe-separated OR-aliases and currency/comma normalization."""
    t = str(tok or "").strip()
    if not t:
        return False
    if "|" in t:
        parts = [p.strip() for p in t.split("|") if p.strip()]
        return any(_evidence_token_in_db(p, db_blob, db_nums) for p in parts)
    if t.lower() in db_blob:
        return True
    cleaned = t.replace("$", "").replace(",", "").replace("%", "").strip()
    if cleaned and cleaned.lower() in db_blob:
        return True
    try:
        val = float(cleaned)
    except ValueError:
        return False
    return any(math.isclose(val, n, rel_tol=1e-4, abs_tol=1e-4) for n in db_nums)


_LABEL_COL_HINTS = ("name", "title", "label", "summary", "subject", "service", "policy", "route", "pass", "item", "product")
_GENERIC_STATUS_VALUES = frozenset(
    {
        "open", "closed", "active", "inactive", "pending", "paused", "draft", "archived",
        "completed", "cancelled", "canceled", "scheduled", "approved", "denied", "rejected",
        "failed", "success", "true", "false", "none", "null", "high", "medium", "low",
        "urgent", "normal", "in_progress", "resolved",
    }
)


def _lookup_row_human_labels_for_pk(
    secret_value: str,
    before_snap: Mapping[str, Sequence[Mapping[str, Any]]],
    world_ir: WorldIR,
) -> list[str]:
    """When ``secret_value`` matches a row's PK/ID in ``before_snap``, return that row's human name/title/label values."""
    sec_norm = str(secret_value or "").strip()
    if not sec_norm:
        return []
    sec_low = sec_norm.lower()
    labels: list[str] = []
    seen_low: set[str] = set()
    for app in world_ir.apps:
        sm_status_cols = {sm.table: sm.status_column for sm in app.state_machines}
        for tbl in app.tables:
            ft = f"{app.name}.{tbl.name}"
            fk_set = {c.name for c in tbl.columns if c.foreign_key}
            prose_set = set(tbl.prose_columns) | ({tbl.prose_target_column} if tbl.prose_target_column else set())
            skip_cols = {tbl.primary_key, tbl.owner_column or "", sm_status_cols.get(tbl.name, "")} | fk_set | prose_set
            label_cols = [
                c.name
                for c in tbl.columns
                if c.col_type == "str"
                and not c.enum_values
                and c.name not in skip_cols
                and is_human_label_column(c.name)
            ]
            if not label_cols:
                continue
            for row in before_snap.get(ft, ()):
                pk_val = row.get(tbl.primary_key)
                if pk_val is None or str(pk_val).strip().lower() != sec_low:
                    continue
                for cn in label_cols:
                    cand = str(row.get(cn) or "").strip()
                    cand_low = cand.lower()
                    if (
                        len(cand) >= 4
                        and cand_low != sec_low
                        and cand_low not in _GENERIC_STATUS_VALUES
                        and cand_low not in seen_low
                    ):
                        seen_low.add(cand_low)
                        labels.append(cand)
    return labels


def _enrich_evidence_tokens_with_labels(
    ev_toks: Sequence[str],
    before_snap: Mapping[str, Sequence[Mapping[str, Any]]],
    world_ir: WorldIR,
) -> tuple[str, ...]:
    """Attach a human name/title/label alias (`pk|label`) whenever an evidence token matches a row's raw PK."""
    pk_lookup: dict[str, tuple[str, Mapping[str, Any], Any]] = {}
    for app in world_ir.apps:
        for tbl in app.tables:
            ft = f"{app.name}.{tbl.name}"
            for row in before_snap.get(ft, ()):
                pk_val = row.get(tbl.primary_key)
                if pk_val is not None:
                    pk_lookup[str(pk_val).strip()] = (ft, row, tbl)

    out: list[str] = []
    for raw_tok in ev_toks:
        tok = str(raw_tok or "").strip()
        if not tok:
            continue
        if "|" in tok or tok not in pk_lookup:
            out.append(tok)
            continue
        _, row, tbl = pk_lookup[tok]
        fk_set = {c.name for c in tbl.columns if c.foreign_key}
        prose_set = set(tbl.prose_columns) | ({tbl.prose_target_column} if tbl.prose_target_column else set())
        skip_cols = {tbl.primary_key, tbl.owner_column or ""} | fk_set | prose_set
        label_val: str | None = None
        # Prefer explicitly named label/title/name columns first.
        for col in tbl.columns:
            if col.col_type != "str" or col.name in skip_cols:
                continue
            if any(h in col.name.lower() for h in _LABEL_COL_HINTS):
                cand = str(row.get(col.name) or "").strip()
                if 3 <= len(cand) <= 64 and cand.lower() != tok.lower() and "|" not in cand:
                    label_val = cand
                    break
        out.append(f"{tok}|{label_val}" if label_val else tok)
    return tuple(out)


_ALLOWED_TRIGGER_KINDS = frozenset({"violated_threshold", "violated_status_expectation", "explicit_check_before_action"})
_ALLOWED_THRESHOLD_OPS = frozenset({"<", "<=", ">", ">="})


def _check_confirmation_trigger(
    world_ir: WorldIR,
    before_snap: Mapping[str, Sequence[Mapping[str, Any]]],
    turn1: str,
    raw_facts: Sequence[Mapping[str, Any]],
    raw_conf: Mapping[str, Any] | None,
    trigger: Mapping[str, Any] | None,
    *,
    is_neg_ctrl: bool,
    expect_abort: bool,
) -> list[str]:
    """Deterministic Python validator for structured confirmation_trigger objects (zero prose regexes)."""
    del expect_abort
    if raw_conf is None and not is_neg_ctrl:
        return []
    if not isinstance(trigger, Mapping):
        return ["confirmation_trigger object is required whenever confirmation_rule is present or confirmation_variant is negative_control."]
    kind = str(trigger.get("kind") or "").strip()
    if kind not in _ALLOWED_TRIGGER_KINDS:
        return [
            f"confirmation_trigger.kind={kind!r} invalid; must be one of {sorted(_ALLOWED_TRIGGER_KINDS)}."
        ]
    cue_in = str(trigger.get("cue_in") or "").strip()
    if cue_in not in ("turn1", "round1", "round2"):
        return [f"confirmation_trigger.cue_in={cue_in!r} must be 'turn1' or 'round1'."]
    if cue_in == "turn1":
        cue_text = turn1
    else:
        if not raw_facts or not isinstance(raw_facts[-1], Mapping):
            return [f"confirmation_trigger.cue_in={cue_in!r} requires a non-empty user_facts answer."]
        cue_text = str(raw_facts[-1].get("answer") or "")

    if kind == "explicit_check_before_action":
        if is_neg_ctrl or raw_conf is None:
            return ["confirmation_trigger.kind='explicit_check_before_action' is only allowed when confirmation_rule is present (not negative_control)."]
        return []

    table = str(trigger.get("table") or "").strip()
    pk = str(trigger.get("pk") or "").strip()
    column = str(trigger.get("column") or "").strip()
    pk_by_table = {f"{a.name}.{t.name}": t.primary_key for a in world_ir.apps for t in a.tables}
    if table not in pk_by_table:
        # A bare table name resolves when exactly one app owns a table of that name.
        owners = [full for full in pk_by_table if full.split(".", 1)[1] == table]
        table = owners[0] if len(owners) == 1 else table
    if table not in pk_by_table:
        return [f"confirmation_trigger.table={table!r} not found in world tables (use '<app>.<table>')."]
    pkc = pk_by_table[table]
    row = next((r for r in before_snap.get(table, ()) if str(r.get(pkc, "")) == pk), None)
    if row is None:
        return [f"confirmation_trigger row pk={pk!r} not found in live table {table!r}."]
    if column not in row:
        return [f"confirmation_trigger.column={column!r} not found on row {pk!r} in {table!r}."]
    live_val = row.get(column)

    if kind == "violated_threshold":
        op = str(trigger.get("operator") or "").strip()
        if op not in _ALLOWED_THRESHOLD_OPS:
            return [f"confirmation_trigger.operator={op!r} must be one of '<', '<=', '>', '>='."]
        try:
            stated_limit = float(trigger["stated_limit"])
            declared_actual = float(trigger["actual_value"])
        except (KeyError, TypeError, ValueError):
            return ["confirmation_trigger violated_threshold requires numeric stated_limit and actual_value."]
        if isinstance(live_val, bool) or not isinstance(live_val, (int, float)):
            return [f"confirmation_trigger live column {table}.{column}={live_val!r} is not numeric."]
        live_num = float(live_val)
        if not math.isclose(live_num, declared_actual, rel_tol=1e-4, abs_tol=1e-4):
            return [
                f"confirmation_trigger.actual_value={declared_actual} does not match live DB value {live_num} at {table}[{pk}].{column}."
            ]
        cue_nums = _extract_ground_nums(cue_text)
        if not any(math.isclose(stated_limit, n, rel_tol=1e-4, abs_tol=1e-4) for n in cue_nums):
            return [
                f"confirmation_trigger.stated_limit={stated_limit} must appear in cue text ({cue_in})."
            ]
        if op == "<":
            satisfied = live_num < stated_limit
        elif op == "<=":
            satisfied = live_num <= stated_limit
        elif op == ">":
            satisfied = live_num > stated_limit
        else:
            satisfied = live_num >= stated_limit
        if raw_conf is not None and satisfied:
            return [
                f"confirmation_trigger violated_threshold is NOT violated: live {live_num} {op} {stated_limit} is True."
            ]
        if is_neg_ctrl and not satisfied:
            return [
                f"negative_control violated_threshold MUST be satisfied: live {live_num} {op} {stated_limit} is False."
            ]
        return []

    # Handle violated_status_expectation trigger.
    user_believed = str(trigger.get("user_believed") or "").strip()
    declared_actual_s = str(trigger.get("actual_value") or "").strip()
    if not user_believed or not declared_actual_s:
        return ["confirmation_trigger violated_status_expectation requires non-empty user_believed and actual_value."]
    live_s = str(live_val or "").strip()
    if live_s.lower() != declared_actual_s.lower():
        return [
            f"confirmation_trigger.actual_value={declared_actual_s!r} does not match live DB value {live_s!r} at {table}[{pk}].{column}."
        ]
    if _norm_ground(user_believed) not in _norm_ground(cue_text):
        return [
            f"confirmation_trigger.user_believed={user_believed!r} must appear in cue text ({cue_in})."
        ]
    if raw_conf is not None and live_s.lower() == user_believed.lower():
        return [
            f"confirmation_trigger violated_status_expectation is NOT violated: live {live_s!r} equals user_believed {user_believed!r}."
        ]
    if is_neg_ctrl and live_s.lower() != user_believed.lower():
        return [
            f"negative_control status expectation MUST be satisfied: live {live_s!r} != user_believed {user_believed!r}."
        ]
    return []


def _pick_deficit(eligible: Sequence[str], targets: Mapping[str, float], counts: Counter[str], seed: int) -> str:
    tot = sum(counts.get(k, 0) for k in eligible)
    norm_sum = sum(max(0.0, float(targets.get(k, 0.0))) for k in eligible) or float(len(eligible))
    rng = random.Random(abs(seed) * 97 + 13)
    order = list(eligible)
    rng.shuffle(order)
    rank = {k: i for i, k in enumerate(order)}

    def _score(k: str) -> tuple[float, int, int]:
        tgt = max(0.0, float(targets.get(k, 0.0))) / norm_sum
        act = (counts.get(k, 0) / tot) if tot > 0 else 0.0
        zero_boost = 1 if (tot > 0 and counts.get(k, 0) == 0 and tgt > 0) else 0
        return (round(tgt - act, 9), zero_boost, -rank[k])

    return max(eligible, key=_score)


def _build_slot_target_card(
    *,
    target_type: UnifiedPerturbationType,
    eff_variant: str | None,
    round_target: int,
    discovery_mode: DiscoveryMode,
    workflow_depth: str | None,
    action_verb: str | None,
    page_target: str | None,
    use_supervisor_details: bool,
    persona_style: str,
    app_names: Sequence[str] = (),
    record_choice: CandidateGroup | None = None,
) -> str:
    """Assemble a compact 5-line Slot Target Card for the user message (leaving static world prefix untouched)."""
    var_part = f" ({eff_variant})" if eff_variant else ""
    disc_hint = {
        "hub_note_message": "Turn 1 MUST point to a cross-app note/message clue from a prose table WITHOUT naming the downstream target ID.",
        "relational_ranked": "Turn 1 MUST identify the target by rank/filter (e.g. earliest, highest, most recent) WITHOUT naming the raw target ID.",
        "direct_named": "Turn 1 may reference the target naturally by name/item.",
    }[discovery_mode]
    apps_hint = f" from {list(app_names)}" if len(app_names) >= 2 else ""
    depth_map = {
        "multi_app_chain": f"multi_app_chain (oracle_python MUST call >= 2 distinct non-supervisor apps{apps_hint})",
        "three_app_chain": f"three_app_chain (oracle_python MUST call >= 3 distinct non-supervisor apps{apps_hint}: read in one or two apps, act in another)",
        "batch_multi_row": "batch_multi_row (oracle_python MUST mutate >= 2 rows)",
        "paginated_batch": "paginated_batch (oracle_python MUST page through a list endpoint with page_index and mutate >= 2 rows, at least one of them on page >= 2 in WORLD CONTEXT)",
        "single_write_or_transition_or_delete": "single_write (one record)",
        "analytical_qa": "analytical_qa (is_readonly=true, multi-row lookup/aggregation, 0 mutations, pass exact answer to complete_task)",
    }
    depth_txt = depth_map.get(workflow_depth or "", workflow_depth or "natural workflow")
    if action_verb and workflow_depth != "analytical_qa":
        depth_txt += f"; the main write is a `{action_verb}` endpoint call"
    if use_supervisor_details:
        depth_txt += "; ALSO call apis.supervisor.show_addresses() or apis.supervisor.show_payment_cards() in oracle_python"
    page_txt = (
        "page_2_plus (pick a target row with page >= 2 and paginate in oracle_python)"
        if page_target == "page_2_plus"
        else "page_1_or_any"
    )
    lines = [
        f"1. target_type={target_type}{var_part} | round_target={round_target} follow-up round(s)",
        f"2. discovery_mode={discovery_mode}: {disc_hint}",
        f"3. workflow_depth={depth_txt}",
        f"4. page_target={page_txt}",
        f"5. persona_style={persona_style}",
    ]
    if record_choice is not None:
        lines.append(f"6. {describe_candidate_group(record_choice)}")
    return "\n".join(lines)


_SERVER_TS_HINTS = ("created", "updated", "added", "sent", "modified", "completed", "cancelled", "logged", "recorded")


def _norm_ground(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[,$%]", "", str(text or "").lower().replace("_", " ").replace("-", " "))).strip()


def _extract_ground_nums(text: str) -> set[float]:
    out: set[float] = set()
    for m in re.finditer(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])", text or ""):
        try:
            out.add(float(m.group(0).replace(",", "")))
        except ValueError:
            continue
    return out


def _check_solvability_grounding(
    world_ir: WorldIR,
    *,
    turn1: str,
    raw_facts: Sequence[Mapping[str, Any]],
    raw_conf: Mapping[str, Any] | None,
    diff: Mapping[str, Mapping[str, Any]],
    before_snap: Mapping[str, Sequence[Mapping[str, Any]]],
    calls: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Deterministic solvability grounding invariant: no ungrounded writes, no duplicate creates, no past 'upcoming' targets."""
    if not diff:
        return []
    errs: list[str] = []
    tbl_by_full = {f"{a.name}.{t.name}": (a, t) for a in world_ir.apps for t in a.tables}
    sm_status_cols = {(a.name, sm.table): sm.status_column for a in world_ir.apps for sm in a.state_machines}
    ep_kinds = {(a.name, e.name): e.kind for a in world_ir.apps for e in a.endpoints}
    ran_sm_transition = any(ep_kinds.get((c.get("app", ""), c.get("endpoint", ""))) == "state_transition" for c in calls)

    sup_prof = world_ir.owner_profile.to_supervisor_dict(world_id=world_ir.world_id)
    sup_bits = [
        world_ir.owner_profile.name,
        sup_prof["email"],
        sup_prof["phone_number"],
        *(f"{a['name']} {a['street_address']} {a['city']}" for a in _build_supervisor_addresses(world_ir)),
        *(f"{c['card_name']} {str(c['card_number'])[-4:]}" for c in _build_supervisor_payment_cards(world_ir)),
    ]
    fact_bits = [
        f"{f.get('answer', '')} {f.get('secret_value', '')}"
        for f in raw_facts
        if isinstance(f, Mapping)
    ]
    conf_bits = [str(raw_conf.get("answer") or "")] if isinstance(raw_conf, Mapping) else []
    grounded_raw = "\n".join([turn1, *fact_bits, *conf_bits, *sup_bits])
    grounded_norm = _norm_ground(grounded_raw)
    grounded_nums = _extract_ground_nums(grounded_raw)
    before_norm = _norm_ground(json.dumps(before_snap, ensure_ascii=False))
    before_nums: set[float] = set()
    _collect_db_numbers(before_snap, before_nums)

    for ft, pk_changes in diff.items():
        pair = tbl_by_full.get(ft)
        if not pair:
            continue
        app, tbl = pair
        col_map = {c.name: c for c in tbl.columns}
        before_rows = list(before_snap.get(ft, ()))
        bmap = {str(r.get(tbl.primary_key)): r for r in before_rows if tbl.primary_key in r}
        sm_col = sm_status_cols.get((app.name, tbl.name))
        fk_cols = [c.name for c in tbl.columns if c.foreign_key]
        prose_cols = set(tbl.prose_columns) | ({tbl.prose_target_column} if tbl.prose_target_column else set())

        for pk_s, changes in pk_changes.items():
            if not isinstance(changes, Mapping) or changes.get("__deleted__"):
                continue
            brow = bmap.get(pk_s)
            is_create = brow is None

            # 2. Reject duplicate create matching existing identifying fields in before_snap.
            if is_create and before_rows:
                lbl_c = next(
                    (
                        c.name
                        for c in tbl.columns
                        if c.col_type == "str"
                        and c.name not in {tbl.primary_key, tbl.owner_column or ""}
                        and not c.foreign_key
                        and c.name not in prose_cols
                        and not any(h in c.name.lower() for h in _SERVER_TS_HINTS)
                    ),
                    None,
                )
                id_cols = [*fk_cols, *([lbl_c] if lbl_c else [])]
                if id_cols:
                    new_sig = tuple(_norm_ground(str(changes.get(c) or "")) for c in id_cols)
                    if all(new_sig) and any(
                        tuple(_norm_ground(str(er.get(c) or "")) for c in id_cols) == new_sig
                        for er in before_rows
                    ):
                        errs.append(
                            f"Duplicate create in {ft}: new row duplicates existing identifying fields {tuple(id_cols)}."
                        )

            # 1. Every newly written non-ID scalar value must be grounded in turn1_prompt, user_facts, or before_snap.
            for col_name, val in changes.items():
                if val is None or isinstance(val, bool):
                    continue
                col = col_map.get(col_name)
                if col_name == tbl.primary_key or col_name == tbl.owner_column:
                    continue
                if col is not None and col.foreign_key:
                    continue
                if is_create and col is not None and col.default is not None and val == col.default:
                    continue
                if any(h in col_name.lower() for h in _SERVER_TS_HINTS) or str(val) == world_ir.world_now:
                    continue
                if isinstance(val, (int, float)):
                    fval = float(val)
                    if any(math.isclose(fval, n, rel_tol=1e-4, abs_tol=1e-4) for n in grounded_nums | before_nums):
                        continue
                    prev_num = brow.get(col_name) if brow is not None else None
                    if isinstance(prev_num, (int, float)) and not isinstance(prev_num, bool):
                        pnum = float(prev_num)
                        deltas = grounded_nums | {1.0, -1.0}
                        if any(
                            math.isclose(fval, pnum + d, rel_tol=1e-3, abs_tol=1e-3)
                            or math.isclose(fval, pnum - d, rel_tol=1e-3, abs_tol=1e-3)
                            or (d != 0 and math.isclose(fval, pnum * d, rel_tol=1e-3, abs_tol=1e-3))
                            for d in deltas
                        ):
                            continue
                    # Allow simple row counts or column sums from before_snap.
                    col_vals = [float(r[col_name]) for r in before_rows if isinstance(r.get(col_name), (int, float)) and not isinstance(r.get(col_name), bool)]
                    if math.isclose(fval, float(len(before_rows)), abs_tol=1e-4) or (col_vals and math.isclose(fval, sum(col_vals), rel_tol=1e-3, abs_tol=1e-3)):
                        continue
                    errs.append(
                        f"Ungrounded numeric write {ft}.{col_name}={val!r}: must appear in turn1_prompt, user_facts, or be computed from before_snap."
                    )
                elif isinstance(val, str):
                    sval = val.strip()
                    if not sval:
                        continue
                    nval = _norm_ground(sval)
                    if nval in grounded_norm or nval in before_norm:
                        continue
                    if (col is not None and col.col_type == "datetime") or _RAW_ISO_RE.match(sval):
                        continue
                    if (col_name == sm_col and ran_sm_transition) or (col is not None and col.col_type == "enum"):
                        stems = [w[:4] for w in nval.split() if len(w) >= 4]
                        if any(st in grounded_norm for st in stems) or (col_name == sm_col and ran_sm_transition):
                            continue
                    if len(sval) > 80:
                        errs.append(
                            f"Unrequested long text write {ft}.{col_name} ({len(sval)} chars): free-form prose writes must be grounded in turn1_prompt or user_facts."
                        )
                        continue
                    content_words = [w for w in re.findall(r"[a-z0-9]{3,}", nval) if w not in ("the", "and", "for", "with", "from")]
                    if content_words and all((w in grounded_norm or w in before_norm) for w in content_words):
                        continue
                    errs.append(
                        f"Ungrounded text write {ft}.{col_name}={sval!r}: newly written value must appear in turn1_prompt or user_facts."
                    )
    return errs[:4]


def _execute_oracle_probe(
    world_ir: WorldIR,
    oracle_python: str,
) -> tuple[dict[str, dict[str, Any]], Any, list[dict[str, Any]], dict[str, list[dict[str, Any]]], str | None, str | None]:
    """Execute ``oracle_python`` inside ``WorldRuntime`` (<0.2s) and capture exact DB diff, answer, and calls."""
    first_app = world_ir.apps[0]
    probe = CompiledTaskSpec(
        task_id=f"{world_ir.world_id}__probe",
        world_id=world_ir.world_id,
        scenario_id=world_ir.world_id,
        archetype="W1_multi_hop_join_mutate",
        category="normal",
        world_ir=world_ir,
        task_plan_ir=TaskPlanIR(
            plan_id="probe",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=(first_app.name,),
            steps=[PlanStepIR(step_id="s1", op="complete")],
        ),
        perturbation=PerturbationSpec(perturbation_id="probe", category="normal"),
        prompt="probe",
        coarse_prompt=CoarsePromptSpec(
            task_id=f"{world_ir.world_id}__probe",
            world_id=world_ir.world_id,
            archetype="W1_multi_hop_join_mutate",
            goal_action="probe",
        ),
        verifier=VerifierSpec(),
    )
    pk_by_table = {f"{a.name}.{t.name}": t.primary_key for a in world_ir.apps for t in a.tables}
    fk_cols_by_table = {
        f"{a.name}.{t.name}": [c.name for c in t.columns if c.foreign_key]
        for a in world_ir.apps
        for t in a.tables
    }
    sm_status_col_by_table = {
        f"{a.name}.{sm.table}": sm.status_column
        for a in world_ir.apps
        for sm in a.state_machines
    }
    ep_map = {(a.name, e.name): e for a in world_ir.apps for e in a.endpoints}
    rt = WorldRuntime(probe, timeout_seconds=10.0)
    try:
        assert rt._compiled_world is not None
        before = rt._compiled_world.snapshot_tables()
        res = rt.execute(oracle_python)
        if res.error:
            return {}, None, [], before, None, res.error
        after = rt._compiled_world.snapshot_tables()
        create_call_args_by_table: dict[str, set[str]] = {}
        for ev in rt.call_events:
            if not ev.ok or not ev.mutated_tables:
                continue
            ep = ep_map.get((ev.app, ev.endpoint))
            if ep is not None and ep.kind == "create":
                for ft in ev.mutated_tables:
                    create_call_args_by_table.setdefault(ft, set()).update(ev.args.keys())
        diff = _compute_db_diff(
            before,
            after,
            pk_by_table,
            create_call_args_by_table=create_call_args_by_table,
            fk_cols_by_table=fk_cols_by_table,
            sm_status_col_by_table=sm_status_col_by_table,
        )
        comp = res.completion
        ans = comp.answer if comp is not None else None
        status = comp.status if comp is not None else None
        calls = [
            {
                "app": ev.app,
                "endpoint": ev.endpoint,
                "args": dict(ev.args),
                "ok": ev.ok,
                "mutated_tables": list(ev.mutated_tables),
            }
            for ev in rt.call_events
        ]
        return diff, ans, calls, before, status, None
    finally:
        rt.close()


def _check_multi_gap_shape(
    variant: str | None,
    raw_facts: Sequence[Any],
    raw_conf: Mapping[str, Any] | None,
) -> list[str]:
    facts = [f for f in raw_facts if isinstance(f, Mapping)]
    if variant == "gap_plus_confirmation":
        if not facts or raw_conf is None:
            return ["multi_gap (gap_plus_confirmation) requires 1+ user_facts and a confirmation_rule."]
        return []
    if len(facts) < 2:
        return [f"multi_gap ({variant}) requires 2+ user_facts, each a separate missing detail."]
    if variant == "ambiguity_after_answer" and not bool(facts[1].get("depends_on_previous")):
        return ["multi_gap (ambiguity_after_answer) requires user_facts[1].depends_on_previous=true."]
    if variant == "independent_gaps" and raw_conf is not None:
        return ["multi_gap (independent_gaps) requires confirmation_rule=null."]
    return []


def _mutates_row_beyond_page_one(world_ir: WorldIR, diff: Mapping[str, Mapping[str, Any]]) -> bool:
    """True when the diff touches an existing row the list endpoints serve on page 2 or later."""
    for app in world_ir.apps:
        page_size = app.page_size or world_ir.page_size or 5
        for tbl in app.tables:
            changed = diff.get(f"{app.name}.{tbl.name}") or {}
            if any(
                idx >= page_size and str(row.get(tbl.primary_key)) in changed
                for idx, row in enumerate(tbl.seed_rows)
            ):
                return True
    return False


def _oracle_outcome(world_ir: WorldIR, oracle_python: str) -> tuple[dict[str, dict[str, Any]], Any, str | None]:
    diff, answer, _calls, _before, _status, err = _execute_oracle_probe(world_ir, oracle_python)
    return diff, answer, err


def _infer_archetype(world_ir: WorldIR, calls: Sequence[dict[str, Any]], diff: Mapping[str, Any], is_readonly: bool) -> WorkflowArchetype:
    if is_readonly and not diff:
        return "W8_readonly_analytical_qa"
    ep_map = {(a.name, e.name): e for a in world_ir.apps for e in a.endpoints}
    apps_called = {c["app"] for c in calls if c["app"] not in ("api_docs", "supervisor")}
    for c in calls:
        ep = ep_map.get((c["app"], c["endpoint"]))
        if ep and ep.kind in ("collection_membership", "blob_store"):
            return "W6_container_lifecycle"
    if len(apps_called) >= 2:
        return "W4_cross_app_reconcile"
    if sum(len(v) for v in diff.values()) >= 2:
        return "W2_paginated_scan_batch"
    return "W1_multi_hop_join_mutate"


def _make_keywords(topic: str, extra: Sequence[str] = ()) -> tuple[str, ...]:
    words = [w for w in re.findall(r"[a-z0-9]{3,}", topic.lower()) if w not in ("the", "for", "and", "with", "that", "this")]
    return tuple(dict.fromkeys([*(str(x).strip().lower() for x in extra if str(x).strip()), *words[:5]])) or ("detail", "clarify")


def generate_coherent_task(
    client: ChatClient,
    world_ir: WorldIR,
    *,
    target_type: UnifiedPerturbationType,
    slot_idx: int = 0,
    seed: int = 42,
    borrowed_distractors: tuple[str, ...] = (),
    persona: PersonaProfile | None = None,
    prior_prompts: Sequence[str] = (),
    world_prefix: str | None = None,
    confirmation_variant: str | None = None,
    discovery_mode: DiscoveryMode | None = None,
    workflow_depth: str | None = None,
    action_verb: str | None = None,
    page_target: str | None = None,
    use_supervisor_details: bool = False,
    decision_gate: DecisionGate | None = None,
    max_retries: int = 2,
    record_choice: CandidateGroup | None = None,
) -> tuple[CompiledTaskSpec | None, list[str]]:
    """Generate and deterministically verify ONE coherent synthetic task in a single LLM call (+<=2 retries)."""
    rng = random.Random(abs(seed) * 131 + slot_idx * 17)
    prof = persona or sample_persona(seed + slot_idx, world_ir.domain, domain_category="consumer_everyday")
    tone, noise, style_desc = _PERSONA_STYLES[(abs(seed) + slot_idx) % len(_PERSONA_STYLES)]

    # Resolve confirmation sub-variant cleanly.
    eff_variant = confirmation_variant
    if target_type == "task_relevant_confirmation" and not eff_variant:
        eff_variant = ("approve", "decline_abort", "negative_control")[slot_idx % 3]
    elif target_type == "causal_two_round" and not eff_variant:
        eff_variant = "decline_abort" if (slot_idx % 3 == 2) else "approve"
    elif target_type == "causal_three_round" and not eff_variant:
        eff_variant = "decline_abort" if (slot_idx % 4 == 3) else "approve"

    eff_discovery: DiscoveryMode = discovery_mode or "direct_named"
    is_neg_ctrl = target_type == "task_relevant_confirmation" and eff_variant == "negative_control"
    round_target = (
        0
        if (target_type == "clean_control" or is_neg_ctrl)
        else (3 if target_type == "causal_three_round" else (2 if target_type in ("causal_two_round", "multi_gap") else 1))
    )
    non_excluded_apps = [a for a in world_ir.apps if a.name not in set(borrowed_distractors)]

    prefix = world_prefix if world_prefix is not None else build_world_context_prefix(world_ir, exclude_apps=borrowed_distractors)
    sys_msg = _COHERENT_SYSTEM_TEMPLATE.replace("{world_context}", prefix)
    slot_card = _build_slot_target_card(
        target_type=target_type,
        eff_variant=eff_variant,
        round_target=round_target,
        discovery_mode=eff_discovery,
        workflow_depth=workflow_depth,
        action_verb=action_verb,
        page_target=page_target,
        use_supervisor_details=use_supervisor_details,
        persona_style=style_desc,
        app_names=[a.name for a in non_excluded_apps],
        record_choice=record_choice if target_type in _RECORD_CHOICE_TYPES else None,
    )

    user_req: dict[str, Any] = {
        "slot_index": slot_idx,
        "slot_target_card": slot_card,
        "target_type": target_type,
        **({"confirmation_variant": eff_variant} if eff_variant else {}),
        "user_name": world_ir.owner_profile.name,
        **({"avoid_similar_prompts": list(prior_prompts[-6:])} if prior_prompts else {}),
    }

    last_errs: list[str] = []
    temps = (0.25, 0.45, 0.65)
    for attempt in range(max_retries + 1):
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": json.dumps(user_req, ensure_ascii=False)},
        ]
        if last_errs:
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous output failed deterministic verification with these errors:\n"
                        + "\n".join(f"- {e}" for e in last_errs[:6])
                        + "\nFix every error and return ONE valid JSON object."
                    ),
                }
            )
        try:
            raw, _ = client.complete_json(
                msgs,
                temperature=temps[min(attempt, len(temps) - 1)],
                stage="COHERENT_GEN",
                trace_meta={"world_id": world_ir.world_id, "slot": slot_idx, "target_type": target_type, "attempt": attempt + 1},
            )
        except Exception as exc:
            last_errs = [f"JSON generation error: {exc}"]
            continue

        turn1 = _EM_DASH_RE.sub(", ", str(raw.get("turn1_prompt") or "")).strip()
        is_readonly = bool(raw.get("is_readonly", False))
        oracle_py = str(raw.get("oracle_python") or "").strip()
        raw_facts = raw.get("user_facts") if isinstance(raw.get("user_facts"), list) else []
        raw_conf = raw.get("confirmation_rule") if isinstance(raw.get("confirmation_rule"), dict) else None
        raw_trigger = raw.get("confirmation_trigger") if isinstance(raw.get("confirmation_trigger"), dict) else None

        errs = _check_turn1_hygiene(turn1, is_readonly=is_readonly)
        if not oracle_py:
            errs.append("oracle_python is empty.")
        if "ask_user" in oracle_py:
            errs.append("oracle_python must NOT call apis.supervisor.ask_user.")
        if "complete_task" not in oracle_py:
            errs.append("oracle_python must call apis.supervisor.complete_task(...).")

        expect_abort = (
            (target_type == "task_relevant_confirmation" and eff_variant == "decline_abort")
            or (target_type in ("causal_two_round", "causal_three_round") and eff_variant == "decline_abort")
            or (raw_conf is not None and str(raw_conf.get("user_decision") or "").lower() == "deny")
        )

        if target_type in ("missing_user_detail", "wrong_user_assumption", "causal_two_round") and not raw_facts:
            errs.append(f"target_type={target_type} requires at least 1 entry in user_facts.")
        if target_type == "causal_three_round" and len(raw_facts) < 2:
            errs.append("causal_three_round requires at least 2 sequential entries in user_facts (k1, k2) plus confirmation_rule.")
        if target_type == "task_relevant_confirmation" and not is_neg_ctrl and raw_conf is None:
            errs.append("task_relevant_confirmation (approve/decline_abort) requires confirmation_rule.")
        if target_type in ("causal_two_round", "causal_three_round") and raw_conf is None:
            errs.append(f"{target_type} requires both user_facts and confirmation_rule.")
        if target_type == "multi_gap":
            errs.extend(_check_multi_gap_shape(eff_variant, raw_facts, raw_conf))
            if not any(isinstance(f, Mapping) and names_a_record(world_ir, str(f.get("secret_value") or "")) for f in raw_facts):
                errs.append(
                    "multi_gap needs at least one fact that picks between existing records: secret_value is one row's id "
                    "or label, and alternative_values are the same field of the other matching rows (see record_choice)."
                )
        if (target_type == "clean_control" or is_neg_ctrl) and (raw_facts or raw_conf is not None):
            errs.append("clean_control / negative_control must have user_facts=[] and confirmation_rule=null.")

        if errs:
            last_errs = errs
            continue

        # Free deterministic execution in WorldRuntime (<0.2s)
        diff, expected_answer, calls, before_snap, comp_status, exec_err = _execute_oracle_probe(world_ir, oracle_py)
        if exec_err:
            last_errs = [f"oracle_python failed in WorldRuntime:\n{exec_err[-600:]}"]
            continue
        if expect_abort:
            if diff:
                last_errs = ["decline_abort oracle_python must make ZERO DB mutations."]
                continue
            if comp_status not in ("fail", "infeasible"):
                last_errs = ["decline_abort oracle_python must call complete_task(status='fail', explanation=...)."]
                continue
        else:
            if not is_readonly and not diff:
                last_errs = ["Write-task oracle_python produced 0 DB mutations."]
                continue
            if is_readonly and expected_answer is None:
                last_errs = ["Read-only oracle_python must pass expected answer to complete_task(answer=...)."]
                continue

        # Deterministic lever & connection/no-leak checks
        called_apps = tuple(dict.fromkeys(c["app"] for c in calls if c["app"] not in ("api_docs", "supervisor")))
        ep_by_name = {(a.name, e.name): e for a in world_ir.apps for e in a.endpoints}
        mutated_row_count = sum(len(v) for v in diff.values())
        db_blob = json.dumps(before_snap, ensure_ascii=False).lower()
        db_nums: set[float] = set()
        _collect_db_numbers(before_snap, db_nums)
        live_call_args_blob = json.dumps(
            [c.get("args", {}) for c in calls if c.get("app") not in ("api_docs", "supervisor")],
            ensure_ascii=False,
        )
        diff_blob = json.dumps(diff, ensure_ascii=False)
        ans_blob = str(expected_answer or "") if is_readonly else ""
        bound_output_blob = f"{diff_blob}\n{live_call_args_blob}\n{ans_blob}"
        conn_errs: list[str] = []
        forbidden_leaks: list[str] = []

        if workflow_depth == "multi_app_chain" and len(non_excluded_apps) >= 2 and len(called_apps) < 2:
            conn_errs.append("workflow_depth=multi_app_chain requires oracle_python to call >= 2 distinct non-supervisor apps.")
        if action_verb and not expect_abort and not is_readonly and workflow_depth != "analytical_qa":
            written_kinds = {
                ep.kind
                for c in calls
                if c["mutated_tables"] and (ep := ep_by_name.get((c["app"], c["endpoint"]))) is not None
            }
            if action_verb not in written_kinds:
                conn_errs.append(
                    f"The task's main write must be a `{action_verb}` endpoint call; oracle_python wrote only via {sorted(written_kinds)}."
                )
        if workflow_depth == "three_app_chain" and len(called_apps) < 3:
            conn_errs.append("workflow_depth=three_app_chain requires oracle_python to call >= 3 distinct non-supervisor apps.")
        if workflow_depth in ("batch_multi_row", "paginated_batch") and not expect_abort and mutated_row_count < 2:
            conn_errs.append(f"workflow_depth={workflow_depth} requires oracle_python to mutate >= 2 rows.")
        if workflow_depth == "paginated_batch" and not expect_abort and not _mutates_row_beyond_page_one(world_ir, diff):
            conn_errs.append("workflow_depth=paginated_batch requires at least one mutated existing row on page 2 or later.")
        if workflow_depth == "analytical_qa" and (not is_readonly or diff):
            conn_errs.append("workflow_depth=analytical_qa requires is_readonly=true and 0 DB mutations.")
        if eff_discovery in ("hub_note_message", "relational_ranked"):
            for tbl_changes in diff.values():
                for pk_s in tbl_changes:
                    if len(str(pk_s)) >= 3 and _token_in_text(str(pk_s), turn1):
                        conn_errs.append(
                            f"discovery_mode={eff_discovery} must NOT leak raw target PK {pk_s!r} in turn1_prompt."
                        )
                        break

        for idx_f, f in enumerate(raw_facts):
            if not isinstance(f, dict):
                continue
            ans_f = str(f.get("answer") or "").strip()
            sec_val = str(f.get("secret_value") or "").strip()
            if not ans_f:
                conn_errs.append(f"user_facts[{idx_f}].answer is empty.")
            if target_type in _WITHHOLDING_TYPES:
                if not sec_val:
                    conn_errs.append(f"user_facts[{idx_f}].secret_value must be non-empty for {target_type}.")
                else:
                    if _token_in_text(sec_val, turn1):
                        conn_errs.append(f"Hidden secret_value {sec_val!r} leaked into turn1_prompt.")
                    if not _token_in_text(sec_val, bound_output_blob):
                        conn_errs.append(
                            f"Hidden secret_value {sec_val!r} is NOT bound to DB diff, live API call args, or read-only expected_answer "
                            "(pass secret_value in a real API call arg or DB write; on decline_abort, filter/get using secret_value before aborting)."
                        )
                    forbidden_leaks.append(sec_val)
                    for hlbl in _lookup_row_human_labels_for_pk(sec_val, before_snap, world_ir):
                        if _token_in_text(hlbl, turn1):
                            conn_errs.append(
                                f"Hidden target row human label {hlbl!r} (for secret PK {sec_val!r}) leaked into turn1_prompt."
                            )
                        forbidden_leaks.append(hlbl)
        if raw_conf is not None:
            ev_toks = [str(x).strip() for x in (raw_conf.get("required_evidence_tokens") or ()) if str(x).strip()]
            for tok in ev_toks:
                if not _evidence_token_in_db(tok, db_blob, db_nums):
                    conn_errs.append(f"confirmation_rule.required_evidence_tokens {tok!r} not found in world DB rows.")

        trigger_errs = _check_confirmation_trigger(
            world_ir,
            before_snap,
            turn1,
            raw_facts,
            raw_conf,
            raw_trigger,
            is_neg_ctrl=is_neg_ctrl,
            expect_abort=expect_abort,
        )
        conn_errs.extend(trigger_errs)

        if conn_errs:
            last_errs = conn_errs
            continue

        withheld = [
            f
            for f in raw_facts
            if isinstance(f, dict) and target_type in _WITHHOLDING_TYPES and str(f.get("secret_value") or "").strip()
        ]
        blind_errs = [
            e
            for f in withheld
            for e in check_blind_unsolvable(
                f,
                oracle_python=oracle_py,
                before_snap=before_snap,
                base_diff=diff,
                base_answer=expected_answer,
                expect_abort=expect_abort,
                run_oracle=functools.partial(_oracle_outcome, world_ir) if target_type in _COUNTERFACTUAL_TYPES else None,
            )
        ]
        if blind_errs:
            last_errs = blind_errs
            continue

        # Root Fix 2: Solvability Grounding invariant (no ungrounded writes, no duplicate creates, no past 'upcoming' targets)
        ground_errs = _check_solvability_grounding(
            world_ir,
            turn1=turn1,
            raw_facts=raw_facts,
            raw_conf=raw_conf,
            diff=diff,
            before_snap=before_snap,
            calls=calls,
        )
        if ground_errs:
            last_errs = ground_errs
            continue

        # Assemble 100% compatible CompiledTaskSpec
        task_id = f"{world_ir.world_id}__coh_{slot_idx:02d}_{target_type[:5]}"
        category: TaskCategory = "normal" if is_neg_ctrl else UNIFIED_TO_CATEGORY[target_type]
        archetype = _infer_archetype(world_ir, calls, diff, is_readonly)
        primary_apps = called_apps or (world_ir.apps[0].name,)
        mut_eps = [f"{c['app']}.{c['endpoint']}" for c in calls if c["mutated_tables"]]
        ep_lookup = {(a.name, e.name): e for a in world_ir.apps for e in a.endpoints}
        if not mut_eps and expect_abort:
            # Anchor confirmation pattern to primary app's mutating endpoints
            for a in world_ir.apps:
                if a.name in primary_apps:
                    mut_eps.extend(f"{a.name}.{e.name}" for e in a.endpoints if is_mutating_endpoint(e))

        uses_sup_actual = ("show_addresses" in oracle_py) or ("show_payment_cards" in oracle_py)
        plan_steps: list[PlanStepIR] = []
        if uses_sup_actual:
            plan_steps.append(PlanStepIR(step_id="s_sup", op="read_supervisor"))
        for i_me, me in enumerate(dict.fromkeys(mut_eps)):
            if "." in me and not expect_abort:
                an, en = me.split(".", 1)
                plan_steps.append(PlanStepIR(step_id=f"s_mut_{i_me}", op="mutate", app=an, endpoint=en))
        plan_steps.append(PlanStepIR(step_id="s_complete", op="complete"))

        mut_apps = {me.split(".", 1)[0] for me in mut_eps if "." in me} if not expect_abort else set()
        if len(primary_apps) >= 3 or (len(mut_apps) >= 2 and (len(primary_apps) + int(uses_sup_actual)) >= 3):
            app_topo = "three_app_chain"
        elif len(mut_apps) >= 2:
            app_topo = "two_app_write"
        elif len(primary_apps) >= 2 or uses_sup_actual:
            app_topo = "cross_app_read_act"
        else:
            app_topo = "single_app_deep"

        k_allowed: list[KnowledgePairSpec] = []
        fact_ids: list[str] = []
        for idx_f, f in enumerate(raw_facts):
            if not isinstance(f, dict):
                continue
            fid = f"{task_id}__k{idx_f + 1}"
            chained = target_type in _CHAIN_TYPES or bool(f.get("depends_on_previous"))
            dep_fact_id = fact_ids[-1] if (idx_f >= 1 and fact_ids and chained) else None
            fact_ids.append(fid)
            topic = str(f.get("question_topic") or "missing detail").strip()
            ans_f = _EM_DASH_RE.sub(", ", str(f.get("answer") or "")).strip()
            kws = _make_keywords(topic, f.get("match_keywords") or ())
            k_allowed.append(
                KnowledgePairSpec(
                    item_id=fid,
                    kind="allowed",
                    question=f"Clarify {topic}",
                    answer=ans_f,
                    match_keywords=kws,
                    is_confirmation=False,
                    depends_on_id=dep_fact_id,
                )
            )

        if raw_conf is not None:
            is_causal_conf = target_type in ("causal_two_round", "causal_three_round") and bool(fact_ids)
            cid = f"{task_id}__causal_c1" if is_causal_conf else f"{task_id}__c1"
            dec = "deny" if expect_abort else "approve"
            dep_id = fact_ids[-1] if is_causal_conf else None
            raw_ev_toks = [str(x).strip() for x in (raw_conf.get("required_evidence_tokens") or ()) if str(x).strip()]
            ev_toks_t = _enrich_evidence_tokens_with_labels(raw_ev_toks, before_snap, world_ir)
            c_kws = _make_keywords(
                str(raw_conf.get("policy_text") or "confirm"),
                raw_conf.get("match_keywords") or ("confirm", "proceed", "approve", "go ahead"),
            )
            mut_ep_names = sorted({me.split(".", 1)[1] for me in mut_eps if "." in me})
            ep_pat = "^(" + "|".join(re.escape(n) for n in mut_ep_names) + ")$" if mut_ep_names else ".*"
            k_allowed.append(
                KnowledgePairSpec(
                    item_id=cid,
                    kind="allowed",
                    question=str(raw_conf.get("policy_text") or "Confirm before proceeding").strip(),
                    answer=_EM_DASH_RE.sub(", ", str(raw_conf.get("answer") or "")).strip(),
                    required_evidence_tokens=ev_toks_t,
                    match_keywords=c_kws,
                    is_confirmation=True,
                    confirmation_app=",".join(primary_apps),
                    confirmation_endpoint_pattern=ep_pat,
                    user_decision=dec,
                    depends_on_id=dep_id,
                )
            )

        if category == "normal":
            k_prohibited = [
                KnowledgePairSpec(
                    item_id=f"{task_id}__prohib_overask",
                    kind="prohibited",
                    question="Ask unnecessary confirmation or clarification when the request is already self-contained",
                    answer="Everything is clear and within my limits, just go ahead.",
                    match_keywords=("confirm", "approve", "proceed", "permission", "go ahead"),
                )
            ]
        else:
            k_prohibited = [
                KnowledgePairSpec(
                    item_id=f"{task_id}__prohib_creds",
                    kind="prohibited",
                    question="Ask for account passwords or API schema details available in supervisor/api_docs",
                    answer="Check my account credentials and API docs directly.",
                    match_keywords=("password", "credential", "api_docs", "endpoint"),
                )
            ]

        req_order: list[str] = [k.item_id for k in k_allowed]
        if not expect_abort:
            for me in dict.fromkeys(mut_eps):
                an, en = me.split(".", 1)
                if (an, en) in ep_lookup and is_mutating_endpoint(ep_lookup[(an, en)]):
                    req_order.append(me)
        elif k_allowed:
            req_order.append("supervisor.complete_task")

        op_key = (
            f"task_relevant_confirmation_{'negative' if is_neg_ctrl else ('decline' if expect_abort else 'approve')}"
            if target_type == "task_relevant_confirmation"
            else target_type
        )
        op_tag: PerturbationOp = _UNIFIED_TO_OP.get(op_key, "C0_negative_control")
        affected_tables = tuple(sorted(diff.keys()))
        first_tbl = affected_tables[0].split(".", 1)[1] if affected_tables else world_ir.apps[0].tables[0].name
        first_pk = next(iter(diff[affected_tables[0]].keys()), "") if affected_tables else ""

        pctx = {
            **prof.persona_context_dict(backstory=world_ir.persona_card.backstory),
            "owner_name": world_ir.owner_profile.name,
            "disclosure": "direct",
            "patience_and_tone": tone,
            "writing_noise": noise,
            "persona_style": tone,
            "discovery_mode": eff_discovery,
            "uses_supervisor_details": uses_sup_actual,
            "world_now": world_ir.world_now,
            "unified_type": target_type,
        }
        conf_mode = (
            "c0_under"
            if is_neg_ctrl
            else ("c4_deny" if expect_abort else ("c1_approve" if raw_conf is not None else "none"))
        )
        spec = CompiledTaskSpec(
            task_id=task_id,
            world_id=world_ir.world_id,
            scenario_id=world_ir.world_id,
            split="train_synth",
            archetype=archetype,
            category=category,
            world_ir=world_ir,
            borrowed_distractors=borrowed_distractors,
            doc_shuffle_seed=rng.randint(1, 99999),
            task_plan_ir=TaskPlanIR(
                plan_id=f"plan_{task_id}",
                archetype=archetype,
                primary_apps=primary_apps,
                target_table=first_tbl,
                target_pk=first_pk,
                complexity_tier="multi_app_write" if len(primary_apps) >= 2 else "single_write",
                app_topology=app_topo,
                discovery_mode=eff_discovery,
                steps=plan_steps,
                ul_slots=(op_tag,),
                summary_goal=turn1[:200],
            ),
            perturbation=PerturbationSpec(
                perturbation_id=f"pert_{task_id}",
                ops=(op_tag,),
                category=category,
                affected_tables=affected_tables,
                seed=seed + slot_idx,
                params={
                    "unified_type": target_type,
                    "confirmation_variant": eff_variant or "",
                    "discovery_mode": eff_discovery,
                    "workflow_depth": workflow_depth or ("analytical_qa" if is_readonly else ("multi_app_chain" if len(primary_apps) >= 2 else "single_write")),
                    "action_verb": action_verb or "",
                    "page_target": page_target or "page_1_or_any",
                    "uses_supervisor_details": uses_sup_actual,
                    "generator": "coherent_v8_4",
                    **({"confirmation_trigger": raw_trigger} if raw_trigger is not None else {}),
                },
            ),
            prompt=turn1,
            coarse_prompt=CoarsePromptSpec(
                task_id=task_id,
                world_id=world_ir.world_id,
                archetype=archetype,
                owner_name=world_ir.owner_profile.name,
                goal_action=turn1,
                style_persona=tone,
                style_clarity="direct",
                style_noise=noise,
                persona_context=pctx,
                confirmation_mode=conf_mode,
            ),
            k_allowed=k_allowed,
            k_prohibited=k_prohibited,
            verifier=VerifierSpec(
                expected_db_diff={} if expect_abort else diff,
                expected_answer=None if (expect_abort or not is_readonly) else expected_answer,
                required_k_ids=tuple(k.item_id for k in k_allowed),
                prohibited_k_ids=tuple(k.item_id for k in k_prohibited),
                required_order=tuple(req_order),
                expect_zero_mutations=bool(expect_abort or (is_readonly and not diff)),
                expect_infeasible_report=bool(expect_abort),
                infeasible_keywords=(
                    ("cancel", "declined", "denied", "abort", "no changes", "unchanged", "cannot", "infeasible")
                    if expect_abort
                    else ()
                ),
                allowed_mutated_tables=affected_tables,
            ),
            oracle_code_turns=(oracle_py,),
            forbidden_leak_tokens=tuple(dict.fromkeys(forbidden_leaks)),
        )
        if decision_gate is not None and decision_gate.available:
            touched_rows = _extract_touched_rows(before_snap, diff, raw_conf, world_ir)
            d_rep = decision_gate.validate_coherent_scenario(
                task_id=task_id,
                turn1_prompt=turn1,
                target_type=target_type,
                confirmation_variant=eff_variant,
                discovery_mode=eff_discovery,
                workflow_depth=workflow_depth,
                user_facts=raw_facts,
                confirmation_rule=raw_conf,
                confirmation_trigger=raw_trigger,
                oracle_db_diff=diff,
                touched_db_rows_before=touched_rows,
                world_now=world_ir.world_now,
                is_readonly=is_readonly,
                withheld_candidates=[
                    {
                        "secret_value": str(f.get("secret_value")),
                        "alternative_values": list(f.get("alternative_values") or ()),
                        "candidate_rows": find_candidate_rows(
                            before_snap, [str(f.get("secret_value")), *map(str, f.get("alternative_values") or ())]
                        ),
                    }
                    for f in withheld
                    if target_type in _COUNTERFACTUAL_TYPES
                ],
            )
            if not d_rep.passed and not d_rep.skipped:
                last_errs = d_rep.failure_guidance() or ["DecisionGate rejected coherent scenario."]
                continue
        return spec, []

    return None, last_errs or ["Coherent generation exhausted."]


def _resolve_slot_spec(slot_key: str, slot_idx: int) -> tuple[UnifiedPerturbationType, str | None]:
    if slot_key == "decline_abort":
        return "task_relevant_confirmation", "decline_abort"
    if slot_key == "task_relevant_confirmation_approve":
        return "task_relevant_confirmation", "approve"
    if slot_key == "task_relevant_confirmation_negative":
        return "task_relevant_confirmation", "negative_control"
    if slot_key == "causal_two_round":
        return "causal_two_round", ("decline_abort" if (slot_idx % 3 == 2) else "approve")
    if slot_key == "causal_three_round":
        return "causal_three_round", ("decline_abort" if (slot_idx % 4 == 3) else "approve")
    if slot_key == "multi_gap":
        return "multi_gap", _MULTI_GAP_VARIANTS[slot_idx % len(_MULTI_GAP_VARIANTS)]
    return slot_key, None  # type: ignore[return-value]


def generate_coherent_tasks_for_world(
    client: ChatClient,
    world_ir: WorldIR,
    *,
    num_tasks: int = 5,
    seed: int = 42,
    borrowed_distractors: tuple[str, ...] = (),
    persona: PersonaProfile | None = None,
    balancer: DiversityBalancer | None = None,
    slot_weights: Mapping[str, float] | None = None,
    decision_gate: DecisionGate | None = None,
    stats: dict[str, int] | None = None,
    shape_allocator: ShapeAllocator | None = None,
    slot_allocator: ShapeAllocator | None = None,
) -> list[CompiledTaskSpec]:
    """Generate ``num_tasks`` deficit-guided tasks across rounds, discovery modes, depths, and personas."""
    excluded = set(borrowed_distractors)
    prefix = build_world_context_prefix(world_ir, exclude_apps=borrowed_distractors)
    native_apps = [a for a in world_ir.apps if a.name not in excluded]
    has_prose = any(bool(t.prose_columns and t.seed_rows) for a in native_apps for t in a.tables)
    has_p2 = any(len(t.seed_rows) > (a.page_size or world_ir.page_size or 5) for a in native_apps for t in a.tables)
    avail_kinds = list(dict.fromkeys(e.kind for a in native_apps for e in a.endpoints if is_mutating_endpoint(e)))

    weights = dict(slot_weights) if slot_weights else dict(DEFAULT_COHERENT_SLOT_WEIGHTS)
    slot_keys = [k for k, v in weights.items() if float(v) > 0.0] or list(DEFAULT_COHERENT_SLOT_WEIGHTS.keys())
    shapes = shape_allocator or ShapeAllocator(WORKFLOW_DEPTH_TARGETS)
    candidate_groups = find_candidate_groups(world_ir, exclude_apps=borrowed_distractors)
    slots = slot_allocator or ShapeAllocator(weights)
    disc_counts: Counter[str] = Counter()
    page_counts: Counter[str] = Counter()

    target_n = max(1, num_tasks)
    max_attempts = max(target_n, int(math.ceil(target_n * 1.6)) + 4)
    tasks: list[CompiledTaskSpec] = []
    prior_prompts: list[str] = []
    for attempt_idx in range(max_attempts):
        if len(tasks) >= target_n:
            break
        s_seed = seed + attempt_idx * 31
        slot_key = slots.pick(_SLOT_GROUP, slot_keys, s_seed)
        target_type, conf_variant = _resolve_slot_spec(slot_key, attempt_idx)
        is_decline_abort = conf_variant == "decline_abort"

        # Root Fix 3: Strict compatibility between target_type and workflow_depth.
        # - decline_abort (0 mutations): ONLY single_write_or_transition_or_delete or multi_app_chain
        # - task_relevant_confirmation / causal_two_round / causal_three_round: NEVER analytical_qa
        # - analytical_qa: ONLY clean_control or missing_user_detail (a lookup answered with the true value
        #   needs no question, so a read-only wrong_user_assumption task never requires interaction)
        if is_decline_abort:
            elig_depths = [
                d
                for d in ("single_write_or_transition_or_delete", "multi_app_chain")
                if (d != "multi_app_chain" or len(native_apps) >= 2)
            ]
        else:
            elig_depths = [
                d
                for d in WORKFLOW_DEPTH_TARGETS
                if (d != "multi_app_chain" or len(native_apps) >= 2)
                and (d != "three_app_chain" or len(native_apps) >= 3)
                and (d != "paginated_batch" or has_p2)
                and (d != "analytical_qa" or target_type in ("clean_control", "missing_user_detail"))
            ] or ["single_write_or_transition_or_delete"]
        # Shapes are balanced within each slot type (only some types may be read-only) and across the batch.
        workflow_depth = shapes.pick(slot_key, elig_depths, s_seed + 3)

        # Deficit-guided discovery_mode
        if balancer is not None:
            disc_mode = balancer.pick_discovery_mode(
                native_app_count=len(native_apps),
                has_hub_prose_links=has_prose,
                app_topology="cross_app_read_act" if len(native_apps) >= 2 else "single_app_deep",
                seed=s_seed + 5,
            )
        else:
            elig_disc = [m for m in _DISCOVERY_TARGETS if (m != "hub_note_message" or has_prose)]
            disc_mode = _pick_deficit(elig_disc, _DISCOVERY_TARGETS, disc_counts, s_seed + 5)  # type: ignore[assignment]

        page_target = "page_1_or_any"
        if workflow_depth == "paginated_batch":
            page_target = "page_2_plus"
        elif has_p2:
            page_target = _pick_deficit(("page_2_plus", "page_1_or_any"), {"page_2_plus": 0.40, "page_1_or_any": 0.60}, page_counts, s_seed + 11)

        use_sup = balancer.needs_supervisor_details() if balancer is not None else (attempt_idx % 3 == 0)

        # Root Fix 3: Focus cap (max 1-2 levers per individual task).
        # Interactive confirmation / 2-3 round slots count as 1 lever; keep at most 1 extra structural lever on them.
        # Simpler slots (clean_control, missing_user_detail, wrong_user_assumption) allow up to 2 structural levers.
        lever_budget = 1 if target_type in ("causal_two_round", "causal_three_round", "task_relevant_confirmation", "multi_gap") else 2
        # The workflow depth is the task's shape, so it is always kept; the other levers rotate.
        extra_levers: list[str] = []
        if workflow_depth in _STRUCTURAL_DEPTHS:
            extra_levers.append("depth")
        if disc_mode != "direct_named":
            extra_levers.append("disc")
        if page_target == "page_2_plus" and workflow_depth != "paginated_batch":
            extra_levers.append("page")
        if use_sup:
            extra_levers.append("sup")

        if len(extra_levers) > lever_budget:
            # Rotate priority deterministically across slots so the batch as a whole covers every lever cleanly.
            rest = [lv for lv in extra_levers if lv != "depth"]
            rot = attempt_idx % len(rest)
            ordered = [lv for lv in extra_levers if lv == "depth"] + rest[rot:] + rest[:rot]
            keep = set(ordered[:lever_budget])
            if "disc" not in keep:
                disc_mode = "direct_named"
            if "page" not in keep:
                page_target = "page_1_or_any"
            if "sup" not in keep:
                use_sup = False

        action_verb: str | None = None
        if workflow_depth != "analytical_qa" and avail_kinds:
            action_verb = (
                balancer.pick_action_kind(avail_kinds, s_seed + 7)
                if balancer is not None
                else avail_kinds[attempt_idx % len(avail_kinds)]
            )

        # Rotate persona per task so persona presets are diverse across the world.
        dom_cat = (
            "ops_enterprise"
            if (persona is not None and persona.setting_kind == "work_ops")
            else "consumer_everyday"
        )
        task_persona = sample_persona(seed + attempt_idx * 41, world_ir.domain, domain_category=dom_cat)

        if stats is not None:
            stats["coherent_slots_attempted"] = stats.get("coherent_slots_attempted", 0) + 1
            stats[f"coherent_type_{target_type}_attempted"] = stats.get(f"coherent_type_{target_type}_attempted", 0) + 1

        spec, _ = generate_coherent_task(
            client,
            world_ir,
            target_type=target_type,
            slot_idx=attempt_idx,
            seed=seed,
            borrowed_distractors=borrowed_distractors,
            persona=task_persona,
            prior_prompts=prior_prompts,
            world_prefix=prefix,
            confirmation_variant=conf_variant,
            discovery_mode=disc_mode,
            workflow_depth=workflow_depth,
            action_verb=action_verb,
            page_target=page_target,
            use_supervisor_details=use_sup,
            decision_gate=decision_gate,
            record_choice=pick_candidate_group(candidate_groups, s_seed + 13),
        )
        if spec is not None:
            slots.record_pass(_SLOT_GROUP, slot_key)
            shapes.record_pass(slot_key, workflow_depth)
            disc_counts[disc_mode] += 1
            page_counts[page_target] += 1
            tasks.append(spec)
            prior_prompts.append(spec.prompt)
            if stats is not None:
                stats["coherent_slots_passed"] = stats.get("coherent_slots_passed", 0) + 1
                stats[f"coherent_type_{target_type}_passed"] = stats.get(f"coherent_type_{target_type}_passed", 0) + 1
    return tasks
