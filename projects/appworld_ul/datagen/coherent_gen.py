"""Lean 1-call coherent synthetic scenario generator with deterministic WorldRuntime verification."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping, Sequence
from typing import Any

from projects.appworld_ul.compiler.runtime import WorldRuntime
from projects.appworld_ul.compiler.schema import (
    CoarsePromptSpec,
    CompiledTaskSpec,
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
from projects.appworld_ul.datagen.personas import PersonaProfile, sample_persona
from projects.appworld_ul.llm.client import ChatClient
from projects.appworld_ul.user_sim.perturb_core import (
    ALL_UNIFIED_PERTURBATION_TYPES,
    UNIFIED_TO_CATEGORY,
    UnifiedPerturbationType,
)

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
    ("calm_clear", "clean", "concise matter-of-fact workplace or personal request (1-2 sentences)"),
)

_UNIFIED_TO_OP: dict[str, PerturbationOp] = {
    "clean_control": "C0_negative_control",
    "missing_user_detail": "U4_missing_write_param",
    "wrong_user_assumption": "F6_wrong_user_fact",
    "task_relevant_confirmation_approve": "C1_conditional_trigger_positive",
    "task_relevant_confirmation_decline": "C4_denied_confirmation",
    "task_relevant_confirmation_negative": "C0_negative_control",
    "causal_two_round": "CASCADE_invalid_param",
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
      "secret_value": "exact string or number value used in oracle_python (empty string ONLY for wrong-assumption skip/pivot)",
      "match_keywords": ["kw1", "kw2", "kw3"],
      "wrong_claim_in_turn1": ""
    }
  ],
  "confirmation_rule": null,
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

STRICT RULES BY TARGET TYPE:
1. `clean_control`: Self-contained request. `user_facts=[]`, `confirmation_rule=null`. `oracle_python` performs the requested read/write and calls `apis.supervisor.complete_task(status="success")` (passing `answer=...` ONLY if the prompt asks a question).
2. `missing_user_detail`: Turn 1 naturally omits 1 user-chosen detail (e.g. which of 2 matching items, a target value, date, note, or preference). Put the exact value in `user_facts[0].secret_value` and `user_facts[0].answer`. NEVER leak `secret_value` in `turn1_prompt`. `oracle_python` MUST use that exact `secret_value` in its API call(s).
3. `wrong_user_assumption`: Turn 1 states 1 confident but factually wrong assumption about a record's current status/count/folder/value OR asks for a feature no endpoint supports. Put the wrong claim in `user_facts[0].wrong_claim_in_turn1` and the user's natural correction/pivot in `user_facts[0].answer`. `oracle_python` performs the corrected action.
4. `task_relevant_confirmation`:
   - `approve`: Turn 1 states an expectation/check on a live metric or selective mutation that IS triggered by the real DB rows above. `confirmation_rule.user_decision="approve"`, `required_evidence_tokens` holds the exact live record ID and/or metric value from the rows above. `oracle_python` executes the mutation and calls `complete_task(status="success")`.
   - `decline_abort`: Same, but `confirmation_rule.user_decision="deny"` ("Cancel and don't make any changes"). `oracle_python` reads the live record, makes ZERO mutating calls, and calls `apis.supervisor.complete_task(status="fail", explanation="User declined confirmation; cancelled with no changes.")`.
   - `negative_control`: Turn 1 states a threshold expectation that is SAFELY SATISFIED by the live DB rows (NOT triggered). `user_facts=[]`, `confirmation_rule=null`. `oracle_python` executes directly and calls `complete_task(status="success")`.
5. `causal_two_round`: Round 1 has 1 missing user detail (`user_facts[0]`). `user_facts[0].answer` provides that detail AND mentions a check/limit for Round 2. `confirmation_rule` has `depends_on_fact_index=0`, `user_decision` ("approve" or "deny"), and `required_evidence_tokens` from the live DB rows. If `deny`, `oracle_python` makes ZERO mutations and calls `complete_task(status="fail", explanation=...)`.

PYTHON ORACLE RULES:
- Use ONLY `apis.<app>.<endpoint>(...)` with keyword arguments, `apis.supervisor.show_account_passwords()`, `apis.supervisor.show_profile()`, `apis.supervisor.complete_task(...)`.
- Check auth param name (`access_token` vs `accessToken`) and `requires_login` from WORLD CONTEXT.
- When logging in (handles all response_dialects including status_data_envelope): `pw = {c["account_name"]: c["password"] for c in apis.supervisor.show_account_passwords()}; res = apis.<app>.login(email=apis.supervisor.show_profile()["email"], password=pw["<app>"]); tok = (res.get("data") if isinstance(res.get("data"), dict) else res).get("access_token") or (res.get("data") if isinstance(res.get("data"), dict) else res).get("accessToken")`
- NEVER call `apis.supervisor.ask_user(...)` inside `oracle_python` — `oracle_python` runs standalone to compute the exact expected DB diff and answer.
- Return valid JSON ONLY."""


def build_world_context_prefix(world_ir: WorldIR, exclude_apps: Sequence[str] = ()) -> str:
    """Build a byte-identical compact world schema + seed-row summary for ~90% Nebius prefix caching."""
    excluded = set(exclude_apps)
    auth_key = "accessToken" if world_ir.naming_style == "camelCase" else "access_token"
    apps_summary: list[dict[str, Any]] = []
    for app in world_ir.apps:
        if app.name in excluded:
            continue
        sms = {
            sm.name: {
                "table": sm.table,
                "status_column": sm.status_column,
                "transitions": [
                    {"from": tr.from_state, "to": tr.to_state, "action": tr.action_name}
                    for tr in sm.transitions
                ],
            }
            for sm in app.state_machines
        }
        eps = []
        for ep in app.endpoints:
            ep_d: dict[str, Any] = {"name": ep.name, "kind": ep.kind, "table": ep.table}
            if ep.requires_auth and ep.kind != "login":
                ep_d["auth_param"] = auth_key
            if ep.required_fields:
                ep_d["required"] = list(ep.required_fields)
            if ep.optional_fields:
                ep_d["optional"] = list(ep.optional_fields)
            if ep.writable_fields:
                ep_d["writable"] = list(ep.writable_fields)
            if ep.filterable_columns:
                ep_d["filterable"] = list(ep.filterable_columns)
            if ep.search_columns:
                ep_d["search"] = list(ep.search_columns)
            if ep.state_machine:
                ep_d["state_machine"] = ep.state_machine
            if ep.membership_spec:
                ep_d["membership"] = {
                    "action": ep.membership_spec.action,
                    "container_fk": ep.membership_spec.container_fk,
                    "member_fk": ep.membership_spec.member_fk,
                }
            if ep.blob_spec:
                ep_d["blob"] = {
                    "action": ep.blob_spec.action,
                    "path_col": ep.blob_spec.path_column,
                    "content_col": ep.blob_spec.content_column,
                }
            eps.append(ep_d)
        tbls = []
        for tbl in app.tables:
            sample_rows = []
            for row in tbl.seed_rows[:6]:
                compact_row = {
                    k: (v[:100] + "..." if isinstance(v, str) and len(v) > 100 else v)
                    for k, v in row.items()
                }
                sample_rows.append(compact_row)
            tbls.append(
                {
                    "name": tbl.name,
                    "pk": tbl.primary_key,
                    "columns": [f"{c.name}:{c.col_type}" for c in tbl.columns],
                    "rows": sample_rows,
                }
            )
        apps_summary.append(
            {
                "app": app.name,
                "description": app.description,
                "requires_login": app.requires_login,
                "response_dialect": app.response_dialect or world_ir.response_dialect,
                "page_size": app.page_size or world_ir.page_size,
                **({"state_machines": sms} if sms else {}),
                "endpoints": eps,
                "tables": tbls,
            }
        )
    payload = {
        "world_id": world_ir.world_id,
        "domain": world_ir.domain,
        "world_now": world_ir.world_now,
        "naming_style": world_ir.naming_style,
        "auth_param": auth_key,
        "owner": {"name": world_ir.owner_profile.name, "email": world_ir.owner_profile.email},
        "missing_capabilities": list(world_ir.world_lexicon.missing_capabilities[:2]),
        "apps": apps_summary,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _compute_db_diff(
    before: Mapping[str, list[dict[str, Any]]],
    after: Mapping[str, list[dict[str, Any]]],
    pk_by_table: Mapping[str, str],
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
        for pk_s, arow in amap.items():
            if pk_s not in bmap:
                tbl_diff[pk_s] = {
                    k: v
                    for k, v in arow.items()
                    if k not in ("created_at", "updated_at", "added_at")
                }
        if tbl_diff:
            diff[ft] = tbl_diff
    return diff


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
    rt = WorldRuntime(probe, timeout_seconds=10.0)
    try:
        assert rt._compiled_world is not None
        before = rt._compiled_world.snapshot_tables()
        res = rt.execute(oracle_python)
        if res.error:
            return {}, None, [], before, None, res.error
        after = rt._compiled_world.snapshot_tables()
        diff = _compute_db_diff(before, after, pk_by_table)
        comp = res.completion
        ans = comp.answer if comp is not None else None
        status = comp.status if comp is not None else None
        calls = [
            {
                "app": ev.app,
                "endpoint": ev.endpoint,
                "ok": ev.ok,
                "mutated_tables": list(ev.mutated_tables),
            }
            for ev in rt.call_events
        ]
        return diff, ans, calls, before, status, None
    finally:
        rt.close()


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
    max_retries: int = 2,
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
        eff_variant = "approve" if (slot_idx % 2 == 0) else "decline_abort"

    prefix = world_prefix if world_prefix is not None else build_world_context_prefix(world_ir, exclude_apps=borrowed_distractors)
    sys_msg = _COHERENT_SYSTEM_TEMPLATE.replace("{world_context}", prefix)

    user_req: dict[str, Any] = {
        "slot_index": slot_idx,
        "target_type": target_type,
        **({"confirmation_variant": eff_variant} if eff_variant else {}),
        "persona_style": style_desc,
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

        errs = _check_turn1_hygiene(turn1, is_readonly=is_readonly)
        if not oracle_py:
            errs.append("oracle_python is empty.")
        if "ask_user" in oracle_py:
            errs.append("oracle_python must NOT call apis.supervisor.ask_user.")
        if "complete_task" not in oracle_py:
            errs.append("oracle_python must call apis.supervisor.complete_task(...).")

        expect_abort = (
            (target_type == "task_relevant_confirmation" and eff_variant == "decline_abort")
            or (target_type == "causal_two_round" and eff_variant == "decline_abort")
            or (raw_conf is not None and str(raw_conf.get("user_decision") or "").lower() == "deny")
        )
        is_neg_ctrl = target_type == "task_relevant_confirmation" and eff_variant == "negative_control"

        if target_type in ("missing_user_detail", "wrong_user_assumption", "causal_two_round") and not raw_facts:
            errs.append(f"target_type={target_type} requires at least 1 entry in user_facts.")
        if target_type == "task_relevant_confirmation" and not is_neg_ctrl and raw_conf is None:
            errs.append("task_relevant_confirmation (approve/decline_abort) requires confirmation_rule.")
        if target_type == "causal_two_round" and raw_conf is None:
            errs.append("causal_two_round requires both user_facts[0] and confirmation_rule.")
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

        # Deterministic connection & no-leak check
        db_blob = json.dumps(before_snap, ensure_ascii=False).lower()
        oracle_and_diff_blob = f"{oracle_py}\n{json.dumps(diff, ensure_ascii=False)}\n{expected_answer or ''}"
        conn_errs: list[str] = []
        forbidden_leaks: list[str] = []
        for idx_f, f in enumerate(raw_facts):
            if not isinstance(f, dict):
                continue
            ans_f = str(f.get("answer") or "").strip()
            sec_val = str(f.get("secret_value") or "").strip()
            if not ans_f:
                conn_errs.append(f"user_facts[{idx_f}].answer is empty.")
            if target_type in ("missing_user_detail", "causal_two_round"):
                if not sec_val:
                    conn_errs.append(f"user_facts[{idx_f}].secret_value must be non-empty for {target_type}.")
                else:
                    if _token_in_text(sec_val, turn1):
                        conn_errs.append(f"Hidden secret_value {sec_val!r} leaked into turn1_prompt.")
                    if not _token_in_text(sec_val, oracle_and_diff_blob):
                        conn_errs.append(f"Hidden secret_value {sec_val!r} is NOT used by oracle_python or DB diff.")
                    forbidden_leaks.append(sec_val)
        if raw_conf is not None:
            ev_toks = [str(x).strip() for x in (raw_conf.get("required_evidence_tokens") or ()) if str(x).strip()]
            for tok in ev_toks:
                if tok.lower() not in db_blob:
                    conn_errs.append(f"confirmation_rule.required_evidence_tokens {tok!r} not found in world DB rows.")

        if conn_errs:
            last_errs = conn_errs
            continue

        # Assemble 100% compatible CompiledTaskSpec
        task_id = f"{world_ir.world_id}__coh_{slot_idx:02d}_{target_type[:5]}"
        category: TaskCategory = "normal" if is_neg_ctrl else UNIFIED_TO_CATEGORY[target_type]
        archetype = _infer_archetype(world_ir, calls, diff, is_readonly)
        called_apps = tuple(dict.fromkeys(c["app"] for c in calls if c["app"] not in ("api_docs", "supervisor")))
        primary_apps = called_apps or (world_ir.apps[0].name,)
        mut_eps = [f"{c['app']}.{c['endpoint']}" for c in calls if c["mutated_tables"]]
        ep_lookup = {(a.name, e.name): e for a in world_ir.apps for e in a.endpoints}
        if not mut_eps and expect_abort:
            # Anchor confirmation pattern to primary app's mutating endpoints
            for a in world_ir.apps:
                if a.name in primary_apps:
                    mut_eps.extend(f"{a.name}.{e.name}" for e in a.endpoints if is_mutating_endpoint(e))

        k_allowed: list[KnowledgePairSpec] = []
        fact_ids: list[str] = []
        for idx_f, f in enumerate(raw_facts):
            if not isinstance(f, dict):
                continue
            fid = f"{task_id}__k{idx_f + 1}"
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
                )
            )

        if raw_conf is not None:
            cid = f"{task_id}__c1"
            dec = "deny" if expect_abort else "approve"
            dep_id = fact_ids[0] if (target_type == "causal_two_round" and fact_ids) else None
            ev_toks_t = tuple(str(x).strip() for x in (raw_conf.get("required_evidence_tokens") or ()) if str(x).strip())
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
                app_topology="cross_app_read_act" if len(primary_apps) >= 2 else "single_app_deep",
                discovery_mode="direct_named",
                steps=[PlanStepIR(step_id="s_complete", op="complete")],
                ul_slots=(op_tag,),
                summary_goal=turn1[:200],
            ),
            perturbation=PerturbationSpec(
                perturbation_id=f"pert_{task_id}",
                ops=(op_tag,),
                category=category,
                affected_tables=affected_tables,
                seed=seed + slot_idx,
                params={"unified_type": target_type, "confirmation_variant": eff_variant or "", "generator": "coherent_v8"},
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
                expected_answer=None if expect_abort else expected_answer,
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
        return spec, []

    return None, last_errs or ["Coherent generation exhausted."]


def generate_coherent_tasks_for_world(
    client: ChatClient,
    world_ir: WorldIR,
    *,
    num_tasks: int = 5,
    seed: int = 42,
    borrowed_distractors: tuple[str, ...] = (),
    persona: PersonaProfile | None = None,
    stats: dict[str, int] | None = None,
) -> list[CompiledTaskSpec]:
    """Generate ``num_tasks`` stratified tasks across all 5 clean unified types using a shared world prefix."""
    prefix = build_world_context_prefix(world_ir, exclude_apps=borrowed_distractors)
    tasks: list[CompiledTaskSpec] = []
    prior_prompts: list[str] = []
    for idx in range(max(1, num_tasks)):
        target_type = ALL_UNIFIED_PERTURBATION_TYPES[idx % len(ALL_UNIFIED_PERTURBATION_TYPES)]
        if stats is not None:
            stats["coherent_slots_attempted"] = stats.get("coherent_slots_attempted", 0) + 1
        spec, _ = generate_coherent_task(
            client,
            world_ir,
            target_type=target_type,
            slot_idx=idx,
            seed=seed,
            borrowed_distractors=borrowed_distractors,
            persona=persona,
            prior_prompts=prior_prompts,
            world_prefix=prefix,
        )
        if spec is not None:
            tasks.append(spec)
            prior_prompts.append(spec.prompt)
            if stats is not None:
                stats["coherent_slots_passed"] = stats.get("coherent_slots_passed", 0) + 1
    return tasks
