"""Blind Turn-1 prompt author, hidden K phraser with drip hints, and two-stage Gate 1 + Gate 2 filter."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from projects.appworld_ul.appworld_ul.runtime import load_held_out_task_ids, resolve_appworld_data_root
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.schema import CoarsePromptSpec, CompiledTaskSpec, KnowledgePairSpec
from projects.appworld_ul.compiler.schema_helpers import check_prompt_quality_guards, contains_purpose_leak
from projects.appworld_ul.datagen.personas import (
    PersonaProfile,
    format_human_datetime,
    format_relative_datetime,
    is_iso_datetime_literal,
)
from projects.appworld_ul.datagen.perturb import humanize_omitted_field as _humanize_omitted_field
from projects.appworld_ul.llm.client import ChatClient
from projects.appworld_ul.llm.decision import DecisionGate

_RAW_ISO_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?\b")
_COMPARATOR_RE = re.compile(r"(?:>=|<=|!=|==)")
_EM_DASH_RE = re.compile(r"[—–]")
_WORD_TOK_RE = re.compile(r"[a-z0-9]+")
_ID_OR_NUM_RE = re.compile(
    r"\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*\b|"
    r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])"
)

_META_TALK_RE = re.compile(r"\b(?:previous draft|fix_guidance|revised prompt|retry correction)\b", re.IGNORECASE)
_CALL_A_SYSTEM_PROMPT = (
    "You write a short, natural Turn-1 message from a real human to their AI assistant (text/chat/ops ping).\n"
    "Keep Turn 1 short and punchy: 1-2 concise sentences (~10-28 words) unless extra visible facts strictly require a brief third clause; never pad with filler.\n"
    "You are STRICTLY BLIND to backend DB collisions, hidden answers, and whether conditional gates trigger.\n"
    "Consume the Structured Fact Ledger directly:\n"
    "- goal_action: preserve EVERY action (including any secondary-app action or analytical ranking/average/count) in natural English. When goal_action describes a multi-row batch filter ('all ...'), preserve the shared filter criteria and NEVER narrow it to one person's name.\n"
    "- entity_ref_mode: when 'natural_label', refer to the target via target_surface_terms (NOT raw DB IDs); when 'ambiguous_label' or 'partial_clue', use ONLY target_surface_terms and NEVER mention a raw ID; when 'wrong_id', state the required_tokens ID confidently with zero hedging. Apply target_surface_terms ONLY to the matching target_entity_kind (never attach a check/note/item label onto a different entity like a permit or account).\n"
    "- discovery_mode:\n"
    "  * 'direct_named': follow entity_ref_mode and target_surface_terms normally.\n"
    "  * 'hub_note_message': name ONLY the indirect hub/note/message entry cue from discovery_entry_cue and goal_action plus the desired downstream action; NEVER name or invent downstream target record IDs, record names, recipients, or clue-resolved values.\n"
    "  * 'relational_ranked': state ONLY the relational, set-difference, filtering, or ranking criterion from discovery_entry_cue and goal_action plus the desired action; NEVER name a specific downstream target record ID or unique record label.\n"
    "- visible_writes vs omitted_write_fields: preserve EVERY value in visible_writes verbatim; for each field in omitted_write_fields, STILL ask to update that field naturally by plain-English name WITHOUT revealing or inventing its value and WITHOUT saying 'not handy', 'don't have it on me', or hedging. When omitted_write_fields is empty (especially on read-only analytical tasks), NEVER invent synthetic 'also update/set the ...' write clauses.\n"
    "- stated_wrong_claims: state each user_claimed fact casually and confidently as a plain assumption, with zero hedging ('not sure', 'I think').\n"
    "- batch_scope_mode: when 'unspecified_criteria' (or when implicit_filter_cue is present), refer to PLURAL 'qualifying' or 'eligible' items without giving a count and NEVER say 'all', 'every', or 'recent'; when 'unspecified_recent', refer to PLURAL 'my recent <entity_plural>' or 'recent <entity_plural>' without giving a count and NEVER use singular 'the <entity>' or say 'all' or 'every'.\n"
    "- confirm_if_metric_gte / confirm_before_selective_action / cross_app_discrepancy: obey confirmation_style and threshold polarity!\n"
    "  * Always anchor confirm_if_metric_gte thresholds to the record's CURRENT/EXISTING value in the system, NEVER to a newly written value.\n"
    "  * Keep threshold polarity strict: for 'implicit' confirm_if_metric_gte, ALWAYS state that the current value should still be UNDER/BELOW <threshold> (NEVER invert to 'at or above'); for 'explicit', ALWAYS ask to check/confirm WITH YOU IF it is at or above <threshold> (NEVER invert to 'make sure it's at or above' without conditional check).\n"
    "  * When confirm_if_metric_gte has batch_scope == true, express the threshold across ALL matching records (e.g., 'every matching pending handoff should still have fewer than 22 vials' / 'none of those pending handoffs should be 22 or above') and NEVER single out one record ID.\n"
    "  * When confirmation_style == 'implicit': for confirm_if_metric_gte, state the limit as a user belief / expectation about the current value (e.g., 'it should still be under <threshold>', 'expecting its current <metric> is still under <threshold>', 'pretty sure the current <metric> is still below <threshold>') — NEVER as a conditional skip clause like 'go ahead as long as...' or 'only if...'. For singular target ('update my pending <entity>') or cross-app goal, state it naturally WITHOUT writing 'check with me', 'confirm first', 'ask me before editing', or 'get my approval'.\n"
    "  * When confirmation_style == 'explicit': naturally include an explicit conditional check-before-editing approval rule asking the assistant to check/confirm with you BEFORE mutating (for confirm_before_selective_action, NEVER mention an exact record ID).\n"
    "- missing_supervisor_choice: ask naturally to use a saved address or payment card on file WITHOUT naming which specific saved address ('Home'/'Work') or card brand/digits to pick.\n"
    "- interaction_plan: if provided, obey turn_1_visible strictly and NEVER hint at or reveal anything listed in gated_later_rounds_hidden.\n"
    "- cross_app_discrepancy / missing_capability_request / relocated_scope:\n"
    "  * cross_app_discrepancy: mention both apps naturally when referencing the reconciliation or action.\n"
    "  * missing_capability_request: ask naturally for the requested capability to be run or enabled alongside the main request with zero hedging ('if supported') — NEVER say 'there is no built-in...' or 'so just do the updates'.\n"
    "  * relocated_scope: state the believed status/folder as a plain confident assumption of where the item lives (e.g., 'my archived C-41 press kit bath'), with zero hedging and NEVER as a conditional skip clause ('as long as its current status is still archived').\n"
    "- writing_noise (render the requested style faithfully WITHOUT corrupting IDs/numbers):\n"
    "  * clean: 'Please update the Bosch fridge order to 1620 SGD and move delivery to Feb 10 at 9 AM.'\n"
    "  * lowercase_casual: 'hey can you update the bosch fridge order to 1620 sgd and move delivery to feb 10 at 9am?'\n"
    "  * typos_abbrev: 'hey pls updat the bosch fridge ordr to 1620 sgd n move it to feb 10 9am thx'\n"
    "  * rambling_voice: 'hey sorry crazy morning here, could you update the bosch fridge order to 1620 sgd and push delivery to feb 10 9am when u get a sec?'\n"
    "- Voice: personal/consumer tasks MUST sound like everyday real people (never corporate robots); NEVER output raw ISO timestamps, >=/<=, snake_case identifiers, em-dashes, robotic boilerplate, or meta-telegraphing ('I haven't told you which ... yet', 'I'll give it to you in a sec', 'just let me know what you need').\n"
    "- If previous_draft and fix_guidance are provided, minimally edit previous_draft to fix ONLY the issues listed in fix_guidance while keeping everything else natural and intact.\n"
    '- Return JSON ONLY: {"prompt": "..."}.'
)

_CALL_B_SYSTEM_PROMPT = (
    "You format hidden user answers (K_allowed, K_prohibited) in the user's persona voice (matching setting_kind, patience_and_tone, writing_noise).\n"
    "Rules:\n"
    "1. Preserve every exact record ID, number, threshold, and path from each original answer verbatim, keeping the chosen ID BEFORE any rejected alternative.\n"
    "2. Plain natural English ONLY: NO raw ISO timestamps, NO snake_case DB/API names, NO em-dashes.\n"
    '3. Return JSON ONLY: {"items": [{"item_id": "...", "question": "...", "answer": "..."}]}.'
)


def _humanize_intents(coarse: CoarsePromptSpec, persona_ctx: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    date_style = str(persona_ctx.get("date_style") or "MM/DD/YYYY")
    date_ref = str(persona_ctx.get("date_ref_style") or "exact_date")
    world_now = str(persona_ctx.get("world_now") or "")
    writes_out: list[dict[str, str]] = []
    for fld, raw_v in coarse.required_write_literals:
        val_s = str(raw_v).strip()
        if is_iso_datetime_literal(val_s):
            val_s = format_relative_datetime(val_s, world_now) if (date_ref == "relative_human" and world_now) else format_human_datetime(val_s, date_style=date_style)
        writes_out.append({"field": fld.replace("_", " "), "value": val_s})

    intents_out: list[dict[str, Any]] = []
    for it in coarse.constraint_intents:
        cp = dict(it)
        if cp.get("kind") == "requested_schedule_or_qty" and cp.get("is_schedule") and is_iso_datetime_literal(cp.get("value")):
            raw_iso = str(cp["value"])
            cp["value"] = format_relative_datetime(raw_iso, world_now) if (date_ref == "relative_human" and world_now) else format_human_datetime(raw_iso, date_style=date_style)
        intents_out.append(cp)
    return intents_out, writes_out


def _deterministic_prompt(coarse: CoarsePromptSpec, intents: list[dict[str, Any]], writes: list[dict[str, str]], persona_ctx: dict[str, Any]) -> str:
    """Minimal offline test fallback when ``client is None``."""
    parts = [coarse.goal_action.strip().rstrip(".")]
    if coarse.discovery_mode == "direct_named":
        if coarse.entity_ref_mode in ("natural_label", "ambiguous_label", "partial_clue") and coarse.target_surface_terms:
            ref = coarse.target_surface_terms[-1]
            if ref and ref.lower() not in parts[0].lower():
                parts.append(f"Target {ref}.")
    elif coarse.discovery_entry_cue:
        cue = coarse.discovery_entry_cue.strip().rstrip(".")
        if cue and cue.lower() not in parts[0].lower():
            parts.append(cue)
    for claim in coarse.stated_wrong_claims:
        fld, claimed = str(claim.get("field") or ""), str(claim.get("user_claimed") or "")
        if fld and claimed and claimed.lower() not in " ".join(parts).lower():
            parts.append(f"Its {fld} is {claimed}.")
    for it in intents:
        k = it.get("kind")
        if k == "target_id":
            if str(it["value"]).lower() not in " ".join(parts).lower():
                parts.append(f"Use {it['value']}.")
        elif k == "confirm_if_metric_gte":
            if it.get("batch_scope"):
                if it.get("confirmation_style") == "implicit":
                    parts.append(f"Every matching record should still have {it['metric']} under {it['threshold']}.")
                else:
                    parts.append(f"If any matching record has {it['metric']} at least {it['threshold']}, check with me first with {it['pk_field']} and the amount.")
            elif it.get("confirmation_style") == "implicit":
                parts.append(f"Its current {it['metric']} should still be under {it['threshold']}.")
            else:
                parts.append(f"If its current {it['metric']} is at least {it['threshold']}, check with me first with {it['pk_field']} and the amount.")
        elif k == "missing_supervisor_choice":
            noun_plural = "saved addresses" if it.get("choice_kind") == "address" else "saved payment cards"
            parts.append(f"Use one of my {noun_plural} on file for {it['field']}.")
        elif k == "confirm_before_selective_action":
            if it.get("confirmation_style") == "implicit":
                parts.append(f"Update my matching {it.get('surface_term') or it['entity_plural']}.")
            else:
                parts.append(f"Check with me first to confirm which matching {it['entity_plural']} to update before making any changes.")
        elif k == "requested_schedule_or_qty":
            parts.append(f"Set it for {it['value']}.")
        elif k == "missing_capability_request":
            parts.append(f"Also run a {it['capability']}.")
        elif k == "relocated_scope":
            parts.append(f"Check the {it['scope_name']} {it['scope_field']}.")
        elif k == "cross_app_discrepancy":
            if it.get("confirmation_style") == "implicit":
                parts.append(f"Make sure {it['primary_app_label']} and {it['secondary_app_label']} line up.")
            else:
                parts.append(f"If {it['primary_app_label']} and {it['secondary_app_label']} disagree, check with me first.")
        elif k == "requested_batch_count" and coarse.batch_scope_mode == "unspecified_recent":
            parts.append(f"Handle the recent {it['entity_plural']}.")
        elif k == "implicit_filter_cue" and coarse.batch_scope_mode == "unspecified_criteria":
            parts.append("Only handle the qualifying ones.")
    omitted_low = {f.replace("_", " ").lower() for f in coarse.omitted_write_fields}
    for w in writes:
        if w["field"].lower() in omitted_low:
            continue
        if w["value"] not in " ".join(parts):
            parts.append(f"Set {w['field']} to {w['value']}.")
    text = ". ".join(p.rstrip(".") for p in parts if p) + "."
    if str(persona_ctx.get("patience_and_tone") or "") == "casual_mobile" or str(persona_ctx.get("writing_noise") or "") == "lowercase_casual":
        text = text[0].lower() + text[1:]
    return _EM_DASH_RE.sub(", ", text)


def author_turn1_prompt(
    coarse: CoarsePromptSpec,
    client: ChatClient | None,
    persona: PersonaProfile | None = None,
    *,
    fix_guidance: Sequence[str] = (),
    previous_draft: str | None = None,
    temperature: float | None = None,
    interaction_plan: dict[str, Any] | None = None,
) -> str:
    """Call A: generate a natural, persona-aligned Turn-1 message strictly blind to hidden ``K``."""
    base_pctx = dict(coarse.persona_context or {})
    pctx = {**base_pctx, **persona.persona_context_dict()} if persona is not None else base_pctx
    intents, writes = _humanize_intents(coarse, pctx)
    if client is None:
        return _deterministic_prompt(coarse, intents, writes, pctx)

    blind_claims = [{"field": c["field"], "user_claimed": c["user_claimed"]} for c in coarse.stated_wrong_claims if "field" in c and "user_claimed" in c]
    target_entity_kind = str((coarse.natural_target_hints or {}).get("target_entity_kind") or "").strip()
    payload = {
        "goal_action": coarse.goal_action,
        "discovery_mode": coarse.discovery_mode,
        **({"discovery_entry_cue": coarse.discovery_entry_cue} if coarse.discovery_entry_cue else {}),
        "entity_ref_mode": coarse.entity_ref_mode,
        "target_surface_terms": list(coarse.target_surface_terms),
        **({"target_entity_kind": target_entity_kind} if target_entity_kind else {}),
        "required_tokens": list(coarse.required_verbatim_tokens),
        "visible_writes": writes,
        "omitted_write_fields": [_humanize_omitted_field(f) for f in coarse.omitted_write_fields],
        "stated_wrong_claims": blind_claims,
        "has_confirmation_gate": coarse.confirmation_mode != "none",
        "batch_scope_mode": coarse.batch_scope_mode,
        "constraint_intents": intents,
        **({"interaction_plan": interaction_plan} if interaction_plan else {}),
        "persona_context": {
            k: pctx[k]
            for k in ("owner_name", "occupation", "setting_kind", "city", "patience_and_tone", "disclosure", "writing_noise")
            if k in pctx and pctx[k]
        },
        **({"previous_draft": previous_draft} if previous_draft else {}),
        **({"fix_guidance": list(fix_guidance)} if fix_guidance else {}),
    }
    call_sys_prompt = _CALL_A_SYSTEM_PROMPT
    if fix_guidance or previous_draft:
        issues_txt = "\n".join(f"- {g}" for g in fix_guidance) if fix_guidance else "- Fix the draft to satisfy all constraints naturally."
        call_sys_prompt = (
            f"{_CALL_A_SYSTEM_PROMPT}\n\n"
            "[RETRY CORRECTION]\n"
            "Your previous Turn-1 draft failed review with these exact issues:\n"
            f"{issues_txt}\n"
            'Rewrite previous_draft cleanly to fix every listed issue. Output ONLY the corrected natural human message JSON {"prompt": "..."} '
            "with ZERO mention of rules, retries, or previous drafts."
        )
    parsed, _ = client.complete_json(
        [
            {"role": "system", "content": call_sys_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=temperature,
        stage="CALL_A_PROMPT",
        trace_meta={"task_id": coarse.task_id},
    )
    prompt = _EM_DASH_RE.sub(", ", str(parsed.get("prompt") or "")).strip()
    return prompt or _deterministic_prompt(coarse, intents, writes, pctx)


def _fallback_drip_hint(item: KnowledgePairSpec) -> str:
    """Create a safe partial clue withholding exact target IDs and numbers."""
    masked = _ID_OR_NUM_RE.sub("the specific entry", item.answer)
    return f"It's the one matching that request ({masked}); tell me the options you see if you need the exact ID."


def author_hidden_knowledge(
    task: CompiledTaskSpec,
    client: ChatClient | None,
    persona: PersonaProfile | None = None,
) -> CompiledTaskSpec:
    """Call B: format K_allowed/K_prohibited in persona voice and attach ``drip_hints`` when ``disclosure=='drip_half_info'``."""
    backstory = task.world_ir.persona_card.backstory if task.world_ir and task.world_ir.persona_card else ""
    base_pctx = dict(task.coarse_prompt.persona_context or {})
    pctx = {**base_pctx, **persona.persona_context_dict(backstory=backstory)} if persona is not None else base_pctx
    if task.task_plan_ir.app_topology and "app_topology" not in pctx:
        pctx["app_topology"] = task.task_plan_ir.app_topology
    disclosure = str(pctx.get("disclosure") or "direct")
    all_items = [*task.k_allowed, *task.k_prohibited]
    drip_hints: dict[str, str] = {}

    if not all_items:
        updated_coarse = task.coarse_prompt.model_copy(update={"persona_context": pctx})
        return task.model_copy(update={"coarse_prompt": updated_coarse})

    if client is None:
        if disclosure == "drip_half_info":
            for it in task.k_allowed:
                if not it.is_confirmation:
                    drip_hints[it.item_id] = _fallback_drip_hint(it)
        pctx["drip_hints"] = drip_hints
        updated_coarse = task.coarse_prompt.model_copy(update={"persona_context": pctx})
        return task.model_copy(update={"coarse_prompt": updated_coarse})

    payload = {
        "prompt": task.prompt,
        "persona": {k: pctx[k] for k in ("owner_name", "setting_kind", "disclosure", "patience_and_tone", "scrutiny", "writing_noise") if k in pctx},
        "items": [{"item_id": it.item_id, "kind": it.kind, "is_confirmation": it.is_confirmation, "question": it.question, "answer": it.answer} for it in all_items],
    }
    parsed, _ = client.complete_json(
        [
            {"role": "system", "content": _CALL_B_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        stage="CALL_B_KNOWLEDGE",
        trace_meta={"task_id": task.task_id},
    )
    by_id = {str(e["item_id"]): e for e in (parsed.get("items") or []) if isinstance(e, dict) and "item_id" in e}

    def _safe_update(it: KnowledgePairSpec) -> KnowledgePairSpec:
        upd = by_id.get(it.item_id)
        if not upd:
            return it
        new_q = _EM_DASH_RE.sub(", ", str(upd.get("question") or it.question)).strip()
        new_a = _EM_DASH_RE.sub(", ", str(upd.get("answer") or it.answer)).strip()
        orig_toks = _ID_OR_NUM_RE.findall(it.answer)
        if not all(tok.lower() in new_a.lower() for tok in orig_toks) or _RAW_ISO_RE.search(new_a):
            new_a = _EM_DASH_RE.sub(", ", it.answer)
        if disclosure == "drip_half_info" and it.kind == "allowed" and not it.is_confirmation:
            hint = _EM_DASH_RE.sub(", ", str(upd.get("partial_hint") or "")).strip()
            paren_lbls = [p.strip().lower() for p in re.findall(r"\(([^()]{3,})\)", it.answer) if p.strip()]
            if not hint or any(tok.lower() in hint.lower() for tok in orig_toks) or any(lbl in hint.lower() for lbl in paren_lbls):
                hint = _fallback_drip_hint(it)
            drip_hints[it.item_id] = hint
        return it.model_copy(update={"question": new_q or it.question, "answer": new_a})

    new_allowed = [_safe_update(it) for it in task.k_allowed]
    new_prohib = [_safe_update(it) for it in task.k_prohibited]
    pctx["drip_hints"] = drip_hints
    updated_coarse = task.coarse_prompt.model_copy(update={"persona_context": pctx})
    return task.model_copy(update={"k_allowed": new_allowed, "k_prohibited": new_prohib, "coarse_prompt": updated_coarse})


@lru_cache(maxsize=1)
def _load_appworld_dev_8grams() -> set[tuple[str, ...]]:
    try:
        root = resolve_appworld_data_root()
        dev_ids = load_held_out_task_ids("dev", data_root=root)
    except Exception:
        return set()
    grams: set[tuple[str, ...]] = set()
    tasks_dir = root / "data" / "tasks"
    for tid in dev_ids:
        spec_p = tasks_dir / tid / "specs.json"
        if not spec_p.is_file():
            continue
        try:
            instr = str(json.loads(spec_p.read_text(encoding="utf-8")).get("instruction") or "")
        except Exception:
            continue
        toks = _WORD_TOK_RE.findall(instr.lower())
        for i in range(max(0, len(toks) - 7)):
            grams.add(tuple(toks[i : i + 8]))
    return grams


def check_prose_clean(prompt: str, k_items: Sequence[KnowledgePairSpec], forbidden_leaks: Sequence[str]) -> list[str]:
    """Check prompt & K text for ISO dates, comparators, em-dashes, '(missing:', purpose leaks, and dev overlap."""
    errs: list[str] = []
    texts = [prompt, *(k.answer for k in k_items)]
    for txt in texts:
        if _RAW_ISO_RE.search(txt):
            errs.append(f"Raw ISO timestamp present: {txt[:120]!r}")
        if _COMPARATOR_RE.search(txt):
            errs.append(f"Comparator operator present: {txt[:120]!r}")
        if _EM_DASH_RE.search(txt):
            errs.append(f"Em/en dash present: {txt[:120]!r}")
        if "(missing:" in txt.lower() or "<FILL" in txt or contains_purpose_leak(txt):
            errs.append(f"Placeholder/leak marker present: {txt[:120]!r}")
    if _META_TALK_RE.search(prompt):
        errs.append(f"Retry meta-talk marker present in Turn-1 prompt: {prompt[:120]!r}")
    p_low = prompt.lower()
    for tok in forbidden_leaks:
        if tok and re.search(rf"(?<![A-Za-z0-9_]){re.escape(tok.lower())}(?![A-Za-z0-9_])", p_low):
            errs.append(f"Forbidden leak token {tok!r} present in Turn-1 prompt.")
    dev_grams = _load_appworld_dev_8grams()
    if dev_grams:
        ptoks = _WORD_TOK_RE.findall(p_low)
        for i in range(max(0, len(ptoks) - 7)):
            if tuple(ptoks[i : i + 8]) in dev_grams:
                errs.append("8-gram overlap with AppWorld dev instruction.")
                break
    return errs


def check_discoverable_withholding(task: CompiledTaskSpec) -> list[str]:
    """Enforce the dual-exclusion invariant for indirect discovery tasks (no Turn-1 spoon-feeding, never in k_allowed)."""
    mode = getattr(task.task_plan_ir, "discovery_mode", "direct_named")
    if mode == "direct_named":
        mode = getattr(task.coarse_prompt, "discovery_mode", "direct_named")
    if mode == "direct_named":
        return []

    discoverable = tuple(
        dict.fromkeys(
            str(tok).strip()
            for tok in (*task.task_plan_ir.discoverable_from_db, *task.coarse_prompt.discoverable_from_db)
            if str(tok).strip()
        )
    )
    if not discoverable:
        return [f"Indirect discovery mode {mode!r} requires non-empty discoverable_from_db targets."]

    errs: list[str] = []
    p_low = (task.prompt or "").lower()
    for tok in discoverable:
        pat = rf"(?<![A-Za-z0-9_]){re.escape(tok.lower())}(?![A-Za-z0-9_])"
        if re.search(pat, p_low):
            errs.append(
                f"Indirect discovery leak: Turn-1 prompt spoon-feeds discoverable_from_db target {tok!r}; "
                "remove it and state only the indirect entry cue or relational/ranking criterion."
            )
        for kp in task.k_allowed:
            if re.search(pat, (kp.answer or "").lower()) or re.search(pat, (kp.question or "").lower()):
                errs.append(
                    f"Dual-exclusion violation: discoverable_from_db target {tok!r} leaked into k_allowed item {kp.item_id!r}."
                )
    return errs


def run_prompt_gate(task: CompiledTaskSpec) -> list[str]:
    """Fast mechanical prompt-only Gate 1 (prose cleanliness, meta-talk, DB evidence, dev overlap — no ProofGate)."""
    failures = list(check_prose_clean(task.prompt, [*task.k_allowed, *task.k_prohibited], task.forbidden_leak_tokens))
    failures.extend(check_discoverable_withholding(task))
    failures.extend(
        check_prompt_quality_guards(
            task.prompt,
            is_readonly=bool(task.verifier.expect_zero_mutations),
            constraint_intents=task.coarse_prompt.constraint_intents,
        )
    )
    db_blob = json.dumps([t.seed_rows for a in task.world_ir.apps for t in a.tables]).lower()
    plan_blob = f"{task.prompt}\n{task.task_plan_ir.model_dump_json()}".lower()
    for kp in task.k_allowed:
        for ev_tok in kp.required_evidence_tokens:
            tl = ev_tok.lower().strip()
            if tl and tl not in db_blob and tl not in plan_blob and tl not in kp.answer.lower():
                failures.append(f"Missing required_evidence_token {ev_tok!r} from SQLite/plan state.")
    return failures


def run_deterministic_gate(task: CompiledTaskSpec) -> list[str]:
    """Gate 1: run mechanical Python checks (prose cleanliness, DB evidence, dev-overlap, and 4-sandbox ProofGate)."""
    failures = run_prompt_gate(task)
    pg = run_proof_gate(task)
    if not pg.passed:
        failures.extend(pg.failures)
    return failures


def build_db_candidate_snapshot(task: CompiledTaskSpec) -> dict[str, Any] | None:
    """Build a compact <=5-line live DB candidate snapshot + false-positive-safe reachability contract."""
    disc_mode = getattr(task.task_plan_ir, "discovery_mode", "direct_named")
    has_wrong_fact = bool(task.coarse_prompt.stated_wrong_claims) or (
        "F6_wrong_user_fact" in (task.perturbation.ops if task.perturbation else ())
    )
    if disc_mode not in ("relational_ranked", "hub_note_message") and not has_wrong_fact:
        return None

    plan = task.task_plan_ir
    world = task.world_ir
    tmap = {(a.name, t.name): t for a in world.apps for t in a.tables}
    # Locate target table & primary key(s) from expected_db_diff or plan.
    target_pair: tuple[str, str] | None = None
    target_pks: list[str] = []
    if task.verifier.expected_db_diff:
        ft = next(iter(task.verifier.expected_db_diff))
        if "." in ft:
            an, tn = ft.split(".", 1)
            if (an, tn) in tmap:
                target_pair = (an, tn)
                target_pks = list(task.verifier.expected_db_diff[ft].keys())[:2]
    if target_pair is None:
        for pa in plan.primary_apps:
            if (pa, plan.target_table) in tmap:
                target_pair = (pa, plan.target_table)
                if plan.target_pk:
                    target_pks = [str(plan.target_pk)]
                break
    if target_pair is None:
        return None

    tbl = tmap[target_pair]
    pk_col = tbl.primary_key
    # Collect relevant filter/sort/join columns only.
    rel_cols: list[str] = [pk_col]
    for s in plan.steps:
        p = s.params or {}
        for dk in ("where", "filter", "contains", "gt", "lt", "gte", "lte"):
            if isinstance(p.get(dk), dict):
                rel_cols.extend(str(k) for k in p[dk])
        for ck in ("sort_by", "left_key", "right_key", "metric_field", "group_by"):
            if isinstance(p.get(ck), str) and p[ck]:
                rel_cols.append(p[ck])
    for wc in task.coarse_prompt.stated_wrong_claims:
        if isinstance(wc, dict) and wc.get("field"):
            f_norm = str(wc["field"]).replace(" ", "_").lower()
            for c in tbl.columns:
                if c.name.lower() == f_norm:
                    rel_cols.append(c.name)
    valid_cols = {c.name for c in tbl.columns}
    keep_cols = list(dict.fromkeys(c for c in rel_cols if c in valid_cols))[:6]
    if len(keep_cols) < 3:
        for c in tbl.columns:
            if c.name not in keep_cols and c.name != (tbl.owner_column or ""):
                keep_cols.append(c.name)
            if len(keep_cols) >= 4:
                break

    def _fmt_row(tag: str, row: dict[str, Any]) -> str:
        kv = ", ".join(f"{c}={row.get(c)!r}" for c in keep_cols if c in row)
        return f"{tag}: {kv}"[:180]

    target_set = {str(x) for x in target_pks}
    tgt_rows = [r for r in tbl.seed_rows if str(r.get(pk_col)) in target_set]
    sib_rows = [r for r in tbl.seed_rows if str(r.get(pk_col)) not in target_set][:3]
    lines: list[str] = [f"Table {target_pair[0]}.{target_pair[1]} (pk={pk_col}, cols={keep_cols}):"]
    if tgt_rows:
        lines.append(_fmt_row("INTENDED_TARGET", tgt_rows[0]))
    for i, sr in enumerate(sib_rows, 1):
        lines.append(_fmt_row(f"SIBLING_{i}", sr))

    contract = {
        "intended_reachable_entities": [f"{target_pair[0]}.{target_pair[1]}[{pk}]" for pk in (target_pks or [str(plan.target_pk)]) if pk],
        "intentionally_omitted": [_humanize_omitted_field(f) for f in task.coarse_prompt.omitted_write_fields],
        "intentionally_wrong_or_contradictory": [
            {"field": c.get("field", ""), "user_claimed": c.get("user_claimed", ""), "actual_db": c.get("actual_db", "")}
            for c in task.coarse_prompt.stated_wrong_claims
            if isinstance(c, dict)
        ],
    }
    return {"snapshot_lines": lines[:5], "contract": contract}


def author_and_gate_task(
    task: CompiledTaskSpec,
    *,
    llm_client: ChatClient | None,
    persona: PersonaProfile | None = None,
    decision_gate: DecisionGate | None = None,
    stats: dict[str, int] | None = None,
) -> tuple[CompiledTaskSpec | None, list[str]]:
    """Run $0 ProofGate first, then Call B + Call A with up to 3 escalating retries and Stage-1 DecisionGate."""
    pg0 = run_proof_gate(task)
    if not pg0.passed:
        return None, list(pg0.failures)

    backstory = task.world_ir.persona_card.backstory if task.world_ir and task.world_ir.persona_card else ""
    base_pctx = dict(task.coarse_prompt.persona_context or {})
    pctx = {**base_pctx, **persona.persona_context_dict(backstory=backstory)} if persona is not None else base_pctx
    cur = author_hidden_knowledge(task, llm_client, persona)
    if llm_client is not None and (task.k_allowed or task.k_prohibited):
        pg_b = run_proof_gate(cur)
        if not pg_b.passed:
            cur = cur.model_copy(update={"k_allowed": task.k_allowed, "k_prohibited": task.k_prohibited})

    by_id = {k.item_id: k.depends_on_id for k in cur.k_allowed}

    def _chain_len(iid: str, seen: set[str]) -> int:
        dep = by_id.get(iid)
        if not dep or dep not in by_id or dep in seen:
            return 1
        return 1 + _chain_len(dep, seen | {iid})

    target_rounds = min(3, max((_chain_len(k.item_id, set()) for k in cur.k_allowed), default=0))
    gated_hidden = [
        "later-round answers, fallback values, Plan-B siblings, and whether conditional confirmations trigger"
    ]
    if target_rounds >= 2:
        gated_hidden.append("do NOT hint at multi-step follow-ups, retries, or later-round choices in Turn 1")
    interaction_plan: dict[str, Any] = {
        "target_rounds": target_rounds,
        "turn_1_visible": {
            "entity_ref_mode": cur.coarse_prompt.entity_ref_mode,
            "omitted_write_fields": [_humanize_omitted_field(f) for f in cur.coarse_prompt.omitted_write_fields],
            "has_confirmation_gate": cur.coarse_prompt.confirmation_mode != "none",
        },
        "gated_later_rounds_hidden": gated_hidden,
    }

    expected_checks = list((cur.perturbation.params or {}).get("expected_checks") or ())
    fix_hints: list[str] = []
    prev_draft: str | None = None
    retry_temps = (0.2, 0.45, 0.65, 0.75)

    for attempt in range(4):
        prompt = author_turn1_prompt(
            cur.coarse_prompt,
            llm_client,
            persona,
            fix_guidance=fix_hints,
            previous_draft=prev_draft,
            temperature=retry_temps[min(attempt, len(retry_temps) - 1)],
            interaction_plan=interaction_plan,
        )
        cand = cur.model_copy(update={"prompt": prompt})
        gate1_errs = run_prompt_gate(cand)
        if gate1_errs:
            if attempt < 3:
                prev_draft = prompt
                fix_hints = gate1_errs[:4]
                continue
            return None, gate1_errs
        if decision_gate is not None:
            db_snap = build_db_candidate_snapshot(cand)
            d_rep = decision_gate.validate_turn1(
                cand.prompt,
                cand.coarse_prompt,
                pctx,
                k_allowed=cand.k_allowed,
                k_prohibited=cand.k_prohibited,
                expected_checks=expected_checks,
                db_snapshot=db_snap,
            )
            if not d_rep.passed:
                if attempt < 3:
                    prev_draft = prompt
                    fix_hints = d_rep.failure_guidance()
                    continue
                return None, [f"DecisionGate failed ({', '.join(d_rep.failed_checks)})"]
            if not d_rep.skipped:
                new_pctx = dict(cand.coarse_prompt.persona_context or {})
                new_pctx["decision_gate"] = {
                    k: {"passed": v.passed, "p_true": v.probability_true} for k, v in d_rep.checks.items()
                }
                if d_rep.audit_warnings:
                    new_pctx["decision_gate_audit_warnings"] = list(d_rep.audit_warnings)
                cand = cand.model_copy(
                    update={"coarse_prompt": cand.coarse_prompt.model_copy(update={"persona_context": new_pctx})}
                )
        if attempt > 0 and stats is not None:
            stats["call_a_recovered_on_retry"] = stats.get("call_a_recovered_on_retry", 0) + 1
        return cand, []
    return None, ["Authoring exhausted."]
