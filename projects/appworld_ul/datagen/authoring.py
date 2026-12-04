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
from projects.appworld_ul.compiler.schema_helpers import contains_purpose_leak
from projects.appworld_ul.datagen.personas import (
    PersonaProfile,
    format_human_datetime,
    format_relative_datetime,
    is_iso_datetime_literal,
)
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

_CALL_A_SYSTEM_PROMPT = (
    "You write a short, natural Turn-1 message from a real human to their AI assistant (Slack/text/ops ping).\n"
    "You are STRICTLY BLIND to backend DB collisions, hidden answers, and whether conditional gates trigger.\n"
    "Hard rules:\n"
    "- NEVER use robotic boilerplate like 'pause and ask me citing the ... and the exact value before making changes' or LLM filler like 'Hi, could you please... Also, ... just to be clear. One more thing:'.\n"
    "- Translate schema field names to everyday English (say 'labor cost' with '125 SGD', NEVER 'labor cost SGD'; NEVER output raw ISO timestamps, >=/<=, snake_case identifiers, em-dashes, or '(missing: ...)').\n"
    "- Preserve EVERY item in required_tokens and required_writes verbatim.\n"
    "- For confirm_if_metric_gte: keep it strictly conditional and natural (e.g. 'if labor hits 125 SGD+, check with me first with the ticket id and amount').\n"
    "- For disambiguate_entity: refer to surface_term POSITIVELY as the target ('the Main valve overhaul one'); NEVER invert polarity ('not touching'/'avoid').\n"
    "- For requested_batch_count: NEVER say 'all' or 'every'; say 'the recent/pending <entities>' without giving a count.\n"
    "- For target_id or missing_capability_request: state it confidently with zero hedging ('not sure', 'if supported').\n"
    "Strict tone & word-count budgets (match persona_context.patience_and_tone):\n"
    "- terse_busy (12-28 words, clipped ops ping, no greeting/please): \"Bump PO-401 budget to 500 USD and move due date to May 15. Check with me first with the ID and total if it's 300+.\"\n"
    "- casual_mobile (15-32 words, relaxed lowercase/contractions): \"hey can u update the Bosch fridge price to 1620 SGD and move its open ticket to Feb 10 9am? ping me w/ the id + cost if labor's 125+.\"\n"
    "- impatient_pushback (15-32 words, blunt/urgent, zero fluff): \"Mark hyd-004 out of service and assign the Main valve overhaul repair to Sita Devi R. at 13500 rupees. Stop and check with me if the two systems disagree.\"\n"
    "- calm_clear (18-38 words, direct plain English, max 2 sentences): \"Please update the Bosch dishwasher price to 1620 SGD and move ticket 8 to Feb 10 at 9 AM. If labor is at least 125 SGD, confirm the ticket id and amount with me first.\"\n"
    '- Return JSON ONLY: {"prompt": "..."}.'
)

_CALL_B_SYSTEM_PROMPT = (
    "You format hidden user answers (K_allowed, K_prohibited) in the user's persona voice.\n"
    "Rules:\n"
    "1. Preserve every exact record ID, number, threshold, and path from each original answer verbatim, keeping the chosen ID BEFORE any rejected alternative.\n"
    "2. Plain natural English ONLY: NO raw ISO timestamps, NO snake_case DB/API names, NO em-dashes.\n"
    "3. If persona.disclosure == 'drip_half_info', for each non-confirmation item ALSO write a short partial_hint that confirms the general category/context WITHOUT revealing the exact record ID or target numeric answer.\n"
    '4. Return JSON ONLY: {"items": [{"item_id": "...", "question": "...", "answer": "...", "partial_hint": "..."}]}.'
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
    for it in intents:
        k = it.get("kind")
        if k == "target_id":
            parts.append(f"Use {it['value']}.")
        elif k == "confirm_if_metric_gte":
            parts.append(f"If {it['metric']} is at least {it['threshold']}, check with me first with {it['pk_field']} and the amount.")
        elif k == "requested_schedule_or_qty":
            parts.append(f"Set it for {it['value']}.")
        elif k == "missing_capability_request":
            parts.append(f"Also run a {it['capability']}.")
        elif k == "relocated_scope":
            parts.append(f"Check the {it['scope_name']} {it['scope_field']}.")
        elif k == "cross_app_discrepancy":
            parts.append(f"If {it['primary_app_label']} and {it['secondary_app_label']} disagree, check with me first.")
        elif k == "requested_batch_count":
            parts.append(f"Handle the recent {it['entity_plural']}.")
    for w in writes:
        if w["value"] not in " ".join(parts):
            parts.append(f"Set {w['field']} to {w['value']}.")
    text = ". ".join(p.rstrip(".") for p in parts if p) + "."
    if str(persona_ctx.get("patience_and_tone") or "") == "casual_mobile":
        text = text[0].lower() + text[1:]
    return _EM_DASH_RE.sub(", ", text)


def author_turn1_prompt(
    coarse: CoarsePromptSpec,
    client: ChatClient | None,
    persona: PersonaProfile | None = None,
    *,
    fix_guidance: Sequence[str] = (),
) -> str:
    """Call A: generate a natural, persona-aligned Turn-1 message strictly blind to hidden ``K``."""
    pctx = persona.persona_context_dict() if persona is not None else dict(coarse.persona_context or {})
    intents, writes = _humanize_intents(coarse, pctx)
    if client is None:
        return _deterministic_prompt(coarse, intents, writes, pctx)

    payload = {
        "goal_action": coarse.goal_action,
        "required_tokens": list(coarse.required_verbatim_tokens),
        "required_writes": writes,
        "constraint_intents": intents,
        "persona_context": {
            k: pctx[k]
            for k in ("owner_name", "occupation", "setting_kind", "city", "patience_and_tone", "disclosure")
            if k in pctx and pctx[k]
        },
        **({"fix_guidance": list(fix_guidance)} if fix_guidance else {}),
    }
    parsed, _ = client.complete_json(
        [
            {"role": "system", "content": _CALL_A_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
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
    pctx = persona.persona_context_dict(backstory=backstory) if persona is not None else dict(task.coarse_prompt.persona_context or {})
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
        "persona": {k: pctx[k] for k in ("owner_name", "disclosure", "patience_and_tone", "scrutiny") if k in pctx},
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
            if not hint or any(tok.lower() in hint.lower() for tok in orig_toks):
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


def _check_required_facts(prompt: str, coarse: CoarsePromptSpec) -> list[str]:
    """Lightweight Gate-1 fact-presence check returning clean LLM rewrite guidance (no string-tacking)."""
    errs: list[str] = []
    p_low = prompt.lower()
    for tok in coarse.required_verbatim_tokens:
        if tok and tok.lower() not in p_low:
            errs.append(f"Include required reference '{tok}' naturally in the user request.")
    for fld, val in coarse.required_write_literals:
        v_str = str(val).strip()
        if not v_str or is_iso_datetime_literal(v_str):
            continue
        if v_str.lower() not in p_low:
            errs.append(f"Mention the requested {fld.replace('_', ' ')} value '{v_str}' naturally.")
    for intent in coarse.constraint_intents:
        if not isinstance(intent, dict):
            continue
        if intent.get("kind") == "confirm_if_metric_gte":
            thresh = str(intent.get("threshold") or "").strip()
            if thresh and thresh.lower() not in p_low:
                errs.append(f"State the conditional threshold '{thresh}' clearly before asking to confirm.")
        elif intent.get("kind") == "disambiguate_entity":
            surf = str(intent.get("surface_term") or "").strip()
            if surf and re.search(r"\b(?:not\s+touching|don't\s+touch|do\s+not\s+touch|avoid\s+touching)\b", p_low):
                errs.append(f"Refer to '{surf}' positively as the intended target rather than saying not to touch it.")
        elif intent.get("kind") == "requested_batch_count":
            if re.search(r"\b(?:all|every)\b", p_low):
                errs.append("Do not say 'all' or 'every' for a requested_batch_count task; refer to 'recent' or 'pending' records without a count.")
    return errs


def run_deterministic_gate(task: CompiledTaskSpec) -> list[str]:
    """Gate 1: run 4-sandbox ProofGate plus deterministic prose, fact-presence, DB evidence, and dev-overlap checks."""
    failures = list(check_prose_clean(task.prompt, [*task.k_allowed, *task.k_prohibited], task.forbidden_leak_tokens))
    failures.extend(_check_required_facts(task.prompt, task.coarse_prompt))
    db_blob = json.dumps([t.seed_rows for a in task.world_ir.apps for t in a.tables]).lower()
    plan_blob = f"{task.prompt}\n{task.task_plan_ir.model_dump_json()}".lower()
    for kp in task.k_allowed:
        for ev_tok in kp.required_evidence_tokens:
            tl = ev_tok.lower().strip()
            if tl and tl not in db_blob and tl not in plan_blob and tl not in kp.answer.lower():
                failures.append(f"Missing required_evidence_token {ev_tok!r} from SQLite/plan state.")
    pg = run_proof_gate(task)
    if not pg.passed:
        failures.extend(pg.failures)
    return failures


def author_and_gate_task(
    task: CompiledTaskSpec,
    *,
    llm_client: ChatClient | None,
    persona: PersonaProfile | None = None,
    decision_gate: DecisionGate | None = None,
) -> tuple[CompiledTaskSpec | None, list[str]]:
    """Run Call A + Call B, Gate 1 + Gate 2, with at most 1 clean Turn-1 regeneration on fail."""
    backstory = task.world_ir.persona_card.backstory if task.world_ir and task.world_ir.persona_card else ""
    pctx = persona.persona_context_dict(backstory=backstory) if persona is not None else dict(task.coarse_prompt.persona_context or {})
    cur = author_hidden_knowledge(task, llm_client, persona)
    fix_hints: list[str] = []

    for attempt in range(2):
        prompt = author_turn1_prompt(cur.coarse_prompt, llm_client, persona, fix_guidance=fix_hints)
        cand = cur.model_copy(update={"prompt": prompt})
        gate1_errs = run_deterministic_gate(cand)
        if gate1_errs:
            if attempt == 0:
                fix_hints = gate1_errs[:4]
                continue
            return None, gate1_errs
        if decision_gate is not None:
            d_rep = decision_gate.validate_turn1(cand.prompt, cand.coarse_prompt, pctx)
            if not d_rep.passed:
                if attempt == 0:
                    fix_hints = d_rep.failure_guidance()
                    continue
                return None, [f"DecisionGate failed ({', '.join(d_rep.failed_checks)})"]
            if not d_rep.skipped:
                new_pctx = dict(cand.coarse_prompt.persona_context or {})
                new_pctx["decision_gate"] = {
                    k: {"passed": v.passed, "p_true": v.probability_true} for k, v in d_rep.checks.items()
                }
                cand = cand.model_copy(
                    update={"coarse_prompt": cand.coarse_prompt.model_copy(update={"persona_context": new_pctx})}
                )
        return cand, []
    return None, ["Authoring exhausted."]
