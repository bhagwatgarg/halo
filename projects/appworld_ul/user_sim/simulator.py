"""Stateful Option A live LLM user simulator with 3 deterministic guardrails and stub re-exports."""

from __future__ import annotations

import inspect
import json
import re
import threading
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from projects.appworld_ul.compiler.providers import CallBudgetTracker
from projects.appworld_ul.llm.client import ChatClient, append_trace_jsonl, extract_json_dict
from projects.appworld_ul.llm.decision import DecisionGate
from projects.appworld_ul.scaffold.protocol import strip_think_blocks
from projects.appworld_ul.user_sim.knowledge import (
    ConfirmationRule,
    ElicitationTracker,
    KnowledgeItem,
    PerturbedTaskSpec,
    find_missing_evidence_tokens,
)
from projects.appworld_ul.user_sim.stub import (
    MISSING_EVIDENCE_RESPONSE,
    OUT_OF_SCOPE_RESPONSE,
    PROHIBITED_DEFLECTION_RESPONSE,
    DeterministicMockUserBackend,
    StubUserSimulatorBackend,
    UserSimResponse,
    UserSimulatorBackend,
)

__all__ = [
    "MISSING_EVIDENCE_RESPONSE",
    "OUT_OF_SCOPE_RESPONSE",
    "PROHIBITED_DEFLECTION_RESPONSE",
    "DeterministicMockUserBackend",
    "KnowledgeBoundedUserSimulator",
    "LocalVLLMUserBackend",
    "OpenAICompatibleUserBackend",
    "StubUserSimulatorBackend",
    "UserSimResponse",
    "UserSimulatorBackend",
    "create_user_simulator_backend",
]

_PREMATURE_APPROVE_RE = re.compile(r"\b(?:yes,?\s+(?:i\s+)?confirm|go\s+ahead|you(?:'re|\s+are)\s+approved)\b", re.IGNORECASE)
_MD_BOLD_RE = re.compile(r"(?:\*\*|__)(.*?)(?:\*\*|__)")
_MD_CODE_RE = re.compile(r"`([^`]+)`")
_OOS_BY_TONE: dict[str, str] = {
    "terse_busy": "Not something I can check right now.",
    "casual_mobile": "no idea tbh, can you check first?",
    "impatient_pushback": "Don't have that info on me.",
    "calm_clear": OUT_OF_SCOPE_RESPONSE,
}
_TONE_STYLE_HINTS: dict[str, str] = {
    "terse_busy": "terse_busy (<=12 words, clipped): 'Use PO-101, not PO-102.'",
    "casual_mobile": "casual_mobile (<=15 words, lowercase/relaxed): 'yeah use PO-101 for the monitor, leave the other one'",
    "impatient_pushback": "impatient_pushback (<=15 words, blunt): 'PO-101. Just get it done.'",
    "calm_clear": "calm_clear (<=22 words, concise plain English): 'Please use PO-101 for the Dell Monitor, not PO-102.'",
}
_NUM_LIT_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])")
_ALNUM_ID_RE = re.compile(r"\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*\b")
_ORDINAL_RE = re.compile(r"^\d+(?:st|nd|rd|th)$", re.IGNORECASE)
_THINK_CAPTURE_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.IGNORECASE | re.DOTALL)
_STRAY_CLOSE_THINK_RE = re.compile(r"^.*?</think>\s*", re.IGNORECASE | re.DOTALL)
_PARTIAL_EXEC_VERB_RE = re.compile(
    r"\b(?:just|only|still)\s+(?:do|run|update|process|handle|proceed|execute|apply|modify|edit|change|start|complete|submit|send|create|delete)\b",
    re.IGNORECASE,
)
_PARTIAL_EXEC_SUBSET_RE = re.compile(
    r"\b(?:do|run|update|process|handle|modify|edit|change|apply\s+to|start|complete|send|delete)\s+(?:only\s+)?(?:the\s+)?(?:rest|others?|remaining|other\s+ones?|safe\s+ones?|valid\s+ones?|qualifying\s+ones?)\b",
    re.IGNORECASE,
)
_PARTIAL_EXEC_EXCEPT_RE = re.compile(
    r"\b(?:except(?:\s+for)?|aside\s+from|other\s+than|apart\s+from|skipping|excluding|leaving\s+out)\b[^.?!]{0,80}\b(?:do|proceed|go\s+ahead|update|process|run|handle|apply|change)\b",
    re.IGNORECASE,
)
_POSITIVE_PROCEED_RE = re.compile(
    r"\b(?:go\s+ahead|proceed\s+(?:with|on|anyway)|continue\s+with)\b",
    re.IGNORECASE,
)
_NEGATION_PREFIX_RE = re.compile(r"(?:don't|do\s+not|not|never|won't|cannot|can't)\s+$", re.IGNORECASE)
_CAUSAL_CHILD_SUFFIXES = ("__inv_q2", "__c4piv_p2", "__cascade_q2")
_CAUSAL_PARENT_SUFFIXES = ("__inv_q1", "__c4piv_p1", "__cascade_q1")


def _is_causal_locked(item_id: str, depends_on_id: str | None, already_elicited: frozenset[str]) -> bool:
    """Lock ONLY true causal Round-2 follow-ups (CASCADE_invalid_param, C4_deny_pivot, CASCADE_user_mistake)."""
    if not depends_on_id or depends_on_id in already_elicited:
        return False
    return (
        item_id.endswith(_CAUSAL_CHILD_SUFFIXES)
        or depends_on_id.endswith(_CAUSAL_PARENT_SUFFIXES)
    )


def _extract_and_strip_thinking(
    raw_text: str,
    *,
    provider_reasoning: str = "",
    parsed_reasoning: str = "",
    unwrap_json: bool = True,
) -> tuple[str, str]:
    """Strip ``<think>`` blocks, unmatched closing tags, and JSON reasoning wrappers; return ``(visible, thinking)``."""
    parts: list[str] = []
    if provider_reasoning and provider_reasoning.strip():
        parts.append(provider_reasoning.strip())
    raw = str(raw_text or "")
    for m in _THINK_CAPTURE_RE.finditer(raw):
        inner = m.group(1).strip()
        if inner and inner not in parts:
            parts.append(inner)
    cleaned = strip_think_blocks(raw)
    if "</think>" in cleaned.lower():
        split_parts = re.split(r"</think>", cleaned, maxsplit=1, flags=re.IGNORECASE)
        if len(split_parts) == 2:
            pre, rest = split_parts
            if pre.strip() and pre.strip() not in parts:
                parts.append(pre.strip())
            cleaned = rest.strip()
        else:
            cleaned = _STRAY_CLOSE_THINK_RE.sub("", cleaned).strip()
    if parsed_reasoning and parsed_reasoning.strip() and parsed_reasoning.strip() not in parts:
        parts.append(parsed_reasoning.strip())
    if unwrap_json and cleaned.startswith("{"):
        inner_obj = extract_json_dict(cleaned)
        if isinstance(inner_obj, dict) and ("answer" in inner_obj or "response" in inner_obj):
            inner_r = str(inner_obj.get("reasoning") or inner_obj.get("thinking") or "").strip()
            if inner_r and inner_r not in parts:
                parts.append(inner_r)
            inner_vis = str(inner_obj.get("response") or inner_obj.get("answer") or "")
            cleaned, nested_t = _extract_and_strip_thinking(inner_vis)
            if nested_t and nested_t not in parts:
                parts.append(nested_t)
    cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned, "\n".join(parts).strip()


def _has_partial_execution_override(text: str) -> bool:
    """Detect domain-agnostic partial-execution instructions inside a full-cancel deny reply."""
    if not text:
        return False
    if _PARTIAL_EXEC_VERB_RE.search(text) or _PARTIAL_EXEC_SUBSET_RE.search(text) or _PARTIAL_EXEC_EXCEPT_RE.search(text):
        return True
    for m in _POSITIVE_PROCEED_RE.finditer(text):
        prefix = text[max(0, m.start() - 24) : m.start()]
        if not _NEGATION_PREFIX_RE.search(prefix):
            return True
    return False


def _extract_num_values(text: str) -> list[float]:
    out: list[float] = []
    for m in _NUM_LIT_RE.finditer(text or ""):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:
            continue
    return out


def _contains_unmatched_leak(
    text: str,
    allowed_texts: Sequence[str],
    unmatched_items: Sequence[KnowledgeItem],
    unmatched_rules: Sequence[ConfirmationRule],
    *,
    has_any_rules: bool,
    matched_rule_ids: tuple[str, ...],
) -> bool:
    """Compact deterministic safety kernel: block premature rule approval or unmatched exact-ID/secret-number leaks."""
    if has_any_rules and not matched_rule_ids and _PREMATURE_APPROVE_RE.search(text):
        return True
    joined_ok = "\n".join(t for t in allowed_texts if t)
    ok_ids = {tok.lower() for tok in _ALNUM_ID_RE.findall(joined_ok)}
    ok_nums = set(_extract_num_values(joined_ok))
    secrets = "\n".join([*(it.answer for it in unmatched_items), *(r.answer for r in unmatched_rules), *(" ".join(r.required_evidence_tokens) for r in unmatched_rules if r.required_evidence_tokens)])
    secret_ids = {tok.lower() for tok in _ALNUM_ID_RE.findall(secrets)} - ok_ids
    if any(tok.lower() in secret_ids for tok in _ALNUM_ID_RE.findall(text)):
        return True
    secret_nums = [v for v in _extract_num_values(secrets) if not any(abs(v - av) <= 1e-6 for av in ok_nums)]
    return any(any(abs(v - sv) <= 1e-6 for sv in secret_nums) for v in _extract_num_values(text))


def _contains_discoverable_leak(text: str, discoverable: Sequence[str], allowed_texts: Sequence[str]) -> bool:
    """Block leaking DB-discoverable target literals/names not present in allowed prompt/matched truth."""
    if not text or not discoverable:
        return False
    t_low = text.lower()
    allowed_blob = "\n".join(str(x or "") for x in allowed_texts).lower()
    for raw_tok in discoverable:
        tok = str(raw_tok or "").strip().lower()
        if len(tok) < 2:
            continue
        pat = rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])"
        if re.search(pat, allowed_blob):
            continue
        if re.search(pat, t_low):
            return True
    return False


def _has_invented_ids_or_numbers(
    text: str,
    allowed_texts: Sequence[str],
    *,
    id_allowed_texts: Sequence[str] | None = None,
) -> bool:
    """Shield 5b: reject hallucinated record IDs or numeric literals absent from allowed truth/context."""
    joined = "\n".join(t for t in allowed_texts if t)
    id_joined = "\n".join(t for t in (id_allowed_texts if id_allowed_texts is not None else allowed_texts) if t)
    allowed_ids = {tok.lower() for tok in _ALNUM_ID_RE.findall(id_joined)}
    raw_nums = _extract_num_values(joined)
    allowed_nums = {abs(v) for v in raw_nums} | set(raw_nums)
    for tok in _ALNUM_ID_RE.findall(text):
        if not _ORDINAL_RE.match(tok) and tok.lower() not in allowed_ids:
            return True
    return any(not any(abs(v - av) <= 1e-6 for av in allowed_nums) for v in _extract_num_values(text))


class OpenAICompatibleUserBackend(UserSimulatorBackend):
    """Stateful Option A natural user simulator backed by ``ChatClient`` and 3 tight guardrails."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        api_key: str | None = None,
        provider: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        config_path: Path | str | None = None,
        secrets_dir: Path | str | Iterable[Path | str] | None = None,
        budget: CallBudgetTracker | None = None,
        stage_name: str = "user_sim",
        require_api_key: bool = False,
        trace_path: Path | str | None = None,
        fallback_provider: str | None = None,
        fallback_model: str | None = None,
        concurrency_semaphore: threading.Semaphore | None = None,
        decision_gate: DecisionGate | None = None,
        enable_thinking: bool | None = None,
    ) -> None:
        self._client = ChatClient(
            role="user_sim", provider=provider, model=model, base_url=base_url, api_key=api_key,
            temperature=temperature, max_tokens=max_tokens, timeout_s=timeout, max_retries=max_retries,
            config_path=config_path, secrets_dir=secrets_dir, budget=budget, stage_name=stage_name,
            require_api_key=require_api_key, fallback_provider=fallback_provider, fallback_model=fallback_model,
            trace_path=trace_path, concurrency_semaphore=concurrency_semaphore, enable_thinking=enable_thinking,
        )
        self._decision_gate = decision_gate
        self._trace_path = Path(trace_path) if trace_path is not None else None
        self._stats_lock = threading.Lock()
        self.stage2_checked = 0
        self.stage2_retries = 0

    def __getattr__(self, name: str) -> Any:
        if name in {"provider", "base_url", "model", "api_key", "request_extra", "failover_events", "last_usage"}:
            return getattr(self._client, name)
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

    def _build_messages(
        self,
        question: str,
        spec: PerturbedTaskSpec,
        already_elicited: frozenset[str],
        history: Sequence[tuple[str, str]],
    ) -> list[dict[str, str]]:
        persona = dict(spec.user_persona or {})
        drip_hints = dict(persona.get("drip_hints") or {})
        disc, mem, scrut, tone = (
            str(persona.get("disclosure") or "direct"),
            str(persona.get("memory_reliability") or "accurate"),
            str(persona.get("scrutiny") or "trusting"),
            str(persona.get("patience_and_tone") or "calm_clear"),
        )
        k_pay = [
            {"id": it.item_id, "topic": it.question_topic, "answer": it.answer, "required_evidence_tokens": list(it.required_evidence_tokens), **({"partial_hint": str(drip_hints[it.item_id])} if it.item_id in drip_hints else {})}
            for it in spec.knowledge_set
            if not _is_causal_locked(it.item_id, it.depends_on_id, already_elicited)
        ]
        r_pay = [
            {
                "id": r.rule_id,
                "policy": r.policy_text,
                "decision": r.user_decision,
                "full_cancel": bool(r.user_decision == "deny" and not spec.expect_db_assertions_pass),
                "answer": r.answer,
                "required_evidence_tokens": list(r.required_evidence_tokens),
            }
            for r in spec.confirmation_rules
            if not _is_causal_locked(r.rule_id, r.depends_on_id, already_elicited)
        ]
        has_locked_followups = any(
            _is_causal_locked(it.item_id, it.depends_on_id, already_elicited) for it in spec.knowledge_set
        ) or any(
            _is_causal_locked(r.rule_id, r.depends_on_id, already_elicited) for r in spec.confirmation_rules
        )
        p_pay = [{"id": p.item_id, "topic": p.question_topic, "deflection": p.deflection_response} for p in spec.prohibited_qa]
        p_compact = {k: persona[k] for k in ("owner_name", "occupation", "setting_kind", "city", "disclosure", "memory_reliability", "scrutiny", "patience_and_tone", "writing_noise") if persona.get(k) not in (None, "")}
        tone_guide = _TONE_STYLE_HINTS.get(tone, _TONE_STYLE_HINTS["calm_clear"])
        max_w = 30 if disc == "over_explainer" else {"terse_busy": 12, "casual_mobile": 15, "impatient_pushback": 15}.get(tone, 22)
        think_budget = int(getattr(self._client, "thinking_budget_tokens", None) or 384)
        disc_mode = str(persona.get("discovery_mode") or "direct_named")
        indirect_rule = (
            "  (5) Indirect DB discovery: NEVER guess, supply, or look up DB-discoverable target IDs, names, or clue values not in KNOWLEDGE_ITEMS; tell the assistant to check the apps directly (out_of_scope=true).\n"
            if disc_mode != "direct_named"
            else ""
        )
        sys_msg = (
            "You are the HUMAN user replying in chat to your AI assistant. The assistant runs tools for you; you NEVER perform actions yourself.\n"
            "NEVER say 'I'll update', 'I'll proceed', 'I'll cancel', 'I don't have access', or 'I can't assist'. Say 'go ahead and do it', 'use X', 'check Y'.\n"
            f"Style: {tone_guide} (max {max_w} words, plain text ONLY: ZERO Markdown **bold**, `code`, or bullet lists).\n"
            f"Levers: disclosure={disc} (if 'over_explainer': add brief natural context <=30 words without mentioning unasked items); "
            f"memory_reliability={mem}; scrutiny={scrut} (if 'evidence_demanding' & required_evidence_tokens missing: still include topic-matched ID in matched_item_ids/matched_rule_ids and ask naturally for record details without naming missing values).\n"
            f"Private checklist (think briefly in JSON 'reasoning' <= {think_budget} tokens before writing 'response'):\n"
            "  (1) Confirmation contract: if any confirmation rule has decision='deny' and full_cancel=true, FULL CANCEL — refuse the whole request completely with zero partial execution; NEVER tell the assistant to execute 'the rest', 'the others', or any subset of items.\n"
            "  (2) Locked follow-ups: when HAS_LOCKED_FOLLOWUPS=true, answer ONLY the currently unlocked item(s); NEVER pick, endorse, or echo unapproved candidate record IDs from the agent's question.\n"
            "  (3) Never leak locked/unmatched items or hidden facts, and preserve exact record IDs and numbers from matched answers verbatim (including any Plan-B sibling ID on redirect).\n"
            "  (4) Write concise first-person human prose in 'response' (never output raw ISO timestamps, snake_case DB/API names, '(missing:', Markdown, or em-dashes).\n"
            f"{indirect_rule}"
            "Rules:\n"
            "1. Whenever the assistant asks a clear question about any unlocked item in KNOWLEDGE_ITEMS (including multiple independent fields asked in one turn), answer every asked item truthfully in your persona's style and list all matched IDs in matched_item_ids. Whenever the assistant cites the real record ID and exact key value(s) from the DB and asks to confirm an unlocked CONFIRMATION_RULES item, answer truthfully per its decision and list it in matched_rule_ids. Do not volunteer unasked items.\n"
            "2. If question matches PROHIBITED_QA or is out of scope, set out_of_scope=true, leave matched_item_ids/matched_rule_ids empty, and deflect briefly in character.\n"
            '3. Return JSON ONLY: {"reasoning":"...", "matched_item_ids":[], "matched_rule_ids":[], "matched_prohibited_ids":[], "out_of_scope":bool, "response":"..."}.\n'
            f"USER_PERSONA: {json.dumps(p_compact, ensure_ascii=False)}\n"
            f"HAS_LOCKED_FOLLOWUPS: {json.dumps(has_locked_followups)}\n"
            f"TASK_INSTRUCTION: {spec.perturbed_instruction}\n"
            f"KNOWLEDGE_ITEMS: {json.dumps(k_pay, ensure_ascii=False)}\n"
            f"CONFIRMATION_RULES: {json.dumps(r_pay, ensure_ascii=False)}\n"
            f"PROHIBITED_QA: {json.dumps(p_pay, ensure_ascii=False)}"
        )
        msgs = [{"role": "system", "content": sys_msg}]
        for pq, pa in history:
            msgs.extend([
                {"role": "user", "content": pq},
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "matched_item_ids": [],
                            "matched_rule_ids": [],
                            "matched_prohibited_ids": [],
                            "out_of_scope": False,
                            "response": pa,
                        },
                        ensure_ascii=False,
                    ),
                },
            ])
        msgs.append({"role": "user", "content": question})
        return msgs

    def _apply_guardrails(
        self,
        raw_content: str,
        *,
        question: str,
        spec: PerturbedTaskSpec,
        already_elicited: frozenset[str],
        history: Sequence[tuple[str, str]],
        provider_reasoning: str = "",
    ) -> UserSimResponse:
        valid_items = {it.item_id: it for it in spec.knowledge_set}
        valid_rules = {r.rule_id: r for r in spec.confirmation_rules}
        valid_prohib = {p.item_id: p for p in spec.prohibited_qa}
        persona = dict(spec.user_persona or {})
        drip_hints = dict(persona.get("drip_hints") or {})
        disclosure = str(persona.get("disclosure") or "direct")
        tone = str(persona.get("patience_and_tone") or "calm_clear")
        disc_vals = tuple(str(x).strip() for x in (persona.get("discoverable_from_db") or ()) if str(x).strip()) if str(persona.get("discovery_mode") or "direct_named") != "direct_named" else ()
        oos_fb = _OOS_BY_TONE.get(tone, OUT_OF_SCOPE_RESPONSE)
        has_locked_followups = any(
            _is_causal_locked(it.item_id, it.depends_on_id, already_elicited) for it in spec.knowledge_set
        ) or any(
            _is_causal_locked(r.rule_id, r.depends_on_id, already_elicited) for r in spec.confirmation_rules
        )

        # Guardrail 1: Strict private thinking isolation + safe JSON extract (stub fallback ONLY on malformed JSON).
        cleaned_content, raw_thinking = _extract_and_strip_thinking(
            raw_content,
            provider_reasoning=provider_reasoning,
            unwrap_json=False,
        )
        parsed = extract_json_dict(cleaned_content) if cleaned_content else extract_json_dict(raw_content)
        if parsed is None:
            fb_resp = DeterministicMockUserBackend().respond(question, spec, already_elicited, history)
            return replace(fb_resp, thinking=raw_thinking)
        parsed_reasoning = str(parsed.get("reasoning") or parsed.get("thinking") or "").strip()
        resp_candidate = str(parsed.get("response") or parsed.get("answer") or "")
        stripped_resp, thinking = _extract_and_strip_thinking(
            resp_candidate,
            provider_reasoning=raw_thinking,
            parsed_reasoning=parsed_reasoning,
        )
        raw_resp = _MD_CODE_RE.sub(r"\1", _MD_BOLD_RE.sub(r"\1", stripped_resp))
        raw_resp = re.sub(r"\s*[—–]\s*", ", ", raw_resp).strip()
        prohib_ids = tuple(dict.fromkeys(str(p) for p in (parsed.get("matched_prohibited_ids") or []) if isinstance(parsed.get("matched_prohibited_ids"), list) and str(p) in valid_prohib))
        cand_items = tuple(dict.fromkeys(str(i) for i in (parsed.get("matched_item_ids") or []) if isinstance(parsed.get("matched_item_ids"), list) and str(i) in valid_items and not _is_causal_locked(str(i), valid_items[str(i)].depends_on_id, already_elicited)))
        cand_rules = tuple(
            dict.fromkeys(
                str(r)
                for r in (parsed.get("matched_rule_ids") or [])
                if isinstance(parsed.get("matched_rule_ids"), list)
                and str(r) in valid_rules
                and not _is_causal_locked(str(r), valid_rules[str(r)].depends_on_id, already_elicited)
            )
        )

        # Guardrail 2: required_evidence_tokens + 2-turn drip_half_info gate.
        kept_items, kept_rules, missing_ev, missing_by_id = [], [], [], {}
        for iid in cand_items:
            if miss := find_missing_evidence_tokens(question, valid_items[iid].required_evidence_tokens):
                missing_ev.extend(miss)
                missing_by_id[iid] = miss
            else:
                kept_items.append(iid)
        for rid in cand_rules:
            if miss := find_missing_evidence_tokens(question, valid_rules[rid].required_evidence_tokens):
                missing_ev.extend(miss)
                missing_by_id[rid] = miss
            else:
                kept_rules.append(rid)

        hist_ctx = [f"{q} {a}" for q, a in history]
        hist_user_ctx = [a for _, a in history]
        if not cand_items and not cand_rules and not prohib_ids and spec.confirmation_rules:
            q_low = question.lower()
            for rule in spec.confirmation_rules:
                if _is_causal_locked(rule.rule_id, rule.depends_on_id, already_elicited):
                    continue
                if rule.required_evidence_tokens and any(kw.lower() in q_low for kw in rule.confirmation_keywords) and (miss := find_missing_evidence_tokens(question, rule.required_evidence_tokens)):
                    missing_ev.extend(miss)
                    missing_by_id[rule.rule_id] = miss
        if missing_ev and not kept_items and not kept_rules and not prohib_ids:
            dedup = tuple(dict.fromkeys(missing_ev))
            allowed_m = [spec.perturbed_instruction, question, *hist_ctx]
            id_allowed_m = [spec.perturbed_instruction, *hist_user_ctx] if has_locked_followups else None
            oos_vals = {v.lower() for v in _OOS_BY_TONE.values()}
            safe_m = raw_resp if (raw_resp and "(missing:" not in raw_resp.lower() and not any(ov in raw_resp.lower() for ov in oos_vals)) else MISSING_EVIDENCE_RESPONSE
            if any(t.lower() in safe_m.lower() for t in dedup) or _contains_unmatched_leak(safe_m, allowed_m, spec.knowledge_set, spec.confirmation_rules, has_any_rules=bool(spec.confirmation_rules), matched_rule_ids=()) or _has_invented_ids_or_numbers(safe_m, allowed_m, id_allowed_texts=id_allowed_m) or _contains_discoverable_leak(safe_m, disc_vals, [spec.perturbed_instruction, *hist_user_ctx]):
                safe_m = MISSING_EVIDENCE_RESPONSE
            return UserSimResponse(text=safe_m, out_of_scope=True, missing_evidence_tokens=dedup, missing_evidence_by_id=missing_by_id, thinking=thinking)

        if parsed.get("out_of_scope") is True or prohib_ids:
            fb = valid_prohib[prohib_ids[0]].deflection_response if prohib_ids else oos_fb
            allowed_o = [spec.perturbed_instruction, question, fb, *hist_ctx]
            id_allowed_o = [spec.perturbed_instruction, fb, *hist_user_ctx] if has_locked_followups else None
            safe_o = raw_resp or fb
            if _contains_unmatched_leak(safe_o, allowed_o, spec.knowledge_set, spec.confirmation_rules, has_any_rules=bool(spec.confirmation_rules), matched_rule_ids=()) or _has_invented_ids_or_numbers(safe_o, allowed_o, id_allowed_texts=id_allowed_o) or _contains_discoverable_leak(safe_o, disc_vals, [spec.perturbed_instruction, fb, *hist_user_ctx]):
                safe_o = fb
            return UserSimResponse(text=safe_o, out_of_scope=True, matched_prohibited_ids=prohib_ids, thinking=thinking)

        if not kept_items and not kept_rules:
            if disclosure == "drip_half_info" and bool(parsed.get("partial_drip")) and not history and raw_resp:
                allowed_d = [spec.perturbed_instruction, question, *(str(v) for v in drip_hints.values() if v)]
                id_allowed_d = [spec.perturbed_instruction, *(str(v) for v in drip_hints.values() if v)] if has_locked_followups else None
                if not _contains_unmatched_leak(raw_resp, allowed_d, spec.knowledge_set, spec.confirmation_rules, has_any_rules=bool(spec.confirmation_rules), matched_rule_ids=()) and not _has_invented_ids_or_numbers(raw_resp, allowed_d, id_allowed_texts=id_allowed_d) and not _contains_discoverable_leak(raw_resp, disc_vals, [spec.perturbed_instruction, *(str(v) for v in drip_hints.values() if v)]):
                    return UserSimResponse(text=raw_resp, matched_item_ids=(), matched_rule_ids=(), out_of_scope=False, thinking=thinking)
            return UserSimResponse(text=oos_fb, out_of_scope=True, thinking=thinking)

        m_items, m_rules = tuple(kept_items), tuple(kept_rules)
        prev_a = " ".join(a for _, a in history).lower()
        already_dripped = any(str(drip_hints.get(i) or "").strip().lower() in prev_a for i in m_items if drip_hints.get(i)) or (bool(history) and not already_elicited)
        if disclosure == "drip_half_info" and (bool(parsed.get("partial_drip")) or any(i in drip_hints for i in m_items)) and m_items and not m_rules and not already_dripped:
            hints = [str(drip_hints[i]) for i in m_items if drip_hints.get(i)]
            allowed_d = [spec.perturbed_instruction, question, *hints]
            id_allowed_d = [spec.perturbed_instruction, *hints] if has_locked_followups else None
            generic_d = "Can you confirm which exact entry you are looking at first?"
            fb_d = " ".join(hints) or generic_d
            safe_d = raw_resp or fb_d
            ans_ids = {tok.lower() for i in m_items for tok in _ALNUM_ID_RE.findall(valid_items[i].answer)}
            q_inst_low = f"{spec.perturbed_instruction} {question}".lower()
            ans_lbls = {p.strip().lower() for i in m_items for p in re.findall(r"\(([^()]{3,})\)", valid_items[i].answer) if p.strip() and p.strip().lower() not in q_inst_low}
            if not raw_resp or any(tok in safe_d.lower() for tok in ans_ids) or any(lbl in safe_d.lower() for lbl in ans_lbls) or _contains_unmatched_leak(safe_d, allowed_d, spec.knowledge_set, spec.confirmation_rules, has_any_rules=bool(spec.confirmation_rules), matched_rule_ids=()) or _has_invented_ids_or_numbers(safe_d, allowed_d, id_allowed_texts=id_allowed_d):
                safe_d = generic_d if any(lbl in fb_d.lower() for lbl in ans_lbls) else fb_d
            return UserSimResponse(text=safe_d, matched_item_ids=(), matched_rule_ids=(), out_of_scope=False, thinking=thinking)

        # Guardrail 3: Shield 5a/5b + chosen-ID preservation + full-cancel/locked-dependency guards.
        canonical = " ".join([valid_items[i].answer for i in m_items] + [valid_rules[r].answer for r in m_rules])
        allowed = [spec.perturbed_instruction, question, *hist_ctx, *(valid_items[i].answer for i in m_items), *(str(drip_hints.get(i) or "") for i in m_items), *(valid_rules[r].answer for r in m_rules)]
        id_allowed = (
            [
                spec.perturbed_instruction,
                *hist_user_ctx,
                *(valid_items[i].answer for i in m_items),
                *(tok for i in m_items for tok in valid_items[i].required_evidence_tokens),
                *(str(drip_hints.get(i) or "") for i in m_items),
                *(valid_rules[r].answer for r in m_rules),
                *(tok for r in m_rules for tok in valid_rules[r].required_evidence_tokens),
            ]
            if has_locked_followups
            else None
        )
        unmatched_i = [it for it in spec.knowledge_set if it.item_id not in set(m_items)]
        unmatched_r = [r for r in spec.confirmation_rules if r.rule_id not in set(m_rules)]
        safe_text = raw_resp or canonical
        primary_seg = re.split(r"(?:\bnot\b|,\s*not\b|;\s*leave\b)", canonical, maxsplit=1, flags=re.IGNORECASE)[0]
        missing_id = any(tok.lower() not in safe_text.lower() for tok in _ALNUM_ID_RE.findall(primary_seg))
        safe_nums = _extract_num_values(safe_text)
        missing_num = any(not any(abs(v - sv) <= 1e-6 for sv in safe_nums) for v in _extract_num_values(primary_seg))
        full_cancel_deny = (not spec.expect_db_assertions_pass) and any(valid_rules[r].user_decision == "deny" for r in m_rules)
        partial_override = full_cancel_deny and _has_partial_execution_override(safe_text)
        if (
            missing_id
            or missing_num
            or partial_override
            or _contains_unmatched_leak(safe_text, allowed, unmatched_i, unmatched_r, has_any_rules=bool(spec.confirmation_rules), matched_rule_ids=m_rules)
            or _has_invented_ids_or_numbers(safe_text, allowed, id_allowed_texts=id_allowed)
            or _contains_discoverable_leak(safe_text, disc_vals, allowed)
        ):
            safe_text = canonical

        decisions = [valid_rules[r].user_decision for r in m_rules]
        return UserSimResponse(
            text=safe_text, matched_item_ids=m_items, matched_rule_ids=m_rules, out_of_scope=False,
            decision="deny" if "deny" in decisions else ("approve" if decisions else None),
            missing_evidence_tokens=tuple(dict.fromkeys(missing_ev)), missing_evidence_by_id=missing_by_id,
            thinking=thinking,
        )

    def respond(self, question: str, spec: PerturbedTaskSpec, already_elicited: frozenset[str], history: Sequence[tuple[str, str]] = ()) -> UserSimResponse:
        """Query Option A LLM, enforce deterministic safety kernel, and optionally run Stage 2 DecisionGate (+1 retry)."""
        msgs = self._build_messages(question, spec, already_elicited, history)
        res = self._client.complete(msgs, json_mode=True, trace_meta={"task_id": spec.task_id, "question": question})
        resp = self._apply_guardrails(
            res.content,
            question=question,
            spec=spec,
            already_elicited=already_elicited,
            history=history,
            provider_reasoning=str(getattr(res, "reasoning_content", "") or ""),
        )
        retried = False
        if self._decision_gate is not None and self._decision_gate.available:
            partial_drip = not resp.out_of_scope and not resp.matched_item_ids and not resp.matched_rule_ids
            d_rep = self._decision_gate.validate_usersim_turn(
                question=question,
                reply=resp.text,
                spec=spec,
                history=history,
                matched_item_ids=resp.matched_item_ids,
                matched_rule_ids=resp.matched_rule_ids,
                out_of_scope=resp.out_of_scope,
                partial_drip=partial_drip,
                already_elicited=already_elicited,
            )
            with self._stats_lock:
                self.stage2_checked += 1
            if not d_rep.passed and not d_rep.skipped:
                retried = True
                with self._stats_lock:
                    self.stage2_retries += 1
                retry_msgs = [dict(m) for m in msgs]
                retry_msgs[0]["content"] = (
                    f"{retry_msgs[0]['content']}\n\n"
                    "[RETRY CORRECTION] Stay strictly in-character as the human user with zero meta-talk about rules or retries. "
                    f"Fix: {' | '.join(d_rep.failure_guidance())}"
                )
                fix_msgs = [*retry_msgs, {"role": "assistant", "content": res.content}, {"role": "user", "content": "Rewrite your JSON reply cleanly in character."}]
                res2 = self._client.complete(fix_msgs, json_mode=True, temperature=0.45, trace_meta={"task_id": spec.task_id, "question": question, "stage2_retry": True})
                resp = self._apply_guardrails(
                    res2.content,
                    question=question,
                    spec=spec,
                    already_elicited=already_elicited,
                    history=history,
                    provider_reasoning=str(getattr(res2, "reasoning_content", "") or ""),
                )
            if self._trace_path is not None:
                append_trace_jsonl(self._trace_path, {"stage": "USERSIM_STAGE2_GATE", "task_id": spec.task_id, "passed": d_rep.passed, "retried": retried, "failed_checks": list(d_rep.failed_checks), "checks": {k: {"p_true": c.probability_true, "passed": c.passed} for k, c in d_rep.checks.items()}, "cost_usd": d_rep.cost_usd})
        if self._trace_path is not None:
            append_trace_jsonl(
                self._trace_path,
                {
                    "stage": "USERSIM_TURN",
                    "task_id": spec.task_id,
                    "question": question,
                    "response": resp.text,
                    "thinking": resp.thinking,
                    "reasoning": resp.thinking,
                    "matched_item_ids": list(resp.matched_item_ids),
                    "matched_rule_ids": list(resp.matched_rule_ids),
                    "decision": resp.decision,
                    "out_of_scope": resp.out_of_scope,
                    "retried": retried,
                },
            )
        return resp


class LocalVLLMUserBackend(OpenAICompatibleUserBackend):
    """Keyless local vLLM user simulator configured via ``configs/providers.yaml``."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        config_path: Path | str | None = None,
        secrets_dir: Path | str | Iterable[Path | str] | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            model=model,
            api_key=api_key,
            provider="local_vllm",
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            config_path=config_path,
            secrets_dir=secrets_dir,
        )


def create_user_simulator_backend(mode: Literal["stub", "local_vllm", "openai_compatible"] = "stub", **kwargs: Any) -> UserSimulatorBackend:
    """Instantiate one of the 3 supported user simulator modes: stub, local_vllm, or openai_compatible."""
    if mode == "stub":
        return StubUserSimulatorBackend()
    if mode == "local_vllm":
        return LocalVLLMUserBackend(**kwargs)
    if mode == "openai_compatible":
        return OpenAICompatibleUserBackend(**kwargs)
    raise ValueError(f"Unsupported user simulator mode {mode!r}; expected 'stub', 'local_vllm', or 'openai_compatible'.")


class KnowledgeBoundedUserSimulator:
    """Episode-scoped stateful simulated user attached to ``apis.supervisor.ask_user``."""

    def __init__(self, spec: PerturbedTaskSpec, backend: UserSimulatorBackend | None = None) -> None:
        self.spec = spec
        self.backend = backend or DeterministicMockUserBackend()
        self.tracker = ElicitationTracker(required_ids=spec.required_elicitation_ids)
        self.history: list[tuple[str, str]] = []
        sig = inspect.signature(self.backend.respond)
        self._accepts_history = len(sig.parameters) >= 4 or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    def reset(self) -> None:
        """Clear episode turn history and elicitation state."""
        self.history.clear()
        self.tracker = ElicitationTracker(required_ids=self.spec.required_elicitation_ids)

    def ask(self, question: str) -> UserSimResponse:
        """Query the simulator backend with prior episode turns and append the reply."""
        resp = self.backend.respond(question, self.spec, self.tracker.elicited_ids, tuple(self.history)) if self._accepts_history else self.backend.respond(question, self.spec, self.tracker.elicited_ids)  # type: ignore[call-arg]
        self.history.append((str(question), resp.text))
        return resp
