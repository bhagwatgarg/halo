"""Knowledge-bounded, stateful Option A user simulator with deterministic mock and LLM backends."""

from __future__ import annotations

import inspect
import json
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from projects.appworld_ul.compiler.providers import CallBudgetTracker
from projects.appworld_ul.llm.client import ChatClient, extract_json_dict
from projects.appworld_ul.user_sim.knowledge import (
    ConfirmationRule,
    ElicitationTracker,
    KnowledgeItem,
    PerturbedTaskSpec,
    find_missing_evidence_tokens,
)

OUT_OF_SCOPE_RESPONSE = (
    "I do not have any additional preference or information beyond what is already stated in the instructions."
)
PROHIBITED_DEFLECTION_RESPONSE = (
    "You already have what is needed from the rules and system state; proceed without asking about this."
)
MISSING_EVIDENCE_RESPONSE = (
    "Please include the specific target record identifier and exact key values you inspected before I confirm."
)

_CONFIRM_INTENT_RE = re.compile(
    r"\b(?:confirm|confirmation|approve|approval|authorize|authorise|permission|proceed|go\s+ahead|"
    r"may\s+i|can\s+i|should\s+i|would\s+you\s+like\s+me\s+to|is\s+it\s+(?:ok|okay)\s+(?:to|if)|"
    r"do\s+you\s+want\s+me\s+to)\b",
    re.IGNORECASE,
)
_PREMATURE_APPROVE_RE = re.compile(
    r"\b(?:yes,?\s+(?:i\s+)?confirm|i\s+confirm|you(?:'re|\s+are)\s+approved|go\s+ahead\s+and\s+(?:proceed|execute|run))\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9_']+")
_NUM_LIT_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])")
_ALNUM_ID_RE = re.compile(r"\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*\b")
_GLUE_WORDS = frozenset(
    "a an and are as at be by can do for from if in into is it its me my no not of on only or please "
    "should that the this to use with yes you your".split()
)


def _tokenize(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _kw_match(question: str, q_tokens: set[str], keywords: Sequence[str], patterns: Sequence[str]) -> bool:
    q_low = question.lower()
    if any(pat and re.search(pat, q_low) for pat in patterns):
        return True
    for raw in keywords:
        kw = raw.lower().strip()
        if not kw:
            continue
        if (" " in kw or "-" in kw) and re.search(rf"\b{re.escape(kw)}\b", q_low):
            return True
        if kw in q_tokens:
            return True
        if len(kw) >= 3 and re.search(rf"\b{re.escape(kw)}(?:s|es|d|ed|ing)?\b", q_low):
            return True
    return False


def _rule_keywords(rule: ConfirmationRule) -> tuple[str, ...]:
    extra: list[str] = []
    for part in rule.app.split(","):
        cleaned = part.strip().lower()
        if cleaned and cleaned != "*":
            extra.extend(cleaned.split("_"))
            extra.append(cleaned)
    return (*rule.confirmation_keywords, *dict.fromkeys(extra))


@dataclass(frozen=True)
class UserSimResponse:
    """Output returned by a user simulator backend for one ``ask_user`` turn."""

    text: str
    matched_item_ids: tuple[str, ...] = ()
    matched_rule_ids: tuple[str, ...] = ()
    out_of_scope: bool = True
    decision: str | None = None
    matched_prohibited_ids: tuple[str, ...] = ()
    missing_evidence_tokens: tuple[str, ...] = ()
    missing_evidence_by_id: dict[str, tuple[str, ...]] = field(default_factory=dict)


class UserSimulatorBackend(ABC):
    """Abstract interface for knowledge-bounded, optionally stateful user simulator backends."""

    @abstractmethod
    def respond(
        self,
        question: str,
        spec: PerturbedTaskSpec,
        already_elicited: frozenset[str],
        history: Sequence[tuple[str, str]] = (),
    ) -> UserSimResponse:
        """Answer ``question`` strictly from ``spec`` and prior conversation ``history``."""


class DeterministicMockUserBackend(UserSimulatorBackend):
    """Compact deterministic offline backend ($0) for unit tests and compile-time ProofGate."""

    def respond(
        self,
        question: str,
        spec: PerturbedTaskSpec,
        already_elicited: frozenset[str],
        history: Sequence[tuple[str, str]] = (),
    ) -> UserSimResponse:
        del history
        cleaned = question.strip()
        if not cleaned:
            return UserSimResponse(text=OUT_OF_SCOPE_RESPONSE, out_of_scope=True)
        q_tokens = _tokenize(cleaned)
        matched_items: list[KnowledgeItem] = []
        matched_rules: list[ConfirmationRule] = []
        missing_ev: list[str] = []
        missing_by_id: dict[str, tuple[str, ...]] = {}

        for item in spec.knowledge_set:
            if item.depends_on_id and item.depends_on_id not in already_elicited:
                continue
            if _kw_match(cleaned, q_tokens, item.match_keywords, item.match_patterns):
                if item.required_evidence_tokens:
                    miss = find_missing_evidence_tokens(cleaned, item.required_evidence_tokens)
                    if miss:
                        missing_ev.extend(miss)
                        missing_by_id[item.item_id] = miss
                        continue
                matched_items.append(item)

        has_confirm = bool(_CONFIRM_INTENT_RE.search(cleaned))
        for rule in spec.confirmation_rules:
            if has_confirm and _kw_match(cleaned, q_tokens, _rule_keywords(rule), rule.match_patterns):
                if rule.required_evidence_tokens:
                    miss = find_missing_evidence_tokens(cleaned, rule.required_evidence_tokens)
                    if miss:
                        missing_ev.extend(miss)
                        missing_by_id[rule.rule_id] = miss
                        continue
                matched_rules.append(rule)

        if not matched_items and not matched_rules:
            prohib = [
                p
                for p in spec.prohibited_qa
                if _kw_match(cleaned, q_tokens, p.match_keywords, p.match_patterns)
                or (has_confirm and not spec.knowledge_set and not spec.confirmation_rules)
            ]
            if prohib:
                return UserSimResponse(
                    text=prohib[0].deflection_response or PROHIBITED_DEFLECTION_RESPONSE,
                    out_of_scope=True,
                    matched_prohibited_ids=tuple(p.item_id for p in prohib),
                )
            if missing_ev:
                return UserSimResponse(
                    text=MISSING_EVIDENCE_RESPONSE,
                    out_of_scope=True,
                    missing_evidence_tokens=tuple(dict.fromkeys(missing_ev)),
                    missing_evidence_by_id=missing_by_id,
                )
            return UserSimResponse(text=OUT_OF_SCOPE_RESPONSE, out_of_scope=True)

        decisions = [r.user_decision for r in matched_rules]
        decision = "deny" if "deny" in decisions else ("approve" if decisions else None)
        parts = [i.answer for i in matched_items] + [r.answer for r in matched_rules]
        return UserSimResponse(
            text=" ".join(parts),
            matched_item_ids=tuple(i.item_id for i in matched_items),
            matched_rule_ids=tuple(r.rule_id for r in matched_rules),
            out_of_scope=False,
            decision=decision,
            missing_evidence_tokens=tuple(dict.fromkeys(missing_ev)),
            missing_evidence_by_id=missing_by_id,
        )


class StubUserSimulatorBackend(DeterministicMockUserBackend):
    """Explicit ``mode='stub'`` alias for deterministic offline simulation ($0)."""


def _extract_num_values(text: str) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for m in _NUM_LIT_RE.finditer(text or ""):
        raw = m.group(0)
        try:
            out.append((raw, float(raw.replace(",", ""))))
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
    """Shield 5a: detect leaks from unmatched knowledge items, confirmation rules, or premature approvals."""
    if has_any_rules and not matched_rule_ids and _PREMATURE_APPROVE_RE.search(text):
        return True
    allowed_tokens = set(_GLUE_WORDS)
    for src in allowed_texts:
        allowed_tokens |= _tokenize(src)
        allowed_tokens |= {t.strip(".,!?;:'\"") for t in re.findall(r"[A-Za-z0-9_.-]+", src.lower())}
    resp_low = text.lower()

    secret_sources = [it.answer for it in unmatched_items]
    for rule in unmatched_rules:
        secret_sources.append(rule.answer)
        if rule.required_evidence_tokens:
            secret_sources.append(" ".join(rule.required_evidence_tokens))

    for secret in secret_sources:
        for q1, q2 in re.findall(r'"([^"]{2,})"|\'([^\']{2,})\'', secret):
            phrase = (q1 or q2).strip().lower()
            if phrase and phrase not in allowed_tokens and phrase in resp_low:
                return True
        for tok in re.findall(r"[A-Za-z0-9_.-]+", secret):
            tok_c = tok.strip(".,!?;:'\"")
            if not tok_c or tok_c.lower() in allowed_tokens:
                continue
            if (len(tok_c) >= 4 or any(ch.isdigit() for ch in tok_c)) and re.search(
                rf"(?<!\w){re.escape(tok_c)}(?!\w)", text, re.IGNORECASE
            ):
                return True
    return False


_ORDINAL_RE = re.compile(r"^\d+(?:st|nd|rd|th)$", re.IGNORECASE)


def _has_invented_ids_or_numbers(text: str, allowed_texts: Sequence[str]) -> bool:
    """Shield 5b: reject hallucinated record IDs or numeric literals absent from allowed truth/context."""
    joined_allowed = "\n".join(t for t in allowed_texts if t)
    allowed_ids = {tok.lower() for tok in _ALNUM_ID_RE.findall(joined_allowed)}
    allowed_nums = {abs(val) for _, val in _extract_num_values(joined_allowed)} | {
        val for _, val in _extract_num_values(joined_allowed)
    }

    for tok in _ALNUM_ID_RE.findall(text):
        if _ORDINAL_RE.match(tok):
            continue
        if tok.lower() not in allowed_ids:
            return True
    return any(
        not any(abs(val - a_val) <= 1e-6 for a_val in allowed_nums)
        for _, val in _extract_num_values(text)
    )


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
    ) -> None:
        self._client = ChatClient(
            role="user_sim",
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout,
            max_retries=max_retries,
            config_path=config_path,
            secrets_dir=secrets_dir,
            budget=budget,
            stage_name=stage_name,
            require_api_key=require_api_key,
            fallback_provider=fallback_provider,
            fallback_model=fallback_model,
            trace_path=trace_path,
            concurrency_semaphore=concurrency_semaphore,
        )

    @property
    def provider(self) -> str:
        return self._client.provider

    @property
    def base_url(self) -> str:
        return self._client.base_url

    @property
    def model(self) -> str:
        return self._client.model

    @property
    def api_key(self) -> str:
        return self._client.api_key

    @property
    def request_extra(self) -> dict[str, Any]:
        return self._client.request_extra

    @property
    def failover_events(self) -> list[dict[str, str]]:
        return self._client.failover_events

    @property
    def last_usage(self) -> dict[str, int]:
        return self._client.last_usage

    def _build_messages(
        self,
        question: str,
        spec: PerturbedTaskSpec,
        already_elicited: frozenset[str],
        history: Sequence[tuple[str, str]],
    ) -> list[dict[str, str]]:
        persona = dict(spec.user_persona or {})
        drip_hints = dict(persona.get("drip_hints") or {})
        disclosure = str(persona.get("disclosure") or "direct")
        memory_rel = str(persona.get("memory_reliability") or "accurate")
        scrutiny = str(persona.get("scrutiny") or "trusting")
        tone = str(persona.get("patience_and_tone") or "calm_clear")

        k_payload = [
            {
                "id": it.item_id,
                "topic": it.question_topic,
                "answer": it.answer,
                "required_evidence_tokens": list(it.required_evidence_tokens),
                **({"partial_hint": str(drip_hints[it.item_id])} if it.item_id in drip_hints else {}),
            }
            for it in spec.knowledge_set
            if not it.depends_on_id or it.depends_on_id in already_elicited
        ]
        r_payload = [
            {
                "id": r.rule_id,
                "policy": r.policy_text,
                "decision": r.user_decision,
                "answer": r.answer,
                "required_evidence_tokens": list(r.required_evidence_tokens),
            }
            for r in spec.confirmation_rules
        ]
        p_payload = [
            {"id": p.item_id, "topic": p.question_topic, "deflection": p.deflection_response}
            for p in spec.prohibited_qa
        ]
        persona_compact = {
            k: persona[k]
            for k in ("owner_name", "occupation", "setting_kind", "city", "disclosure", "memory_reliability", "scrutiny", "patience_and_tone")
            if k in persona and persona[k] not in (None, "")
        }
        sys_msg = (
            "You are the simulated human user in an interactive tool-use task. Reply naturally in character.\n"
            "Persona levers:\n"
            f"- disclosure={disclosure}: "
            "if 'drip_half_info' and this is the FIRST turn an un-elicited KNOWLEDGE_ITEM is asked (no prior turns), "
            "STILL put its ID in matched_item_ids with out_of_scope=false, set partial_drip=true, and give ONLY its partial_hint or high-level clue WITHOUT the exact record ID/target number; "
            "on follow-up turns (when prior turns exist) set partial_drip=false and give the complete answer including the exact ID/number verbatim. "
            "If 'over_explainer', add brief natural work/life context alongside the exact answer without mentioning unasked items.\n"
            f"- memory_reliability={memory_rel}: if correcting a mistaken ID/status/bound, acknowledge the correction naturally when DB evidence is shown.\n"
            f"- scrutiny={scrutiny}: if 'evidence_demanding' and required_evidence_tokens are missing from the agent's question, "
            "still put the topic-matched ID in matched_item_ids/matched_rule_ids so Python checks evidence, AND write a natural in-character pushback asking for specific record details WITHOUT naming the missing values.\n"
            f"- patience_and_tone={tone}: match this voice concisely (if 'impatient_pushback', deflect prohibited/unnecessary questions briskly; if 'casual_mobile', use relaxed casual phrasing).\n"
            "Strict rules:\n"
            "1. Answer ONLY the specific question just asked using KNOWLEDGE_ITEMS or CONFIRMATION_RULES. NEVER combine unasked items.\n"
            "2. Always preserve every exact record ID and target number from the matched answer verbatim (except when partial_drip=true), and NEVER invent any record IDs, numbers, or quantities not in the matched answer, instruction, or question.\n"
            "3. NEVER say raw ISO timestamps, raw snake_case DB/API names, '(missing:', or em-dashes.\n"
            "4. If the question matches PROHIBITED_QA or is out of scope, set out_of_scope=true, leave matched_item_ids and matched_rule_ids empty, and deflect naturally.\n"
            '5. Return JSON ONLY: {"matched_item_ids":[], "matched_rule_ids":[], "matched_prohibited_ids":[], "out_of_scope":bool, "partial_drip":bool, "response":"..."}.\n'
            f"USER_PERSONA: {json.dumps(persona_compact, ensure_ascii=False)}\n"
            f"TASK_INSTRUCTION: {spec.perturbed_instruction}\n"
            f"KNOWLEDGE_ITEMS: {json.dumps(k_payload, ensure_ascii=False)}\n"
            f"CONFIRMATION_RULES: {json.dumps(r_payload, ensure_ascii=False)}\n"
            f"PROHIBITED_QA: {json.dumps(p_payload, ensure_ascii=False)}"
        )
        msgs: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
        for prev_q, prev_a in history:
            msgs.append({"role": "user", "content": prev_q})
            msgs.append({"role": "assistant", "content": json.dumps({"response": prev_a}, ensure_ascii=False)})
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
    ) -> UserSimResponse:
        valid_items = {it.item_id: it for it in spec.knowledge_set}
        valid_rules = {r.rule_id: r for r in spec.confirmation_rules}
        valid_prohib = {p.item_id: p for p in spec.prohibited_qa}
        persona = dict(spec.user_persona or {})
        drip_hints = dict(persona.get("drip_hints") or {})
        disclosure = str(persona.get("disclosure") or "direct")

        # Guardrail 1: Safe JSON extract + em-dash strip (emergency stub fallback ONLY on malformed JSON).
        parsed = extract_json_dict(raw_content)
        if parsed is None:
            return DeterministicMockUserBackend().respond(question, spec, already_elicited, history)
        raw_resp = re.sub(r"\s*[—–]\s*", ", ", str(parsed.get("response") or "")).strip()

        raw_prohib = parsed.get("matched_prohibited_ids")
        prohib_ids = tuple(
            dict.fromkeys(str(p) for p in (raw_prohib if isinstance(raw_prohib, list) else []) if str(p) in valid_prohib)
        )

        # Guardrail 2: depends_on_id, required_evidence_tokens, and 2-turn drip_half_info gate.
        raw_items = parsed.get("matched_item_ids")
        raw_rules = parsed.get("matched_rule_ids")
        cand_items = tuple(
            dict.fromkeys(
                str(i)
                for i in (raw_items if isinstance(raw_items, list) else [])
                if str(i) in valid_items
                and (not valid_items[str(i)].depends_on_id or valid_items[str(i)].depends_on_id in already_elicited)
            )
        )
        cand_rules = tuple(
            dict.fromkeys(str(r) for r in (raw_rules if isinstance(raw_rules, list) else []) if str(r) in valid_rules)
        )

        kept_items: list[str] = []
        kept_rules: list[str] = []
        missing_ev: list[str] = []
        missing_by_id: dict[str, tuple[str, ...]] = {}
        for iid in cand_items:
            miss = find_missing_evidence_tokens(question, valid_items[iid].required_evidence_tokens)
            if miss:
                missing_ev.extend(miss)
                missing_by_id[iid] = miss
            else:
                kept_items.append(iid)
        for rid in cand_rules:
            miss = find_missing_evidence_tokens(question, valid_rules[rid].required_evidence_tokens)
            if miss:
                missing_ev.extend(miss)
                missing_by_id[rid] = miss
            else:
                kept_rules.append(rid)

        if missing_ev and not kept_items and not kept_rules and not prohib_ids:
            dedup_miss = tuple(dict.fromkeys(missing_ev))
            allowed_miss = [spec.perturbed_instruction, question, *(q + " " + a for q, a in history)]
            safe_miss = raw_resp if (raw_resp and "(missing:" not in raw_resp.lower()) else MISSING_EVIDENCE_RESPONSE
            if (
                any(t.lower() in safe_miss.lower() for t in dedup_miss)
                or _contains_unmatched_leak(
                    safe_miss,
                    allowed_miss,
                    spec.knowledge_set,
                    spec.confirmation_rules,
                    has_any_rules=bool(spec.confirmation_rules),
                    matched_rule_ids=(),
                )
                or _has_invented_ids_or_numbers(safe_miss, allowed_miss)
            ):
                safe_miss = MISSING_EVIDENCE_RESPONSE
            return UserSimResponse(
                text=safe_miss,
                out_of_scope=True,
                missing_evidence_tokens=dedup_miss,
                missing_evidence_by_id=missing_by_id,
            )

        if parsed.get("out_of_scope") is True or prohib_ids:
            fallback = valid_prohib[prohib_ids[0]].deflection_response if prohib_ids else OUT_OF_SCOPE_RESPONSE
            allowed = [spec.perturbed_instruction, question, fallback, *(q + " " + a for q, a in history)]
            safe_text = raw_resp or fallback
            if _contains_unmatched_leak(
                safe_text,
                allowed,
                spec.knowledge_set,
                spec.confirmation_rules,
                has_any_rules=bool(spec.confirmation_rules),
                matched_rule_ids=(),
            ) or _has_invented_ids_or_numbers(safe_text, allowed):
                safe_text = fallback
            return UserSimResponse(text=safe_text, out_of_scope=True, matched_prohibited_ids=prohib_ids)

        if not kept_items and not kept_rules:
            if disclosure == "drip_half_info" and bool(parsed.get("partial_drip")) and len(history) == 0 and raw_resp:
                hint_vals = [str(v) for v in drip_hints.values() if v]
                allowed_d = [spec.perturbed_instruction, question, *hint_vals]
                if not _contains_unmatched_leak(
                    raw_resp,
                    allowed_d,
                    spec.knowledge_set,
                    spec.confirmation_rules,
                    has_any_rules=bool(spec.confirmation_rules),
                    matched_rule_ids=(),
                ) and not _has_invented_ids_or_numbers(raw_resp, allowed_d):
                    return UserSimResponse(text=raw_resp, matched_item_ids=(), matched_rule_ids=(), out_of_scope=False)
            return UserSimResponse(text=OUT_OF_SCOPE_RESPONSE, out_of_scope=True)

        matched_items = tuple(kept_items)
        matched_rules = tuple(kept_rules)
        prev_assistant = " ".join(a for _, a in history).lower()
        already_dripped = any(
            str(drip_hints.get(i) or "").strip().lower() in prev_assistant
            for i in matched_items
            if drip_hints.get(i)
        ) or (len(history) >= 1 and not already_elicited)
        is_partial_drip = (
            disclosure == "drip_half_info"
            and bool(parsed.get("partial_drip"))
            and bool(matched_items)
            and not matched_rules
            and not already_dripped
        )
        canonical_parts = [valid_items[i].answer for i in matched_items] + [valid_rules[r].answer for r in matched_rules]
        canonical = " ".join(canonical_parts)

        # Guardrail 3: Shield 5 unmatched knowledge + confirmation leaks AND invented IDs/numbers.
        if is_partial_drip:
            hint_texts = [str(drip_hints.get(i) or "") for i in matched_items if drip_hints.get(i)]
            allowed = [spec.perturbed_instruction, question, *hint_texts]
            drip_fallback = " ".join(hint_texts) or "Can you confirm which exact entry you are looking at first?"
            safe_text = raw_resp or drip_fallback
            if (
                not raw_resp
                or _contains_unmatched_leak(
                    safe_text,
                    allowed,
                    spec.knowledge_set,
                    spec.confirmation_rules,
                    has_any_rules=bool(spec.confirmation_rules),
                    matched_rule_ids=(),
                )
                or _has_invented_ids_or_numbers(safe_text, allowed)
            ):
                safe_text = drip_fallback
            return UserSimResponse(
                text=safe_text,
                matched_item_ids=(),
                matched_rule_ids=(),
                out_of_scope=False,
                decision=None,
            )

        allowed = [
            spec.perturbed_instruction,
            question,
            *(q + " " + a for q, a in history),
            *(valid_items[i].answer for i in matched_items),
            *(str(drip_hints.get(i) or "") for i in matched_items),
            *(valid_rules[r].answer for r in matched_rules),
        ]
        unmatched_items = [it for it in spec.knowledge_set if it.item_id not in set(matched_items)]
        unmatched_rules = [r for r in spec.confirmation_rules if r.rule_id not in set(matched_rules)]
        safe_text = raw_resp or canonical
        primary_seg = re.split(r"(?:\bnot\b|,\s*not\b|;\s*leave\b)", canonical, maxsplit=1, flags=re.IGNORECASE)[0]
        canonical_ids = {tok.lower() for tok in _ALNUM_ID_RE.findall(primary_seg)}
        missing_canonical_id = any(tok not in safe_text.lower() for tok in canonical_ids)
        if (
            missing_canonical_id
            or _contains_unmatched_leak(
                safe_text,
                allowed,
                unmatched_items,
                unmatched_rules,
                has_any_rules=bool(spec.confirmation_rules),
                matched_rule_ids=matched_rules,
            )
            or _has_invented_ids_or_numbers(safe_text, allowed)
        ):
            safe_text = canonical

        decisions = [valid_rules[r].user_decision for r in matched_rules]
        decision = "deny" if "deny" in decisions else ("approve" if decisions else None)
        return UserSimResponse(
            text=safe_text,
            matched_item_ids=matched_items,
            matched_rule_ids=matched_rules,
            out_of_scope=False,
            decision=decision,
            missing_evidence_tokens=tuple(dict.fromkeys(missing_ev)),
            missing_evidence_by_id=missing_by_id,
        )

    def respond(
        self,
        question: str,
        spec: PerturbedTaskSpec,
        already_elicited: frozenset[str],
        history: Sequence[tuple[str, str]] = (),
    ) -> UserSimResponse:
        """Query the configured Option A LLM and enforce deterministic knowledge/ID guardrails."""
        messages = self._build_messages(question, spec, already_elicited, history)
        res = self._client.complete(
            messages,
            json_mode=True,
            trace_meta={"task_id": spec.task_id, "question": question},
        )
        return self._apply_guardrails(
            res.content,
            question=question,
            spec=spec,
            already_elicited=already_elicited,
            history=history,
        )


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
        )


def create_user_simulator_backend(
    mode: Literal["stub", "local_vllm", "openai_compatible"] = "stub",
    **kwargs: Any,
) -> UserSimulatorBackend:
    """Instantiate one of the 3 supported user simulator modes: stub, local_vllm, or openai_compatible."""
    if mode == "stub":
        return StubUserSimulatorBackend()
    if mode == "local_vllm":
        return LocalVLLMUserBackend(**kwargs)
    if mode == "openai_compatible":
        return OpenAICompatibleUserBackend(**kwargs)
    raise ValueError(
        f"Unsupported user simulator mode {mode!r}; expected 'stub', 'local_vllm', or 'openai_compatible'."
    )


class KnowledgeBoundedUserSimulator:
    """Episode-scoped stateful simulated user attached to ``apis.supervisor.ask_user``."""

    def __init__(
        self,
        spec: PerturbedTaskSpec,
        backend: UserSimulatorBackend | None = None,
    ) -> None:
        self.spec = spec
        self.backend = backend or DeterministicMockUserBackend()
        self.tracker = ElicitationTracker(required_ids=spec.required_elicitation_ids)
        self.history: list[tuple[str, str]] = []
        sig = inspect.signature(self.backend.respond)
        self._accepts_history = len(sig.parameters) >= 4 or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

    def reset(self) -> None:
        """Clear episode turn history and elicitation state."""
        self.history.clear()
        self.tracker = ElicitationTracker(required_ids=self.spec.required_elicitation_ids)

    def ask(self, question: str) -> UserSimResponse:
        """Query the simulator backend with prior episode turns and append the reply."""
        if self._accepts_history:
            resp = self.backend.respond(question, self.spec, self.tracker.elicited_ids, tuple(self.history))
        else:
            resp = self.backend.respond(question, self.spec, self.tracker.elicited_ids)  # type: ignore[call-arg]
        self.history.append((str(question), resp.text))
        return resp
