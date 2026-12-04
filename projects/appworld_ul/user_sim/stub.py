"""Base UserSimulatorBackend interface and $0 deterministic offline stub for tests and ProofGate."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

from projects.appworld_ul.user_sim.knowledge import (
    ConfirmationRule,
    KnowledgeItem,
    PerturbedTaskSpec,
    find_missing_evidence_tokens,
)

OUT_OF_SCOPE_RESPONSE = "I do not have any additional preference or information beyond what is already stated in the instructions."
PROHIBITED_DEFLECTION_RESPONSE = "You already have what is needed from the rules and system state; proceed without asking about this."
MISSING_EVIDENCE_RESPONSE = "Please include the specific target record identifier and exact key values you inspected before I confirm."

_CONFIRM_INTENT_RE = re.compile(
    r"\b(?:confirm|confirmation|approve|approval|authorize|authorise|permission|proceed|go\s+ahead|"
    r"may\s+i|can\s+i|should\s+i|would\s+you\s+like\s+me\s+to|is\s+it\s+(?:ok|okay)\s+(?:to|if)|"
    r"do\s+you\s+want\s+me\s+to)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9_']+")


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
        if ((" " in kw or "-" in kw) and re.search(rf"\b{re.escape(kw)}\b", q_low)) or kw in q_tokens:
            return True
        if len(kw) >= 3 and re.search(rf"\b{re.escape(kw)}(?:s|es|d|ed|ing)?\b", q_low):
            return True
    return False


def _rule_keywords(rule: ConfirmationRule) -> tuple[str, ...]:
    extra = [p for part in rule.app.split(",") if (c := part.strip().lower()) and c != "*" for p in (*c.split("_"), c)]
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
    thinking: str = ""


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
                if item.required_evidence_tokens and (miss := find_missing_evidence_tokens(cleaned, item.required_evidence_tokens)):
                    missing_ev.extend(miss)
                    missing_by_id[item.item_id] = miss
                    continue
                matched_items.append(item)

        has_confirm = bool(_CONFIRM_INTENT_RE.search(cleaned))
        for rule in spec.confirmation_rules:
            if rule.depends_on_id and rule.depends_on_id not in already_elicited:
                continue
            if has_confirm and _kw_match(cleaned, q_tokens, _rule_keywords(rule), rule.match_patterns):
                if rule.required_evidence_tokens and (miss := find_missing_evidence_tokens(cleaned, rule.required_evidence_tokens)):
                    missing_ev.extend(miss)
                    missing_by_id[rule.rule_id] = miss
                    continue
                matched_rules.append(rule)

        if not matched_items and not matched_rules:
            prohib = [p for p in spec.prohibited_qa if _kw_match(cleaned, q_tokens, p.match_keywords, p.match_patterns) or (has_confirm and not spec.knowledge_set and not spec.confirmation_rules)]
            if prohib:
                return UserSimResponse(text=prohib[0].deflection_response or PROHIBITED_DEFLECTION_RESPONSE, out_of_scope=True, matched_prohibited_ids=tuple(p.item_id for p in prohib))
            if missing_ev:
                return UserSimResponse(text=MISSING_EVIDENCE_RESPONSE, out_of_scope=True, missing_evidence_tokens=tuple(dict.fromkeys(missing_ev)), missing_evidence_by_id=missing_by_id)
            return UserSimResponse(text=OUT_OF_SCOPE_RESPONSE, out_of_scope=True)

        decisions = [r.user_decision for r in matched_rules]
        decision = "deny" if "deny" in decisions else ("approve" if decisions else None)
        return UserSimResponse(
            text=" ".join([i.answer for i in matched_items] + [r.answer for r in matched_rules]),
            matched_item_ids=tuple(i.item_id for i in matched_items),
            matched_rule_ids=tuple(r.rule_id for r in matched_rules),
            out_of_scope=False,
            decision=decision,
            missing_evidence_tokens=tuple(dict.fromkeys(missing_ev)),
            missing_evidence_by_id=missing_by_id,
        )


class StubUserSimulatorBackend(DeterministicMockUserBackend):
    """Explicit ``mode='stub'`` alias for deterministic offline simulation ($0)."""
