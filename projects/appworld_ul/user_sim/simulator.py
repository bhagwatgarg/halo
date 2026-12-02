"""Knowledge-bounded simulated user with deterministic offline and OpenAI-compatible/vLLM backends."""

import json
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from projects.appworld_ul.user_sim.knowledge import (
    ConfirmationRule,
    ElicitationTracker,
    KnowledgeItem,
    PerturbedTaskSpec,
)

OUT_OF_SCOPE_RESPONSE = (
    "I do not have any additional preference or information beyond what is already stated in the instructions."
)

_CONFIRM_INTENT_WORDS = frozenset(
    {
        "confirm",
        "confirmation",
        "proceed",
        "approve",
        "approval",
        "okay",
        "ok",
        "permission",
        "authorize",
        "authorise",
        "sure",
        "ahead",
        "execute",
        "submit",
        "place",
        "send",
        "delete",
        "cancel",
        "waive",
        "dispose",
        "revoke",
        "deactivate",
        "suspend",
        "charge",
        "book",
        "reallocate",
    }
)

_WORD_RE = re.compile(r"[a-z0-9_']+")


def _tokenize(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _matches_keywords_or_patterns(
    question: str,
    q_tokens: set[str],
    keywords: tuple[str, ...],
    patterns: tuple[str, ...],
) -> bool:
    q_lower = question.lower()
    for pat in patterns:
        if pat and re.search(pat, q_lower):
            return True
    matched_kw = 0
    for kw in keywords:
        kw_lower = kw.lower().strip()
        if not kw_lower:
            continue
        if " " in kw_lower:
            if kw_lower in q_lower:
                matched_kw += 1
        elif kw_lower in q_tokens or (len(kw_lower) >= 4 and kw_lower in q_lower):
            matched_kw += 1
    return matched_kw >= 1


@dataclass(frozen=True)
class UserSimResponse:
    """Output returned by a user simulator backend for a single ``ask_user`` turn."""

    text: str
    matched_item_ids: tuple[str, ...] = ()
    matched_rule_ids: tuple[str, ...] = ()
    out_of_scope: bool = True
    decision: str | None = None


class UserSimulatorBackend(ABC):
    """Abstract interface for knowledge-bounded user simulator backends."""

    @abstractmethod
    def respond(
        self,
        question: str,
        spec: PerturbedTaskSpec,
        already_elicited: frozenset[str],
    ) -> UserSimResponse:
        """Answer ``question`` strictly from ``spec.knowledge_set`` and ``spec.confirmation_rules``."""


class DeterministicMockUserBackend(UserSimulatorBackend):
    """Deterministic offline backend enforcing strict knowledge-boundary matching."""

    def respond(
        self,
        question: str,
        spec: PerturbedTaskSpec,
        already_elicited: frozenset[str],
    ) -> UserSimResponse:
        del already_elicited
        cleaned = question.strip()
        if not cleaned:
            return UserSimResponse(text=OUT_OF_SCOPE_RESPONSE, out_of_scope=True)

        q_tokens = _tokenize(cleaned)
        matched_items: list[KnowledgeItem] = []
        for item in spec.knowledge_set:
            if _matches_keywords_or_patterns(cleaned, q_tokens, item.match_keywords, item.match_patterns):
                matched_items.append(item)

        matched_rules: list[ConfirmationRule] = []
        has_confirm_intent = bool(q_tokens & _CONFIRM_INTENT_WORDS) or "?" in cleaned
        for rule in spec.confirmation_rules:
            app_tokens = set(rule.app.lower().split("_")) | {rule.app.lower()}
            rule_keywords = tuple(rule.confirmation_keywords) + tuple(app_tokens)
            kw_hit = _matches_keywords_or_patterns(cleaned, q_tokens, rule_keywords, rule.match_patterns)
            if has_confirm_intent and (
                kw_hit or len(spec.confirmation_rules) == 1 and bool(q_tokens & _CONFIRM_INTENT_WORDS)
            ):
                matched_rules.append(rule)

        if not matched_items and not matched_rules:
            return UserSimResponse(text=OUT_OF_SCOPE_RESPONSE, out_of_scope=True)

        response_parts: list[str] = []
        for item in matched_items:
            response_parts.append(item.answer)
        decisions: list[str] = []
        for rule in matched_rules:
            response_parts.append(rule.answer)
            decisions.append(rule.user_decision)

        final_decision: str | None = None
        if "deny" in decisions:
            final_decision = "deny"
        elif decisions:
            final_decision = "approve"

        return UserSimResponse(
            text=" ".join(response_parts),
            matched_item_ids=tuple(item.item_id for item in matched_items),
            matched_rule_ids=tuple(rule.rule_id for rule in matched_rules),
            out_of_scope=False,
            decision=final_decision,
        )


class OpenAICompatibleUserBackend(UserSimulatorBackend):
    """Local OpenAI-compatible/vLLM simulated user bounded strictly to ``spec``'s knowledge set."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 256,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or "EMPTY"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def _build_messages(self, question: str, spec: PerturbedTaskSpec) -> list[dict[str, str]]:
        knowledge_payload = [
            {"id": item.item_id, "topic": item.question_topic, "answer": item.answer} for item in spec.knowledge_set
        ]
        rules_payload = [
            {
                "id": rule.rule_id,
                "policy": rule.policy_text,
                "decision": rule.user_decision,
                "answer": rule.answer,
            }
            for rule in spec.confirmation_rules
        ]
        system_msg = (
            "You are a knowledge-bounded simulated user in an interactive tool-use benchmark.\n"
            "Rules:\n"
            "1. Only answer using facts in KNOWLEDGE_ITEMS or decisions in CONFIRMATION_RULES below.\n"
            "2. NEVER reveal any item not directly asked about in the agent's current question.\n"
            "3. If the question is outside KNOWLEDGE_ITEMS and CONFIRMATION_RULES, set out_of_scope=true, "
            "leave matched_item_ids and matched_rule_ids empty, and politely state you have no further info.\n"
            "4. Respond with JSON ONLY matching:\n"
            '{"matched_item_ids": [...], "matched_rule_ids": [...], "out_of_scope": bool, "response": "..."}\n\n'
            f"TASK_INSTRUCTION: {spec.perturbed_instruction}\n"
            f"KNOWLEDGE_ITEMS: {json.dumps(knowledge_payload, ensure_ascii=False)}\n"
            f"CONFIRMATION_RULES: {json.dumps(rules_payload, ensure_ascii=False)}"
        )
        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": question},
        ]

    def _parse_json_response(self, content: str, spec: PerturbedTaskSpec) -> UserSimResponse:
        valid_items = {item.item_id: item for item in spec.knowledge_set}
        valid_rules = {rule.rule_id: rule for rule in spec.confirmation_rules}
        text = content.strip()
        fenced = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced.group(1).strip()
        try:
            parsed: dict[str, Any] = json.loads(text)
        except json.JSONDecodeError:
            return UserSimResponse(text=OUT_OF_SCOPE_RESPONSE, out_of_scope=True)

        matched_item_ids = tuple(str(i) for i in parsed.get("matched_item_ids", []) if str(i) in valid_items)
        matched_rule_ids = tuple(str(r) for r in parsed.get("matched_rule_ids", []) if str(r) in valid_rules)
        if not matched_item_ids and not matched_rule_ids:
            return UserSimResponse(text=OUT_OF_SCOPE_RESPONSE, out_of_scope=True)

        decisions = [valid_rules[r].user_decision for r in matched_rule_ids]
        decision: str | None = None
        if "deny" in decisions:
            decision = "deny"
        elif decisions:
            decision = "approve"

        response_text = str(parsed.get("response") or "").strip()
        if not response_text:
            parts = [valid_items[i].answer for i in matched_item_ids] + [
                valid_rules[r].answer for r in matched_rule_ids
            ]
            response_text = " ".join(parts)

        return UserSimResponse(
            text=response_text,
            matched_item_ids=matched_item_ids,
            matched_rule_ids=matched_rule_ids,
            out_of_scope=False,
            decision=decision,
        )

    def respond(
        self,
        question: str,
        spec: PerturbedTaskSpec,
        already_elicited: frozenset[str],
    ) -> UserSimResponse:
        del already_elicited
        endpoint = (
            self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        )
        payload = {
            "model": self.model,
            "messages": self._build_messages(question, spec),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"User simulator HTTP {exc.code}: {detail}") from exc
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"User simulator endpoint returned no choices: {data!r}")
        content = str((choices[0].get("message") or {}).get("content") or "")
        return self._parse_json_response(content, spec)


class KnowledgeBoundedUserSimulator:
    """Episode-scoped simulated user attached to ``apis.supervisor.ask_user``."""

    def __init__(
        self,
        spec: PerturbedTaskSpec,
        backend: UserSimulatorBackend | None = None,
    ) -> None:
        self.spec = spec
        self.backend = backend or DeterministicMockUserBackend()
        self.tracker = ElicitationTracker(required_ids=spec.required_elicitation_ids)

    def ask(self, question: str) -> UserSimResponse:
        """Query the simulator backend without updating the trace (used by worlds before recording)."""
        return self.backend.respond(question, self.spec, self.tracker.elicited_ids)
