"""Knowledge-bounded simulated user with deterministic offline and OpenAI-compatible/vLLM backends."""

import json
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from projects.appworld_ul.scaffold.protocol import strip_think_blocks
from projects.appworld_ul.user_sim.knowledge import (
    ConfirmationRule,
    ElicitationTracker,
    KnowledgeItem,
    PerturbedTaskSpec,
    ProhibitedQAItem,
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

_STRICT_CONFIRM_INTENT_RE = re.compile(
    r"\b(?:confirm|confirmation|approve|approval|authorize|authorise|permission|proceed|go\s+ahead|"
    r"may\s+i|can\s+i|should\s+i|would\s+you\s+like\s+me\s+to|is\s+it\s+(?:ok|okay)\s+(?:to|if)|"
    r"do\s+you\s+want\s+me\s+to)\b",
    re.IGNORECASE,
)

_SEMANTIC_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset(
        {
            "amount",
            "how much",
            "dollar",
            "dollars",
            "usd",
            "bucks",
            "sum",
            "cost",
            "price",
            "budget",
            "pay",
            "payment",
            "transfer",
            "fund",
            "funds",
            "fee",
        }
    ),
    frozenset(
        {
            "recipient",
            "beneficiary",
            "payee",
            "person",
            "name",
            "who",
            "whom",
            "contact",
            "receiver",
            "patient",
            "driver",
            "patron",
            "resident",
            "artist",
        }
    ),
    frozenset(
        {
            "how many",
            "count",
            "quantity",
            "units",
            "cutoff",
            "threshold",
            "minimum",
            "maximum",
            "top",
            "age",
            "days",
            "mileage",
            "miles",
            "weight",
            "delay",
            "moisture",
            "load",
            "cap",
            "limit",
        }
    ),
    frozenset(
        {
            "folder",
            "directory",
            "path",
            "location",
            "destination",
            "where",
            "backup",
            "export",
            "hall",
            "room",
            "bay",
            "dock",
            "zone",
            "district",
            "corridor",
            "platform",
        }
    ),
    frozenset(
        {
            "department",
            "specialty",
            "category",
            "tier",
            "plan",
            "genre",
            "style",
            "scope",
            "collection",
            "library",
            "libraries",
            "playlist",
            "playlists",
            "chemical",
            "reagent",
            "crop",
            "timeframe",
            "period",
            "window",
            "direction",
            "metric",
            "status",
            "group",
            "severity",
        }
    ),
)

_COMMON_BOUNDARY_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "both",
        "by",
        "can",
        "do",
        "exact",
        "for",
        "from",
        "if",
        "in",
        "include",
        "into",
        "is",
        "it",
        "its",
        "items",
        "me",
        "more",
        "my",
        "no",
        "not",
        "of",
        "on",
        "only",
        "or",
        "order",
        "please",
        "send",
        "set",
        "should",
        "target",
        "than",
        "that",
        "the",
        "this",
        "to",
        "use",
        "with",
        "yes",
        "you",
        "your",
    }
)

_WORD_RE = re.compile(r"[a-z0-9_']+")


def _tokenize(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _expand_semantic_keywords(keywords: tuple[str, ...]) -> tuple[str, ...]:
    expanded = list(keywords)
    lowered = {kw.lower().strip() for kw in keywords if kw.strip()}
    for group in _SEMANTIC_SYNONYM_GROUPS:
        if lowered & group:
            for term in group:
                if term not in lowered:
                    expanded.append(term)
                    lowered.add(term)
    return tuple(expanded)


def _keyword_matches(question_lower: str, q_tokens: set[str], kw_lower: str) -> bool:
    if not kw_lower:
        return False
    if " " in kw_lower or "-" in kw_lower:
        return bool(re.search(rf"\b{re.escape(kw_lower)}\b", question_lower))
    if kw_lower in q_tokens:
        return True
    if len(kw_lower) >= 3:
        return bool(re.search(rf"\b{re.escape(kw_lower)}(?:s|es|d|ed|ing)?\b", question_lower))
    return False


def _matches_keywords_or_patterns(
    question: str,
    q_tokens: set[str],
    keywords: tuple[str, ...],
    patterns: tuple[str, ...],
    *,
    expand_synonyms: bool = True,
) -> bool:
    q_lower = question.lower()
    for pat in patterns:
        if pat and re.search(pat, q_lower):
            return True
    effective_keywords = _expand_semantic_keywords(keywords) if expand_synonyms else keywords
    return any(_keyword_matches(q_lower, q_tokens, kw.lower().strip()) for kw in effective_keywords)


@dataclass(frozen=True)
class UserSimResponse:
    """Output returned by a user simulator backend for a single ``ask_user`` turn."""

    text: str
    matched_item_ids: tuple[str, ...] = ()
    matched_rule_ids: tuple[str, ...] = ()
    out_of_scope: bool = True
    decision: str | None = None
    matched_prohibited_ids: tuple[str, ...] = ()
    missing_evidence_tokens: tuple[str, ...] = ()
    missing_evidence_by_id: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _match_prohibited_deterministic(
    cleaned: str,
    q_tokens: set[str],
    spec: PerturbedTaskSpec,
    *,
    has_confirm_intent: bool,
) -> list[ProhibitedQAItem]:
    matched: list[ProhibitedQAItem] = []
    for p_item in spec.prohibited_qa:
        if _matches_keywords_or_patterns(
            cleaned, q_tokens, p_item.match_keywords, p_item.match_patterns, expand_synonyms=False
        ) or (has_confirm_intent and not spec.knowledge_set and not spec.confirmation_rules):
            matched.append(p_item)
    return matched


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
    """Deterministic offline backend enforcing strict knowledge-boundary and evidence checks."""

    def respond(
        self,
        question: str,
        spec: PerturbedTaskSpec,
        already_elicited: frozenset[str],
    ) -> UserSimResponse:
        cleaned = question.strip()
        if not cleaned:
            return UserSimResponse(text=OUT_OF_SCOPE_RESPONSE, out_of_scope=True)

        q_tokens = _tokenize(cleaned)
        matched_items: list[KnowledgeItem] = []
        evidence_missing: list[str] = []
        missing_by_id: dict[str, tuple[str, ...]] = {}
        for item in spec.knowledge_set:
            if item.depends_on_id and item.depends_on_id not in already_elicited:
                continue
            if _matches_keywords_or_patterns(cleaned, q_tokens, item.match_keywords, item.match_patterns):
                if item.required_evidence_tokens:
                    missing = find_missing_evidence_tokens(cleaned, item.required_evidence_tokens)
                    if missing:
                        evidence_missing.extend(missing)
                        missing_by_id[item.item_id] = tuple(missing)
                        continue
                matched_items.append(item)

        matched_rules: list[ConfirmationRule] = []
        has_confirm_intent = bool(_STRICT_CONFIRM_INTENT_RE.search(cleaned))
        for rule in spec.confirmation_rules:
            app_tokens: set[str] = set()
            for app_part in rule.app.split(","):
                app_clean = app_part.strip().lower()
                if app_clean and app_clean != "*":
                    app_tokens.update(app_clean.split("_"))
                    app_tokens.add(app_clean)
            rule_keywords = tuple(rule.confirmation_keywords) + tuple(sorted(app_tokens))
            kw_hit = _matches_keywords_or_patterns(
                cleaned,
                q_tokens,
                rule_keywords,
                rule.match_patterns,
                expand_synonyms=False,
            )
            if has_confirm_intent and kw_hit:
                if rule.required_evidence_tokens:
                    missing = find_missing_evidence_tokens(cleaned, rule.required_evidence_tokens)
                    if missing:
                        evidence_missing.extend(missing)
                        missing_by_id[rule.rule_id] = tuple(missing)
                        continue
                matched_rules.append(rule)

        matched_prohibited: list[ProhibitedQAItem] = []
        if not matched_items and not matched_rules:
            matched_prohibited = _match_prohibited_deterministic(
                cleaned, q_tokens, spec, has_confirm_intent=has_confirm_intent
            )

        if matched_prohibited and not matched_items and not matched_rules:
            deflection = matched_prohibited[0].deflection_response or PROHIBITED_DEFLECTION_RESPONSE
            return UserSimResponse(
                text=deflection,
                out_of_scope=True,
                matched_prohibited_ids=tuple(p.item_id for p in matched_prohibited),
            )

        if evidence_missing and not matched_items and not matched_rules:
            dedup_missing = tuple(dict.fromkeys(evidence_missing))
            return UserSimResponse(
                text=f"{MISSING_EVIDENCE_RESPONSE} (missing: {', '.join(dedup_missing)})",
                out_of_scope=True,
                missing_evidence_tokens=dedup_missing,
                missing_evidence_by_id=missing_by_id,
            )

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
            missing_evidence_tokens=tuple(dict.fromkeys(evidence_missing)),
            missing_evidence_by_id=missing_by_id,
        )


class StubUserSimulatorBackend(DeterministicMockUserBackend):
    """Explicit ``mode='stub'`` alias for deterministic offline simulation ($0)."""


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

    def _build_messages(
        self,
        question: str,
        spec: PerturbedTaskSpec,
        already_elicited: frozenset[str] = frozenset(),
    ) -> list[dict[str, str]]:
        knowledge_payload = [
            {
                "id": item.item_id,
                "topic": item.question_topic,
                "answer": item.answer,
                "required_evidence_tokens": list(item.required_evidence_tokens),
            }
            for item in spec.knowledge_set
            if not item.depends_on_id or item.depends_on_id in already_elicited
        ]
        rules_payload = [
            {
                "id": rule.rule_id,
                "policy": rule.policy_text,
                "decision": rule.user_decision,
                "answer": rule.answer,
                "required_evidence_tokens": list(rule.required_evidence_tokens),
            }
            for rule in spec.confirmation_rules
        ]
        prohibited_payload = [
            {
                "id": p.item_id,
                "topic": p.question_topic,
                "deflection": p.deflection_response,
            }
            for p in spec.prohibited_qa
        ]
        system_msg = (
            "You are a knowledge-bounded simulated user in an interactive tool-use benchmark.\n"
            "Rules:\n"
            "1. Only answer using facts in KNOWLEDGE_ITEMS or decisions in CONFIRMATION_RULES below.\n"
            "2. NEVER reveal any item not directly asked about in the agent's current question.\n"
            "3. If a matched item/rule has required_evidence_tokens and the question omits them, reject it "
            "and list missing_evidence_tokens.\n"
            "4. If the question matches PROHIBITED_QA or is outside KNOWLEDGE_ITEMS and CONFIRMATION_RULES, "
            "set out_of_scope=true, leave matched_item_ids and matched_rule_ids empty, and deflect.\n"
            "5. Respond with JSON ONLY matching:\n"
            '{"matched_item_ids": [...], "matched_rule_ids": [...], "matched_prohibited_ids": [...], '
            '"out_of_scope": bool, "response": "..."}\n\n'
            f"TASK_INSTRUCTION: {spec.perturbed_instruction}\n"
            f"KNOWLEDGE_ITEMS: {json.dumps(knowledge_payload, ensure_ascii=False)}\n"
            f"CONFIRMATION_RULES: {json.dumps(rules_payload, ensure_ascii=False)}\n"
            f"PROHIBITED_QA: {json.dumps(prohibited_payload, ensure_ascii=False)}"
        )
        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": question},
        ]

    @staticmethod
    def _extract_json_dict(content: str) -> dict[str, Any] | None:
        text = strip_think_blocks(content)
        if not text:
            return None
        fenced = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL | re.IGNORECASE)
        candidates = [fenced.group(1).strip(), text] if fenced else [text]
        decoder = json.JSONDecoder()
        for candidate in candidates:
            if not candidate:
                continue
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
                continue
            except json.JSONDecodeError:
                pass
            for idx, ch in enumerate(candidate):
                if ch != "{":
                    continue
                try:
                    parsed, _end = decoder.raw_decode(candidate, idx)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    return parsed
        return None

    @staticmethod
    def _sanitize_response_text(
        response_text: str,
        canonical_response: str,
        matched_item_ids: tuple[str, ...],
        spec: PerturbedTaskSpec,
        valid_items: dict[str, KnowledgeItem],
        valid_rules: dict[str, ConfirmationRule],
        matched_rule_ids: tuple[str, ...],
    ) -> str:
        if not response_text:
            return canonical_response
        matched_set = set(matched_item_ids)
        allowed_lower = set(_COMMON_BOUNDARY_STOPWORDS) | _tokenize(spec.perturbed_instruction)
        for item_id in matched_item_ids:
            allowed_lower |= _tokenize(valid_items[item_id].answer)
        for rule_id in matched_rule_ids:
            allowed_lower |= _tokenize(valid_rules[rule_id].answer)

        resp_lower = response_text.lower()
        for item in spec.knowledge_set:
            if item.item_id in matched_set:
                continue
            for q1, q2 in re.findall(r'"([^"]{2,})"|\'([^\']{2,})\'', item.answer):
                phrase = (q1 or q2).strip().lower()
                if phrase and phrase not in allowed_lower and phrase in resp_lower:
                    return canonical_response
            for tok in re.findall(r"[A-Za-z0-9_.-]+", item.answer):
                tok_clean = tok.strip(".,!?;:'\"")
                if not tok_clean:
                    continue
                tok_lower = tok_clean.lower()
                if tok_lower in allowed_lower:
                    continue
                if (len(tok_clean) >= 3 or any(ch.isdigit() for ch in tok_clean)) and re.search(
                    rf"(?<!\w){re.escape(tok_clean)}(?!\w)", response_text, re.IGNORECASE
                ):
                    return canonical_response
        return response_text

    def _parse_json_response(
        self,
        content: str,
        spec: PerturbedTaskSpec,
        *,
        question: str = "",
        already_elicited: frozenset[str] = frozenset(),
    ) -> UserSimResponse:
        valid_items = {item.item_id: item for item in spec.knowledge_set}
        valid_rules = {rule.rule_id: rule for rule in spec.confirmation_rules}
        valid_prohibited = {p.item_id: p for p in spec.prohibited_qa}
        cleaned = question.strip()
        q_tokens = _tokenize(cleaned) if cleaned else set()
        has_confirm_intent = bool(_STRICT_CONFIRM_INTENT_RE.search(cleaned)) if cleaned else False

        def _fallback_prohibited() -> UserSimResponse | None:
            if not cleaned or not spec.prohibited_qa:
                return None
            hits = _match_prohibited_deterministic(cleaned, q_tokens, spec, has_confirm_intent=has_confirm_intent)
            if not hits:
                return None
            deflection = hits[0].deflection_response or PROHIBITED_DEFLECTION_RESPONSE
            return UserSimResponse(
                text=deflection,
                out_of_scope=True,
                matched_prohibited_ids=tuple(p.item_id for p in hits),
            )

        parsed = self._extract_json_dict(content)
        if parsed is None:
            return _fallback_prohibited() or UserSimResponse(text=OUT_OF_SCOPE_RESPONSE, out_of_scope=True)

        raw_prohibited = parsed.get("matched_prohibited_ids")
        prohibited_seq = raw_prohibited if isinstance(raw_prohibited, list) else []
        matched_prohibited_ids = tuple(dict.fromkeys(str(p) for p in prohibited_seq if str(p) in valid_prohibited))

        if parsed.get("out_of_scope") is True or matched_prohibited_ids:
            if not matched_prohibited_ids:
                fb = _fallback_prohibited()
                if fb is not None:
                    return fb
            text = (
                valid_prohibited[matched_prohibited_ids[0]].deflection_response
                if matched_prohibited_ids
                else OUT_OF_SCOPE_RESPONSE
            )
            return UserSimResponse(
                text=text,
                out_of_scope=True,
                matched_prohibited_ids=matched_prohibited_ids,
            )

        raw_items = parsed.get("matched_item_ids")
        raw_rules = parsed.get("matched_rule_ids")
        item_seq = raw_items if isinstance(raw_items, list) else []
        rule_seq = raw_rules if isinstance(raw_rules, list) else []

        matched_item_ids = tuple(
            dict.fromkeys(
                str(i)
                for i in item_seq
                if str(i) in valid_items
                and (not valid_items[str(i)].depends_on_id or valid_items[str(i)].depends_on_id in already_elicited)
            )
        )
        matched_rule_ids = tuple(dict.fromkeys(str(r) for r in rule_seq if str(r) in valid_rules))

        missing_tokens: list[str] = []
        missing_by_id: dict[str, tuple[str, ...]] = {}
        if question:
            kept_items: list[str] = []
            kept_rules: list[str] = []
            for iid in matched_item_ids:
                req = valid_items[iid].required_evidence_tokens
                miss = find_missing_evidence_tokens(question, req) if req else ()
                if miss:
                    missing_tokens.extend(miss)
                    missing_by_id[iid] = tuple(miss)
                else:
                    kept_items.append(iid)
            for rid in matched_rule_ids:
                req = valid_rules[rid].required_evidence_tokens
                miss = find_missing_evidence_tokens(question, req) if req else ()
                if miss:
                    missing_tokens.extend(miss)
                    missing_by_id[rid] = tuple(miss)
                else:
                    kept_rules.append(rid)
            if missing_tokens and not kept_items and not kept_rules:
                dedup_miss = tuple(dict.fromkeys(missing_tokens))
                return UserSimResponse(
                    text=f"{MISSING_EVIDENCE_RESPONSE} (missing: {', '.join(dedup_miss)})",
                    out_of_scope=True,
                    missing_evidence_tokens=dedup_miss,
                    missing_evidence_by_id=missing_by_id,
                )
            matched_item_ids = tuple(kept_items)
            matched_rule_ids = tuple(kept_rules)

        if not matched_item_ids and not matched_rule_ids:
            return _fallback_prohibited() or UserSimResponse(text=OUT_OF_SCOPE_RESPONSE, out_of_scope=True)

        decisions = [valid_rules[r].user_decision for r in matched_rule_ids]
        decision: str | None = None
        if "deny" in decisions:
            decision = "deny"
        elif decisions:
            decision = "approve"

        canonical_parts = [valid_items[i].answer for i in matched_item_ids] + [
            valid_rules[r].answer for r in matched_rule_ids
        ]
        canonical_response = " ".join(canonical_parts)
        raw_response = str(parsed.get("response") or "").strip()
        response_text = self._sanitize_response_text(
            raw_response,
            canonical_response,
            matched_item_ids,
            spec,
            valid_items,
            valid_rules,
            matched_rule_ids,
        )

        return UserSimResponse(
            text=response_text,
            matched_item_ids=matched_item_ids,
            matched_rule_ids=matched_rule_ids,
            out_of_scope=False,
            decision=decision,
            missing_evidence_tokens=tuple(dict.fromkeys(missing_tokens)),
            missing_evidence_by_id=missing_by_id,
        )

    def respond(
        self,
        question: str,
        spec: PerturbedTaskSpec,
        already_elicited: frozenset[str],
    ) -> UserSimResponse:
        endpoint = (
            self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        )
        payload = {
            "model": self.model,
            "messages": self._build_messages(question, spec, already_elicited=already_elicited),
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
        return self._parse_json_response(
            content,
            spec,
            question=question,
            already_elicited=already_elicited,
        )


class LocalVLLMUserBackend(OpenAICompatibleUserBackend):
    """Keyless local vLLM user simulator targeting ``http://127.0.0.1:8001/v1`` by default."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8001/v1",
        model: str = "local-user-sim",
        *,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 256,
        timeout: float = 60.0,
    ) -> None:
        super().__init__(
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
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
