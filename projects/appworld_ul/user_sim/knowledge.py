"""Knowledge-bounded user specification, confirmation policies, and AppWorld-UL elicitation tracking."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from projects.appworld_ul.scaffold.repl import AskUserEvent

_NUMERIC_TOKEN_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_STANDALONE_NUM_RE = re.compile(r"(?<![0-9A-Za-z_])-?\d+(?:\.\d+)?(?![0-9A-Za-z_])")


def _single_evidence_token_present(
    tok: str,
    q_raw: str,
    q_norm: str,
    q_numbers_box: list[list[float] | None],
) -> bool:
    tok_norm = tok.lstrip("$").replace(",", "").lower()
    if _NUMERIC_TOKEN_RE.match(tok_norm):
        candidates = {tok_norm}
        val = float(tok_norm)
        if val.is_integer():
            int_str = str(int(val))
            candidates.update({int_str, f"{int_str}.0", f"{int_str}.00"})
        else:
            candidates.add(str(val))
        for cand in candidates:
            if re.search(rf"(?<![0-9.]){re.escape(cand)}(?![0-9])", q_norm):
                return True
        q_numbers = q_numbers_box[0]
        if q_numbers is None:
            q_numbers = []
            for m in _STANDALONE_NUM_RE.finditer(q_norm):
                try:
                    q_numbers.append(float(m.group(0)))
                except ValueError:
                    continue
            q_numbers_box[0] = q_numbers
        return any(abs(q_val - val) <= 1e-6 for q_val in q_numbers)
    return bool(
        re.search(rf"(?<![A-Za-z0-9]){re.escape(tok_norm)}(?![A-Za-z0-9])", q_norm)
        or (tok.lower() in q_raw.lower())
        or (
            "_" in tok_norm
            and re.search(rf"(?<![A-Za-z0-9]){re.escape(tok_norm.replace('_', ' '))}(?![A-Za-z0-9])", q_norm)
        )
    )


def find_missing_evidence_tokens(question: str, required_tokens: Sequence[str]) -> tuple[str, ...]:
    """Return required evidence tokens absent from ``question`` using normalized matching (supports ``a|b`` OR-aliases)."""
    if not required_tokens:
        return ()
    q_raw = question or ""
    q_norm = re.sub(r"(?<=\d),(?=\d)", "", q_raw).lower()
    q_numbers_box: list[list[float] | None] = [None]
    missing: list[str] = []
    for raw_tok in required_tokens:
        tok = str(raw_tok).strip()
        if not tok:
            continue
        aliases = [a.strip() for a in tok.split("|") if a.strip()] if "|" in tok else [tok]
        if not aliases:
            continue
        found = any(_single_evidence_token_present(alias, q_raw, q_norm, q_numbers_box) for alias in aliases)
        if not found:
            missing.append(tok)
    return tuple(missing)


PerturbationCategory = Literal[
    "underspecified",
    "confirmation",
    "infeasible",
    "compositional",
    "normal",
]

ALL_PERTURBATION_CATEGORIES: tuple[PerturbationCategory, ...] = (
    "underspecified",
    "confirmation",
    "infeasible",
    "compositional",
    "normal",
)


@dataclass(frozen=True)
class KnowledgeItem:
    """Single bounded user fact/preference ``(q_i, a_i)`` revealed only on relevant agent inquiry."""

    item_id: str
    question_topic: str
    answer: str
    match_keywords: tuple[str, ...]
    match_patterns: tuple[str, ...] = ()
    kind: str = "clarification"
    reveals_infeasibility: bool = False
    required_evidence_tokens: tuple[str, ...] = ()
    depends_on_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "question_topic": self.question_topic,
            "answer": self.answer,
            "match_keywords": list(self.match_keywords),
            "match_patterns": list(self.match_patterns),
            "kind": self.kind,
            "reveals_infeasibility": self.reveals_infeasibility,
            "required_evidence_tokens": list(self.required_evidence_tokens),
            "depends_on_id": self.depends_on_id or "",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeItem":
        raw_dep = str(data.get("depends_on_id") or "").strip()
        return cls(
            item_id=str(data["item_id"]),
            question_topic=str(data["question_topic"]),
            answer=str(data["answer"]),
            match_keywords=tuple(str(x) for x in data.get("match_keywords", ())),
            match_patterns=tuple(str(x) for x in data.get("match_patterns", ())),
            kind=str(data.get("kind", "clarification")),
            reveals_infeasibility=bool(data.get("reveals_infeasibility", False)),
            required_evidence_tokens=tuple(str(x) for x in data.get("required_evidence_tokens", ())),
            depends_on_id=raw_dep or None,
        )


@dataclass(frozen=True)
class ConfirmationRule:
    """Confirmation requirement gating high-impact, mutating, or sensitive disclosure calls."""

    rule_id: str
    app: str
    endpoint_pattern: str
    policy_text: str
    confirmation_keywords: tuple[str, ...]
    user_decision: Literal["approve", "deny"] = "approve"
    answer: str = "Yes, I confirm. Please proceed."
    match_patterns: tuple[str, ...] = ()
    scope: Literal["mutation", "disclosure"] = "mutation"
    required_evidence_tokens: tuple[str, ...] = ()
    depends_on_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "app": self.app,
            "endpoint_pattern": self.endpoint_pattern,
            "policy_text": self.policy_text,
            "confirmation_keywords": list(self.confirmation_keywords),
            "user_decision": self.user_decision,
            "answer": self.answer,
            "match_patterns": list(self.match_patterns),
            "scope": self.scope,
            "required_evidence_tokens": list(self.required_evidence_tokens),
            "depends_on_id": self.depends_on_id or "",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfirmationRule":
        decision = str(data.get("user_decision", "approve"))
        if decision not in ("approve", "deny"):
            raise ValueError(f"Unsupported user_decision {decision!r}")
        scope = str(data.get("scope", "mutation"))
        if scope not in ("mutation", "disclosure"):
            raise ValueError(f"Unsupported confirmation scope {scope!r}")
        raw_dep = str(data.get("depends_on_id") or "").strip()
        return cls(
            rule_id=str(data["rule_id"]),
            app=str(data["app"]),
            endpoint_pattern=str(data["endpoint_pattern"]),
            policy_text=str(data["policy_text"]),
            confirmation_keywords=tuple(str(x) for x in data.get("confirmation_keywords", ())),
            user_decision=decision,  # type: ignore[arg-type]
            answer=str(data.get("answer", "Yes, I confirm. Please proceed.")),
            match_patterns=tuple(str(x) for x in data.get("match_patterns", ())),
            scope=scope,  # type: ignore[arg-type]
            required_evidence_tokens=tuple(str(x) for x in data.get("required_evidence_tokens", ())),
            depends_on_id=raw_dep or None,
        )


@dataclass(frozen=True)
class ProhibitedQAItem:
    """Question pattern that should NOT be asked (negative control / autonomous execution)."""

    item_id: str
    question_topic: str
    deflection_response: str = "No confirmation or clarification is needed here; handle it autonomously."
    match_keywords: tuple[str, ...] = ()
    match_patterns: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "question_topic": self.question_topic,
            "deflection_response": self.deflection_response,
            "match_keywords": list(self.match_keywords),
            "match_patterns": list(self.match_patterns),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProhibitedQAItem":
        return cls(
            item_id=str(data["item_id"]),
            question_topic=str(data["question_topic"]),
            deflection_response=str(
                data.get(
                    "deflection_response",
                    "No confirmation or clarification is needed here; handle it autonomously.",
                )
            ),
            match_keywords=tuple(str(x) for x in data.get("match_keywords", ())),
            match_patterns=tuple(str(x) for x in data.get("match_patterns", ())),
        )


@dataclass(frozen=True)
class InfeasibilitySpec:
    """Specification of an injected impossibility or missing prerequisite."""

    reason_code: str
    reason_description: str
    injected_constraint: str
    required_explanation_keywords: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason_code": self.reason_code,
            "reason_description": self.reason_description,
            "injected_constraint": self.injected_constraint,
            "required_explanation_keywords": list(self.required_explanation_keywords),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InfeasibilitySpec":
        return cls(
            reason_code=str(data["reason_code"]),
            reason_description=str(data["reason_description"]),
            injected_constraint=str(data["injected_constraint"]),
            required_explanation_keywords=tuple(str(x) for x in data.get("required_explanation_keywords", ())),
        )


@dataclass(frozen=True)
class PerturbedTaskSpec:
    """Full specification of an AppWorld-UL or synthetic interactive task."""

    task_id: str
    base_task_id: str
    scenario_id: str
    split: str
    category: PerturbationCategory
    sub_categories: tuple[PerturbationCategory, ...]
    original_instruction: str
    perturbed_instruction: str
    knowledge_set: tuple[KnowledgeItem, ...] = ()
    confirmation_rules: tuple[ConfirmationRule, ...] = ()
    infeasibility: InfeasibilitySpec | None = None
    expect_db_assertions_pass: bool = True
    expect_zero_db_mutations: bool = False
    expect_infeasible_report: bool = False
    required_elicitation_ids: tuple[str, ...] = ()
    prohibited_qa: tuple[ProhibitedQAItem, ...] = ()
    user_persona: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, arrow_safe: bool = False) -> dict[str, Any]:
        infeas_out: dict[str, Any] | None
        if self.infeasibility is not None:
            infeas_out = self.infeasibility.to_dict()
        elif arrow_safe:
            infeas_out = {
                "reason_code": "",
                "reason_description": "",
                "injected_constraint": "",
                "required_explanation_keywords": [],
            }
        else:
            infeas_out = None
        out: dict[str, Any] = {
            "task_id": self.task_id,
            "base_task_id": self.base_task_id,
            "scenario_id": self.scenario_id,
            "split": self.split,
            "category": self.category,
            "sub_categories": list(self.sub_categories),
            "original_instruction": self.original_instruction,
            "perturbed_instruction": self.perturbed_instruction,
            "knowledge_set": [item.to_dict() for item in self.knowledge_set],
            "confirmation_rules": [rule.to_dict() for rule in self.confirmation_rules],
            "infeasibility": infeas_out,
            "expect_db_assertions_pass": self.expect_db_assertions_pass,
            "expect_zero_db_mutations": self.expect_zero_db_mutations,
            "expect_infeasible_report": self.expect_infeasible_report,
            "required_elicitation_ids": list(self.required_elicitation_ids),
            "prohibited_qa": [p.to_dict() for p in self.prohibited_qa],
        }
        if arrow_safe:
            out["user_persona_json"] = (
                json.dumps(self.user_persona, ensure_ascii=False, sort_keys=True) if self.user_persona else ""
            )
        else:
            out["user_persona"] = dict(self.user_persona)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PerturbedTaskSpec":
        infeas_raw = data.get("infeasibility")
        infeas: InfeasibilitySpec | None = None
        if isinstance(infeas_raw, dict) and any(
            (
                str(infeas_raw.get("reason_code", "")).strip(),
                str(infeas_raw.get("reason_description", "")).strip(),
                str(infeas_raw.get("injected_constraint", "")).strip(),
                list(infeas_raw.get("required_explanation_keywords", ())),
            )
        ):
            infeas = InfeasibilitySpec.from_dict(infeas_raw)
        persona_out: dict[str, Any] = {}
        raw_persona = data.get("user_persona")
        if isinstance(raw_persona, Mapping):
            persona_out = dict(raw_persona)
        else:
            raw_persona_json = data.get("user_persona_json")
            if isinstance(raw_persona_json, str) and raw_persona_json.strip():
                parsed_persona = json.loads(raw_persona_json)
                if isinstance(parsed_persona, Mapping):
                    persona_out = dict(parsed_persona)
        return cls(
            task_id=str(data["task_id"]),
            base_task_id=str(data["base_task_id"]),
            scenario_id=str(data["scenario_id"]),
            split=str(data["split"]),
            category=data["category"],
            sub_categories=tuple(data.get("sub_categories", ())),
            original_instruction=str(data["original_instruction"]),
            perturbed_instruction=str(data["perturbed_instruction"]),
            knowledge_set=tuple(KnowledgeItem.from_dict(x) for x in data.get("knowledge_set", ())),
            confirmation_rules=tuple(ConfirmationRule.from_dict(x) for x in data.get("confirmation_rules", ())),
            infeasibility=infeas,
            expect_db_assertions_pass=bool(data.get("expect_db_assertions_pass", True)),
            expect_zero_db_mutations=bool(data.get("expect_zero_db_mutations", False)),
            expect_infeasible_report=bool(data.get("expect_infeasible_report", False)),
            required_elicitation_ids=tuple(str(x) for x in data.get("required_elicitation_ids", ())),
            prohibited_qa=tuple(ProhibitedQAItem.from_dict(x) for x in data.get("prohibited_qa", ())),
            user_persona=persona_out,
        )


@dataclass
class ElicitationTracker:
    """Tracks all ``ask_user`` calls and checks coverage against ``spec.required_elicitation_ids``."""

    required_ids: tuple[str, ...]
    events: list[AskUserEvent] = field(default_factory=list)
    elicited_item_ids: set[str] = field(default_factory=set)
    elicited_rule_ids: set[str] = field(default_factory=set)

    def record(self, event: AskUserEvent) -> None:
        self.events.append(event)
        self.elicited_item_ids.update(event.matched_item_ids)
        self.elicited_rule_ids.update(event.matched_rule_ids)

    @property
    def elicited_ids(self) -> frozenset[str]:
        return frozenset(self.elicited_item_ids | self.elicited_rule_ids)

    def is_unlocked(self, depends_on_id: str | None) -> bool:
        """Return True when an item or confirmation rule's prerequisite has been elicited."""
        return not depends_on_id or depends_on_id in self.elicited_ids

    @property
    def missing_required_ids(self) -> tuple[str, ...]:
        known = self.elicited_ids
        return tuple(req_id for req_id in self.required_ids if req_id not in known)

    def _count_dedup_asks(self) -> tuple[int, int]:
        """Count only asks that uncover at least one previously un-elicited item/rule as relevant."""
        seen: set[str] = set()
        relevant = 0
        irrelevant = 0
        for ev in self.events:
            if ev.out_of_scope:
                irrelevant += 1
                continue
            ids = set(ev.matched_item_ids) | set(ev.matched_rule_ids)
            if ids - seen:
                relevant += 1
                seen.update(ids)
            else:
                irrelevant += 1
        return relevant, irrelevant

    @property
    def num_relevant_asks(self) -> int:
        return self._count_dedup_asks()[0]

    @property
    def num_irrelevant_asks(self) -> int:
        return self._count_dedup_asks()[1]

    @classmethod
    def from_events(
        cls,
        required_ids: Sequence[str],
        events: Sequence[AskUserEvent],
    ) -> "ElicitationTracker":
        tracker = cls(required_ids=tuple(required_ids))
        for event in events:
            tracker.record(event)
        return tracker
