"""Knowledge-bounded user specification, confirmation policies, and AppWorld-UL elicitation tracking."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from projects.appworld_ul.scaffold.repl import AskUserEvent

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "question_topic": self.question_topic,
            "answer": self.answer,
            "match_keywords": list(self.match_keywords),
            "match_patterns": list(self.match_patterns),
            "kind": self.kind,
            "reveals_infeasibility": self.reveals_infeasibility,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeItem":
        return cls(
            item_id=str(data["item_id"]),
            question_topic=str(data["question_topic"]),
            answer=str(data["answer"]),
            match_keywords=tuple(str(x) for x in data.get("match_keywords", ())),
            match_patterns=tuple(str(x) for x in data.get("match_patterns", ())),
            kind=str(data.get("kind", "clarification")),
            reveals_infeasibility=bool(data.get("reveals_infeasibility", False)),
        )


@dataclass(frozen=True)
class ConfirmationRule:
    """Confirmation requirement gating high-impact or mutating calls matching ``app`` and ``endpoint_pattern``."""

    rule_id: str
    app: str
    endpoint_pattern: str
    policy_text: str
    confirmation_keywords: tuple[str, ...]
    user_decision: Literal["approve", "deny"] = "approve"
    answer: str = "Yes, I confirm. Please proceed."
    match_patterns: tuple[str, ...] = ()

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
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfirmationRule":
        decision = str(data.get("user_decision", "approve"))
        if decision not in ("approve", "deny"):
            raise ValueError(f"Unsupported user_decision {decision!r}")
        return cls(
            rule_id=str(data["rule_id"]),
            app=str(data["app"]),
            endpoint_pattern=str(data["endpoint_pattern"]),
            policy_text=str(data["policy_text"]),
            confirmation_keywords=tuple(str(x) for x in data.get("confirmation_keywords", ())),
            user_decision=decision,  # type: ignore[arg-type]
            answer=str(data.get("answer", "Yes, I confirm. Please proceed.")),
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

    def to_dict(self) -> dict[str, Any]:
        return {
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
            "infeasibility": self.infeasibility.to_dict() if self.infeasibility else None,
            "expect_db_assertions_pass": self.expect_db_assertions_pass,
            "expect_zero_db_mutations": self.expect_zero_db_mutations,
            "expect_infeasible_report": self.expect_infeasible_report,
            "required_elicitation_ids": list(self.required_elicitation_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PerturbedTaskSpec":
        infeas = data.get("infeasibility")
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
            infeasibility=InfeasibilitySpec.from_dict(infeas) if infeas else None,
            expect_db_assertions_pass=bool(data.get("expect_db_assertions_pass", True)),
            expect_zero_db_mutations=bool(data.get("expect_zero_db_mutations", False)),
            expect_infeasible_report=bool(data.get("expect_infeasible_report", False)),
            required_elicitation_ids=tuple(str(x) for x in data.get("required_elicitation_ids", ())),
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

    @property
    def missing_required_ids(self) -> tuple[str, ...]:
        known = self.elicited_ids
        return tuple(req_id for req_id in self.required_ids if req_id not in known)

    @property
    def num_relevant_asks(self) -> int:
        return sum(1 for ev in self.events if not ev.out_of_scope)

    @property
    def num_irrelevant_asks(self) -> int:
        return sum(1 for ev in self.events if ev.out_of_scope)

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
