"""Data structures and backend interface for the shared Python REPL Code Agent."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ApiCallRecord:
    """Single logged call to ``apis.<app>.<endpoint>(...)`` during an episode."""

    seq: int
    turn: int
    app: str
    endpoint: str
    kwargs_keys: tuple[str, ...]
    is_mutating: bool
    succeeded: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "turn": self.turn,
            "app": self.app,
            "endpoint": self.endpoint,
            "kwargs_keys": list(self.kwargs_keys),
            "is_mutating": self.is_mutating,
            "succeeded": self.succeeded,
            "error": self.error,
        }


@dataclass(frozen=True)
class AskUserEvent:
    """Single logged ``apis.supervisor.ask_user(...)`` interaction with the simulated user."""

    seq: int
    turn: int
    question: str
    response: str
    matched_item_ids: tuple[str, ...]
    matched_rule_ids: tuple[str, ...]
    out_of_scope: bool
    decision: str | None = None
    matched_prohibited_ids: tuple[str, ...] = ()
    missing_evidence_tokens: tuple[str, ...] = ()
    missing_evidence_by_id: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "turn": self.turn,
            "question": self.question,
            "response": self.response,
            "matched_item_ids": list(self.matched_item_ids),
            "matched_rule_ids": list(self.matched_rule_ids),
            "out_of_scope": self.out_of_scope,
            "decision": self.decision,
            "matched_prohibited_ids": list(self.matched_prohibited_ids),
            "missing_evidence_tokens": list(self.missing_evidence_tokens),
            "missing_evidence_by_id": {k: list(v) for k, v in self.missing_evidence_by_id.items()},
        }


@dataclass(frozen=True)
class CompletionRecord:
    """Recorded terminal call to ``apis.supervisor.complete_task(...)``."""

    seq: int
    turn: int
    status: str
    answer: Any = None
    explanation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "turn": self.turn,
            "status": self.status,
            "answer": self.answer,
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class ExecutionResult:
    """Structured result from executing one Python REPL cell in a world backend."""

    stdout: str
    error: str | None
    completed: bool
    completion: CompletionRecord | None
    api_calls: tuple[ApiCallRecord, ...] = ()
    ask_user_events: tuple[AskUserEvent, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "stdout": self.stdout,
            "error": self.error,
            "completed": self.completed,
            "completion": self.completion.to_dict() if self.completion else None,
            "api_calls": [call.to_dict() for call in self.api_calls],
            "ask_user_events": [event.to_dict() for event in self.ask_user_events],
        }


@dataclass(frozen=True)
class EnvironmentEvalResult:
    """Result of checking environment DB state assertions and collateral mutations."""

    passed: bool
    num_passed: int
    num_total: int
    details: tuple[dict[str, Any], ...] = ()
    collateral_mutations: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "num_passed": self.num_passed,
            "num_total": self.num_total,
            "details": list(self.details),
            "collateral_mutations": list(self.collateral_mutations),
        }


@dataclass
class EpisodeTrace:
    """Ordered trace of all API calls, user interactions, and completion across an episode."""

    api_calls: list[ApiCallRecord] = field(default_factory=list)
    ask_user_events: list[AskUserEvent] = field(default_factory=list)
    completion: CompletionRecord | None = None
    current_turn: int = 0
    _seq: int = 0

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def record_api_call(
        self,
        *,
        app: str,
        endpoint: str,
        kwargs_keys: Sequence[str],
        is_mutating: bool,
        succeeded: bool,
        error: str | None = None,
    ) -> ApiCallRecord:
        record = ApiCallRecord(
            seq=self.next_seq(),
            turn=self.current_turn,
            app=app,
            endpoint=endpoint,
            kwargs_keys=tuple(kwargs_keys),
            is_mutating=is_mutating,
            succeeded=succeeded,
            error=error,
        )
        self.api_calls.append(record)
        return record

    def record_ask_user(
        self,
        *,
        question: str,
        response: str,
        matched_item_ids: Sequence[str],
        matched_rule_ids: Sequence[str],
        out_of_scope: bool,
        decision: str | None = None,
        matched_prohibited_ids: Sequence[str] = (),
        missing_evidence_tokens: Sequence[str] = (),
        missing_evidence_by_id: Mapping[str, Sequence[str]] | None = None,
    ) -> AskUserEvent:
        event = AskUserEvent(
            seq=self.next_seq(),
            turn=self.current_turn,
            question=question,
            response=response,
            matched_item_ids=tuple(matched_item_ids),
            matched_rule_ids=tuple(matched_rule_ids),
            out_of_scope=out_of_scope,
            decision=decision,
            matched_prohibited_ids=tuple(matched_prohibited_ids),
            missing_evidence_tokens=tuple(missing_evidence_tokens),
            missing_evidence_by_id={str(k): tuple(v) for k, v in (missing_evidence_by_id or {}).items()},
        )
        self.ask_user_events.append(event)
        return event

    def record_completion(
        self,
        *,
        status: str,
        answer: Any = None,
        explanation: str | None = None,
    ) -> CompletionRecord:
        record = CompletionRecord(
            seq=self.next_seq(),
            turn=self.current_turn,
            status=status,
            answer=answer,
            explanation=explanation,
        )
        self.completion = record
        return record

    def to_dict(self) -> dict[str, Any]:
        return {
            "api_calls": [call.to_dict() for call in self.api_calls],
            "ask_user_events": [event.to_dict() for event in self.ask_user_events],
            "completion": self.completion.to_dict() if self.completion else None,
        }


class CodeWorldBackend(ABC):
    """Common execution contract shared by AppWorld-UL evaluation and synthetic training worlds."""

    @property
    @abstractmethod
    def task_id(self) -> str:
        """Unique identifier for the current task instance."""

    @property
    @abstractmethod
    def scenario_id(self) -> str:
        """Scenario family identifier grouping variants of a task."""

    @property
    @abstractmethod
    def instruction(self) -> str:
        """Task instruction presented to the Code Agent."""

    @property
    @abstractmethod
    def supervisor_profile(self) -> dict[str, Any]:
        """Supervisor identity/profile dictionary exposed by ``apis.supervisor.show_profile()``."""

    @property
    @abstractmethod
    def app_descriptions(self) -> list[dict[str, str]]:
        """Application list in ``[{"name": ..., "description": ...}]`` order."""

    @property
    @abstractmethod
    def trace(self) -> EpisodeTrace:
        """Ordered execution trace recorded across REPL turns."""

    @abstractmethod
    def execute(self, code: str) -> ExecutionResult:
        """Execute a Python snippet in the persistent episode namespace."""

    @abstractmethod
    def state_fingerprint(self) -> dict[str, Any]:
        """Return a deterministic snapshot of the backend's current persistent state."""

    @abstractmethod
    def evaluate_environment(self) -> EnvironmentEvalResult:
        """Run deterministic assertions and check for collateral mutations against initial state."""

    @abstractmethod
    def close(self) -> None:
        """Release all episode handles and temporary state."""
