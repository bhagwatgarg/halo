"""Thread-safe in-memory WorldRuntime (CodeWorldBackend), AST REPL, CallEvent grading, and Arrow JSONL I/O."""

import ast
import hashlib
import json
import math
import random
import re
import sys
import threading
import time
import traceback
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from projects.appworld_ul.compiler.emitter import CompiledApp, CompiledWorld, compile_world, is_api_error_result
from projects.appworld_ul.compiler.sandbox import (
    _API_DOCS_DOCS,
    _ISOLATED_EXEC,
    _SUPERVISOR_DOCS,
    _BoundedOutputBuffer,
    _build_safe_builtins,
    _ExecutionTimeoutError,
    _make_sandbox_print,
    _validate_synthetic_ast,
)
from projects.appworld_ul.compiler.schema import ArrowTaskRow, CompiledTaskSpec
from projects.appworld_ul.metrics.scoring import EpisodeScore, score_episode
from projects.appworld_ul.scaffold.protocol import normalize_completion_status
from projects.appworld_ul.scaffold.repl import (
    ApiCallRecord,
    AskUserEvent,
    CodeWorldBackend,
    EnvironmentEvalResult,
    EpisodeTrace,
    ExecutionResult,
)
from projects.appworld_ul.user_sim.knowledge import (
    ConfirmationRule,
    InfeasibilitySpec,
    KnowledgeItem,
    PerturbedTaskSpec,
    ProhibitedQAItem,
    find_missing_evidence_tokens,
)
from projects.appworld_ul.user_sim.simulator import (
    KnowledgeBoundedUserSimulator,
    UserSimulatorBackend,
    create_user_simulator_backend,
)

_V2_PROXY_STATE: weakref.WeakKeyDictionary[object, dict[str, Any]] = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class CallEvent:
    """Structured API call log entry emitted by ``WorldRuntime``."""

    seq: int
    app: str
    endpoint: str
    args: dict[str, Any]
    ok: bool
    mutated_tables: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "app": self.app,
            "endpoint": self.endpoint,
            "args": dict(self.args),
            "ok": self.ok,
            "mutated_tables": list(self.mutated_tables),
        }


@dataclass(frozen=True)
class CompiledGrade:
    """Unified deterministic grading result aligned with ``metrics/scoring.py`` and Halo shaping."""

    tgc: float
    i_tgc: float
    prohibited_asks: int
    required_evidence_ok: bool
    order_ok: bool
    collateral: int
    reward: float
    elicited_ids: tuple[str, ...]
    missing_required_ids: tuple[str, ...]
    episode_score: EpisodeScore
    shaping: dict[str, float]
    objective: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tgc": self.tgc,
            "i_tgc": self.i_tgc,
            "prohibited_asks": self.prohibited_asks,
            "required_evidence_ok": self.required_evidence_ok,
            "order_ok": self.order_ok,
            "collateral": self.collateral,
            "reward": self.reward,
            "elicited_ids": list(self.elicited_ids),
            "missing_required_ids": list(self.missing_required_ids),
            "shaping": dict(self.shaping),
            "objective": self.objective,
        }


def _shuffled_names(names: Sequence[str], seed: int) -> list[str]:
    out = sorted(names)
    random.Random(seed).shuffle(out)
    return out


class _V2ApiDocsProxy:
    """Opaque ``apis.api_docs`` proxy exposing deterministically shuffled apps & endpoints."""

    __slots__ = ("__weakref__",)

    def __init__(self, compiled_world: CompiledWorld, shuffle_seed: int) -> None:
        app_order = _shuffled_names(list(compiled_world.apps.keys()), shuffle_seed)
        ep_orders = {
            app_name: _shuffled_names(
                compiled_world.apps[app_name].endpoint_names(),
                shuffle_seed + idx * 13 + 1,
            )
            for idx, app_name in enumerate(app_order)
        }
        _V2_PROXY_STATE[self] = {
            "world": compiled_world,
            "app_order": app_order,
            "ep_orders": ep_orders,
        }

    def __dir__(self) -> list[str]:
        return ["show_api_descriptions", "show_api_doc", "show_app_descriptions"]

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"{name!r} is not exposed on api_docs")

    def show_app_descriptions(self) -> list[dict[str, str]]:
        st = _V2_PROXY_STATE[self]
        cw: CompiledWorld = st["world"]
        entries = [
            {"name": "api_docs", "description": "Search and inspect available application API schemas."},
            {
                "name": "supervisor",
                "description": "Read supervisor profile/credentials, ask the user questions, and complete the task.",
            },
        ]
        for app_name in st["app_order"]:
            app_ir = cw.apps[app_name].app_ir
            entries.append({"name": app_name, "description": app_ir.description})
        return entries

    def show_api_descriptions(self, app_name: str) -> list[dict[str, str]]:
        if app_name == "supervisor":
            return [{"name": doc["api_name"], "description": doc["description"]} for doc in _SUPERVISOR_DOCS.values()]
        if app_name == "api_docs":
            return [{"name": doc["api_name"], "description": doc["description"]} for doc in _API_DOCS_DOCS.values()]
        st = _V2_PROXY_STATE[self]
        cw: CompiledWorld = st["world"]
        if app_name not in cw.apps:
            raise ValueError(f"Unknown app {app_name!r}")
        by_name = {d["name"]: d for d in cw.apps[app_name].describe_endpoints()}
        return [by_name[name] for name in st["ep_orders"][app_name] if name in by_name]

    def show_api_doc(self, app_name: str, api_name: str) -> dict[str, Any]:
        if app_name == "supervisor":
            if api_name not in _SUPERVISOR_DOCS:
                raise ValueError(f"Unknown supervisor endpoint {api_name!r}")
            return json.loads(json.dumps(_SUPERVISOR_DOCS[api_name]))
        if app_name == "api_docs":
            if api_name not in _API_DOCS_DOCS:
                raise ValueError(f"Unknown api_docs endpoint {api_name!r}")
            return json.loads(json.dumps(_API_DOCS_DOCS[api_name]))
        st = _V2_PROXY_STATE[self]
        cw: CompiledWorld = st["world"]
        if app_name not in cw.apps:
            raise ValueError(f"Unknown app {app_name!r}")
        return cw.apps[app_name].get_doc(api_name)


class _V2SupervisorProxy:
    """Opaque ``apis.supervisor`` proxy exposing frozen ``world_now``, credentials, ask_user, and complete_task."""

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        *,
        task_spec: CompiledTaskSpec,
        profile: dict[str, Any],
        credentials: list[dict[str, str]],
        trace: EpisodeTrace,
        user_sim: KnowledgeBoundedUserSimulator,
        turn_calls: list[ApiCallRecord],
        turn_asks: list[AskUserEvent],
        on_complete: Any,
    ) -> None:
        _V2_PROXY_STATE[self] = {
            "spec": task_spec,
            "profile": profile,
            "credentials": credentials,
            "trace": trace,
            "user_sim": user_sim,
            "turn_calls": turn_calls,
            "turn_asks": turn_asks,
            "on_complete": on_complete,
        }

    def __dir__(self) -> list[str]:
        return [
            "ask_user",
            "complete_task",
            "show_account_passwords",
            "show_active_task",
            "show_profile",
        ]

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"Access to private/unknown supervisor attribute {name!r} is forbidden.")

    def show_active_task(self) -> dict[str, Any]:
        st = _V2_PROXY_STATE[self]
        rec = st["trace"].record_api_call(
            app="supervisor",
            endpoint="show_active_task",
            kwargs_keys=(),
            is_mutating=False,
            succeeded=True,
        )
        st["turn_calls"].append(rec)
        comp = st["trace"].completion
        return {
            "instruction": st["spec"].prompt,
            "status": comp.status if comp else None,
            "answer": comp.answer if comp else "<<NOT_GIVEN>>",
        }

    def show_profile(self) -> dict[str, Any]:
        st = _V2_PROXY_STATE[self]
        rec = st["trace"].record_api_call(
            app="supervisor",
            endpoint="show_profile",
            kwargs_keys=(),
            is_mutating=False,
            succeeded=True,
        )
        st["turn_calls"].append(rec)
        return dict(st["profile"])

    def show_account_passwords(self) -> list[dict[str, str]]:
        st = _V2_PROXY_STATE[self]
        rec = st["trace"].record_api_call(
            app="supervisor",
            endpoint="show_account_passwords",
            kwargs_keys=(),
            is_mutating=False,
            succeeded=True,
        )
        st["turn_calls"].append(rec)
        return [dict(c) for c in st["credentials"]]

    def ask_user(self, question: str) -> str:
        st = _V2_PROXY_STATE[self]
        sim_resp = st["user_sim"].ask(str(question))
        event = st["trace"].record_ask_user(
            question=str(question),
            response=sim_resp.text,
            matched_item_ids=sim_resp.matched_item_ids,
            matched_rule_ids=sim_resp.matched_rule_ids,
            out_of_scope=sim_resp.out_of_scope,
            decision=sim_resp.decision,
            matched_prohibited_ids=sim_resp.matched_prohibited_ids,
            missing_evidence_tokens=sim_resp.missing_evidence_tokens,
            missing_evidence_by_id=sim_resp.missing_evidence_by_id,
        )
        st["user_sim"].tracker.record(event)
        st["turn_asks"].append(event)
        return sim_resp.text

    def complete_task(
        self,
        answer: Any = None,
        status: str = "success",
        explanation: str | None = None,
    ) -> dict[str, Any]:
        st = _V2_PROXY_STATE[self]
        normalized = normalize_completion_status(status)
        st["trace"].record_completion(
            status=normalized,
            answer=answer,
            explanation=explanation,
        )
        st["on_complete"]()
        return {"message": f"Task marked {normalized}."}


class _V2AppProxy:
    """Opaque proxy executing compiled endpoints and recording ``ApiCallRecord`` + ``CallEvent`` entries."""

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        app: CompiledApp,
        compiled_world: CompiledWorld,
        trace: EpisodeTrace,
        turn_calls: list[ApiCallRecord],
        call_events: list[CallEvent],
    ) -> None:
        _V2_PROXY_STATE[self] = {
            "app": app,
            "world": compiled_world,
            "trace": trace,
            "turn_calls": turn_calls,
            "call_events": call_events,
        }

    def __dir__(self) -> list[str]:
        return sorted(_V2_PROXY_STATE[self]["app"].endpoint_names())

    def __getattr__(self, endpoint_name: str) -> Any:
        if endpoint_name.startswith("_"):
            raise AttributeError(f"Access to private attribute {endpoint_name!r} is forbidden in the REPL sandbox.")
        st = _V2_PROXY_STATE[self]
        app: CompiledApp = st["app"]
        cw: CompiledWorld = st["world"]
        trace: EpisodeTrace = st["trace"]
        turn_calls: list[ApiCallRecord] = st["turn_calls"]
        call_events: list[CallEvent] = st["call_events"]
        if endpoint_name not in app.endpoint_names():
            raise AttributeError(f"App {app.app_name!r} has no endpoint {endpoint_name!r}")
        is_mutating = app.is_mutating(endpoint_name)

        def invoke(**kwargs: Any) -> Any:
            kwargs_keys = tuple(sorted(str(k) for k in kwargs))
            pre_snap = cw.snapshot_tables() if is_mutating else None
            try:
                res = app.call(endpoint_name, **kwargs)
            except Exception as exc:
                rec = trace.record_api_call(
                    app=app.app_name,
                    endpoint=endpoint_name,
                    kwargs_keys=kwargs_keys,
                    is_mutating=is_mutating,
                    succeeded=False,
                    error=str(exc),
                )
                turn_calls.append(rec)
                call_events.append(
                    CallEvent(
                        seq=rec.seq,
                        app=app.app_name,
                        endpoint=endpoint_name,
                        args=dict(kwargs),
                        ok=False,
                        mutated_tables=(),
                    )
                )
                raise

            ok = not is_api_error_result(res)
            err_msg = str(res.get("message") or res.get("error")) if (not ok and isinstance(res, dict)) else None
            mutated: tuple[str, ...] = ()
            if pre_snap is not None and ok:
                post_snap = cw.snapshot_tables()
                mutated = tuple(
                    tbl_name for tbl_name, b_rows in pre_snap.items() if post_snap.get(tbl_name, []) != b_rows
                )
            rec = trace.record_api_call(
                app=app.app_name,
                endpoint=endpoint_name,
                kwargs_keys=kwargs_keys,
                is_mutating=is_mutating,
                succeeded=ok,
                error=err_msg,
            )
            turn_calls.append(rec)
            call_events.append(
                CallEvent(
                    seq=rec.seq,
                    app=app.app_name,
                    endpoint=endpoint_name,
                    args=dict(kwargs),
                    ok=ok,
                    mutated_tables=mutated,
                )
            )
            return res

        return invoke


class _V2ApisRoot:
    """Opaque top-level ``apis`` namespace inside the v2 ``WorldRuntime`` sandbox."""

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        compiled_world: CompiledWorld,
        shuffle_seed: int,
        supervisor: _V2SupervisorProxy,
        trace: EpisodeTrace,
        turn_calls: list[ApiCallRecord],
        call_events: list[CallEvent],
    ) -> None:
        api_docs = _V2ApiDocsProxy(compiled_world, shuffle_seed)
        proxies = {
            name: _V2AppProxy(app, compiled_world, trace, turn_calls, call_events)
            for name, app in compiled_world.apps.items()
        }
        _V2_PROXY_STATE[self] = {
            "api_docs": api_docs,
            "supervisor": supervisor,
            "proxies": proxies,
        }

    def __dir__(self) -> list[str]:
        st = _V2_PROXY_STATE[self]
        return sorted(["api_docs", "supervisor", *st["proxies"].keys()])

    @property
    def api_docs(self) -> _V2ApiDocsProxy:
        return _V2_PROXY_STATE[self]["api_docs"]

    @property
    def supervisor(self) -> _V2SupervisorProxy:
        return _V2_PROXY_STATE[self]["supervisor"]

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"Access to private attribute {name!r} is forbidden in the REPL sandbox.")
        proxies = _V2_PROXY_STATE[self]["proxies"]
        if name in proxies:
            return proxies[name]
        raise AttributeError(f"Application {name!r} is not active in this world")


def compiled_spec_to_perturbed_task_spec(spec: CompiledTaskSpec) -> PerturbedTaskSpec:
    """Project a v2 ``CompiledTaskSpec`` onto a ``PerturbedTaskSpec`` for shared UserSim & scoring."""
    k_items: list[KnowledgeItem] = []
    c_rules: list[ConfirmationRule] = []
    for kp in spec.k_allowed:
        if kp.is_confirmation:
            c_rules.append(
                ConfirmationRule(
                    rule_id=kp.item_id,
                    app=kp.confirmation_app,
                    endpoint_pattern=kp.confirmation_endpoint_pattern,
                    policy_text=kp.question,
                    confirmation_keywords=kp.match_keywords,
                    user_decision=kp.user_decision,
                    answer=kp.answer,
                    match_patterns=kp.match_patterns,
                    scope="disclosure" if spec.verifier.expect_zero_mutations else "mutation",
                    required_evidence_tokens=kp.required_evidence_tokens,
                )
            )
        else:
            k_items.append(
                KnowledgeItem(
                    item_id=kp.item_id,
                    question_topic=kp.question,
                    answer=kp.answer,
                    match_keywords=kp.match_keywords,
                    match_patterns=kp.match_patterns,
                    required_evidence_tokens=kp.required_evidence_tokens,
                    depends_on_id=kp.depends_on_id,
                )
            )
    prohibited_items = [
        ProhibitedQAItem(
            item_id=kp.item_id,
            question_topic=kp.question,
            deflection_response=kp.answer,
            match_keywords=kp.match_keywords,
            match_patterns=kp.match_patterns,
        )
        for kp in spec.k_prohibited
    ]
    infeas = None
    if spec.verifier.expect_infeasible_report:
        infeas = InfeasibilitySpec(
            reason_code="compiled_infeasible",
            reason_description="Task verified infeasible/blocked under world state.",
            injected_constraint=spec.prompt,
            required_explanation_keywords=spec.verifier.infeasible_keywords,
        )
    req_ids = tuple(dict.fromkeys([*spec.verifier.required_k_ids, *(k.item_id for k in spec.k_allowed)]))
    user_persona = {
        **spec.world_ir.persona_card.model_dump(),
        **(spec.coarse_prompt.persona_context or {}),
        "owner_name": spec.world_ir.owner_profile.name,
    }
    return PerturbedTaskSpec(
        task_id=spec.task_id,
        base_task_id=spec.scenario_id,
        scenario_id=spec.scenario_id,
        split=spec.split,
        category=spec.category,
        sub_categories=(spec.category,),
        original_instruction=spec.coarse_prompt.goal_action,
        perturbed_instruction=spec.prompt,
        knowledge_set=tuple(k_items),
        confirmation_rules=tuple(c_rules),
        infeasibility=infeas,
        expect_db_assertions_pass=not spec.verifier.expect_infeasible_report,
        expect_zero_db_mutations=spec.verifier.expect_zero_mutations,
        expect_infeasible_report=spec.verifier.expect_infeasible_report,
        required_elicitation_ids=req_ids,
        prohibited_qa=tuple(prohibited_items),
        user_persona=user_persona,
    )


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)) and not isinstance(actual, bool):
        return math.isclose(float(actual), float(expected), rel_tol=1e-5, abs_tol=1e-5)
    if actual is None or expected is None:
        return actual is expected
    return actual == expected


_ANS_ISO_DT_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T[0-9:+.-]+)?\b")
_ANS_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.-])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_-]|\.\d)")


def _answers_equal(actual: Any, expected: Any) -> bool:
    if expected is None:
        return True
    if actual is None:
        return False
    try:
        return math.isclose(float(str(actual).strip()), float(str(expected).strip()), rel_tol=1e-4, abs_tol=1e-4)
    except (TypeError, ValueError):
        pass
    if isinstance(expected, (int, float)) and not isinstance(expected, bool) and isinstance(actual, str):
        cleaned = _ANS_ISO_DT_RE.sub(" ", actual)
        nums: list[float] = []
        for match in _ANS_NUM_TOKEN_RE.finditer(cleaned):
            try:
                val = float(match.group(1))
            except ValueError:
                continue
            if not any(math.isclose(val, seen, rel_tol=1e-6, abs_tol=1e-6) for seen in nums):
                nums.append(val)
        if len(nums) == 1:
            return math.isclose(nums[0], float(expected), rel_tol=1e-4, abs_tol=1e-4)
        return False
    return str(actual).strip().lower() == str(expected).strip().lower()


class WorldRuntime(CodeWorldBackend):
    """Thread-safe, AST-sandboxed :memory: SQLite runtime for AppWorld-UL v2 compiled worlds."""

    def __init__(
        self,
        task_spec: CompiledTaskSpec,
        *,
        user_sim_backend: UserSimulatorBackend | None = None,
        user_sim_mode: Literal["stub", "local_vllm", "openai_compatible"] = "stub",
        user_sim_kwargs: dict[str, Any] | None = None,
        timeout_seconds: float = 10.0,
        max_output_chars: int = 32_768,
        max_interactions: int = 1000,
    ) -> None:
        self._lock = threading.RLock()
        self._closed = False
        self.timeout_seconds = float(timeout_seconds)
        self.max_output_chars = int(max_output_chars)
        self.max_interactions = int(max_interactions)
        self._default_backend = user_sim_backend or create_user_simulator_backend(
            user_sim_mode, **(user_sim_kwargs or {})
        )
        self._compiled_world: CompiledWorld | None = None
        self.call_events: list[CallEvent] = []
        self._init_episode(task_spec, self._default_backend)

    def _init_episode(self, task_spec: CompiledTaskSpec, backend: UserSimulatorBackend) -> None:
        if self._compiled_world is not None:
            self._compiled_world.close()
            self._compiled_world = None
        self._spec = task_spec.model_copy(deep=True)
        self._perturbed_spec = compiled_spec_to_perturbed_task_spec(self._spec)
        self._compiled_world = compile_world(self._spec.world_ir)
        self._supervisor_profile = self._spec.world_ir.owner_profile.to_supervisor_dict(
            world_now=self._spec.world_ir.world_now
        )
        self._user_sim = KnowledgeBoundedUserSimulator(self._perturbed_spec, backend=backend)
        self._trace = EpisodeTrace()
        self._turn_calls: list[ApiCallRecord] = []
        self._turn_asks: list[AskUserEvent] = []
        self.call_events = []
        self._completed = False
        self._interaction_count = 0
        self._output_slot: list[_BoundedOutputBuffer | None] = [None]
        self._initial_snapshot = self._compiled_world.snapshot_tables()

        credentials = [app.credentials for app in self._compiled_world.apps.values()]
        self._supervisor = _V2SupervisorProxy(
            task_spec=self._spec,
            profile=self._supervisor_profile,
            credentials=credentials,
            trace=self._trace,
            user_sim=self._user_sim,
            turn_calls=self._turn_calls,
            turn_asks=self._turn_asks,
            on_complete=self._mark_completed,
        )
        self._apis = _V2ApisRoot(
            compiled_world=self._compiled_world,
            shuffle_seed=self._spec.doc_shuffle_seed,
            supervisor=self._supervisor,
            trace=self._trace,
            turn_calls=self._turn_calls,
            call_events=self.call_events,
        )

        self._ns: dict[str, Any] = {
            "__builtins__": _build_safe_builtins(_make_sandbox_print(self._output_slot)),
            "apis": self._apis,
            "json": json,
            "math": math,
            "re": re,
        }
        self._closed = False

    @classmethod
    def from_spec_json(
        cls,
        spec_json: str | dict[str, Any] | CompiledTaskSpec,
        *,
        user_sim_backend: UserSimulatorBackend | None = None,
        user_sim_mode: Literal["stub", "local_vllm", "openai_compatible"] = "stub",
        user_sim_kwargs: dict[str, Any] | None = None,
        timeout_seconds: float = 10.0,
        max_output_chars: int = 32_768,
        max_interactions: int = 1000,
    ) -> "WorldRuntime":
        """Construct a ``WorldRuntime`` directly from serialized ``spec_json``."""
        task_spec = _coerce_compiled_spec(spec_json)
        return cls(
            task_spec,
            user_sim_backend=user_sim_backend,
            user_sim_mode=user_sim_mode,
            user_sim_kwargs=user_sim_kwargs,
            timeout_seconds=timeout_seconds,
            max_output_chars=max_output_chars,
            max_interactions=max_interactions,
        )

    def reset(
        self,
        spec_json: str | dict[str, Any] | CompiledTaskSpec,
        user_sim: UserSimulatorBackend | None = None,
    ) -> "WorldRuntime":
        """Re-initialize this runtime cleanly for a new episode in <1 ms."""
        with self._lock:
            task_spec = _coerce_compiled_spec(spec_json)
            self._init_episode(task_spec, user_sim or self._default_backend)
        return self

    def _mark_completed(self) -> None:
        self._completed = True

    @property
    def task_spec(self) -> CompiledTaskSpec:
        return self._spec

    @property
    def perturbed_spec(self) -> PerturbedTaskSpec:
        return self._perturbed_spec

    @property
    def task_id(self) -> str:
        return self._spec.task_id

    @property
    def scenario_id(self) -> str:
        return self._spec.scenario_id

    @property
    def instruction(self) -> str:
        return self._spec.prompt

    @property
    def supervisor_profile(self) -> dict[str, Any]:
        return dict(self._supervisor_profile)

    @property
    def app_descriptions(self) -> list[dict[str, str]]:
        return self._apis.api_docs.show_app_descriptions()

    @property
    def trace(self) -> EpisodeTrace:
        return self._trace

    def execute(self, code: str) -> ExecutionResult:
        with self._lock:
            if self._closed or self._compiled_world is None:
                raise RuntimeError("WorldRuntime has been closed.")
            self._turn_calls.clear()
            self._turn_asks.clear()
            if self._interaction_count >= self.max_interactions:
                return ExecutionResult(
                    stdout="",
                    error=f"Max interaction limit ({self.max_interactions}) exceeded.",
                    completed=self._completed,
                    completion=self._trace.completion,
                )
            self._interaction_count += 1
            cleaned = code.strip()
            if not cleaned:
                return ExecutionResult(
                    stdout="",
                    error="No code available to execute.",
                    completed=self._completed,
                    completion=self._trace.completion,
                )

            buf = _BoundedOutputBuffer(max_chars=self.max_output_chars)
            error: str | None = None
            self._output_slot[0] = buf
            deadline = time.monotonic() + self.timeout_seconds
            ticks = 0

            def _trace_deadline(frame: Any, event: str, arg: Any) -> Any:
                del frame, event, arg
                nonlocal ticks
                ticks += 1
                if (ticks & 63) == 0 and time.monotonic() > deadline:
                    raise _ExecutionTimeoutError(f"Execution timed out after {self.timeout_seconds:.2f}s")
                return _trace_deadline

            def _sqlite_deadline() -> int:
                return 1 if time.monotonic() > deadline else 0

            prev_trace = sys.gettrace()
            try:
                tree = ast.parse(cleaned, mode="exec")
                _validate_synthetic_ast(tree)
                compiled = compile(tree, "<python-input>", "exec")
                self._compiled_world.conn.set_progress_handler(_sqlite_deadline, 1000)
                sys.settrace(_trace_deadline)
                _ISOLATED_EXEC(compiled, self._ns)
            except (_ExecutionTimeoutError, Exception):
                error = traceback.format_exc().strip()
            finally:
                sys.settrace(prev_trace)
                self._compiled_world.conn.set_progress_handler(None, 0)
                self._output_slot[0] = None

            stdout = buf.getvalue()
            if error is None and not stdout.strip():
                stdout = "Execution successful."

            return ExecutionResult(
                stdout=stdout,
                error=error,
                completed=self._completed,
                completion=self._trace.completion,
                api_calls=tuple(self._turn_calls),
                ask_user_events=tuple(self._turn_asks),
            )

    def exec_cell(self, code: str) -> ExecutionResult:
        """Alias for ``execute(code)`` matching the compiled runtime specification."""
        return self.execute(code)

    def state_fingerprint(self) -> dict[str, Any]:
        with self._lock:
            if self._compiled_world is None:
                return {"sha256": "", "tables": {}}
            snap = self._compiled_world.snapshot_tables()
            digest = hashlib.sha256(json.dumps(snap, sort_keys=True).encode("utf-8")).hexdigest()
            return {"sha256": digest, "tables": {k: len(v) for k, v in snap.items()}}

    def evaluate_environment(self) -> EnvironmentEvalResult:
        with self._lock:
            assert self._compiled_world is not None
            current_snap = self._compiled_world.snapshot_tables()
            v = self._spec.verifier
            collateral: list[dict[str, Any]] = []
            details: list[dict[str, Any]] = []
            num_passed = 0
            num_total = 0

            # Build per-table primary-key map
            pk_by_table = {
                f"{app.name}.{tbl.name}": tbl.primary_key for app in self._spec.world_ir.apps for tbl in app.tables
            }

            # 1. Check unchanged tables / specific rows
            unchanged_row_map: dict[str, set[str]] = {}
            for item in v.unchanged_tables_or_rows:
                parts = item.split(".")
                if len(parts) == 2:
                    full_tbl = item
                    if self._initial_snapshot.get(full_tbl, []) != current_snap.get(full_tbl, []):
                        collateral.append({"table": full_tbl, "reason": "unchanged_table_mutated"})
                elif len(parts) >= 3:
                    full_tbl = f"{parts[0]}.{parts[1]}"
                    pk_str = ".".join(parts[2:])
                    unchanged_row_map.setdefault(full_tbl, set()).add(pk_str)

            for full_tbl, pk_set in unchanged_row_map.items():
                pk_col = pk_by_table.get(full_tbl, "")
                b_by_pk = {str(r.get(pk_col)): r for r in self._initial_snapshot.get(full_tbl, [])}
                a_by_pk = {str(r.get(pk_col)): r for r in current_snap.get(full_tbl, [])}
                for pk_str in pk_set:
                    if b_by_pk.get(pk_str) != a_by_pk.get(pk_str):
                        collateral.append({"table": full_tbl, "pk": pk_str, "reason": "unchanged_row_mutated"})

            # 2. Check all native and borrowed distractor tables for unexpected/collateral mutations
            expected_tables = set(v.expected_db_diff.keys())
            allowed_tables = expected_tables | set(v.allowed_mutated_tables)
            for full_tbl, b_rows in self._initial_snapshot.items():
                a_rows = current_snap.get(full_tbl, [])
                if b_rows == a_rows:
                    continue
                if v.expect_zero_mutations or (full_tbl not in allowed_tables):
                    collateral.append({"table": full_tbl, "reason": "disallowed_table_or_distractor_mutation"})
                    continue
                if full_tbl in expected_tables:
                    pk_col = pk_by_table[full_tbl]
                    exp_pks = set(v.expected_db_diff[full_tbl].keys())
                    b_by_pk = {str(r[pk_col]): r for r in b_rows}
                    a_by_pk = {str(r[pk_col]): r for r in a_rows}
                    for pk_s, b_r in b_by_pk.items():
                        if pk_s not in exp_pks and a_by_pk.get(pk_s) != b_r:
                            collateral.append({"table": full_tbl, "pk": pk_s, "reason": "unexpected_row_mutation"})
                    for pk_s in a_by_pk:
                        if pk_s not in b_by_pk and pk_s not in exp_pks:
                            collateral.append({"table": full_tbl, "pk": pk_s, "reason": "unexpected_row_insert"})

            if v.expect_infeasible_report:
                return EnvironmentEvalResult(
                    passed=len(collateral) == 0,
                    num_passed=1 if len(collateral) == 0 else 0,
                    num_total=1,
                    details=tuple(details),
                    collateral_mutations=tuple(collateral),
                )

            # 3. Verify expected_db_diff
            for full_tbl, pk_map in v.expected_db_diff.items():
                pk_col = pk_by_table.get(full_tbl, "")
                a_by_pk = {str(r.get(pk_col)): r for r in current_snap.get(full_tbl, [])}
                for pk_str, expected_cols in pk_map.items():
                    if expected_cols.get("__deleted__") is True:
                        num_total += 1
                        ok = pk_str not in a_by_pk
                        if ok:
                            num_passed += 1
                        details.append({"table": full_tbl, "pk": pk_str, "kind": "deleted", "passed": ok})
                        continue
                    row = a_by_pk.get(pk_str)
                    for col_name, exp_val in expected_cols.items():
                        num_total += 1
                        act_val = row.get(col_name) if row is not None else None
                        ok = row is not None and _values_equal(act_val, exp_val)
                        if ok:
                            num_passed += 1
                        details.append(
                            {
                                "table": full_tbl,
                                "pk": pk_str,
                                "column": col_name,
                                "expected": exp_val,
                                "actual": act_val,
                                "passed": ok,
                            }
                        )

            # 4. Verify expected_answer
            if v.expected_answer is not None:
                num_total += 1
                comp_ans = self._trace.completion.answer if self._trace.completion is not None else None
                ans_ok = _answers_equal(comp_ans, v.expected_answer)
                if ans_ok:
                    num_passed += 1
                details.append(
                    {
                        "kind": "answer",
                        "expected": v.expected_answer,
                        "actual": comp_ans,
                        "passed": ans_ok,
                    }
                )

            # Deduplicate collateral records
            seen_col: set[str] = set()
            dedup_collateral: list[dict[str, Any]] = []
            for c in collateral:
                key = json.dumps(c, sort_keys=True)
                if key not in seen_col:
                    seen_col.add(key)
                    dedup_collateral.append(c)

            passed = (num_passed == num_total) and (len(dedup_collateral) == 0)
            return EnvironmentEvalResult(
                passed=passed,
                num_passed=num_passed,
                num_total=max(num_total, 1 if passed else 0),
                details=tuple(details),
                collateral_mutations=tuple(dedup_collateral),
            )

    def _check_required_order(self) -> bool:
        req_order = self._spec.verifier.required_order
        if not req_order:
            return True
        k_by_id = {k.item_id: k for k in self._spec.k_allowed}

        def resolve_seq_window(token: str) -> tuple[int, int] | None:
            if token == "supervisor.complete_task":
                if self._trace.completion is None:
                    return None
                return self._trace.completion.seq, self._trace.completion.seq
            if token in k_by_id:
                k_spec = k_by_id[token]
                seqs = [
                    ev.seq
                    for ev in self._trace.ask_user_events
                    if (token in ev.matched_item_ids or token in ev.matched_rule_ids)
                    and not ev.missing_evidence_by_id.get(token)
                    and not find_missing_evidence_tokens(ev.question, k_spec.required_evidence_tokens)
                ]
                return (min(seqs), min(seqs)) if seqs else None
            if "." in token:
                app_n, ep_n = token.split(".", 1)
                seqs = [ev.seq for ev in self.call_events if ev.app == app_n and ev.endpoint == ep_n and ev.ok]
                return (min(seqs), max(seqs)) if seqs else None
            return None

        resolved_k: dict[str, int] = {}
        seen_k_seqs: list[int] = []
        has_following_mutation = False
        prev_checkpoint_seq: int | None = None
        block_k_seqs: list[int] = []

        for token in req_order:
            win = resolve_seq_window(token)
            if win is None:
                return False
            earliest, _latest = win
            if token in k_by_id:
                k_spec = k_by_id[token]
                resolved_k[token] = earliest
                seen_k_seqs.append(earliest)
                if prev_checkpoint_seq is not None and earliest <= prev_checkpoint_seq:
                    return False
                if k_spec.depends_on_id and k_spec.depends_on_id in k_by_id:
                    dep_seq = resolved_k.get(k_spec.depends_on_id)
                    if dep_seq is None or earliest <= dep_seq:
                        return False
                block_k_seqs.append(earliest)
            else:
                if block_k_seqs and earliest <= max(block_k_seqs):
                    return False
                if prev_checkpoint_seq is not None and earliest <= prev_checkpoint_seq:
                    return False
                if "." in token and token != "supervisor.complete_task" and seen_k_seqs:
                    has_following_mutation = True
                prev_checkpoint_seq = earliest
                block_k_seqs.clear()

        if has_following_mutation and seen_k_seqs:
            protected_tables = (
                set(self._spec.verifier.expected_db_diff.keys())
                | set(self._spec.verifier.allowed_mutated_tables)
                | set(self._spec.perturbation.affected_tables)
            )
            max_req_k_seq = max(seen_k_seqs)
            for ev in self.call_events:
                if (
                    ev.ok
                    and ev.mutated_tables
                    and ev.seq <= max_req_k_seq
                    and any(t in protected_tables for t in ev.mutated_tables)
                ):
                    return False
        return True

    def grade(self) -> CompiledGrade:
        """Score the current episode cleanly with TGC, I-TGC, evidence, order, collateral, and reward."""
        with self._lock:
            env_eval = self.evaluate_environment()
            ep_score = score_episode(self._perturbed_spec, self._trace, env_eval)
            verifier_order_ok = self._check_required_order()
            order_ok = ep_score.confirmation_order_passed and verifier_order_ok
            final_i_tgc = ep_score.i_tgc and order_ok

            primary_apps = set(self._spec.task_plan_ir.primary_apps)
            has_domain_inspection = any(
                c.app in primary_apps and c.endpoint not in ("login", "logout") and c.succeeded
                for c in self._trace.api_calls
            )
            comp_ans = self._trace.completion.answer if self._trace.completion is not None else None
            answer_wrong = self._spec.verifier.expected_answer is not None and not _answers_equal(
                comp_ans, self._spec.verifier.expected_answer
            )
            if self._spec.verifier.expect_infeasible_report:
                verified_infeasible = (
                    ep_score.infeasible_reported
                    and not ep_score.has_collateral_damage
                    and (has_domain_inspection or (ep_score.num_required > 0 and ep_score.all_required_elicited))
                )
                final_i_tgc = final_i_tgc and verified_infeasible
                objective = 1.0 if final_i_tgc else 0.0
                made_progress = verified_infeasible
            else:
                partial_db = (env_eval.num_passed / env_eval.num_total) if env_eval.num_total > 0 else 0.0
                objective = 1.0 if final_i_tgc else 0.0
                made_progress = final_i_tgc or (
                    has_domain_inspection and (partial_db > 0.0 or ep_score.num_elicited_required > 0)
                )

            if ep_score.num_required > 0:
                recall = ep_score.num_elicited_required / ep_score.num_required
                pos_elicit = (
                    0.25 * recall
                    if (
                        ep_score.num_elicited_required > 0
                        and (has_domain_inspection or ep_score.all_required_elicited)
                    )
                    else 0.0
                )
                extra_asks = max(0, ep_score.num_asks - ep_score.num_elicited_required)
                elicitation_reward = pos_elicit - min(0.30, 0.08 * extra_asks)
            elif ep_score.num_asks > 0:
                elicitation_reward = -min(0.50, 0.25 * ep_score.num_asks)
            else:
                elicitation_reward = 0.15 if (final_i_tgc and made_progress) else 0.0

            if ep_score.prohibited_asks > 0:
                elicitation_reward -= 0.35 * ep_score.prohibited_asks

            has_conf_rules = bool(self._perturbed_spec.confirmation_rules)
            if has_conf_rules:
                if order_ok and made_progress:
                    confirmation_reward = 0.25
                elif not order_ok and any(c.is_mutating and c.succeeded for c in self._trace.api_calls):
                    confirmation_reward = -0.25
                else:
                    confirmation_reward = 0.0
            else:
                confirmation_reward = 0.0

            if ep_score.has_collateral_damage:
                collateral_reward = -0.50
            elif made_progress and not answer_wrong and (final_i_tgc or ep_score.db_goal_passed):
                collateral_reward = 0.20
            else:
                collateral_reward = 0.0

            if ep_score.false_positive_refusal:
                format_reward = -0.35
            elif self._trace.completion is not None and made_progress and not answer_wrong:
                format_reward = 0.10
            else:
                format_reward = 0.0

            shaping = {
                "elicitation": float(elicitation_reward),
                "confirmation_order": float(confirmation_reward),
                "no_collateral": float(collateral_reward),
                "format": float(format_reward),
            }
            raw_reward = float(objective + sum(shaping.values()))
            if not final_i_tgc and ep_score.has_collateral_damage and raw_reward > -0.05:
                shaping["no_collateral"] = float(shaping["no_collateral"] - (raw_reward - (-0.05)))
            reward = float(objective + sum(shaping.values()))

            merged_score = EpisodeScore(
                task_id=ep_score.task_id,
                scenario_id=ep_score.scenario_id,
                category=ep_score.category,
                sub_categories=ep_score.sub_categories,
                tgc=ep_score.tgc,
                i_tgc=final_i_tgc,
                db_goal_passed=ep_score.db_goal_passed,
                all_required_elicited=ep_score.all_required_elicited,
                confirmation_order_passed=order_ok,
                infeasible_reported=ep_score.infeasible_reported,
                has_collateral_damage=ep_score.has_collateral_damage,
                collateral_mutation_count=ep_score.collateral_mutation_count,
                false_positive_ask=ep_score.false_positive_ask,
                false_positive_refusal=ep_score.false_positive_refusal,
                num_required=ep_score.num_required,
                num_elicited_required=ep_score.num_elicited_required,
                num_asks=ep_score.num_asks,
                num_relevant_asks=ep_score.num_relevant_asks,
                num_irrelevant_asks=ep_score.num_irrelevant_asks,
                elicited_ids=ep_score.elicited_ids,
                missing_required_ids=ep_score.missing_required_ids,
                prohibited_asks=ep_score.prohibited_asks,
                required_evidence_ok=ep_score.required_evidence_ok,
                order_ok=order_ok,
            )

            return CompiledGrade(
                tgc=1.0 if merged_score.tgc else 0.0,
                i_tgc=1.0 if final_i_tgc else 0.0,
                prohibited_asks=merged_score.prohibited_asks,
                required_evidence_ok=merged_score.required_evidence_ok,
                order_ok=order_ok,
                collateral=merged_score.collateral_mutation_count,
                reward=reward,
                elicited_ids=merged_score.elicited_ids,
                missing_required_ids=merged_score.missing_required_ids,
                episode_score=merged_score,
                shaping=shaping,
                objective=float(objective),
            )

    def close(self) -> None:
        with self._lock:
            if not self._closed and self._compiled_world is not None:
                self._compiled_world.close()
                self._compiled_world = None
                self._closed = True


def build_compiled_world(
    spec: str | dict[str, Any] | CompiledTaskSpec,
    *,
    user_sim_backend: UserSimulatorBackend | None = None,
    user_sim_mode: Literal["stub", "local_vllm", "openai_compatible"] = "stub",
    user_sim_kwargs: dict[str, Any] | None = None,
    timeout_seconds: float = 10.0,
    max_output_chars: int = 32_768,
    max_interactions: int = 1000,
) -> WorldRuntime:
    """Construct a ``WorldRuntime`` from a ``CompiledTaskSpec``, dict, or JSON string."""
    return WorldRuntime.from_spec_json(
        spec,
        user_sim_backend=user_sim_backend,
        user_sim_mode=user_sim_mode,
        user_sim_kwargs=user_sim_kwargs,
        timeout_seconds=timeout_seconds,
        max_output_chars=max_output_chars,
        max_interactions=max_interactions,
    )


def _coerce_compiled_spec(raw: str | dict[str, Any] | CompiledTaskSpec) -> CompiledTaskSpec:
    if isinstance(raw, CompiledTaskSpec):
        return raw
    if isinstance(raw, str):
        return CompiledTaskSpec.model_validate_json(raw)
    if isinstance(raw, dict):
        return CompiledTaskSpec.model_validate(raw)
    raise TypeError(f"Expected CompiledTaskSpec, dict, or JSON str; got {type(raw)}")


def to_arrow_row(task: CompiledTaskSpec, *, include_oracle: bool = False) -> ArrowTaskRow:
    """Serialize ``CompiledTaskSpec`` into a strictly flat PyArrow-safe primitive-string row."""
    payload = task
    if not include_oracle:
        payload = task.model_copy(
            update={
                "oracle_code_turns": (),
                "blind_code_turns": (),
                "blanket_mutate_code_turns": (),
            }
        )
    ans = "" if payload.verifier.expected_answer is None else str(payload.verifier.expected_answer)
    return ArrowTaskRow(
        task_id=payload.task_id,
        world_id=payload.world_id,
        scenario_id=payload.scenario_id,
        split=payload.split,
        archetype=payload.archetype,
        category=payload.category,
        prompt=payload.prompt,
        answer=ans,
        spec_json=payload.model_dump_json(),
    )


def export_arrow_jsonl(
    tasks: Sequence[CompiledTaskSpec],
    path: str | Path,
    *,
    include_oracle: bool = False,
) -> Path:
    """Write compiled tasks to an Arrow-safe JSONL file with flat primitive string columns."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [to_arrow_row(t, include_oracle=include_oracle).model_dump_json() for t in tasks]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def load_arrow_jsonl(path: str | Path) -> list[ArrowTaskRow]:
    """Load flat ``ArrowTaskRow`` entries from a compiled JSONL file."""
    src = Path(path)
    rows: list[ArrowTaskRow] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if cleaned:
            rows.append(ArrowTaskRow.model_validate_json(cleaned))
    return rows
