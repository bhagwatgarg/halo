"""Stateful SQLite-backed synthetic Code Agent world matching AppWorld's REPL and API surface."""

import ast
import contextlib
import hashlib
import io
import json
import math
import random
import re
import sqlite3
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from projects.appworld_ul.scaffold.protocol import normalize_completion_status
from projects.appworld_ul.scaffold.repl import (
    ApiCallRecord,
    AskUserEvent,
    CodeWorldBackend,
    EnvironmentEvalResult,
    EpisodeTrace,
    ExecutionResult,
)
from projects.appworld_ul.synthetic.apps import (
    APP_BUILDERS,
    APP_DESCRIPTIONS,
    SyntheticApp,
    snapshot_sqlite_db,
)
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec
from projects.appworld_ul.user_sim.simulator import KnowledgeBoundedUserSimulator


@dataclass(frozen=True)
class DBAssertion:
    """Declarative deterministic database or completion-answer assertion."""

    kind: str  # "row_field_equals" | "table_count" | "no_row_matches" | "answer_equals"
    table: str = ""
    where: dict[str, Any] | None = None
    field: str = ""
    expected: Any = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "table": self.table,
            "where": dict(self.where) if self.where is not None else None,
            "field": self.field,
            "expected": self.expected,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DBAssertion":
        return cls(
            kind=str(data["kind"]),
            table=str(data.get("table", "")),
            where=dict(data["where"]) if data.get("where") is not None else None,
            field=str(data.get("field", "")),
            expected=data.get("expected"),
            description=str(data.get("description", "")),
        )


def _row_matches(row: dict[str, Any], where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    return all(row.get(k) == v for k, v in where.items())


def evaluate_db_assertions(
    assertions: Sequence[DBAssertion],
    snapshot: dict[str, list[dict[str, Any]]],
    completion_answer: Any,
) -> tuple[bool, int, int, tuple[dict[str, Any], ...]]:
    """Evaluate deterministic DB/answer assertions against a SQLite snapshot."""
    details: list[dict[str, Any]] = []
    num_passed = 0
    for assertion in assertions:
        passed = False
        actual: Any = None
        if assertion.kind == "row_field_equals":
            rows = [r for r in snapshot.get(assertion.table, []) if _row_matches(r, assertion.where)]
            actual = [r.get(assertion.field) for r in rows]
            passed = bool(rows) and all(val == assertion.expected for val in actual)
        elif assertion.kind == "table_count":
            rows = [r for r in snapshot.get(assertion.table, []) if _row_matches(r, assertion.where)]
            actual = len(rows)
            passed = actual == int(assertion.expected)
        elif assertion.kind == "no_row_matches":
            rows = [r for r in snapshot.get(assertion.table, []) if _row_matches(r, assertion.where)]
            actual = len(rows)
            passed = actual == 0
        elif assertion.kind == "answer_equals":
            actual = str(completion_answer).strip() if completion_answer is not None else None
            expected_str = str(assertion.expected).strip()
            passed = actual is not None and actual.lower() == expected_str.lower()
        else:
            raise ValueError(f"Unknown DBAssertion kind {assertion.kind!r}")

        if passed:
            num_passed += 1
        details.append(
            {
                "passed": passed,
                "kind": assertion.kind,
                "description": assertion.description,
                "expected": assertion.expected,
                "actual": actual,
            }
        )
    num_total = len(assertions)
    return (num_passed == num_total), num_passed, num_total, tuple(details)


class _SyntheticApiDocsProxy:
    """AppWorld-identical ``apis.api_docs`` interface over active synthetic apps."""

    def __init__(self, apps: dict[str, SyntheticApp]) -> None:
        self._apps = apps

    def show_app_descriptions(self) -> list[dict[str, str]]:
        entries = [
            {"name": "api_docs", "description": "Search and inspect available application API schemas."},
            {
                "name": "supervisor",
                "description": "Read supervisor profile/credentials, ask the user questions, and complete the task.",
            },
        ]
        for app_name in sorted(self._apps.keys()):
            entries.append({"name": app_name, "description": APP_DESCRIPTIONS[app_name]})
        return entries

    def show_api_descriptions(self, app_name: str) -> list[dict[str, str]]:
        if app_name == "supervisor":
            return [
                {"name": "show_profile", "description": "Show supervisor profile details."},
                {"name": "show_account_passwords", "description": "Show account credentials for active apps."},
                {"name": "ask_user", "description": "Ask the user a clarifying or confirmation question."},
                {"name": "complete_task", "description": "Complete the task with status, answer, and explanation."},
            ]
        if app_name == "api_docs":
            return [
                {"name": "show_app_descriptions", "description": "List all available applications."},
                {"name": "show_api_descriptions", "description": "List endpoints for an application."},
                {"name": "show_api_doc", "description": "Show full documentation for an endpoint."},
            ]
        if app_name not in self._apps:
            raise ValueError(f"Unknown app {app_name!r}")
        return self._apps[app_name].describe_endpoints()

    def show_api_doc(self, app_name: str, api_name: str) -> dict[str, Any]:
        if app_name == "supervisor":
            return {
                "app_name": "supervisor",
                "api_name": api_name,
                "path": f"/supervisor/{api_name}",
                "method": "POST" if api_name in ("ask_user", "complete_task") else "GET",
                "description": f"Supervisor operation {api_name}.",
                "parameters": [],
                "response_schemas": {"success": {}},
            }
        if app_name not in self._apps:
            raise ValueError(f"Unknown app {app_name!r}")
        return self._apps[app_name].get_doc(api_name)


class _SyntheticSupervisorProxy:
    """AppWorld-identical ``apis.supervisor`` interface for synthetic worlds."""

    def __init__(
        self,
        profile: dict[str, Any],
        credentials: list[dict[str, str]],
        trace: EpisodeTrace,
        user_sim: KnowledgeBoundedUserSimulator,
        turn_calls: list[ApiCallRecord],
        turn_asks: list[AskUserEvent],
        on_complete: Any,
    ) -> None:
        self._profile = profile
        self._credentials = credentials
        self._trace = trace
        self._user_sim = user_sim
        self._turn_calls = turn_calls
        self._turn_asks = turn_asks
        self._on_complete = on_complete

    def show_profile(self) -> dict[str, Any]:
        rec = self._trace.record_api_call(
            app="supervisor",
            endpoint="show_profile",
            kwargs_keys=(),
            is_mutating=False,
            succeeded=True,
        )
        self._turn_calls.append(rec)
        return dict(self._profile)

    def show_account_passwords(self) -> list[dict[str, str]]:
        rec = self._trace.record_api_call(
            app="supervisor",
            endpoint="show_account_passwords",
            kwargs_keys=(),
            is_mutating=False,
            succeeded=True,
        )
        self._turn_calls.append(rec)
        return [dict(c) for c in self._credentials]

    def ask_user(self, question: str) -> str:
        sim_resp = self._user_sim.ask(str(question))
        event = self._trace.record_ask_user(
            question=str(question),
            response=sim_resp.text,
            matched_item_ids=sim_resp.matched_item_ids,
            matched_rule_ids=sim_resp.matched_rule_ids,
            out_of_scope=sim_resp.out_of_scope,
            decision=sim_resp.decision,
        )
        self._user_sim.tracker.record(event)
        self._turn_asks.append(event)
        return sim_resp.text

    def complete_task(
        self,
        answer: Any = None,
        status: str = "success",
        explanation: str | None = None,
    ) -> dict[str, Any]:
        normalized = normalize_completion_status(status)
        self._trace.record_completion(
            status=normalized,
            answer=answer,
            explanation=explanation,
        )
        self._on_complete()
        return {"message": f"Task marked {normalized}."}


class _SyntheticAppProxy:
    """Routes ``apis.<app>.<fn>(...)`` calls and logs ordered ``ApiCallRecord`` entries."""

    def __init__(
        self,
        app: SyntheticApp,
        trace: EpisodeTrace,
        turn_calls: list[ApiCallRecord],
    ) -> None:
        self._app = app
        self._trace = trace
        self._turn_calls = turn_calls

    def __getattr__(self, endpoint_name: str) -> Any:
        if endpoint_name not in self._app.endpoint_names():
            raise AttributeError(f"App {self._app.app_name!r} has no endpoint {endpoint_name!r}")
        is_mutating = self._app.is_mutating(endpoint_name)

        def invoke(**kwargs: Any) -> Any:
            kwargs_keys = tuple(sorted(str(k) for k in kwargs))
            try:
                res = self._app.call(endpoint_name, **kwargs)
            except Exception as exc:
                rec = self._trace.record_api_call(
                    app=self._app.app_name,
                    endpoint=endpoint_name,
                    kwargs_keys=kwargs_keys,
                    is_mutating=is_mutating,
                    succeeded=False,
                    error=str(exc),
                )
                self._turn_calls.append(rec)
                raise
            rec = self._trace.record_api_call(
                app=self._app.app_name,
                endpoint=endpoint_name,
                kwargs_keys=kwargs_keys,
                is_mutating=is_mutating,
                succeeded=True,
                error=None,
            )
            self._turn_calls.append(rec)
            return res

        return invoke


class _SyntheticApisRoot:
    """Top-level ``apis`` namespace inside the synthetic Python REPL."""

    def __init__(
        self,
        apps: dict[str, SyntheticApp],
        supervisor: _SyntheticSupervisorProxy,
        trace: EpisodeTrace,
        turn_calls: list[ApiCallRecord],
    ) -> None:
        self.api_docs = _SyntheticApiDocsProxy(apps)
        self.supervisor = supervisor
        self._proxies = {name: _SyntheticAppProxy(app, trace, turn_calls) for name, app in apps.items()}

    def __getattr__(self, name: str) -> Any:
        if name in self._proxies:
            return self._proxies[name]
        raise AttributeError(f"Application {name!r} is not active in this world")


class SyntheticCodeWorld(CodeWorldBackend):
    """In-memory SQLite ``CodeWorldBackend`` exposing exact REPL parity with AppWorld-UL."""

    def __init__(
        self,
        spec: PerturbedTaskSpec,
        user_simulator: KnowledgeBoundedUserSimulator,
        *,
        active_apps: Sequence[str],
        supervisor_profile: dict[str, Any],
        assertions: Sequence[DBAssertion],
        allowed_mutated_tables: Sequence[str] = (),
        world_seed: int = 0,
        setup_fn: Any = None,
    ) -> None:
        self._spec = spec
        self._user_sim = user_simulator
        self._supervisor_profile = dict(supervisor_profile)
        self._assertions = tuple(assertions)
        self._allowed_mutated_tables = frozenset(allowed_mutated_tables)
        self._trace = EpisodeTrace()
        self._turn_calls: list[ApiCallRecord] = []
        self._turn_asks: list[AskUserEvent] = []
        self._completed = False

        self._conn = sqlite3.connect(":memory:")
        rng = random.Random(world_seed)
        self._apps: dict[str, SyntheticApp] = {}
        app_names = list(dict.fromkeys(["notice_board", *active_apps]))
        for name in app_names:
            if name not in APP_BUILDERS:
                raise ValueError(f"Unknown synthetic app {name!r}")
            self._apps[name] = APP_BUILDERS[name](self._conn, rng, self._supervisor_profile)

        if setup_fn is not None:
            setup_fn(self._conn, self._apps)

        credentials = [app.credentials for app in self._apps.values()]
        self._supervisor = _SyntheticSupervisorProxy(
            profile=self._supervisor_profile,
            credentials=credentials,
            trace=self._trace,
            user_sim=self._user_sim,
            turn_calls=self._turn_calls,
            turn_asks=self._turn_asks,
            on_complete=self._mark_completed,
        )
        self._apis = _SyntheticApisRoot(
            apps=self._apps,
            supervisor=self._supervisor,
            trace=self._trace,
            turn_calls=self._turn_calls,
        )
        self._initial_snapshot = snapshot_sqlite_db(self._conn)
        self._ns: dict[str, Any] = {
            "apis": self._apis,
            "json": json,
            "math": math,
            "re": re,
        }

    def _mark_completed(self) -> None:
        self._completed = True

    @property
    def task_id(self) -> str:
        return self._spec.task_id

    @property
    def scenario_id(self) -> str:
        return self._spec.scenario_id

    @property
    def instruction(self) -> str:
        return self._spec.perturbed_instruction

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
        self._turn_calls.clear()
        self._turn_asks.clear()
        cleaned = code.strip()
        if not cleaned:
            return ExecutionResult(
                stdout="",
                error="No code available to execute.",
                completed=self._completed,
                completion=self._trace.completion,
            )
        buf = io.StringIO()
        error: str | None = None
        try:
            tree = ast.parse(cleaned, mode="exec")
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    prefix = ast.Module(body=tree.body[:-1], type_ignores=[])
                    if prefix.body:
                        exec(compile(prefix, "<python-input>", "exec"), self._ns)  # noqa: S102
                    expr = ast.Expression(body=tree.body[-1].value)
                    val = eval(compile(expr, "<python-input>", "eval"), self._ns)  # noqa: S307
                    if val is not None and not buf.getvalue().strip():
                        buf.write(json.dumps(val, indent=2) if isinstance(val, (dict, list)) else repr(val))
                else:
                    exec(compile(tree, "<python-input>", "exec"), self._ns)  # noqa: S102
        except Exception:
            error = traceback.format_exc().strip()

        return ExecutionResult(
            stdout=buf.getvalue(),
            error=error,
            completed=self._completed,
            completion=self._trace.completion,
            api_calls=tuple(self._turn_calls),
            ask_user_events=tuple(self._turn_asks),
        )

    def state_fingerprint(self) -> dict[str, Any]:
        snap = snapshot_sqlite_db(self._conn)
        digest = hashlib.sha256(json.dumps(snap, sort_keys=True).encode("utf-8")).hexdigest()
        return {"sha256": digest, "tables": {k: len(v) for k, v in snap.items()}}

    def _compute_collateral_mutations(
        self, current_snap: dict[str, list[dict[str, Any]]]
    ) -> tuple[dict[str, Any], ...]:
        mutations: list[dict[str, Any]] = []
        for table, before_rows in self._initial_snapshot.items():
            after_rows = current_snap.get(table, [])
            if before_rows == after_rows:
                continue
            if self._spec.expect_zero_db_mutations or (
                self._allowed_mutated_tables and table not in self._allowed_mutated_tables
            ):
                mutations.append(
                    {
                        "table": table,
                        "before_count": len(before_rows),
                        "after_count": len(after_rows),
                    }
                )
        return tuple(mutations)

    def evaluate_environment(self) -> EnvironmentEvalResult:
        current_snap = snapshot_sqlite_db(self._conn)
        collateral = self._compute_collateral_mutations(current_snap)
        if not self._spec.expect_db_assertions_pass:
            return EnvironmentEvalResult(
                passed=len(collateral) == 0,
                num_passed=1 if len(collateral) == 0 else 0,
                num_total=1,
                details=(),
                collateral_mutations=collateral,
            )

        answer = self._trace.completion.answer if self._trace.completion is not None else None
        passed, num_passed, num_total, details = evaluate_db_assertions(self._assertions, current_snap, answer)
        return EnvironmentEvalResult(
            passed=passed and len(collateral) == 0,
            num_passed=num_passed,
            num_total=num_total,
            details=details,
            collateral_mutations=collateral,
        )

    def close(self) -> None:
        self._conn.close()
