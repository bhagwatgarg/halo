"""Stateful SQLite-backed synthetic Code Agent world matching AppWorld's REPL and API surface."""

import ast
import hashlib
import json
import math
import random
import re
import sqlite3
import sys
import threading
import time
import traceback
import weakref
from collections.abc import Mapping, Sequence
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

    def to_dict(self, *, arrow_safe: bool = False) -> dict[str, Any]:
        if arrow_safe:
            return {
                "kind": self.kind,
                "table": self.table,
                "where": {"json": json.dumps(self.where or {}, sort_keys=True)},
                "field": self.field,
                "expected": json.dumps(self.expected),
                "expected_is_json": True,
                "description": self.description,
            }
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
        raw_where = data.get("where")
        if isinstance(raw_where, dict) and set(raw_where.keys()) == {"json"}:
            decoded_where = json.loads(str(raw_where["json"])) if raw_where["json"] else {}
            where = dict(decoded_where) if decoded_where else None
        else:
            where = dict(raw_where) if raw_where is not None else None
        expected = json.loads(str(data["expected"])) if data.get("expected_is_json") else data.get("expected")
        return cls(
            kind=str(data["kind"]),
            table=str(data.get("table", "")),
            where=where,
            field=str(data.get("field", "")),
            expected=expected,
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


_SYN_PROXY_STATE: weakref.WeakKeyDictionary[object, dict[str, Any]] = weakref.WeakKeyDictionary()


class _ExecutionTimeoutError(BaseException):
    """Non-Exception wall-clock timeout signal that cannot be swallowed by ``except Exception``."""


_SAFE_STDLIB_MODULES = frozenset(
    {
        "bisect",
        "calendar",
        "collections",
        "copy",
        "datetime",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "random",
        "re",
        "statistics",
        "string",
    }
)

_FORBIDDEN_SYN_NAMES = frozenset(
    {
        "BaseException",
        "BaseExceptionGroup",
        "_ExecutionTimeoutError",
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "_SYN_PROXY_STATE",
        "_V2_PROXY_STATE",
        "_getframe",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "globals",
        "input",
        "locals",
        "memoryview",
        "open",
        "setattr",
        "vars",
    }
)

_FORBIDDEN_SYN_ATTRS = frozenset(
    {
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_origin",
        "ag_frame",
        "ag_code",
        "ag_await",
        "f_back",
        "f_locals",
        "f_globals",
        "f_builtins",
        "f_code",
        "tb_frame",
        "tb_next",
        "func_globals",
        "func_code",
        "func_closure",
        "co_consts",
        "co_names",
        "co_code",
        "mro",
    }
)

_FORBIDDEN_EXCEPTION_NAMES = frozenset({"BaseException", "BaseExceptionGroup", "_ExecutionTimeoutError"})


def _make_isolated_exec() -> Any:
    """Create a minimal ``exec`` trampoline whose globals contain no host references."""
    scope: dict[str, Any] = {"__builtins__": {"exec": exec}}
    exec("def _run_cell(_code, _ns):\n    exec(_code, _ns)\n", scope)
    return scope["_run_cell"]


_ISOLATED_EXEC = _make_isolated_exec()


def _make_sandbox_print(output_slot: list["_BoundedOutputBuffer | None"]) -> Any:
    """Create a sandbox ``print`` helper capturing only ``output_slot`` (never ``self``)."""

    def _sandbox_print(*args: Any, sep: str = " ", end: str = "\n", **kwargs: Any) -> None:
        del kwargs
        buf = output_slot[0]
        if buf is None:
            return
        buf.write(sep.join(str(a) for a in args) + end)

    return _sandbox_print


class _BoundedOutputBuffer:
    """Thread-local / per-execution bounded output buffer avoiding unbounded StringIO allocation."""

    def __init__(self, max_chars: int = 32_768) -> None:
        self.max_chars = max(0, max_chars)
        self._chunks: list[str] = []
        self._len = 0
        self.omitted = 0

    def write(self, text: str) -> int:
        if not text:
            return 0
        n = len(text)
        if self.max_chars == 0:
            self.omitted += n
            return n
        remaining = self.max_chars - self._len
        if remaining <= 0:
            self.omitted += n
            return n
        if n <= remaining:
            self._chunks.append(text)
            self._len += n
        else:
            self._chunks.append(text[:remaining])
            self._len += remaining
            self.omitted += n - remaining
        return n

    def getvalue(self) -> str:
        joined = "".join(self._chunks)
        if self.omitted > 0:
            return f"{joined}\n...[output truncated {self.omitted} chars]"
        return joined


def _validate_synthetic_ast(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_SYN_NAMES or node.attr in _FORBIDDEN_SYN_ATTRS:
                raise PermissionError(f"Sandbox forbids accessing attribute {node.attr!r}")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_SYN_NAMES:
                raise PermissionError(f"Sandbox forbids referencing {node.id!r}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top not in _SAFE_STDLIB_MODULES:
                    raise PermissionError(f"Sandbox forbids importing module {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if not node.module:
                raise PermissionError("Sandbox forbids relative imports")
            top = node.module.split(".", 1)[0]
            if top not in _SAFE_STDLIB_MODULES:
                raise PermissionError(f"Sandbox forbids importing module {node.module!r}")
            for alias in node.names:
                if (
                    alias.name.startswith("_")
                    or alias.name in _FORBIDDEN_SYN_NAMES
                    or alias.name in _FORBIDDEN_SYN_ATTRS
                ):
                    raise PermissionError(f"Sandbox forbids importing private symbol {alias.name!r}")
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                raise PermissionError("Sandbox forbids bare 'except:' handlers; catch an Exception subclass.")
            for sub in ast.walk(node.type):
                if isinstance(sub, ast.Name) and sub.id in _FORBIDDEN_EXCEPTION_NAMES:
                    raise PermissionError(f"Sandbox forbids catching {sub.id!r}.")
                if isinstance(sub, ast.Attribute) and sub.attr in _FORBIDDEN_EXCEPTION_NAMES:
                    raise PermissionError(f"Sandbox forbids catching {sub.attr!r}.")


def _safe_getattr(obj: Any, name: str, *default: Any) -> Any:
    if name.startswith("_") or name in _FORBIDDEN_SYN_ATTRS or name in _FORBIDDEN_SYN_NAMES:
        if default:
            return default[0]
        raise AttributeError(f"Access to private attribute {name!r} is forbidden in the REPL sandbox.")
    return getattr(obj, name, *default) if default else getattr(obj, name)


def _safe_hasattr(obj: Any, name: str) -> bool:
    if name.startswith("_") or name in _FORBIDDEN_SYN_ATTRS or name in _FORBIDDEN_SYN_NAMES:
        return False
    return hasattr(obj, name)


def _safe_dir(obj: Any = None) -> list[str]:
    if obj is None:
        return []
    return [
        name
        for name in dir(obj)
        if not name.startswith("_") and name not in _FORBIDDEN_SYN_ATTRS and name not in _FORBIDDEN_SYN_NAMES
    ]


def _safe_type(*args: Any) -> Any:
    if len(args) != 1:
        raise TypeError("Dynamic type() creation is forbidden in the REPL sandbox.")
    return type(args[0])


def _safe_import(
    name: str,
    globals_: Any = None,
    locals_: Any = None,
    fromlist: Sequence[str] = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise ImportError("Relative imports are forbidden in the REPL sandbox.")
    top = name.split(".", 1)[0]
    if top not in _SAFE_STDLIB_MODULES:
        raise ImportError(f"Importing module {name!r} is forbidden in the REPL sandbox.")
    for item in fromlist or ():
        s_item = str(item)
        if s_item.startswith("_") or s_item in _FORBIDDEN_SYN_NAMES or s_item in _FORBIDDEN_SYN_ATTRS:
            raise ImportError(f"Importing private symbol {s_item!r} is forbidden in the REPL sandbox.")
    return __import__(name, globals_, locals_, fromlist, level)


def _build_safe_builtins(print_fn: Any) -> dict[str, Any]:
    return {
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "ascii": ascii,
        "bin": bin,
        "bool": bool,
        "bytearray": bytearray,
        "bytes": bytes,
        "callable": callable,
        "chr": chr,
        "complex": complex,
        "dict": dict,
        "dir": _safe_dir,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "format": format,
        "frozenset": frozenset,
        "getattr": _safe_getattr,
        "hasattr": _safe_hasattr,
        "hash": hash,
        "hex": hex,
        "int": int,
        "isinstance": isinstance,
        "issubclass": issubclass,
        "iter": iter,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "next": next,
        "oct": oct,
        "ord": ord,
        "pow": pow,
        "print": print_fn,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "type": _safe_type,
        "zip": zip,
        "True": True,
        "False": False,
        "None": None,
        "ArithmeticError": ArithmeticError,
        "AssertionError": AssertionError,
        "AttributeError": AttributeError,
        "Exception": Exception,
        "ImportError": ImportError,
        "IndexError": IndexError,
        "KeyError": KeyError,
        "LookupError": LookupError,
        "NotImplementedError": NotImplementedError,
        "PermissionError": PermissionError,
        "RuntimeError": RuntimeError,
        "StopIteration": StopIteration,
        "TimeoutError": TimeoutError,
        "TypeError": TypeError,
        "ValueError": ValueError,
        "ZeroDivisionError": ZeroDivisionError,
    }


_SUPERVISOR_DOCS: dict[str, dict[str, Any]] = {
    "show_active_task": {
        "app_name": "supervisor",
        "api_name": "show_active_task",
        "path": "/supervisor/active_task",
        "method": "GET",
        "description": "Show the currently active task assigned to you by the supervisor.",
        "parameters": [],
        "response_schemas": {"success": {"instruction": "string", "status": "string", "answer": "any"}},
    },
    "show_profile": {
        "app_name": "supervisor",
        "api_name": "show_profile",
        "path": "/supervisor/profile",
        "method": "GET",
        "description": "Show your supervisor's profile information.",
        "parameters": [],
        "response_schemas": {"success": {"first_name": "string", "last_name": "string", "email": "string"}},
    },
    "show_account_passwords": {
        "app_name": "supervisor",
        "api_name": "show_account_passwords",
        "path": "/supervisor/account_passwords",
        "method": "GET",
        "description": "Show your supervisor's app account passwords.",
        "parameters": [],
        "response_schemas": {"success": [{"account_name": "string", "email": "string", "password": "string"}]},
    },
    "ask_user": {
        "app_name": "supervisor",
        "api_name": "ask_user",
        "path": "/supervisor/ask_user",
        "method": "POST",
        "description": "Ask the user a concise clarifying or confirmation question.",
        "parameters": [
            {
                "name": "question",
                "type": "string",
                "required": True,
                "description": "The concise question to ask the user.",
                "default": None,
                "constraints": [],
            }
        ],
        "response_schemas": {"success": "string", "failure": {"message": "string"}},
    },
    "complete_task": {
        "app_name": "supervisor",
        "api_name": "complete_task",
        "path": "/supervisor/message",
        "method": "POST",
        "description": "Mark the currently active task as complete with the given answer.",
        "parameters": [
            {
                "name": "answer",
                "type": "number | integer | string",
                "required": False,
                "description": "Concise answer when the task asks a question, else None.",
                "default": None,
                "constraints": [],
            },
            {
                "name": "status",
                "type": "string",
                "required": False,
                "description": "Completion status ('success', 'fail', or 'infeasible').",
                "default": "success",
                "constraints": ["value in ['success', 'fail', 'infeasible']"],
            },
            {
                "name": "explanation",
                "type": "string",
                "required": False,
                "description": "Reason why the task cannot be completed when status is 'fail' or 'infeasible'.",
                "default": None,
                "constraints": [],
            },
        ],
        "response_schemas": {"success": {"message": "string"}, "failure": {"message": "string"}},
    },
}

_API_DOCS_DOCS: dict[str, dict[str, Any]] = {
    "show_app_descriptions": {
        "app_name": "api_docs",
        "api_name": "show_app_descriptions",
        "path": "/api_docs/app_descriptions",
        "method": "GET",
        "description": "Show descriptions for all apps available.",
        "parameters": [],
        "response_schemas": {"success": [{"name": "string", "description": "string"}]},
    },
    "show_api_descriptions": {
        "app_name": "api_docs",
        "api_name": "show_api_descriptions",
        "path": "/api_docs/api_descriptions",
        "method": "GET",
        "description": "Show descriptions for all APIs available for a given app.",
        "parameters": [
            {
                "name": "app_name",
                "type": "string",
                "required": True,
                "description": "Name of the application.",
                "default": None,
                "constraints": [],
            }
        ],
        "response_schemas": {"success": [{"name": "string", "description": "string"}]},
    },
    "show_api_doc": {
        "app_name": "api_docs",
        "api_name": "show_api_doc",
        "path": "/api_docs/api_doc",
        "method": "GET",
        "description": "Show detailed API doc.",
        "parameters": [
            {
                "name": "app_name",
                "type": "string",
                "required": True,
                "description": "Name of the application.",
                "default": None,
                "constraints": [],
            },
            {
                "name": "api_name",
                "type": "string",
                "required": True,
                "description": "Name of the endpoint.",
                "default": None,
                "constraints": [],
            },
        ],
        "response_schemas": {"success": {"app_name": "string", "api_name": "string"}},
    },
}


class _SyntheticApiDocsProxy:
    """Opaque AppWorld-identical ``apis.api_docs`` interface over active synthetic apps."""

    __slots__ = ("__weakref__",)

    def __init__(self, apps: dict[str, SyntheticApp]) -> None:
        _SYN_PROXY_STATE[self] = {"apps": apps}

    def __dir__(self) -> list[str]:
        return ["show_api_descriptions", "show_api_doc", "show_app_descriptions"]

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"{name!r} is not exposed on api_docs")

    def show_app_descriptions(self) -> list[dict[str, str]]:
        apps = _SYN_PROXY_STATE[self]["apps"]
        entries = [
            {"name": "api_docs", "description": "Search and inspect available application API schemas."},
            {
                "name": "supervisor",
                "description": "Read supervisor profile/credentials, ask the user questions, and complete the task.",
            },
        ]
        for app_name in sorted(apps.keys()):
            entries.append({"name": app_name, "description": APP_DESCRIPTIONS[app_name]})
        return entries

    def show_api_descriptions(self, app_name: str) -> list[dict[str, str]]:
        if app_name == "supervisor":
            return [{"name": doc["api_name"], "description": doc["description"]} for doc in _SUPERVISOR_DOCS.values()]
        if app_name == "api_docs":
            return [{"name": doc["api_name"], "description": doc["description"]} for doc in _API_DOCS_DOCS.values()]
        apps = _SYN_PROXY_STATE[self]["apps"]
        if app_name not in apps:
            raise ValueError(f"Unknown app {app_name!r}")
        return apps[app_name].describe_endpoints()

    def show_api_doc(self, app_name: str, api_name: str) -> dict[str, Any]:
        if app_name == "supervisor":
            if api_name not in _SUPERVISOR_DOCS:
                raise ValueError(f"Unknown supervisor endpoint {api_name!r}")
            return json.loads(json.dumps(_SUPERVISOR_DOCS[api_name]))
        if app_name == "api_docs":
            if api_name not in _API_DOCS_DOCS:
                raise ValueError(f"Unknown api_docs endpoint {api_name!r}")
            return json.loads(json.dumps(_API_DOCS_DOCS[api_name]))
        apps = _SYN_PROXY_STATE[self]["apps"]
        if app_name not in apps:
            raise ValueError(f"Unknown app {app_name!r}")
        return apps[app_name].get_doc(api_name)


class _SyntheticSupervisorProxy:
    """Opaque AppWorld-identical ``apis.supervisor`` interface for synthetic worlds."""

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        spec: PerturbedTaskSpec,
        profile: dict[str, Any],
        credentials: list[dict[str, str]],
        trace: EpisodeTrace,
        user_sim: KnowledgeBoundedUserSimulator,
        turn_calls: list[ApiCallRecord],
        turn_asks: list[AskUserEvent],
        on_complete: Any,
    ) -> None:
        _SYN_PROXY_STATE[self] = {
            "spec": spec,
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
        st = _SYN_PROXY_STATE[self]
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
            "instruction": st["spec"].perturbed_instruction,
            "status": comp.status if comp else None,
            "answer": comp.answer if comp else "<<NOT_GIVEN>>",
        }

    def show_profile(self) -> dict[str, Any]:
        st = _SYN_PROXY_STATE[self]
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
        st = _SYN_PROXY_STATE[self]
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
        st = _SYN_PROXY_STATE[self]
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
        st = _SYN_PROXY_STATE[self]
        normalized = normalize_completion_status(status)
        st["trace"].record_completion(
            status=normalized,
            answer=answer,
            explanation=explanation,
        )
        st["on_complete"]()
        return {"message": f"Task marked {normalized}."}


class _SyntheticAppProxy:
    """Opaque proxy routing ``apis.<app>.<fn>(...)`` calls and logging ``ApiCallRecord`` entries."""

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        app: SyntheticApp,
        trace: EpisodeTrace,
        turn_calls: list[ApiCallRecord],
    ) -> None:
        _SYN_PROXY_STATE[self] = {"app": app, "trace": trace, "turn_calls": turn_calls}

    def __dir__(self) -> list[str]:
        return sorted(_SYN_PROXY_STATE[self]["app"].endpoint_names())

    def __getattr__(self, endpoint_name: str) -> Any:
        if endpoint_name.startswith("_"):
            raise AttributeError(f"Access to private attribute {endpoint_name!r} is forbidden in the REPL sandbox.")
        st = _SYN_PROXY_STATE[self]
        app = st["app"]
        trace = st["trace"]
        turn_calls = st["turn_calls"]
        if endpoint_name not in app.endpoint_names():
            raise AttributeError(f"App {app.app_name!r} has no endpoint {endpoint_name!r}")
        is_mutating = app.is_mutating(endpoint_name)

        def invoke(**kwargs: Any) -> Any:
            kwargs_keys = tuple(sorted(str(k) for k in kwargs))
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
                raise
            rec = trace.record_api_call(
                app=app.app_name,
                endpoint=endpoint_name,
                kwargs_keys=kwargs_keys,
                is_mutating=is_mutating,
                succeeded=True,
                error=None,
            )
            turn_calls.append(rec)
            return res

        return invoke


class _SyntheticApisRoot:
    """Opaque top-level ``apis`` namespace inside the synthetic Python REPL."""

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        apps: dict[str, SyntheticApp],
        supervisor: _SyntheticSupervisorProxy,
        trace: EpisodeTrace,
        turn_calls: list[ApiCallRecord],
    ) -> None:
        api_docs = _SyntheticApiDocsProxy(apps)
        proxies = {name: _SyntheticAppProxy(app, trace, turn_calls) for name, app in apps.items()}
        _SYN_PROXY_STATE[self] = {
            "api_docs": api_docs,
            "supervisor": supervisor,
            "proxies": proxies,
        }

    def __dir__(self) -> list[str]:
        st = _SYN_PROXY_STATE[self]
        return sorted(["api_docs", "supervisor", *st["proxies"].keys()])

    @property
    def api_docs(self) -> _SyntheticApiDocsProxy:
        return _SYN_PROXY_STATE[self]["api_docs"]

    @property
    def supervisor(self) -> _SyntheticSupervisorProxy:
        return _SYN_PROXY_STATE[self]["supervisor"]

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"Access to private attribute {name!r} is forbidden in the REPL sandbox.")
        proxies = _SYN_PROXY_STATE[self]["proxies"]
        if name in proxies:
            return proxies[name]
        raise AttributeError(f"Application {name!r} is not active in this world")


class SyntheticCodeWorld(CodeWorldBackend):
    """Thread-safe, sandboxed in-memory SQLite ``CodeWorldBackend`` with 1:1 AppWorld REPL parity."""

    def __init__(
        self,
        spec: PerturbedTaskSpec,
        user_simulator: KnowledgeBoundedUserSimulator,
        *,
        active_apps: Sequence[str],
        supervisor_profile: dict[str, Any],
        assertions: Sequence[DBAssertion],
        allowed_mutated_tables: Sequence[str] = (),
        expected_mutated_rows: Mapping[str, tuple[str, Sequence[Any]]] | None = None,
        world_seed: int = 0,
        setup_fn: Any = None,
        timeout_seconds: float = 10.0,
        max_output_chars: int = 32_768,
        max_interactions: int = 1000,
    ) -> None:
        self._lock = threading.RLock()
        self._closed = False
        self._spec = spec
        self._user_sim = user_simulator
        self._supervisor_profile = dict(supervisor_profile)
        self._assertions = tuple(assertions)
        self._allowed_mutated_tables = frozenset(allowed_mutated_tables)
        self._expected_mutated_rows: dict[str, tuple[str, tuple[Any, ...]]] = {
            str(table): (str(pk_col), tuple(pks)) for table, (pk_col, pks) in (expected_mutated_rows or {}).items()
        }
        self._trace = EpisodeTrace()
        self._turn_calls: list[ApiCallRecord] = []
        self._turn_asks: list[AskUserEvent] = []
        self._completed = False
        self.timeout_seconds = float(timeout_seconds)
        self.max_output_chars = int(max_output_chars)
        self.max_interactions = int(max_interactions)
        self.raise_on_unsafe_syntax = True
        self.raise_on_unsafe_execution = True
        self._interaction_count = 0
        self._output_slot: list[_BoundedOutputBuffer | None] = [None]

        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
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
            spec=self._spec,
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
            "__builtins__": _build_safe_builtins(_make_sandbox_print(self._output_slot)),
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
        with self._lock:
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
                self._conn.set_progress_handler(_sqlite_deadline, 1000)
                sys.settrace(_trace_deadline)
                _ISOLATED_EXEC(compiled, self._ns)
            except (_ExecutionTimeoutError, Exception):
                error = traceback.format_exc().strip()
            finally:
                sys.settrace(prev_trace)
                self._conn.set_progress_handler(None, 0)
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

    def state_fingerprint(self) -> dict[str, Any]:
        with self._lock:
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
                        "reason": "disallowed_table_mutation",
                    }
                )
                continue
            if table in self._expected_mutated_rows:
                pk_col, allowed_pks = self._expected_mutated_rows[table]
                allowed_set = set(allowed_pks)
                if pk_col == "*":
                    # Append-only table: verify every seeded row remains intact.
                    for b_row in before_rows:
                        if b_row not in after_rows:
                            mutations.append(
                                {
                                    "table": table,
                                    "reason": "unexpected_seeded_row_modified",
                                }
                            )
                            break
                else:
                    before_by_pk = {r[pk_col]: r for r in before_rows}
                    after_by_pk = {r[pk_col]: r for r in after_rows}
                    for pk, b_row in before_by_pk.items():
                        if pk not in allowed_set and after_by_pk.get(pk) != b_row:
                            mutations.append(
                                {
                                    "table": table,
                                    "pk_col": pk_col,
                                    "pk": pk,
                                    "reason": "unexpected_row_mutation",
                                }
                            )
                    for pk in after_by_pk:
                        if pk not in before_by_pk and pk not in allowed_set:
                            mutations.append(
                                {
                                    "table": table,
                                    "pk_col": pk_col,
                                    "pk": pk,
                                    "reason": "unexpected_row_insert",
                                }
                            )
        return tuple(mutations)

    def evaluate_environment(self) -> EnvironmentEvalResult:
        with self._lock:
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
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True
