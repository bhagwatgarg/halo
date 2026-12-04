"""Sandboxed Python REPL AST validator, isolated executor, timeout signal, and built-in docs."""

import ast
import datetime as _real_datetime
import types
from collections.abc import Mapping, Sequence
from typing import Any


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


def _make_sandbox_print(output_slot: list[_BoundedOutputBuffer | None]) -> Any:
    """Create a sandbox ``print`` helper capturing only ``output_slot`` (never ``self``)."""

    def _sandbox_print(*args: Any, sep: str = " ", end: str = "\n", **kwargs: Any) -> None:
        del kwargs
        buf = output_slot[0]
        if buf is None:
            return
        buf.write(sep.join(str(a) for a in args) + end)

    return _sandbox_print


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


def _build_frozen_datetime_module(world_now: str) -> types.ModuleType:
    """Create a per-episode frozen ``datetime`` module anchored to ``world_now``."""
    world_now_dt = _real_datetime.datetime.fromisoformat(world_now)
    world_now_naive = world_now_dt.replace(tzinfo=None)
    world_now_utc_naive = world_now_dt.astimezone(_real_datetime.UTC).replace(tzinfo=None)
    world_date = world_now_naive.date()

    class FakeDate(_real_datetime.date):
        @classmethod
        def today(cls) -> "FakeDate":
            return cls(world_date.year, world_date.month, world_date.day)

    class FakeDatetime(_real_datetime.datetime):
        @classmethod
        def now(cls, tz: _real_datetime.tzinfo | None = None) -> "FakeDatetime":
            if tz is None:
                return cls(
                    world_now_naive.year,
                    world_now_naive.month,
                    world_now_naive.day,
                    world_now_naive.hour,
                    world_now_naive.minute,
                    world_now_naive.second,
                    world_now_naive.microsecond,
                )
            converted = world_now_dt.astimezone(tz)
            return cls(
                converted.year,
                converted.month,
                converted.day,
                converted.hour,
                converted.minute,
                converted.second,
                converted.microsecond,
                tzinfo=converted.tzinfo,
            )

        @classmethod
        def today(cls) -> "FakeDatetime":
            return cls.now()

        @classmethod
        def utcnow(cls) -> "FakeDatetime":
            return cls(
                world_now_utc_naive.year,
                world_now_utc_naive.month,
                world_now_utc_naive.day,
                world_now_utc_naive.hour,
                world_now_utc_naive.minute,
                world_now_utc_naive.second,
                world_now_utc_naive.microsecond,
            )

    mod = types.ModuleType("datetime")
    for attr in dir(_real_datetime):
        if not attr.startswith("_"):
            setattr(mod, attr, getattr(_real_datetime, attr))
    mod.date = FakeDate  # type: ignore[attr-defined]
    mod.datetime = FakeDatetime  # type: ignore[attr-defined]
    return mod


def _make_safe_import(module_overrides: Mapping[str, Any] | None = None) -> Any:
    overrides = dict(module_overrides or {})

    def _safe_import_impl(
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
        if name in overrides:
            return overrides[name]
        return __import__(name, globals_, locals_, fromlist, level)

    return _safe_import_impl


_safe_import = _make_safe_import()


def _build_safe_builtins(print_fn: Any, *, module_overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        "__import__": _make_safe_import(module_overrides) if module_overrides else _safe_import,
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
        "response_schemas": {
            "success": {
                "first_name": "string",
                "last_name": "string",
                "email": "string",
                "phone_number": "string",
                "birthday": "string",
                "sex": "string",
            }
        },
    },
    "show_account_passwords": {
        "app_name": "supervisor",
        "api_name": "show_account_passwords",
        "path": "/supervisor/account_passwords",
        "method": "GET",
        "description": "Show your supervisor's app account passwords.",
        "parameters": [],
        "response_schemas": {"success": [{"account_name": "string", "password": "string"}]},
    },
    "show_addresses": {
        "app_name": "supervisor",
        "api_name": "show_addresses",
        "path": "/supervisor/addresses",
        "method": "GET",
        "description": "Show your supervisor's saved addresses.",
        "parameters": [],
        "response_schemas": {
            "success": [
                {
                    "name": "string",
                    "street_address": "string",
                    "city": "string",
                    "state": "string",
                    "country": "string",
                    "zip_code": "integer",
                }
            ]
        },
    },
    "show_payment_cards": {
        "app_name": "supervisor",
        "api_name": "show_payment_cards",
        "path": "/supervisor/payment_cards",
        "method": "GET",
        "description": "Show your supervisor's saved payment cards.",
        "parameters": [],
        "response_schemas": {
            "success": [
                {
                    "owner_name": "string",
                    "card_name": "string",
                    "card_number": "integer",
                    "expiry_year": "integer",
                    "expiry_month": "integer",
                    "cvv_number": "integer",
                }
            ]
        },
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
    "search_api_docs": {
        "app_name": "api_docs",
        "api_name": "search_api_docs",
        "path": "/api_docs/search",
        "method": "GET",
        "description": "Search API documentation across all apps by keyword query.",
        "parameters": [
            {
                "name": "query",
                "type": "string",
                "required": False,
                "description": "Search keywords matching app name, endpoint name, description, path, or parameters.",
                "default": "",
                "constraints": [],
            },
            {
                "name": "page_index",
                "type": "integer",
                "required": False,
                "description": "Zero-based page index.",
                "default": 0,
                "constraints": ["value >= 0"],
            },
            {
                "name": "page_limit",
                "type": "integer",
                "required": False,
                "description": "Maximum number of API docs to return per page (1 to 20).",
                "default": 5,
                "constraints": ["value >= 1, <= 20"],
            },
        ],
        "response_schemas": {
            "success": [
                {
                    "app_name": "string",
                    "api_name": "string",
                    "path": "string",
                    "method": "string",
                    "description": "string",
                    "parameters": [],
                    "response_schemas": {},
                }
            ]
        },
    },
}
