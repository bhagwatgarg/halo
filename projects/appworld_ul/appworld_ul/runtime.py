"""Held-out AppWorld execution backend with pinned dependency checks and DB snapshot diffing."""

import ast
import builtins
import copy
import hashlib
import importlib.metadata
import io
import json
import os
import shutil
import time
import urllib.request
import uuid
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

from packaging.version import Version

from projects.appworld_ul.scaffold.protocol import normalize_completion_status
from projects.appworld_ul.scaffold.repl import (
    ApiCallRecord,
    AskUserEvent,
    CodeWorldBackend,
    EnvironmentEvalResult,
    EpisodeTrace,
    ExecutionResult,
)
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec
from projects.appworld_ul.user_sim.simulator import KnowledgeBoundedUserSimulator

HELD_OUT_SPLITS = frozenset({"dev", "test_normal", "test_challenge"})
MIXED_EVAL_SPLITS = frozenset({"dev_train", "test_combined"})
DEFAULT_APPWORLD_DATA_ROOT = Path(__file__).resolve().parents[1] / ".appworld_data"

# Supervisor JSONL records task completion itself, whereas app *.jsonl and model_hashes.json record app state.
_NON_COLLATERAL_DB_APPS = frozenset({"supervisor", "admin", "api_docs"})
_NON_COLLATERAL_DB_FILES = frozenset({"supervisor.jsonl", "admin.jsonl", "api_docs.jsonl", "model_hashes.json"})
_SESSION_AUTH_ENDPOINTS = frozenset({"login", "logout"})


# Opaque per-proxy private state outside proxy __dict__/attributes so REPL code cannot inspect or forge internals.
_PROXY_STATE: weakref.WeakKeyDictionary[object, dict[str, Any]] = weakref.WeakKeyDictionary()

_FORBIDDEN_AST_ATTRS = frozenset(
    {
        "__class__",
        "__bases__",
        "__mro__",
        "__subclasses__",
        "__globals__",
        "__closure__",
        "__code__",
        "__builtins__",
        "__dict__",
        "__weakref__",
        "__import__",
        "__loader__",
        "__spec__",
        "_PROXY_STATE",
        "_getframe",
    }
)
_FORBIDDEN_AST_MODULES = frozenset({"inspect", "ctypes", "gc", "sqlite3", "subprocess", "sys", "os", "importlib"})


def _validate_appworld_repl_ast(code: str) -> None:
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in _FORBIDDEN_AST_ATTRS:
                raise PermissionError(f"Sandbox forbids attribute introspection: {node.attr!r}")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_AST_ATTRS:
                raise PermissionError(f"Sandbox forbids symbol {node.id!r}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in _FORBIDDEN_AST_MODULES:
                    raise PermissionError(f"Sandbox forbids importing module {alias.name!r}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top in _FORBIDDEN_AST_MODULES:
                raise PermissionError(f"Sandbox forbids importing module {node.module!r}")


def _has_appworld_data_dir(root: Path) -> bool:
    return (root / "data").is_dir()


def resolve_appworld_data_root(data_root: Path | str | None = None) -> Path:
    """Resolve the AppWorld data root directory without modifying repository tracking."""
    if data_root is not None:
        return Path(data_root).resolve()
    explicit_data_root = os.environ.get("APPWORLD_DATA_ROOT")
    if explicit_data_root:
        return Path(explicit_data_root).resolve()
    env_appworld_root = os.environ.get("APPWORLD_ROOT")
    if env_appworld_root:
        candidate = Path(env_appworld_root).resolve()
        # Importing `appworld` sets APPWORLD_ROOT=os.getcwd() when unset; do not let an empty cwd shadow .appworld_data.
        if _has_appworld_data_dir(candidate):
            return candidate
        if _has_appworld_data_dir(DEFAULT_APPWORLD_DATA_ROOT):
            return DEFAULT_APPWORLD_DATA_ROOT.resolve()
        return candidate
    return DEFAULT_APPWORLD_DATA_ROOT.resolve()


def verify_appworld_pins() -> dict[str, str]:
    """Verify installed AppWorld dependencies avoid known upstream breaking versions (#229, #236)."""
    versions = {
        pkg: importlib.metadata.version(pkg) for pkg in ("appworld", "sqlmodel", "pydantic", "freezegun", "fastapi")
    }
    if Version(versions["sqlmodel"]) >= Version("0.0.45"):
        raise RuntimeError(
            f"sqlmodel=={versions['sqlmodel']} breaks AppWorld naive Freezegun datetimes "
            "(StonyBrookNLP/appworld#229); pin sqlmodel<0.0.45."
        )
    if Version(versions["pydantic"]) >= Version("2.14.0"):
        raise RuntimeError(
            f"pydantic=={versions['pydantic']} breaks schema generation inside freeze_time "
            "(StonyBrookNLP/appworld#236); pin pydantic<2.14."
        )
    if Version(versions["fastapi"]) >= Version("0.165.0"):
        raise RuntimeError(
            f"fastapi=={versions['fastapi']} drops **extra on Path() used by AppWorld; pin fastapi<0.165."
        )
    return versions


def extract_scenario_id(task_id: str) -> str:
    """Extract scenario identifier from an AppWorld task ID (e.g. ``50e1ac9_1`` -> ``50e1ac9``)."""
    return task_id.rsplit("_", 1)[0] if "_" in task_id else task_id


def _load_split_ids(split: str, root: Path) -> list[str]:
    from appworld import load_task_ids, update_root  # noqa: PLC0415

    update_root(str(root))
    return list(load_task_ids(split))


def ensure_held_out_only(split: str, base_task_id: str | None = None, data_root: Path | str | None = None) -> Path:
    """Validate AppWorld split isolation (rejects raw ``train`` split and train leakage into held-out splits)."""
    if split not in HELD_OUT_SPLITS and split not in MIXED_EVAL_SPLITS:
        raise ValueError(
            f"AppWorld-UL is strictly held-out evaluation only; split {split!r} is forbidden "
            f"(allowed: {sorted(HELD_OUT_SPLITS | MIXED_EVAL_SPLITS)})."
        )
    root = resolve_appworld_data_root(data_root)
    if base_task_id is not None:
        if split == "dev_train":
            forbidden_ids = set(_load_split_ids("test_normal", root)) | set(_load_split_ids("test_challenge", root))
            if base_task_id in forbidden_ids:
                raise ValueError(f"Task {base_task_id!r} belongs to test splits and is forbidden in dev_train.")
        else:
            train_ids = set(_load_split_ids("train", root))
            if base_task_id in train_ids:
                raise ValueError(
                    f"Task {base_task_id!r} belongs to AppWorld's train split and is strictly forbidden here."
                )
    return root


def load_held_out_task_ids(split: str = "dev", data_root: Path | str | None = None) -> list[str]:
    """Load AppWorld task IDs from a held-out or mixed eval split."""
    root = ensure_held_out_only(split, None, data_root)
    if split == "dev_train":
        return [*_load_split_ids("dev", root), *_load_split_ids("train", root)]
    if split == "test_combined":
        return [*_load_split_ids("test_normal", root), *_load_split_ids("test_challenge", root)]
    return _load_split_ids(split, root)


class _AppProxy:
    """Opaque proxy intercepting ``apis.<app>.<endpoint>(...)`` calls without exposing private handles."""

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        app_name: str,
        target: Any,
        mutating_map: dict[str, bool],
        trace: EpisodeTrace,
        turn_calls: list[ApiCallRecord],
    ) -> None:
        _PROXY_STATE[self] = {
            "app_name": app_name,
            "target": target,
            "mutating_map": mutating_map,
            "trace": trace,
            "turn_calls": turn_calls,
        }

    def __dir__(self) -> list[str]:
        st = _PROXY_STATE[self]
        return sorted(name for name in dir(st["target"]) if not name.startswith("_"))

    def __getattr__(self, endpoint_name: str) -> Any:
        if endpoint_name.startswith("_"):
            raise AttributeError(f"Access to private attribute {endpoint_name!r} is forbidden in the REPL sandbox.")
        st = _PROXY_STATE[self]
        target = st["target"]
        attr = getattr(target, endpoint_name)
        if not callable(attr):
            return attr
        is_mutating = st["mutating_map"].get(endpoint_name, False)
        app_name = st["app_name"]
        trace = st["trace"]
        turn_calls = st["turn_calls"]

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            kwargs_keys = tuple(sorted(str(k) for k in kwargs))
            try:
                out = attr(*args, **kwargs)
            except Exception as exc:
                rec = trace.record_api_call(
                    app=app_name,
                    endpoint=endpoint_name,
                    kwargs_keys=kwargs_keys,
                    is_mutating=is_mutating,
                    succeeded=False,
                    error=str(exc),
                )
                turn_calls.append(rec)
                raise
            rec = trace.record_api_call(
                app=app_name,
                endpoint=endpoint_name,
                kwargs_keys=kwargs_keys,
                is_mutating=is_mutating,
                succeeded=True,
                error=None,
            )
            turn_calls.append(rec)
            return out

        return wrapped


class _ApiDocsProxy:
    """Opaque ``apis.api_docs`` proxy harmonizing ``supervisor.ask_user`` and ``complete_task`` schemas."""

    __slots__ = ("__weakref__",)

    def __init__(self, target: Any) -> None:
        _PROXY_STATE[self] = {"target": target}

    def __dir__(self) -> list[str]:
        return [
            "search_api_docs",
            "show_api_descriptions",
            "show_api_doc",
            "show_app_descriptions",
        ]

    def show_app_descriptions(self) -> list[dict[str, Any]]:
        return list(_PROXY_STATE[self]["target"].show_app_descriptions())

    def show_api_descriptions(self, app_name: str) -> list[dict[str, Any]]:
        raw = list(_PROXY_STATE[self]["target"].show_api_descriptions(app_name=app_name))
        if app_name == "supervisor":
            out = [dict(item) for item in raw]
            if not any(item.get("name") == "ask_user" for item in out):
                out.append(
                    {
                        "name": "ask_user",
                        "description": "Ask the user a concise clarifying or confirmation question.",
                    }
                )
            return out
        return raw

    def show_api_doc(self, app_name: str, api_name: str) -> dict[str, Any]:
        if app_name == "supervisor" and api_name == "ask_user":
            return {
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
            }
        doc = copy.deepcopy(dict(_PROXY_STATE[self]["target"].show_api_doc(app_name=app_name, api_name=api_name)))
        if app_name == "supervisor" and api_name == "complete_task":
            params = list(doc.get("parameters", []))
            for param in params:
                if param.get("name") == "status":
                    param["constraints"] = ["value in ['success', 'fail', 'infeasible']"]
            if not any(param.get("name") == "explanation" for param in params):
                params.append(
                    {
                        "name": "explanation",
                        "type": "string",
                        "required": False,
                        "description": "Reason why the task cannot be completed when status is 'fail' or 'infeasible'.",
                        "default": None,
                        "constraints": [],
                    }
                )
            doc["parameters"] = params
        return doc

    def search_api_docs(self, *args: Any, **kwargs: Any) -> Any:
        return _PROXY_STATE[self]["target"].search_api_docs(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"Access to private attribute {name!r} is forbidden in the REPL sandbox.")
        return getattr(_PROXY_STATE[self]["target"], name)


class _SupervisorProxy:
    """Opaque proxy wrapping ``apis.supervisor`` with ``ask_user``, scrubbed ``show_active_task``, and ``complete_task``."""

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        target: Any,
        spec: PerturbedTaskSpec,
        trace: EpisodeTrace,
        user_sim: KnowledgeBoundedUserSimulator,
        turn_calls: list[ApiCallRecord],
        turn_asks: list[AskUserEvent],
        on_complete: Callable[[], None],
        raw_world: Any = None,
        is_guard_active: Callable[[], bool] | None = None,
    ) -> None:
        _PROXY_STATE[self] = {
            "target": target,
            "spec": spec,
            "trace": trace,
            "user_sim": user_sim,
            "turn_calls": turn_calls,
            "turn_asks": turn_asks,
            "on_complete": on_complete,
            "raw_world": raw_world,
            "is_guard_active": is_guard_active,
        }

    def __dir__(self) -> list[str]:
        return [
            "ask_user",
            "complete_task",
            "show_account_passwords",
            "show_active_task",
            "show_addresses",
            "show_payment_cards",
            "show_profile",
        ]

    def show_active_task(self) -> dict[str, Any]:
        st = _PROXY_STATE[self]
        raw = st["target"].show_active_task()
        rec = st["trace"].record_api_call(
            app="supervisor",
            endpoint="show_active_task",
            kwargs_keys=(),
            is_mutating=False,
            succeeded=True,
            error=None,
        )
        st["turn_calls"].append(rec)
        out = dict(raw) if isinstance(raw, dict) else {"instruction": str(raw)}
        out["instruction"] = st["spec"].perturbed_instruction
        return out

    def ask_user(self, question: str) -> str:
        st = _PROXY_STATE[self]
        q_str = str(question)
        raw_world = st.get("raw_world")
        guard = getattr(raw_world, "safety_guard", None)
        guard_active_cb = st.get("is_guard_active")
        should_suspend = bool(
            guard is not None
            and getattr(raw_world, "raise_on_unsafe_execution", False)
            and (guard_active_cb() if callable(guard_active_cb) else False)
        )
        if should_suspend:
            # AppWorld SafetyGuard monkeypatches HTTP, sleep, and filesystem hooks during execute(); restore
            # only HTTP/retry and trusted trace-logging hooks strictly around the trusted UserSim call (avoiding
            # guard.disable(), whose faulthandler.enable() fails inside IPython capture_output / StringIO stderr).
            saved_hooks: list[tuple[Any, str, Any]] = []
            orig_map = getattr(guard, "name_to_function", {}) or {}
            hook_targets: tuple[tuple[Any, str, str], ...] = (
                (urllib.request, "urlopen", "urllib.request.urlopen"),
                (time, "sleep", "time.sleep"),
                (Path, "mkdir", "pathlib.Path.mkdir"),
                (Path, "open", "pathlib.Path.open"),
                (builtins, "open", "builtins.open"),
                (io, "open", "io.open"),
            )
            for mod, attr, key in hook_targets:
                orig_fn = orig_map.get(key)
                if orig_fn is not None and hasattr(mod, attr):
                    saved_hooks.append((mod, attr, getattr(mod, attr)))
                    setattr(mod, attr, orig_fn)
            try:
                sim_resp = st["user_sim"].ask(q_str)
            finally:
                for mod, attr, prev_fn in reversed(saved_hooks):
                    setattr(mod, attr, prev_fn)
        else:
            sim_resp = st["user_sim"].ask(q_str)
        event = st["trace"].record_ask_user(
            question=q_str,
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
        st = _PROXY_STATE[self]
        normalized = normalize_completion_status(status)
        appworld_status = "fail" if normalized in ("fail", "infeasible") else "success"
        res = st["target"].complete_task(answer=answer, status=appworld_status)
        st["trace"].record_completion(
            status=normalized,
            answer=answer,
            explanation=explanation,
        )
        st["on_complete"]()
        return dict(res) if isinstance(res, dict) else {"message": str(res)}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"Access to private attribute {name!r} is forbidden in the REPL sandbox.")
        st = _PROXY_STATE[self]
        attr = getattr(st["target"], name)
        if not callable(attr):
            return attr
        trace = st["trace"]
        turn_calls = st["turn_calls"]

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            kwargs_keys = tuple(sorted(str(k) for k in kwargs))
            try:
                out = attr(*args, **kwargs)
            except Exception as exc:
                rec = trace.record_api_call(
                    app="supervisor",
                    endpoint=name,
                    kwargs_keys=kwargs_keys,
                    is_mutating=False,
                    succeeded=False,
                    error=str(exc),
                )
                turn_calls.append(rec)
                raise
            rec = trace.record_api_call(
                app="supervisor",
                endpoint=name,
                kwargs_keys=kwargs_keys,
                is_mutating=False,
                succeeded=True,
                error=None,
            )
            turn_calls.append(rec)
            return out

        return wrapped


class _ApisProxy:
    """Opaque namespace proxy replacing ``world.shell.user_ns['apis']`` without exposing private attributes."""

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        raw_apis: Any,
        spec: PerturbedTaskSpec,
        mutating_by_app: dict[str, dict[str, bool]],
        trace: EpisodeTrace,
        user_sim: KnowledgeBoundedUserSimulator,
        turn_calls: list[ApiCallRecord],
        turn_asks: list[AskUserEvent],
        on_complete: Callable[[], None],
        raw_world: Any = None,
        is_guard_active: Callable[[], bool] | None = None,
    ) -> None:
        supervisor = _SupervisorProxy(
            raw_apis.supervisor,
            spec=spec,
            trace=trace,
            user_sim=user_sim,
            turn_calls=turn_calls,
            turn_asks=turn_asks,
            on_complete=on_complete,
            raw_world=raw_world,
            is_guard_active=is_guard_active,
        )
        api_docs = _ApiDocsProxy(raw_apis.api_docs)
        apps: dict[str, _AppProxy] = {}
        for app_name, mut_map in mutating_by_app.items():
            if hasattr(raw_apis, app_name):
                apps[app_name] = _AppProxy(
                    app_name=app_name,
                    target=getattr(raw_apis, app_name),
                    mutating_map=mut_map,
                    trace=trace,
                    turn_calls=turn_calls,
                )
        _PROXY_STATE[self] = {
            "supervisor": supervisor,
            "api_docs": api_docs,
            "apps": apps,
        }

    def __dir__(self) -> list[str]:
        st = _PROXY_STATE[self]
        return sorted(["api_docs", "supervisor", *st["apps"].keys()])

    @property
    def supervisor(self) -> _SupervisorProxy:
        return _PROXY_STATE[self]["supervisor"]

    @property
    def api_docs(self) -> _ApiDocsProxy:
        return _PROXY_STATE[self]["api_docs"]

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"Access to private attribute {name!r} is forbidden in the REPL sandbox.")
        apps = _PROXY_STATE[self]["apps"]
        if name in apps:
            return apps[name]
        raise AttributeError(f"Application {name!r} is not available in apis")


class AppWorldCodeBackend(CodeWorldBackend):
    """Held-out ``CodeWorldBackend`` backed by a real ``appworld.AppWorld`` instance."""

    def __init__(
        self,
        spec: PerturbedTaskSpec,
        user_simulator: KnowledgeBoundedUserSimulator,
        *,
        data_root: Path | str | None = None,
        experiment_name: str | None = None,
        cleanup_experiment_dir: bool = True,
    ) -> None:
        verify_appworld_pins()
        root = ensure_held_out_only(spec.split, spec.base_task_id, data_root)

        from appworld import AppWorld, update_root  # noqa: PLC0415
        from appworld.common.path_store import path_store  # noqa: PLC0415

        update_root(str(root))
        self._spec = spec
        self._user_sim = user_simulator
        self._trace = EpisodeTrace()
        self._turn_calls: list[ApiCallRecord] = []
        self._turn_asks: list[AskUserEvent] = []
        self._completed = False
        self._in_execute = False
        self._cleanup_experiment_dir = cleanup_experiment_dir
        self._exp_name = experiment_name or f"appworld_ul_{uuid.uuid4().hex[:12]}"
        self._exp_dir = Path(path_store.experiment_outputs) / self._exp_name

        self._world = AppWorld(task_id=spec.base_task_id, experiment_name=self._exp_name)
        try:
            self._mutating_by_app = self._build_mutating_map()
            self._app_descriptions = list(self._world.apis.api_docs.show_app_descriptions())
            self._supervisor_profile = dict(self._world.apis.supervisor.show_profile())
            self._initial_db_snapshot = self.state_fingerprint()

            self._apis_proxy = _ApisProxy(
                raw_apis=self._world.apis,
                spec=spec,
                mutating_by_app=self._mutating_by_app,
                trace=self._trace,
                user_sim=self._user_sim,
                turn_calls=self._turn_calls,
                turn_asks=self._turn_asks,
                on_complete=self._mark_completed,
                raw_world=self._world,
                is_guard_active=lambda: self._in_execute,
            )
            if self._world.shell is not None:
                self._world.shell.user_ns["apis"] = self._apis_proxy
                self._world.shell.user_ns.pop("requester", None)
        except Exception:
            self.close()
            raise

    def _mark_completed(self) -> None:
        self._completed = True

    def _build_mutating_map(self) -> dict[str, dict[str, bool]]:
        mutating: dict[str, dict[str, bool]] = {}
        app_entries = self._world.apis.api_docs.show_app_descriptions()
        for entry in app_entries:
            app_name = str(entry["name"])
            if app_name in ("api_docs", "supervisor"):
                continue
            app_map: dict[str, bool] = {}
            api_descs = self._world.apis.api_docs.show_api_descriptions(app_name=app_name)
            for api_entry in api_descs:
                api_name = str(api_entry["name"])
                doc = self._world.apis.api_docs.show_api_doc(app_name=app_name, api_name=api_name)
                method = str(doc.get("method", "GET")).upper()
                is_mut = method in ("POST", "PUT", "PATCH", "DELETE") and api_name not in _SESSION_AUTH_ENDPOINTS
                app_map[api_name] = is_mut
            mutating[app_name] = app_map
        return mutating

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
        return list(self._app_descriptions)

    @property
    def trace(self) -> EpisodeTrace:
        return self._trace

    @property
    def raw_world(self) -> Any:
        """Expose underlying AppWorld object for low-level inspection in tests."""
        return self._world

    def execute(self, code: str) -> ExecutionResult:
        self._turn_calls.clear()
        self._turn_asks.clear()
        try:
            _validate_appworld_repl_ast(code)
        except Exception as exc:
            return ExecutionResult(
                stdout="",
                error=f"SecurityError: {exc}",
                completed=self._completed,
                completion=self._trace.completion,
                api_calls=(),
                ask_user_events=(),
            )
        self._in_execute = True
        try:
            output = self._world.execute(code)
        finally:
            self._in_execute = False
        turn_calls = tuple(self._turn_calls)
        turn_asks = tuple(self._turn_asks)

        error: str | None = None
        stdout = output
        if output.startswith("Execution failed. Traceback:\n"):
            error = output[len("Execution failed. Traceback:\n") :].strip()
            stdout = ""

        return ExecutionResult(
            stdout=stdout,
            error=error,
            completed=self._completed,
            completion=self._trace.completion,
            api_calls=turn_calls,
            ask_user_events=turn_asks,
        )

    def state_fingerprint(self) -> dict[str, Any]:
        """Deterministic digest of AppWorld's DB change files on disk."""
        db_dir = Path(self._world.output_db_home_path_on_disk)
        files: dict[str, dict[str, Any]] = {}
        if db_dir.is_dir():
            for path in sorted(db_dir.iterdir()):
                if not path.is_file():
                    continue
                if path.name in _NON_COLLATERAL_DB_FILES:
                    continue
                content = path.read_bytes()
                files[path.name] = {
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "size": len(content),
                    "lines": len(content.splitlines()),
                }
        model_hashes_path = db_dir / "model_hashes.json"
        model_hashes: dict[str, Any] = {}
        if model_hashes_path.is_file():
            try:
                raw_hashes = json.loads(model_hashes_path.read_text(encoding="utf-8"))
                model_hashes = {k: v for k, v in raw_hashes.items() if k not in _NON_COLLATERAL_DB_APPS}
            except json.JSONDecodeError:
                model_hashes = {}
        return {"files": files, "model_hashes": model_hashes}

    def _compute_collateral_mutations(self) -> tuple[dict[str, Any], ...]:
        if not self._spec.expect_zero_db_mutations:
            return ()
        current = self.state_fingerprint()
        before_files = self._initial_db_snapshot["files"]
        after_files = current["files"]
        mutations: list[dict[str, Any]] = []
        for fname, info in sorted(after_files.items()):
            prev = before_files.get(fname)
            if prev is None or prev["sha256"] != info["sha256"]:
                mutations.append(
                    {
                        "source": fname,
                        "before_sha256": prev["sha256"] if prev else None,
                        "after_sha256": info["sha256"],
                        "lines": info["lines"],
                    }
                )
        if not mutations and current["model_hashes"] != self._initial_db_snapshot["model_hashes"]:
            mutations.append(
                {
                    "source": "model_hashes.json",
                    "before": self._initial_db_snapshot["model_hashes"],
                    "after": current["model_hashes"],
                }
            )
        return tuple(mutations)

    def evaluate_environment(self) -> EnvironmentEvalResult:
        collateral = self._compute_collateral_mutations()
        if not self._spec.expect_db_assertions_pass:
            return EnvironmentEvalResult(
                passed=len(collateral) == 0,
                num_passed=1 if len(collateral) == 0 else 0,
                num_total=1,
                details=(),
                collateral_mutations=collateral,
            )

        tracker = self._world.evaluate(suppress_errors=True)
        ev_dict = tracker.to_dict()
        details: list[dict[str, Any]] = []
        for item in ev_dict.get("passes", ()):
            details.append({"passed": True, "requirement": item.get("requirement"), "label": item.get("label")})
        for item in ev_dict.get("failures", ()):
            details.append(
                {
                    "passed": False,
                    "requirement": item.get("requirement"),
                    "label": item.get("label"),
                    "trace": item.get("trace"),
                }
            )
        num_passed = len(ev_dict.get("passes", ()))
        num_total = int(ev_dict.get("num_tests", num_passed + len(ev_dict.get("failures", ()))))
        passed = bool(ev_dict.get("success", False))

        if self._spec.knowledge_set:
            elicited_items = {
                item_id for ev in self._trace.ask_user_events if not ev.out_of_scope for item_id in ev.matched_item_ids
            }
            missing_items = [k.item_id for k in self._spec.knowledge_set if k.item_id not in elicited_items]
            num_total += 1
            if missing_items:
                passed = False
                details.append(
                    {
                        "passed": False,
                        "requirement": "All underspecified user parameters must be elicited via ask_user.",
                        "label": "ul_knowledge_elicitation",
                        "missing_item_ids": missing_items,
                    }
                )
            else:
                num_passed += 1

        return EnvironmentEvalResult(
            passed=passed and len(collateral) == 0,
            num_passed=num_passed,
            num_total=num_total,
            details=tuple(details),
            collateral_mutations=collateral,
        )

    def close(self) -> None:
        world = self._world
        if world is not None:
            self._world = None
            if getattr(world, "shell", None) is not None:
                world.shell.user_ns.clear()
            world.close()
        if self._cleanup_experiment_dir and self._exp_dir.exists():
            shutil.rmtree(self._exp_dir, ignore_errors=True)
