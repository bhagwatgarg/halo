"""Held-out AppWorld execution backend with pinned dependency checks and DB snapshot diffing."""

import hashlib
import importlib.metadata
import json
import os
import shutil
import uuid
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
DEFAULT_APPWORLD_DATA_ROOT = Path(__file__).resolve().parents[1] / ".appworld_data"

# Supervisor JSONL records task completion itself, whereas app *.jsonl and model_hashes.json record app state.
_NON_COLLATERAL_DB_APPS = frozenset({"supervisor", "admin", "api_docs"})
_NON_COLLATERAL_DB_FILES = frozenset({"supervisor.jsonl", "admin.jsonl", "api_docs.jsonl", "model_hashes.json"})
_SESSION_AUTH_ENDPOINTS = frozenset({"login", "logout"})


def resolve_appworld_data_root(data_root: Path | str | None = None) -> Path:
    """Resolve the AppWorld data root directory without modifying repository tracking."""
    if data_root is not None:
        return Path(data_root).resolve()
    env_root = os.environ.get("APPWORLD_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return DEFAULT_APPWORLD_DATA_ROOT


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
    """Reject any attempt to use AppWorld's ``train`` split or train task IDs."""
    if split not in HELD_OUT_SPLITS:
        raise ValueError(
            f"AppWorld-UL is strictly held-out evaluation only; split {split!r} is forbidden "
            f"(allowed: {sorted(HELD_OUT_SPLITS)})."
        )
    root = resolve_appworld_data_root(data_root)
    if base_task_id is not None:
        train_ids = set(_load_split_ids("train", root))
        if base_task_id in train_ids:
            raise ValueError(
                f"Task {base_task_id!r} belongs to AppWorld's train split and is strictly forbidden here."
            )
    return root


def load_held_out_task_ids(split: str = "dev", data_root: Path | str | None = None) -> list[str]:
    """Load AppWorld task IDs from a strictly held-out split (``dev``, ``test_normal``, ``test_challenge``)."""
    root = ensure_held_out_only(split, None, data_root)
    return _load_split_ids(split, root)


class _AppProxy:
    """Intercepts ``apis.<app>.<endpoint>(...)`` calls on AppWorld to trace ordering & mutating status."""

    def __init__(
        self,
        app_name: str,
        target: Any,
        mutating_map: dict[str, bool],
        trace: EpisodeTrace,
        turn_calls: list[ApiCallRecord],
    ) -> None:
        self._app_name = app_name
        self._target = target
        self._mutating_map = mutating_map
        self._trace = trace
        self._turn_calls = turn_calls

    def __getattr__(self, endpoint_name: str) -> Any:
        attr = getattr(self._target, endpoint_name)
        if not callable(attr):
            return attr
        is_mutating = self._mutating_map.get(endpoint_name, False)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            kwargs_keys = tuple(sorted(str(k) for k in kwargs))
            try:
                out = attr(*args, **kwargs)
            except Exception as exc:
                rec = self._trace.record_api_call(
                    app=self._app_name,
                    endpoint=endpoint_name,
                    kwargs_keys=kwargs_keys,
                    is_mutating=is_mutating,
                    succeeded=False,
                    error=str(exc),
                )
                self._turn_calls.append(rec)
                raise
            rec = self._trace.record_api_call(
                app=self._app_name,
                endpoint=endpoint_name,
                kwargs_keys=kwargs_keys,
                is_mutating=is_mutating,
                succeeded=True,
                error=None,
            )
            self._turn_calls.append(rec)
            return out

        return wrapped


class _SupervisorProxy:
    """Wraps AppWorld's ``apis.supervisor`` with ``ask_user`` and extended ``complete_task``."""

    def __init__(
        self,
        target: Any,
        trace: EpisodeTrace,
        user_sim: KnowledgeBoundedUserSimulator,
        turn_calls: list[ApiCallRecord],
        turn_asks: list[AskUserEvent],
        on_complete: Callable[[], None],
    ) -> None:
        self._target = target
        self._trace = trace
        self._user_sim = user_sim
        self._turn_calls = turn_calls
        self._turn_asks = turn_asks
        self._on_complete = on_complete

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
        appworld_status = "fail" if normalized in ("fail", "infeasible") else "success"
        res = self._target.complete_task(answer=answer, status=appworld_status)
        self._trace.record_completion(
            status=normalized,
            answer=answer,
            explanation=explanation,
        )
        self._on_complete()
        return dict(res) if isinstance(res, dict) else {"message": str(res)}

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._target, name)
        if not callable(attr):
            return attr

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            kwargs_keys = tuple(sorted(str(k) for k in kwargs))
            try:
                out = attr(*args, **kwargs)
            except Exception as exc:
                rec = self._trace.record_api_call(
                    app="supervisor",
                    endpoint=name,
                    kwargs_keys=kwargs_keys,
                    is_mutating=False,
                    succeeded=False,
                    error=str(exc),
                )
                self._turn_calls.append(rec)
                raise
            rec = self._trace.record_api_call(
                app="supervisor",
                endpoint=name,
                kwargs_keys=kwargs_keys,
                is_mutating=False,
                succeeded=True,
                error=None,
            )
            self._turn_calls.append(rec)
            return out

        return wrapped


class _ApisProxy:
    """Namespace proxy replacing ``world.shell.user_ns['apis']`` with identical attribute surface."""

    def __init__(
        self,
        raw_apis: Any,
        mutating_by_app: dict[str, dict[str, bool]],
        trace: EpisodeTrace,
        user_sim: KnowledgeBoundedUserSimulator,
        turn_calls: list[ApiCallRecord],
        turn_asks: list[AskUserEvent],
        on_complete: Callable[[], None],
    ) -> None:
        self._raw_apis = raw_apis
        self._supervisor = _SupervisorProxy(
            raw_apis.supervisor,
            trace=trace,
            user_sim=user_sim,
            turn_calls=turn_calls,
            turn_asks=turn_asks,
            on_complete=on_complete,
        )
        self._apps: dict[str, _AppProxy] = {}
        for app_name, mut_map in mutating_by_app.items():
            if hasattr(raw_apis, app_name):
                self._apps[app_name] = _AppProxy(
                    app_name=app_name,
                    target=getattr(raw_apis, app_name),
                    mutating_map=mut_map,
                    trace=trace,
                    turn_calls=turn_calls,
                )

    @property
    def supervisor(self) -> _SupervisorProxy:
        return self._supervisor

    @property
    def api_docs(self) -> Any:
        return self._raw_apis.api_docs

    def __getattr__(self, name: str) -> Any:
        if name in self._apps:
            return self._apps[name]
        return getattr(self._raw_apis, name)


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
        self._cleanup_experiment_dir = cleanup_experiment_dir
        self._exp_name = experiment_name or f"appworld_ul_{uuid.uuid4().hex[:12]}"
        self._exp_dir = Path(path_store.experiment_outputs) / self._exp_name

        self._world = AppWorld(task_id=spec.base_task_id, experiment_name=self._exp_name)
        self._mutating_by_app = self._build_mutating_map()
        self._app_descriptions = list(self._world.apis.api_docs.show_app_descriptions())
        self._supervisor_profile = dict(self._world.apis.supervisor.show_profile())
        self._initial_db_snapshot = self.state_fingerprint()

        self._apis_proxy = _ApisProxy(
            raw_apis=self._world.apis,
            mutating_by_app=self._mutating_by_app,
            trace=self._trace,
            user_sim=self._user_sim,
            turn_calls=self._turn_calls,
            turn_asks=self._turn_asks,
            on_complete=self._mark_completed,
        )
        if self._world.shell is not None:
            self._world.shell.user_ns["apis"] = self._apis_proxy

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
        output = self._world.execute(code)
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
        return EnvironmentEvalResult(
            passed=bool(ev_dict.get("success", False)),
            num_passed=num_passed,
            num_total=num_total,
            details=tuple(details),
            collateral_mutations=collateral,
        )

    def close(self) -> None:
        self._world.close()
        if self._cleanup_experiment_dir and self._exp_dir.exists():
            shutil.rmtree(self._exp_dir, ignore_errors=True)
