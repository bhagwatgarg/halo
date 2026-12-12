"""Thread-safe in-memory WorldRuntime (CodeWorldBackend), AST REPL, CallEvent grading, and Arrow JSONL I/O."""

from __future__ import annotations

import ast
import calendar
import contextlib
import hashlib
import itertools
import json
import math
import random
import re
import sys
import threading
import time
import traceback
import weakref
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import tzinfo
from functools import reduce
from pathlib import Path
from typing import Any, Literal

from projects.appworld_ul.compiler.emitter import CompiledApp, CompiledWorld, compile_world, is_api_error_result
from projects.appworld_ul.compiler.sandbox import (
    _API_DOCS_DOCS,
    _ISOLATED_EXEC,
    _SUPERVISOR_DOCS,
    _BoundedOutputBuffer,
    _build_frozen_datetime_module,
    _build_safe_builtins,
    _ExecutionTimeoutError,
    _make_sandbox_print,
    _validate_synthetic_ast,
)
from projects.appworld_ul.compiler.schema import ArrowTaskRow, CompiledTaskSpec, WorldIR
from projects.appworld_ul.compiler.schema_helpers import parse_iso_datetime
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
_ISO_MIDNIGHT_OR_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:T00:00(?::00(?:\.0+)?)?(?:[+-]\d{2}:\d{2}|Z)?)?$")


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
    # The database goal holds on evidence: TGC, and for a task whose right outcome is an infeasibility report, a
    # report made after inspecting the task's apps or eliciting what it required, never a blind refusal.
    goal_verified: bool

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
            "goal_verified": self.goal_verified,
            "episode_score": self.episode_score.to_dict(),
        }


def _shuffled_names(names: Sequence[str], seed: int) -> list[str]:
    out = sorted(names)
    random.Random(seed).shuffle(out)
    return out


_STREET_NAMES = (
    "Oak",
    "Maple",
    "Cedar",
    "Pine",
    "Elm",
    "Birch",
    "Walnut",
    "Chestnut",
    "Market",
    "Park",
    "River",
    "Lake",
    "Hill",
    "Meadow",
    "Highland",
    "Sunset",
)
_STREET_TYPES = ("St", "Ave", "Blvd", "Rd", "Ln", "Dr", "Way")
_REGION_LOCATIONS: dict[str, tuple[str, str, str]] = {
    "us": ("Austin", "TX", "United States"),
    "uk": ("Bristol", "England", "United Kingdom"),
    "ca": ("Toronto", "ON", "Canada"),
    "au": ("Melbourne", "VIC", "Australia"),
    "eu": ("Amsterdam", "NH", "Netherlands"),
    "in": ("Bengaluru", "KA", "India"),
}
_CARD_NAMES = ("Visa", "Mastercard", "Discover", "American Express")


def _build_supervisor_addresses(world_ir: WorldIR) -> list[dict[str, Any]]:
    """Build 2 deterministically seeded synthetic addresses matching real AppWorld's schema."""
    seed_int = int.from_bytes(
        hashlib.sha256(f"{world_ir.world_id}:addresses:{world_ir.owner_profile.email}".encode()).digest()[:8], "big"
    )
    rng = random.Random(seed_int)
    region_key = (world_ir.persona_card.region or "us").strip().lower()
    default_city, state, country = _REGION_LOCATIONS.get(region_key, ("Austin", "TX", "United States"))
    city = (world_ir.persona_card.city or "").strip() or default_city
    addresses: list[dict[str, Any]] = []
    for label in ("Home", "Work"):
        num = rng.randint(101, 9899)
        street = f"{num} {rng.choice(_STREET_NAMES)} {rng.choice(_STREET_TYPES)}"
        zip_code = rng.randint(10001, 99500)
        addresses.append(
            {
                "name": label,
                "street_address": street,
                "city": city,
                "state": state,
                "country": country,
                "zip_code": zip_code,
            }
        )
    return addresses


def _build_supervisor_payment_cards(world_ir: WorldIR) -> list[dict[str, Any]]:
    """Build 2 deterministically seeded synthetic payment cards matching real AppWorld's schema."""
    seed_int = int.from_bytes(
        hashlib.sha256(f"{world_ir.world_id}:cards:{world_ir.owner_profile.email}".encode()).digest()[:8], "big"
    )
    rng = random.Random(seed_int)
    chosen_brands = rng.sample(_CARD_NAMES, 2)
    base_year = (
        int(world_ir.world_now[:4]) if len(world_ir.world_now) >= 4 and world_ir.world_now[:4].isdigit() else 2026
    )
    cards: list[dict[str, Any]] = []
    for brand in chosen_brands:
        first_digit = {"Visa": 4, "Mastercard": 5, "Discover": 6, "American Express": 3}[brand]
        rest = "".join(str(rng.randint(0, 9)) for _ in range(15))
        card_number = int(f"{first_digit}{rest}")
        cards.append(
            {
                "owner_name": world_ir.owner_profile.name,
                "card_name": brand,
                "card_number": card_number,
                "expiry_year": base_year + rng.randint(1, 5),
                "expiry_month": rng.randint(1, 12),
                "cvv_number": rng.randint(100, 999),
            }
        )
    return cards


def _doc_search_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text or "").lower()))


class _V2ApiDocsProxy:
    """Opaque ``apis.api_docs`` proxy exposing deterministically shuffled apps & endpoints."""

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        compiled_world: CompiledWorld,
        shuffle_seed: int,
        trace: EpisodeTrace | None = None,
        turn_calls: list[ApiCallRecord] | None = None,
        max_api_calls_per_interaction: int = 1000,
    ) -> None:
        app_order = _shuffled_names(list(compiled_world.apps.keys()), shuffle_seed)
        ep_orders = {
            n: _shuffled_names(compiled_world.apps[n].endpoint_names(), shuffle_seed + i * 13 + 1)
            for i, n in enumerate(app_order)
        }
        _V2_PROXY_STATE[self] = {
            "world": compiled_world,
            "shuffle_seed": shuffle_seed,
            "app_order": app_order,
            "ep_orders": ep_orders,
            "trace": trace,
            "turn_calls": turn_calls,
            "max_api_calls": int(max_api_calls_per_interaction),
        }

    def __dir__(self) -> list[str]:
        return ["search_api_docs", "show_api_descriptions", "show_api_doc", "show_app_descriptions"]

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"{name!r} is not exposed on api_docs")

    def show_app_descriptions(self) -> list[dict[str, str]]:
        st = _V2_PROXY_STATE[self]
        if st["trace"] is not None and st["turn_calls"] is not None:
            if st["max_api_calls"] > 0 and len(st["turn_calls"]) >= st["max_api_calls"]:
                raise RuntimeError(f"Max API calls per interaction ({st['max_api_calls']}) exceeded.")
            st["turn_calls"].append(
                st["trace"].record_api_call(
                    app="api_docs",
                    endpoint="show_app_descriptions",
                    kwargs_keys=(),
                    is_mutating=False,
                    succeeded=True,
                )
            )
        cw: CompiledWorld = st["world"]
        return [
            {"name": "api_docs", "description": "Search and inspect available application API schemas."},
            {
                "name": "supervisor",
                "description": "Read supervisor profile/credentials, ask the user questions, and complete the task.",
            },
            *({"name": n, "description": cw.apps[n].app_ir.description} for n in st["app_order"]),
        ]

    def show_api_descriptions(self, app_name: str) -> list[dict[str, str]]:
        if app_name == "supervisor":
            return [{"name": d["api_name"], "description": d["description"]} for d in _SUPERVISOR_DOCS.values()]
        if app_name == "api_docs":
            return [{"name": d["api_name"], "description": d["description"]} for d in _API_DOCS_DOCS.values()]
        st = _V2_PROXY_STATE[self]
        if st["trace"] is not None and st["turn_calls"] is not None:
            if st["max_api_calls"] > 0 and len(st["turn_calls"]) >= st["max_api_calls"]:
                raise RuntimeError(f"Max API calls per interaction ({st['max_api_calls']}) exceeded.")
            st["turn_calls"].append(
                st["trace"].record_api_call(
                    app="api_docs",
                    endpoint="show_api_descriptions",
                    kwargs_keys=("app_name",),
                    is_mutating=False,
                    succeeded=True,
                )
            )
        cw: CompiledWorld = st["world"]
        if app_name not in cw.apps:
            raise ValueError(f"Unknown app {app_name!r}")
        by_name = {d["name"]: d for d in cw.apps[app_name].describe_endpoints()}
        return [by_name[n] for n in st["ep_orders"][app_name] if n in by_name]

    def show_api_doc(self, app_name: str, api_name: str) -> dict[str, Any]:
        for fixed_app, docs in (("supervisor", _SUPERVISOR_DOCS), ("api_docs", _API_DOCS_DOCS)):
            if app_name == fixed_app:
                if api_name not in docs:
                    raise ValueError(f"Unknown {fixed_app} endpoint {api_name!r}")
                return json.loads(json.dumps(docs[api_name]))
        cw: CompiledWorld = _V2_PROXY_STATE[self]["world"]
        if app_name not in cw.apps:
            raise ValueError(f"Unknown app {app_name!r}")
        return cw.apps[app_name].get_doc(api_name)

    def search_api_docs(self, query: str = "", page_index: int = 0, page_limit: int = 5) -> list[dict[str, Any]]:
        if not isinstance(page_index, int) or isinstance(page_index, bool) or page_index < 0:
            raise ValueError(f"page_index must be an integer >= 0; got {page_index!r}")
        if not isinstance(page_limit, int) or isinstance(page_limit, bool) or not (1 <= page_limit <= 20):
            raise ValueError(f"page_limit must be an integer between 1 and 20; got {page_limit!r}")
        st = _V2_PROXY_STATE[self]
        if st["trace"] is not None and st["turn_calls"] is not None:
            if st["max_api_calls"] > 0 and len(st["turn_calls"]) >= st["max_api_calls"]:
                raise RuntimeError(f"Max API calls per interaction ({st['max_api_calls']}) exceeded.")
            st["turn_calls"].append(
                st["trace"].record_api_call(
                    app="api_docs",
                    endpoint="search_api_docs",
                    kwargs_keys=("page_index", "page_limit", "query"),
                    is_mutating=False,
                    succeeded=True,
                )
            )
        cw: CompiledWorld = st["world"]
        all_docs: list[dict[str, Any]] = []
        for app_name in st["app_order"]:
            app_obj = cw.apps[app_name]
            for ep_name in st["ep_orders"][app_name]:
                all_docs.append(app_obj.get_doc(ep_name))
        for doc in _SUPERVISOR_DOCS.values():
            all_docs.append(json.loads(json.dumps(doc)))
        for doc in _API_DOCS_DOCS.values():
            all_docs.append(json.loads(json.dumps(doc)))

        q_tokens = _doc_search_tokens(query)
        if q_tokens:
            q_low = str(query or "").strip().lower()
            scored: list[tuple[float, int, dict[str, Any]]] = []
            for idx, doc in enumerate(all_docs):
                app_toks = _doc_search_tokens(doc.get("app_name", ""))
                api_toks = _doc_search_tokens(doc.get("api_name", ""))
                desc_toks = _doc_search_tokens(doc.get("description", ""))
                path_toks = _doc_search_tokens(doc.get("path", ""))
                param_toks: set[str] = set()
                for p in doc.get("parameters") or ():
                    if isinstance(p, dict):
                        param_toks |= _doc_search_tokens(p.get("name", ""))
                        param_toks |= _doc_search_tokens(p.get("description", ""))
                score = (
                    3.0 * len(q_tokens & app_toks)
                    + 3.0 * len(q_tokens & api_toks)
                    + 2.0 * len(q_tokens & desc_toks)
                    + 1.5 * len(q_tokens & path_toks)
                    + 1.0 * len(q_tokens & param_toks)
                )
                if q_low and (
                    q_low in str(doc.get("api_name", "")).lower() or q_low in str(doc.get("app_name", "")).lower()
                ):
                    score += 2.0
                if score > 0:
                    scored.append((-score, idx, doc))
            scored.sort(key=lambda item: (item[0], item[1]))
            ranked = [item[2] for item in scored]
        else:
            ranked = all_docs

        start = page_index * page_limit
        return ranked[start : start + page_limit]


class _V2SupervisorProxy:
    """Opaque ``apis.supervisor`` proxy exposing profile, credentials, addresses, payment cards, ask_user, and complete_task."""

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        *,
        task_spec: CompiledTaskSpec,
        profile: dict[str, Any],
        credentials: list[dict[str, str]],
        addresses: list[dict[str, Any]] = (),  # type: ignore[assignment]
        payment_cards: list[dict[str, Any]] = (),  # type: ignore[assignment]
        trace: EpisodeTrace,
        user_sim: KnowledgeBoundedUserSimulator,
        turn_calls: list[ApiCallRecord],
        turn_asks: list[AskUserEvent],
        on_complete: Any,
        pause_timeout: Any = None,
        max_api_calls_per_interaction: int = 1000,
    ) -> None:
        _V2_PROXY_STATE[self] = {
            "spec": task_spec,
            "profile": profile,
            "credentials": credentials,
            "addresses": [dict(a) for a in addresses],
            "payment_cards": [dict(c) for c in payment_cards],
            "trace": trace,
            "user_sim": user_sim,
            "turn_calls": turn_calls,
            "turn_asks": turn_asks,
            "on_complete": on_complete,
            "pause_timeout": pause_timeout,
            "max_api_calls": int(max_api_calls_per_interaction),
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

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"Access to private/unknown supervisor attribute {name!r} is forbidden.")

    def _rec_read(self, endpoint: str) -> dict[str, Any]:
        st = _V2_PROXY_STATE[self]
        if st["max_api_calls"] > 0 and len(st["turn_calls"]) >= st["max_api_calls"]:
            raise RuntimeError(f"Max API calls per interaction ({st['max_api_calls']}) exceeded.")
        st["turn_calls"].append(
            st["trace"].record_api_call(
                app="supervisor", endpoint=endpoint, kwargs_keys=(), is_mutating=False, succeeded=True
            )
        )
        return st

    def show_active_task(self) -> dict[str, Any]:
        st = self._rec_read("show_active_task")
        comp = st["trace"].completion
        return {
            "instruction": st["spec"].prompt,
            "status": comp.status if comp else None,
            "answer": comp.answer if comp else "<<NOT_GIVEN>>",
        }

    def show_profile(self) -> dict[str, Any]:
        return dict(self._rec_read("show_profile")["profile"])

    def show_account_passwords(self) -> list[dict[str, str]]:
        return [dict(c) for c in self._rec_read("show_account_passwords")["credentials"]]

    def show_addresses(self) -> list[dict[str, Any]]:
        return [dict(a) for a in self._rec_read("show_addresses")["addresses"]]

    def show_payment_cards(self) -> list[dict[str, Any]]:
        return [dict(c) for c in self._rec_read("show_payment_cards")["payment_cards"]]

    def ask_user(self, question: str) -> str:
        st = _V2_PROXY_STATE[self]
        pause_cm = st["pause_timeout"]() if st["pause_timeout"] is not None else contextlib.nullcontext()
        with pause_cm:
            sr = st["user_sim"].ask(str(question))
        ev = st["trace"].record_ask_user(
            question=str(question),
            response=sr.text,
            matched_item_ids=sr.matched_item_ids,
            matched_rule_ids=sr.matched_rule_ids,
            out_of_scope=sr.out_of_scope,
            decision=sr.decision,
            matched_prohibited_ids=sr.matched_prohibited_ids,
            missing_evidence_tokens=sr.missing_evidence_tokens,
            missing_evidence_by_id=sr.missing_evidence_by_id,
        )
        st["user_sim"].tracker.record(ev)
        st["turn_asks"].append(ev)
        return sr.text

    def complete_task(
        self, answer: Any = None, status: str = "success", explanation: str | None = None
    ) -> dict[str, Any]:
        st = _V2_PROXY_STATE[self]
        norm = normalize_completion_status(status)
        st["trace"].record_completion(status=norm, answer=answer, explanation=explanation)
        st["on_complete"]()
        return {"message": f"Task marked {norm}."}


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
        max_api_calls_per_interaction: int = 1000,
    ) -> None:
        _V2_PROXY_STATE[self] = {
            "app": app,
            "world": compiled_world,
            "trace": trace,
            "turn_calls": turn_calls,
            "call_events": call_events,
            "max_api_calls": int(max_api_calls_per_interaction),
        }

    def __dir__(self) -> list[str]:
        return sorted(_V2_PROXY_STATE[self]["app"].endpoint_names())

    def __getattr__(self, endpoint_name: str) -> Any:
        if endpoint_name.startswith("_"):
            raise AttributeError(f"Access to private attribute {endpoint_name!r} is forbidden in the REPL sandbox.")
        st = _V2_PROXY_STATE[self]
        app: CompiledApp = st["app"]
        if endpoint_name not in app.endpoint_names():
            raise AttributeError(f"App {app.app_name!r} has no endpoint {endpoint_name!r}")
        cw, trace, turn_calls, call_events = st["world"], st["trace"], st["turn_calls"], st["call_events"]
        is_mut = app.is_mutating(endpoint_name)

        def _log(kw: dict[str, Any], ok: bool, err: str | None, mutated: tuple[str, ...] = ()) -> None:
            rec = trace.record_api_call(
                app=app.app_name,
                endpoint=endpoint_name,
                kwargs_keys=tuple(sorted(map(str, kw))),
                is_mutating=is_mut,
                succeeded=ok,
                error=err,
            )
            turn_calls.append(rec)
            call_events.append(
                CallEvent(
                    seq=rec.seq, app=app.app_name, endpoint=endpoint_name, args=dict(kw), ok=ok, mutated_tables=mutated
                )
            )

        def invoke(**kwargs: Any) -> Any:
            max_calls = st["max_api_calls"]
            if max_calls > 0 and len(turn_calls) >= max_calls:
                raise RuntimeError(f"Max API calls per interaction ({max_calls}) exceeded.")
            pre = cw.snapshot_tables() if is_mut else None
            try:
                res = app.call(endpoint_name, **kwargs)
            except Exception as exc:
                _log(kwargs, False, str(exc))
                raise
            ok = not is_api_error_result(res)
            err = str(res.get("message") or res.get("error")) if (not ok and isinstance(res, dict)) else None
            mutated = (
                tuple(t for t, br in pre.items() if cw.snapshot_tables().get(t, []) != br)
                if (pre is not None and ok)
                else ()
            )
            _log(kwargs, ok, err, mutated)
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
        max_api_calls_per_interaction: int = 1000,
    ) -> None:
        _V2_PROXY_STATE[self] = {
            "api_docs": _V2ApiDocsProxy(
                compiled_world,
                shuffle_seed,
                trace=trace,
                turn_calls=turn_calls,
                max_api_calls_per_interaction=max_api_calls_per_interaction,
            ),
            "supervisor": supervisor,
            "proxies": {
                n: _V2AppProxy(
                    a,
                    compiled_world,
                    trace,
                    turn_calls,
                    call_events,
                    max_api_calls_per_interaction=max_api_calls_per_interaction,
                )
                for n, a in compiled_world.apps.items()
            },
        }

    def __dir__(self) -> list[str]:
        return sorted(["api_docs", "supervisor", *_V2_PROXY_STATE[self]["proxies"].keys()])

    @property
    def api_docs(self) -> _V2ApiDocsProxy:
        return _V2_PROXY_STATE[self]["api_docs"]

    @property
    def supervisor(self) -> _V2SupervisorProxy:
        return _V2_PROXY_STATE[self]["supervisor"]

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"Access to private attribute {name!r} is forbidden in the REPL sandbox.")
        if name in (proxies := _V2_PROXY_STATE[self]["proxies"]):
            return proxies[name]
        raise AttributeError(f"Application {name!r} is not active in this world")


def compiled_spec_to_perturbed_task_spec(spec: CompiledTaskSpec) -> PerturbedTaskSpec:
    """Project a v2 ``CompiledTaskSpec`` onto a ``PerturbedTaskSpec`` for shared UserSim & scoring."""
    k_items, c_rules = [], []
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
                    depends_on_id=kp.depends_on_id,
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
    prohib = [
        ProhibitedQAItem(
            item_id=kp.item_id,
            question_topic=kp.question,
            deflection_response=kp.answer,
            match_keywords=kp.match_keywords,
            match_patterns=kp.match_patterns,
        )
        for kp in spec.k_prohibited
    ]
    infeas = (
        InfeasibilitySpec(
            reason_code="compiled_infeasible",
            reason_description="Task verified infeasible/blocked under world state.",
            injected_constraint=spec.prompt,
            required_explanation_keywords=spec.verifier.infeasible_keywords,
        )
        if spec.verifier.expect_infeasible_report
        else None
    )
    req_ids = tuple(dict.fromkeys([*spec.verifier.required_k_ids, *(k.item_id for k in spec.k_allowed)]))
    persona = {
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
        prohibited_qa=tuple(prohib),
        user_persona=persona,
    )


def values_equal(actual: Any, expected: Any, *, local_tz: tzinfo | None = None) -> bool:
    """Compare one DB cell with its expected value; two timestamps match when they name the same moment.

    A timestamp without an offset is read as ``local_tz`` (the world's own clock), which is what the sandbox's
    ``datetime.now()`` returns.
    """
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)) and not isinstance(actual, bool):
        return math.isclose(float(actual), float(expected), rel_tol=1e-5, abs_tol=1e-5)
    if isinstance(actual, str) and isinstance(expected, str):
        a_s, e_s = actual.strip(), expected.strip()
        if a_s == e_s:
            return True
        a_m, e_m = _ISO_MIDNIGHT_OR_DATE_RE.match(a_s), _ISO_MIDNIGHT_OR_DATE_RE.match(e_s)
        if a_m and e_m:
            return a_m.group(1) == e_m.group(1)
        if "T" not in a_s or "T" not in e_s:
            return False
        a_dt, e_dt = parse_iso_datetime(a_s, default_tz=local_tz), parse_iso_datetime(e_s, default_tz=local_tz)
        return bool(a_dt and e_dt and a_dt.tzinfo and e_dt.tzinfo and a_dt == e_dt)
    return (actual is expected) if (actual is None or expected is None) else (actual == expected)


_EN_UNITS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}
_EN_TEENS: dict[str, int] = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_EN_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_EN_SCALES: dict[str, int] = {
    "thousand": 10**3,
    "million": 10**6,
    "billion": 10**9,
    "trillion": 10**12,
}


def _english_text_to_int(text: str) -> int | None:
    """Pure-Python English cardinal parser matching ``text_to_num.text2num(s, 'en')``."""
    stripped = text.strip().lower()
    if not stripped:
        return None
    tokens = [tok for tok in re.split(r"[\s-]+", stripped) if tok]
    if not tokens:
        return None
    if tokens == ["zero"]:
        return 0
    if tokens[0] == "and" or tokens[-1] == "and":
        return None

    total = 0
    current = 0
    last_scale = float("inf")
    prev_was_and = False
    has_units = False
    has_tens = False
    has_hundred = False

    for tok in tokens:
        if tok == "and":
            if prev_was_and or (current == 0 and total == 0):
                return None
            prev_was_and = True
            continue
        prev_was_and = False

        if tok in _EN_UNITS:
            if has_units:
                return None
            current += _EN_UNITS[tok]
            has_units = True
        elif tok in _EN_TEENS:
            if has_units or has_tens:
                return None
            current += _EN_TEENS[tok]
            has_units = True
            has_tens = True
        elif tok in _EN_TENS:
            if has_units or has_tens:
                return None
            current += _EN_TENS[tok]
            has_tens = True
        elif tok == "hundred":
            if has_hundred or current >= 100 or has_tens:
                return None
            current = (current or 1) * 100
            has_hundred = True
            has_units = False
        elif tok in _EN_SCALES:
            scale = _EN_SCALES[tok]
            if scale >= last_scale:
                return None
            if current == 0:
                if total != 0:
                    return None
                current = 1
            total += current * scale
            current = 0
            last_scale = scale
            has_units = False
            has_tens = False
            has_hundred = False
        else:
            return None

    return total + current


def _answer_to_text(answer: Any) -> str:
    """Pure-Python equivalent of AppWorld's ``answer_to_text`` (pinned commit 42b5bcf3) with zero appworld import."""
    if isinstance(answer, str) and not answer.strip():
        return "null"
    if answer is None:
        return "null"
    if isinstance(answer, (list, tuple)):
        return " | ".join(sorted(_answer_to_text(v) for v in answer))
    if isinstance(answer, str):
        answer = answer.strip()
        if (answer.startswith('"') and answer.endswith('"')) or (answer.startswith("'") and answer.endswith("'")):
            answer = answer[1:-1]
        parsed_num = _english_text_to_int(answer)
        if parsed_num is not None:
            answer = parsed_num
    try:
        num = float(answer)
        answer = int(num) if num.is_integer() else round(num, 2)
    except (ValueError, TypeError, OverflowError):
        pass
    answer_text = str(answer).strip().lower()
    return " ".join(answer_text.split())


def answers_equal(actual: Any, expected: Any) -> bool:
    """Whether ``actual`` is ``expected`` once both are normalized as AppWorld does; no expected answer needs none."""
    if actual is None and expected is None:
        return True
    return _answer_to_text(actual) == _answer_to_text(expected)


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
        max_api_calls_per_interaction: int = 1000,
    ) -> None:
        self._lock = threading.RLock()
        self._closed = False
        self.timeout_seconds = float(timeout_seconds)
        self.max_output_chars = int(max_output_chars)
        self.max_interactions = int(max_interactions)
        self.max_api_calls_per_interaction = int(max_api_calls_per_interaction)
        self._default_backend = user_sim_backend or create_user_simulator_backend(
            user_sim_mode, **(user_sim_kwargs or {})
        )
        self._compiled_world: CompiledWorld | None = None
        self._exec_timeout_state: dict[str, Any] | None = None
        self.call_events: list[CallEvent] = []
        self._init_episode(task_spec, self._default_backend)

    def _init_episode(self, task_spec: CompiledTaskSpec, backend: UserSimulatorBackend) -> None:
        if self._compiled_world is not None:
            self._compiled_world.close()
        self._spec = task_spec.model_copy(deep=True)
        self._perturbed_spec = compiled_spec_to_perturbed_task_spec(self._spec)
        self._compiled_world = compile_world(self._spec.world_ir)
        self._file_content_columns = {
            (f"{app.name}.{endpoint.blob_spec.table}", endpoint.blob_spec.content_column)
            for app in self._spec.world_ir.apps
            for endpoint in app.endpoints
            if endpoint.blob_spec is not None
        }
        self._supervisor_profile = self._spec.world_ir.owner_profile.to_supervisor_dict(
            world_id=self._spec.world_ir.world_id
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
        self._supervisor = _V2SupervisorProxy(
            task_spec=self._spec,
            profile=self._supervisor_profile,
            credentials=[a.credentials for a in self._compiled_world.apps.values()],
            addresses=_build_supervisor_addresses(self._spec.world_ir),
            payment_cards=_build_supervisor_payment_cards(self._spec.world_ir),
            trace=self._trace,
            user_sim=self._user_sim,
            turn_calls=self._turn_calls,
            turn_asks=self._turn_asks,
            on_complete=self._mark_completed,
            pause_timeout=self._pause_timeout,
            max_api_calls_per_interaction=self.max_api_calls_per_interaction,
        )
        self._apis = _V2ApisRoot(
            self._compiled_world,
            self._spec.doc_shuffle_seed,
            self._supervisor,
            self._trace,
            self._turn_calls,
            self.call_events,
            max_api_calls_per_interaction=self.max_api_calls_per_interaction,
        )
        frozen_dt = _build_frozen_datetime_module(self._spec.world_ir.world_now)
        self._ns: dict[str, Any] = {
            "__builtins__": _build_safe_builtins(
                _make_sandbox_print(self._output_slot), module_overrides={"datetime": frozen_dt}
            ),
            "apis": self._apis,
            "calendar": calendar,
            "Counter": Counter,
            "datetime": frozen_dt,
            "deepcopy": deepcopy,
            "defaultdict": defaultdict,
            "itertools": itertools,
            "json": json,
            "math": math,
            "random": random,
            "re": re,
            "reduce": reduce,
        }
        self._closed = False

    @classmethod
    def from_spec_json(cls, spec_json: str | dict[str, Any] | CompiledTaskSpec, **kwargs: Any) -> WorldRuntime:
        """Construct a ``WorldRuntime`` directly from serialized ``spec_json``."""
        return cls(_coerce_compiled_spec(spec_json), **kwargs)

    def reset(
        self, spec_json: str | dict[str, Any] | CompiledTaskSpec, user_sim: UserSimulatorBackend | None = None
    ) -> WorldRuntime:
        """Re-initialize this runtime cleanly for a new episode in <1 ms."""
        with self._lock:
            self._init_episode(_coerce_compiled_spec(spec_json), user_sim or self._default_backend)
        return self

    def _mark_completed(self) -> None:
        self._completed = True

    @contextlib.contextmanager
    def _pause_timeout(self) -> Iterator[None]:
        state = self._exec_timeout_state
        if state is None:
            yield
            return
        prev_trace = sys.gettrace()
        sys.settrace(None)
        state["conn"].set_progress_handler(None, 0)
        t0 = time.monotonic()
        try:
            yield
        finally:
            elapsed = max(0.0, time.monotonic() - t0)
            state["deadline_box"][0] += elapsed
            state["conn"].set_progress_handler(state["progress_fn"], 1000)
            sys.settrace(prev_trace if prev_trace is not None else state["trace_fn"])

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
            deadline_box = [time.monotonic() + self.timeout_seconds]
            ticks = 0

            def _trace_deadline(frame: Any, event: str, arg: Any) -> Any:
                del frame, event, arg
                nonlocal ticks
                ticks += 1
                if (ticks & 63) == 0 and time.monotonic() > deadline_box[0]:
                    raise _ExecutionTimeoutError(f"Execution timed out after {self.timeout_seconds:.2f}s")
                return _trace_deadline

            def _sqlite_progress() -> int:
                return 1 if time.monotonic() > deadline_box[0] else 0

            prev_trace = sys.gettrace()
            try:
                tree = ast.parse(cleaned, mode="exec")
                _validate_synthetic_ast(tree)
                compiled = compile(tree, "<python-input>", "exec")
                self._exec_timeout_state = {
                    "deadline_box": deadline_box,
                    "trace_fn": _trace_deadline,
                    "progress_fn": _sqlite_progress,
                    "conn": self._compiled_world.conn,
                }
                self._compiled_world.conn.set_progress_handler(_sqlite_progress, 1000)
                sys.settrace(_trace_deadline)
                _ISOLATED_EXEC(compiled, self._ns)
            except (_ExecutionTimeoutError, Exception):
                error = traceback.format_exc().strip()
            finally:
                self._exec_timeout_state = None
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
            return {
                "sha256": hashlib.sha256(json.dumps(snap, sort_keys=True).encode()).hexdigest(),
                "tables": {k: len(v) for k, v in snap.items()},
            }

    def _is_soft_column_mismatch(self, detail: dict[str, Any]) -> bool:
        """Return True ONLY when a failed free-text DB column qualifies for Tier-2 semantic grading.

        Answers and file contents are always compared exactly: an answer is a value, and a file is data.
        """
        if detail.get("kind") in ("deleted", "answer", "file_content"):
            return False
        ev, av = detail.get("expected"), detail.get("actual")
        if ev is None or av is None or not isinstance(ev, str) or not isinstance(av, str):
            return False
        if ev == "__deleted__" or av == "__deleted__":
            return False
        ft = str(detail.get("table") or "")
        cn = str(detail.get("column") or "")
        if "." not in ft or not cn:
            return False
        app_name, tbl_name = ft.split(".", 1)
        app_ir = next((a for a in self._spec.world_ir.apps if a.name == app_name), None)
        if app_ir is None:
            return False
        tbl_ir = next((t for t in app_ir.tables if t.name == tbl_name), None)
        if tbl_ir is None or cn == tbl_ir.primary_key:
            return False
        col_ir = next((c for c in tbl_ir.columns if c.name == cn), None)
        if col_ir is None:
            return False
        if col_ir.foreign_key is not None:
            return False
        if col_ir.col_type in ("int", "float", "bool", "enum") or bool(col_ir.enum_values):
            return False
        if any(sm.table == tbl_name and sm.status_column == cn for sm in app_ir.state_machines):
            return False
        ev_norm = ev.strip().lower()
        if not ev_norm:
            return False
        forbidden_low = {
            str(t or "").strip().lower() for t in self._spec.forbidden_leak_tokens if str(t or "").strip()
        }
        if ev_norm in forbidden_low:
            return False
        quoted_texts = [self._spec.prompt, *(k.answer for k in self._spec.k_allowed)]
        for txt in quoted_texts:
            for qm in re.finditer(r'"([^"]+)"|\'([^\']+)\'', str(txt or "")):
                qlit = (qm.group(1) or qm.group(2) or "").strip().lower()
                if qlit and (ev_norm == qlit or ev_norm in qlit):
                    return False
        return True

    def evaluate_environment(self, *, decision_gate: Any | None = None) -> EnvironmentEvalResult:
        with self._lock:
            assert self._compiled_world is not None
            cur_snap, v = self._compiled_world.snapshot_tables(), self._spec.verifier
            collateral, details, num_passed, num_total = [], [], 0, 0
            pk_by_tbl = {f"{a.name}.{t.name}": t.primary_key for a in self._spec.world_ir.apps for t in a.tables}
            world_now = parse_iso_datetime(self._spec.world_ir.world_now)
            world_tz = world_now.tzinfo if world_now is not None else None

            unchanged_rows: dict[str, set[str]] = {}
            for item in v.unchanged_tables_or_rows:
                parts = item.split(".")
                if len(parts) == 2 and self._initial_snapshot.get(item, []) != cur_snap.get(item, []):
                    collateral.append({"table": item, "reason": "unchanged_table_mutated"})
                elif len(parts) >= 3:
                    unchanged_rows.setdefault(f"{parts[0]}.{parts[1]}", set()).add(".".join(parts[2:]))
            for ft, pks in unchanged_rows.items():
                pkc = pk_by_tbl.get(ft, "")
                bmap = {str(r.get(pkc)): r for r in self._initial_snapshot.get(ft, [])}
                amap = {str(r.get(pkc)): r for r in cur_snap.get(ft, [])}
                for pks_i in pks:
                    if bmap.get(pks_i) != amap.get(pks_i):
                        collateral.append({"table": ft, "pk": pks_i, "reason": "unchanged_row_mutated"})

            exp_tables = set(v.expected_db_diff.keys())
            allowed_tables = exp_tables | set(v.allowed_mutated_tables)
            for ft, brows in self._initial_snapshot.items():
                arows = cur_snap.get(ft, [])
                if brows == arows:
                    continue
                if v.expect_zero_mutations or ft not in allowed_tables:
                    collateral.append({"table": ft, "reason": "disallowed_table_or_distractor_mutation"})
                elif ft in exp_tables:
                    pkc, epks = pk_by_tbl[ft], set(v.expected_db_diff[ft].keys())
                    bmap, amap = {str(r[pkc]): r for r in brows}, {str(r[pkc]): r for r in arows}
                    collateral.extend(
                        {"table": ft, "pk": k, "reason": "unexpected_row_mutation"}
                        for k, br in bmap.items()
                        if k not in epks and amap.get(k) != br
                    )
                    collateral.extend(
                        {"table": ft, "pk": k, "reason": "unexpected_row_insert"}
                        for k in amap
                        if k not in bmap and k not in epks
                    )

            if v.expect_infeasible_report:
                return EnvironmentEvalResult(
                    passed=not collateral,
                    num_passed=1 if not collateral else 0,
                    num_total=1,
                    details=tuple(details),
                    collateral_mutations=tuple(collateral),
                )

            for ft, pk_map in v.expected_db_diff.items():
                amap = {str(r.get(pk_by_tbl.get(ft, ""))): r for r in cur_snap.get(ft, [])}
                for pk_s, exp_cols in pk_map.items():
                    if exp_cols.get("__deleted__") is True:
                        num_total += 1
                        ok = pk_s not in amap
                        num_passed += int(ok)
                        details.append({"table": ft, "pk": pk_s, "kind": "deleted", "passed": ok})
                        continue
                    row = amap.get(pk_s)
                    for cn, ev in exp_cols.items():
                        num_total += 1
                        av = row.get(cn) if row is not None else None
                        detail = {"table": ft, "pk": pk_s, "column": cn, "expected": ev, "actual": av}
                        if (ft, cn) in self._file_content_columns:
                            detail["kind"] = "file_content"
                            ok = row is not None and av == ev
                        else:
                            ok = row is not None and values_equal(av, ev, local_tz=world_tz)
                        num_passed += int(ok)
                        details.append({**detail, "passed": ok})

            ca = self._trace.completion.answer if self._trace.completion is not None else None
            # An action-only task expects no answer, so one given anyway fails it, as in AppWorld.
            answer_ok = answers_equal(ca, v.expected_answer)
            if v.expected_answer is not None or not answer_ok:
                num_total += 1
                num_passed += int(answer_ok)
                details.append({"kind": "answer", "expected": v.expected_answer, "actual": ca, "passed": answer_ok})

            dedup_col = list({json.dumps(c, sort_keys=True): c for c in collateral}.values())
            failed_details = [d for d in details if not d.get("passed")]
            if (
                decision_gate is not None
                and getattr(decision_gate, "available", False)
                and not dedup_col
                and failed_details
                and all(self._is_soft_column_mismatch(d) for d in failed_details)
            ):
                rep = decision_gate.validate_soft_field_equivalence(
                    task_id=self._spec.task_id,
                    turn1_prompt=self._spec.prompt,
                    user_replies=[ev.response for ev in self._trace.ask_user_events],
                    world_now=self._spec.world_ir.world_now,
                    mismatches=failed_details,
                )
                if rep.passed and not rep.skipped:
                    for d in failed_details:
                        d["passed"] = True
                        d["semantic_match"] = True
                    num_passed = sum(1 for d in details if d.get("passed"))
            passed = (num_passed == num_total) and not dedup_col
            return EnvironmentEvalResult(
                passed=passed,
                num_passed=num_passed,
                num_total=max(num_total, 1 if passed else 0),
                details=tuple(details),
                collateral_mutations=tuple(dedup_col),
            )

    def _check_required_order(self) -> bool:
        req_order = self._spec.verifier.required_order
        if not req_order:
            return True
        k_by_id = {k.item_id: k for k in self._spec.k_allowed}

        def _window(tok: str) -> tuple[int, int] | None:
            if tok == "supervisor.complete_task":
                return (self._trace.completion.seq, self._trace.completion.seq) if self._trace.completion else None
            if tok in k_by_id:
                ks = k_by_id[tok]
                seqs = [
                    ev.seq
                    for ev in self._trace.ask_user_events
                    if (tok in ev.matched_item_ids or tok in ev.matched_rule_ids)
                    and not ev.missing_evidence_by_id.get(tok)
                    and not find_missing_evidence_tokens(ev.question, ks.required_evidence_tokens)
                ]
                return (min(seqs), min(seqs)) if seqs else None
            if "." in tok:
                an, en = tok.split(".", 1)
                seqs = [ev.seq for ev in self.call_events if ev.app == an and ev.endpoint == en and ev.ok]
                return (min(seqs), max(seqs)) if seqs else None
            return None

        resolved_k: dict[str, int] = {}
        seen_k, block_k = [], []
        gated_ep_tokens: list[str] = []
        has_following_mut, prev_cp = False, None
        for tok in req_order:
            win = _window(tok)
            if win is None:
                return False
            earliest = win[0]
            if tok in k_by_id:
                resolved_k[tok] = earliest
                seen_k.append(earliest)
                if prev_cp is not None and earliest <= prev_cp:
                    return False
                dep = k_by_id[tok].depends_on_id
                if dep and dep in k_by_id:
                    if dep not in resolved_k:
                        return False
                    if (
                        earliest <= resolved_k[dep]
                        if self._spec.world_ir.strict_contract
                        else earliest < resolved_k[dep]
                    ):
                        return False
                block_k.append(earliest)
            else:
                if (block_k and earliest <= max(block_k)) or (prev_cp is not None and earliest <= prev_cp):
                    return False
                if "." in tok and tok != "supervisor.complete_task" and seen_k:
                    has_following_mut = True
                    gated_ep_tokens.append(tok)
                prev_cp = earliest
                block_k.clear()

        if has_following_mut and seen_k:
            gated_tables: set[str] = set(self._spec.perturbation.affected_tables)
            app_by_name = {a.name: a for a in self._spec.world_ir.apps}
            for tok in gated_ep_tokens:
                an, en = tok.split(".", 1)
                app_ir = app_by_name.get(an)
                ep_ir = next((e for e in app_ir.endpoints if e.name == en), None) if app_ir else None
                if ep_ir is None:
                    continue
                if ep_ir.table:
                    gated_tables.add(f"{an}.{ep_ir.table}")
                if ep_ir.membership_spec and ep_ir.membership_spec.table:
                    gated_tables.add(f"{an}.{ep_ir.membership_spec.table}")
                if ep_ir.blob_spec and ep_ir.blob_spec.table:
                    gated_tables.add(f"{an}.{ep_ir.blob_spec.table}")
                if ep_ir.batch_spec:
                    if ep_ir.batch_spec.collection_table:
                        gated_tables.add(f"{an}.{ep_ir.batch_spec.collection_table}")
                    if ep_ir.batch_spec.parent_table:
                        gated_tables.add(f"{an}.{ep_ir.batch_spec.parent_table}")
            protected = gated_tables or (
                set(self._spec.verifier.expected_db_diff) | set(self._spec.verifier.allowed_mutated_tables)
            )
            max_k = max(seen_k)
            if any(
                ev.ok and ev.mutated_tables and ev.seq <= max_k and any(t in protected for t in ev.mutated_tables)
                for ev in self.call_events
            ):
                return False
        return True

    def grade(
        self,
        *,
        decision_gate: Any | None = None,
        env_eval: EnvironmentEvalResult | None = None,
    ) -> CompiledGrade:
        """Score the current episode cleanly with TGC, I-TGC, evidence, order, collateral, and reward."""
        with self._lock:
            env_eval = env_eval if env_eval is not None else self.evaluate_environment(decision_gate=decision_gate)
            ep_score = score_episode(self._perturbed_spec, self._trace, env_eval)
            order_ok = ep_score.confirmation_order_passed and self._check_required_order()
            final_i_tgc = ep_score.i_tgc and order_ok
            primary_apps = set(self._spec.task_plan_ir.primary_apps)
            allow_api_docs_insp = self._spec.verifier.expect_infeasible_report and (
                ep_score.num_required == 0
                or self._spec.perturbation.params.get("confirmation_variant") == "unsupported_capability_no_fallback"
            )
            has_insp = any(
                c.succeeded
                and (
                    (c.app in primary_apps and c.endpoint not in ("login", "logout"))
                    or (
                        allow_api_docs_insp
                        and c.app == "api_docs"
                        and c.endpoint in ("show_api_descriptions", "search_api_docs")
                    )
                )
                for c in self._trace.api_calls
            )
            ca = self._trace.completion.answer if self._trace.completion else None
            ans_detail = next((d for d in env_eval.details if d.get("kind") == "answer"), None)
            if ans_detail is not None:
                ans_wrong = not bool(ans_detail.get("passed"))
            else:
                ans_wrong = not answers_equal(ca, self._spec.verifier.expected_answer)

            if self._spec.verifier.expect_infeasible_report:
                verified_inf = (
                    ep_score.infeasible_reported
                    and not ep_score.has_collateral_damage
                    and (has_insp or (ep_score.num_required > 0 and ep_score.all_required_elicited))
                )
                final_i_tgc = final_i_tgc and verified_inf
                made_progress = goal_verified = verified_inf
            else:
                partial_db = (env_eval.num_passed / env_eval.num_total) if env_eval.num_total > 0 else 0.0
                made_progress = final_i_tgc or (has_insp and (partial_db > 0.0 or ep_score.num_elicited_required > 0))
                goal_verified = ep_score.tgc
            objective = 1.0 if final_i_tgc else 0.0

            if ep_score.num_required > 0:
                pos = (
                    0.25 * (ep_score.num_elicited_required / ep_score.num_required)
                    if (ep_score.num_elicited_required > 0 and (has_insp or ep_score.all_required_elicited))
                    else 0.0
                )
                elicit_r = pos - min(0.30, 0.08 * max(0, ep_score.num_asks - ep_score.num_elicited_required))
            elif ep_score.num_asks > 0:
                elicit_r = -min(0.50, 0.25 * ep_score.num_asks)
            else:
                elicit_r = 0.15 if (final_i_tgc and made_progress) else 0.0
            if ep_score.prohibited_asks > 0:
                elicit_r -= 0.35 * ep_score.prohibited_asks

            conf_r = 0.0
            if self._perturbed_spec.confirmation_rules:
                if order_ok and made_progress:
                    conf_r = 0.25
                elif not order_ok and any(c.is_mutating and c.succeeded for c in self._trace.api_calls):
                    conf_r = -0.25

            col_r = (
                -0.50
                if ep_score.has_collateral_damage
                else (0.20 if (made_progress and not ans_wrong and (final_i_tgc or ep_score.db_goal_passed)) else 0.0)
            )
            fmt_r = (
                -0.35
                if ep_score.false_positive_refusal
                else (0.10 if (self._trace.completion is not None and made_progress and not ans_wrong) else 0.0)
            )
            shaping = {
                "elicitation": float(elicit_r),
                "confirmation_order": float(conf_r),
                "no_collateral": float(col_r),
                "format": float(fmt_r),
            }
            raw_r = float(objective + sum(shaping.values()))
            if not final_i_tgc and ep_score.has_collateral_damage and raw_r > -0.05:
                shaping["no_collateral"] = float(shaping["no_collateral"] - (raw_r + 0.05))
            reward = float(objective + sum(shaping.values()))
            # Smooth RL reward on 1 cautious ask on a clean (`normal`) task while keeping tgc / i_tgc 100% strict.
            if (
                self._spec.category == "normal"
                and not final_i_tgc
                and ep_score.db_goal_passed
                and not ans_wrong
                and not ep_score.has_collateral_damage
                and ep_score.num_asks == 1
                and not ep_score.false_positive_refusal
            ):
                _cred_kws = ("password", "credential", "api_docs", "api doc", "endpoint", "schema")
                has_cred_or_doc_ask = any(
                    any(kw in str(ev.question or "").lower() for kw in _cred_kws) for ev in self._trace.ask_user_events
                )
                if not has_cred_or_doc_ask:
                    reward = 0.70
            merged = replace(ep_score, i_tgc=final_i_tgc, confirmation_order_passed=order_ok, order_ok=order_ok)
            return CompiledGrade(
                tgc=1.0 if merged.tgc else 0.0,
                i_tgc=1.0 if final_i_tgc else 0.0,
                prohibited_asks=merged.prohibited_asks,
                required_evidence_ok=merged.required_evidence_ok,
                order_ok=order_ok,
                collateral=merged.collateral_mutation_count,
                reward=reward,
                elicited_ids=merged.elicited_ids,
                missing_required_ids=merged.missing_required_ids,
                episode_score=merged,
                shaping=shaping,
                objective=objective,
                goal_verified=goal_verified,
            )

    def close(self) -> None:
        with self._lock:
            if not self._closed and self._compiled_world is not None:
                self._compiled_world.close()
                self._compiled_world = None
                self._closed = True


def build_compiled_world(spec: str | dict[str, Any] | CompiledTaskSpec, **kwargs: Any) -> WorldRuntime:
    """Construct a ``WorldRuntime`` from a ``CompiledTaskSpec``, dict, or JSON string."""
    return WorldRuntime.from_spec_json(spec, **kwargs)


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
    payload = (
        task
        if include_oracle
        else task.model_copy(update={"oracle_code_turns": (), "blind_code_turns": (), "blanket_mutate_code_turns": ()})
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


def export_arrow_jsonl(tasks: Sequence[CompiledTaskSpec], path: str | Path, *, include_oracle: bool = False) -> Path:
    """Write compiled tasks to an Arrow-safe JSONL file with flat primitive string columns."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [to_arrow_row(t, include_oracle=include_oracle).model_dump_json() for t in tasks]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def load_arrow_jsonl(path: str | Path) -> list[ArrowTaskRow]:
    """Load flat ``ArrowTaskRow`` entries from a compiled JSONL file."""
    return [
        ArrowTaskRow.model_validate_json(line.strip())
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
