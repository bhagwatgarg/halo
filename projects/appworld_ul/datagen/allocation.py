"""Batch-wide allocation of every balanced generation choice by accepted outcomes, within attempt bounds."""

from __future__ import annotations

import random
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from projects.appworld_ul.datagen.personas import load_persona_config

# Each option gets between ATTEMPT_FLOOR and ATTEMPT_CAP times its target share of a group's attempts, so a hard
# option is retried more often but cannot starve the rest, and an easy option is never starved by its early passes.
ATTEMPT_FLOOR = 0.5
ATTEMPT_CAP = 2.0
# An option whose estimated yield stays under FLOOR_YIELD after FLOOR_MIN_ATTEMPTS attempts gets no more attempts.
FLOOR_YIELD = 0.10
FLOOR_MIN_ATTEMPTS = 12

# Allocation names and the persona_levers.yaml ``datagen`` key holding each one's target weights.
_TARGET_KEYS = {
    "slot_type": "slot_weights",
    "workflow_shape": "workflow_shape_weights",
    "action_kind": "action_kind_weights",
    "discovery_mode": "prompt_discovery_weights",
    "page_target": "page_target_weights",
    "domain_category": "domain_category_weights",
}


def load_allocation_targets(
    config_path: str | Path | None = None,
    *,
    slot_weights: Mapping[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Read every allocation's target weights from the persona config; ``slot_weights`` overrides one run's slot mix."""
    dg = load_persona_config(config_path).get("datagen") or {}
    missing = [key for key in _TARGET_KEYS.values() if not dg.get(key)]
    if missing or "supervisor_details_target" not in dg:
        raise KeyError(f"persona config datagen section lacks {missing or ['supervisor_details_target']}; add the weights.")
    targets = {name: {str(k): float(v) for k, v in dg[key].items()} for name, key in _TARGET_KEYS.items()}
    if slot_weights:
        targets["slot_type"] = {str(k): float(v) for k, v in slot_weights.items()}
    sup = float(dg["supervisor_details_target"])
    targets["supervisor_details"] = {"yes": sup, "no": 1.0 - sup}
    return targets


class Allocator:
    """Pick options per named choice by deficit of accepted outcomes; thread-safe and shared by a whole batch.

    Counts are kept per (name, within, option): ``within`` scopes a choice to a sub-population, e.g. workflow shapes
    per slot type. Options listed in ``eligible`` without a target weight share equally.
    """

    def __init__(self, targets: Mapping[str, Mapping[str, float]]) -> None:
        self.targets = {str(n): {str(k): float(v) for k, v in t.items()} for n, t in targets.items()}
        self._lock = threading.Lock()
        self._attempts: Counter[tuple[str, str, str]] = Counter()
        self._passes: Counter[tuple[str, str, str]] = Counter()

    def _yield(self, key: tuple[str, str, str]) -> float:
        return (self._passes[key] + 1) / (self._attempts[key] + 2)

    def _below_floor(self, key: tuple[str, str, str]) -> bool:
        return self._attempts[key] >= FLOOR_MIN_ATTEMPTS and self._yield(key) < FLOOR_YIELD

    def pick(self, name: str, eligible: Sequence[str], seed: int, *, within: str = "") -> str:
        """Choose one option of ``name`` for one attempt and count the attempt."""
        if not eligible:
            raise ValueError(f"Cannot allocate {name!r} from an empty eligible sequence.")
        weights = self.targets.get(name, {})
        with self._lock:
            raw = {o: max(0.0, weights.get(o, 0.0)) for o in eligible}
            total = sum(raw.values())
            share = {o: (raw[o] / total if total else 1.0 / len(eligible)) for o in eligible}
            keys = {o: (name, within, o) for o in eligible}
            group_attempts = sum(self._attempts[k] for k in keys.values()) + 1
            live = [o for o in eligible if share[o] > 0.0 and not self._below_floor(keys[o])] or list(eligible)
            behind = [o for o in live if self._attempts[keys[o]] < ATTEMPT_FLOOR * share[o] * group_attempts]
            under_cap = [o for o in live if self._attempts[keys[o]] < ATTEMPT_CAP * share[o] * group_attempts + 1]
            pool = behind or under_cap or live
            group_passes = sum(self._passes[k] for k in keys.values())
            order = list(pool)
            random.Random(abs(seed) * 7919 + 3).shuffle(order)
            rank = {o: i for i, o in enumerate(order)}

            def _score(o: str) -> tuple[float, int]:
                realized = self._passes[keys[o]] / group_passes if group_passes else 0.0
                return (round(share[o] - realized, 9), -rank[o])

            picked = max(pool, key=_score)
            self._attempts[keys[picked]] += 1
            return picked

    def record_pass(self, name: str, option: str, *, within: str = "") -> None:
        with self._lock:
            self._passes[(name, within, option)] += 1

    def report(self) -> dict[str, Any]:
        """Per choice, scope and option: attempts, accepted outcomes, yield, and whether the yield floor shut it off."""
        with self._lock:
            out: dict[str, Any] = {}
            for key in sorted(self._attempts):
                name, within, option = key
                att, ok = self._attempts[key], self._passes[key]
                out.setdefault(name, {}).setdefault(within or "all", {})[option] = {
                    "attempts": att,
                    "accepted": ok,
                    "yield": round(ok / att, 3) if att else 0.0,
                    "below_floor": self._below_floor(key),
                }
            return out


def pick_domain(allocator: Allocator, domains: Sequence[Mapping[str, Any]], seed: int) -> Mapping[str, Any]:
    """Pick a domain category by allocation, then a domain inside it; the caller records both once the world builds."""
    by_cat: dict[str, list[Mapping[str, Any]]] = {}
    for d in domains:
        by_cat.setdefault(str(d.get("category") or "other"), []).append(d)
    cat = allocator.pick("domain_category", sorted(by_cat), seed)
    dom_id = allocator.pick("domain", sorted(str(d["domain_id"]) for d in by_cat[cat]), seed + 1, within=cat)
    return next(d for d in by_cat[cat] if str(d["domain_id"]) == dom_id)
