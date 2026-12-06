"""Batch-wide workflow-shape allocation: balance accepted tasks per slot type, with bounded attempts per shape."""

from __future__ import annotations

import random
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

# A shape may take at most this multiple of its target share of a slot type's attempts.
ATTEMPT_CAP = 2.0
# A shape whose estimated yield stays under FLOOR_YIELD after FLOOR_MIN_ATTEMPTS attempts gets no more attempts.
FLOOR_YIELD = 0.10
FLOOR_MIN_ATTEMPTS = 12


class ShapeAllocator:
    """Pick a workflow shape per slot type by deficit of accepted tasks, never letting a shape starve the rest.

    Counts are shared by every world of a batch (thread-safe), so a deficit can close across worlds. Within a slot
    type, the shape with the largest gap between its target share and its share of accepted tasks wins, among
    shapes under the attempt cap and above the yield floor.
    """

    def __init__(self, targets: Mapping[str, float]) -> None:
        self.targets = {str(k): float(v) for k, v in targets.items()}
        self._lock = threading.Lock()
        self._attempts: Counter[tuple[str, str]] = Counter()
        self._passes: Counter[tuple[str, str]] = Counter()

    def _yield(self, group: str, shape: str) -> float:
        return (self._passes[(group, shape)] + 1) / (self._attempts[(group, shape)] + 2)

    def _below_floor(self, group: str, shape: str) -> bool:
        return self._attempts[(group, shape)] >= FLOOR_MIN_ATTEMPTS and self._yield(group, shape) < FLOOR_YIELD

    def pick(self, group: str, eligible: Sequence[str], seed: int) -> str:
        """Choose a shape for one attempt of slot type ``group`` and count the attempt."""
        if not eligible:
            raise ValueError("Cannot pick a workflow shape from an empty eligible sequence.")
        with self._lock:
            weights = {s: max(0.0, self.targets.get(s, 0.0)) for s in eligible}
            total_w = sum(weights.values())
            share = {s: (weights[s] / total_w if total_w else 1.0 / len(eligible)) for s in eligible}
            group_attempts = sum(self._attempts[(group, s)] for s in eligible)
            open_shapes = [
                s
                for s in eligible
                if share[s] > 0.0
                and not self._below_floor(group, s)
                and self._attempts[(group, s)] < ATTEMPT_CAP * share[s] * (group_attempts + 1) + 1
            ]
            pool = open_shapes or [s for s in eligible if not self._below_floor(group, s)] or list(eligible)
            group_passes = sum(self._passes[(group, s)] for s in eligible)
            order = list(pool)
            random.Random(abs(seed) * 7919 + 3).shuffle(order)
            rank = {s: i for i, s in enumerate(order)}

            def _score(s: str) -> tuple[float, int]:
                realized = self._passes[(group, s)] / group_passes if group_passes else 0.0
                return (round(share[s] - realized, 9), -rank[s])

            picked = max(pool, key=_score)
            self._attempts[(group, picked)] += 1
            return picked

    def record_pass(self, group: str, shape: str) -> None:
        with self._lock:
            self._passes[(group, shape)] += 1

    def report(self) -> dict[str, Any]:
        """Per slot type and shape: attempts, accepted tasks, yield, and whether the floor shut it off."""
        with self._lock:
            out: dict[str, Any] = {}
            for group, shape in sorted(self._attempts):
                att, ok = self._attempts[(group, shape)], self._passes[(group, shape)]
                out.setdefault(group, {})[shape] = {
                    "attempts": att,
                    "accepted": ok,
                    "yield": round(ok / att, 3) if att else 0.0,
                    "below_floor": self._below_floor(group, shape),
                }
            return out
