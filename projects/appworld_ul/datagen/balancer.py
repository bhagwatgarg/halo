"""Thread-safe deficit-guided DiversityBalancer for distribution-guaranteed AppWorld-UL generation."""

from __future__ import annotations

import random
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.schema import (
    ALL_WORKFLOW_ARCHETYPES,
    CompiledTaskSpec,
    WorkflowArchetype,
)
from projects.appworld_ul.datagen.personas import (
    _PERSONAL_DOMAIN_CATS,
    _WORK_DOMAIN_CATS,
    load_persona_config,
    sample_native_app_count,
)

DEFAULT_SETTING_TARGETS: dict[str, float] = {"personal": 0.65, "work": 0.35}
DEFAULT_ACTION_KIND_TARGETS: dict[str, float] = {
    "update": 0.35,
    "state_transition": 0.20,
    "create": 0.15,
    "delete": 0.10,
    "collection_membership": 0.10,
    "blob_store": 0.10,
}
DEFAULT_CATEGORY_TARGETS: dict[str, float] = {
    "underspecified": 0.25,
    "compositional": 0.25,
    "infeasible": 0.20,
    "confirmation": 0.15,
    "normal": 0.15,
}
DEFAULT_DOMAIN_CATEGORY_TARGETS: dict[str, float] = {
    "consumer_everyday": 0.35,
    "personal_finance_hobbies": 0.12,
    "hospitality_travel": 0.10,
    "creative_media": 0.08,
    "ops_enterprise": 0.12,
    "ops_logistics": 0.10,
    "civic_education": 0.07,
    "health_science": 0.06,
}
DEFAULT_ARCHETYPE_TARGETS: dict[str, float] = {
    arch: round(1.0 / len(ALL_WORKFLOW_ARCHETYPES), 6) for arch in ALL_WORKFLOW_ARCHETYPES
}
MULTI_APP_PERSONAL_TARGET = 0.35
PERSONAL_MULTI_APP_WORLD_TARGET = 0.70
SUPERVISOR_DETAILS_TARGET = 0.20


def extract_task_action_kind(task: CompiledTaskSpec) -> str:
    """Return the primary mutate endpoint kind for ``task`` (or ``readonly`` if zero mutations)."""
    mut_steps = [s for s in task.task_plan_ir.steps if s.op == "mutate"]
    if not mut_steps:
        return "readonly"
    last = mut_steps[-1]
    for app in task.world_ir.apps:
        if app.name == last.app:
            for ep in app.endpoints:
                if ep.name == last.endpoint:
                    return str(ep.kind)
    return "update"


def task_uses_supervisor_details(task: CompiledTaskSpec) -> bool:
    """Return True if the task exercises supervisor address/payment-card/profile detail lookups."""
    pctx = task.coarse_prompt.persona_context or {}
    if pctx.get("uses_supervisor_details"):
        return True
    oracle = "\n".join(task.oracle_code_turns)
    if "show_addresses" in oracle or "show_payment_cards" in oracle:
        return True
    return any(tok in oracle for tok in ("prof['phone_number']", 'prof["phone_number"]', "prof['birthday']", 'prof["birthday"]'))


def task_is_multi_app_personal(task: CompiledTaskSpec) -> bool:
    """Return True if ``task`` is a multi-app workflow on a personal/everyday world."""
    pctx = task.coarse_prompt.persona_context or {}
    setting = str(pctx.get("setting_kind") or task.world_ir.persona_card.setting_kind or "")
    if setting != "personal":
        return False
    return (
        len(task.task_plan_ir.primary_apps) >= 2
        or task.task_plan_ir.complexity_tier == "multi_app_write"
        or task_uses_supervisor_details(task)
    )


def _normalize_targets(targets: Mapping[str, float], eligible: Sequence[str]) -> dict[str, float]:
    raw = {k: max(0.0, float(targets.get(k, 0.0))) for k in eligible}
    tot = sum(raw.values())
    if tot <= 0.0:
        u = 1.0 / max(1, len(eligible))
        return {k: u for k in eligible}
    return {k: v / tot for k, v in raw.items()}


def _pick_highest_deficit(
    eligible: Sequence[str],
    targets: Mapping[str, float],
    counts: Mapping[str, int],
    seed: int,
) -> str:
    if not eligible:
        raise ValueError("Cannot pick from an empty eligible sequence.")
    if len(eligible) == 1:
        return eligible[0]
    norm = _normalize_targets(targets, eligible)
    total = sum(counts.get(k, 0) for k in eligible)
    rng = random.Random(abs(seed) * 1009 + 17)
    tie_order = list(eligible)
    rng.shuffle(tie_order)
    tie_rank = {k: idx for idx, k in enumerate(tie_order)}

    def _score(k: str) -> tuple[float, int, int]:
        actual = (counts.get(k, 0) / total) if total > 0 else 0.0
        deficit = norm[k] - actual
        zero_boost = 1 if (total > 0 and counts.get(k, 0) == 0 and norm[k] > 0) else 0
        return (round(deficit, 9), zero_boost, -tie_rank[k])

    return max(eligible, key=_score)


def _coverage_table(
    targets: Mapping[str, float],
    counts: Counter[str],
    total: int,
) -> dict[str, Any]:
    keys = list(dict.fromkeys([*targets.keys(), *sorted(counts.keys())]))
    out: dict[str, Any] = {}
    for k in keys:
        c = int(counts.get(k, 0))
        out[k] = {
            "target_share": round(float(targets.get(k, 0.0)), 4),
            "actual_count": c,
            "actual_share": round(c / total, 4) if total > 0 else 0.0,
        }
    return out


def filter_action_kinds_for_archetype(archetype: str, available_kinds: Sequence[str]) -> list[str]:
    """Filter candidate mutate action kinds so incompatible pairings are never forced onto an archetype."""
    dedup = list(dict.fromkeys(available_kinds))
    if archetype == "W8_readonly_analytical_qa":
        return []
    if archetype == "W6_container_lifecycle":
        return [k for k in dedup if k in ("collection_membership", "blob_store")]
    # Never force collection_membership onto non-W6 archetypes; avoid forcing create onto W3_set_difference_gap.
    disallowed = {"collection_membership"}
    if archetype == "W3_set_difference_gap":
        disallowed.add("create")
    return [k for k in dedup if k not in disallowed]


class DiversityBalancer:
    """Thread-safe global deficit-guided balancer across worlds and tasks."""

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        action_kind_targets: Mapping[str, float] | None = None,
    ) -> None:
        cfg = load_persona_config(config_path)
        dg = cfg.get("datagen") or {}
        self.domain_targets: dict[str, float] = {
            str(k): float(v)
            for k, v in (dg.get("domain_category_weights") or DEFAULT_DOMAIN_CATEGORY_TARGETS).items()
        }
        self.setting_targets: dict[str, float] = {
            str(k): float(v)
            for k, v in (cfg.get("setting_mix") or DEFAULT_SETTING_TARGETS).items()
        }
        self.archetype_targets: dict[str, float] = dict(DEFAULT_ARCHETYPE_TARGETS)
        self.action_kind_targets: dict[str, float] = dict(action_kind_targets or DEFAULT_ACTION_KIND_TARGETS)
        self.category_targets: dict[str, float] = {
            str(k): float(v)
            for k, v in (dg.get("category_quotas") or DEFAULT_CATEGORY_TARGETS).items()
        }

        self._lock = threading.Lock()
        self._domain_cat_counts: Counter[str] = Counter()
        self._domain_id_counts: Counter[str] = Counter()
        self._setting_counts: Counter[str] = Counter()
        self._archetype_counts: Counter[str] = Counter()
        self._action_kind_counts: Counter[str] = Counter()
        self._category_counts: Counter[str] = Counter()
        self._total_tasks = 0
        self._multi_app_personal_tasks = 0
        self._supervisor_details_tasks = 0
        self._personal_worlds = 0
        self._personal_multi_app_worlds = 0

    def seed_from_tasks(self, tasks: Sequence[CompiledTaskSpec]) -> None:
        """Seed balancer state from resumed checkpoint tasks."""
        seen_worlds: set[str] = set()
        for task in tasks:
            if task.world_id not in seen_worlds:
                seen_worlds.add(task.world_id)
                pctx = task.coarse_prompt.persona_context or {}
                dcat = str(pctx.get("domain_category") or (task.world_ir.domain_tags[0] if task.world_ir.domain_tags else "unknown"))
                setting = str(pctx.get("setting_kind") or task.world_ir.persona_card.setting_kind or "personal")
                native_cnt = max(1, len(task.world_ir.apps) - len(task.borrowed_distractors))
                self.record_world(dcat, setting, native_cnt)
            self.record_task(task)

    def record_world(self, domain_category: str, setting_kind: str, native_app_count: int) -> None:
        """Record a world's domain category, setting, and native app count."""
        with self._lock:
            if domain_category:
                self._domain_cat_counts[domain_category] += 1
            if setting_kind:
                self._setting_counts[setting_kind] += 1
            if setting_kind == "personal":
                self._personal_worlds += 1
                if native_app_count >= 2:
                    self._personal_multi_app_worlds += 1

    def record_task(self, task: CompiledTaskSpec) -> None:
        """Update running task-level counts as a task survives authoring."""
        pctx = task.coarse_prompt.persona_context or {}
        dcat = str(pctx.get("domain_category") or (task.world_ir.domain_tags[0] if task.world_ir.domain_tags else "unknown"))
        setting = str(pctx.get("setting_kind") or task.world_ir.persona_card.setting_kind or "personal")
        action_kind = extract_task_action_kind(task)
        is_map = task_is_multi_app_personal(task)
        uses_sup = task_uses_supervisor_details(task)
        with self._lock:
            self._total_tasks += 1
            self._domain_cat_counts[dcat] += 1
            self._setting_counts[setting] += 1
            self._archetype_counts[task.archetype] += 1
            if action_kind in self.action_kind_targets:
                self._action_kind_counts[action_kind] += 1
            self._category_counts[task.category] += 1
            if is_map:
                self._multi_app_personal_tasks += 1
            if uses_sup:
                self._supervisor_details_tasks += 1

    def pick_setting_kind(self, seed: int) -> str:
        """Pick ``personal`` or ``work`` by deficit relative to ``setting_targets``."""
        with self._lock:
            pick = _pick_highest_deficit(["personal", "work"], self.setting_targets, self._setting_counts, seed)
            self._setting_counts[pick] += 1
            return pick

    def pick_domain(
        self,
        domains: Sequence[dict[str, Any]],
        seed: int,
        *,
        setting_kind: str | None = None,
    ) -> dict[str, Any]:
        """Pick the most under-represented domain category & least-used domain entry."""
        if not domains:
            raise ValueError("domains list is empty.")
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for d in domains:
            by_cat.setdefault(str(d.get("category") or "other"), []).append(d)

        eligible_cats = list(by_cat.keys())
        if setting_kind == "personal":
            pers_cats = [c for c in eligible_cats if c in _PERSONAL_DOMAIN_CATS]
            if pers_cats:
                eligible_cats = pers_cats
        elif setting_kind == "work":
            work_cats = [c for c in eligible_cats if c in _WORK_DOMAIN_CATS]
            if work_cats:
                eligible_cats = work_cats

        with self._lock:
            chosen_cat = _pick_highest_deficit(eligible_cats, self.domain_targets, self._domain_cat_counts, seed)
            pool = list(by_cat[chosen_cat])
            rng = random.Random(abs(seed) * 211 + 37)
            rng.shuffle(pool)
            picked = min(pool, key=lambda d: self._domain_id_counts.get(str(d.get("domain_id", "")), 0))
            self._domain_id_counts[str(picked.get("domain_id", ""))] += 1
            self._domain_cat_counts[chosen_cat] += 1
            return picked

    def pick_native_app_count(self, seed: int, *, setting_kind: str) -> int:
        """Pick native app count while guaranteeing >= 70% of personal worlds have >= 2 native apps."""
        with self._lock:
            if setting_kind == "personal":
                cur_share = (self._personal_multi_app_worlds / self._personal_worlds) if self._personal_worlds > 0 else 0.0
                if cur_share < PERSONAL_MULTI_APP_WORLD_TARGET:
                    rng = random.Random(abs(seed) * 151 + 19)
                    return int(rng.choices([2, 3, 4], weights=[0.45, 0.35, 0.20])[0])
            return sample_native_app_count(seed)

    def pick_archetypes(
        self,
        eligible: Sequence[WorkflowArchetype],
        count: int,
        seed: int,
    ) -> list[WorkflowArchetype]:
        """Pick ``count`` archetypes by iteratively choosing the highest-deficit eligible shape."""
        if not eligible or count <= 0:
            return []
        with self._lock:
            local_counts = Counter(self._archetype_counts)
            chosen: list[WorkflowArchetype] = []
            for i in range(count):
                # Prefer distinct archetypes within the same world when possible.
                remaining = [a for a in eligible if a not in chosen] or list(eligible)
                pick = _pick_highest_deficit(remaining, self.archetype_targets, local_counts, seed + i * 29)
                chosen.append(pick)  # type: ignore[arg-type]
                local_counts[pick] += 1
                self._archetype_counts[pick] += 1
            return chosen

    def pick_action_kind(
        self,
        available_kinds: Sequence[str],
        seed: int,
        *,
        archetype: str | None = None,
    ) -> str | None:
        """Pick the most under-represented mutate action kind available in the world (and compatible with archetype)."""
        filtered = filter_action_kinds_for_archetype(archetype, available_kinds) if archetype else list(available_kinds)
        elig = [k for k in dict.fromkeys(filtered) if k in self.action_kind_targets]
        if not elig:
            return None
        with self._lock:
            pick = _pick_highest_deficit(elig, self.action_kind_targets, self._action_kind_counts, seed)
            self._action_kind_counts[pick] += 1
            return pick

    def pick_category(self, seed: int, *, readonly: bool = False) -> str:
        """Pick the most under-represented complication category."""
        elig = ["normal", "underspecified", "infeasible"] if readonly else list(self.category_targets.keys())
        with self._lock:
            pick = _pick_highest_deficit(elig, self.category_targets, self._category_counts, seed)
            self._category_counts[pick] += 1
            return pick

    def should_include_supervisor_lookup(self, setting_kind: str, seed: int) -> bool:
        """Return True when a personal task should exercise supervisor address/card/profile details."""
        if setting_kind != "personal":
            return False
        with self._lock:
            share = (self._supervisor_details_tasks / self._total_tasks) if self._total_tasks > 0 else 0.0
            if share < SUPERVISOR_DETAILS_TARGET:
                return (abs(seed) % 3) != 2  # ~67% lift until target share is reached
            return (abs(seed) % 5) == 0

    def needs_multi_app_personal(self) -> bool:
        """Return True if realized multi-app personal share is below target."""
        with self._lock:
            if self._total_tasks == 0:
                return True
            return (self._multi_app_personal_tasks / self._total_tasks) < MULTI_APP_PERSONAL_TARGET

    def coverage_report(self, tasks: Sequence[CompiledTaskSpec]) -> dict[str, Any]:
        """Compute target-vs-actual ``distribution_coverage`` over the finalized task list."""
        n = len(tasks)
        d_cats: Counter[str] = Counter()
        settings: Counter[str] = Counter()
        arches: Counter[str] = Counter()
        actions: Counter[str] = Counter()
        cats: Counter[str] = Counter()
        map_cnt = 0
        sup_cnt = 0
        mut_total = 0

        for t in tasks:
            pctx = t.coarse_prompt.persona_context or {}
            dcat = str(pctx.get("domain_category") or (t.world_ir.domain_tags[0] if t.world_ir.domain_tags else "unknown"))
            setting = str(pctx.get("setting_kind") or t.world_ir.persona_card.setting_kind or "unknown")
            d_cats[dcat] += 1
            settings[setting] += 1
            arches[t.archetype] += 1
            cats[t.category] += 1
            ak = extract_task_action_kind(t)
            if ak != "readonly":
                actions[ak] += 1
                mut_total += 1
            if task_is_multi_app_personal(t):
                map_cnt += 1
            if task_uses_supervisor_details(t):
                sup_cnt += 1

        return {
            "domain_category": _coverage_table(self.domain_targets, d_cats, n),
            "setting_kind": _coverage_table(self.setting_targets, settings, n),
            "archetype": _coverage_table(self.archetype_targets, arches, n),
            "mutate_action_kind": _coverage_table(self.action_kind_targets, actions, mut_total),
            "category": _coverage_table(self.category_targets, cats, n),
            "multi_app_personal_share": {
                "target_share": MULTI_APP_PERSONAL_TARGET,
                "actual_count": map_cnt,
                "actual_share": round(map_cnt / n, 4) if n > 0 else 0.0,
            },
            "supervisor_details_share": {
                "target_share": SUPERVISOR_DETAILS_TARGET,
                "actual_count": sup_cnt,
                "actual_share": round(sup_cnt / n, 4) if n > 0 else 0.0,
            },
        }
