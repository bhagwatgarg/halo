"""Thread-safe deficit-guided DiversityBalancer for distribution-guaranteed AppWorld-UL generation."""

from __future__ import annotations

import random
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.schema import (
    ALL_DISCOVERY_MODES,
    ALL_WORKFLOW_ARCHETYPES,
    CompiledTaskSpec,
    DiscoveryMode,
    WorkflowArchetype,
)
from projects.appworld_ul.datagen.personas import (
    PERSONAL_DOMAIN_CATS,
    WORK_DOMAIN_CATS,
    load_persona_config,
    sample_native_app_count,
)

DEFAULT_SETTING_TARGETS: dict[str, float] = {"personal": 1.0, "work": 0.0}
DEFAULT_APP_TOPOLOGY_TARGETS: dict[str, float] = {
    "single_app_deep": 0.20,
    "cross_app_read_act": 0.25,
    "two_app_write": 0.30,
    "three_app_chain": 0.25,
}
DEFAULT_DISCOVERY_MODE_TARGETS: dict[str, float] = {
    "hub_note_message": 0.35,
    "relational_ranked": 0.35,
    "direct_named": 0.30,
}
DEFAULT_INTERACTION_ROUNDS_TARGETS: dict[str, float] = {
    "rounds_0": 0.10,
    "rounds_1": 0.25,
    "rounds_2": 0.45,
    "rounds_3": 0.20,
}
DEFAULT_ACTION_KIND_TARGETS: dict[str, float] = {
    "update": 0.24,
    "state_transition": 0.16,
    "create": 0.16,
    "delete": 0.20,
    "collection_membership": 0.13,
    "blob_store": 0.11,
}
DEFAULT_CATEGORY_TARGETS: dict[str, float] = {
    "underspecified": 0.25,
    "compositional": 0.25,
    "infeasible": 0.20,
    "confirmation": 0.15,
    "normal": 0.15,
}
DEFAULT_DOMAIN_CATEGORY_TARGETS: dict[str, float] = {
    "personal_apps": 0.65,
    "consumer_everyday": 0.15,
    "personal_finance_hobbies": 0.07,
    "hospitality_travel": 0.07,
    "creative_media": 0.06,
}
DEFAULT_ARCHETYPE_TARGETS: dict[str, float] = {
    arch: round(1.0 / len(ALL_WORKFLOW_ARCHETYPES), 6) for arch in ALL_WORKFLOW_ARCHETYPES
}
MULTI_APP_PERSONAL_TARGET = 0.35
PERSONAL_MULTI_APP_WORLD_TARGET = 0.70
SUPERVISOR_DETAILS_TARGET = 0.30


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
    if any(s.op == "read_supervisor" for s in task.task_plan_ir.steps):
        return True
    oracle = "\n".join(task.oracle_code_turns)
    if "show_addresses" in oracle or "show_payment_cards" in oracle:
        return True
    return any(tok in oracle for tok in ("prof['phone_number']", 'prof["phone_number"]', "prof['birthday']", 'prof["birthday"]'))


def extract_app_topology(task: CompiledTaskSpec) -> str:
    """Return the canonical app topology for ``task`` (honoring ``task_plan_ir.app_topology`` when set)."""
    if task.task_plan_ir.app_topology:
        return str(task.task_plan_ir.app_topology)
    steps = task.task_plan_ir.steps
    mut_apps = {s.app for s in steps if s.op == "mutate" and s.app}
    if not mut_apps and task.verifier.expected_db_diff:
        mut_apps = {ft.split(".", 1)[0] for ft in task.verifier.expected_db_diff if "." in ft}
    touched_domain_apps = {
        s.app for s in steps if s.op in ("scan_all", "mutate", "aggregate") and s.app
    }
    has_sup = any(s.op == "read_supervisor" for s in steps) or task_uses_supervisor_details(task)
    total_touched = len(touched_domain_apps) + (1 if has_sup else 0)
    if (len(mut_apps) >= 2 and total_touched >= 3) or len(touched_domain_apps) >= 3:
        return "three_app_chain"
    if len(mut_apps) >= 2:
        return "two_app_write"
    if len(mut_apps) <= 1 and (total_touched >= 2 or len(task.task_plan_ir.primary_apps) >= 2):
        return "cross_app_read_act"
    return "single_app_deep"


def normalize_discovery_weights(raw: Mapping[str, Any] | None) -> dict[str, float]:
    """Validate and normalize ``prompt_discovery_weights`` across ``ALL_DISCOVERY_MODES``."""
    src = DEFAULT_DISCOVERY_MODE_TARGETS if raw is None else raw
    if not isinstance(src, Mapping):
        raise ValueError("prompt_discovery_weights must be a mapping of discovery mode to weight.")
    unknown = sorted(str(k) for k in src if str(k) not in ALL_DISCOVERY_MODES)
    if unknown:
        raise ValueError(f"Unknown prompt_discovery_weights keys: {unknown}")
    weights: dict[str, float] = {}
    for mode in ALL_DISCOVERY_MODES:
        raw_val = src.get(mode, 0.0)
        if isinstance(raw_val, bool):
            raise ValueError(f"Weight for {mode!r} must be numeric, got bool.")
        try:
            val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Weight for {mode!r} must be numeric, got {raw_val!r}.") from exc
        if val < 0.0:
            raise ValueError(f"Weight for {mode!r} must be non-negative, got {val}.")
        weights[mode] = val
    total = sum(weights.values())
    if total <= 0.0:
        raise ValueError("prompt_discovery_weights must have a strictly positive sum.")
    return {mode: weights[mode] / total for mode in ALL_DISCOVERY_MODES}


def load_prompt_discovery_weights(config_path: str | Path | None = None) -> dict[str, float]:
    """Load and normalize ``datagen.prompt_discovery_weights`` from ``persona_levers.yaml``."""
    cfg = load_persona_config(config_path)
    dg = cfg.get("datagen") or {}
    return normalize_discovery_weights(dg.get("prompt_discovery_weights"))


def extract_discovery_mode(task: Any) -> str:
    """Safely extract canonical ``discovery_mode`` from a ``CompiledTaskSpec`` or lightweight task mock."""
    plan = getattr(task, "task_plan_ir", None)
    mode = getattr(plan, "discovery_mode", None)
    if mode in ALL_DISCOVERY_MODES:
        return str(mode)
    coarse = getattr(task, "coarse_prompt", None)
    cmode = getattr(coarse, "discovery_mode", None)
    if cmode in ALL_DISCOVERY_MODES:
        return str(cmode)
    pctx = getattr(coarse, "persona_context", None)
    if isinstance(pctx, Mapping) and pctx.get("discovery_mode") in ALL_DISCOVERY_MODES:
        return str(pctx["discovery_mode"])
    return "direct_named"


def extract_interaction_rounds(task: CompiledTaskSpec) -> str:
    """Return ``rounds_0``..``rounds_3`` from the longest ``depends_on_id`` chain in ``task.k_allowed``."""
    if not task.k_allowed:
        return "rounds_0"
    by_id = {k.item_id: k.depends_on_id for k in task.k_allowed}
    memo: dict[str, int] = {}

    def _depth(iid: str, seen: set[str]) -> int:
        if iid in memo:
            return memo[iid]
        dep = by_id.get(iid)
        if not dep or dep not in by_id or dep in seen:
            memo[iid] = 1
            return 1
        d = 1 + _depth(dep, seen | {iid})
        memo[iid] = d
        return d

    max_len = max((_depth(k.item_id, set()) for k in task.k_allowed), default=1)
    if max_len >= 3:
        return "rounds_3"
    if max_len == 2:
        return "rounds_2"
    return "rounds_1"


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
    # A zero-target option is never picked while a positive-target one is eligible (it would win deficit ties).
    eligible = [k for k in eligible if float(targets.get(k, 0.0)) > 0.0] or list(eligible)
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
        discovery_mode_targets: Mapping[str, float] | None = None,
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
        self.action_kind_targets: dict[str, float] = {
            str(k): float(v)
            for k, v in (action_kind_targets or dg.get("action_kind_weights") or DEFAULT_ACTION_KIND_TARGETS).items()
        }
        self.category_targets: dict[str, float] = {
            str(k): float(v)
            for k, v in (dg.get("category_quotas") or DEFAULT_CATEGORY_TARGETS).items()
        }
        self.app_topology_targets: dict[str, float] = {
            str(k): float(v)
            for k, v in (dg.get("app_topology_weights") or DEFAULT_APP_TOPOLOGY_TARGETS).items()
        }
        self.discovery_mode_targets: dict[str, float] = normalize_discovery_weights(
            discovery_mode_targets if discovery_mode_targets is not None else dg.get("prompt_discovery_weights")
        )
        self.interaction_rounds_targets: dict[str, float] = {
            str(k): float(v)
            for k, v in (dg.get("interaction_rounds_weights") or DEFAULT_INTERACTION_ROUNDS_TARGETS).items()
        }
        self.supervisor_details_target: float = float(
            dg.get("supervisor_details_target", SUPERVISOR_DETAILS_TARGET)
        )

        self._lock = threading.Lock()
        self._domain_cat_counts: Counter[str] = Counter()
        self._domain_id_counts: Counter[str] = Counter()
        self._setting_counts: Counter[str] = Counter()
        self._archetype_counts: Counter[str] = Counter()
        self._action_kind_counts: Counter[str] = Counter()
        self._category_counts: Counter[str] = Counter()
        self._app_topology_counts: Counter[str] = Counter()
        self._discovery_mode_counts: Counter[str] = Counter()
        self._interaction_rounds_counts: Counter[str] = Counter()
        self._total_tasks = 0
        self._multi_app_personal_tasks = 0
        self._supervisor_details_tasks = 0
        self._personal_worlds = 0
        self._personal_multi_app_worlds = 0
        self._total_worlds_planned = 0
        self._three_plus_worlds_planned = 0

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
        app_topo = extract_app_topology(task)
        disc_mode = extract_discovery_mode(task)
        int_rounds = extract_interaction_rounds(task)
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
            self._app_topology_counts[app_topo] += 1
            self._discovery_mode_counts[disc_mode] += 1
            self._interaction_rounds_counts[int_rounds] += 1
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
            pers_cats = [c for c in eligible_cats if c in PERSONAL_DOMAIN_CATS]
            if pers_cats:
                eligible_cats = pers_cats
        elif setting_kind == "work":
            work_cats = [c for c in eligible_cats if c in WORK_DOMAIN_CATS]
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
        """Pick native app count while guaranteeing >= 70% multi-app personal worlds and >= 3-app worlds for three_app_chain."""
        with self._lock:
            rng = random.Random(abs(seed) * 151 + 19)
            topo_tot = sum(self._app_topology_counts.values())
            three_tgt = float(self.app_topology_targets.get("three_app_chain", 0.0))
            three_share = (self._app_topology_counts.get("three_app_chain", 0) / topo_tot) if topo_tot > 0 else 0.0
            three_world_share = (self._three_plus_worlds_planned / self._total_worlds_planned) if self._total_worlds_planned > 0 else 0.0
            if three_tgt > 0.0 and three_share < three_tgt and (self._three_plus_worlds_planned == 0 or three_world_share < 0.60):
                n_apps = int(rng.choices([3, 4], weights=[0.75, 0.25])[0])
            elif setting_kind == "personal":
                cur_share = (self._personal_multi_app_worlds / self._personal_worlds) if self._personal_worlds > 0 else 0.0
                if cur_share < PERSONAL_MULTI_APP_WORLD_TARGET:
                    n_apps = int(rng.choices([2, 3, 4], weights=[0.35, 0.45, 0.20])[0])
                else:
                    n_apps = sample_native_app_count(seed)
            else:
                n_apps = sample_native_app_count(seed)
            self._total_worlds_planned += 1
            if n_apps >= 3:
                self._three_plus_worlds_planned += 1
            return n_apps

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

    def pick_app_topology(
        self,
        native_app_count: int,
        has_cross_app_links: bool,
        archetype: str,
        seed: int,
    ) -> str:
        """Pick an eligible app topology by highest deficit relative to ``app_topology_targets``."""
        elig: list[str] = ["single_app_deep"]
        if native_app_count >= 2:
            elig.append("cross_app_read_act")
            if archetype != "W8_readonly_analytical_qa":
                elig.append("two_app_write")
        if native_app_count >= 3 and archetype != "W8_readonly_analytical_qa":
            elig.append("three_app_chain")
        # When cross-app links exist and single_app_deep is already over-represented, let deficit pick naturally.
        _ = has_cross_app_links
        with self._lock:
            pick = _pick_highest_deficit(elig, self.app_topology_targets, self._app_topology_counts, seed)
            self._app_topology_counts[pick] += 1
            return pick

    def pick_discovery_mode(
        self,
        *,
        native_app_count: int,
        has_hub_prose_links: bool,
        app_topology: str | None = None,
        archetype: str | None = None,
        seed: int = 0,
    ) -> DiscoveryMode:
        """Pick an eligible ``discovery_mode`` by highest deficit toward ``discovery_mode_targets``."""
        _ = archetype
        elig: list[str] = []
        if native_app_count >= 2 and has_hub_prose_links and app_topology != "single_app_deep":
            elig.append("hub_note_message")
        elig.extend(("relational_ranked", "direct_named"))
        positive_elig = [m for m in elig if self.discovery_mode_targets.get(m, 0.0) > 0.0]
        if positive_elig:
            elig = positive_elig
        with self._lock:
            pick = _pick_highest_deficit(elig, self.discovery_mode_targets, self._discovery_mode_counts, seed)
            self._discovery_mode_counts[pick] += 1
            return pick  # type: ignore[return-value]

    def needs_supervisor_details(self) -> bool:
        """Return True if realized supervisor-detail share is below ``supervisor_details_target``."""
        with self._lock:
            if self._total_tasks == 0:
                return self.supervisor_details_target > 0.0
            return (self._supervisor_details_tasks / self._total_tasks) < self.supervisor_details_target

    def pick_interaction_rounds(self, base_task: Any, seed: int) -> int:
        """Pick an eligible interaction round depth (0, 1, 2, or 3) by highest deficit."""
        is_readonly = bool(getattr(getattr(base_task, "verifier", None), "expect_zero_mutations", False))
        tc = getattr(base_task, "target_context", None) or {}
        if is_readonly:
            plan = getattr(base_task, "task_plan_ir", None)
            pk_col = str(tc.get("pk_col") or "")
            steps = getattr(plan, "steps", ()) or ()
            has_agg = any(
                getattr(s, "op", "") == "aggregate"
                and (
                    bool(getattr(s, "endpoint", ""))
                    or str((getattr(s, "params", None) or {}).get("mode") or "sum")
                    in ("avg", "sum", "count", "top_k_list", "group_argmax", "group_argmin")
                )
                for s in steps
            )
            filters_pk = any(
                getattr(s, "op", "") == "filter"
                and pk_col
                and pk_col in dict((getattr(s, "params", None) or {}).get("where") or {})
                for s in steps
            )
            elig_rounds = [0] if (has_agg and not filters_pk) else [0, 1]
        else:
            is_batch = bool(tc.get("is_batch"))
            is_pure_create = str(tc.get("mutate_ep_kind") or "") == "create" and not bool(tc.get("row_arg_map"))
            elig_rounds = [0, 1, 2] if is_batch or is_pure_create else [0, 1, 2, 3]
        elig_keys = [f"rounds_{r}" for r in elig_rounds]
        with self._lock:
            pick = _pick_highest_deficit(elig_keys, self.interaction_rounds_targets, self._interaction_rounds_counts, seed)
            self._interaction_rounds_counts[pick] += 1
            return int(pick.split("_", 1)[1])

    def should_include_supervisor_lookup(self, setting_kind: str, seed: int) -> bool:
        """Return True when a task should exercise supervisor address/card/profile details."""
        if setting_kind != "personal":
            return False
        with self._lock:
            share = (self._supervisor_details_tasks / self._total_tasks) if self._total_tasks > 0 else 0.0
            if share < self.supervisor_details_target:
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
        topos: Counter[str] = Counter()
        disc_modes: Counter[str] = Counter()
        rounds: Counter[str] = Counter()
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
            topos[extract_app_topology(t)] += 1
            disc_modes[extract_discovery_mode(t)] += 1
            rounds[extract_interaction_rounds(t)] += 1
            ak = extract_task_action_kind(t)
            if ak != "readonly":
                actions[ak] += 1
                mut_total += 1
            if task_is_multi_app_personal(t):
                map_cnt += 1
            if task_uses_supervisor_details(t):
                sup_cnt += 1

        sup_summary = {
            "target_share": round(self.supervisor_details_target, 4),
            "actual_count": sup_cnt,
            "actual_share": round(sup_cnt / n, 4) if n > 0 else 0.0,
        }
        return {
            "domain_category": _coverage_table(self.domain_targets, d_cats, n),
            "setting_kind": _coverage_table(self.setting_targets, settings, n),
            "archetype": _coverage_table(self.archetype_targets, arches, n),
            "mutate_action_kind": _coverage_table(self.action_kind_targets, actions, mut_total),
            "category": _coverage_table(self.category_targets, cats, n),
            "app_topology": _coverage_table(self.app_topology_targets, topos, n),
            "discovery_mode": _coverage_table(self.discovery_mode_targets, disc_modes, n),
            "interaction_rounds": _coverage_table(self.interaction_rounds_targets, rounds, n),
            "multi_app_personal_share": {
                "target_share": MULTI_APP_PERSONAL_TARGET,
                "actual_count": map_cnt,
                "actual_share": round(map_cnt / n, 4) if n > 0 else 0.0,
            },
            "supervisor_details_share": sup_summary,
            "supervisor_details": sup_summary,
        }
