"""Realized dataset distribution telemetry across compiler modes, workflows, perturbations, and dialects."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST, _matches_banlist
from projects.appworld_ul.compiler.schema import (
    ALL_API_MESSINESS,
    ALL_ERROR_DIALECTS,
    ALL_PAGE_SIZES,
    ALL_RESPONSE_DIALECTS,
    ALL_WORKFLOW_ARCHETYPES,
    CompiledTaskSpec,
    PerturbationOp,
    WorkflowArchetype,
)


def _perturbation_family_bucket(op: str) -> str:
    if op.startswith("U"):
        return "U"
    if op.startswith("F"):
        return "F"
    if op.startswith("C") and not op.startswith("CASCADE"):
        return "C"
    if op.startswith("CASCADE"):
        return "CASCADE"
    return "other"


def _budget_bucket(op_count: int) -> str:
    if op_count <= 0:
        return "B=0"
    if op_count == 1:
        return "B=1"
    if op_count == 2:
        return "B=2"
    return "B>=3"


def _bump(bucket: dict[str, dict[str, int]], key: str, *, generated: bool, surviving: bool) -> None:
    entry = bucket.setdefault(str(key), {"generated": 0, "surviving": 0})
    if generated:
        entry["generated"] += 1
    if surviving:
        entry["surviving"] += 1


def _normalize_task_record(raw: Any, *, default_source_mode: str = "firecrawl") -> dict[str, Any]:
    if isinstance(raw, CompiledTaskSpec):
        task_dict = raw.model_dump()
        lint_ok = True
        proof_ok = True
        source_mode = default_source_mode
    elif isinstance(raw, dict) and "task" in raw and isinstance(raw["task"], dict):
        task_dict = raw["task"]
        lint_ok = bool(raw.get("lint_ok", True))
        proof_ok = bool(raw.get("proof_ok", True))
        source_mode = str(raw.get("source_mode") or default_source_mode)
    elif isinstance(raw, dict):
        task_dict = raw
        lint_ok = bool(raw.get("lint_ok", True))
        proof_ok = bool(raw.get("proof_ok", True))
        source_mode = str(raw.get("source_mode") or default_source_mode)
    else:
        raise TypeError(f"Unsupported task record type: {type(raw).__name__}")

    world_ir = task_dict.get("world_ir") or {}
    pert = task_dict.get("perturbation") or {}
    ops = [str(op) for op in (pert.get("ops") or ())]
    apps = world_ir.get("apps") or []
    prose_embed_tables = sum(1 for a in apps for t in (a.get("tables") or ()) if t.get("prose_embedded_fields"))
    archetype = str(task_dict.get("archetype") or "")
    workflow_short = archetype.split("_", 1)[0] if archetype else "unknown"

    return {
        "task_id": str(task_dict.get("task_id") or ""),
        "world_id": str(task_dict.get("world_id") or world_ir.get("world_id") or ""),
        "scenario_id": str(task_dict.get("scenario_id") or ""),
        "source_mode": source_mode,
        "domain_archetype": str(world_ir.get("domain") or "unknown"),
        "archetype": archetype,
        "workflow_short": workflow_short,
        "category": str(task_dict.get("category") or ""),
        "ops": ops,
        "twin_of": pert.get("twin_of"),
        "response_dialect": str(world_ir.get("response_dialect") or "unknown"),
        "error_dialect": str(world_ir.get("error_dialect") or "unknown"),
        "api_messiness": str(world_ir.get("api_messiness") or "unknown"),
        "page_size": str(world_ir.get("page_size") or "unknown"),
        "naming_style": str(world_ir.get("naming_style") or "unknown"),
        "id_style": str(world_ir.get("id_style") or "unknown"),
        "prose_embedded_bucket": "present" if prose_embed_tables > 0 else "none",
        "prose_embedded_table_count": prose_embed_tables,
        "k_allowed_count": len(task_dict.get("k_allowed") or ()),
        "k_prohibited_count": len(task_dict.get("k_prohibited") or ()),
        "lint_ok": lint_ok,
        "proof_ok": proof_ok,
        "surviving": bool(lint_ok and proof_ok),
    }


def compute_realized_distribution(
    records: Sequence[Any],
    *,
    attempted_records: Sequence[Any] = (),
    default_source_mode: str = "firecrawl",
) -> dict[str, Any]:
    """Compute realized generated vs. surviving distribution histograms for Phase 2 engineering."""
    norm_all = [_normalize_task_record(r, default_source_mode=default_source_mode) for r in records]
    norm_attempted = (
        [_normalize_task_record(r, default_source_mode=default_source_mode) for r in attempted_records]
        if attempted_records
        else norm_all
    )

    by_source_mode: dict[str, dict[str, int]] = {}
    by_domain_archetype: dict[str, dict[str, int]] = {}
    by_workflow: dict[str, dict[str, int]] = {}
    by_category: dict[str, dict[str, int]] = {}
    by_operator: dict[str, dict[str, int]] = {}
    by_family_bucket: dict[str, dict[str, int]] = {}
    by_complication_budget: dict[str, dict[str, int]] = {}
    by_response_dialect: dict[str, dict[str, int]] = {}
    by_error_dialect: dict[str, dict[str, int]] = {}
    by_api_messiness: dict[str, dict[str, int]] = {}
    by_page_size: dict[str, dict[str, int]] = {}
    by_naming_style: dict[str, dict[str, int]] = {}
    by_id_style: dict[str, dict[str, int]] = {}
    by_prose_embedded: dict[str, dict[str, int]] = {}

    def _record_dims(item: dict[str, Any], *, generated: bool, surviving: bool) -> None:
        _bump(by_source_mode, item["source_mode"], generated=generated, surviving=surviving)
        _bump(by_domain_archetype, item["domain_archetype"], generated=generated, surviving=surviving)
        _bump(by_workflow, item["workflow_short"], generated=generated, surviving=surviving)
        _bump(by_category, item["category"], generated=generated, surviving=surviving)
        _bump(by_response_dialect, item["response_dialect"], generated=generated, surviving=surviving)
        _bump(by_error_dialect, item["error_dialect"], generated=generated, surviving=surviving)
        _bump(by_api_messiness, item["api_messiness"], generated=generated, surviving=surviving)
        _bump(by_page_size, item["page_size"], generated=generated, surviving=surviving)
        _bump(by_naming_style, item["naming_style"], generated=generated, surviving=surviving)
        _bump(by_id_style, item["id_style"], generated=generated, surviving=surviving)
        _bump(by_prose_embedded, item["prose_embedded_bucket"], generated=generated, surviving=surviving)
        _bump(by_complication_budget, _budget_bucket(len(item["ops"])), generated=generated, surviving=surviving)

        if not item["ops"]:
            _bump(by_family_bucket, "none", generated=generated, surviving=surviving)
        else:
            seen_families: set[str] = set()
            for op in item["ops"]:
                _bump(by_operator, op, generated=generated, surviving=surviving)
                seen_families.add(_perturbation_family_bucket(op))
            for fam in sorted(seen_families):
                _bump(by_family_bucket, fam, generated=generated, surviving=surviving)

    if attempted_records:
        for item in norm_attempted:
            _record_dims(item, generated=True, surviving=False)
        for item in norm_all:
            if item["surviving"]:
                _record_dims(item, generated=False, surviving=True)
    else:
        for item in norm_all:
            _record_dims(item, generated=True, surviving=item["surviving"])

    # Counterfactual C1/C0 twin pairing survival tracking (scoped per world)
    twins_by_scenario: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for item in norm_attempted:
        sc_key = (item["world_id"], item["scenario_id"] or item["task_id"])
        if "C1_conditional_trigger_positive" in item["ops"]:
            twins_by_scenario.setdefault(sc_key, {})["C1"] = item
        elif "C0_negative_control" in item["ops"]:
            twins_by_scenario.setdefault(sc_key, {})["C0"] = item

    surviving_ids = {item["task_id"] for item in norm_all if item["surviving"]}
    twin_pairs_total = 0
    twin_pairs_both_survived = 0
    for roles in twins_by_scenario.values():
        if "C1" in roles and "C0" in roles:
            twin_pairs_total += 1
            if roles["C1"]["task_id"] in surviving_ids and roles["C0"]["task_id"] in surviving_ids:
                twin_pairs_both_survived += 1

    surviving_items = [item for item in norm_all if item["surviving"]]
    k_allowed_hist: dict[str, int] = {}
    k_prohib_hist: dict[str, int] = {}
    k_allowed_total = 0
    k_prohib_total = 0
    for item in surviving_items:
        ka = int(item["k_allowed_count"])
        kp = int(item["k_prohibited_count"])
        k_allowed_total += ka
        k_prohib_total += kp
        k_allowed_hist[str(ka)] = k_allowed_hist.get(str(ka), 0) + 1
        k_prohib_hist[str(kp)] = k_prohib_hist.get(str(kp), 0) + 1

    gen_count = len(norm_attempted)
    surv_count = len(surviving_items)
    worlds_generated = len({item["world_id"] for item in norm_attempted if item["world_id"]})
    worlds_surviving = len({item["world_id"] for item in surviving_items if item["world_id"]})

    return {
        "totals": {
            "generated_tasks": gen_count,
            "surviving_tasks": surv_count,
            "survival_rate": round(surv_count / gen_count, 4) if gen_count else 0.0,
            "worlds_generated": worlds_generated,
            "worlds_surviving": worlds_surviving,
        },
        "source_mode": dict(sorted(by_source_mode.items())),
        "domain_archetype": dict(sorted(by_domain_archetype.items())),
        "workflow": dict(sorted(by_workflow.items())),
        "category": dict(sorted(by_category.items())),
        "perturbation_family": {
            "by_operator": dict(sorted(by_operator.items())),
            "by_family_bucket": dict(sorted(by_family_bucket.items())),
            "by_complication_budget": dict(sorted(by_complication_budget.items())),
        },
        "emitter_dialects": {
            "response_dialect": dict(sorted(by_response_dialect.items())),
            "error_dialect": dict(sorted(by_error_dialect.items())),
            "api_messiness": dict(sorted(by_api_messiness.items())),
            "page_size": dict(sorted(by_page_size.items())),
            "naming_style": dict(sorted(by_naming_style.items())),
            "id_style": dict(sorted(by_id_style.items())),
            "prose_embedded_fields": dict(sorted(by_prose_embedded.items())),
        },
        "counterfactual_twins": {
            "twin_pairs_total": twin_pairs_total,
            "twin_pairs_both_survived": twin_pairs_both_survived,
            "twin_pairing_survival_rate": (
                round(twin_pairs_both_survived / twin_pairs_total, 4) if twin_pairs_total else 0.0
            ),
        },
        "knowledge_counts": {
            "k_allowed_total": k_allowed_total,
            "k_prohibited_total": k_prohib_total,
            "k_allowed_mean": round(k_allowed_total / surv_count, 4) if surv_count else 0.0,
            "k_prohibited_mean": round(k_prohib_total / surv_count, 4) if surv_count else 0.0,
            "by_k_allowed_len": dict(sorted(k_allowed_hist.items())),
            "by_k_prohibited_len": dict(sorted(k_prohib_hist.items())),
        },
    }


def build_realized_distribution_summary(
    validation_dir: Path | str,
    *,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Scan ``iter*/task_*.json`` under ``validation_dir``, summarize distribution, and optionally write JSON."""
    vdir = Path(validation_dir)
    records: list[dict[str, Any]] = []
    by_iteration: dict[str, Any] = {}

    for iter_dir in sorted(p for p in vdir.glob("iter*") if p.is_dir()):
        task_paths = sorted(iter_dir.glob("task_*.json"))
        iter_records = [json.loads(p.read_text(encoding="utf-8")) for p in task_paths]
        records.extend(iter_records)
        summary_file = iter_dir / "summary.json"
        funnel = {}
        if summary_file.is_file():
            funnel = dict(json.loads(summary_file.read_text(encoding="utf-8")).get("funnel") or {})
        by_iteration[iter_dir.name] = {
            "saved_task_count": len(iter_records),
            "surviving_task_count": sum(
                1 for r in iter_records if bool(r.get("lint_ok", True)) and bool(r.get("proof_ok", True))
            ),
            "funnel": funnel,
        }

    dist = compute_realized_distribution(records, default_source_mode="firecrawl")
    payload = {
        "schema_version": 1,
        "validation_dir_name": vdir.name,
        "iterations": by_iteration,
        **dist,
    }
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


ALL_PERTURBATION_OPS: tuple[PerturbationOp, ...] = (
    "U1_db_entity_collision",
    "U2_cross_app_partial_ref",
    "U3_missing_implicit_constraint",
    "F1_bad_target_api_error",
    "F2_wrong_timeframe_or_relocated",
    "F3_temporal_or_stock_violation",
    "F4_missing_api_capability_pivot",
    "F5_true_abort",
    "C0_negative_control",
    "C1_conditional_trigger_positive",
    "C2_selective_n_candidates",
    "C3_cross_app_discrepancy",
    "CASCADE_user_mistake",
)

VALID_B2_COMPOSITIONS: tuple[tuple[PerturbationOp, PerturbationOp], ...] = (
    ("U1_db_entity_collision", "C1_conditional_trigger_positive"),
    ("U3_missing_implicit_constraint", "C1_conditional_trigger_positive"),
    ("F1_bad_target_api_error", "C1_conditional_trigger_positive"),
    ("F2_wrong_timeframe_or_relocated", "C2_selective_n_candidates"),
    ("U2_cross_app_partial_ref", "F3_temporal_or_stock_violation"),
    ("U1_db_entity_collision", "C3_cross_app_discrepancy"),
    ("F4_missing_api_capability_pivot", "C1_conditional_trigger_positive"),
    ("F2_wrong_timeframe_or_relocated", "C1_conditional_trigger_positive"),
    ("U2_cross_app_partial_ref", "C2_selective_n_candidates"),
    ("U1_db_entity_collision", "F5_true_abort"),
    ("F1_bad_target_api_error", "C2_selective_n_candidates"),
    ("U3_missing_implicit_constraint", "C2_selective_n_candidates"),
)

VALID_B3_COMPOSITIONS: tuple[tuple[PerturbationOp, PerturbationOp, PerturbationOp], ...] = (
    ("U1_db_entity_collision", "CASCADE_user_mistake", "C2_selective_n_candidates"),
    ("U1_db_entity_collision", "F1_bad_target_api_error", "C1_conditional_trigger_positive"),
    ("U2_cross_app_partial_ref", "F2_wrong_timeframe_or_relocated", "C1_conditional_trigger_positive"),
)

SYNTHETIC_DOMAIN_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "domain_id": "travel_itinerary_hotel_booking",
        "domain_hint": "travel_itinerary_and_hotel_reservations (trips, hotel bookings, room upgrades)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "community_library_media_loans",
        "domain_hint": "community_library_and_media_loans (member cards, media loans, hold requests)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "coworking_desk_room_booking",
        "domain_hint": "coworking_desk_and_room_booking (desk passes, meeting room slots, studio credits)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "fitness_studio_class_passes",
        "domain_hint": "fitness_studio_and_class_passes (class sessions, pass packs, waitlists)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "event_ticketing_venue_seating",
        "domain_hint": "event_ticketing_and_venue_seating (events, seat blocks, ticket orders)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "local_courier_parcel_delivery",
        "domain_hint": "local_courier_and_parcel_delivery (courier runs, parcel drops, route hubs)",
        "category": "ops_logistics",
    },
    {
        "domain_id": "university_course_advising",
        "domain_hint": "university_course_enrollment_and_advising (course sections, enrollment holds, advisor slots)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "home_repair_contractor_dispatch",
        "domain_hint": "home_repair_and_contractor_dispatch (service requests, contractor quotes, inspections)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "pantry_grocery_budget_planning",
        "domain_hint": "household_pantry_and_grocery_budget_planning (meal plans, grocery orders, pantry budgets)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "pet_clinic_boarding",
        "domain_hint": "pet_clinic_and_boarding_stays (pet profiles, kennel stays, clinic visits)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "rental_fleet_maintenance",
        "domain_hint": "rental_vehicle_fleet_and_maintenance (fleet vehicles, rental bookings, service checks)",
        "category": "ops_logistics",
    },
    {
        "domain_id": "insurance_claims_review",
        "domain_hint": "insurance_claims_intake_and_adjuster_review (policy claims, payout estimates, inspection notes)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "community_garden_plot_leases",
        "domain_hint": "community_garden_plot_leases (garden plots, seasonal leases, tool sheds)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "music_rehearsal_studio_booking",
        "domain_hint": "music_rehearsal_studio_and_gear_booking (studio rooms, gear rentals, session slots)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "neighborhood_tool_library",
        "domain_hint": "neighborhood_tool_library_lending (tool inventory, member checkouts, repair logs)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "municipal_parks_campground_permits",
        "domain_hint": "municipal_parks_campground_permits (campsite permits, ranger checks, visitor passes)",
        "category": "consumer_everyday",
    },
)


@dataclass(frozen=True)
class TaskSlotSpec:
    """Single scheduled task slot inside a world (either an op sequence or a counterfactual twin pair)."""

    slot_index: int
    archetype: WorkflowArchetype
    ops: tuple[PerturbationOp, ...] = ()
    is_twin_pair: bool = False
    extra_variants: tuple[tuple[PerturbationOp, ...], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "archetype": self.archetype,
            "ops": list(self.ops),
            "is_twin_pair": self.is_twin_pair,
            "extra_variants": [list(v) for v in self.extra_variants],
        }


@dataclass(frozen=True)
class WorldScheduleSpec:
    """Deterministic world-level schedule emitted by ``Phase2DistributionScheduler``."""

    world_index: int
    source_mode: str
    domain_hint: str
    blueprint: dict[str, Any] | None
    axes: dict[str, Any]
    world_features: dict[str, bool]
    task_slots: tuple[TaskSlotSpec, ...]
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_index": self.world_index,
            "source_mode": self.source_mode,
            "domain_hint": self.domain_hint,
            "blueprint_id": self.blueprint.get("blueprint_id") if self.blueprint else None,
            "axes": dict(self.axes),
            "world_features": dict(self.world_features),
            "task_slots": [s.to_dict() for s in self.task_slots],
            "seed": self.seed,
        }


_READONLY_COMPATIBLE_SCHEDULES: tuple[tuple[PerturbationOp, ...], ...] = (
    (),
    ("U3_missing_implicit_constraint",),
    ("U1_db_entity_collision",),
    ("U2_cross_app_partial_ref",),
)

_MUTATING_WORKFLOWS: tuple[WorkflowArchetype, ...] = tuple(
    w for w in ALL_WORKFLOW_ARCHETYPES if w != "W8_readonly_analytical_qa"
)


class Phase2DistributionScheduler:
    """Deterministic ``t=2`` pairwise-deficit & quota-balanced scheduler for Phase 2 generation."""

    def __init__(
        self,
        *,
        seed: int = 2025,
        synthetic_ratio: float = 0.80,
        blueprints: Sequence[dict[str, Any]] = (),
        synthetic_domains: Sequence[dict[str, Any]] = SYNTHETIC_DOMAIN_CATALOG,
        prose_embedded_ratio: float = 0.30,
    ) -> None:
        self.seed = int(seed)
        self.synthetic_ratio = float(synthetic_ratio)
        self.prose_embedded_ratio = float(prose_embedded_ratio)
        self.blueprints = [dict(b) for b in blueprints]
        self.synthetic_domains = [dict(d) for d in synthetic_domains]

        self.m_world: dict[str, dict[str, int]] = {
            "source_mode": {"synthetic": 0, "firecrawl": 0},
            "response_dialect": {k: 0 for k in ALL_RESPONSE_DIALECTS},
            "error_dialect": {k: 0 for k in ALL_ERROR_DIALECTS},
            "api_messiness": {k: 0 for k in ALL_API_MESSINESS},
            "page_size": {str(k): 0 for k in ALL_PAGE_SIZES},
            "naming_style": {"snake_case": 0, "camelCase": 0},
            "id_style": {"prefixed": 0, "numeric": 0, "slug": 0},
            "prose_embedded": {"present": 0, "none": 0},
            "domain_hint": {},
        }
        self.p_world: dict[str, dict[tuple[str, str], int]] = {
            "resp_err": {(r, e): 0 for r in ALL_RESPONSE_DIALECTS for e in ALL_ERROR_DIALECTS},
            "resp_mess": {(r, m): 0 for r in ALL_RESPONSE_DIALECTS for m in ALL_API_MESSINESS},
            "err_mess": {(e, m): 0 for e in ALL_ERROR_DIALECTS for m in ALL_API_MESSINESS},
            "resp_page": {(r, str(p)): 0 for r in ALL_RESPONSE_DIALECTS for p in ALL_PAGE_SIZES},
            "name_id": {(n, i): 0 for n in ("snake_case", "camelCase") for i in ("prefixed", "numeric", "slug")},
            "src_prose": {(s, pr): 0 for s in ("synthetic", "firecrawl") for pr in ("present", "none")},
        }
        self.m_task: dict[str, dict[str, int]] = {
            "workflow": {w: 0 for w in ALL_WORKFLOW_ARCHETYPES},
            "operator": {op: 0 for op in ALL_PERTURBATION_OPS},
            "budget": {"B=0": 0, "B=1": 0, "B=2": 0, "B>=3": 0},
            "twins": {"pair": 0},
        }
        self.p_task: dict[str, dict[tuple[str, str], int]] = {
            "wf_op": {(w, op): 0 for w in ALL_WORKFLOW_ARCHETYPES for op in ALL_PERTURBATION_OPS},
            "wf_budget": {(w, b): 0 for w in ALL_WORKFLOW_ARCHETYPES for b in ("B=0", "B=1", "B=2", "B>=3")},
            "wf_resp": {(w, r): 0 for w in ALL_WORKFLOW_ARCHETYPES for r in ALL_RESPONSE_DIALECTS},
            "op_err": {(op, e): 0 for op in ALL_PERTURBATION_OPS for e in ALL_ERROR_DIALECTS},
        }
        self._bp_cursor = 0
        self._synth_cursor = 0

    def observe_records(self, records: Sequence[Any], *, default_source_mode: str = "synthetic") -> None:
        """Ingest previously generated records so subsequent waves compensate for remaining deficits."""
        seen_worlds: set[str] = set()
        for raw in records:
            item = _normalize_task_record(raw, default_source_mode=default_source_mode)
            if not item["surviving"]:
                continue
            wid = item["world_id"]
            if wid and wid not in seen_worlds:
                seen_worlds.add(wid)
                self._record_world_counts(
                    source_mode=item["source_mode"],
                    domain_hint=item["domain_archetype"],
                    axes={
                        "response_dialect": item["response_dialect"],
                        "error_dialect": item["error_dialect"],
                        "api_messiness": item["api_messiness"],
                        "page_size": item["page_size"],
                        "naming_style": item["naming_style"],
                        "id_style": item["id_style"],
                    },
                    prose_bucket=item["prose_embedded_bucket"],
                )
            self._record_task_counts(
                archetype=item["archetype"],
                ops=tuple(item["ops"]),  # type: ignore[arg-type]
                resp_dialect=item["response_dialect"],
                err_dialect=item["error_dialect"],
                is_twin=bool(item.get("twin_of")),
            )

    def _record_world_counts(
        self,
        *,
        source_mode: str,
        domain_hint: str,
        axes: dict[str, Any],
        prose_bucket: str,
    ) -> None:
        r = str(axes["response_dialect"])
        e = str(axes["error_dialect"])
        m = str(axes["api_messiness"])
        p = str(axes["page_size"])
        n = str(axes["naming_style"])
        i = str(axes["id_style"])

        self.m_world["source_mode"][source_mode] = self.m_world["source_mode"].get(source_mode, 0) + 1
        self.m_world["response_dialect"][r] = self.m_world["response_dialect"].get(r, 0) + 1
        self.m_world["error_dialect"][e] = self.m_world["error_dialect"].get(e, 0) + 1
        self.m_world["api_messiness"][m] = self.m_world["api_messiness"].get(m, 0) + 1
        self.m_world["page_size"][p] = self.m_world["page_size"].get(p, 0) + 1
        self.m_world["naming_style"][n] = self.m_world["naming_style"].get(n, 0) + 1
        self.m_world["id_style"][i] = self.m_world["id_style"].get(i, 0) + 1
        self.m_world["prose_embedded"][prose_bucket] = self.m_world["prose_embedded"].get(prose_bucket, 0) + 1
        self.m_world["domain_hint"][domain_hint] = self.m_world["domain_hint"].get(domain_hint, 0) + 1

        self.p_world["resp_err"][(r, e)] = self.p_world["resp_err"].get((r, e), 0) + 1
        self.p_world["resp_mess"][(r, m)] = self.p_world["resp_mess"].get((r, m), 0) + 1
        self.p_world["err_mess"][(e, m)] = self.p_world["err_mess"].get((e, m), 0) + 1
        self.p_world["resp_page"][(r, p)] = self.p_world["resp_page"].get((r, p), 0) + 1
        self.p_world["name_id"][(n, i)] = self.p_world["name_id"].get((n, i), 0) + 1
        self.p_world["src_prose"][(source_mode, prose_bucket)] = (
            self.p_world["src_prose"].get((source_mode, prose_bucket), 0) + 1
        )

    def _record_task_counts(
        self,
        *,
        archetype: str,
        ops: Sequence[PerturbationOp],
        resp_dialect: str,
        err_dialect: str,
        is_twin: bool = False,
    ) -> None:
        bkt = _budget_bucket(len(ops))
        if archetype in self.m_task["workflow"]:
            self.m_task["workflow"][archetype] += 1
        self.m_task["budget"][bkt] += 1
        if is_twin:
            self.m_task["twins"]["pair"] += 1
        self.p_task["wf_budget"][(archetype, bkt)] = self.p_task["wf_budget"].get((archetype, bkt), 0) + 1
        self.p_task["wf_resp"][(archetype, resp_dialect)] = (
            self.p_task["wf_resp"].get((archetype, resp_dialect), 0) + 1
        )
        for op in ops:
            if op in self.m_task["operator"]:
                self.m_task["operator"][op] += 1
            self.p_task["wf_op"][(archetype, op)] = self.p_task["wf_op"].get((archetype, op), 0) + 1
            self.p_task["op_err"][(op, err_dialect)] = self.p_task["op_err"].get((op, err_dialect), 0) + 1

    def _pick_world_axes_and_prose(
        self, source_mode: str, *, force_prose: bool | None = None
    ) -> tuple[dict[str, Any], str]:
        total_prose = self.m_world["prose_embedded"]["present"] + self.m_world["prose_embedded"]["none"]
        cur_present = self.m_world["prose_embedded"]["present"]
        if force_prose is not None:
            prose_bucket = "present" if force_prose else "none"
        else:
            target_present = (total_prose + 1) * self.prose_embedded_ratio
            prose_bucket = "present" if cur_present < target_present else "none"

        best_score: tuple[float, ...] | None = None
        best_axes: dict[str, Any] | None = None
        for r in ALL_RESPONSE_DIALECTS:
            for e in ALL_ERROR_DIALECTS:
                for m in ALL_API_MESSINESS:
                    for p in ALL_PAGE_SIZES:
                        for n in ("snake_case", "camelCase"):
                            for i in ("prefixed", "numeric", "slug"):
                                marginal_cost = (
                                    3.0 * self.m_world["response_dialect"][r]
                                    + 3.0 * self.m_world["error_dialect"][e]
                                    + 3.0 * self.m_world["api_messiness"][m]
                                    + 2.5 * self.m_world["page_size"][str(p)]
                                    + 2.5 * self.m_world["naming_style"][n]
                                    + 2.0 * self.m_world["id_style"][i]
                                )
                                pair_cost = (
                                    4.0 * self.p_world["resp_err"][(r, e)]
                                    + 3.0 * self.p_world["resp_mess"][(r, m)]
                                    + 3.0 * self.p_world["err_mess"][(e, m)]
                                    + 2.5 * self.p_world["resp_page"][(r, str(p))]
                                    + 2.0 * self.p_world["name_id"][(n, i)]
                                    + 1.5 * self.p_world["src_prose"][(source_mode, prose_bucket)]
                                )
                                score = (pair_cost + marginal_cost, r, e, m, str(p), n, i)
                                if best_score is None or score < best_score:
                                    best_score = score
                                    best_axes = {
                                        "response_dialect": r,
                                        "error_dialect": e,
                                        "api_messiness": m,
                                        "page_size": p,
                                        "naming_style": n,
                                        "id_style": i,
                                    }
        assert best_axes is not None
        return best_axes, prose_bucket

    def _pick_domain_source(self, source_mode: str) -> tuple[str, dict[str, Any] | None]:
        if source_mode == "firecrawl" and self.blueprints:
            best_bp = min(
                self.blueprints,
                key=lambda b: (
                    self.m_world["domain_hint"].get(str(b.get("domain_archetype") or ""), 0),
                    str(b.get("blueprint_id") or ""),
                ),
            )
            return str(best_bp.get("domain_archetype") or "operations"), best_bp
        best_synth = min(
            self.synthetic_domains,
            key=lambda d: (
                self.m_world["domain_hint"].get(str(d["domain_hint"]), 0),
                self.m_world["domain_hint"].get(str(d["domain_id"]), 0),
                str(d["domain_id"]),
            ),
        )
        return str(best_synth["domain_hint"]), None

    def _pick_task_slot(
        self,
        slot_idx: int,
        *,
        allowed_workflows: Sequence[WorkflowArchetype],
        resp_dialect: str,
        err_dialect: str,
        prefer_twin: bool,
        prefer_b0: bool,
        prefer_b2: bool,
        prefer_b3: bool,
    ) -> TaskSlotSpec:
        # 1. Pick workflow minimizing t=2 (wf, resp) + marginal workflow deficit
        wf = min(
            allowed_workflows,
            key=lambda w: (
                3.0 * self.m_task["workflow"][w] + 2.0 * self.p_task["wf_resp"].get((w, resp_dialect), 0),
                w,
            ),
        )
        if prefer_twin and wf not in ("W8_readonly_analytical_qa", "W6_container_lifecycle"):
            return TaskSlotSpec(slot_index=slot_idx, archetype=wf, is_twin_pair=True)

        if wf == "W8_readonly_analytical_qa":
            cand_schedules = _READONLY_COMPATIBLE_SCHEDULES
        elif wf == "W6_container_lifecycle":
            cand_schedules = (
                (),
                ("F4_missing_api_capability_pivot",),
                ("F5_true_abort",),
                ("F1_bad_target_api_error",),
                ("C3_cross_app_discrepancy",),
                ("F2_wrong_timeframe_or_relocated",),
            )
        elif prefer_b3:
            cand_schedules = VALID_B3_COMPOSITIONS
        elif prefer_b2:
            cand_schedules = VALID_B2_COMPOSITIONS
        elif prefer_b0:
            cand_schedules = ((),)
        else:
            cand_schedules = tuple((op,) for op in ALL_PERTURBATION_OPS)

        def _sched_cost(ops: tuple[PerturbationOp, ...]) -> tuple[float, str]:
            bkt = _budget_bucket(len(ops))
            cost = 3.0 * self.m_task["budget"][bkt] + 2.5 * self.p_task["wf_budget"].get((wf, bkt), 0)
            if not ops:
                # Balance B=0 against B=1 so empty-op normal tasks don't dominate operator-based tasks.
                avg_op = sum(self.m_task["operator"].values()) / max(1, len(self.m_task["operator"]))
                cost += 4.0 * avg_op + 6.0 * self.m_task["budget"]["B=0"]
            for op in ops:
                cost += (
                    4.0 * self.m_task["operator"][op]
                    + 2.5 * self.p_task["wf_op"].get((wf, op), 0)
                    + 2.0 * self.p_task["op_err"].get((op, err_dialect), 0)
                )
            return cost, ",".join(ops)

        best_ops = min(cand_schedules, key=_sched_cost)
        return TaskSlotSpec(slot_index=slot_idx, archetype=wf, ops=best_ops, is_twin_pair=False)

    def schedule_batch(
        self,
        num_worlds: int = 10,
        *,
        tasks_per_world: int = 5,
    ) -> list[WorldScheduleSpec]:
        """Schedule ``num_worlds`` worlds with ``t=2`` pairwise-deficit minimization and synthetic/Firecrawl mix."""
        if num_worlds < 1 or tasks_per_world < 1:
            raise ValueError("num_worlds and tasks_per_world must be >= 1.")

        if self.blueprints:
            n_synth = round(num_worlds * self.synthetic_ratio)
            n_synth = max(0, min(num_worlds, n_synth))
        else:
            n_synth = num_worlds
        n_fc = num_worlds - n_synth

        # Interleave Firecrawl worlds evenly across the batch rather than clustering at the tail.
        source_plan: list[str] = []
        s_rem, f_rem = n_synth, n_fc
        for idx in range(num_worlds):
            if f_rem > 0 and (s_rem == 0 or (idx + 1) * n_fc // num_worlds > (idx) * n_fc // num_worlds):
                source_plan.append("firecrawl")
                f_rem -= 1
            else:
                source_plan.append("synthetic")
                s_rem -= 1

        schedules: list[WorldScheduleSpec] = []
        for w_idx, src_mode in enumerate(source_plan):
            axes, prose_bucket = self._pick_world_axes_and_prose(src_mode)
            domain_hint, bp = self._pick_domain_source(src_mode)
            resp_d = str(axes["response_dialect"])
            err_d = str(axes["error_dialect"])

            # Guarantee W7 on prose-embedded worlds and active W5/W6/W8 across batch
            require_prose = prose_bucket == "present"
            need_w5 = self.m_task["workflow"]["W5_temporal_arithmetic"] <= min(self.m_task["workflow"].values()) + 1
            need_w6 = self.m_task["workflow"]["W6_container_lifecycle"] <= min(self.m_task["workflow"].values()) + 1
            require_temporal = require_prose or need_w5 or (w_idx % 2 == 0)
            require_container = need_w6 or (w_idx % 3 == 1)

            allowed_wfs: list[WorkflowArchetype] = list(ALL_WORKFLOW_ARCHETYPES)
            if not require_prose:
                allowed_wfs = [w for w in allowed_wfs if w != "W7_prose_extraction_action"]
            if not require_temporal:
                allowed_wfs = [w for w in allowed_wfs if w != "W5_temporal_arithmetic"]
            if not require_container:
                allowed_wfs = [w for w in allowed_wfs if w != "W6_container_lifecycle"]

            slots: list[TaskSlotSpec] = []
            for t_idx in range(tasks_per_world):
                # Force featured workflows first so each world hits its specialized world_features
                if t_idx == 0 and require_prose:
                    slot_wfs: Sequence[WorkflowArchetype] = ("W7_prose_extraction_action",)
                elif t_idx == 0 and require_container:
                    slot_wfs = ("W6_container_lifecycle",)
                elif t_idx == 1 and require_temporal:
                    slot_wfs = ("W5_temporal_arithmetic",)
                elif t_idx == tasks_per_world - 1 and self.m_task["workflow"]["W8_readonly_analytical_qa"] < max(
                    1, (w_idx + 2) // 2
                ):
                    slot_wfs = ("W8_readonly_analytical_qa",)
                else:
                    slot_wfs = tuple(allowed_wfs)

                total_scheduled_tasks = sum(self.m_task["budget"].values())
                prefer_twin = t_idx == 2 and (self.m_task["twins"]["pair"] < max(1, (w_idx + 2) // 2))
                prefer_b0 = (not prefer_twin) and (
                    self.m_task["budget"]["B=0"] < max(1, int(round((total_scheduled_tasks + 1) * 0.14)))
                )
                prefer_b3 = (not prefer_twin and not prefer_b0) and (
                    self.m_task["budget"]["B>=3"] < max(1, (w_idx + 1) // 4)
                )
                prefer_b2 = (not prefer_twin and not prefer_b0 and not prefer_b3) and (
                    self.m_task["budget"]["B=2"] < max(1, int(round((total_scheduled_tasks + 1) * 0.30)))
                )

                slot = self._pick_task_slot(
                    t_idx,
                    allowed_workflows=slot_wfs,
                    resp_dialect=resp_d,
                    err_dialect=err_d,
                    prefer_twin=prefer_twin,
                    prefer_b0=prefer_b0,
                    prefer_b2=prefer_b2,
                    prefer_b3=prefer_b3,
                )
                slots.append(slot)
                if slot.is_twin_pair:
                    self._record_task_counts(
                        archetype=slot.archetype,
                        ops=("C1_conditional_trigger_positive",),
                        resp_dialect=resp_d,
                        err_dialect=err_d,
                        is_twin=True,
                    )
                    self._record_task_counts(
                        archetype=slot.archetype,
                        ops=("C0_negative_control",),
                        resp_dialect=resp_d,
                        err_dialect=err_d,
                        is_twin=True,
                    )
                else:
                    self._record_task_counts(
                        archetype=slot.archetype,
                        ops=slot.ops,
                        resp_dialect=resp_d,
                        err_dialect=err_d,
                    )

            self._record_world_counts(
                source_mode=src_mode,
                domain_hint=domain_hint,
                axes=axes,
                prose_bucket=prose_bucket,
            )
            world_features = {
                "require_prose_embedded": require_prose,
                "require_temporal_columns": require_temporal,
                "require_container_endpoint": require_container,
                "require_search_and_date": True,
            }
            schedules.append(
                WorldScheduleSpec(
                    world_index=w_idx,
                    source_mode=src_mode,
                    domain_hint=domain_hint,
                    blueprint=bp,
                    axes=axes,
                    world_features=world_features,
                    task_slots=tuple(slots),
                    seed=self.seed + w_idx * 97 + 13,
                )
            )
        return schedules


def build_wave1_stress_schedule(seed: int = 2025) -> list[WorldScheduleSpec]:
    """Return 4 targeted synthetic stress-test worlds forcing W5/W6/W7, F2-F4, C2/C3, B=2/3, and untouched dialects."""
    specs = [
        WorldScheduleSpec(
            world_index=0,
            source_mode="synthetic",
            domain_hint=SYNTHETIC_DOMAIN_CATALOG[0]["domain_hint"],
            blueprint=None,
            axes={
                "response_dialect": "paginated_items_has_more",
                "error_dialect": "http_status_dict",
                "api_messiness": "legacy_quirky",
                "page_size": 3,
                "naming_style": "camelCase",
                "id_style": "slug",
            },
            world_features={
                "require_prose_embedded": True,
                "require_temporal_columns": True,
                "require_container_endpoint": False,
                "require_search_and_date": True,
            },
            task_slots=(
                TaskSlotSpec(0, "W7_prose_extraction_action", ("F2_wrong_timeframe_or_relocated",)),
                TaskSlotSpec(1, "W5_temporal_arithmetic", ("F3_temporal_or_stock_violation",)),
                TaskSlotSpec(
                    2,
                    "W1_multi_hop_join_mutate",
                    ("U3_missing_implicit_constraint", "C1_conditional_trigger_positive"),
                ),
                TaskSlotSpec(
                    3,
                    "W2_paginated_scan_batch",
                    ("U1_db_entity_collision", "C1_conditional_trigger_positive"),
                ),
                TaskSlotSpec(4, "W8_readonly_analytical_qa", ()),
            ),
            seed=seed + 13,
        ),
        WorldScheduleSpec(
            world_index=1,
            source_mode="synthetic",
            domain_hint=SYNTHETIC_DOMAIN_CATALOG[1]["domain_hint"],
            blueprint=None,
            axes={
                "response_dialect": "bare_list_dict",
                "error_dialect": "helpful_hint",
                "api_messiness": "clean",
                "page_size": 5,
                "naming_style": "snake_case",
                "id_style": "prefixed",
            },
            world_features={
                "require_prose_embedded": False,
                "require_temporal_columns": True,
                "require_container_endpoint": True,
                "require_search_and_date": True,
            },
            task_slots=(
                TaskSlotSpec(0, "W6_container_lifecycle", ("F4_missing_api_capability_pivot",)),
                TaskSlotSpec(1, "W6_container_lifecycle", ("F5_true_abort",)),
                TaskSlotSpec(
                    2,
                    "W3_set_difference_gap",
                    ("F1_bad_target_api_error", "C1_conditional_trigger_positive"),
                ),
                TaskSlotSpec(
                    3,
                    "W1_multi_hop_join_mutate",
                    is_twin_pair=True,
                    extra_variants=(("CASCADE_user_mistake",),),
                ),
                TaskSlotSpec(4, "W8_readonly_analytical_qa", ("U3_missing_implicit_constraint",)),
            ),
            seed=seed + 110,
        ),
        WorldScheduleSpec(
            world_index=2,
            source_mode="synthetic",
            domain_hint=SYNTHETIC_DOMAIN_CATALOG[2]["domain_hint"],
            blueprint=None,
            axes={
                "response_dialect": "status_data_envelope",
                "error_dialect": "terse_code",
                "api_messiness": "bundled_overlapping",
                "page_size": 8,
                "naming_style": "camelCase",
                "id_style": "numeric",
            },
            world_features={
                "require_prose_embedded": True,
                "require_temporal_columns": False,
                "require_container_endpoint": True,
                "require_search_and_date": True,
            },
            task_slots=(
                TaskSlotSpec(
                    0,
                    "W7_prose_extraction_action",
                    ("F2_wrong_timeframe_or_relocated", "C2_selective_n_candidates"),
                ),
                TaskSlotSpec(
                    1,
                    "W4_cross_app_reconcile",
                    ("U2_cross_app_partial_ref", "C2_selective_n_candidates"),
                ),
                TaskSlotSpec(
                    2,
                    "W6_container_lifecycle",
                    ("C3_cross_app_discrepancy",),
                ),
                TaskSlotSpec(3, "W2_paginated_scan_batch", ("CASCADE_user_mistake",)),
                TaskSlotSpec(4, "W1_multi_hop_join_mutate", ("F5_true_abort",)),
            ),
            seed=seed + 207,
        ),
        WorldScheduleSpec(
            world_index=3,
            source_mode="synthetic",
            domain_hint=SYNTHETIC_DOMAIN_CATALOG[3]["domain_hint"],
            blueprint=None,
            axes={
                "response_dialect": "records_next_page",
                "error_dialect": "empty_result",
                "api_messiness": "unguarded",
                "page_size": 10,
                "naming_style": "snake_case",
                "id_style": "slug",
            },
            world_features={
                "require_prose_embedded": False,
                "require_temporal_columns": True,
                "require_container_endpoint": False,
                "require_search_and_date": True,
            },
            task_slots=(
                TaskSlotSpec(
                    0,
                    "W5_temporal_arithmetic",
                    ("U2_cross_app_partial_ref", "F3_temporal_or_stock_violation"),
                ),
                TaskSlotSpec(
                    1,
                    "W4_cross_app_reconcile",
                    ("U1_db_entity_collision", "C3_cross_app_discrepancy"),
                ),
                TaskSlotSpec(2, "W3_set_difference_gap", ("F2_wrong_timeframe_or_relocated",)),
                TaskSlotSpec(3, "W1_multi_hop_join_mutate", ("C2_selective_n_candidates",)),
                TaskSlotSpec(
                    4,
                    "W2_paginated_scan_batch",
                    ("U1_db_entity_collision", "CASCADE_user_mistake", "C2_selective_n_candidates"),
                ),
            ),
            seed=seed + 304,
        ),
    ]
    return specs


def build_wave4_verify_schedule(seed: int = 5100) -> list[WorldScheduleSpec]:
    """Deterministic 2-world live verification schedule targeting W6, W7, W3, F3, and F4."""
    return [
        WorldScheduleSpec(
            world_index=0,
            source_mode="synthetic",
            domain_hint=SYNTHETIC_DOMAIN_CATALOG[5]["domain_hint"],
            blueprint=None,
            axes={
                "response_dialect": "paginated_items_has_more",
                "error_dialect": "helpful_hint",
                "api_messiness": "clean",
                "page_size": 5,
                "naming_style": "snake_case",
                "id_style": "prefixed",
            },
            world_features={
                "require_prose_embedded": True,
                "require_temporal_columns": True,
                "require_container_endpoint": True,
                "require_search_and_date": True,
            },
            task_slots=(
                TaskSlotSpec(0, "W6_container_lifecycle", ()),
                TaskSlotSpec(1, "W7_prose_extraction_action", ("F3_temporal_or_stock_violation",)),
                TaskSlotSpec(2, "W3_set_difference_gap", ("C1_conditional_trigger_positive",)),
            ),
            seed=seed + 7,
        ),
        WorldScheduleSpec(
            world_index=1,
            source_mode="synthetic",
            domain_hint=SYNTHETIC_DOMAIN_CATALOG[13]["domain_hint"],
            blueprint=None,
            axes={
                "response_dialect": "status_data_envelope",
                "error_dialect": "terse_code",
                "api_messiness": "bundled_overlapping",
                "page_size": 8,
                "naming_style": "camelCase",
                "id_style": "slug",
            },
            world_features={
                "require_prose_embedded": True,
                "require_temporal_columns": True,
                "require_container_endpoint": True,
                "require_search_and_date": True,
            },
            task_slots=(
                TaskSlotSpec(0, "W6_container_lifecycle", ("F4_missing_api_capability_pivot",)),
                TaskSlotSpec(1, "W7_prose_extraction_action", ("U1_db_entity_collision",)),
                TaskSlotSpec(2, "W3_set_difference_gap", ("F4_missing_api_capability_pivot",)),
            ),
            seed=seed + 113,
        ),
    ]


def compute_pairwise_coverage_report(
    records: Sequence[Any],
    *,
    default_source_mode: str = "synthetic",
) -> dict[str, Any]:
    """Compute realized ``t=2`` pairwise coverage across world dialects and workflow/operator axes."""
    items = [
        r
        for r in (_normalize_task_record(x, default_source_mode=default_source_mode) for x in records)
        if r["surviving"]
    ]
    world_items: dict[str, dict[str, Any]] = {}
    for item in items:
        if item["world_id"]:
            world_items.setdefault(item["world_id"], item)

    resp_err = {(w["response_dialect"], w["error_dialect"]) for w in world_items.values()}
    resp_mess = {(w["response_dialect"], w["api_messiness"]) for w in world_items.values()}
    resp_page = {(w["response_dialect"], w["page_size"]) for w in world_items.values()}
    name_id = {(w["naming_style"], w["id_style"]) for w in world_items.values()}
    wf_op = {(it["workflow_short"], op) for it in items for op in it["ops"]}
    wf_budget = {(it["workflow_short"], _budget_bucket(len(it["ops"]))) for it in items}
    return {
        "worlds_evaluated": len(world_items),
        "tasks_evaluated": len(items),
        "resp_x_err_covered": len(resp_err),
        "resp_x_err_total": len(ALL_RESPONSE_DIALECTS) * len(ALL_ERROR_DIALECTS),
        "resp_x_mess_covered": len(resp_mess),
        "resp_x_mess_total": len(ALL_RESPONSE_DIALECTS) * len(ALL_API_MESSINESS),
        "resp_x_page_covered": len(resp_page),
        "resp_x_page_total": len(ALL_RESPONSE_DIALECTS) * len(ALL_PAGE_SIZES),
        "naming_x_id_covered": len(name_id),
        "naming_x_id_total": 6,
        "workflow_x_operator_pairs": len(wf_op),
        "workflow_x_budget_pairs": len(wf_budget),
    }


def _word_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def verify_compiled_zero_appworld_overlap(
    tasks: Sequence[CompiledTaskSpec],
    appworld_instructions: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify zero AppWorld app names, user-facing mentions, and 8-gram overlap on compiled v2 tasks."""
    app_hits: list[str] = []
    mention_hits: list[str] = []
    syn_ngrams: set[tuple[str, ...]] = set()
    for t in tasks:
        for app in t.world_ir.apps:
            if hit := _matches_banlist(app.name, frozenset()):
                app_hits.append(f"{t.task_id}:{app.name}->{hit}")
        text_blobs = [t.prompt, *(k.question for k in t.k_allowed), *(k.answer for k in t.k_allowed)]
        for blob in text_blobs:
            low = blob.lower()
            for banned in sorted(APPWORLD_BANLIST):
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(banned)}(?![A-Za-z0-9_])", low):
                    mention_hits.append(f"{t.task_id}:{banned}")
        syn_ngrams.update(_word_ngrams(t.prompt, n=8))
        syn_ngrams.update(_word_ngrams(t.coarse_prompt.goal_action, n=8))

    aw_ngrams: set[tuple[str, ...]] = set()
    for instr in appworld_instructions:
        aw_ngrams.update(_word_ngrams(instr, n=8))

    overlap = sorted(" ".join(g) for g in (syn_ngrams & aw_ngrams))
    return {
        "app_overlap": sorted(set(app_hits)),
        "forbidden_mentions": sorted(set(mention_hits)),
        "ngram8_overlap_count": len(overlap),
        "ngram8_overlap_sample": overlap[:10],
        "clean": not app_hits and not mention_hits and len(overlap) == 0,
    }
