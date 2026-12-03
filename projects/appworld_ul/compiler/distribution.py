"""Realized dataset distribution telemetry across compiler modes, workflows, perturbations, and dialects."""

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST, _matches_banlist
from projects.appworld_ul.compiler.schema import (
    ALL_API_MESSINESS,
    ALL_COMPLEXITY_TIERS,
    ALL_ERROR_DIALECTS,
    ALL_PAGE_SIZES,
    ALL_RESPONSE_DIALECTS,
    ALL_WORKFLOW_ARCHETYPES,
    CompiledTaskSpec,
    ComplexityTier,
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
    task_plan = task_dict.get("task_plan_ir") or {}
    coarse_prompt = task_dict.get("coarse_prompt") or {}
    complexity_tier = str(task_plan.get("complexity_tier") or "single_write")
    voice_style = str(coarse_prompt.get("style_persona") or "unknown")

    return {
        "task_id": str(task_dict.get("task_id") or ""),
        "world_id": str(task_dict.get("world_id") or world_ir.get("world_id") or ""),
        "scenario_id": str(task_dict.get("scenario_id") or ""),
        "source_mode": source_mode,
        "domain_archetype": str(world_ir.get("domain") or "unknown"),
        "archetype": archetype,
        "workflow_short": workflow_short,
        "complexity_tier": complexity_tier,
        "voice_style": voice_style,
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
    by_complexity_tier: dict[str, dict[str, int]] = {}
    by_voice_style: dict[str, dict[str, int]] = {}

    def _record_dims(item: dict[str, Any], *, generated: bool, surviving: bool) -> None:
        _bump(by_source_mode, item["source_mode"], generated=generated, surviving=surviving)
        _bump(by_domain_archetype, item["domain_archetype"], generated=generated, surviving=surviving)
        _bump(by_workflow, item["workflow_short"], generated=generated, surviving=surviving)
        _bump(by_complexity_tier, item["complexity_tier"], generated=generated, surviving=surviving)
        _bump(by_voice_style, item["voice_style"], generated=generated, surviving=surviving)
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
        "complexity_tier": dict(sorted(by_complexity_tier.items())),
        "voice_style": dict(sorted(by_voice_style.items())),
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

TRAIN_SYNTHETIC_DOMAINS: tuple[dict[str, Any], ...] = (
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
    {
        "domain_id": "personal_budget_savings_goals",
        "domain_hint": "personal_monthly_budget_and_savings_goals (spending envelopes, savings targets, bill reminders)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "household_subscription_renewals",
        "domain_hint": "household_streaming_and_app_subscriptions (recurring plans, renewal dates, family seats)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "family_chore_allowance_tracker",
        "domain_hint": "family_chore_schedule_and_allowance_tracker (weekly chores, kid allowances, reward points)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "roadtrip_route_stop_planner",
        "domain_hint": "weekend_roadtrip_route_and_fuel_stops (scenic stops, charging stations, motel holds)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "international_visa_packing_prep",
        "domain_hint": "international_trip_visa_and_packing_checklists (embassy appointments, luggage items, travel docs)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "neighborhood_book_club_rotations",
        "domain_hint": "neighborhood_book_club_reading_rotations (monthly picks, host homes, discussion prompts)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "tabletop_boardgame_night_library",
        "domain_hint": "tabletop_boardgame_collection_and_game_nights (game boxes, RSVP tables, session scores)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "marathon_running_club_workouts",
        "domain_hint": "local_running_club_training_workouts (pace groups, long runs, shoe mileage logs)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "daily_habit_streak_journal",
        "domain_hint": "personal_habit_streaks_and_daily_checkins (habit goals, streak logs, weekly reflections)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "home_appliance_warranty_vault",
        "domain_hint": "home_appliance_serials_and_warranty_claims (kitchen appliances, receipt dates, service tickets)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "household_online_return_parcels",
        "domain_hint": "household_retail_orders_and_return_labels (home deliveries, return windows, store credits)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "personal_recipe_box_meal_prep",
        "domain_hint": "personal_recipe_box_and_weekly_meal_prep (saved recipes, spice inventory, prep timers)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "vinyl_record_shelf_wishlist",
        "domain_hint": "personal_vinyl_and_film_collection_shelf (pressing editions, turntable logs, shelf wishlist)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "flashcard_study_deck_scheduler",
        "domain_hint": "spaced_repetition_study_decks_and_exam_prep (flashcard decks, review intervals, quiz scores)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "school_run_carpool_roster",
        "domain_hint": "neighborhood_school_carpool_driver_roster (pickup windows, booster seats, parent swaps)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "youth_soccer_league_fixtures",
        "domain_hint": "youth_soccer_team_snack_and_match_roster (match fields, jersey sizes, snack duty)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "backyard_compost_seedling_log",
        "domain_hint": "backyard_seedling_trays_and_compost_bins (seed packets, frost dates, watering logs)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "indoor_houseplant_watering_care",
        "domain_hint": "indoor_houseplant_care_and_repotting_log (pot sizes, misting schedules, fertilizer guides)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "sitter_caregiver_shift_calendar",
        "domain_hint": "family_babysitter_and_caregiver_shifts (sitter availability, bedtime checklists, payout tabs)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "commuter_bicycle_tuneup_log",
        "domain_hint": "commuter_bicycle_parts_and_tuneup_log (chain wear, tire pressure, shop work orders)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "freelance_client_retainer_hours",
        "domain_hint": "freelance_design_retainers_and_milestones (client retainers, logged hours, deliverable drafts)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "personal_tax_deduction_receipts",
        "domain_hint": "personal_tax_category_and_donation_receipts (charity receipts, mileage logs, filing checklists)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "home_woodworking_project_bench",
        "domain_hint": "garage_woodworking_lumber_and_cut_lists (lumber stock, joinery plans, finish coats)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "block_party_potluck_dishes",
        "domain_hint": "neighborhood_potluck_dish_and_supply_signups (dish signups, allergy tags, folding tables)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "cold_chain_warehouse_lots",
        "domain_hint": "cold_chain_warehouse_and_pallet_lots (refrigerated bays, lot expirations, dock transfers)",
        "category": "ops_logistics",
    },
    {
        "domain_id": "saas_vendor_procurement_renewals",
        "domain_hint": "enterprise_software_vendor_procurement (license tiers, security reviews, renewal contracts)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "corporate_it_laptop_provisioning",
        "domain_hint": "corporate_hardware_asset_provisioning (employee laptops, MDM enrollment, return kits)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "clinical_trial_biobank_samples",
        "domain_hint": "clinical_trial_specimen_and_freezer_rack_ops (cryo vials, site transfers, chain custody)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "commercial_office_lease_abstracts",
        "domain_hint": "commercial_real_estate_lease_administration (tenant suites, CAM reconciliations, renewal notices)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "factory_qa_capa_deviations",
        "domain_hint": "manufacturing_quality_deviation_and_capa_ops (lot holds, root cause actions, signoff audits)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "customs_brokerage_import_entries",
        "domain_hint": "customs_brokerage_tariff_and_entry_filings (HS codes, port releases, duty invoices)",
        "category": "ops_logistics",
    },
    {
        "domain_id": "solar_microgrid_battery_dispatch",
        "domain_hint": "solar_microgrid_inverter_and_storage_dispatch (feeder zones, battery reserves, curtailment orders)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "university_chemistry_lab_bookings",
        "domain_hint": "university_research_instrument_time_bookings (spectrometer slots, safety trainings, recharge grants)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "legal_docket_court_deadlines",
        "domain_hint": "law_firm_litigation_docket_and_filing_dates (case dockets, filing deadlines, paralegal assignments)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "cloud_oncall_incident_rotations",
        "domain_hint": "engineering_oncall_shift_and_incident_handoffs (pager rotations, postmortems, escalation policies)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "retail_store_planogram_rollouts",
        "domain_hint": "retail_branch_planogram_and_promo_displays (endcap kits, store compliance, signage batches)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "boutique_hotel_housekeeping_turns",
        "domain_hint": "hotel_room_turnover_and_linen_inventory (room inspections, minibar restocks, VIP arrivals)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "conference_banquet_catering_prep",
        "domain_hint": "event_banquet_catering_menus_and_prep_sheets (dietary counts, chafing gear, banquet captains)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "municipal_water_meter_inspections",
        "domain_hint": "municipal_water_utility_meter_work_orders (curb stops, backflow tests, leak alerts)",
        "category": "ops_logistics",
    },
    {
        "domain_id": "nonprofit_grant_disbursements",
        "domain_hint": "nonprofit_foundation_grant_tranches_and_reports (grantee milestones, site visits, tranche releases)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "commercial_print_shop_press_runs",
        "domain_hint": "commercial_print_shop_press_and_paper_stock (press queues, ink plates, bindery jobs)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "temp_staffing_shift_placements",
        "domain_hint": "healthcare_and_warehouse_shift_placements (credential checks, open shifts, timesheet approvals)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "commercial_hvac_rooftop_pm",
        "domain_hint": "commercial_hvac_preventive_maintenance_routes (chiller units, filter belts, technician dispatches)",
        "category": "ops_logistics",
    },
    {
        "domain_id": "compounding_pharmacy_batch_logs",
        "domain_hint": "compounding_pharmacy_formula_and_lot_release (active ingredients, potency assays, beyond-use dates)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "film_set_daily_call_sheets",
        "domain_hint": "film_production_call_sheets_and_prop_rentals (scene call times, camera packages, location permits)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "maritime_container_berth_schedule",
        "domain_hint": "maritime_port_berth_and_crane_allocations (vessel berths, gantry crews, customs holds)",
        "category": "ops_logistics",
    },
    {
        "domain_id": "airport_ramp_ground_turnaround",
        "domain_hint": "airport_ground_crew_baggage_and_fuel_turns (gate assignments, tug carts, catering trucks)",
        "category": "ops_logistics",
    },
    {
        "domain_id": "corporate_expense_audit_vouchers",
        "domain_hint": "corporate_travel_expense_voucher_audits (receipt policies, per-diem caps, manager approvals)",
        "category": "ops_enterprise",
    },
)

HELDOUT_EVAL_SYNTHETIC_DOMAINS: tuple[dict[str, Any], ...] = (
    {
        "domain_id": "aquarium_reef_tank_chemistry",
        "domain_hint": "saltwater_reef_aquarium_dosing_and_water_tests (alkalinity logs, coral frags, RO filter changes)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "amateur_astronomy_observing_log",
        "domain_hint": "backyard_telescope_deep_sky_observing_log (eyepiece targets, seeing ratings, mount calibration)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "sourdough_bakery_starter_schedule",
        "domain_hint": "home_sourdough_starter_and_bake_schedule (levain feedings, bulk hydration, dutch oven bakes)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "beekeeping_apiary_hive_checks",
        "domain_hint": "backyard_beekeeping_apiary_hive_inspections (brood frames, mite counts, honey supers)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "ceramic_pottery_kiln_firings",
        "domain_hint": "community_ceramics_kiln_bisque_and_glaze_firings (cone targets, shelf space, glaze recipes)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "neighborhood_chess_ladder_matches",
        "domain_hint": "neighborhood_chess_ladder_pairings_and_ratings (round pairings, time controls, ladder challenges)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "language_tutor_vocabulary_sessions",
        "domain_hint": "private_language_tutor_lesson_and_vocab_logs (grammar drills, audio clips, homework prompts)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "family_genealogy_census_archive",
        "domain_hint": "family_genealogy_census_records_and_tree_links (vital records, ancestor branches, archive citations)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "home_espresso_roast_dialin",
        "domain_hint": "home_espresso_bean_roasts_and_shot_dialins (grind settings, extraction yields, tasting profiles)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "community_choir_sheet_scores",
        "domain_hint": "community_choir_rehearsal_and_sheet_music_folders (vocal parts, concert cues, attendance logs)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "backcountry_ski_avalanche_gear",
        "domain_hint": "backcountry_ski_beacon_and_avalanche_pack_checks (probe checks, skin glue, trailhead permits)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "vintage_watch_movement_service",
        "domain_hint": "vintage_mechanical_watch_collector_service_vault (caliber specs, amplitude tests, strap inventory)",
        "category": "consumer_everyday",
    },
    {
        "domain_id": "vineyard_harvest_fermentation_cellar",
        "domain_hint": "winery_vineyard_brix_and_barrel_cellar_ops (crush lots, oak barrels, lab sulfur checks)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "geothermal_wellhead_telemetry_ops",
        "domain_hint": "geothermal_steam_wellhead_valve_and_brine_ops (well pressures, turbine bypasses, scale treatments)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "railway_rolling_stock_depot",
        "domain_hint": "freight_railway_locomotive_and_bogie_depot (wheel inspections, consist plans, track sidings)",
        "category": "ops_logistics",
    },
    {
        "domain_id": "museum_conservation_artifact_loans",
        "domain_hint": "museum_artifact_conservation_and_crate_loans (humidity loggers, courier escorts, condition reports)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "botanical_conservatory_greenhouses",
        "domain_hint": "botanical_conservatory_biome_mist_and_pest_ops (canopy vents, beneficial mites, orchid collections)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "undersea_cable_survey_vessels",
        "domain_hint": "subsea_telecom_cable_rov_survey_vessel_ops (sonar transects, splice buoys, deck winch checks)",
        "category": "ops_logistics",
    },
    {
        "domain_id": "broadcast_radio_tower_compliance",
        "domain_hint": "broadcast_fm_transmitter_tower_compliance_logs (beacon strobes, ERP power readings, transmitter logs)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "timber_forestry_reforestation_blocks",
        "domain_hint": "sustainable_timber_stand_and_sapling_blocks (harvest units, soil plots, replanting crews)",
        "category": "ops_logistics",
    },
    {
        "domain_id": "precision_optics_cleanroom_coating",
        "domain_hint": "precision_optics_vacuum_coating_and_metrology (lens batches, interferometry passes, cleanroom hoods)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "municipal_snowplow_brine_routes",
        "domain_hint": "winter_road_snowplow_and_salt_brine_corridors (plow blades, brine tanks, storm priorities)",
        "category": "ops_logistics",
    },
    {
        "domain_id": "wildlife_sanctuary_rehab_enclosures",
        "domain_hint": "wildlife_rehabilitation_enclosure_and_feeding_ops (diet weights, vet releases, aviary repairs)",
        "category": "ops_enterprise",
    },
    {
        "domain_id": "earthquake_seismograph_station_net",
        "domain_hint": "seismic_monitoring_station_solar_and_telemetry_ops (geophone nodes, battery swaps, packet gaps)",
        "category": "ops_enterprise",
    },
)

SYNTHETIC_DOMAIN_CATALOG: tuple[dict[str, Any], ...] = (
    *TRAIN_SYNTHETIC_DOMAINS,
    *HELDOUT_EVAL_SYNTHETIC_DOMAINS,
)


def get_synthetic_domains(split: Literal["train", "heldout", "all"] = "train") -> tuple[dict[str, Any], ...]:
    """Return the locked synthetic domain slice for ``train``, ``heldout``, or ``all``."""
    if split == "train":
        return TRAIN_SYNTHETIC_DOMAINS
    if split == "heldout":
        return HELDOUT_EVAL_SYNTHETIC_DOMAINS
    if split == "all":
        return SYNTHETIC_DOMAIN_CATALOG
    raise ValueError(f"Unsupported domain_split {split!r}; expected 'train', 'heldout', or 'all'.")


@dataclass(frozen=True)
class TaskSlotSpec:
    """Single scheduled task slot inside a world (either an op sequence or a counterfactual twin pair)."""

    slot_index: int
    archetype: WorkflowArchetype
    ops: tuple[PerturbationOp, ...] = ()
    is_twin_pair: bool = False
    complexity_tier: ComplexityTier = "single_write"
    extra_variants: tuple[tuple[PerturbationOp, ...], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "archetype": self.archetype,
            "ops": list(self.ops),
            "is_twin_pair": self.is_twin_pair,
            "complexity_tier": self.complexity_tier,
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


_COMPLEXITY_TARGET_RATIOS: dict[ComplexityTier, float] = {
    "single_write": 0.55,
    "multi_app_write": 0.25,
    "batch_multi_row": 0.20,
}

_BATCH_INCOMPATIBLE_OPS: frozenset[PerturbationOp] = frozenset(
    {
        "U1_db_entity_collision",
        "U2_cross_app_partial_ref",
        "F1_bad_target_api_error",
        "C2_selective_n_candidates",
        "CASCADE_user_mistake",
        "F5_true_abort",
    }
)


class Phase2DistributionScheduler:
    """Deterministic ``t=2`` pairwise-deficit & quota-balanced scheduler for Phase 2 generation."""

    def __init__(
        self,
        *,
        seed: int = 2025,
        synthetic_ratio: float = 0.80,
        blueprints: Sequence[dict[str, Any]] = (),
        synthetic_domains: Sequence[dict[str, Any]] | None = None,
        domain_split: Literal["train", "heldout", "all"] = "train",
        prose_embedded_ratio: float = 0.30,
    ) -> None:
        self.seed = int(seed)
        self.synthetic_ratio = float(synthetic_ratio)
        self.domain_split = domain_split
        self.prose_embedded_ratio = float(prose_embedded_ratio)
        self.blueprints = [dict(b) for b in blueprints]
        domains_seq = get_synthetic_domains(domain_split) if synthetic_domains is None else synthetic_domains
        self.synthetic_domains = [dict(d) for d in domains_seq]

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
            "complexity_tier": {t: 0 for t in ALL_COMPLEXITY_TIERS},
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
                complexity_tier=item["complexity_tier"],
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
        complexity_tier: str = "single_write",
    ) -> None:
        bkt = _budget_bucket(len(ops))
        if archetype in self.m_task["workflow"]:
            self.m_task["workflow"][archetype] += 1
        if archetype != "W8_readonly_analytical_qa":
            tier_key = complexity_tier if complexity_tier in self.m_task["complexity_tier"] else "single_write"
            self.m_task["complexity_tier"][tier_key] += 1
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
                hashlib.sha256(f"{self.seed}:{d['domain_id']}".encode()).hexdigest(),
                str(d["domain_id"]),
            ),
        )
        return str(best_synth["domain_hint"]), None

    def _pick_complexity_tier(
        self,
        wf: WorkflowArchetype,
        ops: Sequence[PerturbationOp],
        *,
        is_twin_pair: bool,
    ) -> ComplexityTier:
        if wf == "W8_readonly_analytical_qa":
            return "single_write"
        op_set = {"C1_conditional_trigger_positive", "C0_negative_control"} if is_twin_pair else set(ops)
        if "U1_db_entity_collision" in op_set or "F5_true_abort" in op_set:
            return "single_write"
        eligible: list[ComplexityTier] = ["single_write", "multi_app_write"]
        if wf != "W6_container_lifecycle" and not (op_set & _BATCH_INCOMPATIBLE_OPS):
            eligible.append("batch_multi_row")
        total_mut = sum(self.m_task["complexity_tier"].values()) + (2 if is_twin_pair else 1)
        return max(
            eligible,
            key=lambda tier: (
                _COMPLEXITY_TARGET_RATIOS[tier] * total_mut - self.m_task["complexity_tier"][tier],
                -ALL_COMPLEXITY_TIERS.index(tier),
            ),
        )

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
            twin_tier = self._pick_complexity_tier(wf, (), is_twin_pair=True)
            return TaskSlotSpec(slot_index=slot_idx, archetype=wf, is_twin_pair=True, complexity_tier=twin_tier)

        if wf == "W8_readonly_analytical_qa":
            cand_schedules = _READONLY_COMPATIBLE_SCHEDULES
        elif wf == "W6_container_lifecycle":
            cand_schedules = (
                (),
                ("F4_missing_api_capability_pivot",),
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
        tier = self._pick_complexity_tier(wf, best_ops, is_twin_pair=False)
        return TaskSlotSpec(slot_index=slot_idx, archetype=wf, ops=best_ops, is_twin_pair=False, complexity_tier=tier)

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
                        complexity_tier=slot.complexity_tier,
                    )
                    self._record_task_counts(
                        archetype=slot.archetype,
                        ops=("C0_negative_control",),
                        resp_dialect=resp_d,
                        err_dialect=err_d,
                        is_twin=True,
                        complexity_tier=slot.complexity_tier,
                    )
                else:
                    self._record_task_counts(
                        archetype=slot.archetype,
                        ops=slot.ops,
                        resp_dialect=resp_d,
                        err_dialect=err_d,
                        complexity_tier=slot.complexity_tier,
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
