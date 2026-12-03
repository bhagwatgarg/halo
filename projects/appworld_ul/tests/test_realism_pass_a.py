"""Unit and regression tests for Realism & Anti-Shortcut Overhaul (Pass A)."""

from __future__ import annotations

import json
from typing import Any

from projects.appworld_ul.compiler.axes import (
    get_region_specs,
    load_datagen_axes,
    sample_app_dialect_overrides,
    sample_occupation_and_city,
    sample_region,
    sample_setting_kind,
    sample_writing_profile,
)
from projects.appworld_ul.compiler.consistency import validate_world_ir
from projects.appworld_ul.compiler.distribution import (
    VALID_B2_COMPOSITIONS,
    VALID_B3_COMPOSITIONS,
    Phase2DistributionScheduler,
    sample_compatible_op_compositions,
)
from projects.appworld_ul.compiler.emitter import CompiledWorld
from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.llm_codegen import generate_world_ir, generate_world_persona
from projects.appworld_ul.compiler.perturbations import apply_perturbations, check_perturbation_compatibility
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import OfflineTemplateLLM, hydrate_db_prose_6b, write_prompt_6a
from projects.appworld_ul.compiler.row_expander import BG_PROSE_MARKER, expand_world_rows
from projects.appworld_ul.compiler.schema import (
    ColumnIR,
    PlanStepIR,
    TaskPlanIR,
    WorldIR,
    WorldPersonaCard,
)
from projects.appworld_ul.compiler.workflows import compile_task_plan
from projects.appworld_ul.scripts.eval_dataset_diversity import evaluate_dataset_diversity, format_markdown_report
from projects.appworld_ul.tests.fixtures.reference_worlds import (
    build_clinic_ops_world,
    build_deskops_studio_world,
    build_logistics_dispatch_world,
)


def test_datagen_axes_yaml_regions_jobs_b_persona_and_dynamic_b_sampling() -> None:
    cfg = load_datagen_axes()
    regions = get_region_specs(cfg)
    assert len(regions) >= 18
    assert len({r.timezone for r in regions.values()}) >= 18
    assert len({r.currency for r in regions.values()}) >= 12
    for reg in regions.values():
        assert reg.faker_locale and reg.unit_system and reg.date_style

    # Faker job & region diversity across seeds
    sampled_regions = {sample_region(s).code for s in range(1, 200)}
    assert len(sampled_regions) >= 15

    occupations = set()
    cities = set()
    settings: list[str] = []
    for s in range(1, 120):
        reg = sample_region(s)
        occ, city = sample_occupation_and_city(s, reg)
        assert occ and city
        occupations.add(occ)
        cities.add(city)
        settings.append(sample_setting_kind(s))
    assert len(occupations) >= 50
    assert len(cities) >= 40
    assert "personal" in settings and "work" in settings

    # B_persona soft-coupling: B_task=0 avoids high-friction writing noise ~85% of the time
    clean_profiles = [sample_writing_profile(s, b_task=0) for s in range(1, 401)]
    zero_frac = sum(1 for p in clean_profiles if p["B_persona"] == 0) / len(clean_profiles)
    assert 0.75 <= zero_frac <= 0.95
    for p in clean_profiles:
        if p["B_persona"] == 0:
            assert p["writing_polish"] not in ("lowercase_chat_shorthand", "rushed_mobile_minor_typos")
            assert p["attitude"] not in ("rushed_impatient", "mildly_frustrated")

    # generate_world_persona integrates region, Faker job/city, writing profile, and WorldPersonaCard
    persona = generate_world_persona(17, "urban_transit")
    card = WorldPersonaCard.model_validate(persona["persona_card"])
    assert card.region in regions
    assert card.occupation == persona["owner_profile"]["role"]
    assert persona["owner_profile"]["timezone"] == regions[card.region].timezone

    # Dynamic B=2 / B=3 sampling expands beyond the 12/3 legacy hardcoded tuples
    dyn_b2 = sample_compatible_op_compositions(2)
    dyn_b3 = sample_compatible_op_compositions(3)
    assert len(dyn_b2) > len(VALID_B2_COMPOSITIONS)
    assert len(dyn_b3) > len(VALID_B3_COMPOSITIONS)
    for combo in (*dyn_b2, *dyn_b3):
        assert check_perturbation_compatibility(combo, None) == []

    # Scheduler uses dynamic compositions cleanly
    sched = Phase2DistributionScheduler(seed=42)
    batch = sched.schedule_batch(num_worlds=12, tasks_per_world=5)
    b2_ops = {slot.ops for w in batch for slot in w.task_slots if len(slot.ops) == 2}
    assert len(b2_ops) >= 4


def test_per_app_vendor_dialects_e2e_validate_compile_proof_gate_and_linter() -> None:
    base_world = build_deskops_studio_world()
    assert isinstance(base_world.persona_card, WorldPersonaCard)

    # Backward compatibility: explicit persona_card=None coerces cleanly
    raw_null = base_world.model_dump()
    raw_null["persona_card"] = None
    assert WorldIR.model_validate(raw_null).persona_card == WorldPersonaCard()

    # Configure distinct per-app vendor dialects on the 3 apps inside one WorldIR
    apps_mod = []
    overrides = [
        {
            "response_dialect": "bare_list_dict",
            "error_dialect": "helpful_hint",
            "api_messiness": "clean",
            "page_size": 3,
        },
        {
            "response_dialect": "status_data_envelope",
            "error_dialect": "http_status_dict",
            "api_messiness": "legacy_quirky",
            "page_size": 5,
        },
        {
            "response_dialect": "records_next_page",
            "error_dialect": "terse_code",
            "api_messiness": "clean",
            "page_size": 8,
        },
    ]
    for idx, app in enumerate(base_world.apps):
        apps_mod.append(app.model_copy(update=overrides[idx % len(overrides)]))

    mixed_world = base_world.model_copy(update={"apps": apps_mod})
    mixed_world = expand_world_rows(mixed_world, target_rows_range=(10, 12), seed=19, validate=True)
    pre_6b = mixed_world.model_copy(deep=True)
    mixed_world = hydrate_db_prose_6b(mixed_world, OfflineTemplateLLM())

    rep = validate_world_ir(mixed_world, enforce_app_count=True, run_runtime_smoke=True)
    assert rep.ok, rep.issues

    # Verify runtime actually emits distinct response/error/page_size shapes per app
    cw = CompiledWorld(mixed_world)
    try:
        app0, app1, app2 = mixed_world.apps[:3]
        tok0 = cw.apps[app0.name].call(
            "login", username=mixed_world.owner_profile.email, password=cw.apps[app0.name].credentials["password"]
        )["access_token"]
        tok1 = cw.apps[app1.name].call(
            "login", username=mixed_world.owner_profile.email, password=cw.apps[app1.name].credentials["password"]
        )["data"]["access_token"]
        tok2 = cw.apps[app2.name].call(
            "login", username=mixed_world.owner_profile.email, password=cw.apps[app2.name].credentials["password"]
        )["access_token"]

        ep0 = next(e.name for e in app0.endpoints if e.kind == "list_paginated")
        ep1 = next(e.name for e in app1.endpoints if e.kind == "list_paginated")
        ep2 = next(e.name for e in app2.endpoints if e.kind == "list_paginated")

        r0 = cw.apps[app0.name].call(ep0, access_token=tok0)
        r1 = cw.apps[app1.name].call(ep1, access_token=tok1)
        r2 = cw.apps[app2.name].call(ep2, access_token=tok2)

        assert isinstance(r0, list) and len(r0) == 3
        assert isinstance(r1, dict) and r1.get("status") == "ok" and len(r1["data"]) == 5
        assert isinstance(r2, dict) and "records" in r2 and "next_page" in r2 and len(r2["records"]) == 8

        # App 1 uses http_status_dict error dialect (returns dict instead of raising)
        get1 = next(e for e in app1.endpoints if e.kind == "get_by_id")
        pk1 = next(t.primary_key for t in app1.tables if t.name == get1.table)
        err1 = cw.apps[app1.name].call(get1.name, access_token=tok1, **{pk1: "NONEXISTENT-9999"})
        assert isinstance(err1, dict) and err1.get("status_code") == 404
    finally:
        cw.close()

    # Compile a cross-app TaskPlanIR -> ProofGate -> 6A -> LeakLinter
    proc_app = next(a for a in mixed_world.apps if a.name == "desk_procure")
    po_list_ep = next(
        e.name for e in proc_app.endpoints if e.kind == "list_paginated" and e.table == "purchase_orders"
    )
    po_tr_ep = next(
        e.name
        for e in proc_app.endpoints
        if e.kind == "state_transition" and e.table == "purchase_orders" and e.action_name in (None, "cancel")
    )
    po_tr_ir = next(e for e in proc_app.endpoints if e.name == po_tr_ep)
    static_tr = {} if po_tr_ir.action_name == "cancel" else {"action_name": "cancel"}
    plan = TaskPlanIR(
        plan_id="mixed_vendor_plan",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("desk_cal", "desk_procure"),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel purchase order PO-401 in desk procure.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="desk_procure", endpoint=po_list_ep, params={"out_var": "pos"}
            ),
            PlanStepIR(
                step_id="s3", op="filter", params={"in_var": "pos", "out_var": "picked", "where": {"po_id": "PO-401"}}
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="desk_procure",
                endpoint=po_tr_ep,
                params={
                    "in_var": "picked",
                    "row_arg_map": {"po_id": "po_id"},
                    "static_args": static_tr,
                    "out_var": "res",
                },
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    base_task = compile_task_plan(mixed_world, plan)
    cand = apply_perturbations(base_task, ("U1_db_entity_collision",), seed=11)
    gate = run_proof_gate(cand)
    assert gate.passed, gate.failures
    prompt = write_prompt_6a(cand.coarse_prompt, OfflineTemplateLLM())
    final = cand.model_copy(update={"prompt": prompt})
    lint = lint_compiled_task(final, pre_6b_world_ir=pre_6b, post_6b_world_ir=mixed_world, rerun_oracle=True)
    assert lint.ok, lint.issues

    # Also verify generate_world_ir populates persona_card + per-app overrides cleanly
    class _StubCall1LLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            del system, json_mode
            req = json.loads(user)
            d = build_deskops_studio_world().model_dump()
            d["world_now"] = req["world_persona"]["world_now"]
            d["owner_profile"] = req["world_persona"]["owner_profile"]
            for app in d["apps"]:
                for tbl in app["tables"]:
                    if tbl.get("owner_column"):
                        for r in tbl["seed_rows"]:
                            r[tbl["owner_column"]] = req["world_persona"]["owner_profile"]["email"]
                    for r in tbl["seed_rows"]:
                        for c in tbl["columns"]:
                            if c["col_type"] == "datetime":
                                r[c["name"]] = req["world_persona"]["world_now"]
            d["persona_card"] = {
                **req["world_persona"]["persona_card"],
                "backstory": "Maya runs daily studio procurement and calendar reviews across three internal tools.",
            }
            return json.dumps(d)

    gen_w = generate_world_ir(_StubCall1LLM(), domain_hint="design_studio", seed=9, run_runtime_smoke=True)
    assert gen_w.persona_card.backstory.startswith("Maya runs")
    assert gen_w.persona_card.region in get_region_specs()
    # At least one seed produces non-empty per-app overrides
    any_ov = any(
        sample_app_dialect_overrides(s, app_index=1, world_axes={"response_dialect": "bare_list_dict"})
        for s in range(20)
    )
    assert any_ov


def test_batched_6b_no_operational_log_nullable_optional_and_shuffled_pagination() -> None:
    # Add a nullable optional text column on one table to verify realistic occasional None values
    raw_log = build_logistics_dispatch_world()
    mod_apps = []
    for app in raw_log.apps:
        mod_tbls = []
        for tbl in app.tables:
            if tbl.name == "shipments":
                cols = [*tbl.columns, ColumnIR(name="dock_remark", col_type="str", nullable=True, default=None)]
                rows = [{**r, "dock_remark": "Gate B check"} for r in tbl.seed_rows]
                mod_tbls.append(tbl.model_copy(update={"columns": cols, "seed_rows": rows}))
            else:
                mod_tbls.append(tbl)
        mod_apps.append(app.model_copy(update={"tables": mod_tbls}))
    world_in = raw_log.model_copy(update={"apps": mod_apps})

    expanded = expand_world_rows(world_in, target_rows_range=(18, 22), seed=23, validate=True)

    # Check nullable optional text column occasionally produces None on background rows
    ship_tbl = next(t for a in expanded.apps for t in a.tables if t.name == "shipments")
    assert any(r.get("dock_remark") is None for r in ship_tbl.seed_rows)

    # Check background prose marker emitted (and zero "Operational log entry")
    tables_with_markers = 0
    for app in expanded.apps:
        for tbl in app.tables:
            has_mk = False
            for row in tbl.seed_rows:
                for val in row.values():
                    assert "Operational log entry" not in str(val)
                    if BG_PROSE_MARKER in str(val) or "<FILL_PROSE>" in str(val):
                        has_mk = True
            if has_mk:
                tables_with_markers += 1
    assert tables_with_markers >= 1

    # Hydrate via batched Call 6B: exactly 1 LLM call per prose table
    llm_6b = OfflineTemplateLLM()
    post_6b = hydrate_db_prose_6b(expanded, llm_6b)
    assert len(llm_6b.calls) == tables_with_markers
    for call in llm_6b.calls:
        payload = json.loads(call["user"])
        assert payload["stage"] == "6B_DB_HYDRATION"
        assert isinstance(payload.get("rows"), list) and len(payload["rows"]) >= 1

    # Verify zero markers and zero "Operational log entry" remain, and prose_embedded_fields preserved
    for app in post_6b.apps:
        for tbl in app.tables:
            t_col = tbl.prose_target_column or (tbl.prose_columns[0] if tbl.prose_columns else None)
            for row in tbl.seed_rows:
                for val in row.values():
                    sval = str(val)
                    assert "Operational log entry" not in sval
                    assert BG_PROSE_MARKER not in sval
                    assert "<FILL_PROSE>" not in sval
                if t_col and tbl.prose_embedded_fields:
                    for ef in tbl.prose_embedded_fields:
                        if row.get(ef) is not None:
                            assert str(row[ef]) in str(row[t_col])

    # Verify deskops prose_embedded_fields & batched 6B (1 call for the 1 prose table)
    raw_desk = build_deskops_studio_world()
    orig_pks_by_tbl = {
        (a.name, t.name): {r[t.primary_key] for r in t.seed_rows} for a in raw_desk.apps for t in a.tables
    }
    exp_desk = expand_world_rows(raw_desk, target_rows_range=(15, 20), seed=31, validate=True)
    llm_desk = OfflineTemplateLLM()
    post_desk = hydrate_db_prose_6b(exp_desk, llm_desk)
    prose_tbl_cnt = sum(
        1
        for a in exp_desk.apps
        for t in a.tables
        if any(BG_PROSE_MARKER in str(v) or "<FILL_PROSE>" in str(v) for r in t.seed_rows for v in r.values())
    )
    assert len(llm_desk.calls) == prose_tbl_cnt
    assert validate_world_ir(post_desk, enforce_app_count=True, run_runtime_smoke=True).ok

    # Deterministic shuffling spreads original seed rows past Page 1 (page_size=5 -> idx >= 5)
    seed_indices_after_page1 = 0
    for app in post_desk.apps:
        for tbl in app.tables:
            orig_pks = orig_pks_by_tbl[(app.name, tbl.name)]
            for idx, row in enumerate(tbl.seed_rows):
                if row[tbl.primary_key] in orig_pks and idx >= int(post_desk.page_size):
                    seed_indices_after_page1 += 1
    assert seed_indices_after_page1 >= 1


def test_eval_dataset_diversity_target_page_and_persona_dialect_reporting() -> None:
    def _make_record(world_idx: int, *, target_row_pos: int, region: str, setting: str, mixed: bool) -> dict[str, Any]:
        w = build_clinic_ops_world()
        apps = [a.model_copy(deep=True) for a in w.apps]
        if mixed and len(apps) >= 2:
            apps[1] = apps[1].model_copy(update={"response_dialect": "records_next_page", "page_size": 3})
        # Ensure primary table has 12 rows and place target_pk at target_row_pos
        tbl = apps[0].tables[0]
        base_row = dict(tbl.seed_rows[0])
        pk_col = tbl.primary_key
        rows = [{**base_row, pk_col: f"ROW-{world_idx}-{i}"} for i in range(12)]
        target_pk = rows[target_row_pos][pk_col]
        apps[0] = apps[0].model_copy(
            update={"tables": [tbl.model_copy(update={"seed_rows": rows}), *apps[0].tables[1:]]}
        )
        w2 = w.model_copy(
            update={
                "world_id": f"w_div_{world_idx}",
                "page_size": 4,
                "apps": apps,
                "persona_card": WorldPersonaCard(region=region, setting_kind=setting),  # type: ignore[arg-type]
            }
        )
        return {
            "task_id": f"t_{world_idx}",
            "world_id": w2.world_id,
            "scenario_id": f"sc_{world_idx}",
            "prompt": f"Please update record {target_pk} for region {region} world {world_idx}.",
            "archetype": "W1_multi_hop_join_mutate",
            "category": "normal",
            "world_ir": w2.model_dump(),
            "task_plan_ir": {
                "plan_id": f"p_{world_idx}",
                "archetype": "W1_multi_hop_join_mutate",
                "primary_apps": [apps[0].name],
                "target_table": tbl.name,
                "target_pk": target_pk,
                "complexity_tier": "single_write",
                "steps": [],
            },
            "perturbation": {"perturbation_id": "none", "ops": [], "category": "normal"},
            "coarse_prompt": {"style_persona": "direct_concise"},
        }

    # Case 1: All targets on Page 1 -> fires TARGET_PAGE_1_CONCENTRATION when unique_worlds >= min_worlds_for_flags
    recs_p1 = [
        _make_record(
            i,
            target_row_pos=1,
            region=("us" if i % 2 == 0 else "india"),
            setting=("work" if i % 2 == 0 else "personal"),
            mixed=(i % 2 == 0),
        )
        for i in range(4)
    ]
    rep_p1 = evaluate_dataset_diversity(recs_p1, min_worlds_for_flags=3)
    tpg = rep_p1["structural_distributions"]["target_page_distribution"]
    assert tpg["tasks_located"] == 4
    assert tpg["page_1_share"] == 1.0
    assert "TARGET_PAGE_1_CONCENTRATION" in rep_p1["health"]["flag_codes"]

    # Region, setting, and per-app dialect spread reported cleanly
    pdist = rep_p1["structural_distributions"]["persona_distributions"]
    assert set(pdist["region"]["counts"].keys()) == {"us", "india"}
    assert set(pdist["setting_kind"]["counts"].keys()) == {"work", "personal"}
    app_spread = rep_p1["structural_distributions"]["per_app_dialect_spread"]
    assert app_spread["worlds_with_mixed_app_dialects"] == 2
    assert app_spread["mixed_app_dialect_world_share"] == 0.5

    # Case 2: Targets spread across Pages 1, 2, 3 -> NO TARGET_PAGE_1_CONCENTRATION flag
    recs_spread = [
        _make_record(i, target_row_pos=(i * 4) % 12, region="germany", setting="work", mixed=True) for i in range(6)
    ]
    rep_spread = evaluate_dataset_diversity(recs_spread, min_worlds_for_flags=3)
    tpg_s = rep_spread["structural_distributions"]["target_page_distribution"]
    assert tpg_s["counts"]["page_1"] == 2
    assert tpg_s["counts"]["page_2"] == 2
    assert tpg_s["counts"]["page_3_plus"] == 2
    assert "TARGET_PAGE_1_CONCENTRATION" not in rep_spread["health"]["flag_codes"]

    md = format_markdown_report(rep_spread)
    assert "Target Page Distribution" in md
    assert "Per-App Dialect Spread" in md
