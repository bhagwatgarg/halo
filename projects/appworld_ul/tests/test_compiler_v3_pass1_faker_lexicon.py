"""Focused offline tests for Pass 1: multi-locale Faker, world_lexicon, preview bug fixes, and external domain JSON."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST, _matches_banlist
from projects.appworld_ul.compiler.distribution import (
    HELDOUT_EVAL_SYNTHETIC_DOMAINS,
    SYNTHETIC_DOMAIN_CATALOG,
    TRAIN_SYNTHETIC_DOMAINS,
    _load_synthetic_domains_file,
    get_synthetic_domains,
)
from projects.appworld_ul.compiler.fake_data import (
    FAKER_LOCALES,
    append_qualifier_tag,
    fake_email,
    fake_modifier,
    fake_org_identity,
    fake_person_name,
    fake_qualifier_pair,
    fake_record_title,
    fake_surname_pair,
    strip_trailing_parenthetical,
)
from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.llm_codegen import (
    generate_world_ir,
    generate_world_persona,
    normalize_world_lexicon,
)
from projects.appworld_ul.compiler.perturbations import (
    _sanitize_goal_for_f3_date,
    apply_perturbations,
)
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import (
    OfflineTemplateLLM,
    hydrate_db_prose_6b,
    phrase_knowledge_6c,
    write_prompt_6a,
)
from projects.appworld_ul.compiler.row_expander import expand_world_rows
from projects.appworld_ul.compiler.schema import PlanStepIR, TaskPlanIR, WorldIR, WorldLexiconIR
from projects.appworld_ul.compiler.schema_helpers import contains_purpose_leak
from projects.appworld_ul.compiler.workflows import compile_task_plan
from projects.appworld_ul.tests.fixtures.reference_worlds import (
    build_clinic_ops_world,
    build_deskops_studio_world,
    build_logistics_dispatch_world,
)

_STACKED_PARENS_RE = re.compile(r"\([^()]+\)\s*\([^()]+\)")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?)?\b")


def test_seeded_multilocale_faker_determinism_uniqueness_and_ascii_safety() -> None:
    assert len(FAKER_LOCALES) >= 10

    # Determinism across repeated calls
    assert fake_person_name(42) == fake_person_name(42)
    assert fake_org_identity(42) == fake_org_identity(42)
    assert fake_surname_pair(42) == fake_surname_pair(42)
    assert fake_qualifier_pair(42) == fake_qualifier_pair(42)
    assert fake_record_title(42, domain_terms=("freight", "parcel")) == fake_record_title(
        42, domain_terms=("freight", "parcel")
    )
    assert fake_modifier(42) == fake_modifier(42)

    # High uniqueness across 120 seeds (proves no narrow 16/32-name static pool cycling)
    existing: set[str] = set()
    names: list[str] = []
    orgs: set[str] = set()
    for s in range(120):
        name = fake_person_name(s, existing=existing)
        assert name.isascii()
        assert name.lower() not in existing
        assert contains_purpose_leak(name) is None
        assert _matches_banlist(name, APPWORLD_BANLIST) is None
        assert "dana whitfield" not in name.lower()
        existing.add(name.lower())
        names.append(name)

        org_disp, org_slug, email_dom = fake_org_identity(s)
        assert org_disp.isascii() and org_slug.isascii() and email_dom.isascii()
        assert contains_purpose_leak(org_disp) is None
        assert _matches_banlist(org_slug, APPWORLD_BANLIST) is None
        orgs.add(org_slug)

        email = fake_email(name, email_dom)
        assert email.isascii() and "@" in email and " " not in email

    assert len(set(names)) == 120
    assert len(orgs) >= 60

    # World persona determinism & diversity
    personas = [generate_world_persona(i, f"domain_{i}") for i in range(40)]
    assert generate_world_persona(7, "domain_7") == personas[7]
    assert len({p["owner_profile"]["name"] for p in personas}) >= 35
    assert len({p["email_domain"] for p in personas}) >= 25


def test_world_lexicon_backward_compat_and_call1_roundtrip() -> None:
    # Existing WorldIR without world_lexicon loads cleanly with empty default lists
    base_world = build_deskops_studio_world()
    assert isinstance(base_world.world_lexicon, WorldLexiconIR)
    assert base_world.world_lexicon.record_titles == []
    assert base_world.world_lexicon.row_modifiers == []
    assert base_world.world_lexicon.qualifier_pairs == []
    assert base_world.world_lexicon.missing_capabilities == []

    # Explicit null world_lexicon coerces cleanly
    raw_null = base_world.model_dump()
    raw_null["world_lexicon"] = None
    assert WorldIR.model_validate(raw_null).world_lexicon == WorldLexiconIR()

    # Normalization strips leaks, parens, banlist hits, and malformed pairs
    norm = normalize_world_lexicon(
        {
            "record_titles": ["Dock Manifest (Q1)", "DCY-101 bad", "Freight Waybill", "Freight Waybill"],
            "row_modifiers": ["Pier 4", "[Archive] bad", "South Gate"],
            "qualifier_pairs": [["Pier 4", "Pier 9"], ["Same", "Same"], ["bad"], ["Dock A", "Dock B"]],
            "missing_capabilities": ["bulk-reconcile", "auto_manifest", "decoy_sync"],
        }
    )
    assert norm["record_titles"] == ["Dock Manifest", "Freight Waybill"]
    assert norm["row_modifiers"] == ["Pier 4", "South Gate"]
    assert norm["qualifier_pairs"] == [("Pier 4", "Pier 9"), ("Dock A", "Dock B")]
    assert norm["missing_capabilities"] == ["bulk_reconcile", "auto_manifest"]

    # Call 1 (generate_world_ir) round-trip with stub LLM returning world_lexicon
    stub_payload = base_world.model_dump()
    stub_payload["world_lexicon"] = {
        "record_titles": ["Studio Audit", "Client Brief", "Vendor Retainer"],
        "row_modifiers": ["Atrium", "Mezzanine", "Courtyard"],
        "qualifier_pairs": [["Atrium", "Courtyard"], ["North Studio", "South Studio"]],
        "missing_capabilities": ["bulk_reconcile", "auto_archive_briefs"],
    }

    class _StubCall1LLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            assert "world_lexicon" in system
            del user, json_mode
            return json.dumps(stub_payload)

    parsed_world = generate_world_ir(_StubCall1LLM(), domain_hint="design_studio", seed=5)
    assert parsed_world.world_lexicon.record_titles == ["Studio Audit", "Client Brief", "Vendor Retainer"]
    assert parsed_world.world_lexicon.qualifier_pairs == [("Atrium", "Courtyard"), ("North Studio", "South Studio")]
    assert parsed_world.world_lexicon.missing_capabilities == ["bulk_reconcile", "auto_archive_briefs"]


def test_world_lexicon_consumed_by_row_expander_u1_u2_and_f4() -> None:
    world = build_logistics_dispatch_world().model_copy(
        update={
            "world_lexicon": WorldLexiconIR(
                record_titles=["Freight Manifest Alpha", "Cargo Waybill Beta", "Coldchain Parcel Gamma"],
                row_modifiers=["Berth 7", "Ramp 4", "Terminal K"],
                qualifier_pairs=[("Berth 7", "Berth 9"), ("Terminal K", "Terminal M")],
                missing_capabilities=["smart_manifest_sync", "auto_customs_rollup"],
            )
        }
    )
    expanded = expand_world_rows(world, target_rows_range=(12, 16), seed=9)
    all_str_vals = {
        str(v)
        for app in expanded.apps
        for tbl in app.tables
        for row in tbl.seed_rows
        for v in row.values()
        if isinstance(v, str)
    }
    # row_expander drew domain-native titles/modifiers from world_lexicon
    assert any(
        tok in val
        for val in all_str_vals
        for tok in ("Freight Manifest Alpha", "Cargo Waybill Beta", "Berth 7", "Ramp 4", "Terminal K")
    )

    # Compile a base task on expanded world and verify U1, U2, F4 consume world_lexicon
    ship_app = next(a for a in expanded.apps if a.state_machines)
    sm = ship_app.state_machines[0]
    ship_tbl = next(t for t in ship_app.tables if t.name == sm.table)
    tr = sm.transitions[0]
    init_row = next(r for r in ship_tbl.seed_rows if r.get(sm.status_column) == tr.from_state)
    first_pk = init_row[ship_tbl.primary_key]
    list_ep = next(ep.name for ep in ship_app.endpoints if ep.kind == "list_paginated" and ep.table == ship_tbl.name)
    trans_ep = next(
        ep.name for ep in ship_app.endpoints if ep.kind == "state_transition" and ep.table == ship_tbl.name
    )

    plan = TaskPlanIR(
        plan_id="lexicon_test_plan",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=(ship_app.name,),
        target_table=ship_tbl.name,
        target_pk=str(first_pk),
        summary_goal=f"Advance shipment {first_pk} using {tr.action_name}.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app=ship_app.name),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app=ship_app.name,
                endpoint=list_ep,
                params={"out_var": "rows"},
                depends_on=("s1",),
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                params={"in_var": "rows", "out_var": "picked", "where": {ship_tbl.primary_key: first_pk}},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app=ship_app.name,
                endpoint=trans_ep,
                params={
                    "in_var": "picked",
                    "row_arg_map": {ship_tbl.primary_key: ship_tbl.primary_key},
                    "static_args": {"action": tr.action_name},
                    "out_var": "res",
                },
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None, "status": "success"}, depends_on=("s4",)),
        ],
    )
    base_task = compile_task_plan(expanded, plan)

    u1_task = apply_perturbations(base_task, ["U1_db_entity_collision"], seed=3)
    assert any(
        any(tag in k.answer for tag in ("Berth 7", "Berth 9", "Terminal K", "Terminal M")) for k in u1_task.k_allowed
    )

    u2_task = apply_perturbations(base_task, ["U2_cross_app_partial_ref"], seed=3)
    assert any(
        any(tag in k.answer for tag in ("Berth 7", "Berth 9", "Terminal K", "Terminal M")) for k in u2_task.k_allowed
    )

    f4_task = apply_perturbations(base_task, ["F4_missing_api_capability_pivot"], seed=3)
    assert any(
        any(
            cap in tok or "manifest" in tok.lower() or "customs" in tok.lower()
            for cap in ("smart_manifest_sync", "auto_customs_rollup")
        )
        for tok in f4_task.coarse_prompt.required_verbatim_tokens
    )


def test_w5_f3_eliminates_double_contradictory_dates() -> None:
    # Unit check on sanitizer helper
    sample_goal = (
        "Reschedule the upcoming scheduled match against Northfield Rangers by updating its kickoff time to "
        "2024-07-12T15:00:00+01:00."
    )
    past_dt = "2024-07-05T08:43:00+01:00"
    cleaned, replaced_in_place, removed = _sanitize_goal_for_f3_date(
        sample_goal, old_val="2024-07-12T15:00:00+01:00", past_dt=past_dt
    )
    assert replaced_in_place is True
    assert "2024-07-12T15:00:00+01:00" in removed
    assert _ISO_DATE_RE.findall(cleaned) == [past_dt]

    # End-to-end W5 + F3 on clinic_ops_world (pick table with a mutable future datetime column & update endpoint)
    world = expand_world_rows(build_clinic_ops_world(), target_rows_range=(10, 12), seed=15)
    world = hydrate_db_prose_6b(world, OfflineTemplateLLM())
    appt_app, appt_tbl, dt_col, upd_ep = next(
        (a, t, c.name, ep.name)
        for a in world.apps
        for t in a.tables
        for c in t.columns
        if c.col_type == "datetime" and c.name.lower() not in ("created_at", "updated_at")
        for ep in a.endpoints
        if ep.kind == "update" and ep.table == t.name and (not ep.writable_fields or c.name in ep.writable_fields)
    )
    target_row = next(r for r in appt_tbl.seed_rows if str(r.get(dt_col, "")) > world.world_now)
    target_pk = target_row[appt_tbl.primary_key]
    list_ep = next(ep.name for ep in appt_app.endpoints if ep.kind == "list_paginated" and ep.table == appt_tbl.name)

    base_target_dt = "2026-12-20T15:00:00+00:00"
    plan = TaskPlanIR(
        plan_id="w5_f3_regression",
        archetype="W5_temporal_arithmetic",
        primary_apps=(appt_app.name,),
        target_table=appt_tbl.name,
        target_pk=str(target_pk),
        summary_goal=(
            f"Reschedule the upcoming record {target_pk} after 2026-11-01 by updating its scheduled time "
            f"to {base_target_dt}."
        ),
        steps=[
            PlanStepIR(step_id="s1", op="login", app=appt_app.name),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app=appt_app.name,
                endpoint=list_ep,
                params={"out_var": "rows"},
                depends_on=("s1",),
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                params={
                    "in_var": "rows",
                    "out_var": "picked",
                    "where": {appt_tbl.primary_key: target_pk},
                    "after_now_col": dt_col,
                },
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app=appt_app.name,
                endpoint=upd_ep,
                params={
                    "in_var": "picked",
                    "row_arg_map": {appt_tbl.primary_key: appt_tbl.primary_key},
                    "static_args": {dt_col: base_target_dt},
                    "out_var": "res",
                },
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None, "status": "success"}, depends_on=("s4",)),
        ],
    )
    base_task = compile_task_plan(world, plan)
    f3_task = apply_perturbations(base_task, ["F3_temporal_or_stock_violation"], seed=7)

    # Neither coarse_prompt nor rendered 6A prompt should contain contradictory double dates
    assert base_target_dt not in f3_task.coarse_prompt.goal_action
    assert "2026-11-01" not in f3_task.coarse_prompt.goal_action
    assert len(set(_ISO_DATE_RE.findall(f3_task.prompt))) == 1

    llm = OfflineTemplateLLM()
    rendered = write_prompt_6a(f3_task.coarse_prompt, llm)
    assert base_target_dt not in rendered
    assert "2026-11-01" not in rendered
    assert len(set(_ISO_DATE_RE.findall(rendered))) == 1

    phrased = phrase_knowledge_6c(rendered, {}, [*f3_task.k_allowed, *f3_task.k_prohibited], llm)
    final_task = f3_task.model_copy(
        update={
            "prompt": rendered,
            "k_allowed": phrased[: len(f3_task.k_allowed)],
            "k_prohibited": phrased[len(f3_task.k_allowed) :],
        }
    )
    assert run_proof_gate(final_task).passed
    assert lint_compiled_task(final_task, rerun_oracle=True).ok


def test_no_stacked_parenthetical_tags_under_expander_u1_and_u2() -> None:
    assert strip_trailing_parenthetical("Northfield Rangers (North Bay) (East)") == "Northfield Rangers"
    assert append_qualifier_tag("Spring Citrus Endcap (Q3)", "Building A") == "Spring Citrus Endcap (Building A)"

    # Expand world and seed a row that already ends with (North Bay), then apply U1 and U2
    world = expand_world_rows(build_deskops_studio_world(), target_rows_range=(12, 16), seed=21)
    world = hydrate_db_prose_6b(world, OfflineTemplateLLM())

    # Assert zero stacked parens anywhere after row_expander
    for app in world.apps:
        for tbl in app.tables:
            for row in tbl.seed_rows:
                for val in row.values():
                    if isinstance(val, str):
                        assert not _STACKED_PARENS_RE.search(val), f"Stacked parens from row_expander: {val!r}"

    app = next(a for a in world.apps if a.state_machines)
    sm = app.state_machines[0]
    tbl = next(t for t in app.tables if t.name == sm.table)
    tr = sm.transitions[0]
    target_row = next(r for r in tbl.seed_rows if r.get(sm.status_column) == tr.from_state)
    # Force an existing trailing parenthetical on the target row's label column
    lbl_col = next(
        c.name for c in tbl.columns if c.col_type == "str" and c.name not in (tbl.primary_key, tbl.owner_column)
    )
    target_row[lbl_col] = "Spring Citrus Endcap (North Bay)"
    target_pk = target_row[tbl.primary_key]
    list_ep = next(ep.name for ep in app.endpoints if ep.kind == "list_paginated" and ep.table == tbl.name)
    trans_ep = next(ep.name for ep in app.endpoints if ep.kind == "state_transition" and ep.table == tbl.name)

    plan = TaskPlanIR(
        plan_id="stacked_parens_regression",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=(app.name,),
        target_table=tbl.name,
        target_pk=str(target_pk),
        summary_goal=f"Transition {target_pk} using {tr.action_name}.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app=app.name),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app=app.name,
                endpoint=list_ep,
                params={"out_var": "rows"},
                depends_on=("s1",),
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                params={"in_var": "rows", "out_var": "picked", "where": {tbl.primary_key: target_pk}},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app=app.name,
                endpoint=trans_ep,
                params={
                    "in_var": "picked",
                    "row_arg_map": {tbl.primary_key: tbl.primary_key},
                    "static_args": {"action": tr.action_name},
                    "out_var": "res",
                },
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None, "status": "success"}, depends_on=("s4",)),
        ],
    )
    base_task = compile_task_plan(world, plan)

    for op in ("U1_db_entity_collision", "U2_cross_app_partial_ref"):
        pert_task = apply_perturbations(base_task, [op], seed=19)
        for a in pert_task.world_ir.apps:
            for t in a.tables:
                for row in t.seed_rows:
                    for val in row.values():
                        if isinstance(val, str):
                            assert not _STACKED_PARENS_RE.search(val), f"Stacked parens under {op}: {val!r}"
        assert not _STACKED_PARENS_RE.search(pert_task.prompt), (
            f"Stacked parens in prompt under {op}: {pert_task.prompt!r}"
        )


def test_external_synthetic_domains_json_loader_invariants() -> None:
    json_path = Path("projects/appworld_ul/compiler/data/synthetic_domains.json")
    assert json_path.is_file()
    raw: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(raw.keys()) == {"train", "heldout"}

    train_loaded, heldout_loaded = _load_synthetic_domains_file()
    assert len(train_loaded) == 180
    assert len(heldout_loaded) == 40
    assert train_loaded == TRAIN_SYNTHETIC_DOMAINS
    assert heldout_loaded == HELDOUT_EVAL_SYNTHETIC_DOMAINS
    assert len(SYNTHETIC_DOMAIN_CATALOG) == 220
    assert get_synthetic_domains("train") == TRAIN_SYNTHETIC_DOMAINS
    assert get_synthetic_domains("heldout") == HELDOUT_EVAL_SYNTHETIC_DOMAINS
    assert get_synthetic_domains("all") == SYNTHETIC_DOMAIN_CATALOG

    train_ids = {d["domain_id"] for d in TRAIN_SYNTHETIC_DOMAINS}
    heldout_ids = {d["domain_id"] for d in HELDOUT_EVAL_SYNTHETIC_DOMAINS}
    assert len(train_ids) == 180
    assert len(heldout_ids) == 40
    assert train_ids.isdisjoint(heldout_ids)

    for entry in SYNTHETIC_DOMAIN_CATALOG:
        assert _matches_banlist(entry["domain_id"], APPWORLD_BANLIST) is None
        assert _matches_banlist(entry["domain_hint"], APPWORLD_BANLIST) is None
