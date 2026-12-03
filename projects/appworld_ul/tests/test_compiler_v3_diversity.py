"""Offline unit tests for the 5 AppWorld-UL v3 complexity & diversity compiler upgrades ($0)."""

import json
from pathlib import Path
from typing import Any

import pytest

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST, validate_world_ir
from projects.appworld_ul.compiler.distribution import (
    HELDOUT_EVAL_SYNTHETIC_DOMAINS,
    SYNTHETIC_DOMAIN_CATALOG,
    TRAIN_SYNTHETIC_DOMAINS,
    Phase2DistributionScheduler,
    get_synthetic_domains,
)
from projects.appworld_ul.compiler.emitter import compile_world
from projects.appworld_ul.compiler.linter import _contains_banned_appworld_token, lint_compiled_task
from projects.appworld_ul.compiler.llm_codegen import PipelineFunnelMetrics, _summarize_world_for_planner
from projects.appworld_ul.compiler.perturbations import (
    PerturbationConflictError,
    apply_perturbations,
    build_counterfactual_twins,
    check_perturbation_compatibility,
)
from projects.appworld_ul.compiler.pool import CompiledAppPool
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import (
    USER_VOICE_STYLES,
    VOICE_STYLE_GUIDANCE,
    OfflineTemplateLLM,
    hydrate_db_prose_6b,
    phrase_knowledge_6c,
    select_voice_style,
    write_prompt_6a,
)
from projects.appworld_ul.compiler.providers import resolve_provider_config
from projects.appworld_ul.compiler.row_expander import expand_world_rows
from projects.appworld_ul.compiler.schema import (
    CoarsePromptSpec,
    PlanStepIR,
    TaskPlanIR,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import contains_purpose_leak
from projects.appworld_ul.compiler.workflows import (
    WorkflowCompileError,
    compile_task_plan,
    extract_required_write_literals,
)
from projects.appworld_ul.scripts.generate_phase2_dataset import (
    _assign_world_models,
    _parse_int_range,
    _run_phase2_usersim_checks,
)
from projects.appworld_ul.tests.fixtures.reference_worlds import (
    build_clinic_ops_world,
    build_deskops_studio_world,
    build_logistics_dispatch_world,
)
from projects.appworld_ul.user_sim.simulator import DeterministicMockUserBackend


def _finalize_task(cand: Any, *, pre_6b: WorldIR, post_6b: WorldIR) -> Any:
    llm = OfflineTemplateLLM()
    prompt_text = write_prompt_6a(cand.coarse_prompt, llm)
    combined_k = [*cand.k_allowed, *cand.k_prohibited]
    phrased = phrase_knowledge_6c(prompt_text, {}, combined_k, llm) if combined_k else []
    n_allowed = len(cand.k_allowed)
    return cand.model_copy(
        update={
            "prompt": prompt_text,
            "k_allowed": phrased[:n_allowed],
            "k_prohibited": phrased[n_allowed:],
        }
    )


def test_upgrade1_pool_clean_decoys_linter_ban_and_seed_from_dir(tmp_path: Path) -> None:
    desk = hydrate_db_prose_6b(
        expand_world_rows(build_deskops_studio_world(), target_rows_range=(10, 14), seed=11),
        OfflineTemplateLLM(),
    )
    clinic = expand_world_rows(build_clinic_ops_world(), target_rows_range=(10, 14), seed=22)
    logistics = expand_world_rows(build_logistics_dispatch_world(), target_rows_range=(10, 14), seed=33)

    pool = CompiledAppPool()
    pool.register_world(clinic)
    pool.register_world(logistics)

    # Inject a synthetic legacy cached JSON containing forbidden leak markers + borrowed_distractors
    dirty_world = logistics.model_copy(deep=True)
    dirty_world.world_id = "legacy_logistics_cached"
    dirty_app_table = dirty_world.apps[0].tables[0]
    if dirty_app_table.seed_rows:
        dirty_row = dict(dirty_app_table.seed_rows[0])
        pk_col = dirty_app_table.primary_key
        dirty_row[pk_col] = "DCY-404" if isinstance(dirty_row[pk_col], str) else 999999
        for col_k, val in list(dirty_row.items()):
            if col_k != pk_col and col_k != dirty_app_table.owner_column and isinstance(val, str):
                dirty_row[col_k] = f"[Archive] Secondary Control auto-generated {val}"
                break
        dirty_app_table.seed_rows.append(dirty_row)
    seed_file = tmp_path / "task_00_legacy.json"
    borrowed_legacy_app = dirty_world.apps[-1].name
    seed_file.write_text(
        json.dumps(
            {
                "task": {
                    "world_ir": dirty_world.model_dump(),
                    "borrowed_distractors": [borrowed_legacy_app],
                    "perturbation": {"ops": ["U1_db_entity_collision"]},
                }
            }
        ),
        encoding="utf-8",
    )

    seeded_count = pool.seed_from_dir(tmp_path, seed=77, target_rows_range=(10, 20))
    assert seeded_count == len(dirty_world.apps) - 1
    assert all(
        e.app_ir.name != borrowed_legacy_app for e in pool.list_entries() if e.source_world_id == dirty_world.world_id
    )
    seeded_names = {e.app_ir.name for e in pool.list_entries()}
    # Borrowed distractor was excluded from dirty_world; remaining apps were sanitized & expanded
    for entry in pool.list_entries():
        for tbl in entry.app_ir.tables:
            if tbl.seed_rows:
                assert 10 <= len(tbl.seed_rows) <= 20
            for row in tbl.seed_rows:
                for val in row.values():
                    assert contains_purpose_leak(val) is None, f"Seeded leak in {entry.app_ir.name}: {val!r}"
    assert clinic.apps[0].name in seeded_names

    mounted, borrowed = pool.mount_onto_world(
        desk,
        count=4,
        seed=99,
        include_near_neighbor=True,
        inject_decoy_record=True,
    )
    assert len(borrowed) == 4
    assert 6 <= len(mounted.apps) <= 9
    for b_app in (a for a in mounted.apps if a.name in set(borrowed)):
        for tbl in b_app.tables:
            for row in tbl.seed_rows:
                for val in row.values():
                    assert "DCY-" not in str(val)
                    assert "[Archive]" not in str(val)
                    assert contains_purpose_leak(val) is None
    cw = compile_world(mounted)
    cw.close()

    # Linter must actively reject DCY-<N> and [Archive] in both DB cells and user prompt
    plan = TaskPlanIR(
        plan_id="u1_lint_probe",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel purchase order PO-401.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"static_args": {"po_id": "PO-401"}},
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
        ],
    )
    base = compile_task_plan(mounted, plan)
    clean_task = _finalize_task(
        apply_perturbations(base, (), seed=12, borrowed_distractors=borrowed),
        pre_6b=mounted,
        post_6b=mounted,
    )
    assert lint_compiled_task(clean_task, rerun_oracle=True).ok

    bad_db = clean_task.model_copy(deep=True)
    bad_db.world_ir.apps[0].tables[0].seed_rows[0]["full_name"] = "[Archive] Jane Doe"
    rep_db = lint_compiled_task(bad_db, rerun_oracle=False)
    assert any(issue.code == "DB_PURPOSE_LEAK" for issue in rep_db.issues)

    bad_prompt = clean_task.model_copy(update={"prompt": "Cancel DCY-104 purchase order PO-401."})
    rep_prompt = lint_compiled_task(bad_prompt, rerun_oracle=False)
    assert any(issue.code == "PROMPT_PURPOSE_LEAK" for issue in rep_prompt.issues)


def test_upgrade2_row_expander_preserves_invariants_and_zero_extra_6b_calls() -> None:
    for builder in (build_deskops_studio_world, build_clinic_ops_world, build_logistics_dispatch_world):
        raw = builder()
        expanded_a = expand_world_rows(raw, target_rows_range=(10, 25), seed=2025, validate=True)
        expanded_b = expand_world_rows(raw, target_rows_range=(10, 25), seed=2025, validate=True)
        assert expanded_a.model_dump() == expanded_b.model_dump()

        rep = validate_world_ir(expanded_a, enforce_app_count=False, run_runtime_smoke=True)
        assert rep.ok, rep.issues

        for app, raw_app in zip(expanded_a.apps, raw.apps, strict=True):
            for tbl, raw_tbl in zip(app.tables, raw_app.tables, strict=True):
                if not raw_tbl.seed_rows:
                    assert tbl.seed_rows == []
                    continue
                assert 10 <= len(tbl.seed_rows) <= 25
                pks = [r[tbl.primary_key] for r in tbl.seed_rows]
                assert len(pks) == len(set(pks))
                assert all(contains_purpose_leak(pk) is None for pk in pks)
                if tbl.owner_column:
                    assert all(r[tbl.owner_column] == raw.owner_profile.email for r in tbl.seed_rows)

                sm = next((s for s in app.state_machines if s.table == tbl.name), None)
                if sm is not None:
                    init_cnt = sum(1 for r in tbl.seed_rows if r[sm.status_column] in sm.initial_states)
                    assert init_cnt >= 2

        summary = _summarize_world_for_planner(expanded_a)
        for app_info in summary["apps"]:
            for t_info in app_info["tables"]:
                assert len(t_info["sample_rows"]) <= 4
                expected_cnt = next(
                    len(t.seed_rows)
                    for a in expanded_a.apps
                    if a.name == app_info["name"]
                    for t in a.tables
                    if t.name == t_info["name"]
                )
                assert t_info["row_count"] == expected_cnt

    # Ensure expanded background rows do NOT emit <FILL_PROSE>, keeping 6B calls bounded to core rows
    raw_desk = build_deskops_studio_world()
    fill_count_orig = sum(
        1
        for a in raw_desk.apps
        for t in a.tables
        for r in t.seed_rows
        if any("<FILL_PROSE>" in str(v) for v in r.values())
    )
    exp_desk = expand_world_rows(raw_desk, target_rows_range=(10, 25), seed=7, validate=True)
    llm_6b = OfflineTemplateLLM()
    post_6b = hydrate_db_prose_6b(exp_desk, llm_6b)
    assert len(llm_6b.calls) == fill_count_orig
    for app in post_6b.apps:
        for tbl in app.tables:
            for row in tbl.seed_rows:
                for val in row.values():
                    assert "<FILL_PROSE>" not in str(val)
                    assert contains_purpose_leak(val) is None


def test_upgrade3_multi_app_write_tier_proof_gate_and_perturbations() -> None:
    w = hydrate_db_prose_6b(
        expand_world_rows(build_deskops_studio_world(), target_rows_range=(10, 15), seed=5),
        OfflineTemplateLLM(),
    )
    plan = TaskPlanIR(
        plan_id="tier_multi_app",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("desk_cal", "desk_procure"),
        target_table="purchase_orders",
        target_pk="PO-401",
        complexity_tier="multi_app_write",
        summary_goal=(
            "Schedule review event 'PO Monitor Review' on 2025-07-28T10:00:00-04:00 for STF-10 and cancel PO-401."
        ),
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_cal"),
            PlanStepIR(step_id="s2", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="m1",
                op="mutate",
                app="desk_cal",
                endpoint="create_event",
                params={
                    "static_args": {
                        "title": "PO Monitor Review",
                        "scheduled_at": "2025-07-28T10:00:00-04:00",
                        "staff_id": "STF-10",
                    }
                },
            ),
            PlanStepIR(
                step_id="m2",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"static_args": {"po_id": "PO-401"}},
                depends_on=("m1",),
            ),
            PlanStepIR(step_id="done", op="complete", params={"answer": None}, depends_on=("m2",)),
        ],
    )
    base = compile_task_plan(w, plan)
    assert len(base.verifier.expected_db_diff) >= 2
    assert "desk_cal.events" in base.verifier.expected_db_diff
    assert "desk_procure.purchase_orders" in base.verifier.expected_db_diff

    req_lits = extract_required_write_literals(w, plan, base.verifier)
    lit_vals = {val for _, val in req_lits}
    assert "PO Monitor Review" in lit_vals

    for ops in (
        (),
        ("F4_missing_api_capability_pivot",),
        ("C3_cross_app_discrepancy",),
    ):
        cand = _finalize_task(apply_perturbations(base, ops, seed=41), pre_6b=w, post_6b=w)
        assert "desk_cal.events" in cand.verifier.expected_db_diff
        assert "desk_procure.purchase_orders" in cand.verifier.expected_db_diff
        gate = run_proof_gate(cand)
        assert gate.passed, f"ProofGate failed for ops={ops}: {gate.failures}"
        lint = lint_compiled_task(cand, pre_6b_world_ir=w, post_6b_world_ir=w, rerun_oracle=True)
        assert lint.ok, f"Linter failed for ops={ops}: {lint.issues}"

    c1_raw, c0_raw = build_counterfactual_twins(base, seed=41)
    c1 = _finalize_task(c1_raw, pre_6b=w, post_6b=w)
    c0 = _finalize_task(c0_raw, pre_6b=w, post_6b=w)
    assert c1.prompt == c0.prompt
    assert "desk_cal.events" in c1.verifier.expected_db_diff
    assert "desk_procure.purchase_orders" in c1.verifier.expected_db_diff
    assert run_proof_gate(c1).passed
    assert run_proof_gate(c0).passed
    assert lint_compiled_task(c1, pre_6b_world_ir=w, post_6b_world_ir=w, rerun_oracle=True).ok
    assert lint_compiled_task(c0, pre_6b_world_ir=w, post_6b_world_ir=w, rerun_oracle=True).ok


def test_upgrade3_batch_multi_row_tier_sandbox3_and_u1_incompatibility() -> None:
    w = hydrate_db_prose_6b(
        expand_world_rows(build_deskops_studio_world(), target_rows_range=(12, 16), seed=19),
        OfflineTemplateLLM(),
    )
    summary = _summarize_world_for_planner(w)
    po_info = next(
        t
        for a in summary["apps"]
        if a["name"] == "desk_procure"
        for t in a["tables"]
        if t["name"] == "purchase_orders"
    )
    batch_cands = po_info.get("batch_filter_candidates") or []
    assert batch_cands, "Expanded DeskOps purchase_orders should expose compact batch_filter_candidates"
    cand_pred = batch_cands[0]
    filter_params: dict[str, Any] = {"in_var": "pos"}
    for key in ("where", "gte", "gt", "lte", "lt"):
        if key in cand_pred:
            filter_params[key] = cand_pred[key]

    plan = TaskPlanIR(
        plan_id="tier_batch_rows",
        archetype="W2_paginated_scan_batch",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        complexity_tier="batch_multi_row",
        summary_goal="Cancel the matching open purchase orders.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app="desk_procure",
                endpoint="list_pos",
                params={"out_var": "pos"},
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                app="desk_procure",
                table="purchase_orders",
                params=filter_params,
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"in_var": "s3", "row_arg_map": {"po_id": "po_id"}},
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="done", op="complete", params={"answer": "$len:s4"}, depends_on=("s4",)),
        ],
    )
    base = compile_task_plan(w, plan)
    mutated_pks = list(base.verifier.expected_db_diff["desk_procure.purchase_orders"].keys())
    assert 2 <= len(mutated_pks) <= 4
    total_pos = len(
        next(t for a in w.apps if a.name == "desk_procure" for t in a.tables if t.name == "purchase_orders").seed_rows
    )
    assert len(mutated_pks) < total_pos
    assert base.verifier.unchanged_tables_or_rows

    # Single-row collision operator U1 must conflict with batch_multi_row
    issues_u1 = check_perturbation_compatibility(["U1_db_entity_collision"], base)
    assert issues_u1
    with pytest.raises(PerturbationConflictError):
        apply_perturbations(base, ["U1_db_entity_collision"], seed=51)

    for ops in (
        (),
        ("U3_missing_implicit_constraint",),
        ("F3_temporal_or_stock_violation",),
        ("F4_missing_api_capability_pivot",),
        ("C3_cross_app_discrepancy",),
    ):
        task = _finalize_task(apply_perturbations(base, ops, seed=53), pre_6b=w, post_6b=w)
        assert len(task.verifier.expected_db_diff["desk_procure.purchase_orders"]) >= 2
        gate = run_proof_gate(task)
        assert gate.passed, f"ProofGate failed for batch ops={ops}: {gate.failures}"
        lint = lint_compiled_task(task, pre_6b_world_ir=w, post_6b_world_ir=w, rerun_oracle=True)
        assert lint.ok, f"Linter failed for batch ops={ops}: {lint.issues}"

    c1_raw, c0_raw = build_counterfactual_twins(base, seed=53)
    c1 = _finalize_task(c1_raw, pre_6b=w, post_6b=w)
    c0 = _finalize_task(c0_raw, pre_6b=w, post_6b=w)
    assert len(c1.verifier.expected_db_diff["desk_procure.purchase_orders"]) >= 2
    assert run_proof_gate(c1).passed
    assert run_proof_gate(c0).passed
    assert lint_compiled_task(c1, pre_6b_world_ir=w, post_6b_world_ir=w, rerun_oracle=True).ok
    assert lint_compiled_task(c0, pre_6b_world_ir=w, post_6b_world_ir=w, rerun_oracle=True).ok


def test_upgrade3_scheduler_complexity_tier_balance_and_fallbacks() -> None:
    sched = Phase2DistributionScheduler(seed=4040, synthetic_ratio=1.0, domain_split="train")
    batch = sched.schedule_batch(10, tasks_per_world=5)
    all_slots = [slot for ws in batch for slot in ws.task_slots]
    mut_slots = [s for s in all_slots if s.archetype != "W8_readonly_analytical_qa"]

    tiers = {s.complexity_tier for s in mut_slots}
    assert tiers == {"single_write", "multi_app_write", "batch_multi_row"}

    for s in all_slots:
        if s.archetype == "W8_readonly_analytical_qa" or "F5_true_abort" in s.ops:
            assert s.complexity_tier == "single_write"
        if "U1_db_entity_collision" in s.ops:
            assert s.complexity_tier != "batch_multi_row"
        if set(s.ops) & {
            "U2_cross_app_partial_ref",
            "F1_bad_target_api_error",
            "C2_selective_n_candidates",
            "CASCADE_user_mistake",
        }:
            assert s.complexity_tier != "batch_multi_row"


def test_upgrade4_domain_catalog_80_plus_and_locked_heldout_split() -> None:
    assert len(SYNTHETIC_DOMAIN_CATALOG) == 220
    assert len(TRAIN_SYNTHETIC_DOMAINS) == 180
    assert len(HELDOUT_EVAL_SYNTHETIC_DOMAINS) == 40

    train_ids = {d["domain_id"] for d in TRAIN_SYNTHETIC_DOMAINS}
    heldout_ids = {d["domain_id"] for d in HELDOUT_EVAL_SYNTHETIC_DOMAINS}
    assert len(train_ids) == len(TRAIN_SYNTHETIC_DOMAINS)
    assert len(heldout_ids) == len(HELDOUT_EVAL_SYNTHETIC_DOMAINS)
    assert train_ids.isdisjoint(heldout_ids)
    assert {d["domain_id"] for d in get_synthetic_domains("train")} == train_ids
    assert {d["domain_id"] for d in get_synthetic_domains("heldout")} == heldout_ids
    assert any(d.get("category") == "consumer_everyday" for d in TRAIN_SYNTHETIC_DOMAINS)
    assert any(d.get("category") == "consumer_everyday" for d in HELDOUT_EVAL_SYNTHETIC_DOMAINS)

    for entry in SYNTHETIC_DOMAIN_CATALOG:
        low_text = f"{entry['domain_id']} {entry['domain_hint']}".lower()
        for banned in APPWORLD_BANLIST:
            assert not _contains_banned_appworld_token(low_text, banned), (entry["domain_id"], banned)

    train_sched = Phase2DistributionScheduler(seed=777, synthetic_ratio=1.0, domain_split="train")
    held_sched = Phase2DistributionScheduler(seed=777, synthetic_ratio=1.0, domain_split="heldout")
    train_hints = {w.domain_hint for w in train_sched.schedule_batch(8, tasks_per_world=3)}
    held_hints = {w.domain_hint for w in held_sched.schedule_batch(8, tasks_per_world=3)}
    assert train_hints.isdisjoint(held_hints)
    assert train_hints.issubset({d["domain_hint"] for d in TRAIN_SYNTHETIC_DOMAINS})
    assert held_hints.issubset({d["domain_hint"] for d in HELDOUT_EVAL_SYNTHETIC_DOMAINS})


def test_upgrade5_eight_voice_styles_and_multimodel_cli_helpers() -> None:
    assert len(USER_VOICE_STYLES) == 8
    assert set(VOICE_STYLE_GUIDANCE.keys()) == set(USER_VOICE_STYLES)

    observed = {select_voice_style(seed, scenario_id=f"sc_{seed}") for seed in range(64)}
    assert observed == set(USER_VOICE_STYLES)
    assert select_voice_style(123, scenario_id="twin_plan") == select_voice_style(123, scenario_id="twin_plan")

    class _CapturingLLM(OfflineTemplateLLM):
        def __init__(self) -> None:
            super().__init__()
            self.payloads: list[dict[str, Any]] = []

        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            self.payloads.append(json.loads(user))
            return super().complete(system=system, user=user, json_mode=json_mode)

    outputs: list[str] = []
    for style in USER_VOICE_STYLES:
        llm = _CapturingLLM()
        coarse = CoarsePromptSpec(
            task_id=f"t_{style}",
            world_id="w_voice",
            archetype="W7_prose_extraction_action",
            owner_name="Maya",
            goal_action="Update the purchase order note and cancel PO-401.",
            required_verbatim_tokens=("Ma",),
            required_write_literals=(("note", "vendor confirmed delay"),),
            style_persona=style,
        )
        out = write_prompt_6a(coarse, llm)
        outputs.append(out)
        assert llm.payloads[-1]["voice_style"] == style
        assert llm.payloads[-1]["voice_guidance"] == VOICE_STYLE_GUIDANCE[style]
        assert "vendor confirmed delay" in out
        assert "ma" in out.lower()
        assert contains_purpose_leak(out) is None
    assert len(set(outputs)) == len(USER_VOICE_STYLES)

    assert _parse_int_range("3:6", flag="--distractor-range") == (3, 6)
    assert _parse_int_range("10:25", flag="--target-rows-range") == (10, 25)
    assert _parse_int_range("4", flag="--distractor-range") == (4, 4)
    with pytest.raises(ValueError):
        _parse_int_range("6:3", flag="--distractor-range")

    assert _assign_world_models(3, secondary_ratio=0.34, has_secondary=True) == [False, True, False]
    assert _assign_world_models(4, secondary_ratio=0.5, has_secondary=True).count(True) == 2
    assert _assign_world_models(3, secondary_ratio=0.34, has_secondary=False) == [False, False, False]
    assert _assign_world_models(3, secondary_ratio=1.0, has_secondary=True) == [True, True, True]


def test_parse_prose_without_capture_group_and_invalid_regex_raises_compile_error() -> None:
    w = hydrate_db_prose_6b(
        expand_world_rows(build_deskops_studio_world(), target_rows_range=(10, 12), seed=31),
        OfflineTemplateLLM(),
    )
    good_plan = TaskPlanIR(
        plan_id="w7_no_group_regex",
        archetype="W7_prose_extraction_action",
        primary_apps=("desk_mail", "desk_procure"),
        target_table="purchase_orders",
        target_pk="PO-402",
        summary_goal="Find the message referencing Northwind Seating and cancel purchase order PO-402.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_mail"),
            PlanStepIR(step_id="s2", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s3",
                op="scan_all",
                app="desk_mail",
                endpoint="list_messages",
                params={"out_var": "msgs"},
            ),
            PlanStepIR(
                step_id="s4",
                op="parse_prose",
                app="desk_mail",
                table="messages",
                params={
                    "in_var": "msgs",
                    "out_var": "parsed_msgs",
                    "prose_column": "body",
                    "patterns": {"vendor": "Northwind Seating"},
                },
                depends_on=("s3",),
            ),
            PlanStepIR(
                step_id="s5",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"static_args": {"po_id": "PO-402"}},
                depends_on=("s4",),
            ),
            PlanStepIR(step_id="s6", op="complete", params={"answer": None}, depends_on=("s5",)),
        ],
    )
    base = compile_task_plan(w, good_plan)
    task = _finalize_task(apply_perturbations(base, (), seed=99), pre_6b=w, post_6b=w)
    assert run_proof_gate(task).passed
    assert lint_compiled_task(task, pre_6b_world_ir=w, post_6b_world_ir=w, rerun_oracle=True).ok

    bad_plan = good_plan.model_copy(
        update={
            "plan_id": "w7_bad_regex",
            "steps": [
                *(good_plan.steps[:3]),
                PlanStepIR(
                    step_id="s4",
                    op="parse_prose",
                    app="desk_mail",
                    table="messages",
                    params={
                        "in_var": "msgs",
                        "out_var": "parsed_msgs",
                        "prose_column": "body",
                        "patterns": {"vendor": "[unclosed"},
                    },
                    depends_on=("s3",),
                ),
                *(good_plan.steps[4:]),
            ],
        }
    )
    with pytest.raises(WorkflowCompileError):
        compile_task_plan(w, bad_plan)


def test_per_model_request_extra_w6_f5_scheduler_and_cascade_usersim_compositional() -> None:
    glm_cfg = resolve_provider_config("world_codegen", provider="nebius", model="zai-org/GLM-5.3-Flash")
    assert glm_cfg.request_extra.get("thinking") == {"type": "disabled"}

    default_cfg = resolve_provider_config("world_codegen", provider="nebius")
    assert "thinking" not in default_cfg.request_extra

    sched = Phase2DistributionScheduler(seed=3232, synthetic_ratio=1.0, domain_split="train")
    batch = sched.schedule_batch(12, tasks_per_world=5)
    for ws in batch:
        for slot in ws.task_slots:
            if slot.archetype == "W6_container_lifecycle":
                assert "F5_true_abort" not in slot.ops

    w = hydrate_db_prose_6b(
        expand_world_rows(build_deskops_studio_world(), target_rows_range=(10, 12), seed=41),
        OfflineTemplateLLM(),
    )
    plan = TaskPlanIR(
        plan_id="cascade_multi_op_probe",
        archetype="W5_temporal_arithmetic",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel purchase order PO-401.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"static_args": {"po_id": "PO-401"}},
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
        ],
    )
    base = compile_task_plan(w, plan)
    comp = _finalize_task(
        apply_perturbations(
            base,
            ("U1_db_entity_collision", "CASCADE_user_mistake", "C2_selective_n_candidates"),
            seed=71,
        ),
        pre_6b=w,
        post_6b=w,
    )
    funnel = PipelineFunnelMetrics()
    results = _run_phase2_usersim_checks([comp], DeterministicMockUserBackend(), funnel)  # type: ignore[arg-type]
    cascade_res = next(r for r in results if r["check"] == "CASCADE_lockout_and_unlock")
    assert cascade_res["ok"] is True
