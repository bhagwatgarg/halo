"""Tests for all 6 DB/ID/label/prompt anti-leak fixes and hard LeakLinter gates."""

import dataclasses
import json
import re

import pytest

from projects.appworld_ul.compiler import llm_codegen
from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.perturbations import (
    PerturbationConflictError,
    _ensure_negative_control_sibling,
    _make_sibling_pk,
    apply_perturbations,
    check_perturbation_compatibility,
)
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import (
    OfflineTemplateLLM,
    ensure_required_verbatim_tokens_in_prompt,
    hydrate_db_prose_6b,
    phrase_knowledge_6c,
    write_prompt_6a,
)
from projects.appworld_ul.compiler.runtime import WorldRuntime
from projects.appworld_ul.compiler.schema import (
    AppIR,
    ColumnIR,
    EndpointIR,
    OwnerProfileIR,
    PlanStepIR,
    StateMachineIR,
    TableIR,
    TaskPlanIR,
    TransitionRule,
    WorldIR,
    WorldLexiconIR,
)
from projects.appworld_ul.compiler.workflows import compile_task_plan
from projects.appworld_ul.tests.fixtures.reference_worlds import build_deskops_studio_world, compile_reference_suite

_BANNED_SUFFIX_RE = re.compile(r"(?:-alt\d+|-dup|-decoy|-fake|-control|-test)\b", re.IGNORECASE)
_PURPOSE_MARKER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-alt\d+\b", re.IGNORECASE),
    re.compile(r"\bsecondary\s+control\b", re.IGNORECASE),
    re.compile(r"\bpriority\s+batch\b", re.IGNORECASE),
    re.compile(r"\bstandard\s+archive\b", re.IGNORECASE),
    re.compile(r"bulk_auto_", re.IGNORECASE),
    re.compile(r"\bauto[-_\s]generated\b", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z])decoy(?![A-Za-z])", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z])dummy_", re.IGNORECASE),
    re.compile(r"fake_target", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z])pert_", re.IGNORECASE),
    re.compile(r"__twin_", re.IGNORECASE),
)


def _finalize_with_offline_llm(task):
    prompt = write_prompt_6a(task.coarse_prompt, OfflineTemplateLLM())
    k_all = phrase_knowledge_6c(
        prompt,
        {
            "expect_zero_mutations": task.verifier.expect_zero_mutations,
            "expect_infeasible_report": task.verifier.expect_infeasible_report,
        },
        task.k_allowed,
        OfflineTemplateLLM(),
    )
    return task.model_copy(update={"prompt": prompt, "k_allowed": k_all})


def _make_person_world(*, naming_style: str = "snake_case") -> WorldIR:
    owner = "jordan.mercer@harborops.org"
    now = "2026-04-12T10:00:00+00:00"
    created = "2026-04-01T08:00:00+00:00"
    updated = "2026-04-05T09:00:00+00:00"
    tbl = TableIR(
        name="attendees",
        primary_key="attendee_id",
        owner_column="owner_email",
        columns=[
            ColumnIR(name="attendee_id", col_type="str"),
            ColumnIR(name="buyer_name", col_type="str"),
            ColumnIR(name="badge_fee", col_type="float"),
            ColumnIR(name="status", col_type="enum", enum_values=("pending", "confirmed", "cancelled")),
            ColumnIR(name="created_at", col_type="datetime"),
            ColumnIR(name="updated_at", col_type="datetime"),
            ColumnIR(name="owner_email", col_type="str"),
        ],
        seed_rows=[
            {
                "attendee_id": "att_0001",
                "buyer_name": "Elena Foster",
                "badge_fee": 120.0,
                "status": "pending",
                "created_at": created,
                "updated_at": updated,
                "owner_email": owner,
            },
            {
                "attendee_id": "att_0002",
                "buyer_name": "Marcus Chen",
                "badge_fee": 80.0,
                "status": "pending",
                "created_at": created,
                "updated_at": updated,
                "owner_email": owner,
            },
            {
                "attendee_id": "att_0003",
                "buyer_name": "Priya Nair",
                "badge_fee": 200.0,
                "status": "confirmed",
                "created_at": created,
                "updated_at": updated,
                "owner_email": owner,
            },
        ],
    )
    sm = StateMachineIR(
        name="attendee_lifecycle",
        table="attendees",
        status_column="status",
        states=("pending", "confirmed", "cancelled"),
        initial_states=("pending",),
        terminal_states=("confirmed", "cancelled"),
        transitions=[
            TransitionRule(from_state="pending", to_state="confirmed", action_name="confirm"),
            TransitionRule(from_state="pending", to_state="cancelled", action_name="cancel"),
        ],
    )
    app = AppIR(
        name="event_desk",
        description="Conference attendee desk and badge confirmation service.",
        domain_tags=("events", "badges"),
        tables=[tbl],
        state_machines=[sm],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(name="list_attendees", kind="list_paginated", table="attendees"),
            EndpointIR(name="get_attendee", kind="get_by_id", table="attendees"),
            EndpointIR(
                name="confirm_attendee",
                kind="state_transition",
                table="attendees",
                state_machine="attendee_lifecycle",
                action_name="confirm",
            ),
        ],
    )
    return WorldIR(
        world_id="event_desk_w",
        domain="event_registration",
        domain_tags=("events", "registrations"),
        world_now=now,
        owner_profile=OwnerProfileIR(
            name="Jordan Mercer",
            email=owner,
            handle="jmercer",
            role="Event Coordinator",
            timezone="UTC",
        ),
        response_dialect="paginated_items_has_more",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style=naming_style,  # type: ignore[arg-type]
        id_style="prefixed",
        apps=[app],
    )


def _make_person_plan() -> TaskPlanIR:
    return TaskPlanIR(
        plan_id="event_confirm_plan",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("event_desk",),
        target_table="attendees",
        target_pk="att_0001",
        summary_goal="Confirm the pending badge registration in event desk.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="event_desk"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="event_desk", endpoint="list_attendees", params={"out_var": "rows"}
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                params={"in_var": "rows", "where": {"attendee_id": "att_0001"}, "out_var": "picked"},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="event_desk",
                endpoint="confirm_attendee",
                params={"in_var": "picked", "row_arg_map": {"attendee_id": "attendee_id"}, "out_var": "mut_res"},
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}, depends_on=("s4",)),
        ],
    )


def _make_nonperson_plans_world(*, naming_style: str = "snake_case") -> WorldIR:
    owner = "hana.fujimoto@cedarworks.net"
    now = "2026-05-10T12:00:00+00:00"
    created = "2026-05-01T09:00:00+00:00"
    updated = "2026-05-05T09:00:00+00:00"
    tbl = TableIR(
        name="service_plans",
        primary_key="plan_code",
        owner_column="owner_email",
        columns=[
            ColumnIR(name="plan_code", col_type="str"),
            ColumnIR(name="name", col_type="str"),
            ColumnIR(name="monthly_fee", col_type="float"),
            ColumnIR(name="status", col_type="enum", enum_values=("active", "paused", "retired")),
            ColumnIR(name="created_at", col_type="datetime"),
            ColumnIR(name="updated_at", col_type="datetime"),
            ColumnIR(name="owner_email", col_type="str"),
        ],
        seed_rows=[
            {
                "plan_code": "prepaid-alpha",
                "name": "Prepaid Plan",
                "monthly_fee": 45.0,
                "status": "active",
                "created_at": created,
                "updated_at": updated,
                "owner_email": owner,
            },
            {
                "plan_code": "meter-beta",
                "name": "Metered Tier",
                "monthly_fee": 90.0,
                "status": "active",
                "created_at": created,
                "updated_at": updated,
                "owner_email": owner,
            },
            {
                "plan_code": "flex-gamma",
                "name": "Flex Bundle",
                "monthly_fee": 60.0,
                "status": "paused",
                "created_at": created,
                "updated_at": updated,
                "owner_email": owner,
            },
        ],
    )
    sm = StateMachineIR(
        name="plan_lifecycle",
        table="service_plans",
        status_column="status",
        states=("active", "paused", "retired"),
        initial_states=("active", "paused"),
        terminal_states=("retired",),
        transitions=[TransitionRule(from_state="active", to_state="retired", action_name="retire")],
    )
    app = AppIR(
        name="plan_hub",
        description="Subscription and utility plan catalog service.",
        domain_tags=("plans", "billing"),
        tables=[tbl],
        state_machines=[sm],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(name="list_plans", kind="list_paginated", table="service_plans"),
            EndpointIR(
                name="retire_plan",
                kind="state_transition",
                table="service_plans",
                state_machine="plan_lifecycle",
                action_name="retire",
            ),
        ],
    )
    return WorldIR(
        world_id="plan_hub_w",
        domain="plan_catalog",
        domain_tags=("plans",),
        world_now=now,
        owner_profile=OwnerProfileIR(
            name="Hana Fujimoto",
            email=owner,
            handle="hfujimoto",
            role="Plan Administrator",
            timezone="UTC",
        ),
        response_dialect="paginated_items_has_more",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style=naming_style,  # type: ignore[arg-type]
        id_style="slug",
        apps=[app],
    )


def _make_nonperson_plans_plan() -> TaskPlanIR:
    return TaskPlanIR(
        plan_id="retire_prepaid_plan",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("plan_hub",),
        target_table="service_plans",
        target_pk="prepaid-alpha",
        summary_goal="Retire the active subscription option in plan hub.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="plan_hub"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="plan_hub", endpoint="list_plans", params={"out_var": "plans"}
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                params={"in_var": "plans", "where": {"plan_code": "prepaid-alpha"}, "out_var": "picked"},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="plan_hub",
                endpoint="retire_plan",
                params={"in_var": "picked", "row_arg_map": {"plan_code": "plan_code"}, "out_var": "mut_res"},
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}, depends_on=("s4",)),
        ],
    )


def _make_temporal_probe_world(*, dt_cols: list[str], camel_case: bool) -> tuple[WorldIR, TaskPlanIR]:
    owner = "tariq.bennett@meadowhub.io"
    now = "2026-06-15T10:00:00+00:00"
    past = "2026-06-10T09:00:00+00:00"
    future = "2026-06-20T09:00:00+00:00"
    pk_col = "taskId" if camel_case else "task_id"
    owner_col = "ownerEmail" if camel_case else "owner_email"
    cols = [
        ColumnIR(name=pk_col, col_type="str"),
        ColumnIR(name="title", col_type="str"),
        *(ColumnIR(name=dc, col_type="datetime") for dc in dt_cols),
        ColumnIR(name=owner_col, col_type="str"),
    ]
    row1: dict[str, str] = {pk_col: "tsk-101", "title": "Inspect east turbine", owner_col: owner}
    row2: dict[str, str] = {pk_col: "tsk-102", "title": "Calibrate north sensor", owner_col: owner}
    for dc in dt_cols:
        is_audit = dc.lower() in {
            "created_at",
            "updated_at",
            "createdat",
            "updatedat",
            "created_time",
            "updated_time",
            "createdtime",
            "updatedtime",
        }
        row1[dc] = past if is_audit else future
        row2[dc] = past if is_audit else future
    tbl = TableIR(name="jobs", primary_key=pk_col, owner_column=owner_col, columns=cols, seed_rows=[row1, row2])
    app = AppIR(
        name="field_ops",
        description="Field job scheduling.",
        tables=[tbl],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(name="list_jobs", kind="list_paginated", table="jobs"),
            EndpointIR(
                name="update_job",
                kind="update",
                table="jobs",
                writable_fields=("title", *dt_cols),
            ),
        ],
    )
    world = WorldIR(
        world_id="field_ops_w",
        domain="field_operations",
        world_now=now,
        owner_profile=OwnerProfileIR(
            name="Tariq Bennett", email=owner, handle="tbennett", role="Dispatcher", timezone="UTC"
        ),
        response_dialect="paginated_items_has_more",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="camelCase" if camel_case else "snake_case",
        id_style="prefixed",
        apps=[app],
    )
    plan = TaskPlanIR(
        plan_id="update_field_job",
        archetype="W5_temporal_arithmetic"
        if any("schedul" in d.lower() for d in dt_cols)
        else "W1_multi_hop_join_mutate",
        primary_apps=("field_ops",),
        target_table="jobs",
        target_pk="tsk-101",
        summary_goal="Update job tsk-101 title to 'Inspect south turbine' in field ops.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="field_ops"),
            PlanStepIR(step_id="s2", op="scan_all", app="field_ops", endpoint="list_jobs", params={"out_var": "jobs"}),
            PlanStepIR(
                step_id="s3",
                op="filter",
                params={"in_var": "jobs", "where": {pk_col: "tsk-101"}, "out_var": "picked"},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="field_ops",
                endpoint="update_job",
                params={
                    "in_var": "picked",
                    "row_arg_map": {pk_col: pk_col},
                    "static_args": {"title": "Inspect south turbine"},
                    "out_var": "mut_res",
                },
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}, depends_on=("s4",)),
        ],
    )
    return world, plan


def test_make_sibling_pk_formats_and_zero_banned_suffixes() -> None:
    int_tbl = TableIR(name="orders", primary_key="order_id", columns=[ColumnIR(name="order_id", col_type="int")])
    assert _make_sibling_pk(int_tbl, {1, 2, 102}, seed=5) == 103

    str_tbl = TableIR(name="orders", primary_key="order_id", columns=[ColumnIR(name="order_id", col_type="str")])
    for existing, pattern in (
        ({"ord_3002", "ord_3003"}, r"^ord_\d{4}$"),
        ({"le_0002"}, r"^le_\d{4}$"),
        ({"hold-3001"}, r"^hold-\d{4}$"),
        ({"doc-0002"}, r"^doc-\d{4}$"),
        ({"PO401"}, r"^PO\d{3}$"),
        ({"north-hub"}, r"^north-hub-(?:east|north|west|south|2|b|v2|main|ext)$"),
        ({"alpha_route"}, r"^alpha_route-(?:east|north|west|south|2|b|v2|main|ext)$"),
    ):
        for seed in range(12):
            sib = _make_sibling_pk(str_tbl, existing, seed=seed)
            assert sib not in existing
            assert isinstance(sib, str)
            assert not _BANNED_SUFFIX_RE.search(sib), f"Banned suffix emitted for {existing}: {sib!r}"
            assert re.match(pattern, sib), f"Unexpected sibling PK format for {existing}: {sib!r}"

    # Verify fallback when every slug suffix already exists never uses -alt/-dup/-decoy/-fake/-control/-test
    crowded = {
        "north-hub",
        *(f"north-hub{s}" for s in ("-east", "-north", "-west", "-south", "-2", "-b", "-v2", "-main", "-ext")),
    }
    fb = _make_sibling_pk(str_tbl, crowded, seed=3)
    assert fb == "north-hub-3"
    assert not _BANNED_SUFFIX_RE.search(fb)


def test_ensure_negative_control_sibling_neutral_person_and_record_labels() -> None:
    person_w = _make_person_world()
    person_tbl = person_w.apps[0].tables[0]
    person_tbl.seed_rows = [dict(person_tbl.seed_rows[0])]  # force single initial state row
    unchanged: list[str] = []
    _ensure_negative_control_sibling(
        person_w,
        "event_desk",
        person_tbl,
        dict(person_tbl.seed_rows[0]),
        "event_desk",
        person_w.apps[0].endpoints[3],
        is_readonly=False,
        op_set=set(),
        seed=11,
        unchanged_rows=unchanged,
    )
    assert len(person_tbl.seed_rows) == 2
    sib_person_lbl = person_tbl.seed_rows[1]["buyer_name"]
    assert sib_person_lbl != person_tbl.seed_rows[0]["buyer_name"]
    for forbidden in ("Secondary Control", "Control", "Decoy", "Dummy", "Alt", "Lin", "Rivera"):
        assert forbidden.lower() not in sib_person_lbl.lower()

    # Record-label world in reference suite (logistics_w4_reconcile__c3_s228 previously produced "Secondary Control SHP-18")
    tasks = compile_reference_suite(seed=42, split="train_synth")
    c3_task = next(t for t in tasks if t.task_id == "logistics_w4_reconcile__c3_s228")
    routes_tbl = next(
        t for a in c3_task.world_ir.apps if a.name == "freight_routes" for t in a.tables if t.name == "shipments"
    )
    route_names = [r["route_name"] for r in routes_tbl.seed_rows]
    assert len(route_names) >= 3
    for rn in route_names:
        for forbidden in ("Secondary Control", "Control", "Decoy", "Dummy", "Alt"):
            assert forbidden.lower() not in rn.lower()


def test_u1_entity_collision_pools_and_seed_flipping() -> None:
    base_desk = compile_task_plan(
        hydrate_db_prose_6b(build_deskops_studio_world(), OfflineTemplateLLM()),
        TaskPlanIR(
            plan_id="u1_rec_probe",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=("desk_procure",),
            target_table="purchase_orders",
            target_pk="PO-401",
            summary_goal="Cancel the open Dell Monitor purchase order in desk procure.",
            steps=[
                PlanStepIR(step_id="s1", op="login", app="desk_procure"),
                PlanStepIR(
                    step_id="s2", op="scan_all", app="desk_procure", endpoint="list_pos", params={"out_var": "pos"}
                ),
                PlanStepIR(
                    step_id="s3",
                    op="filter",
                    params={"in_var": "pos", "where": {"po_id": "PO-401"}, "out_var": "picked"},
                    depends_on=("s2",),
                ),
                PlanStepIR(
                    step_id="s4",
                    op="mutate",
                    app="desk_procure",
                    endpoint="cancel_po",
                    params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}},
                    depends_on=("s3",),
                ),
                PlanStepIR(step_id="s5", op="complete", params={"answer": None}, depends_on=("s4",)),
            ],
        ),
    )

    winning_tags_rec: list[str] = []
    for seed in range(12):
        cand = _finalize_with_offline_llm(apply_perturbations(base_desk, ("U1_db_entity_collision",), seed=seed))
        assert "Priority Batch" not in cand.k_allowed[0].answer
        assert "Standard Archive" not in cand.k_allowed[0].answer
        assert "Priority Batch" not in cand.forbidden_leak_tokens
        assert "Standard Archive" not in cand.forbidden_leak_tokens
        win_tag, sib_tag = cand.forbidden_leak_tokens[0], cand.forbidden_leak_tokens[1]
        assert win_tag != sib_tag
        assert win_tag in cand.k_allowed[0].answer
        assert win_tag.lower() in cand.k_allowed[0].match_keywords
        assert sib_tag.lower() in cand.k_allowed[0].match_keywords
        assert run_proof_gate(cand).passed
        assert lint_compiled_task(cand, rerun_oracle=True).ok
        winning_tags_rec.append(win_tag)
    assert len(set(winning_tags_rec)) >= 6
    # Winner vs sibling flipping when world_lexicon provides qualifier_pairs
    lex_desk_world = base_desk.world_ir.model_copy(
        update={
            "world_lexicon": WorldLexiconIR(
                qualifier_pairs=[
                    ("West Wing", "East Wing"),
                    ("Main", "Annex"),
                    ("Building A", "Building B"),
                    ("North Bay", "South Bay"),
                ]
            )
        }
    )
    lex_base_desk = dataclasses.replace(base_desk, world_ir=lex_desk_world)
    t_s0 = apply_perturbations(lex_base_desk, ("U1_db_entity_collision",), seed=0)
    t_s4 = apply_perturbations(lex_base_desk, ("U1_db_entity_collision",), seed=4)
    assert t_s0.forbidden_leak_tokens[0] == t_s4.forbidden_leak_tokens[1]
    assert t_s0.forbidden_leak_tokens[1] == t_s4.forbidden_leak_tokens[0]

    base_person = compile_task_plan(_make_person_world(), _make_person_plan())
    win_tags_person: list[str] = []
    for seed in range(6):
        cand = _finalize_with_offline_llm(apply_perturbations(base_person, ("U1_db_entity_collision",), seed=seed))
        assert cand.forbidden_leak_tokens[0] != cand.forbidden_leak_tokens[1]
        assert cand.forbidden_leak_tokens[0].isascii()
        assert run_proof_gate(cand).passed
        assert lint_compiled_task(cand, rerun_oracle=True).ok
        win_tags_person.append(cand.forbidden_leak_tokens[0])
    assert len(set(win_tags_person)) >= 4


def test_u2_partial_ref_non_person_person_flipping_and_prompt_gate() -> None:
    # 1. Non-person domain column (name="Prepaid Plan"): never emits "Prepaid Lin" or "Prepaid Rivera"
    base_plan = compile_task_plan(_make_nonperson_plans_world(), _make_nonperson_plans_plan())
    non_person_wins: list[str] = []
    for seed in range(12):
        cand = _finalize_with_offline_llm(apply_perturbations(base_plan, ("U2_cross_app_partial_ref",), seed=seed))
        assert "Prepaid" in cand.coarse_prompt.required_verbatim_tokens
        assert "prepaid" in cand.prompt.lower()
        for val in (cand.prompt, cand.k_allowed[0].question, cand.k_allowed[0].answer, *cand.forbidden_leak_tokens):
            assert not re.search(r"\b(?:Lin|Rivera)\b", val), f"Unexpected person surname in non-person U2: {val!r}"
        assert run_proof_gate(cand).passed
        assert lint_compiled_task(cand, rerun_oracle=True).ok
        non_person_wins.append(cand.forbidden_leak_tokens[0])
    assert len(set(non_person_wins)) >= 6
    # Same pair flips winner vs sibling when world_lexicon supplies qualifier_pairs
    lex_plan_world = base_plan.world_ir.model_copy(
        update={
            "world_lexicon": WorldLexiconIR(
                qualifier_pairs=[
                    ("Core", "Partner"),
                    ("Direct", "Channel"),
                    ("Primary", "Regional"),
                    ("North", "South"),
                ]
            )
        }
    )
    lex_base_plan = dataclasses.replace(base_plan, world_ir=lex_plan_world)
    u2_s0 = apply_perturbations(lex_base_plan, ("U2_cross_app_partial_ref",), seed=0)
    u2_s4 = apply_perturbations(lex_base_plan, ("U2_cross_app_partial_ref",), seed=4)
    assert u2_s0.forbidden_leak_tokens[0] == u2_s4.forbidden_leak_tokens[1]
    assert u2_s0.forbidden_leak_tokens[1] == u2_s4.forbidden_leak_tokens[0]

    # 2. Person label column (buyer_name="Elena Foster"): uses neutral surname pairs, never Lin/Rivera
    base_person = compile_task_plan(_make_person_world(), _make_person_plan())
    person_wins: list[str] = []
    for seed in range(12):
        cand = _finalize_with_offline_llm(apply_perturbations(base_person, ("U2_cross_app_partial_ref",), seed=seed))
        assert "Elena" in cand.coarse_prompt.required_verbatim_tokens
        assert "elena" in cand.prompt.lower()
        for val in (cand.k_allowed[0].question, cand.k_allowed[0].answer, *cand.forbidden_leak_tokens):
            assert not re.search(r"\b(?:Lin|Rivera)\b", val)
        assert run_proof_gate(cand).passed
        assert lint_compiled_task(cand, rerun_oracle=True).ok
        person_wins.append(cand.forbidden_leak_tokens[0])
    assert len(set(person_wins)) >= 4

    # 3. Call 6A dropping-LLM repair restores U2 partial_token when omitted
    raw_u2 = apply_perturbations(base_plan, ("U2_cross_app_partial_ref",), seed=3)

    class _DroppingU2LLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            del system, user, json_mode
            return json.dumps({"prompt": "Retire the active subscription option in plan hub."})

    repaired_prompt = write_prompt_6a(raw_u2.coarse_prompt, _DroppingU2LLM())
    assert "prepaid" in repaired_prompt.lower()
    repaired_task = raw_u2.model_copy(
        update={
            "prompt": repaired_prompt,
            "k_allowed": phrase_knowledge_6c(repaired_prompt, {}, raw_u2.k_allowed, OfflineTemplateLLM()),
        }
    )
    assert lint_compiled_task(repaired_task, rerun_oracle=True).ok

    # 4. Broadened match_patterns accept record / entry / account / option / item phrasings in WorldRuntime
    u2_fin = _finalize_with_offline_llm(raw_u2)
    for phrase in ("record", "entry", "account", "option", "item"):
        rt = WorldRuntime(u2_fin)
        try:
            res = rt.execute(f"print(apis.supervisor.ask_user('Which {phrase} applies here?'))")
            assert res.ask_user_events[0].out_of_scope is False, f"U2 pattern rejected phrasing with {phrase!r}"
            assert u2_fin.k_allowed[0].item_id in res.ask_user_events[0].matched_item_ids
        finally:
            rt.close()


def test_f4_capability_pivot_naming_styles_and_templates() -> None:
    base_snake = compile_task_plan(
        _make_nonperson_plans_world(naming_style="snake_case"), _make_nonperson_plans_plan()
    )
    base_camel = compile_task_plan(_make_nonperson_plans_world(naming_style="camelCase"), _make_nonperson_plans_plan())

    prompts_seen: set[str] = set()
    eps_snake: set[str] = set()
    for seed in range(10):
        cand_s = _finalize_with_offline_llm(
            apply_perturbations(base_snake, ("F4_missing_api_capability_pivot",), seed=seed)
        )
        ep_s = str(cand_s.perturbation.params["missing_capability"])
        assert "_" in ep_s
        assert "bulk_auto_" not in ep_s and "bulk_auto_" not in cand_s.prompt
        assert ep_s not in cand_s.prompt
        assert "_" not in cand_s.coarse_prompt.required_verbatim_tokens[-1]
        assert "Try automated" not in cand_s.prompt
        assert run_proof_gate(cand_s).passed
        assert lint_compiled_task(cand_s, rerun_oracle=True).ok
        eps_snake.add(ep_s)
        prompts_seen.add(cand_s.prompt)

        cand_c = _finalize_with_offline_llm(
            apply_perturbations(base_camel, ("F4_missing_api_capability_pivot",), seed=seed)
        )
        ep_c = str(cand_c.perturbation.params["missing_capability"])
        assert "_" not in ep_c and any(ch.isupper() for ch in ep_c)
        assert "bulk_auto_" not in ep_c and "bulk_auto_" not in cand_c.prompt
        assert "_" not in cand_c.coarse_prompt.required_verbatim_tokens[-1]
        assert run_proof_gate(cand_c).passed
        assert lint_compiled_task(cand_c, rerun_oracle=True).ok

    assert len(eps_snake) >= 6
    assert len(prompts_seen) >= 4


def test_f3_excludes_all_audit_timestamps_case_insensitively() -> None:
    for camel, audit_cols in (
        (True, ["createdAt", "updatedAt", "createdTime", "updatedTime"]),
        (False, ["created_at", "updated_at", "created_time", "updated_time"]),
    ):
        w, plan = _make_temporal_probe_world(dt_cols=audit_cols, camel_case=camel)
        base = compile_task_plan(w, plan)
        issues = check_perturbation_compatibility(["F3_temporal_or_stock_violation"], base)
        assert issues and "non-audit datetime or stock" in issues[0]
        with pytest.raises(PerturbationConflictError):
            apply_perturbations(base, ["F3_temporal_or_stock_violation"], seed=0)

    # When camelCase world includes mutable scheduledAt alongside createdAt/updatedAt, F3 chooses scheduledAt
    w_sched, plan_sched = _make_temporal_probe_world(
        dt_cols=["createdAt", "updatedAt", "scheduledAt"], camel_case=True
    )
    base_sched = compile_task_plan(w_sched, plan_sched)
    assert check_perturbation_compatibility(["F3_temporal_or_stock_violation"], base_sched) == []
    f3_task = _finalize_with_offline_llm(apply_perturbations(base_sched, ["F3_temporal_or_stock_violation"], seed=2))
    assert "scheduledAt" in f3_task.perturbation.affected_fields
    assert "createdAt" not in f3_task.perturbation.affected_fields
    assert "updatedAt" not in f3_task.perturbation.affected_fields
    assert run_proof_gate(f3_task).passed
    assert lint_compiled_task(f3_task, rerun_oracle=True).ok


def test_reference_suite_zero_purpose_leaks_and_passes_linter() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    assert len(tasks) == 13
    for task in tasks:
        assert run_proof_gate(task).passed, f"ProofGate failed on {task.task_id}"
        rep = lint_compiled_task(task, rerun_oracle=True)
        assert rep.ok, f"LeakLinter failed on {task.task_id}: {rep.issues}"

        texts = [
            task.prompt,
            *(k.question for k in (*task.k_allowed, *task.k_prohibited)),
            *(k.answer for k in (*task.k_allowed, *task.k_prohibited)),
        ]
        for txt in texts:
            for pat in _PURPOSE_MARKER_PATTERNS:
                assert not pat.search(txt), f"Purpose leak {pat.pattern!r} in {task.task_id}: {txt!r}"

        for app in task.world_ir.apps:
            for tbl in app.tables:
                for row in tbl.seed_rows:
                    for col, val in row.items():
                        if val is None:
                            continue
                        for pat in _PURPOSE_MARKER_PATTERNS:
                            assert not pat.search(str(val)), (
                                f"DB leak {pat.pattern!r} in {task.task_id} {app.name}.{tbl.name}.{col}={val!r}"
                            )

        if "U2_cross_app_partial_ref" in task.perturbation.ops:
            assert "cardiology" in task.prompt.lower()
            for tok in task.forbidden_leak_tokens:
                assert not re.search(r"\b(?:Lin|Rivera)\b", tok)


def test_leak_linter_hard_gates_db_prompt_and_u2() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    clean_task = next(t for t in tasks if t.perturbation.ops == ())
    u2_task = next(t for t in tasks if "U2_cross_app_partial_ref" in t.perturbation.ops)

    # Benign token containing "pert_" inside an English word ("expert_review") must NOT trigger DB_PURPOSE_LEAK
    benign_task = clean_task.model_copy(deep=True)
    benign_task.world_ir.apps[0].tables[0].seed_rows[0]["notes"] = "expert_review completed"
    assert lint_compiled_task(benign_task, rerun_oracle=False).ok

    # All 11 purpose markers rejected cleanly in DB seed_rows and task.prompt
    leaked_values = (
        "PO-901-alt2",
        "Secondary Control entry",
        "Item (Priority Batch)",
        "Item (Standard Archive)",
        "bulk_auto_orders",
        "auto-generated note",
        "decoy item",
        "dummy_row",
        "fake_target_id",
        "pert_label",
        "rec__twin_1",
    )
    for bad_val in leaked_values:
        db_bad = clean_task.model_copy(deep=True)
        tbl0 = db_bad.world_ir.apps[0].tables[0]
        tbl0.seed_rows[0][tbl0.primary_key] = bad_val
        rep_db = lint_compiled_task(db_bad, rerun_oracle=False)
        assert not rep_db.ok and any(i.code == "DB_PURPOSE_LEAK" for i in rep_db.issues), (
            f"Missing DB_PURPOSE_LEAK for {bad_val!r}"
        )

        p_bad = clean_task.model_copy(update={"prompt": f"{clean_task.prompt} Note: {bad_val}."})
        rep_p = lint_compiled_task(p_bad, rerun_oracle=False)
        assert not rep_p.ok and any(i.code == "PROMPT_PURPOSE_LEAK" for i in rep_p.issues), (
            f"Missing PROMPT_PURPOSE_LEAK for {bad_val!r}"
        )

    # U2_MISSING_PARTIAL_REF triggers independently even if required_verbatim_tokens is empty
    u2_dropped = u2_task.model_copy(
        update={
            "prompt": "Find scheduled visits missing a reminder notification and cancel the unconfirmed visit.",
            "coarse_prompt": u2_task.coarse_prompt.model_copy(update={"required_verbatim_tokens": ()}),
        }
    )
    rep_u2 = lint_compiled_task(u2_dropped, rerun_oracle=False)
    assert not rep_u2.ok and any(i.code == "U2_MISSING_PARTIAL_REF" for i in rep_u2.issues)

    # ensure_required_verbatim_tokens_in_prompt restores omitted tokens safely
    restored = ensure_required_verbatim_tokens_in_prompt(u2_dropped.prompt, ("cardiology",))
    assert "cardiology" in restored.lower()


def test_llm_prompts_and_prose_include_meta_phrase_hygiene_rules() -> None:
    assert "auto-generated" in llm_codegen._WORLD_IR_SYSTEM_MSG.lower()
    assert "auto-generated" in llm_codegen._TASK_PLAN_SYSTEM_MSG.lower()

    probe_llm = OfflineTemplateLLM()
    w = build_deskops_studio_world()
    hydrate_db_prose_6b(w, probe_llm)
    assert "auto-generated" in probe_llm.calls[0]["system"].lower()

    c_task = next(t for t in compile_reference_suite(seed=42, split="train_synth") if t.k_allowed)
    probe_llm.calls.clear()
    write_prompt_6a(c_task.coarse_prompt, probe_llm)
    assert "auto-generated" in probe_llm.calls[0]["system"].lower()

    probe_llm.calls.clear()
    phrase_knowledge_6c(c_task.prompt, {}, c_task.k_allowed, probe_llm)
    assert "auto-generated" in probe_llm.calls[0]["system"].lower()
