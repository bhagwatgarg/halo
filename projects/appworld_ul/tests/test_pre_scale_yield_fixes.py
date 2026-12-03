"""Regression tests for Pre-Scale Yield & Realism Fixes (5 bugs)."""

from __future__ import annotations

import io
import json
import re
import urllib.error
import urllib.request
from typing import Any

import pytest
from faker import Faker

from projects.appworld_ul.compiler.fake_data import (
    _clean_name_token,
    fake_person_name,
    fake_surname_pair,
)
from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.llm_codegen import (
    _WORLD_IR_SYSTEM_MSG,
    generate_world_ir,
    normalize_world_lexicon,
)
from projects.appworld_ul.compiler.perturbations import (
    _scrub_forbidden_tokens_from_goal,
    apply_perturbations,
)
from projects.appworld_ul.compiler.prose import (
    OfflineTemplateLLM,
    OpenAICompatibleLLM,
    hydrate_db_prose_6b,
)
from projects.appworld_ul.compiler.providers import should_failover_http
from projects.appworld_ul.compiler.row_expander import expand_world_rows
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
from projects.appworld_ul.tests.fixtures.reference_worlds import build_deskops_studio_world

_STANDALONE_PARTICLES: frozenset[str] = frozenset(
    {
        "van",
        "de",
        "von",
        "da",
        "del",
        "della",
        "der",
        "den",
        "la",
        "le",
        "di",
        "du",
        "dos",
        "das",
        "st",
        "san",
        "mc",
        "mac",
    }
)


def _build_pk_test_world(*, numeric_pk: bool) -> tuple[WorldIR, TaskPlanIR]:
    if numeric_pk:
        pk_col = "board_id"
        pk_type = "int"
        pks: tuple[Any, ...] = (1, 2, 4, 18)
        id_style = "numeric"
    else:
        pk_col = "jobId"
        pk_type = "str"
        pks = ("gear-set-02", "rs-1010", "drp-1001", "drp-1004")
        id_style = "slug"

    world = WorldIR(
        world_id="pk_scrub_numeric" if numeric_pk else "pk_scrub_slug",
        domain="workshop maintenance operations",
        domain_tags=["workshop", "maintenance"],
        world_now="2026-05-10T09:00:00+00:00",
        owner_profile=OwnerProfileIR(
            name="Morgan Patel",
            email="morgan.patel@crestline.org",
            handle="mpatel",
            role="Operations Lead",
            timezone="UTC",
        ),
        response_dialect="paginated_items_has_more",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case" if numeric_pk else "camelCase",
        id_style=id_style,
        apps=[
            AppIR(
                name="workshop_ops",
                description="Track maintenance boards and stock levels.",
                domain_tags=["workshop"],
                tables=[
                    TableIR(
                        name="boards",
                        primary_key=pk_col,
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name=pk_col, col_type=pk_type),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="status", col_type="enum", enum_values=["open", "approved", "closed"]),
                            ColumnIR(name="stockQty", col_type="int"),
                            ColumnIR(name="due_at", col_type="datetime"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                pk_col: pks[0],
                                "title": "Turbine Alignment",
                                "status": "open",
                                "stockQty": 12,
                                "due_at": "2026-05-18T10:00:00+00:00",
                                "owner_email": "morgan.patel@crestline.org",
                            },
                            {
                                pk_col: pks[1],
                                "title": "Bearing Inspection",
                                "status": "open",
                                "stockQty": 8,
                                "due_at": "2026-05-19T10:00:00+00:00",
                                "owner_email": "morgan.patel@crestline.org",
                            },
                            {
                                pk_col: pks[2],
                                "title": "Cooling Loop Check",
                                "status": "approved",
                                "stockQty": 15,
                                "due_at": "2026-05-20T10:00:00+00:00",
                                "owner_email": "morgan.patel@crestline.org",
                            },
                            {
                                pk_col: pks[3],
                                "title": "Pump Calibration",
                                "status": "open",
                                "stockQty": 5,
                                "due_at": "2026-05-21T10:00:00+00:00",
                                "owner_email": "morgan.patel@crestline.org",
                            },
                        ],
                    )
                ],
                state_machines=[
                    StateMachineIR(
                        name="board_sm",
                        table="boards",
                        status_column="status",
                        states=["open", "approved", "closed"],
                        initial_states=["open"],
                        terminal_states=["closed"],
                        transitions=[
                            TransitionRule(from_state="open", to_state="approved", action_name="approve"),
                            TransitionRule(from_state="approved", to_state="closed", action_name="close"),
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", table="", requires_auth=False),
                    EndpointIR(
                        name="list_boards",
                        kind="list_paginated",
                        table="boards",
                        filterable_columns=["status"],
                    ),
                    EndpointIR(name="get_board", kind="get_by_id", table="boards"),
                    EndpointIR(
                        name="update_board",
                        kind="update",
                        table="boards",
                        writable_fields=["stockQty", "due_at", "title"],
                    ),
                    EndpointIR(
                        name="transition_board",
                        kind="state_transition",
                        table="boards",
                        state_machine="board_sm",
                    ),
                ],
            )
        ],
    )
    goal = (
        f"Update board {pks[0]} (id {pks[0]}) to set stockQty to 20 before 2026-05-18T10:00:00+00:00."
        if numeric_pk
        else f"Update survey {pks[0]} (jobId {pks[0]}) to set stockQty to 20."
    )
    plan = TaskPlanIR(
        plan_id=f"plan_{world.world_id}",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("workshop_ops",),
        target_table="boards",
        target_pk=str(pks[0]),
        summary_goal=goal,
        steps=[
            PlanStepIR(step_id="s1", op="login", app="workshop_ops"),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app="workshop_ops",
                endpoint="list_boards",
                params={"out_var": "rows"},
                depends_on=("s1",),
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                params={"in_var": "rows", "out_var": "picked", "where": {pk_col: pks[0]}},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="workshop_ops",
                endpoint="update_board",
                params={
                    "in_var": "picked",
                    "row_arg_map": {pk_col: pk_col},
                    "static_args": {"stockQty": 20},
                    "out_var": "res",
                },
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None, "status": "success"}, depends_on=("s4",)),
        ],
    )
    return world, plan


# ---------------------------------------------------------------------------
# Bug 1: U1/U2/F1/F5 goal_action PK Leak
# ---------------------------------------------------------------------------


def test_bug1_scrub_helper_prefixed_slug_and_numeric_pks() -> None:
    world_num, _ = _build_pk_test_world(numeric_pk=True)
    world_slug, _ = _build_pk_test_world(numeric_pk=False)

    slug_cleaned = _scrub_forbidden_tokens_from_goal(
        "Approve survey rs-1010 (jobId gear-set-02) and (drp-1001) and set stockQty to 20.",
        ("gear-set-02", "rs-1010", "drp-1001"),
        world=world_slug,
        table_name="boards",
        pk_col="jobId",
        protected_literals=("20",),
    )
    for leaked in ("gear-set-02", "rs-1010", "drp-1001"):
        assert leaked not in slug_cleaned
    assert "stockQty to 20" in slug_cleaned

    num_cleaned = _scrub_forbidden_tokens_from_goal(
        "Update board 1, milestone 2, audit 4, record 18, unit #1 (id 2) with stock=2 and stockQty to 20 on 2026-05-18T10:00:00+00:00.",
        ("1", "2", "4", "18"),
        world=world_num,
        table_name="boards",
        pk_col="board_id",
        protected_literals=("2", "20"),
    )
    assert "board 1" not in num_cleaned
    assert "milestone 2" not in num_cleaned
    assert "audit 4" not in num_cleaned
    assert "record 18" not in num_cleaned
    assert "unit #1" not in num_cleaned
    assert "(id 2)" not in num_cleaned
    assert "stock=2" in num_cleaned
    assert "stockQty to 20" in num_cleaned
    assert "2026-05-18T10:00:00+00:00" in num_cleaned


@pytest.mark.parametrize("numeric_pk", [False, True])
@pytest.mark.parametrize(
    "ops",
    [
        ("U1_db_entity_collision",),
        ("U2_cross_app_partial_ref",),
        ("F1_bad_target_api_error",),
        ("U1_db_entity_collision", "F5_true_abort"),
        ("F5_true_abort",),
    ],
)
def test_bug1_goal_action_pk_leak_lint_clean(numeric_pk: bool, ops: tuple[str, ...]) -> None:
    world, plan = _build_pk_test_world(numeric_pk=numeric_pk)
    base = compile_task_plan(world, plan)
    # Also simulate a base task where the target PK was placed in required_verbatim_tokens
    base.coarse_prompt = base.coarse_prompt.model_copy(
        update={"required_verbatim_tokens": (*base.coarse_prompt.required_verbatim_tokens, str(plan.target_pk))}
    )
    compiled = apply_perturbations(base, list(ops), seed=11)

    report = lint_compiled_task(compiled, rerun_oracle=True)
    leak_issues = [i for i in report.issues if i.code == "PROMPT_LEAKS_K_OR_WINNING_ATTR"]
    assert not leak_issues, f"Unexpected PK leak for numeric_pk={numeric_pk}, ops={ops}: {leak_issues}"
    assert report.ok, f"Lint failed for numeric_pk={numeric_pk}, ops={ops}: {report.issues}"
    if "F5_true_abort" not in ops:
        assert "20" in compiled.prompt


# ---------------------------------------------------------------------------
# Bug 2: HTTP 529 System is overloaded Retry & Failover
# ---------------------------------------------------------------------------


def _make_529_error(url: str = "https://example.invalid/v1/chat/completions") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url=url,
        code=529,
        msg="System is overloaded",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b'{"error": {"message": "System is overloaded"}}'),
    )


class _FakeHTTPResponse:
    def __init__(self, body: dict[str, Any]) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_bug2_http_529_should_failover_and_transient_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    assert should_failover_http(529, "System is overloaded") is True
    assert should_failover_http(500, "Backend is temporarily overloaded") is True

    calls: list[str] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
        calls.append(req.full_url)
        if len(calls) == 1:
            raise _make_529_error(req.full_url)
        return _FakeHTTPResponse(
            {
                "choices": [{"message": {"content": "ok-after-retry"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr("projects.appworld_ul.compiler.prose.time.sleep", lambda _s: None)

    llm = OpenAICompatibleLLM(
        base_url="https://primary.invalid/v1",
        model="primary-model",
        api_key="test-key",
        provider="nebius",
        max_retries=2,
    )
    out = llm.complete(system="sys", user="hello")
    assert out == "ok-after-retry"
    assert len(calls) == 2
    assert llm.provider == "nebius"


def test_bug2_http_529_persistent_activates_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0) -> _FakeHTTPResponse:
        calls.append(req.full_url)
        if "primary.invalid" in req.full_url:
            raise _make_529_error(req.full_url)
        return _FakeHTTPResponse(
            {
                "choices": [{"message": {"content": "ok-from-fallback"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr("projects.appworld_ul.compiler.prose.time.sleep", lambda _s: None)

    llm = OpenAICompatibleLLM(
        base_url="https://primary.invalid/v1",
        model="primary-model",
        api_key="primary-key",
        provider="nebius",
        fallback_provider="openrouter",
        max_retries=2,
    )

    fallback_used = False

    def _fake_activate_fallback(*, reason: str = "") -> bool:
        nonlocal fallback_used
        if fallback_used:
            return False
        fallback_used = True
        llm.provider = "openrouter"
        llm.base_url = "https://fallback.invalid/v1"
        llm.model = "fallback-model"
        llm.api_key = "fallback-key"
        return True

    monkeypatch.setattr(llm, "_activate_fallback", _fake_activate_fallback)

    out = llm.complete(system="sys", user="hello")
    assert out == "ok-from-fallback"
    assert llm.provider == "openrouter"
    assert sum("primary.invalid" in u for u in calls) == 3  # attempts 0, 1, 2
    assert sum("fallback.invalid" in u for u in calls) == 1


# ---------------------------------------------------------------------------
# Bug 3: Compound / Multi-Word Surname Particle Split
# ---------------------------------------------------------------------------


def test_bug3_compound_surname_particles_never_standalone() -> None:
    assert _clean_name_token("van Dijk", skip_particles=True) == "Dijk"
    assert _clean_name_token("van den Berg", skip_particles=True) == "Berg"
    assert _clean_name_token("de Vries", skip_particles=True) == "Vries"
    assert _clean_name_token("da Silva", skip_particles=True) == "Silva"
    assert _clean_name_token("dos Santos", skip_particles=True) == "Santos"
    assert _clean_name_token("von der Heide", skip_particles=True) == "Heide"
    assert _clean_name_token("van", skip_particles=True) == ""

    # Explicitly exercise particle-heavy locales directly
    for locale in ("nl_NL", "de_DE", "fr_FR", "pt_BR"):
        fk = Faker(locale)
        fk.seed_instance(12345)
        for _ in range(60):
            tok = _clean_name_token(fk.last_name(), skip_particles=True)
            assert tok.lower() not in _STANDALONE_PARTICLES, f"Particle surname {tok!r} in {locale}"

    # 240+ generated full names across all locales
    for seed in range(240):
        full = fake_person_name(seed)
        parts = full.split()
        assert len(parts) == 2
        assert parts[1].lower() not in _STANDALONE_PARTICLES, f"Particle surname in {full!r} (seed={seed})"

    # 100 generated surname pairs
    for seed in range(100):
        s1, s2 = fake_surname_pair(seed)
        assert s1.lower() not in _STANDALONE_PARTICLES, f"Particle surname {s1!r} (seed={seed})"
        assert s2.lower() not in _STANDALONE_PARTICLES, f"Particle surname {s2!r} (seed={seed})"


# ---------------------------------------------------------------------------
# Bug 4: Titles Stamped Into *_code Columns
# ---------------------------------------------------------------------------


def test_bug4_code_columns_preserve_short_code_shapes() -> None:
    world = WorldIR(
        world_id="code_cols_test",
        domain="fleet and facility dispatch",
        domain_tags=["fleet", "facility"],
        world_now="2026-05-10T09:00:00+00:00",
        owner_profile=OwnerProfileIR(
            name="Morgan Patel",
            email="morgan.patel@crestline.org",
            handle="mpatel",
            role="Dispatch Lead",
            timezone="UTC",
        ),
        response_dialect="paginated_items_has_more",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        world_lexicon=WorldLexiconIR(
            record_titles=[
                "Quarterly Fleet Maintenance Review",
                "Emergency Facility Safety Audit",
                "Regional Storage Inventory Rollup",
            ],
            row_modifiers=["East Dock", "West Wing", "Night Crew"],
        ),
        apps=[
            AppIR(
                name="fleet_ops",
                description="Manage bikes, vans, zones, closets, and shifts.",
                domain_tags=["fleet"],
                tables=[
                    TableIR(
                        name="assets",
                        primary_key="asset_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="asset_id", col_type="str"),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="bike_code", col_type="str"),
                            ColumnIR(name="van_code", col_type="str"),
                            ColumnIR(name="zoneCode", col_type="str"),
                            ColumnIR(name="closetCode", col_type="str"),
                            ColumnIR(name="shiftCode", col_type="str"),
                            ColumnIR(name="lot_code", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "asset_id": "AST-101",
                                "title": "Cargo Cruiser",
                                "bike_code": "BK-4471",
                                "van_code": "VAN-07",
                                "zoneCode": "L3-LOBBY",
                                "closetCode": "CL-B2",
                                "shiftCode": "NIGHT-A",
                                "lot_code": "",
                                "owner_email": "morgan.patel@crestline.org",
                            },
                            {
                                "asset_id": "AST-102",
                                "title": "Step-Through Commuter",
                                "bike_code": "BK-4472",
                                "van_code": "VAN-08",
                                "zoneCode": "L4-EAST",
                                "closetCode": "CL-C3",
                                "shiftCode": "DAY-B",
                                "lot_code": "",
                                "owner_email": "morgan.patel@crestline.org",
                            },
                            {
                                "asset_id": "AST-103",
                                "title": "Utility E-Bike",
                                "bike_code": "BK-4473",
                                "van_code": "VAN-09",
                                "zoneCode": "L5-WEST",
                                "closetCode": "CL-D4",
                                "shiftCode": "SWING-C",
                                "lot_code": "",
                                "owner_email": "morgan.patel@crestline.org",
                            },
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", table="", requires_auth=False),
                    EndpointIR(name="list_assets", kind="list_paginated", table="assets"),
                    EndpointIR(name="get_asset", kind="get_by_id", table="assets"),
                ],
            )
        ],
    )

    orig_pks = {r["asset_id"] for r in world.apps[0].tables[0].seed_rows}
    expanded = expand_world_rows(world, target_rows_range=(12, 12), seed=7, validate=True)
    rows = expanded.apps[0].tables[0].seed_rows
    assert len(rows) == 12
    added = [r for r in rows if r["asset_id"] not in orig_pks]

    for col_name, pattern in (
        ("bike_code", r"^BK-\d{4}$"),
        ("van_code", r"^VAN-\d{2,}$"),
        ("zoneCode", r"^L\d+-[A-Z0-9]+$"),
        ("closetCode", r"^CL-[A-Z]\d$"),
        ("shiftCode", r"^(?:NIGHT|DAY|SWING)-[A-Z]\d?$"),
        ("lot_code", r"^[A-Z]{2}-\d{3,}$"),
    ):
        vals = [str(r[col_name]) for r in added]
        for v in vals:
            assert " " not in v, f"Multi-word title stamped into {col_name}: {v!r}"
            assert "(" not in v and ")" not in v, f"Parenthetical tag stamped into {col_name}: {v!r}"
            assert re.match(pattern, v), f"{col_name} value {v!r} does not match expected code shape {pattern}"
        assert len(set(vals)) == len(vals), f"Expanded {col_name} values should be unique: {vals}"


# ---------------------------------------------------------------------------
# Bug 5: Status Words in qualifier_pairs + Confirmation Clause Variety
# ---------------------------------------------------------------------------


def test_bug5_qualifier_pairs_filters_status_words_and_sm_states() -> None:
    assert "NEVER workflow or state-machine statuses" in _WORLD_IR_SYSTEM_MSG

    normalized = normalize_world_lexicon(
        {
            "record_titles": ["Dock Manifest"],
            "row_modifiers": ["North Bay"],
            "qualifier_pairs": [
                ["Open", "Closed"],
                ["Queued", "Dispatched"],
                ["In Progress", "Completed"],
                ["Draft", "Approved"],
                ["Pending Review", "Verified"],
                ["Quarantined", "Released"],
                ["East Dock", "West Dock"],
                ["Commercial", "Residential"],
                ["Morning Crew", "Night Crew"],
            ],
            "missing_capabilities": ["bulk_export"],
        },
        forbidden_statuses={"quarantined", "released"},
    )
    assert normalized["qualifier_pairs"] == [
        ("East Dock", "West Dock"),
        ("Commercial", "Residential"),
        ("Morning Crew", "Night Crew"),
    ]

    # End-to-end Call 1 normalization with world StateMachineIR states
    base_world = build_deskops_studio_world()
    raw_world = base_world.model_dump()
    raw_world["world_lexicon"] = {
        "record_titles": ["Vendor Invoice"],
        "row_modifiers": ["East Wing"],
        "qualifier_pairs": [
            ["Draft", "Submitted"],
            ["Cancelled", "Approved"],
            ["East Wing", "West Wing"],
        ],
        "missing_capabilities": ["batch_sync"],
    }

    class _MockCall1LLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            return json.dumps(raw_world)

    parsed = generate_world_ir(
        _MockCall1LLM(),  # type: ignore[arg-type]
        domain_hint="deskops",
        enforce_app_count=False,
        run_runtime_smoke=False,
        max_attempts=1,
    )
    assert parsed.world_lexicon.qualifier_pairs == [("East Wing", "West Wing")]


def test_bug5_confirmation_clause_variety_and_linter_pass() -> None:
    world = hydrate_db_prose_6b(build_deskops_studio_world(), OfflineTemplateLLM())
    plan = TaskPlanIR(
        plan_id="plan_conf_variety",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Approve the pending vendor purchase order.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app="desk_procure",
                endpoint="list_pos",
                params={"out_var": "rows"},
                depends_on=("s1",),
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                params={"in_var": "rows", "out_var": "picked", "where": {"po_id": "PO-401"}},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="desk_procure",
                endpoint="approve_po",
                params={
                    "in_var": "picked",
                    "row_arg_map": {"po_id": "po_id"},
                    "static_args": {},
                    "out_var": "res",
                },
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None, "status": "success"}, depends_on=("s4",)),
        ],
    )
    base = compile_task_plan(world, plan)

    for op in (
        "C1_conditional_trigger_positive",
        "C2_selective_n_candidates",
        "C3_cross_app_discrepancy",
    ):
        clauses: set[str] = set()
        for seed in range(12):
            task = apply_perturbations(base, [op], seed=seed)
            assert task.coarse_prompt.required_verbatim_clauses
            clauses.add(task.coarse_prompt.required_verbatim_clauses[-1])
            if seed < 6:
                rep = lint_compiled_task(task, rerun_oracle=True)
                assert rep.ok, f"{op} seed={seed} failed lint: {rep.issues}"
        assert len(clauses) >= 5, f"Expected >= 5 distinct confirmation templates for {op}, got {len(clauses)}"

    # C1 and C0 must remain 100% blind/identical for the same seed
    for seed in range(6):
        c1 = apply_perturbations(base, ["C1_conditional_trigger_positive"], seed=seed)
        c0 = apply_perturbations(base, ["C0_negative_control"], seed=seed)
        assert c1.coarse_prompt.required_verbatim_clauses == c0.coarse_prompt.required_verbatim_clauses
