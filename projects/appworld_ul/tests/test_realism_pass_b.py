"""Pass B realism & anti-shortcut overhaul tests ($0 offline, zero network)."""

from __future__ import annotations

import inspect
import json
from typing import Any

import pytest

try:
    import pyarrow as pa  # type: ignore[import-not-found]
except ImportError:
    pa = None

from projects.appworld_ul.compiler.axes import get_region_specs
from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.llm_codegen import (
    _WORLD_IR_SYSTEM_MSG,
    _coarse_prompt_signature,
    generate_world_ir,
    generate_world_persona,
)
from projects.appworld_ul.compiler.perturbations import (
    apply_perturbations,
    build_counterfactual_twins,
    build_natural_target_hints,
)
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import (
    OfflineTemplateLLM,
    _preserves_k_answer_contract,
    hydrate_db_prose_6b,
    phrase_knowledge_6c,
    render_constraint_intents_offline,
    write_prompt_6a,
)
from projects.appworld_ul.compiler.providers import resolve_provider_config
from projects.appworld_ul.compiler.runtime import compiled_spec_to_perturbed_task_spec
from projects.appworld_ul.compiler.schema import (
    AppIR,
    CoarsePromptSpec,
    ColumnIR,
    EndpointIR,
    OwnerProfileIR,
    PlanStepIR,
    TableIR,
    TaskPlanIR,
    WorldIR,
    WorldPersonaCard,
)
from projects.appworld_ul.compiler.workflows import compile_task_plan
from projects.appworld_ul.scripts.eval_dataset_diversity import (
    evaluate_dataset_diversity,
    format_markdown_report,
)
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec
from projects.appworld_ul.user_sim.simulator import OpenAICompatibleUserBackend


def _make_two_app_world() -> tuple[WorldIR, TaskPlanIR]:
    """Build a compact 2-app world with cross-app FK & numeric metrics for C2/C3/hints tests."""
    world = WorldIR(
        world_id="pass_b_two_app",
        domain="warehouse_procurement",
        world_now="2025-05-12T10:00:00+00:00",
        owner_profile=OwnerProfileIR(
            name="Mina Patel",
            email="mina.patel@example.org",
            handle="mpatel",
            role="Logistics Coordinator",
            timezone="UTC",
        ),
        response_dialect="status_data_envelope",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        persona_card=WorldPersonaCard(
            backstory="Operations lead juggling vendor shipments in Chicago.",
            setting_kind="work",
            occupation="Logistics Coordinator",
            region="us",
            city="Chicago",
            currency="USD",
            unit_system="imperial",
            date_style="MM/DD/YYYY",
            B_persona=1,
            length_style="short_note",
            reference_style="casual_shorthand",
            date_ref_style="relative_human",
            writing_polish="clean_standard",
            attitude="matter_of_fact",
            turn2_style="brief_busy",
        ),
        apps=[
            AppIR(
                name="ledger_ops",
                description="Ledger accounts",
                tables=[
                    TableIR(
                        name="budgets",
                        primary_key="budget_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="budget_id", col_type="str"),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="allocated_amount", col_type="float"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "budget_id": "BG-101",
                                "title": "Packaging Reserve",
                                "allocated_amount": 250.0,
                                "owner_email": "mina.patel@example.org",
                            },
                            {
                                "budget_id": "BG-102",
                                "title": "Cold Chain Reserve",
                                "allocated_amount": 400.0,
                                "owner_email": "mina.patel@example.org",
                            },
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", requires_auth=False),
                    EndpointIR(name="list_budgets", kind="list_paginated", table="budgets"),
                ],
            ),
            AppIR(
                name="dock_orders",
                description="Warehouse orders",
                tables=[
                    TableIR(
                        name="shipments",
                        primary_key="shipment_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="shipment_id", col_type="str"),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="budget_id", col_type="str", foreign_key="ledger_ops.budgets.budget_id"),
                            ColumnIR(name="cost_total", col_type="float"),
                            ColumnIR(name="status", col_type="enum", enum_values=("pending", "approved", "cancelled")),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "shipment_id": "SHP-401",
                                "title": "Pallet Restock Alpha",
                                "budget_id": "BG-101",
                                "cost_total": 180.0,
                                "status": "pending",
                                "owner_email": "mina.patel@example.org",
                            },
                            {
                                "shipment_id": "SHP-402",
                                "title": "Valve Kit Beta",
                                "budget_id": "BG-102",
                                "cost_total": 90.0,
                                "status": "pending",
                                "owner_email": "mina.patel@example.org",
                            },
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", requires_auth=False),
                    EndpointIR(name="list_shipments", kind="list_paginated", table="shipments"),
                    EndpointIR(
                        name="approve_shipment",
                        kind="update",
                        table="shipments",
                        required_fields=("shipment_id", "status"),
                        writable_fields=("status",),
                    ),
                ],
            ),
        ],
    )
    plan = TaskPlanIR(
        plan_id="pass_b_approve_shp",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("dock_orders", "ledger_ops"),
        target_table="shipments",
        target_pk="SHP-401",
        summary_goal="Approve shipment SHP-401 before 2025-05-13T14:30:00+00:00.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="dock_orders"),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="dock_orders",
                endpoint="approve_shipment",
                params={"static_args": {"shipment_id": "SHP-401", "status": "approved"}},
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
        ],
    )
    return world, plan


def test_6a_signature_blindness_and_omits_robotic_clauses_for_live_llm() -> None:
    assert list(inspect.signature(write_prompt_6a).parameters.keys()) == ["coarse_prompt", "llm"]

    world, plan = _make_two_app_world()
    base = compile_task_plan(world, plan)
    u3 = apply_perturbations(base, ("U3_missing_implicit_constraint",), seed=7)
    assert any(i.get("kind") == "implicit_filter_criteria" for i in u3.coarse_prompt.constraint_intents)
    assert "Apply the coordinator's active filtering criteria." not in u3.prompt

    # Live (non-OfflineTemplateLLM) client must NOT receive required_verbatim_clauses or leak tokens.
    live_payloads: list[dict[str, Any]] = []

    class _SpyLiveLLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            del system, json_mode
            payload = json.loads(user)
            live_payloads.append(payload)
            return json.dumps(
                {
                    "prompt": "Can you approve Pallet Restock Alpha (status 'approved') using our current cost total filter?"
                }
            )

    written = write_prompt_6a(u3.coarse_prompt, _SpyLiveLLM())
    assert len(live_payloads) == 1
    p0 = live_payloads[0]
    assert "required_verbatim_clauses" not in p0
    assert "required_verbatim_clauses" not in p0["coarse_prompt"]
    assert p0["constraint_intents"] == u3.coarse_prompt.constraint_intents
    assert p0["persona_context"] == u3.coarse_prompt.persona_context
    raw_user_str = json.dumps(p0)
    for leak in u3.forbidden_leak_tokens:
        if leak and leak not in u3.coarse_prompt.required_verbatim_tokens:
            assert leak not in raw_user_str
    assert "approved" in written

    # OfflineTemplateLLM still works in 1 call.
    off = OfflineTemplateLLM()
    written_off = write_prompt_6a(u3.coarse_prompt, off)
    assert len(off.calls) == 1
    assert "Approve" in written_off
    assert "cost total" in written_off


def test_6a_single_live_repair_retry_and_post_retry_fallback() -> None:
    coarse = CoarsePromptSpec(
        task_id="repair_test",
        world_id="w_repair",
        archetype="W6_container_lifecycle",
        owner_name="Mina",
        goal_action="Save the shipping checklist into the vault.",
        required_write_literals=(("path", "/notes/dock.txt"), ("content", "Seal verified")),
        required_verbatim_tokens=("150",),
        constraint_intents=[
            {
                "kind": "confirm_if_metric_gte",
                "metric_label": "cost total",
                "pk_label": "shipment id",
                "comparator": ">=",
                "threshold": "150",
            }
        ],
        persona_context={"owner_name": "Mina", "length_style": "short_note", "attitude": "matter_of_fact"},
    )

    # Case 1: Call 1 drops write literal + threshold; Call 2 weaves them naturally -> 2 calls, zero robotic glue.
    seen_stages: list[str] = []

    class _RepairingLLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            del system, json_mode
            payload = json.loads(user)
            seen_stages.append(str(payload.get("stage")))
            if len(seen_stages) == 1:
                return json.dumps({"prompt": "Please save the shipping checklist into the vault."})
            return json.dumps(
                {
                    "prompt": (
                        "Please save 'Seal verified' at /notes/dock.txt in the vault, and double-check with me "
                        "first if the cost total is at least 150."
                    )
                }
            )

    repaired = write_prompt_6a(coarse, _RepairingLLM())
    assert seen_stages == ["6A_PROMPT_WRITER", "6A_PROMPT_WRITER_REPAIR"]
    assert "/notes/dock.txt" in repaired
    assert "Seal verified" in repaired
    assert "at least 150" in repaired
    assert "Reference:" not in repaired
    assert "Use path '" not in repaired

    # Case 2: Call 2 still drops everything -> deterministic fallback restores required literals & tokens.
    drop_calls = 0

    class _AlwaysDroppingLLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            nonlocal drop_calls
            del system, user, json_mode
            drop_calls += 1
            return json.dumps({"prompt": "Save the checklist in the vault."})

    fallback_prompt = write_prompt_6a(coarse, _AlwaysDroppingLLM())
    assert drop_calls == 2
    assert "/notes/dock.txt" in fallback_prompt
    assert "Seal verified" in fallback_prompt
    assert "150" in fallback_prompt


def test_natural_target_hints_and_c1_c0_twin_parity() -> None:
    world, plan = _make_two_app_world()
    p_tbl = world.apps[1].tables[0]
    tgt_row = p_tbl.seed_rows[0]

    # 1. casual_shorthand + relative_human date (tomorrow at 14:30)
    hints_casual = build_natural_target_hints(
        world=world,
        p_app="dock_orders",
        p_tbl=p_tbl,
        target_pks=["SHP-401"],
        target_row=tgt_row,
        ops=(),
        persona_context={"reference_style": "casual_shorthand", "date_ref_style": "relative_human"},
        goal_action="Approve shipment SHP-401 before 2025-05-13T14:30:00+00:00.",
        required_verbatim_tokens=(),
        required_write_literals=(("status", "approved"),),
        forbidden_leak_tokens=(),
    )
    assert hints_casual["preferred_entity_ref"] == "shipment 401"
    assert hints_casual["replace_raw_pk"] == "SHP-401"
    assert hints_casual["relative_date_hints"] == [
        {"iso": "2025-05-13T14:30:00+00:00", "human_hint": "tomorrow at 14:30"}
    ]

    # 2. name_or_description + protected write literal date must NOT be relativized
    hints_name = build_natural_target_hints(
        world=world,
        p_app="dock_orders",
        p_tbl=p_tbl,
        target_pks=["SHP-401"],
        target_row=tgt_row,
        ops=(),
        persona_context={"reference_style": "name_or_description", "date_ref_style": "relative_human"},
        goal_action="Approve shipment SHP-401 before 2025-05-13T14:30:00+00:00.",
        required_verbatim_tokens=(),
        required_write_literals=(("due_at", "2025-05-13T14:30:00+00:00"),),
        forbidden_leak_tokens=(),
    )
    assert hints_name["preferred_entity_ref"] == "Pallet Restock Alpha"
    assert "relative_date_hints" not in hints_name

    # 3. Skipped on U1/U2/F1/C2/CASCADE
    for skip_op in (
        "U1_db_entity_collision",
        "U2_cross_app_partial_ref",
        "F1_bad_target_api_error",
        "C2_selective_n_candidates",
        "CASCADE_user_mistake",
    ):
        skipped = build_natural_target_hints(
            world=world,
            p_app="dock_orders",
            p_tbl=p_tbl,
            target_pks=["SHP-401"],
            target_row=tgt_row,
            ops=(skip_op,),  # type: ignore[arg-type]
            persona_context={"reference_style": "casual_shorthand", "date_ref_style": "exact_date"},
            goal_action="Approve shipment SHP-401.",
            required_verbatim_tokens=(),
            required_write_literals=(),
            forbidden_leak_tokens=(),
        )
        assert "preferred_entity_ref" not in skipped

    # 4. C1/C0 twins stay 100% identical across persona_context, constraint_intents, natural_target_hints, signature
    base = compile_task_plan(world, plan)
    c1, c0 = build_counterfactual_twins(base, seed=4)
    assert c1.coarse_prompt.persona_context == c0.coarse_prompt.persona_context
    assert c1.coarse_prompt.constraint_intents == c0.coarse_prompt.constraint_intents
    assert c1.coarse_prompt.natural_target_hints == c0.coarse_prompt.natural_target_hints
    assert c1.coarse_prompt.required_verbatim_clauses == c0.coarse_prompt.required_verbatim_clauses
    assert c1.coarse_prompt.required_verbatim_tokens == c0.coarse_prompt.required_verbatim_tokens
    assert _coarse_prompt_signature(c1) == _coarse_prompt_signature(c0)
    # Raw snake_case column names must NOT be forced into required_verbatim_tokens
    assert "shipment_id" not in c1.coarse_prompt.required_verbatim_tokens
    assert "cost_total" not in c1.coarse_prompt.required_verbatim_tokens


def test_6c_persona_voice_and_oracle_safety_validator() -> None:
    # Direct validator checks
    assert _preserves_k_answer_contract(
        "Use Pallet Restock Alpha (SHP-401), not Valve Kit Beta (SHP-402).",
        "Go with SHP-401 (Pallet Restock Alpha), skip SHP-402.",
    )
    # Rejects swapped sibling order (SHP-402 before SHP-401)
    assert not _preserves_k_answer_contract(
        "Use Pallet Restock Alpha (SHP-401), not Valve Kit Beta (SHP-402).",
        "Skip SHP-402 and go with SHP-401 instead.",
    )
    # U3 cap preservation
    assert _preserves_k_answer_contract("Only include records with cost_total <= 200.", "Keep it to 200 or under.")
    assert not _preserves_k_answer_contract("Only include records with cost_total <= 200.", "Keep it to 250 or under.")
    # Rejects IR jargon
    assert not _preserves_k_answer_contract("Yes, proceed with SHP-401.", "ALLOWED_Q: proceed with SHP-401.")

    world, plan = _make_two_app_world()
    base = compile_task_plan(world, plan)
    u1 = apply_perturbations(base, ("U1_db_entity_collision",), seed=3)
    k0 = u1.k_allowed[0]
    captured: list[dict[str, Any]] = []

    class _Persona6CLLM:
        def __init__(self, bad_rewrite: bool) -> None:
            self.bad_rewrite = bad_rewrite

        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            del system, json_mode
            payload = json.loads(user)
            captured.append(payload)
            if self.bad_rewrite:
                ans = f"Not {u1.forbidden_leak_tokens[-1]}, use SHP-401."
            else:
                ans = "Go with SHP-401 — that's the one I meant."
            return json.dumps({"items": [{"item_id": k0.item_id, "question": k0.question, "answer": ans}]})

    # Good rewrite is accepted and passes linter + oracle rerun
    phrased_ok = phrase_knowledge_6c(
        u1.prompt,
        {"expect_zero_mutations": False, "expect_infeasible_report": False},
        u1.k_allowed,
        _Persona6CLLM(bad_rewrite=False),
        persona_card=world.persona_card,
    )
    assert captured and captured[0]["persona_voice"]["turn2_style"] == "brief_busy"
    assert phrased_ok[0].answer == "Go with SHP-401 — that's the one I meant."
    assert lint_compiled_task(u1.model_copy(update={"k_allowed": phrased_ok}), rerun_oracle=True).ok

    # Bad rewrite (sibling before chosen ID) cleanly falls back to original answer
    phrased_fb = phrase_knowledge_6c(
        u1.prompt,
        {"expect_zero_mutations": False, "expect_infeasible_report": False},
        u1.k_allowed,
        _Persona6CLLM(bad_rewrite=True),
        persona_card=world.persona_card,
    )
    assert phrased_fb[0].answer == k0.answer


def test_usersim_persona_wiring_and_pyarrow_roundtrip() -> None:
    world, plan = _make_two_app_world()
    base = compile_task_plan(world, plan)
    task = apply_perturbations(base, ("C1_conditional_trigger_positive",), seed=2)
    ptask = compiled_spec_to_perturbed_task_spec(task)
    assert ptask.user_persona["owner_name"] == "Mina Patel"
    assert ptask.user_persona["occupation"] == "Logistics Coordinator"
    assert ptask.user_persona["turn2_style"]

    backend = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:1/v1", model="dummy-local")
    msgs = backend._build_messages("Should I confirm approving SHP-401?", ptask)
    assert "USER_PERSONA:" in msgs[0]["content"]
    assert "Mina Patel" in msgs[0]["content"]
    assert "Logistics Coordinator" in msgs[0]["content"]

    # PyArrow round-trip with BOTH non-empty and empty user_persona (zero empty-struct errors!)
    empty_ptask = PerturbedTaskSpec(
        task_id="empty_persona_task",
        base_task_id="base_empty",
        scenario_id="sc_empty",
        split="train_synth",
        category="normal",
        sub_categories=("normal",),
        original_instruction="Do the task.",
        perturbed_instruction="Do the task.",
        user_persona={},
    )
    rows = [ptask.to_dict(arrow_safe=True), empty_ptask.to_dict(arrow_safe=True)]
    assert "user_persona" not in rows[0] and "user_persona" not in rows[1]
    assert rows[0]["user_persona_json"] != ""
    assert rows[1]["user_persona_json"] == ""

    def _assert_no_empty_dicts(obj: Any) -> None:
        if isinstance(obj, dict):
            assert obj != {}, "arrow_safe=True must never emit empty struct dicts {}"
            for v in obj.values():
                _assert_no_empty_dicts(v)
        elif isinstance(obj, list):
            for item in obj:
                _assert_no_empty_dicts(item)

    _assert_no_empty_dicts(rows)
    if pa is not None:
        table = pa.Table.from_pylist(rows)
        reloaded = [PerturbedTaskSpec.from_dict(r) for r in table.to_pylist()]
    else:
        reloaded = [PerturbedTaskSpec.from_dict(r) for r in rows]
    assert reloaded[0].user_persona["owner_name"] == "Mina Patel"
    assert reloaded[1].user_persona == {}


def test_clean_negative_control_parity_c2_and_c3_pass_proof_gate_and_linter() -> None:
    world, plan = _make_two_app_world()
    base = compile_task_plan(world, plan)

    clean_c2 = apply_perturbations(base, (), seed=0, op_params={"parity_control": "c2"})
    assert clean_c2.category == "normal"
    assert clean_c2.k_allowed == []
    assert clean_c2.perturbation.params["parity_control"] == "c2_negative_control"
    assert any(i.get("kind") == "selective_candidates" for i in clean_c2.coarse_prompt.constraint_intents)
    assert len(clean_c2.k_prohibited) == 1
    pg_c2 = run_proof_gate(clean_c2)
    assert pg_c2.passed, pg_c2.failures
    assert pg_c2.sandboxes["sandbox_4_autonomous"].passed
    assert lint_compiled_task(clean_c2, rerun_oracle=True).ok

    clean_c3 = apply_perturbations(base, (), seed=1, op_params={"parity_control": "c3"})
    assert clean_c3.category == "normal"
    assert clean_c3.k_allowed == []
    assert clean_c3.perturbation.params["parity_control"] == "c3_negative_control"
    assert any(i.get("kind") == "cross_app_discrepancy" for i in clean_c3.coarse_prompt.constraint_intents)
    assert len(clean_c3.k_prohibited) == 1
    # Figures across apps must genuinely match after C3 negative control!
    bg_row = next(r for r in clean_c3.world_ir.apps[0].tables[0].seed_rows if r["budget_id"] == "BG-101")
    shp_row = next(r for r in clean_c3.world_ir.apps[1].tables[0].seed_rows if r["shipment_id"] == "SHP-401")
    assert bg_row["allocated_amount"] == pytest.approx(shp_row["cost_total"])
    pg_c3 = run_proof_gate(clean_c3)
    assert pg_c3.passed, pg_c3.failures
    assert pg_c3.sandboxes["sandbox_4_autonomous"].passed
    assert lint_compiled_task(clean_c3, rerun_oracle=True).ok

    clean_plain = apply_perturbations(base, (), seed=2)
    assert clean_plain.perturbation.params.get("parity_control") is None
    assert clean_plain.k_prohibited == []
    assert run_proof_gate(clean_plain).passed


def test_linter_natural_english_comparators_and_diversity_telemetry() -> None:
    world, plan = _make_two_app_world()
    base = compile_task_plan(world, plan)
    c1 = apply_perturbations(base, ("C1_conditional_trigger_positive",), seed=5)
    thresh = c1.coarse_prompt.constraint_intents[0]["threshold"]

    # Natural English comparators must pass lint
    for phrase in (f"at least {thresh}", f"{thresh} or more"):
        nat = c1.model_copy(
            update={
                "prompt": (
                    f"Approve shipment SHP-401 (set status to 'approved') before 2025-05-13T14:30:00+00:00. "
                    f"If the cost total is {phrase}, check with me first."
                )
            }
        )
        rep = lint_compiled_task(nat, rerun_oracle=False)
        assert rep.ok, rep.issues

    # Dropped comparator or threshold must fail with DROPPED_VERBATIM_TOKEN
    bad_comp = c1.model_copy(
        update={"prompt": f"Approve shipment SHP-401 (status 'approved'). Note the number {thresh} and check with me."}
    )
    rep_bad = lint_compiled_task(bad_comp, rerun_oracle=False)
    assert any(i.code == "DROPPED_VERBATIM_TOKEN" for i in rep_bad.issues)

    # Diversity telemetry reports clean_parity_controls, constraint_intents_share, robotic_glue_hits
    clean_c2 = apply_perturbations(base, (), seed=0, op_params={"parity_control": "c2"})
    clean_c3 = apply_perturbations(base, (), seed=1, op_params={"parity_control": "c3"})
    clean_plain = apply_perturbations(base, (), seed=2, op_params={"parity_control": "none"})
    report = evaluate_dataset_diversity([c1, clean_c2, clean_c3, clean_plain])
    assert report["structural_distributions"]["clean_parity_controls"] == {
        "c2_negative_control": 1,
        "c3_negative_control": 1,
        "plain_clean": 1,
    }
    assert report["structural_distributions"]["constraint_intents_share"] == pytest.approx(0.75)
    assert report["text_distributions"]["robotic_glue_hits"] == 0
    md = format_markdown_report(report)
    assert "Prompt Realism Telemetry" in md
    assert "clean_parity_controls" in md


def test_reference_suite_and_f2_scope_diversification() -> None:
    suite = compile_reference_suite(seed=42)
    assert len(suite) >= 10
    for task in suite:
        rep = lint_compiled_task(task, rerun_oracle=True)
        assert rep.ok, f"{task.task_id} failed lint: {rep.issues}"

    w, _ = _make_two_app_world()
    plan = TaskPlanIR(
        plan_id="f2_div_plan",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("dock_orders",),
        target_table="shipments",
        target_pk="SHP-401",
        summary_goal="Approve the pending shipment.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="dock_orders"),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="dock_orders",
                endpoint="approve_shipment",
                params={"static_args": {"shipment_id": "SHP-401", "status": "approved"}},
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
        ],
    )
    base = compile_task_plan(w, plan)
    scopes: set[str] = set()
    for s in range(12):
        f2 = apply_perturbations(base, ("F2_wrong_timeframe_or_relocated",), seed=s)
        intent = next(i for i in f2.coarse_prompt.constraint_intents if i.get("kind") == "relocated_scope")
        scopes.add(intent["scope_name"])
        if s < 3:
            assert run_proof_gate(f2).passed
            assert lint_compiled_task(f2, rerun_oracle=True).ok
    assert len(scopes) >= 4
    # Offline renderer produces non-empty varied clauses
    assert render_constraint_intents_offline(
        [{"kind": "batch_unspecified_count", "entity_plural": "purchase orders"}], seed=0
    )


def test_world_ir_prompt_forbids_optional_key_and_strips_null_optional() -> None:
    assert "optional response_dialect" not in _WORLD_IR_SYSTEM_MSG
    assert "NEVER emit an 'optional' key" in _WORLD_IR_SYSTEM_MSG

    world, _ = _make_two_app_world()
    raw_world = world.model_dump(mode="json")
    for app_entry in raw_world["apps"]:
        app_entry["optional"] = None

    calls = 0

    class _OptionalNullLLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            nonlocal calls
            del system, user, json_mode
            calls += 1
            return json.dumps(raw_world)

    generated = generate_world_ir(
        _OptionalNullLLM(),
        domain_hint="warehouse_procurement",
        enforce_app_count=False,
        run_runtime_smoke=False,
        max_attempts=2,
        seed=11,
    )
    assert calls == 1
    assert len(generated.apps) == 2


def test_6b_prose_gen_budget_and_truncation_batch_splitting() -> None:
    assert resolve_provider_config("prose_gen").max_tokens >= 4096

    world, _ = _make_two_app_world()
    rows = [
        {
            "shipment_id": f"SHP-{500 + idx}",
            "title": f"Crate Dispatch {idx}",
            "budget_id": "BG-101",
            "cost_total": float(100 + idx * 10),
            "status": "pending",
            "owner_email": "mina.patel@example.org",
            "notes": "<FILL_PROSE>",
        }
        for idx in range(6)
    ]
    ship_tbl = (
        world.apps[1]
        .tables[0]
        .model_copy(
            update={
                "columns": [
                    *world.apps[1].tables[0].columns,
                    ColumnIR(name="notes", col_type="str"),
                ],
                "prose_columns": ("notes",),
                "prose_target_column": "notes",
                "seed_rows": rows,
            }
        )
    )
    prose_world = world.model_copy(
        update={
            "apps": [
                world.apps[0],
                world.apps[1].model_copy(update={"tables": [ship_tbl]}),
            ]
        }
    )

    # Untruncated path: strictly 1 call for the whole table
    untruncated_calls: list[int] = []

    class _SingleShot6BLLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            del system, json_mode
            payload = json.loads(user)
            untruncated_calls.append(len(payload["rows"]))
            return json.dumps(
                {
                    "entries": [
                        {"entry_id": r["entry_id"], "prose": f"Verified note for {r['pk']}."} for r in payload["rows"]
                    ]
                }
            )

    hydrated_one = hydrate_db_prose_6b(prose_world, _SingleShot6BLLM())
    assert untruncated_calls == [6]
    assert all(
        "<FILL_PROSE>" not in str(r["notes"]) and str(r["notes"]).startswith("Verified note")
        for r in hydrated_one.apps[1].tables[0].seed_rows
    )

    # Truncated path: recursively halves batch on length-truncation ValueError
    batch_sizes: list[int] = []

    class _Truncating6BLLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            del system, json_mode
            payload = json.loads(user)
            batch_rows = payload["rows"]
            batch_sizes.append(len(batch_rows))
            if len(batch_rows) > 2:
                raise ValueError("LLM output truncated (finish_reason='length', max_tokens=1024) in 6B_DB_HYDRATION")
            return json.dumps(
                {"entries": [{"entry_id": r["entry_id"], "prose": f"Compact note for {r['pk']}."} for r in batch_rows]}
            )

    hydrated_split = hydrate_db_prose_6b(prose_world, _Truncating6BLLM())
    assert batch_sizes[0] == 6
    assert len(batch_sizes) > 1
    assert all(
        "<FILL_PROSE>" not in str(r["notes"]) and str(r["notes"]).startswith("Compact note")
        for r in hydrated_split.apps[1].tables[0].seed_rows
    )


def test_world_persona_uses_grounded_region_cities_and_diverse_names() -> None:
    specs = get_region_specs()
    assert len(specs) == 18
    for code, spec in specs.items():
        assert 8 <= len(spec.cities) <= 10, f"region {code} expected 8-10 cities, got {len(spec.cities)}"

    names: set[str] = set()
    emails: set[str] = set()
    for seed in range(24):
        persona = generate_world_persona(seed, domain_hint=f"ops_domain_{seed}")
        card = persona["persona_card"]
        region_code = card["region"]
        assert card["city"] in specs[region_code].cities
        names.add(persona["owner_profile"]["name"])
        emails.add(persona["owner_profile"]["email"])

    assert len(names) >= 16
    assert len(emails) >= 20
