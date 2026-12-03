"""Pass B realism & anti-shortcut overhaul tests ($0 offline, zero network)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import pytest

try:
    import pyarrow as pa  # type: ignore[import-not-found]
except ImportError:
    pa = None

from projects.appworld_ul.compiler.axes import get_region_specs
from projects.appworld_ul.compiler.consistency import validate_world_ir
from projects.appworld_ul.compiler.decision_validator import OpenRouterDecisionValidator
from projects.appworld_ul.compiler.emitter import CompiledApiError, compile_world, is_api_error_result
from projects.appworld_ul.compiler.linter import LintReport, _check_locked_db_columns, lint_compiled_task
from projects.appworld_ul.compiler.llm_codegen import (
    _WORLD_IR_SYSTEM_MSG,
    _coarse_prompt_signature,
    generate_world_ir,
    generate_world_persona,
)
from projects.appworld_ul.compiler.perturbations import (
    _compute_scaled_threshold,
    _safe_scaled_threshold,
    apply_perturbations,
    build_counterfactual_twins,
    build_natural_target_hints,
    corrupt_identifier_realistic,
)
from projects.appworld_ul.compiler.pool import CompiledAppPool
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import (
    OfflineTemplateLLM,
    _find_missing_6a_requirements,
    _preserves_k_answer_contract,
    _strip_em_dashes,
    ensure_required_write_literals_in_prompt,
    format_human_datetime,
    hydrate_db_prose_6b,
    phrase_knowledge_6c,
    prompt_contains_write_literal,
    prompt_satisfies_schedule_intent,
    render_constraint_intents_offline,
    validate_and_repair_prompt_6a,
    write_prompt_6a,
)
from projects.appworld_ul.compiler.providers import CallBudgetTracker, resolve_provider_config
from projects.appworld_ul.compiler.runtime import compiled_spec_to_perturbed_task_spec
from projects.appworld_ul.compiler.schema import (
    AppIR,
    CoarsePromptSpec,
    CollectionMembershipSpec,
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
    _compute_target_page_distribution,
    evaluate_dataset_diversity,
    format_markdown_report,
)
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite
from projects.appworld_ul.user_sim.knowledge import ConfirmationRule, KnowledgeItem, PerturbedTaskSpec
from projects.appworld_ul.user_sim.simulator import DeterministicMockUserBackend, OpenAICompatibleUserBackend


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
    assert phrased_ok[0].answer == "Go with SHP-401, that's the one I meant."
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


def test_human_rounded_confirmation_thresholds_preserve_separation() -> None:
    # Large float range: raw midpoint ~11203.66 -> cleanly snaps to 11000.0
    tbl_large = TableIR(
        name="invoices",
        primary_key="inv_id",
        columns=[ColumnIR(name="inv_id", col_type="str"), ColumnIR(name="amount", col_type="float")],
        seed_rows=[
            {"inv_id": "INV-1", "amount": 5000.0},
            {"inv_id": "INV-2", "amount": 10000.0},
            {"inv_id": "INV-3", "amount": 17407.32},
        ],
    )
    t_large = _compute_scaled_threshold(tbl_large, "amount", tbl_large.seed_rows[2])
    assert t_large == 11000.0
    assert 5000.0 < t_large < 17407.32

    # Small float range: raw midpoint 1.31 between 1.0 and 1.62 -> snaps to 1.5
    tbl_small = TableIR(
        name="readings",
        primary_key="r_id",
        columns=[ColumnIR(name="r_id", col_type="str"), ColumnIR(name="score", col_type="float")],
        seed_rows=[
            {"r_id": "R-1", "score": 1.0},
            {"r_id": "R-2", "score": 1.2},
            {"r_id": "R-3", "score": 1.62},
        ],
    )
    t_small = _compute_scaled_threshold(tbl_small, "score", tbl_small.seed_rows[2])
    assert t_small == 1.5
    assert 1.0 < t_small < 1.62

    # Integer range: raw midpoint 1548 between 1200 and 1896 -> snaps to 1500.0
    tbl_int = TableIR(
        name="loads",
        primary_key="load_id",
        columns=[ColumnIR(name="load_id", col_type="str"), ColumnIR(name="weight_kg", col_type="int")],
        seed_rows=[
            {"load_id": "L-1", "weight_kg": 1200},
            {"load_id": "L-2", "weight_kg": 1400},
            {"load_id": "L-3", "weight_kg": 1896},
        ],
    )
    t_int = _compute_scaled_threshold(tbl_int, "weight_kg", tbl_int.seed_rows[2])
    assert t_int == 1500.0
    assert 1200 < t_int < 1896

    # Filter lower-bound respect via _safe_scaled_threshold + C1/C0 twin strict separation
    world, plan = _make_two_app_world()
    ship_app = world.apps[1]
    ship_tbl = ship_app.tables[0]
    first_pk = str(ship_tbl.seed_rows[0][ship_tbl.primary_key])
    plan_with_lb = plan.model_copy(
        update={
            "steps": [
                plan.steps[0],
                PlanStepIR(
                    step_id="s_flt",
                    op="filter",
                    params={"in_var": "rows", "out_var": "picked", "gte": {"cost_total": 160.0}},
                ),
                *plan.steps[1:],
            ]
        }
    )
    safe_t = _safe_scaled_threshold(ship_tbl, plan_with_lb, "cost_total", dict(ship_tbl.seed_rows[0]))
    assert safe_t > 160.0

    base_task = compile_task_plan(world, plan)
    c1_task, c0_task = build_counterfactual_twins(base_task, seed=5)
    c1_intent = next(i for i in c1_task.coarse_prompt.constraint_intents if i["kind"] == "confirm_if_metric_gte")
    c0_intent = next(i for i in c0_task.coarse_prompt.constraint_intents if i["kind"] == "confirm_if_metric_gte")
    assert c1_intent["threshold"] == c0_intent["threshold"]
    thresh_val = float(c1_intent["threshold"])
    c1_row = next(r for r in c1_task.world_ir.apps[1].tables[0].seed_rows if str(r[ship_tbl.primary_key]) == first_pk)
    c0_row = next(r for r in c0_task.world_ir.apps[1].tables[0].seed_rows if str(r[ship_tbl.primary_key]) == first_pk)
    assert float(c1_row["cost_total"]) >= thresh_val > float(c0_row["cost_total"])


def test_relative_and_human_date_hints_and_natural_f3_schedule_linting() -> None:
    assert format_human_datetime("2024-06-10T08:36:00-05:00", date_style="MM/DD/YYYY") == "June 10, 2024 at 8:36 AM"
    assert format_human_datetime("2024-06-10T08:36:00-05:00", date_style="DD/MM/YYYY") == "10 June 2024 at 08:36"
    assert format_human_datetime("2024-06-10", date_style="MM/DD/YYYY") == "June 10, 2024"

    world, _ = _make_two_app_world()
    # world.world_now is 2025-05-12T10:00:00+00:00
    goal_dates = (
        "Check items on 2025-05-12, 2025-05-13, 2025-05-14, 2025-05-11, 2025-05-10, "
        "and distant 2025-08-20T08:36:00-05:00."
    )
    ship_app = world.apps[1]
    ship_tbl = ship_app.tables[0]
    first_pk = str(ship_tbl.seed_rows[0][ship_tbl.primary_key])
    list_ep_name = next(ep.name for ep in ship_app.endpoints if ep.kind == "list_paginated")
    hints_rel = build_natural_target_hints(
        world=world,
        p_app=ship_app.name,
        p_tbl=ship_tbl,
        target_pks=(first_pk,),
        target_row=ship_tbl.seed_rows[0],
        ops=(),
        persona_context={"date_ref_style": "relative_human", "date_style": "MM/DD/YYYY"},
        goal_action=goal_dates,
        required_verbatim_tokens=(),
        required_write_literals=(),
        forbidden_leak_tokens=(),
    )
    rel_map = {h["iso"]: h["human_hint"] for h in hints_rel.get("relative_date_hints", [])}
    assert rel_map["2025-05-12"] == "today"
    assert rel_map["2025-05-13"] == "tomorrow"
    assert rel_map["2025-05-14"] == "day after tomorrow"
    assert rel_map["2025-05-11"] == "yesterday"
    assert rel_map["2025-05-10"] == "day before yesterday"
    human_map = {h["iso"]: h["human_hint"] for h in hints_rel.get("human_date_hints", [])}
    assert human_map["2025-08-20T08:36:00-05:00"] == "August 20, 2025 at 8:36 AM"

    hints_exact = build_natural_target_hints(
        world=world,
        p_app=ship_app.name,
        p_tbl=ship_tbl,
        target_pks=(first_pk,),
        target_row=ship_tbl.seed_rows[0],
        ops=(),
        persona_context={"date_ref_style": "exact_date", "date_style": "DD/MM/YYYY"},
        goal_action="Dispatch on 2025-05-13T14:15:00+00:00.",
        required_verbatim_tokens=(),
        required_write_literals=(),
        forbidden_leak_tokens=(),
    )
    assert "relative_date_hints" not in hints_exact
    assert hints_exact["human_date_hints"] == [
        {"iso": "2025-05-13T14:15:00+00:00", "human_hint": "13 May 2025 at 14:15"}
    ]

    # F3 datetime task passes linter with natural date ("5 days ago" or "May 7, 2025"), fails when date cue dropped
    sched_tbl = ship_tbl.model_copy(
        update={
            "columns": [*ship_tbl.columns, ColumnIR(name="scheduled_at", col_type="datetime")],
            "seed_rows": [
                {**r, "scheduled_at": f"2025-05-{15 + idx:02d}T09:00:00+00:00"}
                for idx, r in enumerate(ship_tbl.seed_rows)
            ],
        }
    )
    upd_ep = EndpointIR(
        name="update_shipment",
        kind="update",
        description="Update shipment",
        table=ship_tbl.name,
        writable_fields=("scheduled_at", "cost_total"),
    )
    f3_world = world.model_copy(
        update={
            "apps": [
                world.apps[0],
                ship_app.model_copy(update={"tables": [sched_tbl], "endpoints": [*ship_app.endpoints, upd_ep]}),
            ]
        }
    )
    f3_plan = TaskPlanIR(
        plan_id="f3_nat_date",
        archetype="W5_temporal_arithmetic",
        primary_apps=[ship_app.name],
        target_table=ship_tbl.name,
        target_pk=first_pk,
        summary_goal=f"Reschedule shipment {first_pk} to 2025-05-20T09:00:00+00:00.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app=ship_app.name, params={}),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app=ship_app.name,
                endpoint=list_ep_name,
                params={"out_var": "rows", "filter": {}},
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
                endpoint="update_shipment",
                params={
                    "in_var": "picked",
                    "row_arg_map": {ship_tbl.primary_key: ship_tbl.primary_key},
                    "static_args": {"scheduled_at": "2025-05-20T09:00:00+00:00"},
                    "out_var": "res",
                },
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None, "status": "success"}, depends_on=("s4",)),
        ],
    )
    f3_task = apply_perturbations(compile_task_plan(f3_world, f3_plan), ["F3_temporal_or_stock_violation"], seed=3)
    sched_intent = next(
        i for i in f3_task.coarse_prompt.constraint_intents if i["kind"] == "requested_schedule_or_qty"
    )
    assert sched_intent["is_schedule"] is True
    assert sched_intent["value"] not in f3_task.coarse_prompt.required_verbatim_tokens
    assert prompt_satisfies_schedule_intent(f"Reschedule shipment {first_pk} to 5 days ago.", sched_intent)
    assert prompt_satisfies_schedule_intent(
        f"Reschedule shipment {first_pk} to May 7, 2025 at 10:00 AM.", sched_intent
    )
    assert not prompt_satisfies_schedule_intent(f"Reschedule shipment {first_pk} soon.", sched_intent)

    for natural_prompt in (
        f"Please reschedule shipment {first_pk} to 5 days ago.",
        f"Please reschedule shipment {first_pk} to May 7, 2025 at 10:00 AM.",
    ):
        nat_task = f3_task.model_copy(update={"prompt": natural_prompt})
        rep = lint_compiled_task(nat_task, rerun_oracle=True)
        assert rep.ok, f"Expected natural F3 prompt to pass lint, got: {rep.issues}"

    dropped_task = f3_task.model_copy(update={"prompt": f"Please reschedule shipment {first_pk} soon."})
    dropped_rep = lint_compiled_task(dropped_task, rerun_oracle=True)
    assert any(i.code == "DROPPED_VERBATIM_TOKEN" for i in dropped_rep.issues)


def test_f1_bad_target_omits_redundant_pk_when_id_col_equals_pk() -> None:
    world, plan = _make_two_app_world()
    f1_task = apply_perturbations(compile_task_plan(world, plan), ["F1_bad_target_api_error"], seed=4)
    f1_kp = next(kp for kp in f1_task.k_allowed if kp.item_id.endswith("__f1"))
    assert plan.target_pk in f1_kp.answer
    assert f"({plan.target_pk})" not in f1_kp.answer


def test_generate_world_ir_work_uses_domain_native_role_while_personal_keeps_faker_job() -> None:
    base_world, _ = _make_two_app_world()
    base_dict = base_world.model_dump()

    work_persona = generate_world_persona(1, domain_hint="cold_store_export_inspection")
    work_persona["persona_card"]["setting_kind"] = "work"
    work_persona["persona_card"]["occupation"] = "Preschool Teacher"
    work_persona["owner_profile"]["role"] = "Preschool Teacher"

    class _DomainWorkLLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            del system, json_mode
            req = json.loads(user)
            wp = req["world_persona"]
            payload = dict(base_dict)
            payload["owner_profile"] = {**wp["owner_profile"], "role": "Cold-Store Quality Inspector"}
            payload["persona_card"] = {
                **wp["persona_card"],
                "occupation": "Cold-Store Quality Inspector",
                "backstory": "Manages export cold-store compliance checks.",
            }
            return json.dumps(payload)

    work_world = generate_world_ir(
        _DomainWorkLLM(),
        domain_hint="cold_store_export_inspection",
        enforce_app_count=False,
        run_runtime_smoke=False,
        persona=work_persona,
        seed=1,
    )
    assert work_world.persona_card is not None
    assert work_world.persona_card.occupation == "Cold-Store Quality Inspector"
    assert work_world.owner_profile.role == "Cold-Store Quality Inspector"

    personal_persona = generate_world_persona(2, domain_hint="home_budgeting")
    personal_persona["persona_card"]["setting_kind"] = "personal"
    personal_persona["persona_card"]["occupation"] = "Ceramicist"
    personal_persona["owner_profile"]["role"] = "Ceramicist"

    personal_world = generate_world_ir(
        _DomainWorkLLM(),
        domain_hint="home_budgeting",
        enforce_app_count=False,
        run_runtime_smoke=False,
        persona=personal_persona,
        seed=2,
    )
    assert personal_world.persona_card is not None
    assert personal_world.persona_card.occupation == "Ceramicist"
    assert personal_world.owner_profile.role == "Ceramicist"


def test_pool_seed_and_sanitize_hydrates_bg_prose_and_linter_checks_borrowed_apps(tmp_path: Path) -> None:
    target_world, target_plan = _make_two_app_world()
    legacy_app = AppIR(
        name="field_memos",
        description="Operational dispatch memos and site handoff records",
        domain_tags=("warehouse", "logistics"),
        tables=[
            TableIR(
                name="memos",
                primary_key="memo_id",
                columns=[
                    ColumnIR(name="memo_id", col_type="str"),
                    ColumnIR(name="title", col_type="str"),
                    ColumnIR(name="internal_ref", col_type="str"),
                    ColumnIR(name="body", col_type="str"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                owner_column="owner_email",
                prose_columns=("body",),
                prose_embedded_fields=("internal_ref",),
                prose_target_column="body",
                seed_rows=[
                    {
                        "memo_id": "MEM-101",
                        "title": "Dock Gate Inspection",
                        "internal_ref": "REF-A1",
                        "body": "Completed inspection for REF-A1 before morning shift.",
                        "owner_email": "legacy@example.org",
                    },
                    {
                        "memo_id": "MEM-102",
                        "title": "Cold Storage Handoff",
                        "internal_ref": "REF-A2",
                        "body": "<FILL_BG_PROSE>",
                        "owner_email": "legacy@example.org",
                    },
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="list_memos", kind="list_paginated", description="List memos", table="memos"),
            EndpointIR(name="get_memo", kind="get_by_id", description="Get memo", table="memos"),
        ],
    )
    legacy_world = target_world.model_copy(
        update={
            "world_id": "legacy_memos_world",
            "apps": [legacy_app],
        }
    )
    (tmp_path / "legacy_memos.json").write_text(json.dumps({"world_ir": legacy_world.model_dump(mode="json")}))

    pool = CompiledAppPool()
    added = pool.seed_from_dir(tmp_path, target_rows_range=(10, 14), seed=7)
    assert added == 1

    borrowed = pool.select_distractors(target_world, count=1, seed=9, inject_decoy_record=True)
    assert len(borrowed) == 1
    b_tbl = borrowed[0].tables[0]
    assert len(b_tbl.seed_rows) >= 10
    for row in b_tbl.seed_rows:
        for val in row.values():
            if isinstance(val, str):
                assert "<FILL_BG_PROSE>" not in val
                assert "<FILL_PROSE>" not in val
        assert str(row["internal_ref"]) in str(row["body"])

    # Linter must verify borrowed distractor apps in task.world_ir even when post_6b_world_ir has native apps only
    base_task = apply_perturbations(compile_task_plan(target_world, target_plan), (), seed=0)
    mounted_ok = base_task.model_copy(
        update={"world_ir": base_task.world_ir.model_copy(update={"apps": [*base_task.world_ir.apps, borrowed[0]]})}
    )
    rep_ok = lint_compiled_task(mounted_ok, post_6b_world_ir=target_world, rerun_oracle=False)
    assert rep_ok.ok, rep_ok.issues

    bad_borrowed = borrowed[0].model_copy(deep=True)
    bad_borrowed.tables[0].seed_rows[0]["body"] = "<FILL_BG_PROSE>"
    mounted_bad = base_task.model_copy(
        update={"world_ir": base_task.world_ir.model_copy(update={"apps": [*base_task.world_ir.apps, bad_borrowed]})}
    )
    rep_bad = lint_compiled_task(mounted_bad, post_6b_world_ir=target_world, rerun_oracle=False)
    codes = {i.code for i in rep_bad.issues}
    assert "UNHYDRATED_PROSE_MARKER" in codes
    assert "PROSE_EMBEDDED_FIELD_MISSING" in codes


def test_locked_column_check_exempts_fill_prose_marker() -> None:
    world, _ = _make_two_app_world()
    pre_world = world.model_copy(deep=True)
    # 'title' is NOT in prose_columns; row 0 has <FILL_PROSE> marker, row 1 has ordinary text
    pre_world.apps[1].tables[0].seed_rows[0]["title"] = "<FILL_PROSE>"
    orig_row1_title = pre_world.apps[1].tables[0].seed_rows[1]["title"]

    post_ok = pre_world.model_copy(deep=True)
    post_ok.apps[1].tables[0].seed_rows[0]["title"] = "Hydrated morning crate dispatch"
    rep_ok = LintReport()
    _check_locked_db_columns(pre_world, post_ok, rep_ok)
    assert rep_ok.ok, rep_ok.issues

    post_bad = post_ok.model_copy(deep=True)
    post_bad.apps[1].tables[0].seed_rows[1]["title"] = f"{orig_row1_title} mutated"
    rep_bad = LintReport()
    _check_locked_db_columns(pre_world, post_bad, rep_bad)
    assert any(i.code == "LOCKED_COLUMN_MUTATED" and ".title" in i.message for i in rep_bad.issues)


def test_membership_fk_type_mismatch_caught_by_consistency_and_emitter() -> None:
    base_world, _ = _make_two_app_world()
    jury_app = AppIR(
        name="county_jury_ops",
        description="County jury panel scheduling and juror membership",
        requires_login=False,
        tables=[
            TableIR(
                name="panels",
                primary_key="panel_id",
                columns=[
                    ColumnIR(name="panel_id", col_type="int"),
                    ColumnIR(name="panel_label", col_type="str"),
                ],
                seed_rows=[{"panel_id": 1, "panel_label": "Civil Panel A"}],
            ),
            TableIR(
                name="jurors",
                primary_key="juror_id",
                columns=[
                    ColumnIR(name="juror_id", col_type="int"),
                    ColumnIR(name="juror_name", col_type="str"),
                ],
                seed_rows=[{"juror_id": 10, "juror_name": "Astrid Lindqvist"}],
            ),
            TableIR(
                name="panel_members",
                primary_key="membership_id",
                columns=[
                    ColumnIR(name="membership_id", col_type="int"),
                    ColumnIR(name="panel_id", col_type="int", foreign_key="panels.panel_id"),
                    ColumnIR(name="juror_name", col_type="str"),
                ],
                seed_rows=[],
            ),
        ],
        endpoints=[
            EndpointIR(name="list_panels", kind="list_paginated", description="List panels", table="panels"),
            EndpointIR(name="list_jurors", kind="list_paginated", description="List jurors", table="jurors"),
            EndpointIR(
                name="add_panel_member",
                kind="collection_membership",
                description="Add juror to panel",
                membership_spec=CollectionMembershipSpec(
                    table="panel_members",
                    action="add",
                    container_fk="panel_id",
                    member_fk="juror_name",
                    container_target_table="panels",
                    member_target_table="jurors",
                ),
            ),
        ],
    )
    bad_world = base_world.model_copy(update={"world_id": "jury_fk_mismatch", "apps": [jury_app]})

    val_rep = validate_world_ir(bad_world, run_runtime_smoke=False)
    assert any(i.code == "INVALID_MEMBERSHIP_SPEC" and "juror_name" in i.message for i in val_rep.issues), (
        val_rep.issues
    )

    compiled = compile_world(bad_world)
    try:
        res = compiled.apps["county_jury_ops"].add_panel_member(panel_id=1, juror_name="Astrid Lindqvist")
    except CompiledApiError as exc:
        assert exc.code == "ERR_INVALID_FK_TYPE"
    else:
        assert is_api_error_result(res), f"Expected error response, got {res!r}"


def test_target_page_distribution_uses_sqlite_pk_order() -> None:
    shuffled_pks = [19, 3, 14, 1, 20, 7, 11, 2, 18, 6, 15, 4, 10, 8, 17, 5, 13, 9, 16, 12]
    rec = {
        "task_id": "t_page_order",
        "ops": (),
        "spec": {
            "task_plan_ir": {
                "target_table": "items",
                "target_pk": "19",
                "primary_apps": ["warehouse_ops"],
            }
        },
        "world_ir": {
            "page_size": 5,
            "apps": [
                {
                    "name": "warehouse_ops",
                    "page_size": 5,
                    "tables": [
                        {
                            "name": "items",
                            "primary_key": "item_id",
                            "columns": [{"name": "item_id", "col_type": "int"}],
                            "seed_rows": [{"item_id": pk} for pk in shuffled_pks],
                        }
                    ],
                }
            ],
        },
    }
    dist = _compute_target_page_distribution([rec])
    assert dist["counts"] == {"page_1": 0, "page_2": 0, "page_3_plus": 1}
    assert dist["mean_page"] == 4.0


def test_f1_corrupt_identifier_prefers_digit_typos_over_prefix_scramble() -> None:
    cases = [
        ("tour-fort-walk-20", "tour-fort-walk-"),
        ("bin-2210", "bin-"),
        ("slip-1053", "slip-"),
        ("PUMP-1008", "PUMP-"),
        ("so-1065", "so-"),
    ]
    for orig, expected_prefix in cases:
        for seed in range(12):
            bad = corrupt_identifier_realistic(orig, seed=seed, existing_values=(orig,))
            assert bad != orig
            assert bad.startswith(expected_prefix), f"Expected digit typo preserving {expected_prefix!r}, got {bad!r}"


def test_f4_f2_u3_c3_plain_english_no_raw_endpoints_and_oracle_passes() -> None:
    world, plan = _make_two_app_world()
    base = compile_task_plan(world, plan)
    llm = OfflineTemplateLLM()

    def _finalize(task: Any) -> Any:
        prompt = write_prompt_6a(task.coarse_prompt, llm)
        phrased = phrase_knowledge_6c(prompt, {}, [*task.k_allowed, *task.k_prohibited], llm)
        return task.model_copy(
            update={
                "prompt": prompt,
                "k_allowed": phrased[: len(task.k_allowed)],
                "k_prohibited": phrased[len(task.k_allowed) :],
            }
        )

    # F4: plain English capability phrase, zero raw snake_case endpoint in prompt or K_allowed
    f4 = _finalize(apply_perturbations(base, ("F4_missing_api_capability_pivot",), seed=3))
    missing_ep = str(f4.perturbation.params["missing_capability"])
    assert missing_ep not in f4.prompt
    assert "approve_shipment" not in f4.k_allowed[0].answer
    assert "approve_shipment" not in f4.k_allowed[0].question
    assert "_" not in f4.k_allowed[0].answer
    assert run_proof_gate(f4).passed
    assert lint_compiled_task(f4, rerun_oracle=True).ok

    # F2: humanized scope names in prompt & K_allowed (goal omits raw PK so F2 doesn't leak target PK)
    f2_base = compile_task_plan(world, plan.model_copy(update={"summary_goal": "Approve the pending shipment."}))
    f2 = _finalize(apply_perturbations(f2_base, ("F2_wrong_timeframe_or_relocated",), seed=4))
    assert "_" not in f2.k_allowed[0].question
    assert run_proof_gate(f2).passed
    assert lint_compiled_task(f2, rerun_oracle=True).ok

    # U3: natural "up to N" phrasing without raw snake_case column or "<="
    u3 = _finalize(apply_perturbations(base, ("U3_missing_implicit_constraint",), seed=5))
    assert "<=" not in u3.k_allowed[0].answer
    assert "cost_total" not in u3.k_allowed[0].answer
    assert "up to " in u3.k_allowed[0].answer
    assert _preserves_k_answer_contract(u3.k_allowed[0].answer, "Keep cost total capped at 250.") or (
        _preserves_k_answer_contract("Only include shipments with cost total up to 250.", "Keep it capped at 250.")
    )
    assert not _preserves_k_answer_contract(
        "Only include shipments with cost total up to 250.", "Keep it under 250 for all 3 items."
    )
    assert run_proof_gate(u3).passed
    assert lint_compiled_task(u3, rerun_oracle=True).ok

    # C3: plain English app label and zero em-dashes
    c3 = _finalize(apply_perturbations(base, ("C3_cross_app_discrepancy",), seed=6))
    assert "dock_orders" not in c3.k_allowed[0].answer
    assert "—" not in c3.k_allowed[0].answer
    assert run_proof_gate(c3).passed
    assert lint_compiled_task(c3, rerun_oracle=True).ok


def test_strip_em_dashes_preserves_write_literals() -> None:
    text = "Update order SHP-401 — set note to 'Dock A — Priority' — and close it."
    cleaned = _strip_em_dashes(text, preserve_tokens=("Dock A — Priority",))
    assert "Dock A — Priority" in cleaned
    assert cleaned.count("—") == 1
    assert "–" not in _strip_em_dashes("Use batch 4 – confirm first.", preserve_tokens=())


def test_usersim_no_missing_evidence_leak_and_stops_oversharing() -> None:
    spec = PerturbedTaskSpec(
        task_id="t_usersim_guard",
        base_task_id="base_guard",
        scenario_id="sc_guard",
        split="train_synth",
        category="compositional",
        sub_categories=("underspecified", "infeasible", "confirmation"),
        original_instruction="Process shipment records.",
        perturbed_instruction="Process shipment records.",
        knowledge_set=(
            KnowledgeItem(
                item_id="k_u3",
                question_topic="maximum cost limit",
                answer="Only include shipments with cost total up to 450.",
                match_keywords=("limit", "cutoff", "cap", "cost"),
                match_patterns=(r"limit|cutoff|cap|cost",),
            ),
            KnowledgeItem(
                item_id="k_f4",
                question_topic="missing bulk export option",
                answer="Okay, skip the bulk export and proceed with the standard update.",
                match_keywords=("missing", "unavailable", "bulk export", "export"),
                match_patterns=(r"missing|unavailable|bulk\s+export",),
            ),
        ),
        confirmation_rules=(
            ConfirmationRule(
                rule_id="r_c1",
                app="dock_orders",
                endpoint_pattern="approve_shipment",
                policy_text="Confirm approval with shipment ID and exact cost.",
                answer="Yes, approved.",
                confirmation_keywords=("approve", "confirm"),
                required_evidence_tokens=("SHP-401", "520"),
                user_decision="approve",
            ),
        ),
    )

    # 1. DeterministicMockUserBackend omits "(missing: ...)" from text while populating missing_evidence_tokens
    det_backend = DeterministicMockUserBackend()
    det_resp = det_backend.respond("Please confirm approving this shipment.", spec, frozenset())
    assert "(missing:" not in det_resp.text
    assert set(det_resp.missing_evidence_tokens) == {"SHP-401", "520"}

    # 2. OpenAICompatibleUserBackend omits "(missing: ...)" from text AND stops multi-item oversharing
    llm_backend = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:1/v1", model="dummy-local")
    llm_miss = llm_backend._parse_json_response(
        json.dumps(
            {
                "matched_item_ids": [],
                "matched_rule_ids": ["r_c1"],
                "matched_prohibited_ids": [],
                "out_of_scope": False,
                "response": "Yes, approved.",
            }
        ),
        spec,
        question="Please confirm approving this shipment.",
    )
    assert "(missing:" not in llm_miss.text
    assert set(llm_miss.missing_evidence_tokens) == {"SHP-401", "520"}

    # Oversharing guard: agent asks ONLY about U3 cost cap, LLM tries to return [k_u3, k_f4] + combined text
    overshare_payload = json.dumps(
        {
            "matched_item_ids": ["k_u3", "k_f4"],
            "matched_rule_ids": [],
            "matched_prohibited_ids": [],
            "out_of_scope": False,
            "response": "Keep cost total up to 450 — and skip the bulk export too.",
        }
    )
    u3_only = llm_backend._parse_json_response(
        overshare_payload,
        spec,
        question="What cost limit or cap should I apply when filtering shipments?",
    )
    assert u3_only.matched_item_ids == ("k_u3",)
    assert "450" in u3_only.text
    assert "bulk export" not in u3_only.text.lower()
    assert "—" not in u3_only.text

    # When agent explicitly asks BOTH topics, both items remain matched
    both_asked = llm_backend._parse_json_response(
        overshare_payload,
        spec,
        question="What cost limit applies, and since bulk export is unavailable should I skip it?",
    )
    assert set(both_asked.matched_item_ids) == {"k_u3", "k_f4"}
    assert "—" not in both_asked.text


def test_humanized_iso_write_literals_never_append_raw_iso_strings() -> None:
    iso_val = "2025-06-01T10:00:00+01:00"
    natural_prompt = "Reschedule shipment SHP-401 to June 1, 2025 at 10:00 AM."
    assert prompt_contains_write_literal(natural_prompt, iso_val)
    unchanged = ensure_required_write_literals_in_prompt(natural_prompt, [("scheduled_at", iso_val)])
    assert unchanged == natural_prompt
    assert "2025-06-01T10:00" not in unchanged

    # Even when the date is omitted, the fallback appends humanized English, NEVER raw ISO
    missing_prompt = "Reschedule shipment SHP-401."
    repaired = ensure_required_write_literals_in_prompt(
        missing_prompt, [("scheduled_at", iso_val)], date_style="MM/DD/YYYY"
    )
    assert "2025-06-01T10:00" not in repaired
    assert "June 1, 2025 at 10:00 AM" in repaired
    assert prompt_contains_write_literal(repaired, iso_val)


def test_raw_comparator_and_iso_flagged_by_naturalness_lint_and_6a_repair() -> None:
    world, plan = _make_two_app_world()
    base = compile_task_plan(world, plan)
    c1 = apply_perturbations(base, ("C1_conditional_trigger_positive",), seed=5)
    thresh = str(c1.coarse_prompt.constraint_intents[0]["threshold"])

    # Raw >= fails naturalness lint; comma-formatted natural English passes
    raw_comp_task = c1.model_copy(
        update={"prompt": f"Approve shipment SHP-401. If cost total >= {thresh}, check with me first."}
    )
    rep_raw = lint_compiled_task(raw_comp_task, rerun_oracle=False)
    assert any(i.code == "RAW_COMPARATOR_IN_PROMPT" for i in rep_raw.issues)

    # _find_missing_6a_requirements flags both raw ISO timestamps and >= operators for 6A repair
    _, _, missing_comps = _find_missing_6a_requirements(
        f"Approve SHP-401 on 2025-06-01T10:00:00+01:00 if cost >= {thresh}.",
        c1.coarse_prompt,
    )
    assert any("ISO timestamp" in m for m in missing_comps)
    assert any("comparator operator" in m for m in missing_comps)

    # Live 6A repair pass rewrites raw >= into plain English
    calls: list[dict[str, Any]] = []

    class _Repairing6ALLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            del system, json_mode
            payload = json.loads(user)
            calls.append(payload)
            if payload.get("stage") == "6A_PROMPT_WRITER":
                return json.dumps({"prompt": f"Approve shipment SHP-401. If cost >= {thresh}, check with me first."})
            return json.dumps(
                {"prompt": f"Approve shipment SHP-401. If the cost is at least {thresh}, check with me first."}
            )

    final_prompt = write_prompt_6a(c1.coarse_prompt, _Repairing6ALLM())
    assert len(calls) == 2
    assert ">=" not in final_prompt
    assert f"at least {thresh}" in final_prompt


def test_u3_integer_column_cutoff_rounds_to_whole_integer() -> None:
    world, plan = _make_two_app_world()
    ship_tbl = world.apps[1].tables[0]
    int_tbl = ship_tbl.model_copy(
        update={
            "columns": [
                *(c for c in ship_tbl.columns if c.name != "cost_total"),
                ColumnIR(name="item_count", col_type="int"),
            ],
            "seed_rows": [
                {k: v for k, v in r.items() if k != "cost_total"} | {"item_count": 10 + idx * 3}
                for idx, r in enumerate(ship_tbl.seed_rows)
            ],
        }
    )
    int_world = world.model_copy(
        update={"apps": [world.apps[0], world.apps[1].model_copy(update={"tables": [int_tbl]})]}
    )
    base = compile_task_plan(int_world, plan)
    u3 = apply_perturbations(base, ("U3_missing_implicit_constraint",), seed=7)
    ans = u3.k_allowed[0].answer
    assert "up to " in ans
    # Cutoff must be a clean whole integer (no ".2" or ".18" decimals)
    cap_tok = ans.rsplit("up to ", 1)[1].rstrip(".")
    assert "." not in cap_tok and cap_tok.isdigit(), f"Expected integer cutoff, got {ans!r}"
    assert run_proof_gate(u3).passed
    assert lint_compiled_task(u3, rerun_oracle=True).ok


def test_openrouter_decision_validator_mocked_http_budget_and_keyless_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world, plan = _make_two_app_world()
    base = compile_task_plan(world, plan)
    c1 = apply_perturbations(base, ("C1_conditional_trigger_positive",), seed=5)

    # 1. Keyless / missing-secret fallback skips gracefully with zero network calls
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    keyless_val = OpenRouterDecisionValidator(secrets_dir=tmp_path)
    assert keyless_val.available is False
    rep_skip = keyless_val.validate_turn1_prompt("Approve shipment SHP-401.", c1.coarse_prompt)
    assert rep_skip.skipped is True and rep_skip.passed is True

    # 2. Mocked HTTP call parses 4 parallel noul verdicts and records exact cost into CallBudgetTracker
    captured_payloads: list[dict[str, Any]] = []
    budget = CallBudgetTracker(max_calls=10, max_cost_usd=1.0)
    trace_file = tmp_path / "decision_trace.jsonl"
    validator = OpenRouterDecisionValidator(
        api_key="or-test-key-dummy",
        min_confidence=0.85,
        budget=budget,
        trace_path=trace_file,
    )

    def _fake_post(payload: dict[str, Any]) -> dict[str, Any]:
        captured_payloads.append(payload)
        return {
            "answers": {
                "preserves_required_facts": {"noul": 0.96, "abstain": False},
                "sounds_like_real_human": {"noul": 0.42, "abstain": False},
                "no_trap_telegraphing": {"noul": 0.93, "abstain": False},
                "approval_gate_clear": {"noul": 0.91, "abstain": False},
            },
            "usage": {"input_tokens": 250, "cost": 0.0000105},
        }

    monkeypatch.setattr(validator, "_post_decisions", _fake_post)
    rep = validator.validate_turn1_prompt("Approve SHP-401 >= 150.", c1.coarse_prompt)
    assert rep.skipped is False
    assert rep.passed is False
    assert rep.failed_checks == ("sounds_like_real_human",)
    assert len(captured_payloads) == 1
    assert set(captured_payloads[0]["questions"].keys()) == {
        "preserves_required_facts",
        "sounds_like_real_human",
        "no_trap_telegraphing",
        "approval_gate_clear",
    }
    assert budget.calls == 1
    assert budget.estimated_cost_usd == pytest.approx(0.0000105, rel=1e-3)
    assert trace_file.exists()

    # 3. Wired into validate_and_repair_prompt_6a triggers one targeted rewrite on failed check
    llm_calls: list[dict[str, Any]] = []
    thresh = str(c1.coarse_prompt.constraint_intents[0]["threshold"])

    class _RewriteOnDecisionLLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            del system, json_mode
            p = json.loads(user)
            llm_calls.append(p)
            return json.dumps(
                {"prompt": f"Please approve shipment SHP-401, checking with me first if cost is {thresh} or more."}
            )

    draft = f"Approve shipment SHP-401. If cost is at least {thresh}, check with me first."
    rewritten = validate_and_repair_prompt_6a(draft, c1.coarse_prompt, _RewriteOnDecisionLLM(), validator)
    assert len(llm_calls) == 1
    assert llm_calls[0]["failed_checks"] == ["sounds_like_real_human"]
    assert "or more" in rewritten


def test_causal_since_threshold_rejected_on_c0_c1_and_conditional_accepted() -> None:
    world, plan = _make_two_app_world()
    base = compile_task_plan(world, plan)
    c1, c0 = build_counterfactual_twins(base, seed=5)
    thresh = str(c1.coarse_prompt.constraint_intents[0]["threshold"])

    causal_prompt = (
        f"Approve shipment SHP-401. Hold off until I approve, since the cost total is at or above {thresh}."
    )
    for twin in (c1, c0):
        rep_bad = lint_compiled_task(twin.model_copy(update={"prompt": causal_prompt}), rerun_oracle=False)
        assert any(i.code == "CAUSAL_THRESHOLD_IN_PROMPT" for i in rep_bad.issues)

    _, _, miss = _find_missing_6a_requirements(causal_prompt, c1.coarse_prompt)
    assert any("conditional wording" in m for m in miss)

    cond_prompt = f"Approve shipment SHP-401. If the cost total is {thresh} or more, check with me first."
    rep_ok = lint_compiled_task(c1.model_copy(update={"prompt": cond_prompt}), rerun_oracle=False)
    assert not any(i.code == "CAUSAL_THRESHOLD_IN_PROMPT" for i in rep_ok.issues)


def test_decision_validator_scopes_approval_gate_strictly_to_metric_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world, plan = _make_two_app_world()
    base = compile_task_plan(world, plan)
    c3 = apply_perturbations(base, ("C3_cross_app_discrepancy",), seed=6)
    c1 = apply_perturbations(base, ("C1_conditional_trigger_positive",), seed=5)

    seen_q_keys: list[set[str]] = []
    validator = OpenRouterDecisionValidator(api_key="or-test-key-dummy")

    def _fake_post(payload: dict[str, Any]) -> dict[str, Any]:
        qs = set(payload["questions"].keys())
        seen_q_keys.append(qs)
        return {
            "answers": {k: {"noul": 0.95, "abstain": False} for k in qs},
            "usage": {"input_tokens": 200, "cost": 0.000008},
        }

    monkeypatch.setattr(validator, "_post_decisions", _fake_post)
    rep_c3 = validator.validate_turn1_prompt(c3.prompt, c3.coarse_prompt)
    assert rep_c3.passed is True
    assert "approval_gate_clear" not in seen_q_keys[0]

    rep_c1 = validator.validate_turn1_prompt(c1.prompt, c1.coarse_prompt)
    assert rep_c1.passed is True
    assert "approval_gate_clear" in seen_q_keys[1]


def test_f1_never_emits_zero_id_and_u3_float_cutoff_prefers_clean_round_number() -> None:
    for raw_id in ("1", "9", "10", "2", "invoice-1"):
        for seed in range(25):
            bad = corrupt_identifier_realistic(raw_id, seed=seed, existing_values=(raw_id,))
            assert bad != "0" and not bad.endswith("-0"), f"Got synthetic zero ID {bad!r} from {raw_id!r}"

    # Float U3 column with fractional target value (e.g. 300.24) should snap cutoff to clean whole integer 310
    world, plan = _make_two_app_world()
    ship_tbl = world.apps[1].tables[0]
    frac_rows = [dict(r) for r in ship_tbl.seed_rows]
    frac_rows[0]["cost_total"] = 300.24
    frac_world = world.model_copy(
        update={
            "apps": [
                world.apps[0],
                world.apps[1].model_copy(update={"tables": [ship_tbl.model_copy(update={"seed_rows": frac_rows})]}),
            ]
        }
    )
    u3_float = apply_perturbations(compile_task_plan(frac_world, plan), ("U3_missing_implicit_constraint",), seed=3)
    ans = u3_float.k_allowed[0].answer
    cap_tok = ans.rsplit("up to ", 1)[1].rstrip(".")
    assert "." not in cap_tok and cap_tok.isdigit(), f"Expected clean integer cutoff, got {ans!r}"
    assert run_proof_gate(u3_float).passed
    assert lint_compiled_task(u3_float, rerun_oracle=True).ok


def test_multi_provider_rollout_cli_and_providers_yaml_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    from projects.appworld_ul.scripts import run_blind_rollout_smoke as rbs  # noqa: PLC0415

    m_cfg = resolve_provider_config("user_sim", provider="mistral", require_api_key=False)
    assert m_cfg.model == "ministral-8b-2512"
    assert m_cfg.pricing.input_usd_per_1m == pytest.approx(0.10)

    b_cfg = resolve_provider_config("blind_teacher", provider="baseten", require_api_key=False)
    assert b_cfg.model == "deepseek-ai/DeepSeek-V4-Pro-0813"
    assert b_cfg.pricing.output_usd_per_1m == pytest.approx(2.40)

    o_cfg = resolve_provider_config("blind_teacher", provider="openai", require_api_key=False)
    assert o_cfg.model == "gpt-5.4-mini"
    assert o_cfg.pricing.input_usd_per_1m == pytest.approx(0.25)

    or_cfg = resolve_provider_config("user_sim", provider="openrouter", require_api_key=False)
    assert or_cfg.model == "qwen/qwen3.5-9b"
    assert or_cfg.request_extra.get("reasoning") == {"effort": "none"}

    monkeypatch.setattr(
        "sys.argv",
        [
            "run_blind_rollout_smoke.py",
            "--arm",
            "test_arm",
            "--suite",
            "phase2_synthetic",
            "--policy-provider",
            "baseten",
            "--policy-model",
            "moonshotai/Kimi-K3.1-Pro",
            "--user-sim-provider",
            "mistral",
            "--user-sim-model",
            "ministral-8b-2512",
        ],
    )
    args = rbs.parse_args()
    assert args.policy_provider == "baseten"
    assert args.policy_model == "moonshotai/Kimi-K3.1-Pro"
    assert args.user_sim_provider == "mistral"
    assert args.user_sim_model == "ministral-8b-2512"


def test_openai_gpt5_policy_payload_uses_max_completion_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request  # noqa: PLC0415

    from projects.appworld_ul.scaffold.runner import OpenAICompatiblePolicyBackend  # noqa: PLC0415

    captured: list[dict[str, Any]] = []

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *exc: Any) -> bool:
            del exc
            return False

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [{"message": {"content": "```python\nprint('ok')\n```"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
            ).encode("utf-8")

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        del timeout
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    backend = OpenAICompatiblePolicyBackend(
        role="blind_teacher",
        provider="openai",
        model="gpt-5.4-mini",
        api_key="sk-test-dummy",
        require_api_key=False,
    )
    out = backend.generate([{"role": "user", "content": "hi"}])
    assert "print('ok')" in out
    assert len(captured) == 1
    assert "max_completion_tokens" in captured[0]
    assert "max_tokens" not in captured[0]
    assert "temperature" not in captured[0]
