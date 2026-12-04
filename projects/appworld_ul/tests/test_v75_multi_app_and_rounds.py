"""Unit & integration tests for AppWorld-UL v7.5 (v7.4 follow-ups, 4-axis balancer, multi-app chains, read_supervisor, causal multi-round gating)."""

from __future__ import annotations

import json

from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.runtime import compiled_spec_to_perturbed_task_spec
from projects.appworld_ul.compiler.schema import (
    AppIR,
    ColumnIR,
    EndpointIR,
    OwnerProfileIR,
    PlanStepIR,
    TableIR,
    TaskPlanIR,
    WorldIR,
    WorldPersonaCard,
)
from projects.appworld_ul.compiler.schema_helpers import is_person_label_col
from projects.appworld_ul.datagen.authoring import author_turn1_prompt
from projects.appworld_ul.datagen.balancer import (
    DiversityBalancer,
    extract_app_topology,
    extract_interaction_rounds,
    task_uses_supervisor_details,
)
from projects.appworld_ul.datagen.diversity import audit_dataset_diversity, format_diversity_markdown
from projects.appworld_ul.datagen.personas import load_persona_config
from projects.appworld_ul.datagen.perturb import apply_perturbations, sample_op_combos_for_rounds
from projects.appworld_ul.datagen.task_plan import compile_task_plan, discover_cross_app_links
from projects.appworld_ul.user_sim.knowledge import (
    ConfirmationRule,
    ElicitationTracker,
    KnowledgeItem,
    PerturbedTaskSpec,
)
from projects.appworld_ul.user_sim.simulator import OpenAICompatibleUserBackend
from projects.appworld_ul.user_sim.stub import DeterministicMockUserBackend


def _build_three_app_world() -> WorldIR:
    """Build a compact deterministic 3-app world supporting prose, joins, supervisor addresses, and metrics."""
    app_a = AppIR(
        name="catalog_hub",
        description="Catalog and vendor directory.",
        requires_login=True,
        tables=[
            TableIR(
                name="vendors",
                primary_key="vendor_id",
                columns=[
                    ColumnIR(name="vendor_id", col_type="str"),
                    ColumnIR(name="merchant_code", col_type="str"),
                    ColumnIR(name="vendor_name", col_type="str"),
                    ColumnIR(name="tier", col_type="enum", enum_values=("gold", "silver", "paused")),
                ],
                seed_rows=[
                    {"vendor_id": "VND-10", "merchant_code": "MCH-ALPHA", "vendor_name": "Northstar Roasters", "tier": "paused"},
                    {"vendor_id": "VND-11", "merchant_code": "MCH-BETA", "vendor_name": "Harbor Tea Co", "tier": "gold"},
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(name="list_vendors", kind="list_paginated", table="vendors", filterable_columns=("tier", "merchant_code")),
        ],
    )
    app_b = AppIR(
        name="orders_app",
        description="Customer orders and fulfillment.",
        requires_login=True,
        tables=[
            TableIR(
                name="orders",
                primary_key="order_id",
                prose_columns=("body",),
                prose_embedded_fields=("amenity",),
                prose_target_column="body",
                columns=[
                    ColumnIR(name="order_id", col_type="str"),
                    ColumnIR(name="merchant_code", col_type="str"),
                    ColumnIR(name="order_title", col_type="str"),
                    ColumnIR(name="vial_count", col_type="int"),
                    ColumnIR(name="status", col_type="enum", enum_values=("pending", "shipped", "cancelled")),
                    ColumnIR(name="shipping_address", col_type="str"),
                    ColumnIR(name="notes", col_type="str"),
                    ColumnIR(name="amenity", col_type="str"),
                    ColumnIR(name="body", col_type="str"),
                    ColumnIR(name="due_at", col_type="datetime"),
                ],
                seed_rows=[
                    {
                        "order_id": "ORD-101",
                        "merchant_code": "MCH-ALPHA",
                        "order_title": "Espresso Starter Kit",
                        "vial_count": 30,
                        "status": "pending",
                        "shipping_address": "10 Old Rd",
                        "notes": "standard",
                        "amenity": "cold_pack",
                        "body": "Ship carefully; requested amenity: cold_pack.",
                        "due_at": "2026-06-15T10:00:00+00:00",
                    },
                    {
                        "order_id": "ORD-102",
                        "merchant_code": "MCH-ALPHA",
                        "order_title": "Matcha Tasting Box",
                        "vial_count": 12,
                        "status": "pending",
                        "shipping_address": "12 Old Rd",
                        "notes": "standard",
                        "amenity": "gift_wrap",
                        "body": "Include card; requested amenity: gift_wrap.",
                        "due_at": "2026-06-18T10:00:00+00:00",
                    },
                    {
                        "order_id": "ORD-103",
                        "merchant_code": "MCH-BETA",
                        "order_title": "Oolong Reserve Tin",
                        "vial_count": 8,
                        "status": "shipped",
                        "shipping_address": "14 Old Rd",
                        "notes": "done",
                        "amenity": "insulated_sleeve",
                        "body": "Packed with amenity: insulated_sleeve.",
                        "due_at": "2026-06-20T10:00:00+00:00",
                    },
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(name="list_orders", kind="list_paginated", table="orders", filterable_columns=("status", "merchant_code")),
            EndpointIR(
                name="update_order",
                kind="update",
                table="orders",
                required_fields=("order_id",),
                writable_fields=("shipping_address", "notes", "vial_count", "due_at", "status"),
            ),
        ],
    )
    app_c = AppIR(
        name="dispatch_log",
        description="Warehouse dispatch ledger.",
        requires_login=True,
        tables=[
            TableIR(
                name="dispatches",
                primary_key="dispatch_id",
                columns=[
                    ColumnIR(name="dispatch_id", col_type="str"),
                    ColumnIR(name="order_id", col_type="str"),
                    ColumnIR(name="priority", col_type="enum", enum_values=("normal", "rush", "hold")),
                    ColumnIR(name="fee_usd", col_type="int"),
                    ColumnIR(name="memo", col_type="str"),
                ],
                seed_rows=[
                    {"dispatch_id": "DSP-201", "order_id": "ORD-101", "priority": "normal", "fee_usd": 45, "memo": "queued"},
                    {"dispatch_id": "DSP-202", "order_id": "ORD-102", "priority": "normal", "fee_usd": 15, "memo": "queued"},
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(name="list_dispatches", kind="list_paginated", table="dispatches", filterable_columns=("priority", "order_id")),
            EndpointIR(
                name="update_dispatch",
                kind="update",
                table="dispatches",
                required_fields=("dispatch_id",),
                writable_fields=("priority", "fee_usd", "memo"),
            ),
        ],
    )
    return WorldIR(
        world_id="w_v75_test",
        domain="coffee_commerce",
        domain_tags=("consumer_everyday",),
        world_now="2026-05-01T09:00:00+00:00",
        owner_profile=OwnerProfileIR(
            name="Maya Patel",
            email="maya@example.test",
            handle="mpatel",
            role="buyer",
            timezone="America/New_York",
        ),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=[app_a, app_b, app_c],
        persona_card=WorldPersonaCard(setting_kind="personal", region="us", city="Austin"),
    )


def _single_order_base(world: WorldIR):
    plan = TaskPlanIR(
        plan_id="p_single_ord",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("orders_app",),
        target_table="orders",
        target_pk="ORD-101",
        complexity_tier="single_write",
        app_topology="single_app_deep",
        summary_goal="Update order ORD-101 notes to express_check and due date to 2026-07-01T12:00:00+00:00.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="orders_app", endpoint="list_orders", params={"out_var": "orders"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "orders", "where": {"order_id": "ORD-101"}, "out_var": "picked"}),
            PlanStepIR(
                step_id="s3",
                op="mutate",
                app="orders_app",
                endpoint="update_order",
                params={
                    "in_var": "picked",
                    "row_arg_map": {"order_id": "order_id"},
                    "static_args": {"notes": "express_check", "due_at": "2026-07-01T12:00:00+00:00"},
                    "out_var": "res",
                },
            ),
            PlanStepIR(step_id="s4", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    return compile_task_plan(world, plan)


def test_fix_05a_preserve_derived_columns_from_parse_prose() -> None:
    world = _build_three_app_world()
    plan = TaskPlanIR(
        plan_id="p_prose_w7",
        archetype="W7_prose_extraction_action",
        primary_apps=("orders_app",),
        target_table="orders",
        target_pk="ORD-101",
        complexity_tier="single_write",
        summary_goal="Extract the requested amenity from order ORD-101 body and copy it into notes.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="orders_app", endpoint="list_orders", params={"out_var": "orders"}),
            PlanStepIR(
                step_id="s2",
                op="parse_prose",
                params={"in_var": "orders", "out_var": "parsed", "prose_column": "body", "patterns": {"amenity_ext": r"amenity:\s*([a-z_]+)"}},
            ),
            PlanStepIR(step_id="s3", op="filter", params={"in_var": "parsed", "where": {"order_id": "ORD-101"}, "out_var": "picked"}),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="orders_app",
                endpoint="update_order",
                params={"in_var": "picked", "row_arg_map": {"order_id": "order_id", "notes": "amenity_ext"}, "static_args": {}, "out_var": "res"},
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    base = compile_task_plan(world, plan)
    # Apply U1 so _tgt is resolved from _scan_all (raw table rows without amenity_ext) -> Fix 0.5a merges amenity_ext cleanly!
    task = apply_perturbations(base, ("U1_db_entity_collision",), seed=11)
    assert task.verifier.expected_db_diff["orders_app.orders"]["ORD-101"]["notes"] == "cold_pack"
    pg = run_proof_gate(task)
    assert pg.passed, f"ProofGate failed: {pg.failures}"


def test_fix_05b_batch_threshold_belief_scope() -> None:
    world = _build_three_app_world()
    plan = TaskPlanIR(
        plan_id="p_batch_c4",
        archetype="W2_paginated_scan_batch",
        primary_apps=("orders_app",),
        target_table="orders",
        target_pk="ORD-102",
        complexity_tier="batch_multi_row",
        summary_goal="Update all pending orders to set notes to audited.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="orders_app", endpoint="list_orders", params={"out_var": "orders"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "orders", "where": {"status": "pending"}, "out_var": "pend"}),
            PlanStepIR(
                step_id="s3",
                op="mutate",
                app="orders_app",
                endpoint="update_order",
                params={"in_var": "pend", "row_arg_map": {"order_id": "order_id"}, "static_args": {"notes": "audited"}, "out_var": "res"},
            ),
            PlanStepIR(step_id="s4", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    base = compile_task_plan(world, plan)
    task = apply_perturbations(base, ("C4_denied_confirmation",), seed=7)
    c_intents = [i for i in task.coarse_prompt.constraint_intents if i.get("kind") == "confirm_if_metric_gte"]
    assert c_intents and c_intents[0].get("batch_scope") is True
    assert "ORD-101" not in task.coarse_prompt.target_surface_terms
    assert "ORD-102" not in task.coarse_prompt.target_surface_terms
    prompt = author_turn1_prompt(task.coarse_prompt, None)
    assert "matching record" in prompt.lower()


def test_fix_05c_non_person_name_columns_excluded() -> None:
    non_person = [
        "variety_name", "varietyName", "product_name", "item_name", "brand_name", "plan_name",
        "dish_name", "dishName", "recipe_name", "plant_name", "strain_name", "song_name",
        "track_name", "album_name", "file_name", "folder_name", "venue_name", "hotel_name",
        "store_name", "shop_name", "pet_name", "petName", "course_name", "room_name",
        "tool_name", "model_name", "app_name", "service_name", "event_name", "trip_name",
        "project_name", "task_name", "list_name", "group_name", "team_name", "company_name",
        "org_name", "city_name", "country_name", "zone_name", "route_name", "station_name",
        "device_name", "sensor_name", "part_name", "material_name", "color_name",
        "category_name", "tag_name", "tier_name", "package_name", "bundle_name",
    ]
    for col in non_person:
        assert not is_person_label_col(col, "items"), f"Expected {col!r} to be excluded from person labels"
    assert is_person_label_col("customer_name", "orders")
    assert is_person_label_col("ownerName", "orders")
    assert is_person_label_col("name", "customers")


def test_yaml_control_panel_and_balancer_axes() -> None:
    cfg = load_persona_config()
    dg = cfg["datagen"]
    assert set(dg["app_topology_weights"]) == {"single_app_deep", "cross_app_read_act", "two_app_write", "three_app_chain"}
    assert set(dg["interaction_rounds_weights"]) == {"rounds_0", "rounds_1", "rounds_2", "rounds_3"}
    assert set(dg["action_kind_weights"]) == {"update", "state_transition", "create", "delete", "collection_membership", "blob_store"}
    assert 0.15 <= float(dg["supervisor_details_target"]) <= 0.35

    bal = DiversityBalancer()
    # Single-app world must never be forced into multi-app or three_app_chain.
    for s in range(10):
        assert bal.pick_app_topology(1, False, "W2_paginated_scan_batch", s) == "single_app_deep"
    # Fresh balancer on a 3-app world should exercise all 4 topologies under deficit balancing.
    bal3 = DiversityBalancer()
    picked_3 = {bal3.pick_app_topology(3, True, "W1_multi_hop_join_mutate", s) for s in range(20)}
    assert picked_3 == {"single_app_deep", "cross_app_read_act", "two_app_write", "three_app_chain"}
    assert bal3.needs_supervisor_details() is True
    # Fresh balancer needing three_app_chain must reliably build >= 3-native-app worlds.
    bal_worlds = DiversityBalancer()
    world_counts = [bal_worlds.pick_native_app_count(s, setting_kind="personal" if s % 2 == 0 else "work") for s in range(5)]
    assert sum(c >= 3 for c in world_counts) >= 3, f"Expected >=3 worlds with >=3 native apps, got {world_counts}"

    world = _build_three_app_world()
    base = _single_order_base(world)
    picked_r = {bal.pick_interaction_rounds(base, s) for s in range(25)}
    assert {0, 1, 2, 3}.issubset(picked_r)


def test_read_supervisor_and_var_arg_map() -> None:
    world = _build_three_app_world()
    plan = TaskPlanIR(
        plan_id="p_sup_addr",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("orders_app",),
        target_table="orders",
        target_pk="ORD-101",
        complexity_tier="single_write",
        app_topology="cross_app_read_act",
        summary_goal="Update order ORD-101 shipping address to my saved Work address.",
        steps=[
            PlanStepIR(
                step_id="s0",
                op="read_supervisor",
                endpoint="show_addresses",
                params={"where": {"label": "Work"}, "single": True, "out_var": "work_addr"},
            ),
            PlanStepIR(step_id="s1", op="scan_all", app="orders_app", endpoint="list_orders", params={"out_var": "orders"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "orders", "where": {"order_id": "ORD-101"}, "out_var": "picked"}),
            PlanStepIR(
                step_id="s3",
                op="mutate",
                app="orders_app",
                endpoint="update_order",
                params={
                    "in_var": "picked",
                    "row_arg_map": {"order_id": "order_id"},
                    "var_arg_map": {"shipping_address": "work_addr.street_address"},
                    "static_args": {},
                    "out_var": "res",
                },
            ),
            PlanStepIR(step_id="s4", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    base = compile_task_plan(world, plan)
    assert base.target_context["uses_supervisor_details"] is True
    assert base.coarse_prompt.persona_context.get("uses_supervisor_details") is True
    diff_addr = base.verifier.expected_db_diff["orders_app.orders"]["ORD-101"]["shipping_address"]
    assert diff_addr and diff_addr != "10 Old Rd"

    task = apply_perturbations(base, (), seed=3)
    assert task_uses_supervisor_details(task) is True
    assert extract_app_topology(task) == "cross_app_read_act"
    pg = run_proof_gate(task)
    assert pg.passed, f"ProofGate failed: {pg.failures}"


def test_three_app_causal_chain_and_cross_app_links() -> None:
    world = _build_three_app_world()
    links = discover_cross_app_links(world)
    pairs = {(lk["left"], lk["right"]) for lk in links}
    assert ("catalog_hub.vendors.merchant_code", "orders_app.orders.merchant_code") in pairs
    assert ("orders_app.orders.order_id", "dispatch_log.dispatches.order_id") in pairs

    plan = TaskPlanIR(
        plan_id="p_3app_chain",
        archetype="W4_cross_app_reconcile",
        primary_apps=("catalog_hub", "orders_app", "dispatch_log"),
        target_table="dispatches",
        target_pk="DSP-201",
        complexity_tier="single_write",
        app_topology="three_app_chain",
        summary_goal="Find paused vendors in catalog hub, match their pending orders, and put dispatch DSP-201 on hold.",
        steps=[
            PlanStepIR(step_id="s1", op="scan_all", app="catalog_hub", endpoint="list_vendors", params={"out_var": "vendors"}),
            PlanStepIR(step_id="s2", op="filter", params={"in_var": "vendors", "where": {"tier": "paused"}, "out_var": "paused_v"}),
            PlanStepIR(step_id="s3", op="scan_all", app="orders_app", endpoint="list_orders", params={"out_var": "orders"}),
            PlanStepIR(
                step_id="s4",
                op="filter",
                params={"in_var": "orders", "join_var": "paused_v", "left_key": "merchant_code", "right_key": "merchant_code", "where": {"order_id": "ORD-101"}, "out_var": "paused_ords"},
            ),
            PlanStepIR(step_id="s5", op="scan_all", app="dispatch_log", endpoint="list_dispatches", params={"out_var": "disps"}),
            PlanStepIR(
                step_id="s6",
                op="filter",
                params={"in_var": "disps", "join_var": "paused_ords", "left_key": "order_id", "right_key": "order_id", "out_var": "target_disp"},
            ),
            PlanStepIR(
                step_id="s7",
                op="mutate",
                app="dispatch_log",
                endpoint="update_dispatch",
                params={"in_var": "target_disp", "row_arg_map": {"dispatch_id": "dispatch_id"}, "static_args": {"priority": "hold", "memo": "vendor_paused"}, "out_var": "res"},
            ),
            PlanStepIR(step_id="s8", op="complete", params={"answer": None, "status": "success"}),
        ],
    )
    base = compile_task_plan(world, plan)
    assert base.verifier.expected_db_diff["dispatch_log.dispatches"]["DSP-201"]["priority"] == "hold"
    task = apply_perturbations(base, (), seed=5)
    assert extract_app_topology(task) == "three_app_chain"
    pg = run_proof_gate(task)
    assert pg.passed, f"ProofGate failed: {pg.failures}"


def test_confirmation_rule_depends_on_id_gating() -> None:
    spec = PerturbedTaskSpec(
        task_id="t_gate",
        base_task_id="b_gate",
        scenario_id="s_gate",
        split="train_synth",
        category="compositional",
        sub_categories=("compositional",),
        original_instruction="Update order.",
        perturbed_instruction="Update order ORD-999.",
        knowledge_set=(
            KnowledgeItem(
                item_id="q1",
                question_topic="Which ID?",
                answer="Use ORD-101 instead.",
                match_keywords=("not found", "ord-999"),
                required_evidence_tokens=("ORD-999",),
            ),
        ),
        confirmation_rules=(
            ConfirmationRule(
                rule_id="r2",
                app="orders_app",
                endpoint_pattern="update_order",
                policy_text="Confirm on ORD-101 (30 vials)?",
                confirmation_keywords=("confirm", "ord-101", "30"),
                user_decision="approve",
                answer="Yes, confirmed for ORD-101 (30).",
                required_evidence_tokens=("ORD-101", "30"),
                depends_on_id="q1",
            ),
        ),
        required_elicitation_ids=("q1", "r2"),
    )
    tracker = ElicitationTracker(required_ids=("q1", "r2"))
    assert not tracker.is_unlocked("q1")

    stub = DeterministicMockUserBackend()
    # Before q1 is elicited, asking to confirm r2 must NOT match r2!
    r_locked = stub.respond("Please confirm proceeding on ORD-101 with 30 vials?", spec, frozenset())
    assert r_locked.matched_rule_ids == ()
    assert r_locked.out_of_scope is True

    # After q1 is elicited, r2 unlocks!
    r_unlocked = stub.respond("Please confirm proceeding on ORD-101 with 30 vials?", spec, frozenset({"q1"}))
    assert r_unlocked.matched_rule_ids == ("r2",)
    assert r_unlocked.decision == "approve"

    # Also verify OpenAICompatibleUserBackend._build_messages hides locked confirmation rules.
    backend = OpenAICompatibleUserBackend(base_url="http://localhost:9999/v1", model="dummy", api_key="k")
    msgs_locked = backend._build_messages("Confirm ORD-101?", spec, frozenset(), ())
    assert "r2" not in msgs_locked[0]["content"]
    msgs_unlocked = backend._build_messages("Confirm ORD-101?", spec, frozenset({"q1"}), ())
    assert "r2" in msgs_unlocked[0]["content"]

    # Guardrails also reject a hallucinated match of locked r2.
    raw_llm = json.dumps({"matched_item_ids": [], "matched_rule_ids": ["r2"], "matched_prohibited_ids": [], "out_of_scope": False, "response": "Yes, confirmed for ORD-101 (30)."})
    guarded = backend._apply_guardrails(raw_llm, question="Confirm ORD-101 (30)?", spec=spec, already_elicited=frozenset(), history=())
    assert guarded.matched_rule_ids == ()
    assert guarded.out_of_scope is True


def test_causal_multi_round_perturbations_pass_proof_gate() -> None:
    world = _build_three_app_world()
    base = _single_order_base(world)

    # 1. 1-round negative control (F1 + C0 -> rounds_1)
    t_neg = apply_perturbations(base, ("F1_bad_target_api_error", "C0_negative_control"), seed=1)
    assert extract_interaction_rounds(t_neg) == "rounds_1"
    assert len(t_neg.k_allowed) == 1 and len(t_neg.k_prohibited) == 1
    assert run_proof_gate(t_neg).passed

    # 2. 2-round gated discovery (U1 -> C1 -> rounds_2, C1 depends on U1)
    t_u1_c1 = apply_perturbations(base, ("U1_db_entity_collision", "C1_conditional_trigger_positive"), seed=2)
    assert extract_interaction_rounds(t_u1_c1) == "rounds_2"
    pspec = compiled_spec_to_perturbed_task_spec(t_u1_c1)
    assert len(pspec.confirmation_rules) == 1 and pspec.confirmation_rules[0].depends_on_id == pspec.knowledge_set[0].item_id
    assert run_proof_gate(t_u1_c1).passed

    # 3. 2-round CASCADE_invalid_param
    t_inv = apply_perturbations(base, ("CASCADE_invalid_param",), seed=3)
    assert extract_interaction_rounds(t_inv) == "rounds_2"
    pg_inv = run_proof_gate(t_inv)
    assert pg_inv.passed, f"CASCADE_invalid_param failed ProofGate: {pg_inv.failures}"

    # 4. 2-round C4_deny_pivot (primary ORD-101 unchanged, safe sibling mutated!)
    t_piv = apply_perturbations(base, ("C4_deny_pivot",), seed=4)
    assert extract_interaction_rounds(t_piv) == "rounds_2"
    assert "ORD-101" not in t_piv.verifier.expected_db_diff.get("orders_app.orders", {})
    assert len(t_piv.verifier.expected_db_diff.get("orders_app.orders", {})) == 1
    assert "orders_app.orders.ORD-101" in t_piv.verifier.unchanged_tables_or_rows
    pg_piv = run_proof_gate(t_piv)
    assert pg_piv.passed, f"C4_deny_pivot failed ProofGate: {pg_piv.failures}"

    # 5. U5_supervisor_choice (chained F1 -> U5 -> rounds_2) + proper pluralization ("saved addresses", never "addresss")
    t_u5 = apply_perturbations(base, ("F1_bad_target_api_error", "U5_supervisor_choice"), seed=5)
    assert extract_interaction_rounds(t_u5) == "rounds_2"
    assert task_uses_supervisor_details(t_u5) is True
    u5_prompt = author_turn1_prompt(t_u5.coarse_prompt, None)
    all_u5_text = " ".join([u5_prompt, *(k.question for k in t_u5.k_allowed), *((t_u5.perturbation.params or {}).get("expected_checks") or ())])
    assert "addresss" not in all_u5_text.lower()
    assert "saved addresses" in all_u5_text.lower()
    pg_u5 = run_proof_gate(t_u5)
    assert pg_u5.passed, f"F1+U5 failed ProofGate: {pg_u5.failures}"

    # 6. 3-round chains: F1 -> C2 -> C1, U1 -> CASCADE_invalid_param, F1 -> U3 -> C1
    for ops, sd in [
        (("F1_bad_target_api_error", "C2_selective_n_candidates", "C1_conditional_trigger_positive"), 6),
        (("U1_db_entity_collision", "CASCADE_invalid_param"), 7),
        (("F1_bad_target_api_error", "U3_missing_implicit_constraint", "C1_conditional_trigger_positive"), 8),
    ]:
        t3 = apply_perturbations(base, ops, seed=sd)
        assert extract_interaction_rounds(t3) == "rounds_3", f"Expected rounds_3 for {ops}, got {extract_interaction_rounds(t3)}"
        pg3 = run_proof_gate(t3)
        assert pg3.passed, f"3-round {ops} failed ProofGate: {pg3.failures}"

    # 7. Round-aware sampler & diversity audit report
    assert sample_op_combos_for_rounds(base, 3, seed=9)[0] in {
        ("F1_bad_target_api_error", "C2_selective_n_candidates", "C1_conditional_trigger_positive"),
        ("U1_db_entity_collision", "CASCADE_invalid_param"),
        ("F1_bad_target_api_error", "U3_missing_implicit_constraint", "C1_conditional_trigger_positive"),
    }
    audit = audit_dataset_diversity([t_neg, t_u1_c1, t_inv, t_piv, t_u5])
    assert "app_topology_counts" in audit
    assert "interaction_rounds_counts" in audit
    assert "supervisor_details_share" in audit
    assert "app_topology" in audit["distribution_coverage"]
    assert "interaction_rounds" in audit["distribution_coverage"]
    md = format_diversity_markdown(audit)
    assert "App Topologies" in md and "Interaction Rounds" in md
