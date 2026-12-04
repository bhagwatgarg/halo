"""Tests for WorldIR Pydantic v2 schema, consistency compiler, formal state-machine verifier, and primitives."""

import pytest
from pydantic import ValidationError

from projects.appworld_ul.compiler.consistency import validate_world_ir
from projects.appworld_ul.compiler.emitter import CompiledApiError, compile_world, extract_records
from projects.appworld_ul.compiler.schema import (
    AlsoUpdateRule,
    AppIR,
    BatchFromCollectionSpec,
    BlobStoreSpec,
    CollectionMembershipSpec,
    ColumnIR,
    DeltaRule,
    EmitRowRule,
    EndpointIR,
    OwnerProfileIR,
    StateMachineIR,
    TableIR,
    TransitionRule,
    ValidatorRule,
    WorldIR,
)
from projects.appworld_ul.tests.fixtures.reference_worlds import build_deskops_studio_world


def _mini_world(
    *,
    apps: list[AppIR] | None = None,
    domain: str = "warehouse_ops",
    world_now: str = "2025-09-01T12:00:00-05:00",
) -> WorldIR:
    owner = "lead@warehouse.io"
    if apps is None:
        apps = [
            AppIR(
                name="stock_core",
                description="Inventory and orders.",
                domain_tags=("inventory",),
                tables=[
                    TableIR(
                        name="skus",
                        primary_key="sku_id",
                        columns=[
                            ColumnIR(name="sku_id", col_type="str"),
                            ColumnIR(name="name", col_type="str"),
                            ColumnIR(name="stock", col_type="int"),
                        ],
                        seed_rows=[
                            {"sku_id": "SKU-1", "name": "Sensor", "stock": 5},
                            {"sku_id": "SKU-2", "name": "Valve", "stock": 1},
                        ],
                    ),
                    TableIR(
                        name="orders",
                        primary_key="order_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="order_id", col_type="str"),
                            ColumnIR(
                                name="status",
                                col_type="enum",
                                enum_values=("draft", "submitted", "closed"),
                            ),
                            ColumnIR(name="sku_id", col_type="str", foreign_key="skus.sku_id"),
                            ColumnIR(name="qty", col_type="int"),
                            ColumnIR(name="created_at", col_type="datetime"),
                            ColumnIR(name="updated_at", col_type="datetime"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "order_id": "ORD-1",
                                "status": "draft",
                                "sku_id": "SKU-1",
                                "qty": 2,
                                "created_at": "2025-08-10T09:00:00-05:00",
                                "updated_at": "2025-08-20T09:00:00-05:00",
                                "owner_email": owner,
                            }
                        ],
                    ),
                ],
                state_machines=[
                    StateMachineIR(
                        name="order_sm",
                        table="orders",
                        status_column="status",
                        states=("draft", "submitted", "closed"),
                        initial_states=("draft",),
                        terminal_states=("closed",),
                        transitions=[
                            TransitionRule(from_state="draft", to_state="submitted", action_name="submit"),
                            TransitionRule(from_state="submitted", to_state="closed", action_name="close"),
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login"),
                    EndpointIR(name="list_skus", kind="list_paginated", table="skus"),
                    EndpointIR(name="list_orders", kind="list_paginated", table="orders"),
                    EndpointIR(
                        name="transition_order", kind="state_transition", table="orders", state_machine="order_sm"
                    ),
                ],
            )
        ]
    return WorldIR(
        world_id="mini_warehouse",
        domain=domain,
        domain_tags=("warehouse",),
        world_now=world_now,
        owner_profile=OwnerProfileIR(
            name="Alex Kim",
            email=owner,
            handle="akim",
            role="ops",
            timezone="America/Chicago",
        ),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=apps,
    )


def test_schema_validation_rejects_naive_world_now_and_extra_fields() -> None:
    with pytest.raises(ValidationError, match="timezone"):
        _mini_world(world_now="2025-09-01T12:00:00")

    with pytest.raises(ValidationError):
        OwnerProfileIR(
            name="Alex Kim",
            email="a@b.io",
            handle="akim",
            role="ops",
            timezone="UTC",
            unexpected_extra="nope",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError, match="enum_values"):
        ColumnIR(name="status", col_type="enum")


def test_banlists_avoid_names_and_avoid_endpoints() -> None:
    w = build_deskops_studio_world()
    assert validate_world_ir(w).ok

    for bad_name in ("spotify", "simplenote", "file_system", "gmail_mail"):
        w_bad = _mini_world()
        w_bad.apps[0].name = bad_name
        rep = validate_world_ir(w_bad, enforce_app_count=False, run_runtime_smoke=False)
        assert any(i.code == "BANLIST_APP_NAME" for i in rep.issues), f"Failed to ban {bad_name}"

    w_custom = _mini_world()
    rep_avoid = validate_world_ir(
        w_custom,
        avoid_names={"stock_core"},
        avoid_endpoints={"list_orders"},
        enforce_app_count=False,
        run_runtime_smoke=False,
    )
    codes = {i.code for i in rep_avoid.issues}
    assert "BANLIST_APP_NAME" in codes
    assert "AVOID_ENDPOINT" in codes


def test_fk_transitive_owner_chronology_numerics_and_read_visibility() -> None:
    # 1. Cross-app transitive owner mismatch
    w = build_deskops_studio_world()
    po_tbl = next(t for a in w.apps if a.name == "desk_procure" for t in a.tables if t.name == "purchase_orders")
    po_tbl.seed_rows[0]["owner_email"] = "intruder@other.io"
    rep = validate_world_ir(w, run_runtime_smoke=False)
    assert any(i.code == "TRANSITIVE_OWNER_MISMATCH" for i in rep.issues)

    # 2. Broken FK seed
    w_fk = _mini_world()
    w_fk.apps[0].tables[1].seed_rows[0]["sku_id"] = "SKU-MISSING"
    rep_fk = validate_world_ir(w_fk, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "BROKEN_FK_SEED" for i in rep_fk.issues)

    # 3. Chronological date violation & historical after world_now
    w_dt = _mini_world()
    w_dt.apps[0].tables[1].seed_rows[0]["updated_at"] = "2025-08-01T09:00:00-05:00"
    rep_dt = validate_world_ir(w_dt, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "CHRONOLOGICAL_ORDER_VIOLATION" for i in rep_dt.issues)

    w_future = _mini_world()
    w_future.apps[0].tables[1].seed_rows[0]["updated_at"] = "2026-01-01T09:00:00-05:00"
    rep_fut = validate_world_ir(w_future, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "HISTORICAL_DATE_AFTER_WORLD_NOW" for i in rep_fut.issues)

    # 4. Negative numeric check
    w_neg = _mini_world()
    w_neg.apps[0].tables[0].seed_rows[0]["stock"] = -3
    rep_neg = validate_world_ir(w_neg, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "NEGATIVE_NUMERIC" for i in rep_neg.issues)

    # 5. Read-visibility rejection when referenced column has no read endpoint
    w_vis = build_deskops_studio_world()
    procure = next(a for a in w_vis.apps if a.name == "desk_procure")
    procure.endpoints = [ep for ep in procure.endpoints if ep.name != "list_budgets"]
    rep_vis = validate_world_ir(w_vis, run_runtime_smoke=False)
    assert any(i.code == "FIELD_NOT_READ_VISIBLE" for i in rep_vis.issues)


def test_double_execution_byte_determinism() -> None:
    w = build_deskops_studio_world()
    rep = validate_world_ir(w, run_runtime_smoke=True)
    assert rep.ok, rep.issues

    cw1 = compile_world(w.model_copy(deep=True))
    cw2 = compile_world(w.model_copy(deep=True))
    try:
        assert cw1.dump_canonical_bytes() == cw2.dump_canonical_bytes()
    finally:
        cw1.close()
        cw2.close()


def test_exhaustive_state_machine_verification() -> None:
    # 1. Valid lifecycle passes
    w_ok = _mini_world()
    assert validate_world_ir(w_ok, enforce_app_count=False, run_runtime_smoke=True).ok

    # 2. Unreachable orphan state rejected
    w_unreach = _mini_world()
    w_unreach.apps[0].tables[1].columns[1] = ColumnIR(
        name="status", col_type="enum", enum_values=("draft", "submitted", "closed", "orphan")
    )
    w_unreach.apps[0].state_machines[0] = StateMachineIR(
        name="order_sm",
        table="orders",
        status_column="status",
        states=("draft", "submitted", "closed", "orphan"),
        initial_states=("draft",),
        terminal_states=("closed",),
        transitions=[
            TransitionRule(from_state="draft", to_state="submitted", action_name="submit"),
            TransitionRule(from_state="submitted", to_state="closed", action_name="close"),
            TransitionRule(from_state="orphan", to_state="closed", action_name="recover"),
        ],
    )
    rep = validate_world_ir(w_unreach, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "UNREACHABLE_STATE" for i in rep.issues)

    # 3. Terminal state with outgoing edge rejected
    w_term = _mini_world()
    w_term.apps[0].state_machines[0].transitions.append(
        TransitionRule(from_state="closed", to_state="draft", action_name="reopen")
    )
    rep = validate_world_ir(w_term, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "TERMINAL_HAS_OUTGOING_EDGE" for i in rep.issues)

    # 4. Deadlock non-terminal state rejected
    w_dead = _mini_world()
    w_dead.apps[0].state_machines[0].transitions = [
        TransitionRule(from_state="draft", to_state="submitted", action_name="submit")
    ]
    rep = validate_world_ir(w_dead, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "DEADLOCK_STATE" for i in rep.issues)

    # 5. Livelock trap-cycle rejected (review <-> hold with no exit to terminal)
    w_live = _mini_world()
    w_live.apps[0].tables[1].columns[1] = ColumnIR(
        name="status", col_type="enum", enum_values=("draft", "review", "hold", "closed")
    )
    w_live.apps[0].state_machines[0] = StateMachineIR(
        name="order_sm",
        table="orders",
        status_column="status",
        states=("draft", "review", "hold", "closed"),
        initial_states=("draft",),
        terminal_states=("closed",),
        transitions=[
            TransitionRule(from_state="draft", to_state="review", action_name="review"),
            TransitionRule(from_state="review", to_state="hold", action_name="hold"),
            TransitionRule(from_state="hold", to_state="review", action_name="resume"),
            TransitionRule(from_state="draft", to_state="closed", action_name="close"),
        ],
    )
    rep = validate_world_ir(w_live, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "LIVELOCK_TRAP_CYCLE" for i in rep.issues)

    # 6. Illegal self-loop rejected unless allow_self_loop=True
    w_loop = _mini_world()
    w_loop.apps[0].state_machines[0].transitions.append(
        TransitionRule(from_state="draft", to_state="draft", action_name="touch", allow_self_loop=False)
    )
    rep_bad_loop = validate_world_ir(w_loop, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "ILLEGAL_SELF_LOOP" for i in rep_bad_loop.issues)

    w_loop.apps[0].state_machines[0].transitions[-1].allow_self_loop = True
    assert validate_world_ir(w_loop, enforce_app_count=False, run_runtime_smoke=True).ok

    # 7. Duplicate & conflicting transitions rejected
    w_dup = _mini_world()
    w_dup.apps[0].state_machines[0].transitions.append(
        TransitionRule(from_state="draft", to_state="submitted", action_name="submit")
    )
    rep_dup = validate_world_ir(w_dup, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "DUPLICATE_TRANSITION" for i in rep_dup.issues)

    w_conf = _mini_world()
    w_conf.apps[0].state_machines[0].transitions.append(
        TransitionRule(from_state="draft", to_state="closed", action_name="submit")
    )
    rep_conf = validate_world_ir(w_conf, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "CONFLICTING_TRANSITION" for i in rep_conf.issues)

    # 8. Ghost enum state rejected
    w_ghost = _mini_world()
    w_ghost.apps[0].state_machines[0] = StateMachineIR(
        name="order_sm",
        table="orders",
        status_column="status",
        states=("draft", "submitted", "closed", "ghost_state"),
        initial_states=("draft",),
        terminal_states=("closed",),
        transitions=w_ghost.apps[0].state_machines[0].transitions,
    )
    rep_ghost = validate_world_ir(w_ghost, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "SM_ENUM_MISMATCH" for i in rep_ghost.issues)

    # 9. Bad side-effect column / delta / emit_row rejected
    w_side = _mini_world()
    w_side.apps[0].state_machines[0].transitions[0].delta.append(
        DeltaRule(
            target_table="skus",
            target_column="name",  # non-numeric
            lookup_key_column="sku_id",
            source_key_field="sku_id",
            amount_expr="-1",
        )
    )
    w_side.apps[0].state_machines[0].transitions[0].also_update.append(
        AlsoUpdateRule(
            target_table="skus",
            lookup_key_column="sku_id",
            source_key_field="sku_id",
            set_fields={"missing_col": 1},
        )
    )
    w_side.apps[0].state_machines[0].transitions[0].emit_row.append(
        EmitRowRule(target_table="skus", row_template={"sku_id": "$auto_id"})
    )
    rep_side = validate_world_ir(w_side, enforce_app_count=False, run_runtime_smoke=False)
    side_codes = {i.code for i in rep_side.issues}
    assert "NON_NUMERIC_DELTA_COLUMN" in side_codes
    assert "BAD_ALSO_UPDATE_COLUMN" in side_codes
    assert "INCOMPLETE_EMIT_ROW" in side_codes

    # 10. Runtime transactional smoke walk & atomic rollback on invalid jump and terminal exit
    w_rt = build_deskops_studio_world()
    cw = compile_world(w_rt)
    try:
        creds = cw.apps["desk_procure"].credentials
        assert set(creds.keys()) == {"account_name", "password"}
        tok = cw.apps["desk_procure"].login(username=w_rt.owner_profile.email, password=creds["password"])["access_token"]
        # Valid path: open -> approved -> fulfilled
        cw.apps["desk_procure"].transition_po(access_token=tok, po_id="PO-401", action_name="approve")
        cw.apps["desk_procure"].transition_po(access_token=tok, po_id="PO-401", action_name="fulfill")
        pre_bytes = cw.dump_canonical_bytes()
        # Exit from terminal 'fulfilled' must fail AND leave DB byte-identical
        with pytest.raises(CompiledApiError, match="terminal state"):
            cw.apps["desk_procure"].transition_po(access_token=tok, po_id="PO-401", action_name="cancel")
        assert cw.dump_canonical_bytes() == pre_bytes
    finally:
        cw.close()


def test_complex_primitives_batch_membership_and_blob_store_safety() -> None:
    owner = "ops@factory.io"
    now = "2025-10-01T10:00:00+00:00"
    app = AppIR(
        name="supply_hub",
        description="Staging cart batching, group memberships, and blob vault.",
        tables=[
            TableIR(
                name="skus",
                primary_key="sku_id",
                columns=[
                    ColumnIR(name="sku_id", col_type="str"),
                    ColumnIR(name="stock", col_type="int"),
                ],
                seed_rows=[
                    {"sku_id": "S1", "stock": 10},
                    {"sku_id": "S2", "stock": 2},
                ],
            ),
            TableIR(
                name="cart",
                primary_key="cart_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="cart_id", col_type="str"),
                    ColumnIR(name="sku_id", col_type="str", foreign_key="skus.sku_id"),
                    ColumnIR(name="qty", col_type="int"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {"cart_id": "C1", "sku_id": "S1", "qty": 3, "owner_email": owner},
                    {"cart_id": "C2", "sku_id": "S2", "qty": 9, "owner_email": owner},  # exceeds stock=2!
                ],
            ),
            TableIR(
                name="batches",
                primary_key="batch_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="batch_id", col_type="str"),
                    ColumnIR(name="item_count", col_type="int"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[],
            ),
            TableIR(
                name="batch_items",
                primary_key="bi_id",
                columns=[
                    ColumnIR(name="bi_id", col_type="str"),
                    ColumnIR(name="batch_id", col_type="str", foreign_key="batches.batch_id"),
                    ColumnIR(name="sku_id", col_type="str", foreign_key="skus.sku_id"),
                    ColumnIR(name="qty", col_type="int"),
                ],
                seed_rows=[],
            ),
            TableIR(
                name="teams",
                primary_key="team_id",
                columns=[ColumnIR(name="team_id", col_type="str"), ColumnIR(name="name", col_type="str")],
                seed_rows=[{"team_id": "T1", "name": "Alpha"}],
            ),
            TableIR(
                name="team_skus",
                primary_key="ts_id",
                columns=[
                    ColumnIR(name="ts_id", col_type="str"),
                    ColumnIR(name="team_id", col_type="str", foreign_key="teams.team_id"),
                    ColumnIR(name="sku_id", col_type="str", foreign_key="skus.sku_id"),
                ],
                seed_rows=[],
            ),
            TableIR(
                name="blobs",
                primary_key="blob_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="blob_id", col_type="str"),
                    ColumnIR(name="path", col_type="str"),
                    ColumnIR(name="content", col_type="str"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[{"blob_id": "B1", "path": "/docs/spec.txt", "content": "ok", "owner_email": owner}],
            ),
            TableIR(
                name="blob_links",
                primary_key="link_id",
                columns=[
                    ColumnIR(name="link_id", col_type="str"),
                    ColumnIR(name="blob_id", col_type="str", foreign_key="blobs.blob_id"),
                    ColumnIR(name="path", col_type="str"),
                    ColumnIR(name="target_table", col_type="str"),
                    ColumnIR(name="target_id", col_type="str"),
                ],
                seed_rows=[],
            ),
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(name="list_skus", kind="list_paginated", table="skus"),
            EndpointIR(
                name="commit_cart",
                kind="batch_from_collection",
                table="batches",
                batch_spec=BatchFromCollectionSpec(
                    collection_table="cart",
                    collection_owner_column="owner_email",
                    parent_table="batches",
                    parent_field_mapping={"item_count": "$count"},
                    child_table="batch_items",
                    child_parent_fk="batch_id",
                    child_field_mapping={"sku_id": "$item.sku_id", "qty": "$item.qty"},
                    per_item_validators=[
                        ValidatorRule(
                            kind="qty_lte_stock",
                            field="qty",
                            target_table="skus",
                            lookup_field="sku_id",
                            compare_field="stock",
                        )
                    ],
                    per_item_delta=[
                        DeltaRule(
                            target_table="skus",
                            target_column="stock",
                            lookup_key_column="sku_id",
                            source_key_field="sku_id",
                            amount_expr="-qty",
                            min_value=0.0,
                        )
                    ],
                    clear_collection=True,
                ),
            ),
            EndpointIR(
                name="add_team_sku",
                kind="collection_membership",
                table="team_skus",
                membership_spec=CollectionMembershipSpec(
                    table="team_skus", action="add", container_fk="team_id", member_fk="sku_id"
                ),
            ),
            EndpointIR(
                name="rm_team_sku",
                kind="collection_membership",
                table="team_skus",
                membership_spec=CollectionMembershipSpec(
                    table="team_skus", action="remove", container_fk="team_id", member_fk="sku_id"
                ),
            ),
            EndpointIR(
                name="list_team_skus",
                kind="collection_membership",
                table="team_skus",
                membership_spec=CollectionMembershipSpec(
                    table="team_skus", action="list", container_fk="team_id", member_fk="sku_id"
                ),
            ),
            EndpointIR(
                name="write_blob",
                kind="blob_store",
                table="blobs",
                blob_spec=BlobStoreSpec(table="blobs", action="write"),
            ),
            EndpointIR(
                name="attach_blob",
                kind="blob_store",
                table="blobs",
                blob_spec=BlobStoreSpec(
                    table="blobs",
                    action="attach_to_record",
                    attachment_table="blob_links",
                    allowed_target_tables=("skus",),
                ),
            ),
        ],
    )
    w = WorldIR(
        world_id="factory_test",
        domain="supply",
        world_now=now,
        owner_profile=OwnerProfileIR(name="O", email=owner, handle="o", role="ops", timezone="UTC"),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=[app],
    )
    assert validate_world_ir(w, enforce_app_count=False).ok

    cw = compile_world(w)
    try:
        tok = cw.apps["supply_hub"].login(username=owner, password=cw.apps["supply_hub"].credentials["password"])[
            "access_token"
        ]
        # 1. Batch commit must roll back 100% (including item #1 stock decrement!) when item #2 fails stock check
        pre = cw.dump_canonical_bytes()
        with pytest.raises(CompiledApiError, match="OUT_OF_STOCK"):
            cw.apps["supply_hub"].commit_cart(access_token=tok, owner_email=owner)
        assert cw.dump_canonical_bytes() == pre

        # 2. Collection membership add, duplicate error, list, remove, missing error, FK check
        cw.apps["supply_hub"].add_team_sku(access_token=tok, team_id="T1", sku_id="S1")
        assert len(extract_records(cw.apps["supply_hub"].list_team_skus(access_token=tok, team_id="T1"))) == 1
        with pytest.raises(CompiledApiError, match="DUPLICATE_MEMBERSHIP"):
            cw.apps["supply_hub"].add_team_sku(access_token=tok, team_id="T1", sku_id="S1")
        with pytest.raises(CompiledApiError, match="FK_NOT_FOUND"):
            cw.apps["supply_hub"].add_team_sku(access_token=tok, team_id="T1", sku_id="S-MISSING")
        cw.apps["supply_hub"].rm_team_sku(access_token=tok, team_id="T1", sku_id="S1")
        with pytest.raises(CompiledApiError, match="MEMBERSHIP_NOT_FOUND"):
            cw.apps["supply_hub"].rm_team_sku(access_token=tok, team_id="T1", sku_id="S1")

        # 3. Blob store traversal & attachment FK check
        with pytest.raises(CompiledApiError, match="PATH_TRAVERSAL"):
            cw.apps["supply_hub"].write_blob(access_token=tok, path="/docs/../../etc/passwd", content="x")
        with pytest.raises(CompiledApiError, match="FK_NOT_FOUND"):
            cw.apps["supply_hub"].attach_blob(
                access_token=tok, path="/docs/spec.txt", target_table="skus", target_id="S-NOPE"
            )
        cw.apps["supply_hub"].attach_blob(access_token=tok, path="/docs/spec.txt", target_table="skus", target_id="S1")
    finally:
        cw.close()
