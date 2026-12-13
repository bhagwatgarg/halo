"""TDD tests for Patch Set C: 4 domain-agnostic synthetic world primitives + zero-leakage gate."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from projects.appworld_ul.compiler.api_docs import CompiledApiError, build_api_doc
from projects.appworld_ul.compiler.consistency import validate_world_ir
from projects.appworld_ul.compiler.emitter import CompiledWorld
from projects.appworld_ul.compiler.schema import (
    AppIR,
    BlobStoreSpec,
    CollectionMembershipSpec,
    ColumnIR,
    EndpointIR,
    OwnerProfileIR,
    TableIR,
    WorldIR,
)
from projects.appworld_ul.datagen import world_gen
from projects.appworld_ul.datagen.balancer import extract_discovery_mode
from projects.appworld_ul.datagen.coherent_gen import _pick_companion_discovery_mode

REPO_ROOT = Path(__file__).resolve().parents[3]
# The home directory of the sample world's fictional vault user.
SYNTH_USER = "mpatel"
SYNTH_HOME = f"/home/{SYNTH_USER}/"


def _sample_world(*, strict_contract: bool = True, hierarchical_blob: bool = False) -> WorldIR:
    return WorldIR(
        schema_version="v2",
        world_id="synth_primitives_w1",
        domain="warehouse_catalog_ops",
        domain_tags=("ops", "catalog"),
        world_now="2026-06-15T12:00:00+00:00",
        strict_contract=strict_contract,
        owner_profile=OwnerProfileIR(
            name="Morgan Patel",
            email="morgan.patel@northstar-ops.example",
            handle="mpatel",
            role="operations_lead",
            timezone="UTC",
        ),
        response_dialect="paginated_items_has_more",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=[
            AppIR(
                name="catalog_hub",
                description="Manage item collections, inventory items, and event logs.",
                requires_login=True,
                tables=[
                    TableIR(
                        name="collections",
                        primary_key="collection_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="collection_id", col_type="str"),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="created_at", col_type="datetime"),
                        ],
                        seed_rows=[
                            {
                                "collection_id": "COL_1",
                                "title": "Priority Kits",
                                "owner_email": "morgan.patel@northstar-ops.example",
                                "created_at": "2026-06-14T09:00:00+00:00",
                            },
                            {
                                "collection_id": "COL_2",
                                "title": "Seasonal Bundles",
                                "owner_email": "morgan.patel@northstar-ops.example",
                                "created_at": "2026-05-20T10:00:00+00:00",
                            },
                        ],
                    ),
                    TableIR(
                        name="items",
                        primary_key="item_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="item_id", col_type="str"),
                            ColumnIR(name="name", col_type="str"),
                            ColumnIR(name="unit_cost", col_type="float"),
                            ColumnIR(name="stock_qty", col_type="int"),
                            ColumnIR(name="logged_at", col_type="datetime"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "item_id": "ITM_1",
                                "name": "Sensor Module A",
                                "unit_cost": 19.5,
                                "stock_qty": 40,
                                "logged_at": "2026-06-14T11:00:00+00:00",
                                "owner_email": "morgan.patel@northstar-ops.example",
                            },
                            {
                                "item_id": "ITM_2",
                                "name": "Relay Bracket B",
                                "unit_cost": 7.25,
                                "stock_qty": 120,
                                "logged_at": "2026-06-01T08:30:00+00:00",
                                "owner_email": "morgan.patel@northstar-ops.example",
                            },
                        ],
                    ),
                    TableIR(
                        name="collection_items",
                        primary_key="link_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="link_id", col_type="str"),
                            ColumnIR(name="collection_id", col_type="str", foreign_key="collections.collection_id"),
                            ColumnIR(name="item_id", col_type="str", foreign_key="items.item_id"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "link_id": "LNK_1",
                                "collection_id": "COL_1",
                                "item_id": "ITM_1",
                                "owner_email": "morgan.patel@northstar-ops.example",
                            },
                            {
                                "link_id": "LNK_2",
                                "collection_id": "COL_1",
                                "item_id": "ITM_2",
                                "owner_email": "morgan.patel@northstar-ops.example",
                            },
                        ],
                    ),
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", requires_auth=False),
                    EndpointIR(
                        name="list_collections",
                        kind="list_paginated",
                        table="collections",
                        date_column="created_at",
                    ),
                    EndpointIR(name="get_collection", kind="get_by_id", table="collections"),
                    EndpointIR(
                        name="list_items",
                        kind="list_paginated",
                        table="items",
                        date_column="logged_at",
                    ),
                    EndpointIR(name="get_item", kind="get_by_id", table="items"),
                    EndpointIR(
                        name="list_collection_members",
                        kind="collection_membership",
                        table="collection_items",
                        membership_spec=CollectionMembershipSpec(
                            table="collection_items",
                            action="list",
                            container_fk="collection_id",
                            member_fk="item_id",
                            container_target_table="collections",
                            member_target_table="items",
                        ),
                    ),
                    EndpointIR(
                        name="add_collection_member",
                        kind="collection_membership",
                        table="collection_items",
                        membership_spec=CollectionMembershipSpec(
                            table="collection_items",
                            action="add",
                            container_fk="collection_id",
                            member_fk="item_id",
                            container_target_table="collections",
                            member_target_table="items",
                        ),
                    ),
                ],
            ),
            AppIR(
                name="doc_vault",
                description="Store operational text reports and archives.",
                requires_login=True,
                tables=[
                    TableIR(
                        name="vault_files",
                        primary_key="file_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="file_id", col_type="str"),
                            ColumnIR(name="path", col_type="str"),
                            ColumnIR(name="content", col_type="str"),
                            ColumnIR(name="updated_at", col_type="datetime"),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "file_id": "FIL_1",
                                "path": f"{SYNTH_HOME}reports/q1.txt",
                                "content": "Q1 summary",
                                "updated_at": "2026-06-10T10:00:00+00:00",
                                "owner_email": "morgan.patel@northstar-ops.example",
                            },
                            {
                                "file_id": "FIL_2",
                                "path": f"{SYNTH_HOME}archive/old.txt",
                                "content": "Archived log",
                                "updated_at": "2025-05-01T10:00:00+00:00",
                                "owner_email": "morgan.patel@northstar-ops.example",
                            },
                        ],
                    ),
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", requires_auth=False),
                    EndpointIR(
                        name="list_files",
                        kind="blob_store",
                        table="vault_files",
                        blob_spec=BlobStoreSpec(
                            table="vault_files", action="list_path", hierarchical=hierarchical_blob
                        ),
                    ),
                    EndpointIR(
                        name="read_file",
                        kind="blob_store",
                        table="vault_files",
                        blob_spec=BlobStoreSpec(table="vault_files", action="read", hierarchical=hierarchical_blob),
                    ),
                    EndpointIR(
                        name="write_file",
                        kind="blob_store",
                        table="vault_files",
                        blob_spec=BlobStoreSpec(table="vault_files", action="write", hierarchical=hierarchical_blob),
                    ),
                ],
            ),
        ],
    )


def test_primitive_a_dense_rows_three_date_buckets_and_client_side_date_endpoints() -> None:
    w = _sample_world()
    expanded = world_gen.expand_world_rows(w, seed=7, dense_rows=True)
    world_now = datetime.fromisoformat(expanded.world_now)

    items_tbl = next(t for a in expanded.apps for t in a.tables if t.name == "items")
    assert 22 <= len(items_tbl.seed_rows) <= 38

    # Verify rows span 3 distinct date buckets: recent (<= 2d), medium (7..35d), prior year (>= 300d)
    ages_days = [
        (world_now - datetime.fromisoformat(str(r["logged_at"]))).total_seconds() / 86400.0
        for r in items_tbl.seed_rows
    ]
    assert any(0.0 <= d <= 3.0 for d in ages_days), f"Missing recent bucket: {ages_days[:5]}"
    assert any(6.0 <= d <= 35.0 for d in ages_days), f"Missing 7-30d bucket: {ages_days[:5]}"
    assert any(d >= 300.0 for d in ages_days), f"Missing prior-year bucket: {ages_days[:5]}"

    # Normalize >= 50% of dated endpoints to omit server-side date_from/date_to
    norm = world_gen.normalize_client_side_date_endpoints(expanded, seed=7)
    dated_list_eps = [
        e
        for a in norm.apps
        for e in a.endpoints
        if e.kind in ("list_paginated", "search")
        and any(c.col_type == "datetime" for t in a.tables if t.name == e.table for c in t.columns)
    ]
    omitted = [e for e in dated_list_eps if e.date_column is None]
    assert len(omitted) >= (len(dated_list_eps) + 1) // 2

    # API doc must omit date_from/date_to and note client-side filtering
    app_hub = next(a for a in norm.apps if a.name == "catalog_hub")
    omitted_ep = omitted[0]
    table_map = {(a.name, t.name): t for a in norm.apps for t in a.tables}
    doc = build_api_doc(norm, app_hub, omitted_ep, is_mutating=False, table_map=table_map)
    param_names = {p["name"] for p in doc["parameters"]}
    assert "date_from" not in param_names and "date_to" not in param_names
    assert doc["response_schemas"].get("client_side_date_filter") is True
    assert "client-side" in doc["description"].lower()


def test_primitive_b_inline_member_ids_and_per_endpoint_auth_asymmetry() -> None:
    w = _sample_world()
    norm = world_gen.normalize_container_member_ids_and_auth_asymmetry(w, seed=11)

    # Container list & get_by_id should declare inline_member_ids
    hub = next(a for a in norm.apps if a.name == "catalog_hub")
    list_col_ep = next(e for e in hub.endpoints if e.name == "list_collections")
    get_col_ep = next(e for e in hub.endpoints if e.name == "get_collection")
    assert list_col_ep.inline_member_ids == ("collection_items", "collection_id", "item_id")
    assert get_col_ep.inline_member_ids == ("collection_items", "collection_id", "item_id")

    # At least one get_by_id endpoint must be requires_auth=False while list/write stay requires_auth=True
    get_eps = [e for a in norm.apps for e in a.endpoints if e.kind == "get_by_id"]
    assert any(not e.requires_auth for e in get_eps)
    assert all(e.requires_auth for e in hub.endpoints if e.kind in ("list_paginated", "collection_membership"))

    # Compile and verify runtime returns member_ids array without inlining child attributes
    cw = CompiledWorld(norm)
    pwd = cw.apps["catalog_hub"].credentials["password"]
    tok = cw.apps["catalog_hub"].call("login", username="morgan.patel@northstar-ops.example", password=pwd)["access_token"]
    cols = cw.apps["catalog_hub"].call("list_collections", access_token=tok, page_index=0, page_limit=5)["items"]
    col1 = next(r for r in cols if r["collection_id"] == "COL_1")
    assert col1["member_ids"] == ["ITM_1", "ITM_2"]
    assert "unit_cost" not in col1

    # Public get_by_id endpoint works WITHOUT access_token and rejects unexpected access_token with 422
    public_ep = next(e for e in get_eps if not e.requires_auth)
    pk_col = next(t.primary_key for t in hub.tables if t.name == public_ep.table)
    first_pk = next(t.seed_rows[0][pk_col] for t in hub.tables if t.name == public_ep.table)
    ok_res = cw.apps["catalog_hub"].call(public_ep.name, **{pk_col: first_pk})
    assert "error" not in ok_res
    with pytest.raises(CompiledApiError) as exc_info:
        cw.apps["catalog_hub"].call(public_ep.name, **{pk_col: first_pk, "access_token": tok})
    assert exc_info.value.status_code == 422


def test_primitive_c_companion_comms_directory_disjoint_relationships() -> None:
    w = _sample_world()
    aug = world_gen.attach_companion_comms_directory_app(w, seed=19)
    comp = next((a for a in aug.apps if a.name == "comms_directory"), None)
    assert comp is not None
    tbl_names = {t.name for t in comp.tables}
    assert {"inbox_messages", "directory_contacts"}.issubset(tbl_names)

    contacts_tbl = next(t for t in comp.tables if t.name == "directory_contacts")
    rels = {r["relationship"] for r in contacts_tbl.seed_rows}
    assert len(rels) >= 3
    msgs_tbl = next(t for t in comp.tables if t.name == "inbox_messages")
    assert any("=>" in str(r["body"]) for r in msgs_tbl.seed_rows)

    # World validates cleanly and compiles
    rep = validate_world_ir(aug, min_apps=1, max_apps=6, run_runtime_smoke=True)
    assert rep.ok, f"Validation failed: {[(i.code, i.path, i.message) for i in rep.issues]}"


def test_primitive_d_hierarchical_blob_store_mixed_dirs_files_and_tilde_normalization() -> None:
    w = _sample_world(hierarchical_blob=True)
    expanded = world_gen.expand_world_rows(w, seed=23)
    vault_tbl = next(t for a in expanded.apps for t in a.tables if t.name == "vault_files")
    assert 20 <= len(vault_tbl.seed_rows) <= 40
    paths = [str(r["path"]) for r in vault_tbl.seed_rows]
    assert all(p.startswith(SYNTH_HOME) for p in paths)
    subdirs = {p.split("/")[3] for p in paths if len(p.split("/")) > 4}
    assert len(subdirs) >= 3

    cw = CompiledWorld(expanded)
    pwd = cw.apps["doc_vault"].credentials["password"]
    tok = cw.apps["doc_vault"].call("login", username="morgan.patel@northstar-ops.example", password=pwd)["access_token"]

    # Non-recursive list at ~/ returns mixed dirs & files with canonical SYNTH_HOME paths
    res_all = cw.apps["doc_vault"].call("list_files", access_token=tok, prefix="~/", page_index=0, page_limit=5)
    assert "error" not in res_all, res_all
    items_all = res_all["items"]
    assert any(it.get("entry_type") == "dir" for it in items_all)
    assert any(it.get("entry_type") == "file" for it in items_all)
    assert all(str(it["path"]).startswith(SYNTH_HOME) for it in items_all)

    # Recursive entry_type='files' returns exact file count without directory double-counting
    all_files = []
    pg = 0
    while True:
        page = cw.apps["doc_vault"].call(
            "list_files", access_token=tok, prefix="~/", entry_type="files", recursive=True, page_index=pg, page_limit=5
        )
        all_files.extend(page["items"])
        if not page.get("has_more"):
            break
        pg += 1
    assert len(all_files) == len(vault_tbl.seed_rows)
    assert all(it.get("entry_type") == "file" for it in all_files)

    # Reading via ~/ alias resolves to the canonical SYNTH_HOME path
    first_rel = "~/" + paths[0].removeprefix(SYNTH_HOME)
    read_res = cw.apps["doc_vault"].call("read_file", access_token=tok, path=first_rel)
    assert read_res.get("path") == paths[0]


def test_unprompted_cross_app_clue_discovery_mode_wiring() -> None:
    mock_task = SimpleNamespace(task_plan_ir=SimpleNamespace(discovery_mode="unprompted_cross_app_clue"))
    assert extract_discovery_mode(mock_task) == "unprompted_cross_app_clue"
    assert (
        _pick_companion_discovery_mode(
            "hub_note_message",
            has_companion_comms=True,
            attempt_idx=1,
            target_type="missing_user_detail",
        )
        == "unprompted_cross_app_clue"
    )
    assert (
        _pick_companion_discovery_mode(
            "direct_named",
            has_companion_comms=True,
            attempt_idx=0,
            target_type="task_relevant_confirmation",
        )
        == "unprompted_cross_app_clue"
    )
    assert (
        _pick_companion_discovery_mode(
            "hub_note_message",
            has_companion_comms=False,
            attempt_idx=0,
            target_type="missing_user_detail",
        )
        == "hub_note_message"
    )


def test_zero_benchmark_app_name_leakage_in_generator_and_tests() -> None:
    targets = [
        REPO_ROOT / "projects/appworld_ul/compiler/emitter.py",
        REPO_ROOT / "projects/appworld_ul/compiler/api_docs.py",
        REPO_ROOT / "projects/appworld_ul/datagen/world_gen.py",
        REPO_ROOT / "projects/appworld_ul/datagen/coherent_gen.py",
        REPO_ROOT / "projects/appworld_ul/tests/test_patch_set_c_synthetic_primitives.py",
    ]
    # Build forbidden tokens without embedding raw benchmark names as literals in generator/test code.
    strict_forbidden = tuple(
        "".join(parts)
        for parts in (
            ("ven", "mo"),
            ("spot", "ify"),
            ("split", "wise"),
            ("simple", "_note"),
            ("todo", "ist"),
            ("gm", "ail"),
            ("ama", "zon"),
        )
    )
    pattern = re.compile(r"\b(?:" + "|".join(strict_forbidden) + r")\b", re.IGNORECASE)
    for path in targets:
        text = path.read_text(encoding="utf-8")
        hits = pattern.findall(text)
        assert not hits, f"Benchmark leakage in {path.name}: {hits}"
