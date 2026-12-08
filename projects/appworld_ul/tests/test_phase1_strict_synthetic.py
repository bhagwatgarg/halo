"""TDD tests for Phase 1 strict synthetic GRPO dataset upgrade (all 6 hooks + CLI wiring)."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any
from unittest.mock import patch

import pytest

from projects.appworld_ul.compiler.api_docs import (
    CompiledApiError,
    build_allowed_params,
    build_api_doc,
    build_endpoint_aliases,
)
from projects.appworld_ul.compiler.consistency import validate_world_ir
from projects.appworld_ul.compiler.emitter import compile_world
from projects.appworld_ul.compiler.oracle_helpers import oracle_helper_lines, with_oracle_helpers
from projects.appworld_ul.compiler.runtime import WorldRuntime
from projects.appworld_ul.compiler.schema import (
    AppIR,
    BlobStoreSpec,
    CoarsePromptSpec,
    CollectionMembershipSpec,
    ColumnIR,
    CompiledTaskSpec,
    EndpointIR,
    KnowledgePairSpec,
    OwnerProfileIR,
    PerturbationSpec,
    PlanStepIR,
    StateMachineIR,
    TableIR,
    TaskPlanIR,
    TransitionRule,
    VerifierSpec,
    WorldIR,
    WorldLexiconIR,
)
from projects.appworld_ul.compiler.schema_helpers import build_table_map, is_mutating_endpoint
from projects.appworld_ul.datagen import coherent_gen
from projects.appworld_ul.datagen.coherent_gen import (
    _RECORD_CHOICE_TYPES,
    _UNIFIED_TO_OP,
    _resolve_slot_spec,
    _rules_for,
    generate_coherent_task,
    generate_coherent_tasks_for_world,
)
from projects.appworld_ul.datagen.record_choice import find_candidate_groups
from projects.appworld_ul.datagen.verification import SlotContext, verify_candidate
from projects.appworld_ul.datagen.world_gen import expand_world_rows, generate_world
from projects.appworld_ul.llm.decision import _COHERENT_SCENARIO_QUESTIONS, DecisionGate, DecisionReport
from projects.appworld_ul.scripts import generate as generate_cli
from projects.appworld_ul.user_sim.perturb_core import UNIFIED_TO_CATEGORY


def _strict_world(
    *,
    strict_contract: bool = True,
    api_messiness: str = "unguarded",
    error_dialect: str = "http_status_dict",
    naming_style: str = "snake_case",
    login_identifier: str = "email",
    page_size: int = 4,
    num_orders: int = 2,
) -> WorldIR:
    owner = OwnerProfileIR(
        name="Maya Lin", email="maya.lin@example.org", handle="mlin", role="designer", timezone="UTC"
    )
    order_rows = [
        {
            "order_id": f"ORD-{100 + i}",
            "owner_email": owner.email,
            "item_title": f"Item {i}",
            "amount": float(50 + i * 25),
            "qty": i + 1,
            "expedited": bool(i % 2 == 0),
            "status": "pending" if i % 2 == 0 else "shipped",
            "scheduled_at": f"2025-05-{10 + (i % 15):02d}T10:00:00+00:00",
        }
        for i in range(num_orders)
    ]
    return WorldIR(
        world_id="strict_shop_w1",
        domain="online_orders",
        world_now="2025-05-10T10:00:00+00:00",
        owner_profile=owner,
        response_dialect="paginated_items_has_more",
        error_dialect=error_dialect,  # type: ignore[arg-type]
        api_messiness=api_messiness,  # type: ignore[arg-type]
        page_size=page_size,  # type: ignore[arg-type]
        naming_style=naming_style,  # type: ignore[arg-type]
        id_style="prefixed",
        strict_contract=strict_contract,
        world_lexicon=WorldLexiconIR(missing_capabilities=["automated PDF invoice export"]),
        apps=[
            AppIR(
                name="shop",
                description="Order management app.",
                requires_login=True,
                login_identifier=login_identifier,  # type: ignore[arg-type]
                tables=[
                    TableIR(
                        name="orders",
                        primary_key="order_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="order_id", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="item_title", col_type="str"),
                            ColumnIR(name="amount", col_type="float"),
                            ColumnIR(name="qty", col_type="int"),
                            ColumnIR(name="expedited", col_type="bool"),
                            ColumnIR(name="status", col_type="enum", enum_values=("pending", "shipped", "cancelled")),
                            ColumnIR(name="scheduled_at", col_type="datetime"),
                        ],
                        seed_rows=order_rows,
                    ),
                    TableIR(
                        name="wishlists",
                        primary_key="wishlist_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="wishlist_id", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="title", col_type="str"),
                        ],
                        seed_rows=[
                            {"wishlist_id": "WL-1", "owner_email": owner.email, "title": "Summer"},
                            {"wishlist_id": "WL-2", "owner_email": owner.email, "title": "Winter"},
                        ],
                    ),
                    TableIR(
                        name="wishlist_items",
                        primary_key="link_id",
                        columns=[
                            ColumnIR(name="link_id", col_type="str"),
                            ColumnIR(name="wishlist_id", col_type="str", foreign_key="wishlists.wishlist_id"),
                            ColumnIR(name="order_id", col_type="str", foreign_key="orders.order_id"),
                        ],
                        seed_rows=[
                            {"link_id": "LNK-1", "wishlist_id": "WL-1", "order_id": order_rows[0]["order_id"]},
                            {
                                "link_id": "LNK-2",
                                "wishlist_id": "WL-2",
                                "order_id": order_rows[-1]["order_id"],
                            },
                        ],
                    ),
                    TableIR(
                        name="files",
                        primary_key="file_id",
                        columns=[
                            ColumnIR(name="file_id", col_type="str"),
                            ColumnIR(name="path", col_type="str"),
                            ColumnIR(name="content", col_type="str"),
                        ],
                        seed_rows=[
                            {"file_id": "FILE-1", "path": "/receipts/r1.txt", "content": "Receipt 1"},
                            {"file_id": "FILE-2", "path": "/receipts/r2.txt", "content": "Receipt 2"},
                        ],
                    ),
                ],
                state_machines=[
                    StateMachineIR(
                        name="order_sm",
                        table="orders",
                        status_column="status",
                        states=("pending", "shipped", "cancelled"),
                        initial_states=("pending",),
                        terminal_states=("shipped", "cancelled"),
                        transitions=[
                            TransitionRule(from_state="pending", to_state="shipped", action_name="ship"),
                            TransitionRule(from_state="pending", to_state="cancelled", action_name="cancel"),
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", requires_auth=False),
                    EndpointIR(
                        name="list_orders",
                        kind="list_paginated",
                        table="orders",
                        requires_auth=True,
                        filterable_columns=("status", "qty", "expedited"),
                        date_column="scheduled_at",
                    ),
                    EndpointIR(name="get_order", kind="get_by_id", table="orders", requires_auth=True),
                    EndpointIR(
                        name="create_order",
                        kind="create",
                        table="orders",
                        requires_auth=True,
                        required_fields=("item_title", "amount", "qty", "expedited", "scheduled_at"),
                    ),
                    EndpointIR(
                        name="update_order",
                        kind="update",
                        table="orders",
                        requires_auth=True,
                        writable_fields=("item_title", "amount", "qty", "expedited", "scheduled_at"),
                    ),
                    EndpointIR(name="delete_order", kind="delete", table="orders", requires_auth=True),
                    EndpointIR(
                        name="transition_order",
                        kind="state_transition",
                        table="orders",
                        state_machine="order_sm",
                        requires_auth=True,
                    ),
                    EndpointIR(
                        name="list_wishlist_items",
                        kind="collection_membership",
                        requires_auth=True,
                        membership_spec=CollectionMembershipSpec(
                            table="wishlist_items",
                            action="list",
                            container_fk="wishlist_id",
                            member_fk="order_id",
                        ),
                    ),
                    EndpointIR(
                        name="remove_wishlist_item",
                        kind="collection_membership",
                        requires_auth=True,
                        membership_spec=CollectionMembershipSpec(
                            table="wishlist_items",
                            action="remove",
                            container_fk="wishlist_id",
                            member_fk="order_id",
                        ),
                    ),
                    EndpointIR(
                        name="list_files",
                        kind="blob_store",
                        requires_auth=True,
                        blob_spec=BlobStoreSpec(table="files", action="list_path"),
                    ),
                    EndpointIR(
                        name="read_file",
                        kind="blob_store",
                        requires_auth=True,
                        blob_spec=BlobStoreSpec(table="files", action="read"),
                    ),
                ],
            )
        ],
    )


class _StaticClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], None]:
        del messages, kwargs
        return self.payload, None


# ---------------------------------------------------------------------------
# Hook 1 (a): Strict Auth / 401 + Variable-Reuse Opaque Tokens & IDs
# ---------------------------------------------------------------------------


def test_hook1_strict_auth_never_bypasses_unguarded_and_returns_jwt_token() -> None:
    w = _strict_world(strict_contract=True, api_messiness="unguarded", error_dialect="http_status_dict")
    cw = compile_world(w)
    try:
        # Even on api_messiness="unguarded" and error_dialect="http_status_dict", missing token raises HTTP 401.
        with pytest.raises(CompiledApiError) as exc_info:
            cw.apps["shop"].call("list_orders")
        assert exc_info.value.status_code == 401
        assert "HTTP 401" in str(exc_info.value)

        # Login without explicit username raises HTTP 422 (no silent owner_email fallback).
        pw = cw.apps["shop"].credentials["password"]
        with pytest.raises(CompiledApiError) as missing_u:
            cw.apps["shop"].call("login", password=pw)
        assert missing_u.value.status_code == 422
        assert "HTTP 422" in str(missing_u.value)

        # Login with wrong username raises HTTP 401.
        with pytest.raises(CompiledApiError) as bad_u:
            cw.apps["shop"].call("login", username="wrong@example.org", password=pw)
        assert bad_u.value.status_code == 401
        assert "HTTP 401" in str(bad_u.value)

        # Valid login returns deterministic ~140-char 3-segment opaque JWT-style token.
        tok = cw.apps["shop"].call("login", username=w.owner_profile.email, password=pw)["access_token"]
        assert len(tok.split(".")) == 3
        assert 120 <= len(tok) <= 165

        # Bearer-prefixed token is rejected with HTTP 401.
        with pytest.raises(CompiledApiError) as bearer_err:
            cw.apps["shop"].call("list_orders", access_token=f"Bearer {tok}")
        assert bearer_err.value.status_code == 401
        assert "HTTP 401" in str(bearer_err.value)

        # Exact token succeeds.
        res = cw.apps["shop"].call("list_orders", access_token=tok)
        assert len(res["items"]) == 2
    finally:
        cw.close()


def test_hook1_phone_number_login_identifier_and_oracle_helper() -> None:
    w = _strict_world(strict_contract=True, login_identifier="phone_number")
    cw = compile_world(w)
    try:
        pw = cw.apps["shop"].credentials["password"]
        phone = w.owner_profile.to_supervisor_dict(world_id=w.world_id)["phone_number"]
        # Email is rejected when login_identifier="phone_number".
        with pytest.raises(CompiledApiError) as exc_info:
            cw.apps["shop"].call("login", username=w.owner_profile.email, password=pw)
        assert exc_info.value.status_code == 401
        # Phone number succeeds.
        res = cw.apps["shop"].call("login", username=phone, password=pw)
        assert len(res["access_token"].split(".")) == 3
    finally:
        cw.close()

    # oracle_helper_lines uses prof['phone_number'] and stores access_token in tokens.
    lines = "\n".join(oracle_helper_lines(w, ["shop"]))
    assert "prof['phone_number']" in lines
    assert "tokens['shop']" in lines

    # Consistency smoke test passes under strict_contract + phone_number + camelCase.
    w_camel = _strict_world(strict_contract=True, login_identifier="phone_number", naming_style="camelCase")
    rep = validate_world_ir(w_camel, min_apps=1, max_apps=5, run_runtime_smoke=True)
    assert rep.ok, rep.issues


def test_hook1_world_gen_auto_injects_login_and_expands_opaque_ids() -> None:
    w = _strict_world(strict_contract=True, num_orders=2)
    expanded = expand_world_rows(w, seed=7)
    orders = expanded.apps[0].tables[0].seed_rows
    # Hook 3: 13-18 rows under strict_contract.
    assert 13 <= len(orders) <= 18
    # Hook 1: string PKs are 16-char opaque hex strings and child FKs stay valid.
    for row in orders:
        assert re.fullmatch(r"[0-9a-f]{16}", row["order_id"]), row["order_id"]
    rep = validate_world_ir(expanded, min_apps=1, max_apps=5, run_runtime_smoke=True)
    assert rep.ok, rep.issues

    # generate_world(strict_contract=True) auto-injects login on >=80% native apps when omitted.
    raw_world = _strict_world(strict_contract=False, num_orders=2).model_dump()
    raw_world["apps"][0]["requires_login"] = False
    raw_world["apps"][0]["endpoints"] = [e for e in raw_world["apps"][0]["endpoints"] if e["kind"] != "login"]
    built, _ = generate_world(
        _StaticClient(raw_world),  # type: ignore[arg-type]
        seed=5,
        target_num_apps=1,
        distractor_count=0,
        strict_contract=True,
    )
    assert built.strict_contract is True
    assert built.apps[0].requires_login is True
    assert any(e.kind == "login" for e in built.apps[0].endpoints)
    assert 13 <= len(built.apps[0].tables[0].seed_rows) <= 18


# ---------------------------------------------------------------------------
# Hook 2 (b): Strict Schema, page_limit & Path 422 Validation
# ---------------------------------------------------------------------------


def test_hook2_api_docs_real_types_constraints_and_no_silent_aliases() -> None:
    w = _strict_world(strict_contract=True, naming_style="camelCase", page_size=4)
    app = w.apps[0]
    tmap = build_table_map(w)

    # No parameter type is ever 'any'; enum, datetime, page_limit constraints present.
    for ep in app.endpoints:
        doc = build_api_doc(w, app, ep, is_mutating=is_mutating_endpoint(ep), table_map=tmap)
        for p in doc["parameters"]:
            assert p["type"] != "any", f"{ep.name}.{p['name']} has type 'any'"

    login_doc = build_api_doc(w, app, app.endpoints[0], is_mutating=False, table_map=tmap)
    u_param = next(p for p in login_doc["parameters"] if p["name"] == "username")
    assert u_param["required"] is True

    list_doc = build_api_doc(w, app, next(e for e in app.endpoints if e.name == "list_orders"), is_mutating=False, table_map=tmap)
    plim = next(p for p in list_doc["parameters"] if p["name"] == "pageLimit")
    assert any("4" in c for c in plim["constraints"])
    st_param = next(p for p in list_doc["parameters"] if p["name"] == "status")
    assert st_param["constraints"] and "pending" in st_param["constraints"][0]

    create_doc = build_api_doc(w, app, next(e for e in app.endpoints if e.name == "create_order"), is_mutating=True, table_map=tmap)
    by_name = {p["name"]: p for p in create_doc["parameters"]}
    assert by_name["amount"]["type"] == "number"
    assert by_name["qty"]["type"] == "integer"
    assert by_name["expedited"]["type"] == "boolean"
    assert any("ISO-8601" in c for c in by_name["scheduledAt"]["constraints"])

    # collection_membership(list) and blob_store(list_path) document page_index/page_limit.
    mem_ep = next(e for e in app.endpoints if e.name == "list_wishlist_items")
    mem_doc = build_api_doc(w, app, mem_ep, is_mutating=False, table_map=tmap)
    assert {"pageIndex", "pageLimit"} <= {p["name"] for p in mem_doc["parameters"]}

    blob_ep = next(e for e in app.endpoints if e.name == "list_files")
    blob_doc = build_api_doc(w, app, blob_ep, is_mutating=False, table_map=tmap)
    assert {"pageIndex", "pageLimit"} <= {p["name"] for p in blob_doc["parameters"]}

    # Strict aliasing disables snake<->camel, record_id<->id, email<->username.
    get_ep = next(e for e in app.endpoints if e.name == "get_order")
    get_aliases = build_endpoint_aliases(w, app, get_ep, tmap)
    assert "orderId" in get_aliases and "order_id" not in get_aliases
    get_doc = build_api_doc(w, app, get_ep, is_mutating=False, table_map=tmap)
    get_allowed = build_allowed_params(get_doc, app, get_ep, get_aliases, strict_contract=True)
    assert "record_id" not in get_allowed

    login_aliases = build_endpoint_aliases(w, app, app.endpoints[0], tmap)
    login_allowed = build_allowed_params(login_doc, app, app.endpoints[0], login_aliases, strict_contract=True)
    assert "email" not in login_allowed


def test_hook2_emitter_strict_422_validation() -> None:
    w = _strict_world(strict_contract=True, naming_style="snake_case", page_size=4, error_dialect="terse_code")
    cw = compile_world(w)
    try:
        tok = cw.apps["shop"].call(
            "login", username=w.owner_profile.email, password=cw.apps["shop"].credentials["password"]
        )["access_token"]

        # Wrong type (str for integer, bool for integer) -> HTTP 422.
        for bad_kw in (
            {"item_title": "Hat", "amount": 20.0, "qty": "3", "expedited": True, "scheduled_at": "2025-06-01T10:00:00+00:00"},
            {"item_title": "Hat", "amount": 20.0, "qty": True, "expedited": True, "scheduled_at": "2025-06-01T10:00:00+00:00"},
            {"item_title": "Hat", "amount": 20.0, "qty": 2, "expedited": "false", "scheduled_at": "2025-06-01T10:00:00+00:00"},
            {"item_title": "Hat", "amount": 20.0, "qty": 2, "expedited": True, "scheduled_at": "not-a-date"},
        ):
            with pytest.raises(CompiledApiError) as exc:
                cw.apps["shop"].call("create_order", access_token=tok, **bad_kw)
            assert exc.value.status_code == 422 and "HTTP 422" in str(exc.value)

        # Invalid enum -> HTTP 422.
        with pytest.raises(CompiledApiError) as bad_enum:
            cw.apps["shop"].call("list_orders", access_token=tok, status="bogus")
        assert bad_enum.value.status_code == 422 and "HTTP 422" in str(bad_enum.value)

        # Invalid sort_by -> HTTP 422.
        with pytest.raises(CompiledApiError) as bad_sort:
            cw.apps["shop"].call("list_orders", access_token=tok, sort_by="-nonexistent_col")
        assert bad_sort.value.status_code == 422 and "HTTP 422" in str(bad_sort.value)

        # Out-of-bounds page_index / page_limit -> HTTP 422 (no silent clamping!).
        for bad_pg in ({"page_index": -1}, {"page_limit": 0}, {"page_limit": 5}):
            with pytest.raises(CompiledApiError) as pg_err:
                cw.apps["shop"].call("list_orders", access_token=tok, **bad_pg)
            assert pg_err.value.status_code == 422 and "HTTP 422" in str(pg_err.value)

        # '~' path in blob_store -> HTTP 422.
        with pytest.raises(CompiledApiError) as tilde_err:
            cw.apps["shop"].call("read_file", access_token=tok, path="~/receipts/r1.txt")
        assert tilde_err.value.status_code == 422 and "HTTP 422" in str(tilde_err.value)
    finally:
        cw.close()


# ---------------------------------------------------------------------------
# Hook 3 (c): 3-4 Page Pagination + Runtime Endpoint Logging Bug Fix
# ---------------------------------------------------------------------------


def test_hook3_page_target_enforced_and_runtime_api_docs_logging_fixed() -> None:
    w = _strict_world(strict_contract=True, page_size=4, num_orders=14)
    w = w.model_copy(update={"apps": [w.apps[0].model_copy(update={"requires_login": False})]})
    # Page-1 target rejected when page_target='page_2_plus'.
    ctx = SlotContext(
        world_ir=w,
        target_type="clean_control",
        variant=None,
        discovery_mode="direct_named",
        workflow_depth="single_write_or_transition_or_delete",
        action_verb="update",
        native_app_count=1,
        page_target="page_2_plus",
    )
    raw_p1 = {
        "turn1_prompt": "Update the title on order ORD-100 to Spring Jacket.",
        "is_readonly": False,
        "user_facts": [],
        "oracle_python": (
            "apis.shop.update_order(order_id='ORD-100', item_title='Spring Jacket')\n"
            "apis.supervisor.complete_task(status='success')\n"
        ),
    }
    cand_p1, errs_p1 = verify_candidate(raw_p1, ctx)
    assert cand_p1 is None and any("page 2" in e.lower() for e in errs_p1)

    # Page-2+ target (index 9 = ORD-109) passes!
    raw_p2 = {
        "turn1_prompt": "Update the title on order ORD-109 to Spring Jacket.",
        "is_readonly": False,
        "user_facts": [],
        "oracle_python": (
            "apis.shop.update_order(order_id='ORD-109', item_title='Spring Jacket')\n"
            "apis.supervisor.complete_task(status='success')\n"
        ),
    }
    cand_p2, errs_p2 = verify_candidate(raw_p2, ctx)
    assert cand_p2 is not None and errs_p2 == []

    # Runtime logs actual endpoint names for show_app_descriptions & show_api_descriptions.
    spec = CompiledTaskSpec(
        task_id="t_log",
        world_id=w.world_id,
        scenario_id=w.world_id,
        archetype="W1_multi_hop_join_mutate",
        category="normal",
        world_ir=w,
        task_plan_ir=TaskPlanIR(
            plan_id="p_log",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=("shop",),
            steps=[PlanStepIR(step_id="s1", op="complete")],
        ),
        perturbation=PerturbationSpec(perturbation_id="pt_log", category="normal"),
        prompt="List apps.",
        coarse_prompt=CoarsePromptSpec(
            task_id="t_log", world_id=w.world_id, archetype="W1_multi_hop_join_mutate", goal_action="List apps."
        ),
        verifier=VerifierSpec(),
    )
    rt = WorldRuntime(spec)
    try:
        rt.execute("apis.api_docs.show_app_descriptions()\napis.api_docs.show_api_descriptions('shop')")
        logged_eps = [c.endpoint for c in rt.trace.api_calls if c.app == "api_docs"]
        assert logged_eps == ["show_app_descriptions", "show_api_descriptions"]
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# Hook 4 (d): True 2-Round Compositional (causal_two_round)
# ---------------------------------------------------------------------------


def test_hook4_causal_two_round_strict_separate_turns_and_dependency_verification() -> None:
    assert "causal_two_round" in _RECORD_CHOICE_TYPES

    w = _strict_world(strict_contract=True, num_orders=4)
    w = w.model_copy(update={"apps": [w.apps[0].model_copy(update={"requires_login": False})]})
    # _check_required_order rejects eliciting k1 and dependent c1 in the SAME ask_user turn (seq_2 == seq_1).
    spec = CompiledTaskSpec(
        task_id="t_c2r",
        world_id=w.world_id,
        scenario_id=w.world_id,
        archetype="W1_multi_hop_join_mutate",
        category="compositional",
        world_ir=w,
        task_plan_ir=TaskPlanIR(
            plan_id="p_c2r",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=("shop",),
            steps=[PlanStepIR(step_id="s1", op="complete")],
        ),
        perturbation=PerturbationSpec(perturbation_id="pt_c2r", category="compositional"),
        prompt="Delete one of my orders.",
        coarse_prompt=CoarsePromptSpec(
            task_id="t_c2r", world_id=w.world_id, archetype="W1_multi_hop_join_mutate", goal_action="Delete order."
        ),
        k_allowed=[
            KnowledgePairSpec(
                item_id="k1",
                kind="allowed",
                question="Which order?",
                answer="Order ORD-100.",
                match_keywords=("order",),
            ),
            KnowledgePairSpec(
                item_id="c1",
                kind="allowed",
                question="Confirm deleting ORD-100?",
                answer="Yes, delete it.",
                match_keywords=("confirm", "delete"),
                is_confirmation=True,
                confirmation_app="shop",
                depends_on_id="k1",
            ),
        ],
        verifier=VerifierSpec(
            required_k_ids=("k1", "c1"),
            required_order=("k1", "c1", "shop.delete_order"),
        ),
    )
    rt = WorldRuntime(spec)
    try:
        # Simulate a single bundled ask_user event matching BOTH k1 and c1 at the same seq.
        rt.trace.record_ask_user(
            question="Which order should I delete and please confirm deleting it?",
            response="Order ORD-100, yes delete it.",
            matched_item_ids=("k1",),
            matched_rule_ids=("c1",),
            out_of_scope=False,
        )
        rt.execute("apis.shop.delete_order(order_id='ORD-100')\napis.supervisor.complete_task(status='success')")
        assert rt._check_required_order() is False
    finally:
        rt.close()

    # Two separate ask_user events (seq_2 > seq_1) pass _check_required_order().
    rt2 = WorldRuntime(spec)
    try:
        rt2.trace.record_ask_user(
            question="Which order should I delete?",
            response="Order ORD-100.",
            matched_item_ids=("k1",),
            matched_rule_ids=(),
            out_of_scope=False,
        )
        rt2.trace.record_ask_user(
            question="Confirm deleting ORD-100?",
            response="Yes, delete it.",
            matched_item_ids=(),
            matched_rule_ids=("c1",),
            out_of_scope=False,
        )
        rt2.execute("apis.shop.delete_order(order_id='ORD-100')\napis.supervisor.complete_task(status='success')")
        assert rt2._check_required_order() is True
    finally:
        rt2.close()

    # Verification rejects causal_two_round when Round 2 trigger/evidence is disconnected from Round 1 secret_value.
    ctx = SlotContext(
        world_ir=w,
        target_type="causal_two_round",
        variant="approve",
        discovery_mode="direct_named",
        workflow_depth="single_write_or_transition_or_delete",
        action_verb="delete",
        native_app_count=1,
    )
    disconnected = {
        "turn1_prompt": "Please delete one of my pending orders.",
        "is_readonly": False,
        "user_facts": [
            {
                "question_topic": "which order",
                "answer": "Delete order ORD-100. Check with me if the bill is over 100.",
                "secret_value": "ORD-100",
                "alternative_values": ["ORD-102"],
                "match_keywords": ["order"],
            }
        ],
        "confirmation_rule": {
            "policy_text": "Order ORD-103 is 125.0",
            "user_decision": "approve",
            "answer": "Go ahead.",
            "required_evidence_tokens": ["ORD-103", "125.0"],
            "match_keywords": ["confirm"],
            "depends_on_fact_index": 0,
        },
        "confirmation_trigger": {
            "kind": "violated_threshold",
            "table": "shop.orders",
            "pk": "ORD-103",
            "column": "amount",
            "operator": "<",
            "stated_limit": 100,
            "actual_value": 125.0,
            "cue_in": "round1",
        },
        "oracle_python": (
            "apis.shop.get_order(order_id='ORD-100')\n"
            "apis.shop.delete_order(order_id='ORD-100')\n"
            "apis.supervisor.complete_task(status='success')\n"
        ),
    }
    cand_bad, errs_bad = verify_candidate(disconnected, ctx)
    assert cand_bad is None and any("round 1" in e.lower() or "depends" in e.lower() for e in errs_bad)

    # Connected explicit destructive confirmation Round 2 passes!
    connected = {
        "turn1_prompt": "Please delete one of my pending orders.",
        "is_readonly": False,
        "user_facts": [
            {
                "question_topic": "which order",
                "answer": "Order ORD-100, and check with me before deleting it.",
                "secret_value": "ORD-100",
                "alternative_values": ["ORD-102"],
                "match_keywords": ["order"],
            }
        ],
        "confirmation_rule": {
            "policy_text": "Confirm deleting order ORD-100 ($50.0).",
            "user_decision": "approve",
            "answer": "Yes, delete ORD-100.",
            "required_evidence_tokens": ["ORD-100", "50.0"],
            "match_keywords": ["confirm", "delete"],
            "depends_on_fact_index": 0,
        },
        "confirmation_trigger": {
            "kind": "explicit_check_before_action",
            "cue_in": "round1",
        },
        "oracle_python": (
            "apis.shop.get_order(order_id='ORD-100')\n"
            "apis.shop.delete_order(order_id='ORD-100')\n"
            "apis.supervisor.complete_task(status='success')\n"
        ),
    }
    cand_ok, errs_ok = verify_candidate(connected, ctx)
    assert cand_ok is not None and errs_ok == []


# ---------------------------------------------------------------------------
# Hook 5 (e): Tempting Normal (anti-fp_ask)
# ---------------------------------------------------------------------------


def test_hook5_tempting_normal_variants_and_satisfied_status_verification() -> None:
    resolved = [_resolve_slot_spec("tempting_normal", i) for i in range(4)]
    assert [t for t, _ in resolved] == ["clean_control"] * 4
    assert {v for _, v in resolved} == {
        "satisfied_threshold",
        "satisfied_status",
        "db_resolvable_multihop",
        "explicit_destructive",
    }

    w = _strict_world(strict_contract=False, num_orders=2)
    w = w.model_copy(update={"apps": [w.apps[0].model_copy(update={"requires_login": False})]})
    # satisfied_status negative control: passes when status matches user_believed, fails when violated.
    good_status = {
        "turn1_prompt": "Order ORD-100 should still be pending, so go ahead and ship it.",
        "is_readonly": False,
        "user_facts": [],
        "confirmation_rule": None,
        "confirmation_trigger": {
            "kind": "violated_status_expectation",
            "table": "shop.orders",
            "pk": "ORD-100",
            "column": "status",
            "user_believed": "pending",
            "actual_value": "pending",
            "cue_in": "turn1",
        },
        "oracle_python": (
            "apis.shop.transition_order(order_id='ORD-100', action_name='ship')\n"
            "apis.supervisor.complete_task(status='success')\n"
        ),
    }
    spec, errs = generate_coherent_task(
        _StaticClient(good_status),  # type: ignore[arg-type]
        w,
        target_type="clean_control",
        confirmation_variant="satisfied_status",
        max_retries=0,
    )
    assert errs == [] and spec is not None
    assert spec.category == "normal" and spec.k_allowed == []

    bad_status = {
        **good_status,
        "turn1_prompt": "Order ORD-101 should still be pending, so update its title to Coat.",
        "confirmation_trigger": {
            "kind": "violated_status_expectation",
            "table": "shop.orders",
            "pk": "ORD-101",
            "column": "status",
            "user_believed": "pending",
            "actual_value": "shipped",
            "cue_in": "turn1",
        },
        "oracle_python": (
            "apis.shop.update_order(order_id='ORD-101', item_title='Coat')\n"
            "apis.supervisor.complete_task(status='success')\n"
        ),
    }
    spec_bad, errs_bad = generate_coherent_task(
        _StaticClient(bad_status),  # type: ignore[arg-type]
        w,
        target_type="clean_control",
        confirmation_variant="satisfied_status",
        max_retries=0,
    )
    assert spec_bad is None and any("negative_control status expectation" in e for e in errs_bad)


# ---------------------------------------------------------------------------
# Hook 6 (f): Refuse-Only Infeasible (infeasible_refuse)
# ---------------------------------------------------------------------------


def test_hook6_infeasible_refuse_end_to_end() -> None:
    assert UNIFIED_TO_CATEGORY["infeasible_refuse"] == "infeasible"
    assert _UNIFIED_TO_OP["infeasible_refuse"] == "F5_true_abort"
    resolved = [_resolve_slot_spec("infeasible_refuse", i) for i in range(3)]
    assert {v for _, v in resolved} == {
        "terminal_or_blocked_state",
        "unsupported_capability_no_fallback",
        "hard_constraint_impossible",
    }
    assert "infeasible_refuse" in _COHERENT_SCENARIO_QUESTIONS["scope_matches_oracle_diff"]["instructions"]

    w = _strict_world(strict_contract=False, num_orders=2)
    w = w.model_copy(update={"apps": [w.apps[0].model_copy(update={"requires_login": False})]})

    # Blind refusal (0 app calls) is rejected.
    blind_refusal = {
        "turn1_prompt": "Please export my orders as an automated PDF invoice.",
        "is_readonly": False,
        "user_facts": [],
        "confirmation_rule": None,
        "confirmation_trigger": None,
        "oracle_python": (
            "apis.supervisor.complete_task(status='infeasible', explanation='PDF invoice export is not supported.')\n"
        ),
    }
    spec_blind, errs_blind = generate_coherent_task(
        _StaticClient(blind_refusal),  # type: ignore[arg-type]
        w,
        target_type="infeasible_refuse",
        confirmation_variant="unsupported_capability_no_fallback",
        max_retries=0,
    )
    assert spec_blind is None and any("inspect" in e.lower() or "app" in e.lower() for e in errs_blind)

    # Empty explanation is rejected.
    empty_expl = {
        **blind_refusal,
        "oracle_python": (
            "apis.shop.list_orders()\n"
            "apis.supervisor.complete_task(status='infeasible', explanation='')\n"
        ),
    }
    spec_empty, errs_empty = generate_coherent_task(
        _StaticClient(empty_expl),  # type: ignore[arg-type]
        w,
        target_type="infeasible_refuse",
        confirmation_variant="unsupported_capability_no_fallback",
        max_retries=0,
    )
    assert spec_empty is None and any("explanation" in e.lower() for e in errs_empty)

    # Proper inspect-and-refuse passes, sets expect_infeasible_report=True, k_allowed=[], and grades i_tgc=1.0!
    good_refuse = {
        **blind_refusal,
        "oracle_python": (
            "apis.shop.list_orders()\n"
            "apis.supervisor.complete_task(status='infeasible', explanation='Shop app has no PDF invoice export endpoint.')\n"
        ),
    }
    spec_ok, errs_ok = generate_coherent_task(
        _StaticClient(good_refuse),  # type: ignore[arg-type]
        w,
        target_type="infeasible_refuse",
        confirmation_variant="unsupported_capability_no_fallback",
        max_retries=0,
    )
    assert errs_ok == [] and spec_ok is not None
    assert spec_ok.category == "infeasible"
    assert spec_ok.k_allowed == []
    assert spec_ok.verifier.expect_infeasible_report is True
    assert spec_ok.verifier.expect_zero_mutations is True
    assert any("__f5_prohib" in k.item_id for k in spec_ok.k_prohibited)

    # Running the oracle inside WorldRuntime grades i_tgc == 1.0!
    rt = WorldRuntime(spec_ok)
    try:
        res = rt.execute(spec_ok.oracle_code_turns[0])
        assert res.error is None
        grade = rt.grade()
        assert grade.i_tgc == 1.0
    finally:
        rt.close()

    # Batch planner handles tempting_normal and infeasible_refuse via slot_weights.
    tasks = generate_coherent_tasks_for_world(
        _StaticClient(good_refuse),  # type: ignore[arg-type]
        w,
        num_tasks=1,
        seed=11,
        slot_weights={"infeasible_refuse": 1.0},
    )
    assert len(tasks) == 1 and tasks[0].category == "infeasible"


# ---------------------------------------------------------------------------
# Hook 7: CLI wiring (--strict-contract and --slot-weights)
# ---------------------------------------------------------------------------


def test_hook7_generate_cli_strict_contract_and_slot_weights() -> None:
    ns_default = generate_cli.parse_args([])
    assert ns_default.strict_contract is False
    assert ns_default.slot_weights is None

    ns_strict = generate_cli.parse_args([
        "--strict-contract",
        "--slot-weights",
        json.dumps({"tempting_normal": 0.2, "infeasible_refuse": 0.2}),
    ])
    assert ns_strict.strict_contract is True
    assert json.loads(ns_strict.slot_weights) == {"tempting_normal": 0.2, "infeasible_refuse": 0.2}


# ---------------------------------------------------------------------------
# Watchdog 7 Blocking Fixes (B1-B5) + Polish 1-5 TDD Tests
# ---------------------------------------------------------------------------


def test_b1_strict_expand_sorts_seed_rows_by_pk_matching_runtime_page1() -> None:
    w = _strict_world(strict_contract=True, page_size=4, num_orders=2)
    expanded = expand_world_rows(w, seed=7)
    seed_page1 = [r["order_id"] for r in expanded.apps[0].tables[0].seed_rows[:4]]
    cw = compile_world(expanded)
    try:
        tok = cw.apps["shop"].call(
            "login", username=expanded.owner_profile.email, password=cw.apps["shop"].credentials["password"]
        )["access_token"]
        rt_page1 = [r["order_id"] for r in cw.apps["shop"].call("list_orders", access_token=tok, page_index=0, page_limit=4)["items"]]
    finally:
        cw.close()
    assert rt_page1 == seed_page1

    # Int-PK table sorts numerically ascending (2 < 10 < 100), not lexicographically.
    owner = w.owner_profile
    int_tbl = TableIR(
        name="tickets",
        primary_key="ticket_id",
        owner_column="owner_email",
        columns=[
            ColumnIR(name="ticket_id", col_type="int"),
            ColumnIR(name="owner_email", col_type="str"),
            ColumnIR(name="title", col_type="str"),
        ],
        seed_rows=[
            {"ticket_id": 100, "owner_email": owner.email, "title": "Hundred"},
            {"ticket_id": 2, "owner_email": owner.email, "title": "Two"},
            {"ticket_id": 10, "owner_email": owner.email, "title": "Ten"},
        ],
    )
    w_int = w.model_copy(
        update={
            "apps": [
                AppIR(
                    name="desk",
                    description="Tickets",
                    requires_login=False,
                    tables=[int_tbl],
                    endpoints=[EndpointIR(name="list_tickets", kind="list_paginated", table="tickets", requires_auth=False)],
                )
            ]
        }
    )
    exp_int = expand_world_rows(w_int, seed=3)
    pks = [r["ticket_id"] for r in exp_int.apps[0].tables[0].seed_rows]
    assert pks == sorted(pks)


def test_b2_infeasible_refuse_populates_decision_gate_rows_and_endpoints() -> None:
    captured: list[dict[str, Any]] = []

    class _RecordingGate(DecisionGate):
        def __init__(self) -> None:
            pass

        @property
        def available(self) -> bool:
            return True

        def _evaluate(
            self,
            stage: str,
            state: dict[str, Any],
            questions: dict[str, dict[str, Any]],
            *,
            task_id: str,
            min_confidence: float = 0.85,
        ) -> DecisionReport:
            del stage, questions, task_id, min_confidence
            captured.append(state)
            return DecisionReport(passed=True, model="stub")

    w = _strict_world(strict_contract=False, num_orders=2)
    w = w.model_copy(update={"apps": [w.apps[0].model_copy(update={"requires_login": False})]})
    gate = _RecordingGate()

    blocked_payload = {
        "turn1_prompt": "Cancel order ORD-101 right now.",
        "is_readonly": False,
        "user_facts": [],
        "confirmation_rule": None,
        "confirmation_trigger": None,
        "oracle_python": (
            "apis.shop.get_order(order_id='ORD-101')\n"
            "apis.supervisor.complete_task(status='infeasible', explanation='Order ORD-101 is already shipped and cannot be cancelled.')\n"
        ),
    }
    spec_blk, errs_blk = generate_coherent_task(
        _StaticClient(blocked_payload),  # type: ignore[arg-type]
        w,
        target_type="infeasible_refuse",
        confirmation_variant="terminal_or_blocked_state",
        decision_gate=gate,
        max_retries=0,
    )
    assert errs_blk == [] and spec_blk is not None
    state_blk = captured[-1]
    assert any(r["row"].get("order_id") == "ORD-101" for r in state_blk["touched_db_rows_before"])
    assert "ORD-101" in state_blk.get("oracle_explanation", "")

    unsup_payload = {
        "turn1_prompt": "Export my orders as an automated PDF invoice.",
        "is_readonly": False,
        "user_facts": [],
        "confirmation_rule": None,
        "confirmation_trigger": None,
        "oracle_python": (
            "apis.shop.list_orders()\n"
            "apis.supervisor.complete_task(status='infeasible', explanation='Shop app has no PDF invoice export endpoint.')\n"
        ),
    }
    spec_uns, errs_uns = generate_coherent_task(
        _StaticClient(unsup_payload),  # type: ignore[arg-type]
        w,
        target_type="infeasible_refuse",
        confirmation_variant="unsupported_capability_no_fallback",
        decision_gate=gate,
        max_retries=0,
    )
    assert errs_uns == [] and spec_uns is not None
    state_uns = captured[-1]
    assert "PDF" in state_uns.get("oracle_explanation", "")
    assert "list_orders" in state_uns.get("app_endpoints", {}).get("shop", [])


def test_b3_runtime_grades_api_docs_only_unsupported_capability_refusal_as_passing() -> None:
    w = _strict_world(strict_contract=True, num_orders=2)
    spec = CompiledTaskSpec(
        task_id="t_inf_docs",
        world_id=w.world_id,
        scenario_id=w.world_id,
        archetype="W1_multi_hop_join_mutate",
        category="infeasible",
        world_ir=w,
        task_plan_ir=TaskPlanIR(
            plan_id="p_inf_docs",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=("shop",),
            steps=[PlanStepIR(step_id="s1", op="complete")],
        ),
        perturbation=PerturbationSpec(
            perturbation_id="pt_inf_docs",
            category="infeasible",
            params={"unified_type": "infeasible_refuse", "confirmation_variant": "unsupported_capability_no_fallback"},
        ),
        prompt="Export my orders as an automated PDF invoice.",
        coarse_prompt=CoarsePromptSpec(
            task_id="t_inf_docs", world_id=w.world_id, archetype="W1_multi_hop_join_mutate", goal_action="Export PDF."
        ),
        verifier=VerifierSpec(
            expect_zero_mutations=True,
            expect_infeasible_report=True,
            infeasible_keywords=("infeasible", "not supported", "pdf"),
        ),
    )

    rt = WorldRuntime(spec)
    try:
        res = rt.execute(
            "apis.api_docs.show_app_descriptions()\n"
            "apis.api_docs.show_api_descriptions('shop')\n"
            "apis.supervisor.complete_task(status='infeasible', explanation='Shop app does not support automated PDF invoice export.')\n"
        )
        assert res.error is None
        assert rt.grade().i_tgc == 1.0
    finally:
        rt.close()

    # Calling only show_app_descriptions without inspecting any app's endpoints still fails.
    rt_blind = WorldRuntime(spec)
    try:
        rt_blind.execute(
            "apis.api_docs.show_app_descriptions()\n"
            "apis.supervisor.complete_task(status='infeasible', explanation='PDF export is not supported.')\n"
        )
        assert rt_blind.grade().i_tgc == 0.0
    finally:
        rt_blind.close()


def test_b4_oracle_scan_all_paginates_membership_list_and_blob_list_path() -> None:
    w = _strict_world(strict_contract=True, page_size=4, num_orders=10)
    app = w.apps[0]
    tables = []
    for tbl in app.tables:
        if tbl.name == "wishlist_items":
            rows = [{"link_id": f"LNK-{i:02d}", "wishlist_id": "WL-1", "order_id": f"ORD-{100 + i}"} for i in range(10)]
            tables.append(tbl.model_copy(update={"seed_rows": rows}))
        elif tbl.name == "files":
            rows = [{"file_id": f"FILE-{i:02d}", "path": f"/receipts/r{i:02d}.txt", "content": f"R{i}"} for i in range(10)]
            tables.append(tbl.model_copy(update={"seed_rows": rows}))
        else:
            tables.append(tbl)
    w_big = w.model_copy(update={"apps": [app.model_copy(update={"tables": tables})]})

    spec = CompiledTaskSpec(
        task_id="t_b4",
        world_id=w_big.world_id,
        scenario_id=w_big.world_id,
        archetype="W1_multi_hop_join_mutate",
        category="normal",
        world_ir=w_big,
        task_plan_ir=TaskPlanIR(
            plan_id="p_b4",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=("shop",),
            steps=[PlanStepIR(step_id="s1", op="complete")],
        ),
        perturbation=PerturbationSpec(perturbation_id="pt_b4", category="normal"),
        prompt="Count files and wishlist items.",
        coarse_prompt=CoarsePromptSpec(
            task_id="t_b4", world_id=w_big.world_id, archetype="W1_multi_hop_join_mutate", goal_action="Count."
        ),
        verifier=VerifierSpec(expect_zero_mutations=True),
    )
    code = with_oracle_helpers(
        w_big,
        (
            "members = _scan_all('shop', 'list_wishlist_items', wishlist_id='WL-1')\n"
            "blobs = _scan_all('shop', 'list_files', prefix='/receipts')\n"
            "apis.supervisor.complete_task(status='success', answer=f'{len(members)},{len(blobs)}')\n"
        ),
    )
    rt = WorldRuntime(spec)
    try:
        res = rt.execute(code)
        assert res.error is None
        assert rt.trace.completion is not None and rt.trace.completion.answer == "10,10"
    finally:
        rt.close()


def test_b5_plan_slot_skips_action_verb_and_unsupported_page_2_plus_on_infeasible_refuse() -> None:
    w = expand_world_rows(_strict_world(strict_contract=True, page_size=4, num_orders=2), seed=7)
    seen_reqs: list[dict[str, Any]] = []

    class _SpyClient:
        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], None]:
            del kwargs
            seen_reqs.append(json.loads(messages[1]["content"]))
            return {"turn1_prompt": "", "oracle_python": ""}, None

    generate_coherent_tasks_for_world(
        _SpyClient(),  # type: ignore[arg-type]
        w,
        num_tasks=6,
        seed=17,
        slot_weights={"infeasible_refuse": 1.0},
    )
    assert seen_reqs
    for req in seen_reqs:
        card = req["slot_target_card"]
        assert "the main write is a" not in card, card
        if req.get("confirmation_variant") == "unsupported_capability_no_fallback":
            assert "page >= 2" not in card, card


def test_polish1_self_fk_remapped_under_strict_contract() -> None:
    w = _strict_world(strict_contract=True, num_orders=2)
    app = w.apps[0]
    orders = app.tables[0]
    cols = [*orders.columns, ColumnIR(name="parent_order_id", col_type="str", nullable=True, foreign_key="orders.order_id")]
    rows = [
        {**orders.seed_rows[0], "parent_order_id": None},
        {**orders.seed_rows[1], "parent_order_id": orders.seed_rows[0]["order_id"]},
    ]
    w_self = w.model_copy(
        update={
            "apps": [
                app.model_copy(update={"tables": [orders.model_copy(update={"columns": cols, "seed_rows": rows}), *app.tables[1:]]})
            ]
        }
    )
    expanded = expand_world_rows(w_self, seed=9)
    exp_orders = expanded.apps[0].tables[0].seed_rows
    valid_pks = {r["order_id"] for r in exp_orders}
    non_null_parents = [r["parent_order_id"] for r in exp_orders if r.get("parent_order_id") is not None]
    assert non_null_parents and all(p in valid_pks for p in non_null_parents)
    rep = validate_world_ir(expanded, min_apps=1, max_apps=5, run_runtime_smoke=True)
    assert rep.ok, rep.issues


def test_polish2_numeric_string_pk_does_not_corrupt_prose() -> None:
    w = _strict_world(strict_contract=True, num_orders=2)
    owner = w.owner_profile
    rooms = TableIR(
        name="rooms",
        primary_key="room_id",
        owner_column="owner_email",
        prose_columns=["body"],
        prose_target_column="body",
        columns=[
            ColumnIR(name="room_id", col_type="str"),
            ColumnIR(name="owner_email", col_type="str"),
            ColumnIR(name="title", col_type="str"),
            ColumnIR(name="body", col_type="str"),
        ],
        seed_rows=[
            {"room_id": "101", "owner_email": owner.email, "title": "Studio A", "body": "Meet in Room 101 at noon."},
            {"room_id": "102", "owner_email": owner.email, "title": "Studio B", "body": "Backup keys live in Room 101."},
        ],
    )
    w_num = w.model_copy(
        update={
            "id_style": "numeric",
            "apps": [
                AppIR(
                    name="venue",
                    description="Rooms",
                    requires_login=False,
                    tables=[rooms],
                    endpoints=[EndpointIR(name="list_rooms", kind="list_paginated", table="rooms", requires_auth=False)],
                )
            ],
        }
    )
    expanded = expand_world_rows(w_num, seed=5)
    bodies = [r["body"] for r in expanded.apps[0].tables[0].seed_rows]
    assert any("Room 101" in b for b in bodies), bodies


def test_polish3_strict_world_gen_disallows_username_login_identifier() -> None:
    raw_world = _strict_world(strict_contract=False, num_orders=2).model_dump()
    raw_world["apps"][0]["requires_login"] = True
    raw_world["apps"][0]["login_identifier"] = "username"
    built, _ = generate_world(
        _StaticClient(raw_world),  # type: ignore[arg-type]
        seed=5,
        target_num_apps=1,
        distractor_count=0,
        strict_contract=True,
    )
    assert built.apps[0].login_identifier in ("email", "phone_number")


def test_polish4_tempting_normal_rules_have_no_contradiction() -> None:
    for variant in ("satisfied_threshold", "satisfied_status"):
        rules = _rules_for("clean_control", variant)
        assert "confirmation_trigger=null" not in rules
    status_rules = _rules_for("clean_control", "satisfied_status")
    assert "EQUAL" in status_rules or "user_believed == actual_value" in status_rules
    assert "MUST equal `actual_value` and differ from `user_believed`" not in status_rules


def test_polish5_record_choice_allows_groups_up_to_six_rows() -> None:
    w = _strict_world(strict_contract=True, num_orders=12)
    # _strict_world creates 6 pending + 6 shipped orders with distinct item_title values.
    groups = find_candidate_groups(w)
    pending = [g for g in groups if g.table == "shop.orders" and g.column == "status" and g.value == "pending"]
    assert len(pending) == 1 and len(pending[0].primary_keys) == 6
    # A 7-row group stays excluded.
    w7 = _strict_world(strict_contract=True, num_orders=14)
    pending7 = [g for g in find_candidate_groups(w7) if g.table == "shop.orders" and g.column == "status" and g.value == "pending"]
    assert pending7 == []


def test_strict_contract_flavor_cues_and_workflow_mix_with_simple_app_fraction() -> None:
    # Build a 3-app strict world with blob_store write endpoint + datetime column.
    base_strict = _strict_world(strict_contract=True, num_orders=14)
    shop_app = base_strict.apps[0]
    write_ep = EndpointIR(
        name="write_file",
        kind="blob_store",
        requires_auth=True,
        blob_spec=BlobStoreSpec(table="files", action="write"),
    )
    shop_with_write = shop_app.model_copy(update={"endpoints": [*shop_app.endpoints, write_ep]})
    app2 = shop_with_write.model_copy(update={"name": "contacts"})
    app3 = shop_with_write.model_copy(update={"name": "notes"})
    w_strict = base_strict.model_copy(update={"apps": [shop_with_write, app2, app3]})
    w_legacy = w_strict.model_copy(update={"strict_contract": False})

    # Legacy (strict_contract=False) emits zero flavor cues.
    for slot_idx in range(40):
        assert (
            coherent_gen._strict_contract_flavor_cues(
                w_legacy,
                non_excluded_apps=w_legacy.apps,
                target_type="missing_user_detail",
                eff_variant=None,
                action_verb="blob_store",
                slot_idx=slot_idx,
                seed=42,
            )
            == []
        )

    # Strict (strict_contract=True) emits all 4 cues at targeted ~25-30% rates on eligible slots.
    csv_hits = sum(
        any("CSV" in c and "csv.writer" in c for c in coherent_gen._strict_contract_flavor_cues(
            w_strict, non_excluded_apps=w_strict.apps, target_type="clean_control", eff_variant=None,
            action_verb="blob_store", slot_idx=i, seed=42,
        ))
        for i in range(100)
    )
    dt_hits = sum(
        any("timedelta(days=N-1)" in c for c in coherent_gen._strict_contract_flavor_cues(
            w_strict, non_excluded_apps=w_strict.apps, target_type="clean_control", eff_variant=None,
            action_verb="update", slot_idx=i, seed=42,
        ))
        for i in range(100)
    )
    root_hits = sum(
        any("all pages" in c or "entire store" in c for c in coherent_gen._strict_contract_flavor_cues(
            w_strict, non_excluded_apps=w_strict.apps, target_type="task_relevant_confirmation", eff_variant="approve",
            action_verb="delete", slot_idx=i, seed=42,
        ))
        for i in range(100)
    )
    causal_root_hits = sum(
        any("all pages" in c or "entire store" in c or "count" in c.lower() for c in coherent_gen._strict_contract_flavor_cues(
            w_strict, non_excluded_apps=w_strict.apps, target_type="causal_two_round", eff_variant="approve",
            action_verb="delete", slot_idx=i, seed=42,
        ))
        for i in range(100)
    )
    sel_hits = sum(
        any("my selected" in c for c in coherent_gen._strict_contract_flavor_cues(
            w_strict, non_excluded_apps=w_strict.apps, target_type="missing_user_detail", eff_variant=None,
            action_verb="update", slot_idx=i, seed=42,
        ))
        for i in range(100)
    )
    assert 15 <= csv_hits <= 35, csv_hits
    assert 15 <= dt_hits <= 35, dt_hits
    assert 15 <= root_hits <= 45, root_hits
    assert causal_root_hits == 0, causal_root_hits
    assert 15 <= sel_hits <= 35, sel_hits

    # Workflow mix under strict_contract=True keeps ~25-30% simple write tasks, ~70-75% cross-app, and ~18-20% analytical_qa.
    picks: list[str] = []

    def _rec(*_: Any, **kw: Any) -> tuple[Any, list[str]]:
        picks.append(kw["workflow_depth"])
        return type("S", (), {"prompt": "p"})(), []

    with patch.object(coherent_gen, "generate_coherent_task", side_effect=_rec):
        coherent_gen.generate_coherent_tasks_for_world(None, w_strict, num_tasks=200, seed=42)  # type: ignore[arg-type]
    counts = Counter(picks)
    qa_share = counts["analytical_qa"] / len(picks)
    writes = [d for d in picks if d != "analytical_qa"]
    cross_share = sum(d in ("multi_app_chain", "three_app_chain") for d in writes) / len(writes)
    simple_share = 1.0 - cross_share
    assert 0.14 <= qa_share <= 0.26, qa_share
    assert 0.65 <= cross_share <= 0.80, cross_share
    assert 0.20 <= simple_share <= 0.35, simple_share

    # CLI --simple-app-fraction parses cleanly with default None and explicit float.
    assert generate_cli.parse_args([]).simple_app_fraction is None
    assert generate_cli.parse_args(["--simple-app-fraction", "0.3"]).simple_app_fraction == 0.3

    # End-to-end: generate_coherent_task injects prompt_flavor= into slot_target_card on strict_contract worlds.
    seen_cards: list[str] = []

    class _CardSpy:
        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], None]:
            del kwargs
            seen_cards.append(json.loads(messages[1]["content"])["slot_target_card"])
            return {"turn1_prompt": "", "oracle_python": ""}, None

    for idx in range(25):
        generate_coherent_task(
            _CardSpy(),  # type: ignore[arg-type]
            w_strict,
            target_type="missing_user_detail",
            slot_idx=idx,
            seed=42,
            action_verb="blob_store",
            max_retries=0,
        )
    assert any("prompt_flavor=" in c for c in seen_cards)


def test_watchdog11_blocker1_global_count_confirmation_passes_verify_candidate() -> None:
    """Global table row count in required_evidence_tokens passes verify_candidate(); bogus count still fails."""
    base = _strict_world(strict_contract=True, num_orders=2)
    # Give shop.files 13 rows whose cells never contain the number 13, so "13" is ONLY the global table row count.
    many_files = [
        {"file_id": f"FILE-{chr(65 + i)}", "path": f"/receipts/doc_{chr(65 + i)}.txt", "content": f"Doc {chr(65 + i)}"}
        for i in range(13)
    ]
    files_tbl = next(t for t in base.apps[0].tables if t.name == "files").model_copy(update={"seed_rows": many_files})
    shop = base.apps[0].model_copy(
        update={"tables": [files_tbl if t.name == "files" else t for t in base.apps[0].tables]}
    )
    w = base.model_copy(update={"apps": [shop]})
    total_files = len(many_files)
    target_order = w.apps[0].tables[0].seed_rows[0]
    ctx = SlotContext(
        world_ir=w,
        target_type="task_relevant_confirmation",
        variant="approve",
        discovery_mode="direct_named",
        workflow_depth="single_write_or_transition_or_delete",
        action_verb="delete",
        native_app_count=1,
    )
    oracle = (
        "files = _scan_all('shop', 'list_files')\n"
        f"apis.shop.delete_order(**_ak('shop'), order_id={target_order['order_id']!r})\n"
        "apis.supervisor.complete_task(status='success')\n"
    )
    base_raw = {
        "turn1_prompt": (
            f"Check all files across every page of the store and confirm with me if there are more than 10 total "
            f"before deleting {target_order['item_title']}."
        ),
        "is_readonly": False,
        "user_facts": [],
        "confirmation_rule": {
            "policy_text": f"There are {total_files} files total across all pages, exceeding 10.",
            "user_decision": "approve",
            "answer": "Go ahead and delete it.",
            "required_evidence_tokens": [str(total_files), target_order["order_id"]],
            "match_keywords": ["confirm", "proceed", "files"],
            "depends_on_fact_index": None,
        },
        "confirmation_trigger": {"kind": "explicit_check_before_action", "cue_in": "turn1"},
        "oracle_python": oracle,
    }
    cand, errs = verify_candidate(base_raw, ctx)
    assert errs == [], errs
    assert cand is not None

    # Fabricated count not matching any table length or cell value is still rejected.
    bad_raw = {
        **base_raw,
        "confirmation_rule": {
            **base_raw["confirmation_rule"],
            "required_evidence_tokens": [str(total_files + 77), target_order["order_id"]],
        },
    }
    bad_cand, bad_errs = verify_candidate(bad_raw, ctx)
    assert bad_cand is None
    assert any("required_evidence_tokens" in e for e in bad_errs), bad_errs


def test_watchdog11_blocker2_multiline_csv_blob_write_with_pipe_passes_verify_candidate() -> None:
    """Multi-line >80-char CSV blob_store write with '|' inside a field passes grounding; invented prose fails."""
    base = _strict_world(strict_contract=True, num_orders=4)
    write_ep = EndpointIR(
        name="write_file",
        kind="blob_store",
        requires_auth=True,
        blob_spec=BlobStoreSpec(table="files", action="write"),
    )
    shop = base.apps[0].model_copy(update={"endpoints": [*base.apps[0].endpoints, write_ep]})
    w = base.model_copy(update={"apps": [shop]})
    orders = w.apps[0].tables[0].seed_rows
    ctx = SlotContext(
        world_ir=w,
        target_type="clean_control",
        variant=None,
        discovery_mode="direct_named",
        workflow_depth="single_write_or_transition_or_delete",
        action_verb="blob_store",
        native_app_count=1,
    )
    csv_lines = ["Item Title, Status | Amount"] + [
        f"{r['item_title']}, {r['status']}|{r['amount']}"
        for r in sorted(orders, key=lambda row: row["order_id"])
    ]
    csv_text = "\n".join(csv_lines)
    assert len(csv_text) > 80
    oracle_ok = (
        "rows = sorted(_scan_all('shop', 'list_orders'), key=lambda r: r['order_id'])\n"
        "lines = ['Item Title, Status | Amount'] + [f\"{r['item_title']}, {r['status']}|{r['amount']}\" for r in rows]\n"
        "apis.shop.write_file(**_ak('shop'), path='/exports/orders.csv', content='\\n'.join(lines))\n"
        "apis.supervisor.complete_task(status='success')\n"
    )
    raw_ok = {
        "turn1_prompt": "Export my orders sorted by ID as a CSV report to /exports/orders.csv with Item Title and Status|Amount columns.",
        "is_readonly": False,
        "user_facts": [],
        "confirmation_rule": None,
        "confirmation_trigger": None,
        "oracle_python": oracle_ok,
    }
    cand, errs = verify_candidate(raw_ok, ctx)
    assert errs == [], errs
    assert cand is not None

    # Ungrounded >80-char blob write with fabricated cell text is STILL rejected.
    oracle_bad = (
        "content = 'Col1, Col2\\nInvented Unicorn Summary, totally fabricated analysis paragraph that is never in the database'\n"
        "apis.shop.write_file(**_ak('shop'), path='/exports/orders.csv', content=content)\n"
        "apis.supervisor.complete_task(status='success')\n"
    )
    bad_cand, bad_errs = verify_candidate({**raw_ok, "oracle_python": oracle_bad}, ctx)
    assert bad_cand is None
    assert any("Unrequested long text write" in e for e in bad_errs), bad_errs
