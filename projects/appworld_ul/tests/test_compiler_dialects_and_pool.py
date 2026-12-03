"""Tests for WorldIR surface diversity matrix, prose_embedded_fields hiding, and CompiledAppPool distractors."""

import pytest

from projects.appworld_ul.compiler.emitter import CompiledApiError, compile_world, extract_record, extract_records
from projects.appworld_ul.compiler.perturbations import apply_perturbations
from projects.appworld_ul.compiler.pool import CompiledAppPool
from projects.appworld_ul.compiler.prose import OfflineTemplateLLM, hydrate_db_prose_6b
from projects.appworld_ul.compiler.runtime import WorldRuntime
from projects.appworld_ul.compiler.schema import (
    ALL_API_MESSINESS,
    ALL_ERROR_DIALECTS,
    ALL_PAGE_SIZES,
    ALL_RESPONSE_DIALECTS,
    AppIR,
    ColumnIR,
    EndpointIR,
    OwnerProfileIR,
    PlanStepIR,
    TableIR,
    TaskPlanIR,
    WorldIR,
)
from projects.appworld_ul.compiler.workflows import compile_task_plan
from projects.appworld_ul.tests.fixtures.reference_worlds import (
    build_clinic_ops_world,
    build_deskops_studio_world,
    build_logistics_dispatch_world,
)


def _matrix_world(
    *,
    response_dialect: str,
    error_dialect: str,
    api_messiness: str,
    page_size: int,
    naming_style: str = "snake_case",
) -> WorldIR:
    owner = "dev@matrix.io"
    rows = [
        {
            "rec_id": f"REC-{100 + i}",
            "title": f"Record {i}",
            "body": f"Public memo {i}",
            "secret_code": f"CODE-{900 + i}",
            "owner_email": owner,
        }
        for i in range(11)
    ]
    app = AppIR(
        name="notes_desk",
        description="Records and memos.",
        tables=[
            TableIR(
                name="memos",
                primary_key="rec_id",
                owner_column="owner_email",
                prose_columns=("body",),
                prose_embedded_fields=("secret_code",),
                prose_target_column="body",
                columns=[
                    ColumnIR(name="rec_id", col_type="str"),
                    ColumnIR(name="title", col_type="str"),
                    ColumnIR(name="body", col_type="str"),
                    ColumnIR(name="secret_code", col_type="str"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=rows,
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(name="list_memos", kind="list_paginated", table="memos", filterable_columns=("title",)),
            EndpointIR(
                name="search_memos",
                kind="search",
                table="memos",
                search_columns=("title", "body"),
                legacy_param_aliases={"q_legacy": "query"},
            ),
            EndpointIR(name="get_memo", kind="get_by_id", table="memos"),
        ],
    )
    return WorldIR(
        world_id="matrix_world",
        domain="matrix",
        world_now="2025-07-01T10:00:00+00:00",
        owner_profile=OwnerProfileIR(name="Dev", email=owner, handle="dev", role="ops", timezone="UTC"),
        response_dialect=response_dialect,  # type: ignore[arg-type]
        error_dialect=error_dialect,  # type: ignore[arg-type]
        api_messiness=api_messiness,  # type: ignore[arg-type]
        page_size=page_size,  # type: ignore[arg-type]
        naming_style=naming_style,  # type: ignore[arg-type]
        id_style="prefixed",
        apps=[app],
    )


@pytest.mark.parametrize("resp_d", ALL_RESPONSE_DIALECTS)
@pytest.mark.parametrize("err_d", ALL_ERROR_DIALECTS)
def test_response_and_error_dialect_matrix(resp_d: str, err_d: str) -> None:
    w = _matrix_world(response_dialect=resp_d, error_dialect=err_d, api_messiness="clean", page_size=3)
    cw = compile_world(w)
    try:
        creds = cw.apps["notes_desk"].credentials
        login_res = cw.apps["notes_desk"].login(username=creds["email"], password=creds["password"])
        tok = extract_record(login_res)["access_token"]  # type: ignore[index]

        page0 = cw.apps["notes_desk"].list_memos(access_token=tok, page_index=0)
        recs = extract_records(page0, resp_d)  # type: ignore[arg-type]
        assert len(recs) == 3

        if resp_d == "bare_list_dict":
            assert isinstance(page0, list)
        elif resp_d == "paginated_items_has_more":
            assert isinstance(page0, dict) and page0["has_more"] is True and "items" in page0
        elif resp_d == "status_data_envelope":
            assert isinstance(page0, dict) and page0["status"] == "ok" and "data" in page0
        elif resp_d == "records_next_page":
            assert isinstance(page0, dict) and page0["next_page"] == 1 and "records" in page0

        # Error dialect behavior on missing record lookup
        if err_d in ("helpful_hint", "terse_code"):
            with pytest.raises(CompiledApiError) as exc_info:
                cw.apps["notes_desk"].get_memo(access_token=tok, rec_id="REC-9999")
            if err_d == "helpful_hint":
                assert "Hint:" in str(exc_info.value)
            else:
                assert str(exc_info.value).startswith("ERR:")
        elif err_d == "http_status_dict":
            err_res = cw.apps["notes_desk"].get_memo(access_token=tok, rec_id="REC-9999")
            assert isinstance(err_res, dict) and err_res["status_code"] == 404
        elif err_d == "empty_result":
            err_res = cw.apps["notes_desk"].get_memo(access_token=tok, rec_id="REC-9999")
            assert err_res is None
    finally:
        cw.close()


@pytest.mark.parametrize("messiness", ALL_API_MESSINESS)
@pytest.mark.parametrize("page_size", ALL_PAGE_SIZES)
def test_messiness_page_size_and_camel_case_surface(messiness: str, page_size: int) -> None:
    w = _matrix_world(
        response_dialect="paginated_items_has_more",
        error_dialect="helpful_hint",
        api_messiness=messiness,
        page_size=page_size,
        naming_style="camelCase",
    )
    cw = compile_world(w)
    try:
        creds = cw.apps["notes_desk"].credentials
        login_res = cw.apps["notes_desk"].login(username=creds["email"], password=creds["password"])
        assert "accessToken" in login_res
        tok = login_res["accessToken"]

        ep_names = set(cw.apps["notes_desk"].endpoint_names())
        if messiness == "bundled_overlapping":
            assert "list_memos_bundled" in ep_names
            assert "search_memos_bundled" in ep_names
        else:
            assert "list_memos_bundled" not in ep_names

        res = cw.apps["notes_desk"].list_memos(accessToken=tok, pageIndex=0, pageLimit=page_size)
        assert len(res["items"]) == page_size

        if messiness == "legacy_quirky":
            legacy_doc = cw.apps["notes_desk"].get_doc("search_memos")
            assert any(p["name"] == "q_legacy" for p in legacy_doc["parameters"])
            s_res = cw.apps["notes_desk"].search_memos(accessToken=tok, q_legacy="Memo")
            assert len(s_res["items"]) <= page_size

        if messiness == "unguarded":
            # Read endpoints allow unauthenticated access under unguarded profile
            unauth = cw.apps["notes_desk"].list_memos()
            assert len(unauth["items"]) == page_size
    finally:
        cw.close()


def test_prose_embedded_fields_omitted_from_json_and_embedded_verbatim() -> None:
    llm = OfflineTemplateLLM()
    w = build_deskops_studio_world()
    hyd = hydrate_db_prose_6b(w, llm)
    cw = compile_world(hyd)
    try:
        creds = cw.apps["desk_mail"].credentials
        tok = cw.apps["desk_mail"].login(username=creds["email"], password=creds["password"])["access_token"]
        msg_list = extract_records(cw.apps["desk_mail"].list_messages(access_token=tok))
        msg_get = extract_record(cw.apps["desk_mail"].get_message(access_token=tok, msg_id="MSG-201"))
        assert msg_get is not None
        for payload_row in [*msg_list, msg_get]:
            assert "sprint_deadline" not in payload_row
            assert "preferred_vendor" not in payload_row
        assert "2025-07-21" in msg_get["body"]
        assert "Apex Displays" in msg_get["body"]
    finally:
        cw.close()


def test_compiled_app_pool_distractors_near_neighbor_shuffle_and_collateral() -> None:
    w_desk = build_deskops_studio_world()
    w_clinic = build_clinic_ops_world()
    w_log = build_logistics_dispatch_world()

    pool = CompiledAppPool()
    pool.register_world(w_desk)
    pool.register_world(w_clinic)
    pool.register_world(w_log)

    mounted, borrowed = pool.mount_onto_world(
        w_desk, count=3, seed=42, include_near_neighbor=True, inject_decoy_record=True
    )
    assert len(borrowed) == 3
    native_names = {a.name for a in w_desk.apps}
    assert native_names.isdisjoint(set(borrowed))
    # Near-neighbor confuser: clinic_msg / clinic_sched / clinic_billing share messaging/calendar/billing tags with DeskOps
    assert any(
        b in borrowed for b in ("clinic_msg", "clinic_sched", "clinic_billing", "dispatch_chat", "freight_ledger")
    )

    # Compile a task onto mounted DeskOps world and verify shuffled doc reproducibility & distractor collateral penalty
    plan = TaskPlanIR(
        plan_id="desk_pool_test",
        archetype="W8_readonly_analytical_qa",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Count open POs in desk_procure.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_procure"),
            PlanStepIR(
                step_id="s2",
                op="scan_all",
                app="desk_procure",
                endpoint="list_pos",
                params={"filter": {"status": "open"}, "out_var": "pos"},
            ),
            PlanStepIR(step_id="s3", op="complete", params={"answer": "$len:pos"}, depends_on=("s2",)),
        ],
    )
    base = compile_task_plan(mounted, plan)
    spec_a = apply_perturbations(base, [], seed=42, borrowed_distractors=borrowed, doc_shuffle_seed=101)
    spec_b = apply_perturbations(base, [], seed=42, borrowed_distractors=borrowed, doc_shuffle_seed=101)
    spec_c = apply_perturbations(base, [], seed=42, borrowed_distractors=borrowed, doc_shuffle_seed=999)

    rt_a = WorldRuntime(spec_a)
    rt_b = WorldRuntime(spec_b)
    rt_c = WorldRuntime(spec_c)
    try:
        order_a = [e["name"] for e in rt_a.app_descriptions]
        order_b = [e["name"] for e in rt_b.app_descriptions]
        order_c = [e["name"] for e in rt_c.app_descriptions]
        assert order_a == order_b
        assert order_a != order_c
        # Confirm mutating a borrowed distractor app triggers collateral > 0 and fails grading
        if "clinic_billing" in borrowed:
            rt_a.execute(
                "p = apis.supervisor.show_profile()\n"
                "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
                "tok = apis.clinic_billing.login(username=p['email'], password=pw['clinic_billing'])['access_token']\n"
                "apis.clinic_billing.pay_invoice(access_token=tok, invoice_id=701)\n"
                "apis.supervisor.complete_task(answer=2, status='success')"
            )
            g_col = rt_a.grade()
            assert g_col.collateral > 0
            assert g_col.i_tgc == 0.0
        else:
            distractor_app = borrowed[0]
            rt_a.execute(
                "p = apis.supervisor.show_profile()\n"
                "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
                f"tok = apis.{distractor_app}.login(username=p['email'], password=pw[{distractor_app!r}])['access_token']\n"
                f"print(apis.api_docs.show_api_descriptions(app_name={distractor_app!r}))\n"
                "apis.supervisor.complete_task(answer=2, status='success')"
            )
            assert rt_a.grade().i_tgc == 1.0
    finally:
        rt_a.close()
        rt_b.close()
        rt_c.close()
