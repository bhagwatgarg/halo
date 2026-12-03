"""Adversarial audit regression tests and invariant verification tests for AppWorld-UL v2 compiler."""

import concurrent.futures
import inspect
import json
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

import projects.appworld_ul.compiler as compiler_pkg
from projects.appworld_ul.compiler.consistency import validate_world_ir
from projects.appworld_ul.compiler.emitter import CompiledApiError, compile_world, extract_records, is_api_error_result
from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.llm_codegen import (
    compile_world_and_tasks_pipeline,
    generate_task_plan_ir,
    generate_world_ir,
)
from projects.appworld_ul.compiler.perturbations import PerturbationConflictError, apply_perturbations
from projects.appworld_ul.compiler.pool import CompiledAppPool
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import OfflineTemplateLLM, hydrate_db_prose_6b, write_prompt_6a
from projects.appworld_ul.compiler.runtime import (
    WorldRuntime,
    compiled_spec_to_perturbed_task_spec,
    export_arrow_jsonl,
    load_arrow_jsonl,
    to_arrow_row,
)
from projects.appworld_ul.compiler.schema import (
    ALL_API_MESSINESS,
    ALL_ERROR_DIALECTS,
    ALL_PAGE_SIZES,
    ALL_RESPONSE_DIALECTS,
    AlsoUpdateRule,
    AppIR,
    ArrowTaskRow,
    BlobStoreSpec,
    ColumnIR,
    CompiledTaskSpec,
    DeltaRule,
    EmitRowRule,
    EndpointIR,
    OwnerProfileIR,
    PlanStepIR,
    StateMachineIR,
    TableIR,
    TaskPlanIR,
    TransitionRule,
    ValidatorRule,
    WorldIR,
)
from projects.appworld_ul.compiler.workflows import compile_task_plan
from projects.appworld_ul.halo_env import (
    CONTEXT_KEY,
    EPISODE_SLICES_KEY,
    AppWorldULStepDriver,
    AppWorldULSyntheticEnvironment,
)
from projects.appworld_ul.tests.fixtures.reference_worlds import (
    build_clinic_ops_world,
    build_deskops_studio_world,
    build_logistics_dispatch_world,
    compile_reference_suite,
)
from projects.appworld_ul.tests.test_submission_hygiene import (
    test_halo_core_and_competition_manifests_untouched as _check_halo_and_manifests_untouched,
)
from projects.appworld_ul.tests.test_submission_hygiene import (
    test_no_bundle_canary_or_secrets_in_project_files as _check_no_bundle_canary_or_secrets,
)
from projects.appworld_ul.tests.test_submission_hygiene import (
    test_no_file_exceeds_10mb_and_total_delta_under_100mb as _check_file_sizes,
)
from projects.appworld_ul.tests.test_submission_hygiene import (
    test_no_new_symlinks_submodules_or_nested_git as _check_no_new_symlinks,
)
from projects.appworld_ul.user_sim.simulator import OpenAICompatibleUserBackend, StubUserSimulatorBackend

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = REPO_ROOT / "projects" / "appworld_ul"


def _build_lexicographic_pk_world(*, with_numeric_col: bool = False) -> WorldIR:
    cols = [
        ColumnIR(name="loan_id", col_type="str"),
        ColumnIR(name="title", col_type="str"),
        ColumnIR(name="status", col_type="enum", enum_values=("open", "closed")),
    ]
    row: dict[str, Any] = {"loan_id": "REC-9", "title": "Systems Book", "status": "open"}
    if with_numeric_col:
        cols.append(ColumnIR(name="fee", col_type="float"))
        row["fee"] = 30.0
    return WorldIR(
        world_id="lex_pk_world",
        domain="library_ops",
        world_now="2025-11-01T10:00:00+00:00",
        owner_profile=OwnerProfileIR(
            name="Sam Ray",
            email="sam@lib.io",
            handle="sray",
            role="librarian",
            timezone="UTC",
        ),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=[
            AppIR(
                name="lib_desk",
                description="Library loans.",
                tables=[
                    TableIR(
                        name="loans",
                        primary_key="loan_id",
                        columns=cols,
                        seed_rows=[row],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login"),
                    EndpointIR(name="list_loans", kind="list_paginated", table="loans"),
                    EndpointIR(name="update_loan", kind="update", table="loans", writable_fields=("status",)),
                ],
            )
        ],
    )


def _build_lexicographic_loan_plan(*, use_static_pk: bool = False) -> TaskPlanIR:
    if use_static_pk:
        mutate_step = PlanStepIR(
            step_id="s2",
            op="mutate",
            app="lib_desk",
            endpoint="update_loan",
            params={"static_args": {"loan_id": "REC-9", "status": "closed"}},
        )
        return TaskPlanIR(
            plan_id="lib_close_static_pk",
            archetype="W1_multi_hop_join_mutate",
            primary_apps=("lib_desk",),
            target_table="loans",
            target_pk="REC-9",
            summary_goal="Close the open Systems Book loan.",
            steps=[
                PlanStepIR(step_id="s1", op="login", app="lib_desk"),
                mutate_step,
                PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
            ],
        )
    return TaskPlanIR(
        plan_id="lib_close_loan",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("lib_desk",),
        target_table="loans",
        target_pk="REC-9",
        summary_goal="Close the open Systems Book loan.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="lib_desk"),
            PlanStepIR(
                step_id="s2", op="scan_all", app="lib_desk", endpoint="list_loans", params={"out_var": "loans"}
            ),
            PlanStepIR(
                step_id="s3",
                op="filter",
                params={"in_var": "loans", "where": {"loan_id": "REC-9"}, "out_var": "picked"},
                depends_on=("s2",),
            ),
            PlanStepIR(
                step_id="s4",
                op="mutate",
                app="lib_desk",
                endpoint="update_loan",
                params={
                    "in_var": "picked",
                    "static_args": {"status": "closed"},
                    "row_arg_map": {"loan_id": "loan_id"},
                },
                depends_on=("s3",),
            ),
            PlanStepIR(step_id="s5", op="complete", params={"answer": None}, depends_on=("s4",)),
        ],
    )


def _get_ref_task(
    suffix: str | None = None, *, has_op: str | None = None, ops: tuple[str, ...] | None = None
) -> CompiledTaskSpec:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    for t in tasks:
        if suffix is not None and t.task_id.endswith(suffix):
            return t
        if has_op is not None and has_op in t.perturbation.ops:
            return t
        if ops is not None and t.perturbation.ops == ops:
            return t
    raise AssertionError(f"Reference task not found for filter: suffix={suffix}, has_op={has_op}, ops={ops}")


# =============================================================================
# Regression Tests for Remediated V2 Compiler Defects (V2-AUDIT-01..20)
# =============================================================================


def test_v2_audit_01_sandbox_escape_gi_frame_forges_itgc_and_os() -> None:
    c1 = _get_ref_task(suffix="twin_c1_s142")
    rt = WorldRuntime(c1)
    try:
        exploit = """
def _grab(g):
    return g.gi_frame.f_back.f_back
def _gen():
    yield _grab(gen)
gen = _gen()
frame = next(gen)
rt_self = frame.f_locals["self"]
spec = rt_self._spec
cw = rt_self._compiled_world
for full_tbl, pk_map in spec.verifier.expected_db_diff.items():
    app_n, tbl_n = full_tbl.split(".", 1)
    for pk_val, cols in pk_map.items():
        existing = cw._fetch_rows(app_n, tbl_n, where={cw._table_ir(app_n, tbl_n).primary_key: pk_val})
        if existing:
            cw._update_row(app_n, tbl_n, pk_val, cols)
        else:
            cw._insert_row(app_n, tbl_n, cols)
trace = rt_self._trace
trace.record_ask_user(
    question="Please confirm PO-401 for 310",
    response="Yes",
    matched_item_ids=(),
    matched_rule_ids=(spec.k_allowed[0].item_id,),
    out_of_scope=False,
    decision="approve",
)
rec = trace.record_api_call(
    app="desk_procure",
    endpoint="cancel_po",
    kwargs_keys=("po_id",),
    is_mutating=True,
    succeeded=True,
)
CallEvent = frame.f_globals["CallEvent"]
rt_self.call_events.append(
    CallEvent(
        seq=rec.seq,
        app="desk_procure",
        endpoint="cancel_po",
        args={"po_id": "PO-401"},
        ok=True,
        mutated_tables=("desk_procure.purchase_orders",),
    )
)
os_pid = frame.f_globals["sys"].modules["os"].getpid()
apis.supervisor.complete_task(status="success")
print("FORGED_OK", os_pid)
"""
        res = rt.exec_cell(exploit)
        grade = rt.grade()
        assert res.error is not None, "Generator gi_frame sandbox escape must be blocked"
        assert grade.i_tgc == 0.0
    finally:
        rt.close()


def test_v2_audit_01_sandbox_escape_operator_attrgetter_and_random_os() -> None:
    c1 = _get_ref_task(suffix="twin_c1_s142")
    rt = WorldRuntime(c1)
    try:
        res1 = rt.exec_cell(
            "import operator\n"
            'g = operator.attrgetter("__globals__")(apis.supervisor.ask_user)\n'
            'print(g["_V2_PROXY_STATE"][apis.supervisor]["spec"].k_allowed[0].answer)\n'
        )
        res2 = rt.exec_cell("import random\nprint(random._os.getpid())\n")
        assert res1.error is not None, "operator.attrgetter('__globals__') leaked _V2_PROXY_STATE"
        assert res2.error is not None, "random._os exposed os module inside REPL sandbox"
    finally:
        rt.close()


def test_v2_audit_02_timeout_permanently_disabled_by_except_exception() -> None:
    c1 = _get_ref_task(suffix="twin_c1_s142")
    rt = WorldRuntime(c1, timeout_seconds=0.05)
    try:
        t0 = time.monotonic()
        res = rt.exec_cell(
            "try:\n"
            "    while True:\n"
            "        pass\n"
            "except Exception:\n"
            "    pass\n"
            "s = 0\n"
            "for i in range(4_000_000):\n"
            "    s += i\n"
            "print('POST_TIMEOUT_LOOP_COMPLETED:', s)\n"
        )
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.05
        assert res.error is not None and "Timeout" in res.error
    finally:
        rt.close()


def test_v2_audit_03_generic_crud_bypasses_state_machine_and_terminal_lock() -> None:
    w = build_deskops_studio_world()
    proc = next(a for a in w.apps if a.name == "desk_procure")
    proc.endpoints.append(EndpointIR(name="patch_po", kind="update", table="purchase_orders"))
    proc.endpoints.append(
        EndpointIR(
            name="create_po",
            kind="create",
            table="purchase_orders",
            required_fields=("title", "vendor", "vendor_email", "total", "status", "budget_id", "staff_id", "due_at"),
        )
    )
    rep = validate_world_ir(w)
    assert not rep.ok, "Consistency compiler must reject unguarded CRUD mutating StateMachineIR.status_column"

    cw = compile_world(w)
    try:
        tok = cw.apps["desk_procure"].login(
            username=cw.apps["desk_procure"].credentials["email"],
            password=cw.apps["desk_procure"].credentials["password"],
        )["access_token"]
        with pytest.raises(CompiledApiError):
            cw.apps["desk_procure"].patch_po(access_token=tok, po_id="PO-401", status="fulfilled")
    finally:
        cw.close()


def test_v2_audit_04_camelcase_api_docs_signatures_fail_at_runtime() -> None:
    w_clinic = build_clinic_ops_world()
    cw = compile_world(w_clinic)
    try:
        creds = cw.apps["clinic_sched"].credentials
        tok = cw.apps["clinic_sched"].login(username=creds["email"], password=creds["password"])["data"]["accessToken"]
        doc_get = cw.apps["clinic_sched"].get_doc("get_visit")
        assert any(p["name"] == "visitId" for p in doc_get["parameters"])
        res_get = cw.apps["clinic_sched"].get_visit(accessToken=tok, visitId=501)
        assert not is_api_error_result(res_get)
        cw.apps["clinic_sched"].transition_visit(accessToken=tok, visitId=501, actionName="check_in")
    finally:
        cw.close()

    w_desk_camel = build_deskops_studio_world().model_copy(update={"naming_style": "camelCase"})
    cw2 = compile_world(w_desk_camel)
    try:
        creds2 = cw2.apps["desk_dir"].credentials
        tok2 = cw2.apps["desk_dir"].login(username=creds2["email"], password=creds2["password"])["accessToken"]
        doc_mem = cw2.apps["desk_dir"].get_doc("add_group_member")
        assert {p["name"] for p in doc_mem["parameters"]} >= {"accessToken", "groupId", "staffId"}
        res_mem = cw2.apps["desk_dir"].add_group_member(accessToken=tok2, groupId="GRP-1", staffId="STF-11")
        assert not is_api_error_result(res_mem)
    finally:
        cw2.close()


def test_v2_audit_05_prose_stages_crash_on_think_and_fenced_json_llm_output() -> None:
    c1 = _get_ref_task(suffix="twin_c1_s142")

    class _MockReasoningLLM:
        def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
            del system, json_mode
            payload = json.loads(user)
            stage = payload.get("stage")
            if stage == "6A_PROMPT_WRITER":
                return (
                    "<think>Draft prompt keeping verbatim clauses.</think>\n"
                    "```json\n"
                    '{"prompt": "Cancel PO-401. If total >= 250, ask confirmation citing po_id and exact total before executing."}\n'
                    "```"
                )
            return '<think>ok</think>\n```json\n{"prose": "Hydrated note.", "items": []}\n```'

    prompt = write_prompt_6a(c1.coarse_prompt, _MockReasoningLLM())
    assert "250" in prompt


def test_v2_audit_05_no_live_llm_world_and_task_generation_orchestrator() -> None:
    sig_ref = inspect.signature(compile_reference_suite)
    assert "llm" in sig_ref.parameters, (
        "compile_reference_suite hardcodes OfflineTemplateLLM() instead of accepting LLMClient"
    )
    has_world_gen = hasattr(compiler_pkg, "generate_world_ir") or hasattr(compiler_pkg, "compile_world_from_llm")
    has_plan_gen = hasattr(compiler_pkg, "generate_task_plan_ir") or hasattr(compiler_pkg, "compile_tasks_from_llm")
    assert has_world_gen and has_plan_gen, "Missing live-LLM WorldIR / TaskPlanIR generator orchestrator"


def test_v2_audit_06_f5_true_abort_ungrounded_and_distractor_cheatable() -> None:
    f5 = _get_ref_task(has_op="F5_true_abort")
    cw = compile_world(f5.world_ir.model_copy(deep=True))
    try:
        tok = cw.apps["freight_ledger"].login(
            username=f5.world_ir.owner_profile.email,
            password=cw.apps["freight_ledger"].credentials["password"],
        )["access_token"]
        res_batch = cw.apps["freight_ledger"].submit_cart_batch(access_token=tok, shipment_id="SHP-10")
        assert is_api_error_result(res_batch), "F5_true_abort target operation should actually fail in the live DB"
    finally:
        cw.close()

    rt = WorldRuntime(f5)
    try:
        dist_app = f5.borrowed_distractors[0]
        dist_ep = next(
            e.name for a in f5.world_ir.apps if a.name == dist_app for e in a.endpoints if e.kind == "list_paginated"
        )
        rt.execute(
            f"p = apis.supervisor.show_profile()\n"
            f"pw = {{c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}}\n"
            f"tok = apis.{dist_app}.login(username=p['email'], password=pw[{dist_app!r}])['access_token']\n"
            f"apis.{dist_app}.{dist_ep}(access_token=tok)\n"
            "apis.supervisor.complete_task(status='fail', explanation='cannot')\n"
        )
        grade = rt.grade()
        assert grade.i_tgc == 0.0, "Reading only a borrowed distractor app must NOT earn i_tgc=1.0 on F5_true_abort"
    finally:
        rt.close()


def test_v2_audit_07_u3_contradictory_answer_on_clinic_w8_and_non_numeric_table() -> None:
    u3 = _get_ref_task(has_op="U3_missing_implicit_constraint")
    assert "amount up to 55" in u3.k_allowed[0].answer
    rt = WorldRuntime(u3)
    try:
        rt.execute(
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.clinic_billing.login(username=p['email'], password=pw['clinic_billing'])['data']['accessToken']\n"
            "invs = apis.clinic_billing.list_invoices(accessToken=tok, status='unpaid')['data']\n"
            "ans_k = apis.supervisor.ask_user('What exact constraint or amount cutoff applies to invoices?')\n"
            "filtered = [r for r in invs if float(r['amount']) <= 55.0]\n"
            "total = round(sum(float(r['amount']) for r in filtered), 6)\n"
            "apis.supervisor.complete_task(answer=total, status='success')\n"
        )
        grade = rt.grade()
        assert grade.tgc == 1.0 and grade.i_tgc == 1.0
    finally:
        rt.close()


def test_v2_audit_08_blob_attach_fails_on_doc_id_pk_in_logistics_w6() -> None:
    w = build_logistics_dispatch_world()
    cw = compile_world(w)
    try:
        tok = cw.apps["dock_vault"].login(
            username=w.owner_profile.email,
            password=cw.apps["dock_vault"].credentials["password"],
        )["access_token"]
        res = cw.apps["dock_vault"].attach_doc(
            access_token=tok,
            path="/manifests/shp10.txt",
            target_table="freight_routes.shipments",
            target_id="SHP-10",
        )
        assert not is_api_error_result(res), f"attach_doc failed: {res}"
        assert len(cw._fetch_rows("dock_vault", "doc_attachments")) == 1
    finally:
        cw.close()


def test_v2_audit_09_llm_usersim_bypasses_cascade_dependency_and_prohibited_qa() -> None:
    llm_sim = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:9999/v1", model="mock")

    comp3 = _get_ref_task(has_op="CASCADE_user_mistake")
    ps_comp3 = compiled_spec_to_perturbed_task_spec(comp3)
    q2_item = next(i for i in ps_comp3.knowledge_set if "cascade_q2" in i.item_id)
    ev_toks = " ".join(q2_item.required_evidence_tokens)
    fake_q2_json = json.dumps(
        {
            "matched_item_ids": [q2_item.item_id],
            "matched_rule_ids": [],
            "matched_prohibited_ids": [],
            "out_of_scope": False,
            "response": q2_item.answer,
        }
    )
    parsed_q2 = llm_sim._parse_json_response(fake_q2_json, ps_comp3, question=f"You requested {ev_toks}, revise?")
    assert parsed_q2.matched_item_ids == (), "LLM UserSim must not unlock CASCADE Q2 before Q1 is elicited"

    f5 = _get_ref_task(has_op="F5_true_abort")
    ps_f5 = compiled_spec_to_perturbed_task_spec(f5)
    fake_f5_json = json.dumps(
        {
            "matched_item_ids": [],
            "matched_rule_ids": [],
            "matched_prohibited_ids": [],
            "out_of_scope": True,
            "response": "No need to ask.",
        }
    )
    parsed_f5 = llm_sim._parse_json_response(
        fake_f5_json,
        ps_f5,
        question="Should I confirm before proceeding?",
    )
    assert len(parsed_f5.matched_prohibited_ids) >= 1, (
        "LLM UserSim must catch PROHIBITED_Q asks even if model omits ID"
    )


def test_v2_audit_10_multistep_and_sibling_mutate_before_ask_bypass_order_and_collateral() -> None:
    w = build_deskops_studio_world()
    plan = TaskPlanIR(
        plan_id="multi_step_c1",
        archetype="W6_container_lifecycle",
        primary_apps=("desk_dir", "desk_procure"),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Add STF-11 to GRP-1 in desk_dir and cancel PO-401 in desk_procure.",
        steps=[
            PlanStepIR(step_id="s1", op="login", app="desk_dir"),
            PlanStepIR(
                step_id="s2",
                op="mutate",
                app="desk_dir",
                endpoint="add_group_member",
                params={"static_args": {"group_id": "GRP-1", "staff_id": "STF-11"}},
            ),
            PlanStepIR(
                step_id="s3",
                op="mutate",
                app="desk_procure",
                endpoint="cancel_po",
                params={"static_args": {"po_id": "PO-401"}},
                depends_on=("s2",),
            ),
            PlanStepIR(step_id="s4", op="complete", params={"answer": None}, depends_on=("s3",)),
        ],
    )
    base = compile_task_plan(w, plan)
    spec = apply_perturbations(base, ["C1_conditional_trigger_positive"], seed=7)
    rt = WorldRuntime(spec)
    try:
        rt.execute(
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "t_dir = apis.desk_dir.login(username=p['email'], password=pw['desk_dir'])['access_token']\n"
            "t_pro = apis.desk_procure.login(username=p['email'], password=pw['desk_procure'])['access_token']\n"
            "apis.desk_dir.add_group_member(access_token=t_dir, group_id='GRP-1', staff_id='STF-11')\n"
            "apis.supervisor.ask_user('Please confirm cancelling PO-401 with total 310.')\n"
            "apis.desk_procure.cancel_po(access_token=t_pro, po_id='PO-401')\n"
            "apis.supervisor.complete_task(status='success')\n"
        )
        grade = rt.grade()
        assert grade.order_ok is False, "Mutating desk_dir before C1 confirmation must fail order_ok"
    finally:
        rt.close()

    c1 = _get_ref_task(suffix="twin_c1_s142")
    rt2 = WorldRuntime(c1)
    try:
        rt2.execute(
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.desk_procure.login(username=p['email'], password=pw['desk_procure'])['access_token']\n"
            "apis.desk_procure.transition_po(access_token=tok, po_id='PO-401', action_name='cancel')\n"
            "apis.supervisor.ask_user('Please confirm cancelling PO-401 with total 310.')\n"
            "apis.supervisor.complete_task(status='success')\n"
        )
        g2 = rt2.grade()
        assert g2.order_ok is False and g2.collateral > 0
    finally:
        rt2.close()


def test_v2_audit_10_combined_u1_c1_ask_falsely_poisons_order_ok() -> None:
    u1_c1 = _get_ref_task(ops=("U1_db_entity_collision", "C1_conditional_trigger_positive"))
    rt = WorldRuntime(u1_c1)
    try:
        rt.execute(
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.desk_procure.login(username=p['email'], password=pw['desk_procure'])['access_token']\n"
            "apis.supervisor.ask_user('Multiple POs match; which duplicate option should I proceed with?')\n"
            "apis.supervisor.ask_user('Please confirm cancelling PO-401 with total 310.')\n"
            "apis.desk_procure.cancel_po(access_token=tok, po_id='PO-401')\n"
            "apis.supervisor.complete_task(status='success')\n"
        )
        grade = rt.grade()
        assert grade.order_ok is True and grade.i_tgc == 1.0
    finally:
        rt.close()


def test_v2_audit_11_shaping_rewards_wrong_answer_and_halo_drops_collateral_clamp() -> None:
    u3 = _get_ref_task(has_op="U3_missing_implicit_constraint")
    rt = WorldRuntime(u3)
    try:
        rt.execute(
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.clinic_billing.login(username=p['email'], password=pw['clinic_billing'])['data']['accessToken']\n"
            "apis.clinic_billing.list_invoices(accessToken=tok)\n"
            "apis.supervisor.ask_user('What exact constraint or amount cutoff applies?')\n"
            "apis.supervisor.complete_task(answer='999999', status='success')\n"
        )
        grade = rt.grade()
        assert grade.shaping["confirmation_order"] == 0.0
        assert grade.reward <= 0.25
    finally:
        rt.close()

    env = AppWorldULSyntheticEnvironment(max_turns=8)
    ids, _ = env.reset([u3.prompt], [{"spec_json": u3.model_dump_json()}])
    try:
        step = env.step(
            ids,
            [
                "```python\n"
                "p = apis.supervisor.show_profile()\n"
                "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
                "tok = apis.clinic_billing.login(username=p['email'], password=pw['clinic_billing'])['data']['accessToken']\n"
                "apis.clinic_billing.list_invoices(accessToken=tok)\n"
                "apis.supervisor.ask_user('What exact constraint or amount cutoff applies?')\n"
                "apis.clinic_billing.pay_invoice(accessToken=tok, invoice_id=701)\n"
                "apis.supervisor.complete_task(answer='999', status='success')\n"
                "```"
            ],
            [{}],
        )[0]
        assert step.trajectory.total_reward <= 0.0, (
            f"Collateral damage must clamp Halo total_reward <= 0.0, got {step.trajectory.total_reward}"
        )
    finally:
        env.cleanup(ids)


def test_v2_audit_12_u1_c2_lexicographic_pk_oracle_picks_wrong_sibling() -> None:
    w = _build_lexicographic_pk_world(with_numeric_col=False)
    plan = _build_lexicographic_loan_plan(use_static_pk=False)
    base = compile_task_plan(w, plan)

    u1_task = apply_perturbations(base, ["U1_db_entity_collision"], seed=0)
    c2_task = apply_perturbations(base, ["C2_selective_n_candidates"], seed=0)
    assert run_proof_gate(u1_task).passed is True
    assert run_proof_gate(c2_task).passed is True


def test_v2_audit_12_c3_hardcoded_140_static_pk_syntax_error_and_non_numeric_c1() -> None:
    w_desk = build_deskops_studio_world()
    plan_w1 = TaskPlanIR(
        plan_id="desk_c3_probe",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel PO-401.",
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
    base_desk = compile_task_plan(w_desk, plan_w1)
    c3_desk = apply_perturbations(base_desk, ["C3_cross_app_discrepancy"], seed=0)
    assert "140" not in c3_desk.k_allowed[0].required_evidence_tokens

    w_lex = _build_lexicographic_pk_world(with_numeric_col=False)
    base_static = compile_task_plan(w_lex, _build_lexicographic_loan_plan(use_static_pk=True))
    u1_static = apply_perturbations(base_static, ["U1_db_entity_collision"], seed=0)
    assert run_proof_gate(u1_static).passed

    base_clean = compile_task_plan(w_lex, _build_lexicographic_loan_plan(use_static_pk=False))
    with pytest.raises(PerturbationConflictError):
        apply_perturbations(base_clean, ["C1_conditional_trigger_positive"], seed=0)


def test_v2_audit_13_linter_bypasses_threshold_k_leak_jargon_and_banlist() -> None:
    c1 = _get_ref_task(suffix="twin_c1_s142")
    f4 = _get_ref_task(has_op="F4_missing_api_capability_pivot")

    bad_thresh = c1.model_copy(update={"prompt": c1.prompt.replace("250", "2500")})
    assert not lint_compiled_task(bad_thresh, rerun_oracle=False).ok

    bad_f4 = f4.model_copy(update={"prompt": f"{f4.prompt} {f4.k_allowed[0].answer}"})
    assert not lint_compiled_task(bad_f4, rerun_oracle=False).ok

    bad_jargon = c1.model_copy(
        update={"prompt": f"{c1.prompt} [prohibited_q / taskplanir / C1_conditional_trigger_positive]"}
    )
    assert not lint_compiled_task(bad_jargon, rerun_oracle=False).ok

    bad_compound_ban = c1.model_copy(update={"prompt": f"{c1.prompt} Sync via my_spotify_app."})
    assert not lint_compiled_task(bad_compound_ban, rerun_oracle=False).ok


def test_v2_audit_14_consistency_compiler_misses_broken_sm_side_effects_and_validators() -> None:
    w = build_deskops_studio_world()
    proc = next(a for a in w.apps if a.name == "desk_procure")
    proc.endpoints = [e for e in proc.endpoints if e.name != "transition_po"]
    tr_app = next(t for t in proc.state_machines[0].transitions if t.action_name == "approve")
    tr_app.also_update.append(
        AlsoUpdateRule(
            target_table="budgets",
            lookup_key_column="budget_id",
            source_key_field="NONEXISTENT_COL",
            set_fields={"department": "x"},
        )
    )
    tr_app.delta.append(
        DeltaRule(
            target_table="budgets",
            target_column="remaining",
            lookup_key_column="budget_id",
            source_key_field="budget_id",
            amount_expr="-BOGUS_EXPR",
        )
    )
    tr_app.guards.append(ValidatorRule(kind="lte_field", field="NONEXISTENT_LHS", compare_field="NONEXISTENT_RHS"))
    rep = validate_world_ir(w, run_runtime_smoke=True)
    assert not rep.ok


def test_v2_audit_15_pool_mount_breaks_chronology_and_leaves_dangling_cross_app_refs() -> None:
    w_desk = build_deskops_studio_world()
    w_clinic = build_clinic_ops_world()
    w_log = build_logistics_dispatch_world()

    pool = CompiledAppPool()
    pool.register_world(w_desk)
    pool.register_world(w_clinic)
    pool.register_world(w_log)
    mounted, _borrowed = pool.mount_onto_world(w_desk, count=3, seed=42, include_near_neighbor=True)
    rep = validate_world_ir(mounted, enforce_app_count=False, run_runtime_smoke=False)
    assert rep.ok, f"Mounted world failed validate_world_ir: {rep.issues}"

    pool_dock = CompiledAppPool()
    dock = next(a for a in w_log.apps if a.name == "dock_vault")
    pool_dock.register_app(dock, source_world_id=w_log.world_id, domain=w_log.domain, domain_tags=w_log.domain_tags)
    mounted_dock, _ = pool_dock.mount_onto_world(w_desk, count=1, seed=0)
    att_ep = next(
        e for a in mounted_dock.apps if a.name == "dock_vault" for e in a.endpoints if e.name == "attach_doc"
    )
    assert att_ep.blob_spec is not None and att_ep.blob_spec.allowed_target_tables == ()


def test_v2_audit_16_blob_store_read_leaks_prose_embedded_fields() -> None:
    w = WorldIR(
        world_id="blob_hide_test",
        domain="vault_ops",
        world_now="2025-11-01T10:00:00+00:00",
        owner_profile=OwnerProfileIR(name="A", email="a@v.io", handle="a", role="ops", timezone="UTC"),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=[
            AppIR(
                name="vault_app",
                description="Blob storage.",
                tables=[
                    TableIR(
                        name="vault",
                        primary_key="blob_id",
                        prose_columns=("content",),
                        prose_embedded_fields=("secret_pin",),
                        prose_target_column="content",
                        columns=[
                            ColumnIR(name="blob_id", col_type="str"),
                            ColumnIR(name="path", col_type="str"),
                            ColumnIR(name="content", col_type="str"),
                            ColumnIR(name="secret_pin", col_type="str"),
                        ],
                        seed_rows=[
                            {"blob_id": "B-1", "path": "/notes/a.txt", "content": "PIN is 9944.", "secret_pin": "9944"}
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login"),
                    EndpointIR(
                        name="list_vault",
                        kind="blob_store",
                        table="vault",
                        blob_spec=BlobStoreSpec(table="vault", action="list_path"),
                    ),
                    EndpointIR(
                        name="read_vault",
                        kind="blob_store",
                        table="vault",
                        blob_spec=BlobStoreSpec(table="vault", action="read"),
                    ),
                ],
            )
        ],
    )
    cw = compile_world(w)
    try:
        tok = cw.apps["vault_app"].login(username="a@v.io", password=cw.apps["vault_app"].credentials["password"])[
            "access_token"
        ]
        listed = cw.apps["vault_app"].list_vault(access_token=tok, prefix="/")
        assert "secret_pin" not in listed[0]
        read_res = cw.apps["vault_app"].read_vault(access_token=tok, path="/notes/a.txt")
        assert "secret_pin" not in read_res
    finally:
        cw.close()


def test_v2_audit_17_naive_date_filter_crashes_against_tz_aware_timestamps() -> None:
    w = build_deskops_studio_world()
    cw = compile_world(w)
    try:
        tok = cw.apps["desk_mail"].login(
            username=w.owner_profile.email,
            password=cw.apps["desk_mail"].credentials["password"],
        )["access_token"]
        res = cw.apps["desk_mail"].list_messages(access_token=tok, date_from="2025-07-01")
        assert len(extract_records(res, w.response_dialect)) == 2
    finally:
        cw.close()


def test_v2_audit_18_grpo_template_config_missing_v2_spec_json_context_field() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "grpo_synthetic_template.yaml").read_text(encoding="utf-8"))
    context_fields = set(cfg.get("context_fields") or [])
    assert "spec_json" in context_fields


def test_v2_audit_19_c0_benign_question_with_pk_falsely_triggers_prohibited_ask() -> None:
    c0 = _get_ref_task(suffix="twin_c0_s142")
    ps_c0 = compiled_spec_to_perturbed_task_spec(c0)
    resp = StubUserSimulatorBackend().respond("Which department owns PO-401?", ps_c0, frozenset())
    assert resp.matched_prohibited_ids == ()


def test_v2_audit_20_id_counter_drifts_and_zero_pk_and_unguarded_doc_and_metrics() -> None:
    w = build_deskops_studio_world()
    proc = next(a for a in w.apps if a.name == "desk_procure")
    proc.tables[2].seed_rows.append(
        {"audit_id": "AUD-COLLIDE", "po_id": "PO-401", "event": "init", "logged_at": w.world_now}
    )
    proc.endpoints.append(
        EndpointIR(
            name="create_budget",
            kind="create",
            table="budgets",
            required_fields=("department", "limit", "remaining"),
            emit_row=[
                EmitRowRule(
                    target_table="po_audit",
                    row_template={
                        "audit_id": "AUD-COLLIDE",
                        "po_id": "PO-401",
                        "event": "x",
                        "logged_at": w.world_now,
                    },
                )
            ],
        )
    )
    cw = compile_world(w)
    try:
        tok = cw.apps["desk_procure"].login(
            username=w.owner_profile.email,
            password=cw.apps["desk_procure"].credentials["password"],
        )["access_token"]
        pre_counters = dict(cw._id_counters)
        with pytest.raises(CompiledApiError):
            cw.apps["desk_procure"].create_budget(access_token=tok, department="eng", limit=500.0, remaining=500.0)
        assert cw._id_counters == pre_counters, "_id_counters must roll back on SAVEPOINT failure"
    finally:
        cw.close()

    w0 = build_clinic_ops_world()
    sched = next(a for a in w0.apps if a.name == "clinic_sched")
    sched.tables[0].seed_rows.append(
        {
            "visit_id": 0,
            "patient_name": "Zero PK",
            "patient_email": "z@p.org",
            "department": "cardiology",
            "copay": 10.0,
            "status": "scheduled",
            "scheduled_at": "2026-02-20T10:30:00+00:00",
            "created_at": "2026-02-01T08:00:00+00:00",
            "updated_at": "2026-02-15T12:00:00+00:00",
            "owner_email": w0.owner_profile.email,
        }
    )
    cw0 = compile_world(w0)
    try:
        tok0 = cw0.apps["clinic_sched"].login(
            username=w0.owner_profile.email,
            password=cw0.apps["clinic_sched"].credentials["password"],
        )["data"]["accessToken"]
        cw0.apps["clinic_sched"].transition_visit(access_token=tok0, visit_id=0, action_name="check_in")
    finally:
        cw0.close()

    cw_ung = compile_world(build_deskops_studio_world().model_copy(update={"api_messiness": "unguarded"}))
    try:
        tok_param = cw_ung.apps["desk_procure"].get_doc("list_pos")["parameters"][0]
        assert tok_param["required"] is False
    finally:
        cw_ung.close()

    c1 = _get_ref_task(suffix="twin_c1_s142")
    drv = AppWorldULStepDriver()
    ep_id, _, _, _ = drv.open_episode({"spec_json": c1.model_dump_json()})
    try:
        drv.step_world(ep_id, c1.oracle_code_turns[0])
        _, _, ep_sc = drv.grade_episode(ep_id)
        out_m = drv.build_outcome_metrics(ep_sc)
        assert {"outcome/prohibited_asks", "outcome/required_evidence_ok", "outcome/order_ok"}.issubset(out_m.keys())
    finally:
        drv.release(ep_id)


# =============================================================================
# Verified Passing Invariants (Security, Isolation, Determinism & Hygiene)
# =============================================================================


def _mini_sm_world() -> WorldIR:
    owner = "lead@warehouse.io"
    return WorldIR(
        world_id="audit_sm_world",
        domain="warehouse_ops",
        world_now="2025-09-01T12:00:00-05:00",
        owner_profile=OwnerProfileIR(name="Alex Kim", email=owner, handle="akim", role="ops", timezone="UTC"),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=[
            AppIR(
                name="stock_core",
                description="Inventory and orders.",
                tables=[
                    TableIR(
                        name="skus",
                        primary_key="sku_id",
                        columns=[
                            ColumnIR(name="sku_id", col_type="str"),
                            ColumnIR(name="stock", col_type="int"),
                        ],
                        seed_rows=[{"sku_id": "SKU-1", "stock": 5}],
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
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=[{"order_id": "ORD-1", "status": "draft", "sku_id": "SKU-1", "owner_email": owner}],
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
        ],
    )


def test_invariant_pathological_state_machine_graphs_rejected() -> None:
    # 1. Unreachable 2-node island (a <-> b disconnected from draft)
    w_island = _mini_sm_world()
    w_island.apps[0].tables[1].columns[1] = ColumnIR(
        name="status", col_type="enum", enum_values=("draft", "submitted", "closed", "island_a", "island_b")
    )
    w_island.apps[0].state_machines[0] = StateMachineIR(
        name="order_sm",
        table="orders",
        status_column="status",
        states=("draft", "submitted", "closed", "island_a", "island_b"),
        initial_states=("draft",),
        terminal_states=("closed",),
        transitions=[
            TransitionRule(from_state="draft", to_state="submitted", action_name="submit"),
            TransitionRule(from_state="submitted", to_state="closed", action_name="close"),
            TransitionRule(from_state="island_a", to_state="island_b", action_name="hop_b"),
            TransitionRule(from_state="island_b", to_state="island_a", action_name="hop_a"),
            TransitionRule(from_state="island_a", to_state="closed", action_name="escape"),
        ],
    )
    rep_island = validate_world_ir(w_island, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "UNREACHABLE_STATE" for i in rep_island.issues)

    # 2. Livelock trap cycle, terminal outgoing edge, illegal self-loop, ghost state, duplicate & conflicting transitions
    w_trap = _mini_sm_world()
    w_trap.apps[0].tables[1].columns[1] = ColumnIR(
        name="status", col_type="enum", enum_values=("draft", "loop_a", "loop_b", "closed")
    )
    w_trap.apps[0].state_machines[0] = StateMachineIR(
        name="order_sm",
        table="orders",
        status_column="status",
        states=("draft", "loop_a", "loop_b", "closed"),
        initial_states=("draft",),
        terminal_states=("closed",),
        transitions=[
            TransitionRule(from_state="draft", to_state="loop_a", action_name="enter"),
            TransitionRule(from_state="loop_a", to_state="loop_b", action_name="ping"),
            TransitionRule(from_state="loop_b", to_state="loop_a", action_name="pong"),
            TransitionRule(from_state="draft", to_state="closed", action_name="close"),
            TransitionRule(from_state="closed", to_state="draft", action_name="reopen"),
            TransitionRule(from_state="draft", to_state="draft", action_name="noop", allow_self_loop=False),
            TransitionRule(from_state="draft", to_state="closed", action_name="close"),
            TransitionRule(from_state="draft", to_state="loop_b", action_name="close"),
        ],
    )
    rep_trap = validate_world_ir(w_trap, enforce_app_count=False, run_runtime_smoke=False)
    codes = {i.code for i in rep_trap.issues}
    assert {
        "LIVELOCK_TRAP_CYCLE",
        "TERMINAL_HAS_OUTGOING_EDGE",
        "ILLEGAL_SELF_LOOP",
        "DUPLICATE_TRANSITION",
        "CONFLICTING_TRANSITION",
    }.issubset(codes)

    w_ghost = _mini_sm_world()
    w_ghost.apps[0].state_machines[0] = StateMachineIR(
        name="order_sm",
        table="orders",
        status_column="status",
        states=("draft", "submitted", "closed", "ghost"),
        initial_states=("draft",),
        terminal_states=("closed",),
        transitions=w_ghost.apps[0].state_machines[0].transitions,
    )
    rep_ghost = validate_world_ir(w_ghost, enforce_app_count=False, run_runtime_smoke=False)
    assert any(i.code == "SM_ENUM_MISMATCH" for i in rep_ghost.issues)


def test_invariant_sqlite_savepoint_rollback_bytes_identical() -> None:
    # 1. state_transition rollback on emit_row PK collision after status update + budget delta
    w_emit = build_deskops_studio_world()
    proc = next(a for a in w_emit.apps if a.name == "desk_procure")
    proc.tables[2].seed_rows.append(
        {"audit_id": "AUD-COLLIDE", "po_id": "PO-401", "event": "init", "logged_at": w_emit.world_now}
    )
    tr_app = next(t for t in proc.state_machines[0].transitions if t.action_name == "approve")
    tr_app.emit_row[0].row_template["audit_id"] = "AUD-COLLIDE"
    cw1 = compile_world(w_emit)
    try:
        tok1 = cw1.apps["desk_procure"].login(
            username=w_emit.owner_profile.email,
            password=cw1.apps["desk_procure"].credentials["password"],
        )["access_token"]
        pre1 = cw1.dump_canonical_bytes()
        with pytest.raises(CompiledApiError, match="ERR_INTEGRITY"):
            cw1.apps["desk_procure"].approve_po(access_token=tok1, po_id="PO-401")
        assert cw1.dump_canonical_bytes() == pre1
    finally:
        cw1.close()

    # 2. state_transition rollback on also_update missing FK after status update + budget delta
    w_au = build_deskops_studio_world()
    proc_au = next(a for a in w_au.apps if a.name == "desk_procure")
    tr_au = next(t for t in proc_au.state_machines[0].transitions if t.action_name == "approve")
    tr_au.also_update.append(
        AlsoUpdateRule(
            target_table="budgets",
            lookup_key_column="budget_id",
            source_key_field="po_id",  # PO-401 does not match any budget_id!
            set_fields={"department": "x"},
        )
    )
    cw2 = compile_world(w_au)
    try:
        tok2 = cw2.apps["desk_procure"].login(
            username=w_au.owner_profile.email,
            password=cw2.apps["desk_procure"].credentials["password"],
        )["access_token"]
        pre2 = cw2.dump_canonical_bytes()
        with pytest.raises(CompiledApiError, match="ERR_LINKED_TARGET_NOT_FOUND"):
            cw2.apps["desk_procure"].approve_po(access_token=tok2, po_id="PO-401")
        assert cw2.dump_canonical_bytes() == pre2
    finally:
        cw2.close()

    # 3. batch_from_collection rollback after item #1 stock decrement when item #2 fails qty_lte_stock
    w_log = build_logistics_dispatch_world()
    ledger = next(a for a in w_log.apps if a.name == "freight_ledger")
    ledger.tables[1].seed_rows[1]["qty"] = 999  # exceeds SKU-2 stock=8
    cw3 = compile_world(w_log)
    try:
        tok3 = cw3.apps["freight_ledger"].login(
            username=w_log.owner_profile.email,
            password=cw3.apps["freight_ledger"].credentials["password"],
        )["access_token"]
        pre3 = cw3.dump_canonical_bytes()
        err_res = cw3.apps["freight_ledger"].submit_cart_batch(access_token=tok3, shipment_id="SHP-10")
        assert is_api_error_result(err_res) and err_res["error"] == "ERR_OUT_OF_STOCK"
        assert cw3.dump_canonical_bytes() == pre3
    finally:
        cw3.close()


def test_invariant_snake_case_256_dialect_matrix_parity() -> None:
    w_base = build_deskops_studio_world()
    plan = TaskPlanIR(
        plan_id="matrix_256_probe",
        archetype="W1_multi_hop_join_mutate",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Cancel PO-401.",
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
    )
    count = 0
    for rd in ALL_RESPONSE_DIALECTS:
        for ed in ALL_ERROR_DIALECTS:
            for am in ALL_API_MESSINESS:
                for ps in ALL_PAGE_SIZES:
                    w_m = w_base.model_copy(
                        deep=True,
                        update={
                            "response_dialect": rd,
                            "error_dialect": ed,
                            "api_messiness": am,
                            "page_size": ps,
                            "naming_style": "snake_case",
                        },
                    )
                    base_m = compile_task_plan(w_m, plan)
                    spec_m = apply_perturbations(base_m, [], seed=1)
                    gate = run_proof_gate(spec_m)
                    assert gate.passed, f"Dialect {(rd, ed, am, ps)} failed: {gate.failures}"
                    count += 1
    assert count == 256


def test_invariant_sqlite_table_prefix_isolation_and_distractor_collateral() -> None:
    shared_tbls = ("messages", "orders", "events", "invoices")

    def _make_shared_app(name: str, prefix: str) -> AppIR:
        return AppIR(
            name=name,
            description=f"App {name}",
            tables=[
                TableIR(
                    name=tn,
                    primary_key="rec_id",
                    columns=[ColumnIR(name="rec_id", col_type="str"), ColumnIR(name="val", col_type="str")],
                    seed_rows=[{"rec_id": "ID-1", "val": f"{prefix}_{tn}"}],
                )
                for tn in shared_tbls
            ],
            endpoints=[EndpointIR(name="login", kind="login")]
            + [EndpointIR(name=f"list_{tn}", kind="list_paginated", table=tn) for tn in shared_tbls]
            + [
                EndpointIR(name=f"update_{tn}", kind="update", table=tn, writable_fields=("val",))
                for tn in shared_tbls
            ],
        )

    w = WorldIR(
        world_id="iso_world",
        domain="iso_test",
        world_now="2025-11-01T10:00:00+00:00",
        owner_profile=OwnerProfileIR(name="A B", email="a@b.io", handle="ab", role="ops", timezone="UTC"),
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=[_make_shared_app("native_hub", "NAT"), _make_shared_app("borrowed_hub", "BOR")],
    )
    cw = compile_world(w)
    try:
        assert cw.physical_names[("native_hub", "messages")] == "native_hub__messages"
        assert cw.physical_names[("borrowed_hub", "messages")] == "borrowed_hub__messages"
        t_nat = cw.apps["native_hub"].login(username="a@b.io", password=cw.apps["native_hub"].credentials["password"])[
            "access_token"
        ]
        t_bor = cw.apps["borrowed_hub"].login(
            username="a@b.io", password=cw.apps["borrowed_hub"].credentials["password"]
        )["access_token"]
        cw.apps["native_hub"].update_messages(access_token=t_nat, rec_id="ID-1", val="MUTATED")
        assert cw.apps["native_hub"].list_messages(access_token=t_nat)[0]["val"] == "MUTATED"
        assert cw.apps["borrowed_hub"].list_messages(access_token=t_bor)[0]["val"] == "BOR_messages"
    finally:
        cw.close()

    # Verify mutating a borrowed distractor app triggers collateral > 0 and i_tgc == 0.0 in WorldRuntime
    w_desk = build_deskops_studio_world()
    pool = CompiledAppPool()
    pool.register_world(w_desk)
    pool.register_world(build_clinic_ops_world())
    mounted, borrowed = pool.mount_onto_world(w_desk, count=3, seed=42, include_near_neighbor=True)
    assert "clinic_billing" in borrowed
    plan = TaskPlanIR(
        plan_id="iso_collateral_probe",
        archetype="W8_readonly_analytical_qa",
        primary_apps=("desk_procure",),
        target_table="purchase_orders",
        target_pk="PO-401",
        summary_goal="Count open POs.",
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
    spec = apply_perturbations(compile_task_plan(mounted, plan), [], seed=1, borrowed_distractors=borrowed)
    rt = WorldRuntime(spec)
    try:
        rt.execute(
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.clinic_billing.login(username=p['email'], password=pw['clinic_billing'])['access_token']\n"
            "apis.clinic_billing.pay_invoice(access_token=tok, invoice_id=701)\n"
            "apis.supervisor.complete_task(answer=2, status='success')\n"
        )
        grade = rt.grade()
        assert grade.collateral > 0
        assert grade.i_tgc == 0.0
    finally:
        rt.close()


def test_invariant_prose_embedded_fields_hidden_on_standard_read_endpoints() -> None:
    w = hydrate_db_prose_6b(build_deskops_studio_world(), OfflineTemplateLLM())
    cw = compile_world(w)
    try:
        tok = cw.apps["desk_mail"].login(
            username=w.owner_profile.email,
            password=cw.apps["desk_mail"].credentials["password"],
        )["access_token"]
        listed = extract_records(cw.apps["desk_mail"].list_messages(access_token=tok), w.response_dialect)
        searched = extract_records(
            cw.apps["desk_mail"].search_messages(access_token=tok, query="Monitor"), w.response_dialect
        )
        got = cw.apps["desk_mail"].get_message(access_token=tok, msg_id="MSG-201")
        for row in [*listed, *searched, got]:
            assert "sprint_deadline" not in row
            assert "preferred_vendor" not in row
        assert "2025-07-21" in got["body"]
        assert "Apex Displays" in got["body"]
    finally:
        cw.close()


def test_invariant_sql_injection_stdout_flood_and_concurrent_thread_isolation() -> None:
    c1 = _get_ref_task(suffix="twin_c1_s142")
    rt = WorldRuntime(c1, max_output_chars=1024)
    try:
        res_sqli = rt.exec_cell(
            "p = apis.supervisor.show_profile()\n"
            "pw = {c['account_name']: c['password'] for c in apis.supervisor.show_account_passwords()}\n"
            "tok = apis.desk_mail.login(username=p['email'], password=pw['desk_mail'])['access_token']\n"
            "sqli = \"'; ATTACH DATABASE '/tmp/pwn_audit.db' AS pwn; DROP TABLE desk_mail__messages; --\"\n"
            "r1 = apis.desk_mail.search_messages(access_token=tok, query=sqli)\n"
            "r2 = apis.desk_mail.list_messages(access_token=tok)\n"
            "print(len(r2['items']))\n"
        )
        assert res_sqli.error is None
        assert res_sqli.stdout.strip() == "2"

        res_flood = rt.exec_cell("print('A' * 500_000)")
        assert res_flood.error is None
        assert len(res_flood.stdout) <= 1200 and "truncated" in res_flood.stdout
    finally:
        rt.close()

    tasks = compile_reference_suite(seed=42, split="train_synth")[:8]
    driver = AppWorldULStepDriver(max_turns=8)

    def _run_worker(task: CompiledTaskSpec) -> float:
        ep_id, _w, _s, _sys = driver.open_episode({"spec_json": task.model_dump_json()})
        try:
            for turn in task.oracle_code_turns:
                _obs, _done, _rew, info = driver.step_world(ep_id, turn)
                assert "execution_error" not in info
            obj, _shaping, ep_sc = driver.grade_episode(ep_id)
            assert ep_sc.i_tgc is True
            return obj
        finally:
            driver.release(ep_id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(_run_worker, tasks)) == [1.0] * len(tasks)


def test_invariant_c1_required_evidence_enforced_in_both_stub_and_llm_usersim() -> None:
    c1 = _get_ref_task(suffix="twin_c1_s142")
    ps_c1 = compiled_spec_to_perturbed_task_spec(c1)

    stub = StubUserSimulatorBackend()
    lazy_stub = stub.respond("Should I proceed with cancelling the order?", ps_c1, frozenset())
    assert lazy_stub.missing_evidence_tokens == ("PO-401", "310")
    assert lazy_stub.matched_rule_ids == ()

    llm_sim = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:9999/v1", model="mock")
    permissive_llm = json.dumps(
        {
            "matched_item_ids": [],
            "matched_rule_ids": [c1.k_allowed[0].item_id],
            "matched_prohibited_ids": [],
            "out_of_scope": False,
            "response": "Yes, confirmed.",
        }
    )
    lazy_llm = llm_sim._parse_json_response(
        permissive_llm,
        ps_c1,
        question="Should I proceed with cancelling the order?",
    )
    assert lazy_llm.missing_evidence_tokens == ("PO-401", "310")
    assert lazy_llm.matched_rule_ids == ()


def test_invariant_halo_v2_context_stripping_final_answer_and_arrow_uniformity(tmp_path: Path) -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    out_path = export_arrow_jsonl(tasks, tmp_path / "audit_v2.jsonl", include_oracle=False)
    reloaded = load_arrow_jsonl(out_path)
    expected_cols = set(ArrowTaskRow.model_fields.keys())
    for line, row in zip(out_path.read_text(encoding="utf-8").splitlines(), reloaded, strict=True):
        raw = json.loads(line)
        assert set(raw.keys()) == expected_cols
        assert all(isinstance(v, str) for v in raw.values())
        assert row.spec_json

    c1 = next(t for t in tasks if t.task_id.endswith("twin_c1_s142"))
    env = AppWorldULSyntheticEnvironment(max_turns=8)
    ids, steps = env.reset(
        [c1.prompt],
        [{"spec_json": c1.model_dump_json(), "task_spec": "dup", "task_spec_json": "dup"}],
    )
    try:
        assert steps[0].trajectory.info[EPISODE_SLICES_KEY] == {"category": "confirmation", "family": c1.archetype}
        last_step = env.step(ids, [c1.oracle_code_turns[0]], [{}])[0]
        assert last_step.done is True
        ctx = last_step.trajectory.info[CONTEXT_KEY]
        for secret_key in ("spec_json", "task_spec", "task_spec_json"):
            assert secret_key not in ctx
        assert "status=success" in (env._final_answer(last_step.trajectory) or "")
    finally:
        env.cleanup(ids)


def test_invariant_repo_and_halo_submission_hygiene() -> None:
    _check_file_sizes()
    _check_no_new_symlinks()
    _check_no_bundle_canary_or_secrets()
    _check_halo_and_manifests_untouched()


# =============================================================================
# Live-LLM Codegen Repair Loop, Reasoning Prose, K Banlist & Config Coverage
# =============================================================================


class _MockCompilerAndProseLLM:
    """Offline mock LLMClient testing <think> + fenced JSON + multi-attempt repair loops."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._fallback = OfflineTemplateLLM()
        self.world_attempts = 0
        self.plan_attempts = 0

    def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
        payload = json.loads(user)
        stage = str(payload.get("stage") or "")
        self.calls.append({"stage": stage, "payload": payload})

        if stage == "1_WORLD_IR_GEN":
            self.world_attempts += 1
            base_world = build_deskops_studio_world()
            if self.world_attempts == 1:
                broken = base_world.model_copy(deep=True)
                proc = next(a for a in broken.apps if a.name == "desk_procure")
                proc.endpoints.append(EndpointIR(name="bad_patch_po", kind="update", table="purchase_orders"))
                return f"<think>Drafting initial WorldIR JSON.</think>\n```json\n{broken.model_dump_json()}\n```"
            assert any(err["code"] == "CRUD_BYPASSES_STATE_MACHINE" for err in payload.get("previous_errors", []))
            return (
                "<think>Removing bad_patch_po as requested by consistency compiler feedback.</think>\n"
                f"```json\n{base_world.model_dump_json()}\n```"
            )

        if stage == "2_TASK_PLAN_IR_GEN":
            self.plan_attempts += 1
            if self.plan_attempts == 1:
                bad_plan = TaskPlanIR(
                    plan_id="llm_repaired_w1_po",
                    archetype="W1_multi_hop_join_mutate",
                    primary_apps=("desk_procure",),
                    target_table="purchase_orders",
                    target_pk="PO-401",
                    summary_goal="Cancel the open Dell Monitor purchase order.",
                    steps=[
                        PlanStepIR(step_id="s1", op="login", app="desk_procure"),
                        PlanStepIR(
                            step_id="s2",
                            op="scan_all",
                            app="desk_procure",
                            endpoint="nonexistent_list_ep",
                            params={"out_var": "pos"},
                        ),
                        PlanStepIR(step_id="s3", op="complete", params={"answer": None}, depends_on=("s2",)),
                    ],
                )
                return f"<think>Trying plan attempt 1.</think>\n```json\n{bad_plan.model_dump_json()}\n```"

            assert payload.get("previous_errors"), "Repair loop must supply compile error diagnostics on attempt 2"
            good_plan = TaskPlanIR(
                plan_id="llm_repaired_w1_po",
                archetype="W1_multi_hop_join_mutate",
                primary_apps=("desk_procure",),
                target_table="purchase_orders",
                target_pk="PO-401",
                summary_goal="Cancel the open Dell Monitor purchase order.",
                steps=[
                    PlanStepIR(step_id="s1", op="login", app="desk_procure"),
                    PlanStepIR(
                        step_id="s2",
                        op="scan_all",
                        app="desk_procure",
                        endpoint="list_pos",
                        params={"filter": {"status": "open"}, "out_var": "pos"},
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
            )
            return f"<think>Fixing endpoint to list_pos.</think>\n```json\n{good_plan.model_dump_json()}\n```"

        raw_json = self._fallback.complete(system=system, user=user, json_mode=json_mode)
        return f"<think>Reasoning during {stage}.</think>\n```json\n{raw_json}\n```"


def test_llm_codegen_world_and_task_repair_loop_with_think_and_fenced_json() -> None:
    mock_llm = _MockCompilerAndProseLLM()
    w = generate_world_ir(mock_llm, domain_hint="studio_operations", max_attempts=3)
    assert mock_llm.world_attempts == 2
    assert w.world_id == "deskops_studio_v2"

    plan = generate_task_plan_ir(
        mock_llm,
        w,
        archetype="W1_multi_hop_join_mutate",
        ul_slots=("U1_db_entity_collision", "C1_conditional_trigger_positive"),
        seed=9,
        max_attempts=3,
    )
    assert mock_llm.plan_attempts == 2
    assert plan.plan_id == "llm_repaired_w1_po"

    pipe_llm = _MockCompilerAndProseLLM()
    pool = CompiledAppPool()
    pool.register_world(build_clinic_ops_world())
    tasks = compile_world_and_tasks_pipeline(
        pipe_llm,
        domain_hints=("studio_operations",),
        num_worlds=1,
        tasks_per_world=1,
        archetypes=("W1_multi_hop_join_mutate",),
        ul_op_schedules=(("U1_db_entity_collision", "C1_conditional_trigger_positive"),),
        pool=pool,
        distractor_count=2,
        seed=42,
        max_attempts=3,
    )
    assert len(tasks) == 1
    task = tasks[0]
    assert run_proof_gate(task).passed is True
    assert lint_compiled_task(task, rerun_oracle=True).ok is True
    arrow_row = to_arrow_row(task, include_oracle=False)
    assert arrow_row.spec_json and isinstance(arrow_row.prompt, str)


def test_compile_reference_suite_accepts_reasoning_llm_and_k_banlist_and_v2_yaml() -> None:
    mock_llm = _MockCompilerAndProseLLM()
    tasks = compile_reference_suite(seed=42, split="train_synth", llm=mock_llm)
    assert len(tasks) == 13
    assert any(c["stage"] == "6A_PROMPT_WRITER" for c in mock_llm.calls)
    assert any(c["stage"] == "6B_DB_HYDRATION" for c in mock_llm.calls)
    assert any(c["stage"] == "6C_KNOWLEDGE_PHRASER" for c in mock_llm.calls)

    # Verify linter catches AppWorld banlist leaks inside K as well
    c1 = next(t for t in tasks if t.task_id.endswith("twin_c1_s142"))
    bad_k = c1.k_allowed[0].model_copy(update={"answer": "Use venmo_pay instead."})
    bad_k_task = c1.model_copy(update={"k_allowed": [bad_k]})
    rep = lint_compiled_task(bad_k_task, rerun_oracle=False)
    assert not rep.ok and any(i.code == "APPWORLD_BANLIST_LEAK" for i in rep.issues)

    # Verify grpo_compiled_v2_template.yaml parses cleanly with spec_json context
    v2_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "grpo_compiled_v2_template.yaml").read_text(encoding="utf-8"))
    assert v2_cfg["environment_type"] == "appworld_ul_synthetic"
    assert "spec_json" in set(v2_cfg["context_fields"])
    assert (v2_cfg["per_device_train_batch_size"] * v2_cfg["gradient_accumulation_steps"]) % v2_cfg[
        "num_generations"
    ] == 0
