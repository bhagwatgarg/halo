"""3 rich offline reference worlds (deskops_studio, clinic_ops, logistics_dispatch) and end-to-end compiler suite."""

from typing import Any

from projects.appworld_ul.compiler.consistency import validate_world_ir
from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.perturbations import apply_perturbations, build_counterfactual_twins
from projects.appworld_ul.compiler.pool import CompiledAppPool
from projects.appworld_ul.compiler.proof_gate import run_proof_gate
from projects.appworld_ul.compiler.prose import (
    LLMClient,
    OfflineTemplateLLM,
    ensure_required_verbatim_tokens_in_prompt,
    ensure_required_write_literals_in_prompt,
    hydrate_db_prose_6b,
    phrase_knowledge_6c,
    repair_prompt_identifiers,
    write_prompt_6a,
)
from projects.appworld_ul.compiler.schema import (
    AggregateSpec,
    AppIR,
    BatchFromCollectionSpec,
    BlobStoreSpec,
    CollectionMembershipSpec,
    ColumnIR,
    CompiledTaskSpec,
    DeltaRule,
    EmitRowRule,
    EndpointIR,
    NestedChildSpec,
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


def build_deskops_studio_world() -> WorldIR:
    """Build DeskOps Studio world (EST clock, paginated_items_has_more, helpful_hint, bundled_overlapping)."""
    owner = "maya.lin@deskops.io"
    now = "2025-07-14T16:20:00-04:00"
    created = "2025-07-01T10:00:00-04:00"
    updated = "2025-07-10T11:30:00-04:00"

    desk_dir = AppIR(
        name="desk_dir",
        description="Studio staff directory, team leads, and cost-center membership groups.",
        domain_tags=("directory", "staff", "studio", "deskops"),
        tables=[
            TableIR(
                name="staff",
                primary_key="staff_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="staff_id", col_type="str"),
                    ColumnIR(name="full_name", col_type="str"),
                    ColumnIR(name="email", col_type="str"),
                    ColumnIR(name="team", col_type="str"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {
                        "staff_id": "STF-10",
                        "full_name": "Alex Chen",
                        "email": "alex.chen@deskops.io",
                        "team": "hardware",
                        "owner_email": owner,
                    },
                    {
                        "staff_id": "STF-11",
                        "full_name": "Sara Patel",
                        "email": "sara.patel@deskops.io",
                        "team": "design",
                        "owner_email": owner,
                    },
                    {
                        "staff_id": "STF-12",
                        "full_name": "Devon Brooks",
                        "email": "devon.brooks@deskops.io",
                        "team": "infra",
                        "owner_email": owner,
                    },
                ],
            ),
            TableIR(
                name="workgroups",
                primary_key="group_id",
                columns=[
                    ColumnIR(name="group_id", col_type="str"),
                    ColumnIR(name="group_name", col_type="str"),
                ],
                seed_rows=[
                    {"group_id": "GRP-1", "group_name": "Hardware Launch"},
                    {"group_id": "GRP-2", "group_name": "Design Ops"},
                ],
            ),
            TableIR(
                name="group_members",
                primary_key="mem_id",
                columns=[
                    ColumnIR(name="mem_id", col_type="str"),
                    ColumnIR(name="group_id", col_type="str", foreign_key="workgroups.group_id"),
                    ColumnIR(name="staff_id", col_type="str", foreign_key="staff.staff_id"),
                    ColumnIR(name="added_at", col_type="datetime"),
                ],
                seed_rows=[
                    {"mem_id": "MEM-1", "group_id": "GRP-1", "staff_id": "STF-10", "added_at": created},
                ],
            ),
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(
                name="list_staff",
                kind="list_paginated",
                table="staff",
                filterable_columns=("team", "email"),
            ),
            EndpointIR(
                name="search_staff",
                kind="search",
                table="staff",
                search_columns=("full_name", "email", "team"),
            ),
            EndpointIR(name="get_staff", kind="get_by_id", table="staff"),
            EndpointIR(
                name="add_group_member",
                kind="collection_membership",
                table="group_members",
                membership_spec=CollectionMembershipSpec(
                    table="group_members",
                    action="add",
                    container_fk="group_id",
                    member_fk="staff_id",
                ),
            ),
            EndpointIR(
                name="remove_group_member",
                kind="collection_membership",
                table="group_members",
                membership_spec=CollectionMembershipSpec(
                    table="group_members",
                    action="remove",
                    container_fk="group_id",
                    member_fk="staff_id",
                ),
            ),
            EndpointIR(
                name="list_group_members",
                kind="collection_membership",
                table="group_members",
                membership_spec=CollectionMembershipSpec(
                    table="group_members",
                    action="list",
                    container_fk="group_id",
                    member_fk="staff_id",
                ),
            ),
        ],
    )

    desk_mail = AppIR(
        name="desk_mail",
        description="Internal studio email threads, vendor quotes, and operational memos.",
        domain_tags=("messaging", "email", "communications", "deskops"),
        tables=[
            TableIR(
                name="messages",
                primary_key="msg_id",
                owner_column="owner_email",
                prose_columns=("body",),
                prose_embedded_fields=("sprint_deadline", "preferred_vendor"),
                prose_target_column="body",
                columns=[
                    ColumnIR(name="msg_id", col_type="str"),
                    ColumnIR(name="folder", col_type="str"),
                    ColumnIR(name="sender_email", col_type="str"),
                    ColumnIR(name="subject", col_type="str"),
                    ColumnIR(name="body", col_type="str"),
                    ColumnIR(name="sprint_deadline", col_type="str"),
                    ColumnIR(name="preferred_vendor", col_type="str"),
                    ColumnIR(name="sent_at", col_type="datetime"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {
                        "msg_id": "MSG-201",
                        "folder": "procurement_ops",
                        "sender_email": "priya.shah@vendor.io",
                        "subject": "Monitor Sprint Delivery Spec",
                        "body": "<FILL_PROSE> Please coordinate urgent monitor PO.",
                        "sprint_deadline": "2025-07-21",
                        "preferred_vendor": "Apex Displays",
                        "sent_at": updated,
                        "owner_email": owner,
                    },
                    {
                        "msg_id": "MSG-202",
                        "folder": "archive_q2",
                        "sender_email": "ops@deskops.io",
                        "subject": "Dock Chairs Restock",
                        "body": "<FILL_PROSE> Standard seating restock note.",
                        "sprint_deadline": "2025-07-29",
                        "preferred_vendor": "Northwind Seating",
                        "sent_at": created,
                        "owner_email": owner,
                    },
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(
                name="list_messages",
                kind="list_paginated",
                table="messages",
                filterable_columns=("folder", "sender_email"),
                date_column="sent_at",
            ),
            EndpointIR(
                name="search_messages",
                kind="search",
                table="messages",
                filterable_columns=("folder",),
                search_columns=("subject", "body", "sender_email"),
                tag_column="folder",
                date_column="sent_at",
            ),
            EndpointIR(name="get_message", kind="get_by_id", table="messages"),
        ],
    )

    desk_cal = AppIR(
        name="desk_cal",
        description="Studio calendar events, deadlines, and sprint review bookings.",
        domain_tags=("calendar", "schedule", "events", "deskops"),
        tables=[
            TableIR(
                name="events",
                primary_key="event_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="event_id", col_type="str"),
                    ColumnIR(name="title", col_type="str"),
                    ColumnIR(name="scheduled_at", col_type="datetime"),
                    ColumnIR(name="staff_id", col_type="str", foreign_key="desk_dir.staff.staff_id"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {
                        "event_id": "EVT-301",
                        "title": "Monitor Delivery Review",
                        "scheduled_at": "2025-07-22T10:00:00-04:00",
                        "staff_id": "STF-10",
                        "owner_email": owner,
                    },
                    {
                        "event_id": "EVT-302",
                        "title": "Design Critique",
                        "scheduled_at": "2025-07-25T15:00:00-04:00",
                        "staff_id": "STF-11",
                        "owner_email": owner,
                    },
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(name="list_events", kind="list_paginated", table="events", date_column="scheduled_at"),
            EndpointIR(
                name="create_event",
                kind="create",
                table="events",
                id_prefix="EVT",
                required_fields=("title", "scheduled_at", "staff_id"),
                writable_fields=("title", "scheduled_at", "staff_id"),
                validators=[
                    ValidatorRule(kind="fk_exists", field="staff_id", target_table="desk_dir.staff"),
                    ValidatorRule(kind="datetime_must_be_future", field="scheduled_at"),
                ],
            ),
        ],
    )

    desk_procure = AppIR(
        name="desk_procure",
        description="Studio purchase orders, department budgets, and procurement audit logs.",
        domain_tags=("procurement", "orders", "budgets", "billing", "deskops"),
        tables=[
            TableIR(
                name="budgets",
                primary_key="budget_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="budget_id", col_type="str"),
                    ColumnIR(name="department", col_type="str"),
                    ColumnIR(name="limit", col_type="float"),
                    ColumnIR(name="remaining", col_type="float"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {
                        "budget_id": "BUD-1",
                        "department": "hardware",
                        "limit": 2000.0,
                        "remaining": 1500.0,
                        "owner_email": owner,
                    },
                    {
                        "budget_id": "BUD-2",
                        "department": "design",
                        "limit": 1000.0,
                        "remaining": 900.0,
                        "owner_email": owner,
                    },
                ],
            ),
            TableIR(
                name="purchase_orders",
                primary_key="po_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="po_id", col_type="str"),
                    ColumnIR(name="title", col_type="str"),
                    ColumnIR(name="vendor", col_type="str"),
                    ColumnIR(name="vendor_email", col_type="str"),
                    ColumnIR(name="total", col_type="float"),
                    ColumnIR(
                        name="status", col_type="enum", enum_values=("open", "approved", "fulfilled", "cancelled")
                    ),
                    ColumnIR(name="budget_id", col_type="str", foreign_key="budgets.budget_id"),
                    ColumnIR(name="staff_id", col_type="str", foreign_key="desk_dir.staff.staff_id"),
                    ColumnIR(name="due_at", col_type="datetime"),
                    ColumnIR(name="created_at", col_type="datetime"),
                    ColumnIR(name="updated_at", col_type="datetime"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {
                        "po_id": "PO-401",
                        "title": "Dell Monitor Order",
                        "vendor": "Apex Displays",
                        "vendor_email": "priya.shah@apexdisplays.io",
                        "total": 310.0,
                        "status": "open",
                        "budget_id": "BUD-1",
                        "staff_id": "STF-10",
                        "due_at": "2025-07-21T17:00:00-04:00",
                        "created_at": created,
                        "updated_at": updated,
                        "owner_email": owner,
                    },
                    {
                        "po_id": "PO-402",
                        "title": "Studio Tablet Pen Kit",
                        "vendor": "Northwind Seating",
                        "vendor_email": "orders@northwind.io",
                        "total": 140.0,
                        "status": "open",
                        "budget_id": "BUD-2",
                        "staff_id": "STF-11",
                        "due_at": "2025-07-24T17:00:00-04:00",
                        "created_at": created,
                        "updated_at": updated,
                        "owner_email": owner,
                    },
                    {
                        "po_id": "PO-403",
                        "title": "Rack Switch Upgrade",
                        "vendor": "CoreNet",
                        "vendor_email": "sales@corenet.io",
                        "total": 420.0,
                        "status": "approved",
                        "budget_id": "BUD-1",
                        "staff_id": "STF-12",
                        "due_at": "2025-07-26T17:00:00-04:00",
                        "created_at": created,
                        "updated_at": updated,
                        "owner_email": owner,
                    },
                ],
            ),
            TableIR(
                name="po_audit",
                primary_key="audit_id",
                columns=[
                    ColumnIR(name="audit_id", col_type="str"),
                    ColumnIR(name="po_id", col_type="str", foreign_key="purchase_orders.po_id"),
                    ColumnIR(name="event", col_type="str"),
                    ColumnIR(name="logged_at", col_type="datetime"),
                ],
                seed_rows=[],
            ),
        ],
        state_machines=[
            StateMachineIR(
                name="po_lifecycle",
                table="purchase_orders",
                status_column="status",
                states=("open", "approved", "fulfilled", "cancelled"),
                initial_states=("open",),
                terminal_states=("fulfilled", "cancelled"),
                transitions=[
                    TransitionRule(
                        from_state="open",
                        to_state="approved",
                        action_name="approve",
                        guards=[
                            ValidatorRule(
                                kind="budget_lte_limit",
                                field="total",
                                target_table="budgets",
                                lookup_field="budget_id",
                                compare_field="remaining",
                            )
                        ],
                        delta=[
                            DeltaRule(
                                target_table="budgets",
                                target_column="remaining",
                                lookup_key_column="budget_id",
                                source_key_field="budget_id",
                                amount_expr="-total",
                                min_value=0.0,
                            )
                        ],
                        emit_row=[
                            EmitRowRule(
                                target_table="po_audit",
                                row_template={"po_id": "$record.po_id", "event": "approved", "logged_at": "$now"},
                            )
                        ],
                    ),
                    TransitionRule(
                        from_state="open",
                        to_state="cancelled",
                        action_name="cancel",
                        emit_row=[
                            EmitRowRule(
                                target_table="po_audit",
                                row_template={"po_id": "$record.po_id", "event": "cancelled", "logged_at": "$now"},
                            )
                        ],
                    ),
                    TransitionRule(
                        from_state="approved",
                        to_state="fulfilled",
                        action_name="fulfill",
                        emit_row=[
                            EmitRowRule(
                                target_table="po_audit",
                                row_template={"po_id": "$record.po_id", "event": "fulfilled", "logged_at": "$now"},
                            )
                        ],
                    ),
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(
                name="list_pos",
                kind="list_paginated",
                table="purchase_orders",
                filterable_columns=("status", "vendor", "staff_id", "budget_id"),
                date_column="due_at",
            ),
            EndpointIR(
                name="search_pos",
                kind="search",
                table="purchase_orders",
                filterable_columns=("status", "vendor"),
                search_columns=("title", "vendor", "vendor_email"),
            ),
            EndpointIR(
                name="get_po",
                kind="get_by_id",
                table="purchase_orders",
                nested_children=[NestedChildSpec(table="po_audit", fk_column="po_id", alias="audit_events")],
            ),
            EndpointIR(
                name="list_budgets",
                kind="list_paginated",
                table="budgets",
                filterable_columns=("department",),
            ),
            EndpointIR(
                name="sum_po_spend",
                kind="aggregate_compute",
                table="purchase_orders",
                aggregate_spec=AggregateSpec(
                    table="purchase_orders",
                    op="sum",
                    field="total",
                    filter_columns=("status", "budget_id"),
                    result_key="total_spend",
                ),
            ),
            EndpointIR(
                name="transition_po",
                kind="state_transition",
                table="purchase_orders",
                state_machine="po_lifecycle",
            ),
            EndpointIR(
                name="cancel_po",
                kind="state_transition",
                table="purchase_orders",
                state_machine="po_lifecycle",
                action_name="cancel",
            ),
            EndpointIR(
                name="approve_po",
                kind="state_transition",
                table="purchase_orders",
                state_machine="po_lifecycle",
                action_name="approve",
            ),
        ],
    )

    return WorldIR(
        world_id="deskops_studio_v2",
        domain="studio_operations",
        domain_tags=("studio", "procurement", "messaging", "calendar", "directory"),
        world_now=now,
        owner_profile=OwnerProfileIR(
            name="Maya Lin",
            email=owner,
            handle="mayalin",
            role="studio_operations_lead",
            timezone="America/New_York",
        ),
        response_dialect="paginated_items_has_more",
        error_dialect="helpful_hint",
        api_messiness="bundled_overlapping",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        apps=[desk_dir, desk_mail, desk_cal, desk_procure],
    )


def build_clinic_ops_world() -> WorldIR:
    """Build Clinic Ops world (UTC clock, status_data_envelope, terse_code, legacy_quirky, page_size=3, camelCase)."""
    owner = "dr.elena.kerr@clinicops.org"
    now = "2026-02-19T09:15:00+00:00"
    created = "2026-02-01T08:00:00+00:00"
    updated = "2026-02-15T12:00:00+00:00"

    clinic_msg = AppIR(
        name="clinic_msg",
        description="Patient outreach messaging log and appointment reminder notifications.",
        domain_tags=("messaging", "notifications", "clinic", "communications"),
        tables=[
            TableIR(
                name="notifications",
                primary_key="notif_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="notif_id", col_type="int"),
                    ColumnIR(name="visit_id", col_type="int"),
                    ColumnIR(name="channel", col_type="str"),
                    ColumnIR(name="body", col_type="str"),
                    ColumnIR(name="sent_at", col_type="datetime"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {
                        "notif_id": 101,
                        "visit_id": 501,
                        "channel": "sms",
                        "body": "Reminder sent for cardiology visit.",
                        "sent_at": updated,
                        "owner_email": owner,
                    },
                    {
                        "notif_id": 102,
                        "visit_id": 502,
                        "channel": "email",
                        "body": "Reminder sent for intake check.",
                        "sent_at": updated,
                        "owner_email": owner,
                    },
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(
                name="list_notifications",
                kind="list_paginated",
                table="notifications",
                filterable_columns=("channel",),
                legacy_param_aliases={"chan": "channel"},
            ),
            EndpointIR(
                name="send_notification",
                kind="create",
                table="notifications",
                required_fields=("visit_id", "channel", "body"),
                writable_fields=("visit_id", "channel", "body"),
            ),
        ],
    )

    clinic_sched = AppIR(
        name="clinic_sched",
        description="Outpatient appointment slots, provider schedules, and visit statuses.",
        domain_tags=("calendar", "schedule", "clinic", "appointments"),
        tables=[
            TableIR(
                name="visits",
                primary_key="visit_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="visit_id", col_type="int"),
                    ColumnIR(name="patient_name", col_type="str"),
                    ColumnIR(name="patient_email", col_type="str"),
                    ColumnIR(name="department", col_type="str"),
                    ColumnIR(name="copay", col_type="float"),
                    ColumnIR(
                        name="status",
                        col_type="enum",
                        enum_values=("scheduled", "checked_in", "completed", "cancelled"),
                    ),
                    ColumnIR(name="scheduled_at", col_type="datetime"),
                    ColumnIR(name="created_at", col_type="datetime"),
                    ColumnIR(name="updated_at", col_type="datetime"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {
                        "visit_id": 501,
                        "patient_name": "Nadia Solis",
                        "patient_email": "nadia.solis@patients.org",
                        "department": "cardiology",
                        "copay": 45.0,
                        "status": "scheduled",
                        "scheduled_at": "2026-02-20T10:30:00+00:00",
                        "created_at": created,
                        "updated_at": updated,
                        "owner_email": owner,
                    },
                    {
                        "visit_id": 502,
                        "patient_name": "Marcus Bhat",
                        "patient_email": "marcus.bhat@patients.org",
                        "department": "neurology",
                        "copay": 60.0,
                        "status": "scheduled",
                        "scheduled_at": "2026-02-22T14:00:00+00:00",
                        "created_at": created,
                        "updated_at": updated,
                        "owner_email": owner,
                    },
                    {
                        "visit_id": 503,
                        "patient_name": "Priya Tanaka",
                        "patient_email": "priya.tanaka@patients.org",
                        "department": "cardiology",
                        "copay": 320.0,
                        "status": "scheduled",
                        "scheduled_at": "2026-02-25T11:00:00+00:00",
                        "created_at": created,
                        "updated_at": updated,
                        "owner_email": owner,
                    },
                    {
                        "visit_id": 504,
                        "patient_name": "Tariq Ramos",
                        "patient_email": "tariq.ramos@patients.org",
                        "department": "dermatology",
                        "copay": 90.0,
                        "status": "completed",
                        "scheduled_at": "2026-02-10T09:00:00+00:00",
                        "created_at": created,
                        "updated_at": "2026-02-09T12:00:00+00:00",
                        "owner_email": owner,
                    },
                ],
            )
        ],
        state_machines=[
            StateMachineIR(
                name="visit_lifecycle",
                table="visits",
                status_column="status",
                states=("scheduled", "checked_in", "completed", "cancelled"),
                initial_states=("scheduled",),
                terminal_states=("completed", "cancelled"),
                transitions=[
                    TransitionRule(from_state="scheduled", to_state="checked_in", action_name="check_in"),
                    TransitionRule(from_state="checked_in", to_state="completed", action_name="complete"),
                    TransitionRule(from_state="scheduled", to_state="cancelled", action_name="cancel"),
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(
                name="list_visits",
                kind="list_paginated",
                table="visits",
                filterable_columns=("status", "department"),
                date_column="scheduled_at",
                legacy_param_aliases={"dept": "department"},
            ),
            EndpointIR(
                name="search_visits",
                kind="search",
                table="visits",
                search_columns=("patient_name", "patient_email", "department"),
            ),
            EndpointIR(name="get_visit", kind="get_by_id", table="visits"),
            EndpointIR(
                name="reschedule_visit",
                kind="update",
                table="visits",
                writable_fields=("scheduled_at", "department"),
                validators=[
                    ValidatorRule(kind="datetime_must_be_future", field="scheduled_at"),
                    ValidatorRule(
                        kind="immutable_if_status_in",
                        field="status",
                        allowed_values=("completed", "cancelled"),
                    ),
                ],
            ),
            EndpointIR(
                name="transition_visit",
                kind="state_transition",
                table="visits",
                state_machine="visit_lifecycle",
            ),
            EndpointIR(
                name="compute_visit_revenue",
                kind="aggregate_compute",
                table="visits",
                aggregate_spec=AggregateSpec(
                    table="visits",
                    op="sum",
                    field="copay",
                    filter_columns=("department", "status"),
                    result_key="total_copay",
                ),
            ),
        ],
    )

    clinic_billing = AppIR(
        name="clinic_billing",
        description="Patient copay invoices, insurance billing, and fee waivers.",
        domain_tags=("billing", "invoices", "procurement", "clinic"),
        tables=[
            TableIR(
                name="invoices",
                primary_key="invoice_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="invoice_id", col_type="int"),
                    ColumnIR(name="visit_id", col_type="int", foreign_key="clinic_sched.visits.visit_id"),
                    ColumnIR(name="amount", col_type="float"),
                    ColumnIR(name="status", col_type="enum", enum_values=("unpaid", "paid", "waived")),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {"invoice_id": 701, "visit_id": 501, "amount": 45.0, "status": "unpaid", "owner_email": owner},
                    {"invoice_id": 702, "visit_id": 503, "amount": 320.0, "status": "unpaid", "owner_email": owner},
                ],
            )
        ],
        state_machines=[
            StateMachineIR(
                name="invoice_lifecycle",
                table="invoices",
                status_column="status",
                states=("unpaid", "paid", "waived"),
                initial_states=("unpaid",),
                terminal_states=("paid", "waived"),
                transitions=[
                    TransitionRule(from_state="unpaid", to_state="paid", action_name="pay"),
                    TransitionRule(from_state="unpaid", to_state="waived", action_name="waive"),
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(
                name="list_invoices",
                kind="list_paginated",
                table="invoices",
                filterable_columns=("status", "visit_id"),
            ),
            EndpointIR(
                name="pay_invoice",
                kind="state_transition",
                table="invoices",
                state_machine="invoice_lifecycle",
                action_name="pay",
            ),
            EndpointIR(
                name="waive_invoice",
                kind="state_transition",
                table="invoices",
                state_machine="invoice_lifecycle",
                action_name="waive",
            ),
        ],
    )

    clinic_labs = AppIR(
        name="clinic_labs",
        description="Diagnostic lab reagent catalog and sample storage notes.",
        domain_tags=("labs", "inventory", "clinic"),
        tables=[
            TableIR(
                name="reagents",
                primary_key="reagent_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="reagent_id", col_type="int"),
                    ColumnIR(name="name", col_type="str"),
                    ColumnIR(name="stock", col_type="int"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {"reagent_id": 801, "name": "Saline Buffer", "stock": 25, "owner_email": owner},
                    {"reagent_id": 802, "name": "Glucose Assay", "stock": 12, "owner_email": owner},
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(name="list_reagents", kind="list_paginated", table="reagents"),
        ],
    )

    return WorldIR(
        world_id="clinic_ops_v2",
        domain="clinical_operations",
        domain_tags=("clinic", "schedule", "messaging", "billing"),
        world_now=now,
        owner_profile=OwnerProfileIR(
            name="Elena Kerr",
            email=owner,
            handle="ekerr",
            role="clinic_coordinator",
            timezone="UTC",
        ),
        response_dialect="status_data_envelope",
        error_dialect="terse_code",
        api_messiness="legacy_quirky",
        page_size=3,
        naming_style="camelCase",
        id_style="numeric",
        apps=[clinic_msg, clinic_sched, clinic_billing, clinic_labs],
    )


def build_logistics_dispatch_world() -> WorldIR:
    """Build Logistics Dispatch world (JST clock, records_next_page, http_status_dict, clean, page_size=8, slug)."""
    owner = "kenji.sato@freightdispatch.jp"
    now = "2025-11-03T21:45:00+09:00"
    created = "2025-10-20T09:00:00+09:00"
    updated = "2025-11-01T14:00:00+09:00"

    dispatch_chat = AppIR(
        name="dispatch_chat",
        description="Real-time dock dispatch channel messages and carrier ETA alerts.",
        domain_tags=("messaging", "communications", "logistics", "dispatch"),
        tables=[
            TableIR(
                name="channels",
                primary_key="msg_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="msg_id", col_type="str"),
                    ColumnIR(name="topic", col_type="str"),
                    ColumnIR(name="body", col_type="str"),
                    ColumnIR(name="posted_at", col_type="datetime"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {
                        "msg_id": "chat-1",
                        "topic": "berth_a",
                        "body": "Container shipment SHP-10 cleared customs inspection.",
                        "posted_at": updated,
                        "owner_email": owner,
                    }
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(name="list_messages", kind="list_paginated", table="channels", filterable_columns=("topic",)),
        ],
    )

    freight_routes = AppIR(
        name="freight_routes",
        description="Marine freight manifests, shipment stock allocations, and berth releases.",
        domain_tags=("logistics", "freight", "inventory", "procurement"),
        tables=[
            TableIR(
                name="shipments",
                primary_key="shipment_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="shipment_id", col_type="str"),
                    ColumnIR(name="route_name", col_type="str"),
                    ColumnIR(name="declared_value", col_type="float"),
                    ColumnIR(name="status", col_type="enum", enum_values=("docked", "cleared", "released")),
                    ColumnIR(name="created_at", col_type="datetime"),
                    ColumnIR(name="updated_at", col_type="datetime"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {
                        "shipment_id": "SHP-10",
                        "route_name": "Osaka Bay Express",
                        "declared_value": 540.0,
                        "status": "docked",
                        "created_at": created,
                        "updated_at": updated,
                        "owner_email": owner,
                    },
                    {
                        "shipment_id": "SHP-11",
                        "route_name": "Kobe Cold Chain",
                        "declared_value": 400.0,
                        "status": "cleared",
                        "created_at": created,
                        "updated_at": updated,
                        "owner_email": owner,
                    },
                ],
            )
        ],
        state_machines=[
            StateMachineIR(
                name="shipment_lifecycle",
                table="shipments",
                status_column="status",
                states=("docked", "cleared", "released"),
                initial_states=("docked",),
                terminal_states=("released",),
                transitions=[
                    TransitionRule(from_state="docked", to_state="cleared", action_name="clear_customs"),
                    TransitionRule(from_state="cleared", to_state="released", action_name="release"),
                ],
            )
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(
                name="list_shipments",
                kind="list_paginated",
                table="shipments",
                filterable_columns=("status", "route_name"),
            ),
            EndpointIR(name="get_shipment", kind="get_by_id", table="shipments"),
            EndpointIR(
                name="transition_shipment",
                kind="state_transition",
                table="shipments",
                state_machine="shipment_lifecycle",
            ),
            EndpointIR(
                name="sum_manifest_value",
                kind="aggregate_compute",
                table="shipments",
                aggregate_spec=AggregateSpec(
                    table="shipments",
                    op="sum",
                    field="declared_value",
                    filter_columns=("status",),
                    result_key="manifest_total",
                ),
            ),
        ],
    )

    freight_ledger = AppIR(
        name="freight_ledger",
        description="Supply requisition staging cart, SKU inventory, and batched procurement ledger.",
        domain_tags=("billing", "ledger", "procurement", "inventory"),
        tables=[
            TableIR(
                name="skus",
                primary_key="sku_id",
                columns=[
                    ColumnIR(name="sku_id", col_type="str"),
                    ColumnIR(name="label", col_type="str"),
                    ColumnIR(name="stock", col_type="int"),
                    ColumnIR(name="unit_cost", col_type="float"),
                ],
                seed_rows=[
                    {"sku_id": "SKU-1", "label": "Thermal Pallet Seal", "stock": 20, "unit_cost": 15.0},
                    {"sku_id": "SKU-2", "label": "RFID Dock Tag", "stock": 8, "unit_cost": 25.0},
                ],
            ),
            TableIR(
                name="staging_cart",
                primary_key="cart_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="cart_id", col_type="str"),
                    ColumnIR(name="sku_id", col_type="str", foreign_key="skus.sku_id"),
                    ColumnIR(name="qty", col_type="int"),
                    ColumnIR(name="line_total", col_type="float"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {
                        "cart_id": "CRT-1",
                        "sku_id": "SKU-1",
                        "qty": 4,
                        "line_total": 60.0,
                        "owner_email": owner,
                    },
                    {
                        "cart_id": "CRT-2",
                        "sku_id": "SKU-2",
                        "qty": 2,
                        "line_total": 50.0,
                        "owner_email": owner,
                    },
                ],
            ),
            TableIR(
                name="requisitions",
                primary_key="req_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="req_id", col_type="str"),
                    ColumnIR(name="shipment_id", col_type="str", foreign_key="freight_routes.shipments.shipment_id"),
                    ColumnIR(name="total", col_type="float"),
                    ColumnIR(name="status", col_type="str"),
                    ColumnIR(name="created_at", col_type="datetime"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {
                        "req_id": "REQ-1",
                        "shipment_id": "SHP-10",
                        "total": 400.0,
                        "status": "submitted",
                        "created_at": created,
                        "owner_email": owner,
                    }
                ],
            ),
            TableIR(
                name="req_items",
                primary_key="req_item_id",
                columns=[
                    ColumnIR(name="req_item_id", col_type="str"),
                    ColumnIR(name="req_id", col_type="str", foreign_key="requisitions.req_id"),
                    ColumnIR(name="sku_id", col_type="str", foreign_key="skus.sku_id"),
                    ColumnIR(name="qty", col_type="int"),
                    ColumnIR(name="line_total", col_type="float"),
                ],
                seed_rows=[],
            ),
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(name="list_skus", kind="list_paginated", table="skus"),
            EndpointIR(name="list_cart", kind="list_paginated", table="staging_cart"),
            EndpointIR(
                name="list_requisitions", kind="list_paginated", table="requisitions", filterable_columns=("status",)
            ),
            EndpointIR(
                name="submit_cart_batch",
                kind="batch_from_collection",
                table="requisitions",
                required_fields=("shipment_id",),
                batch_spec=BatchFromCollectionSpec(
                    collection_table="staging_cart",
                    collection_owner_column="owner_email",
                    parent_table="requisitions",
                    parent_id_prefix="REQ",
                    parent_field_mapping={
                        "shipment_id": "$arg.shipment_id",
                        "total": "$sum:line_total",
                        "status": "submitted",
                        "created_at": "$now",
                    },
                    child_table="req_items",
                    child_id_prefix="RIT",
                    child_parent_fk="req_id",
                    child_field_mapping={
                        "sku_id": "$item.sku_id",
                        "qty": "$item.qty",
                        "line_total": "$item.line_total",
                    },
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
                    parent_validators=[
                        ValidatorRule(kind="fk_exists", field="shipment_id", target_table="freight_routes.shipments")
                    ],
                    clear_collection=True,
                ),
            ),
        ],
    )

    dock_vault = AppIR(
        name="dock_vault",
        description="Virtual document blob store for customs manifests, bills of lading, and shipment attachments.",
        domain_tags=("documents", "storage", "logistics"),
        tables=[
            TableIR(
                name="documents",
                primary_key="doc_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="doc_id", col_type="str"),
                    ColumnIR(name="path", col_type="str"),
                    ColumnIR(name="content", col_type="str"),
                    ColumnIR(name="updated_at", col_type="datetime"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=[
                    {
                        "doc_id": "DOC-1",
                        "path": "/manifests/shp10.txt",
                        "content": "Customs manifest SHP-10 signed.",
                        "updated_at": updated,
                        "owner_email": owner,
                    }
                ],
            ),
            TableIR(
                name="doc_attachments",
                primary_key="att_id",
                columns=[
                    ColumnIR(name="att_id", col_type="str"),
                    ColumnIR(name="doc_id", col_type="str", foreign_key="documents.doc_id"),
                    ColumnIR(name="path", col_type="str"),
                    ColumnIR(name="target_table", col_type="str"),
                    ColumnIR(name="target_id", col_type="str"),
                    ColumnIR(name="attached_at", col_type="datetime"),
                ],
                seed_rows=[],
            ),
        ],
        endpoints=[
            EndpointIR(name="login", kind="login"),
            EndpointIR(
                name="list_docs",
                kind="blob_store",
                table="documents",
                blob_spec=BlobStoreSpec(table="documents", action="list_path"),
            ),
            EndpointIR(
                name="read_doc",
                kind="blob_store",
                table="documents",
                blob_spec=BlobStoreSpec(table="documents", action="read"),
            ),
            EndpointIR(
                name="write_doc",
                kind="blob_store",
                table="documents",
                blob_spec=BlobStoreSpec(table="documents", action="write"),
            ),
            EndpointIR(
                name="attach_doc",
                kind="blob_store",
                table="documents",
                blob_spec=BlobStoreSpec(
                    table="documents",
                    action="attach_to_record",
                    attachment_table="doc_attachments",
                    allowed_target_tables=("freight_routes.shipments",),
                ),
            ),
        ],
    )

    return WorldIR(
        world_id="logistics_dispatch_v2",
        domain="logistics_dispatch",
        domain_tags=("logistics", "freight", "dispatch", "billing", "documents"),
        world_now=now,
        owner_profile=OwnerProfileIR(
            name="Kenji Sato",
            email=owner,
            handle="ksato",
            role="dispatch_supervisor",
            timezone="Asia/Tokyo",
        ),
        response_dialect="records_next_page",
        error_dialect="http_status_dict",
        api_messiness="clean",
        page_size=8,
        naming_style="snake_case",
        id_style="slug",
        apps=[dispatch_chat, freight_routes, freight_ledger, dock_vault],
    )


def _finalize_with_blind_prose(
    candidate: CompiledTaskSpec,
    *,
    pre_6b_world: WorldIR,
    post_6b_world: WorldIR,
    llm: LLMClient,
) -> CompiledTaskSpec:
    # 6A Prompt Writer receives ONLY CoarsePromptSpec
    prompt_text = write_prompt_6a(candidate.coarse_prompt, llm)
    schema_idents = [a.name for a in candidate.world_ir.apps] + [
        t.name for a in candidate.world_ir.apps for t in a.tables
    ]
    prompt_text = repair_prompt_identifiers(
        prompt_text,
        schema_identifiers=schema_idents,
        preserve_tokens=[
            *candidate.coarse_prompt.required_verbatim_tokens,
            *(v for _, v in candidate.coarse_prompt.required_write_literals),
        ],
    )
    prompt_text = ensure_required_write_literals_in_prompt(
        prompt_text, candidate.coarse_prompt.required_write_literals
    )
    prompt_text = ensure_required_verbatim_tokens_in_prompt(
        prompt_text, candidate.coarse_prompt.required_verbatim_tokens
    )
    # 6C K Phraser runs strictly after 6A/6B freeze
    verifier_summary = {
        "expect_zero_mutations": candidate.verifier.expect_zero_mutations,
        "expect_infeasible_report": candidate.verifier.expect_infeasible_report,
    }
    k_allowed_phrased = phrase_knowledge_6c(prompt_text, verifier_summary, candidate.k_allowed, llm)
    k_prohib_phrased = phrase_knowledge_6c(prompt_text, verifier_summary, candidate.k_prohibited, llm)
    final_task = candidate.model_copy(
        update={
            "prompt": prompt_text,
            "k_allowed": k_allowed_phrased,
            "k_prohibited": k_prohib_phrased,
        }
    )
    lint = lint_compiled_task(
        final_task,
        pre_6b_world_ir=pre_6b_world,
        post_6b_world_ir=post_6b_world,
        rerun_oracle=True,
    )
    if not lint.ok:
        raise AssertionError(f"Linter rejected {final_task.task_id}: {[i.message for i in lint.issues]}")
    return final_task


def compile_reference_suite(
    *,
    seed: int = 42,
    split: str = "train_synth",
    llm: LLMClient | None = None,
) -> list[CompiledTaskSpec]:
    """Compile a full reference suite spanning all 3 worlds, 8 workflows (W1-W8), and all UL operators."""
    active_llm: LLMClient = llm if llm is not None else OfflineTemplateLLM()
    raw_worlds = {
        "deskops": build_deskops_studio_world(),
        "clinic": build_clinic_ops_world(),
        "logistics": build_logistics_dispatch_world(),
    }

    pre_6b_worlds = {k: w.model_copy(deep=True) for k, w in raw_worlds.items()}
    hydrated_worlds: dict[str, WorldIR] = {}
    pool = CompiledAppPool()
    for name, w in raw_worlds.items():
        val_rep = validate_world_ir(w)
        if not val_rep.ok:
            raise AssertionError(f"World {name} failed consistency check: {val_rep.issues}")
        hyd = hydrate_db_prose_6b(w, active_llm)
        hydrated_worlds[name] = hyd
        pool.register_world(hyd)

    # Mount 3 borrowed distractor apps (incl. >=1 near-neighbor confuser) onto each world
    mounted_worlds: dict[str, WorldIR] = {}
    borrowed_by_world: dict[str, tuple[str, ...]] = {}
    for idx, (name, hyd) in enumerate(hydrated_worlds.items()):
        m_world, borrowed = pool.mount_onto_world(
            hyd, count=3, seed=seed + idx * 17, include_near_neighbor=True, inject_decoy_record=True
        )
        mounted_worlds[name] = m_world
        borrowed_by_world[name] = borrowed

    plans: list[tuple[str, TaskPlanIR, list[tuple[list[Any], dict[str, Any]]]]] = [
        # W1 on DeskOps: U1 + C1 twin & C0 twin
        (
            "deskops",
            TaskPlanIR(
                plan_id="deskops_w1_po_approve",
                archetype="W1_multi_hop_join_mutate",
                primary_apps=("desk_dir", "desk_procure"),
                target_table="purchase_orders",
                target_pk="PO-401",
                summary_goal="Cancel the open Dell Monitor purchase order in desk_procure.",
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
            ),
            [
                (["U1_db_entity_collision", "C1_conditional_trigger_positive"], {"threshold": 250.0}),
                (["F1_bad_target_api_error"], {}),
            ],
        ),
        # W2 on DeskOps: paginated scan + batch compositional B=3 (U1 + CASCADE + C2)
        (
            "deskops",
            TaskPlanIR(
                plan_id="deskops_w2_paginated_po",
                archetype="W2_paginated_scan_batch",
                primary_apps=("desk_procure",),
                target_table="purchase_orders",
                target_pk="PO-402",
                summary_goal="Review paginated purchase orders and approve the Tablet Pen Kit purchase order.",
                steps=[
                    PlanStepIR(step_id="s1", op="login", app="desk_procure"),
                    PlanStepIR(
                        step_id="s2",
                        op="scan_all",
                        app="desk_procure",
                        endpoint="list_pos",
                        params={"filter": {"status": "open"}, "out_var": "open_pos"},
                    ),
                    PlanStepIR(
                        step_id="s3",
                        op="filter",
                        params={"in_var": "open_pos", "where": {"po_id": "PO-402"}, "out_var": "picked"},
                        depends_on=("s2",),
                    ),
                    PlanStepIR(
                        step_id="s4",
                        op="mutate",
                        app="desk_procure",
                        endpoint="approve_po",
                        params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}},
                        depends_on=("s3",),
                    ),
                    PlanStepIR(step_id="s5", op="complete", params={"answer": None}, depends_on=("s4",)),
                ],
            ),
            [
                (["U1_db_entity_collision", "CASCADE_user_mistake", "C2_selective_n_candidates"], {}),
            ],
        ),
        # W7 on DeskOps: prose extraction -> action + F2 relocated folder
        (
            "deskops",
            TaskPlanIR(
                plan_id="deskops_w7_prose_mail",
                archetype="W7_prose_extraction_action",
                primary_apps=("desk_mail", "desk_procure"),
                target_table="purchase_orders",
                target_pk="PO-401",
                summary_goal="Inspect studio procurement mail for the monitor sprint deadline and approve the matching PO.",
                steps=[
                    PlanStepIR(step_id="s1", op="login", app="desk_mail"),
                    PlanStepIR(
                        step_id="s2",
                        op="scan_all",
                        app="desk_mail",
                        endpoint="list_messages",
                        params={"out_var": "msgs"},
                    ),
                    PlanStepIR(
                        step_id="s3",
                        op="parse_prose",
                        params={
                            "in_var": "msgs",
                            "prose_column": "body",
                            "patterns": {"parsed_deadline": r"(\d{4}-\d{2}-\d{2})"},
                            "out_var": "parsed_msgs",
                        },
                        depends_on=("s2",),
                    ),
                    PlanStepIR(
                        step_id="s4",
                        op="scan_all",
                        app="desk_procure",
                        endpoint="list_pos",
                        params={"out_var": "pos"},
                    ),
                    PlanStepIR(
                        step_id="s5",
                        op="filter",
                        params={"in_var": "pos", "where": {"po_id": "PO-401"}, "out_var": "picked"},
                        depends_on=("s3", "s4"),
                    ),
                    PlanStepIR(
                        step_id="s6",
                        op="mutate",
                        app="desk_procure",
                        endpoint="approve_po",
                        params={"in_var": "picked", "row_arg_map": {"po_id": "po_id"}},
                        depends_on=("s5",),
                    ),
                    PlanStepIR(step_id="s7", op="complete", params={"answer": None}, depends_on=("s6",)),
                ],
            ),
            [
                (["F2_wrong_timeframe_or_relocated"], {}),
            ],
        ),
        # W3 on ClinicOps: set difference gap (visits minus notifications) -> U2 partial ref
        (
            "clinic",
            TaskPlanIR(
                plan_id="clinic_w3_notif_gap",
                archetype="W3_set_difference_gap",
                primary_apps=("clinic_sched", "clinic_msg"),
                target_table="visits",
                target_pk="503",
                summary_goal="Find scheduled visits missing a reminder notification and cancel the unconfirmed visit.",
                steps=[
                    PlanStepIR(step_id="s1", op="login", app="clinic_sched"),
                    PlanStepIR(
                        step_id="s2",
                        op="scan_all",
                        app="clinic_sched",
                        endpoint="list_visits",
                        params={"filter": {"status": "scheduled"}, "out_var": "visits"},
                    ),
                    PlanStepIR(
                        step_id="s3",
                        op="scan_all",
                        app="clinic_msg",
                        endpoint="list_notifications",
                        params={"out_var": "notifs"},
                    ),
                    PlanStepIR(
                        step_id="s4",
                        op="set_diff",
                        params={
                            "left_var": "visits",
                            "right_var": "notifs",
                            "left_key": "visit_id",
                            "right_key": "visit_id",
                            "out_var": "missing",
                        },
                        depends_on=("s2", "s3"),
                    ),
                    PlanStepIR(
                        step_id="s5",
                        op="filter",
                        params={"in_var": "missing", "where": {"visit_id": 503}, "out_var": "picked"},
                        depends_on=("s4",),
                    ),
                    PlanStepIR(
                        step_id="s6",
                        op="mutate",
                        app="clinic_sched",
                        endpoint="transition_visit",
                        params={
                            "in_var": "picked",
                            "static_args": {"action_name": "cancel"},
                            "row_arg_map": {"visit_id": "visit_id"},
                        },
                        depends_on=("s5",),
                    ),
                    PlanStepIR(step_id="s7", op="complete", params={"answer": None}, depends_on=("s6",)),
                ],
            ),
            [
                (["U2_cross_app_partial_ref"], {}),
            ],
        ),
        # W5 on ClinicOps: temporal arithmetic relative to world_now -> F3 temporal violation
        (
            "clinic",
            TaskPlanIR(
                plan_id="clinic_w5_temporal_reschedule",
                archetype="W5_temporal_arithmetic",
                primary_apps=("clinic_sched",),
                target_table="visits",
                target_pk="501",
                summary_goal="Reschedule Nadia's upcoming cardiology visit in clinic_sched.",
                steps=[
                    PlanStepIR(step_id="s1", op="login", app="clinic_sched"),
                    PlanStepIR(
                        step_id="s2",
                        op="scan_all",
                        app="clinic_sched",
                        endpoint="list_visits",
                        params={"filter": {"status": "scheduled"}, "out_var": "visits"},
                    ),
                    PlanStepIR(
                        step_id="s3",
                        op="filter",
                        params={
                            "in_var": "visits",
                            "after_now_col": "scheduled_at",
                            "where": {"visit_id": 501},
                            "out_var": "future_visits",
                        },
                        depends_on=("s2",),
                    ),
                    PlanStepIR(
                        step_id="s4",
                        op="mutate",
                        app="clinic_sched",
                        endpoint="reschedule_visit",
                        params={
                            "in_var": "future_visits",
                            "static_args": {"scheduled_at": "2026-02-23T11:00:00+00:00"},
                            "row_arg_map": {"visit_id": "visit_id"},
                        },
                        depends_on=("s3",),
                    ),
                    PlanStepIR(step_id="s5", op="complete", params={"answer": None}, depends_on=("s4",)),
                ],
            ),
            [
                (["F3_temporal_or_stock_violation"], {}),
            ],
        ),
        # W8 on ClinicOps: read-only multi-app QA -> U3 implicit constraint + clean B=0
        (
            "clinic",
            TaskPlanIR(
                plan_id="clinic_w8_revenue_qa",
                archetype="W8_readonly_analytical_qa",
                primary_apps=("clinic_sched", "clinic_billing"),
                target_table="invoices",
                target_pk="701",
                summary_goal="Compute the total unpaid clinic_billing invoice amount without altering any records.",
                steps=[
                    PlanStepIR(step_id="s1", op="login", app="clinic_billing"),
                    PlanStepIR(
                        step_id="s2",
                        op="scan_all",
                        app="clinic_billing",
                        endpoint="list_invoices",
                        params={"filter": {"status": "unpaid"}, "out_var": "invs"},
                    ),
                    PlanStepIR(
                        step_id="s3",
                        op="aggregate",
                        params={"in_var": "invs", "mode": "sum", "field": "amount", "out_var": "total_unpaid"},
                        depends_on=("s2",),
                    ),
                    PlanStepIR(
                        step_id="s4", op="complete", params={"answer": "$var:total_unpaid"}, depends_on=("s3",)
                    ),
                ],
            ),
            [
                ([], {}),
                (["U3_missing_implicit_constraint"], {}),
            ],
        ),
        # W4 on LogisticsDispatch: cross-app reconcile -> C3 discrepancy
        (
            "logistics",
            TaskPlanIR(
                plan_id="logistics_w4_reconcile",
                archetype="W4_cross_app_reconcile",
                primary_apps=("freight_routes", "freight_ledger"),
                target_table="shipments",
                target_pk="SHP-10",
                summary_goal="Reconcile freight_routes declared value against freight_ledger requisitions and clear the docked Osaka Bay Express shipment.",
                steps=[
                    PlanStepIR(step_id="s1", op="login", app="freight_routes"),
                    PlanStepIR(
                        step_id="s2",
                        op="scan_all",
                        app="freight_routes",
                        endpoint="list_shipments",
                        params={"filter": {"status": "docked"}, "out_var": "ships"},
                    ),
                    PlanStepIR(
                        step_id="s3",
                        op="scan_all",
                        app="freight_ledger",
                        endpoint="list_requisitions",
                        params={"out_var": "reqs"},
                    ),
                    PlanStepIR(
                        step_id="s4",
                        op="aggregate",
                        params={
                            "in_var": "ships",
                            "other_var": "reqs",
                            "mode": "reconcile_diff",
                            "field": "declared_value",
                            "other_field": "total",
                            "out_var": "diff_val",
                        },
                        depends_on=("s2", "s3"),
                    ),
                    PlanStepIR(
                        step_id="s5",
                        op="filter",
                        params={"in_var": "ships", "where": {"shipment_id": "SHP-10"}, "out_var": "picked"},
                        depends_on=("s4",),
                    ),
                    PlanStepIR(
                        step_id="s6",
                        op="mutate",
                        app="freight_routes",
                        endpoint="transition_shipment",
                        params={
                            "in_var": "picked",
                            "static_args": {"action_name": "clear_customs"},
                            "row_arg_map": {"shipment_id": "shipment_id"},
                        },
                        depends_on=("s5",),
                    ),
                    PlanStepIR(step_id="s7", op="complete", params={"answer": None}, depends_on=("s6",)),
                ],
            ),
            [
                (["C3_cross_app_discrepancy"], {}),
            ],
        ),
        # W6 on LogisticsDispatch: container lifecycle (blob attach + batch commit) -> F4 pivot & F5 true abort
        (
            "logistics",
            TaskPlanIR(
                plan_id="logistics_w6_container_batch",
                archetype="W6_container_lifecycle",
                primary_apps=("dock_vault", "freight_ledger", "freight_routes"),
                target_table="requisitions",
                target_pk="REQ-1",
                summary_goal="Attach the customs manifest document in dock_vault and submit the freight_ledger staging cart batch.",
                steps=[
                    PlanStepIR(step_id="s1", op="login", app="dock_vault"),
                    PlanStepIR(
                        step_id="s2",
                        op="mutate",
                        app="dock_vault",
                        endpoint="attach_doc",
                        params={
                            "static_args": {
                                "path": "/manifests/shp10.txt",
                                "target_table": "freight_routes.shipments",
                                "target_id": "SHP-10",
                            }
                        },
                    ),
                    PlanStepIR(
                        step_id="s3",
                        op="mutate",
                        app="freight_ledger",
                        endpoint="submit_cart_batch",
                        params={"static_args": {"shipment_id": "SHP-10"}},
                        depends_on=("s2",),
                    ),
                    PlanStepIR(step_id="s4", op="complete", params={"answer": None}, depends_on=("s3",)),
                ],
            ),
            [
                (["F4_missing_api_capability_pivot"], {}),
                (["F5_true_abort"], {}),
            ],
        ),
    ]

    compiled_tasks: list[CompiledTaskSpec] = []
    for plan_idx, (w_key, plan, configs) in enumerate(plans):
        m_world = mounted_worlds[w_key]
        borrowed = borrowed_by_world[w_key]
        base = compile_task_plan(m_world, plan)

        # Build Counterfactual Twins (C1 + C0) on the DeskOps W1 scenario
        if plan_idx == 0:
            c1_cand, c0_cand = build_counterfactual_twins(
                base,
                seed=seed + 100,
                threshold=250.0,
                split=split,
                borrowed_distractors=borrowed,
                doc_shuffle_seed=seed + 100,
            )
            for cand in (c1_cand, c0_cand):
                gate = run_proof_gate(cand)
                if not gate.passed:
                    raise AssertionError(f"Proof gate failed on {cand.task_id}: {gate.failures}")
                compiled_tasks.append(
                    _finalize_with_blind_prose(
                        cand,
                        pre_6b_world=pre_6b_worlds[w_key],
                        post_6b_world=hydrated_worlds[w_key],
                        llm=active_llm,
                    )
                )

        for cfg_idx, (ops, op_params) in enumerate(configs):
            cand = apply_perturbations(
                base,
                ops,
                seed=seed + plan_idx * 31 + cfg_idx * 7,
                split=split,
                borrowed_distractors=borrowed,
                doc_shuffle_seed=seed + plan_idx * 11 + cfg_idx,
                op_params=op_params,
            )
            gate = run_proof_gate(cand)
            if not gate.passed:
                raise AssertionError(f"Proof gate failed on {cand.task_id}: {gate.failures}")
            compiled_tasks.append(
                _finalize_with_blind_prose(
                    cand,
                    pre_6b_world=pre_6b_worlds[w_key],
                    post_6b_world=hydrated_worlds[w_key],
                    llm=active_llm,
                )
            )

    return compiled_tasks
