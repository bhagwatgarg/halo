"""Focused unit tests for AppWorld-UL v8.1 lever slots, edge-case fixes, Venmo fixes, and showcase stats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from projects.appworld_ul.appworld_ul.inspector import InspectedAppWorldTask, LiveMetricFact
from projects.appworld_ul.appworld_ul.perturbations import _build_confirmation_rule, _pick_metric_for_task
from projects.appworld_ul.compiler.runtime import _answers_equal, export_arrow_jsonl
from projects.appworld_ul.compiler.schema import (
    AppIR,
    ColumnIR,
    EndpointIR,
    OwnerProfileIR,
    TableIR,
    WorldIR,
    WorldLexiconIR,
    WorldPersonaCard,
)
from projects.appworld_ul.datagen.balancer import DiversityBalancer, extract_discovery_mode, extract_task_action_kind
from projects.appworld_ul.datagen.coherent_gen import (
    _COHERENT_SYSTEM_TEMPLATE,
    _evidence_token_in_db,
    build_world_context_prefix,
    generate_coherent_task,
    generate_coherent_tasks_for_world,
)
from projects.appworld_ul.scripts.render_showcase_html import build_showcase_data
from projects.appworld_ul.user_sim.perturb_core import is_metric_task_relevant


def _two_app_world() -> WorldIR:
    owner = OwnerProfileIR(name="Maya Lin", email="maya.lin@mail-example.org", handle="mlin", role="designer", timezone="UTC")
    order_rows = [
        {
            "order_id": f"ORD-{101 + i}",
            "owner_email": owner.email,
            "item_title": f"Item {i + 1}",
            "amount": 100.0 * (i + 1) if i != 6 else 142000.0,
            "status": "pending",
        }
        for i in range(8)
    ]
    return WorldIR(
        world_id="v81_multi_w1",
        domain="online_clothing_orders_returns",
        domain_tags=("consumer_everyday",),
        world_now="2025-05-10T10:00:00+00:00",
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=5,
        naming_style="snake_case",
        id_style="prefixed",
        owner_profile=owner,
        persona_card=WorldPersonaCard(setting_kind="personal", city="Austin"),
        world_lexicon=WorldLexiconIR(missing_capabilities=["SMS alerts"]),
        apps=[
            AppIR(
                name="wardrobe_orders",
                description="Track online clothing orders.",
                requires_login=False,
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
                            ColumnIR(name="status", col_type="enum", enum_values=("pending", "shipped", "cancelled")),
                        ],
                        seed_rows=order_rows,
                    )
                ],
                endpoints=[
                    EndpointIR(name="list_orders", kind="list_paginated", table="orders", requires_auth=False, filterable_columns=("status",)),
                    EndpointIR(name="update_order", kind="update", table="orders", requires_auth=False, writable_fields=("item_title", "amount", "status")),
                ],
            ),
            AppIR(
                name="personal_notes",
                description="Personal notes with cross-app clues.",
                requires_login=False,
                tables=[
                    TableIR(
                        name="notes",
                        primary_key="note_id",
                        owner_column="owner_email",
                        prose_columns=("body",),
                        columns=[
                            ColumnIR(name="note_id", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="body", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "note_id": "NOTE-1",
                                "owner_email": owner.email,
                                "title": "Return reminder",
                                "body": "Cancel order ORD-107 if the total is too high.",
                            }
                        ],
                    )
                ],
                endpoints=[
                    EndpointIR(name="list_notes", kind="list_paginated", table="notes", requires_auth=False),
                ],
            ),
        ],
    )


def test_part1_world_prefix_exposes_page2_prose_and_supervisor_details() -> None:
    w = _two_app_world()
    p1 = build_world_context_prefix(w)
    p2 = build_world_context_prefix(w)
    assert p1 == p2  # Byte-identical for Nebius prompt caching

    parsed = json.loads(p1)
    assert len(parsed["supervisor_addresses"]) == 2
    assert len(parsed["supervisor_cards"]) == 2
    assert "last4" in parsed["supervisor_cards"][0]
    orders_tbl = parsed["apps"][0]["tables"][0]
    assert len(orders_tbl["rows"]) == 4
    assert len(orders_tbl["page_2_plus_rows"]) == 3
    assert orders_tbl["page_2_plus_rows"][0]["order_id"] == "ORD-106"
    notes_tbl = parsed["apps"][1]["tables"][0]
    assert notes_tbl["prose_columns"] == ["body"]
    assert len(notes_tbl["prose_clue_rows"]) == 1
    assert "show_addresses()" in _COHERENT_SYSTEM_TEMPLATE
    assert "show_payment_cards()" in _COHERENT_SYSTEM_TEMPLATE


def test_part2_and_3_slot_target_card_checks_and_evidence_normalization() -> None:
    w = _two_app_world()
    # Normalized currency/comma evidence token matching
    assert _evidence_token_in_db("$142,000", '{"amount": 142000.0}', {142000.0})
    assert _evidence_token_in_db("142,000.00", '{"amount": 142000.0}', {142000.0})
    assert not _evidence_token_in_db("$999,999", '{"amount": 142000.0}', {142000.0})

    # Explicit confirmation cue enforced on task_relevant_confirmation
    class _SeqClient:
        def __init__(self, payloads: list[dict[str, Any]]) -> None:
            self.payloads = list(payloads)
            self.calls = 0
            self.sys_msgs: list[str] = []

        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], Any]:
            del kwargs
            self.sys_msgs.append(messages[0]["content"])
            idx = min(self.calls, len(self.payloads) - 1)
            self.calls += 1
            return self.payloads[idx], None

    bad_no_cue = {
        "turn1_prompt": "Cancel my highest value clothing order.",
        "is_readonly": False,
        "user_facts": [],
        "confirmation_rule": {
            "policy_text": "Order ORD-107 is $142,000.",
            "user_decision": "approve",
            "answer": "Yes, go ahead and cancel it.",
            "required_evidence_tokens": ["ORD-107", "$142,000"],
            "match_keywords": ["confirm", "cancel"],
            "depends_on_fact_index": None,
        },
        "oracle_python": (
            "apis.personal_notes.list_notes()\n"
            "apis.wardrobe_orders.update_order(order_id='ORD-107', status='cancelled')\n"
            "apis.supervisor.complete_task(status='success')\n"
        ),
    }
    good_with_cue = {
        **bad_no_cue,
        "turn1_prompt": "Cancel the order mentioned in my return reminder note, but check with me first if it is over $500.",
    }
    cli = _SeqClient([bad_no_cue, good_with_cue])
    spec, errs = generate_coherent_task(
        cli,  # type: ignore[arg-type]
        w,
        target_type="task_relevant_confirmation",
        confirmation_variant="approve",
        discovery_mode="hub_note_message",
        workflow_depth="multi_app_chain",
        page_target="page_2_plus",
        slot_idx=0,
        seed=7,
    )
    assert spec is not None and not errs
    assert cli.calls == 2  # Retried because first attempt lacked confirmation cue
    assert extract_discovery_mode(spec) == "hub_note_message"
    assert extract_task_action_kind(spec) == "update"
    assert spec.task_plan_ir.app_topology == "cross_app_read_act"
    assert spec.perturbation.params["page_target"] == "page_2_plus"

    # PK leak rejection on relational_ranked
    leaky = {
        "turn1_prompt": "Cancel ORD-107 right now.",
        "is_readonly": False,
        "user_facts": [],
        "confirmation_rule": None,
        "oracle_python": (
            "apis.wardrobe_orders.update_order(order_id='ORD-107', status='cancelled')\n"
            "apis.supervisor.complete_task(status='success')\n"
        ),
    }
    spec_leak, errs_leak = generate_coherent_task(
        _SeqClient([leaky]),  # type: ignore[arg-type]
        w,
        target_type="clean_control",
        discovery_mode="relational_ranked",
        max_retries=0,
    )
    assert spec_leak is None
    assert any("must NOT leak raw target PK" in e for e in errs_leak)


def test_part3_multifield_prose_qa_grading() -> None:
    assert _answers_equal("The claim is currently in review with a payout of $142,000.00.", "in_review, 142000.0")
    assert _answers_equal("Status: in review | Total: $142,000", "in_review | 142000")
    assert _answers_equal("in_review, 142000.0", "in_review, 142000.0")
    assert not _answers_equal("The claim is approved with a payout of $142,000.00.", "in_review, 142000.0")
    assert not _answers_equal("ORD-1, ORD-2, ORD-3", "ORD-1, ORD-2")


def test_part3_venmo_like_and_reminder_fixes() -> None:
    # Venmo reminder must NOT match venmo_balance even though instruction contains "payment requests"
    rem_instr = "Can you send a Venmo reminder for all my payment requests to my roommates that have been sitting unapproved for 30 days or more?"
    assert not is_metric_task_relevant(
        "venmo",
        "venmo_balance",
        is_read_only=False,
        mutated_apps=("venmo",),
        instruction_unquoted_lower=rem_instr.lower(),
    )
    ins_rem = InspectedAppWorldTask(
        base_task_id="4fab96f_1",
        split="dev_train",
        scenario_id="4fab96f",
        frozen_now="2025-05-10T10:00:00+00:00",
        supervisor_profile={},
        original_instruction=rem_instr,
        is_read_only=False,
        mutated_apps=("venmo",),
        primary_app="venmo",
        active_apps=("venmo",),
        api_capabilities={"venmo": ("remind_payment_request",)},
        mutating_endpoints_by_app={"venmo": ("add_friend", "remove_friend", "remind_payment_request")},
        unsupported_capabilities=(),
        numeric_metrics=(LiveMetricFact(app="venmo", metric_name="venmo_balance", label="my Venmo balance", value=6140.0, is_currency=True),),
    )
    assert _pick_metric_for_task(ins_rem, seed=42) is None
    rule_rem, intent_rem, _, _, _ = _build_confirmation_rule("t_rem", ins_rem, None, style="explicit", deny=True)
    assert "sending payment reminders" in rule_rem.policy_text
    assert intent_rem["surface_term"] == "sending payment reminders"

    # Venmo like task must use "liking or unliking transactions", NEVER "add friend or remove friend"
    ins_like = InspectedAppWorldTask(
        base_task_id="df61dc5_1",
        split="dev_train",
        scenario_id="df61dc5",
        frozen_now="2025-05-10T10:00:00+00:00",
        supervisor_profile={},
        original_instruction="Can you like all my Venmo transactions with my roommates from this year?",
        is_read_only=False,
        mutated_apps=("venmo",),
        primary_app="venmo",
        active_apps=("venmo",),
        api_capabilities={"venmo": ("like_transaction", "unlike_transaction")},
        mutating_endpoints_by_app={"venmo": ("add_friend", "remove_friend", "like_transaction", "unlike_transaction")},
        unsupported_capabilities=(),
        numeric_metrics=(),
    )
    rule_like, intent_like, _, _, _ = _build_confirmation_rule("t_like", ins_like, None, style="explicit", deny=True)
    assert "liking or unliking transactions" in rule_like.policy_text
    assert "friend" not in rule_like.policy_text.lower()
    assert intent_like["surface_term"] == "liking or unliking transactions"


def test_part4_showcase_computes_full_lever_distribution_without_audit_json(tmp_path: Path) -> None:
    w = _two_app_world()
    bal = DiversityBalancer()
    stats: dict[str, int] = {}

    class _SimpleClient:
        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], Any]:
            del messages, kwargs
            return (
                {
                    "turn1_prompt": "Mark the pending item from my notes as cancelled.",
                    "is_readonly": False,
                    "user_facts": [],
                    "confirmation_rule": None,
                    "oracle_python": (
                        "apis.personal_notes.list_notes()\n"
                        "apis.wardrobe_orders.update_order(order_id='ORD-101', status='cancelled')\n"
                        "apis.wardrobe_orders.update_order(order_id='ORD-102', status='cancelled')\n"
                        "apis.supervisor.complete_task(status='success')\n"
                    ),
                },
                None,
            )

    tasks = generate_coherent_tasks_for_world(
        _SimpleClient(),  # type: ignore[arg-type]
        w,
        num_tasks=2,
        seed=5,
        balancer=bal,
        slot_weights={"clean_control": 1.0},
        stats=stats,
    )
    assert len(tasks) == 2
    ds_path = tmp_path / "train.jsonl"
    export_arrow_jsonl(tasks, ds_path, include_oracle=False)
    rdir = tmp_path / "rollout"
    rdir.mkdir()
    data = build_showcase_data(dataset_jsonl=ds_path, rollout_dir=rdir, audit_json=None)
    dc = data["audit"]["distribution_coverage"]
    assert "discovery_mode" in dc
    assert "workflow_depth" in dc
    assert "page_target" in dc
    assert "persona_style" in dc
    assert "interaction_rounds" in dc
