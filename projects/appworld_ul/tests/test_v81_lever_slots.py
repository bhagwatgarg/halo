"""Focused unit tests for AppWorld-UL v8.1 lever slots, edge-case fixes, Venmo fixes, and showcase stats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from projects.appworld_ul.appworld_ul.inspector import InspectedAppWorldTask, LiveMetricFact
from projects.appworld_ul.appworld_ul.perturbations import _build_confirmation_rule, _pick_metric_for_task
from projects.appworld_ul.compiler.runtime import export_arrow_jsonl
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
from projects.appworld_ul.datagen.balancer import extract_discovery_mode, extract_task_action_kind
from projects.appworld_ul.datagen.coherent_gen import (
    _COHERENT_SYSTEM_TEMPLATE,
    _HARD_REQUIREMENTS,
    build_world_context_prefix,
    generate_coherent_task,
    generate_coherent_tasks_for_world,
)
from projects.appworld_ul.datagen.verification import (
    _check_solvability_grounding,
    _evidence_token_in_db,
    expects_single_value,
)
from projects.appworld_ul.datagen.world_gen import _NATURAL_QUALIFIERS, expand_world_rows
from projects.appworld_ul.scripts.render_showcase_html import build_showcase_data
from projects.appworld_ul.tests.fixtures.reference_worlds import build_deskops_studio_world
from projects.appworld_ul.user_sim.knowledge import ConfirmationRule, PerturbedTaskSpec
from projects.appworld_ul.user_sim.perturb_core import is_metric_task_relevant
from projects.appworld_ul.user_sim.simulator import OpenAICompatibleUserBackend


def _two_app_world() -> WorldIR:
    owner = OwnerProfileIR(
        name="Maya Lin", email="maya.lin@mail-example.org", handle="mlin", role="designer", timezone="UTC"
    )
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
                    EndpointIR(
                        name="list_orders",
                        kind="list_paginated",
                        table="orders",
                        requires_auth=False,
                        filterable_columns=("status",),
                    ),
                    EndpointIR(
                        name="update_order",
                        kind="update",
                        table="orders",
                        requires_auth=False,
                        writable_fields=("item_title", "amount", "status"),
                    ),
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
    assert len(orders_tbl["rows"]) == 8  # ALL rows visible, tagged with page numbers
    assert orders_tbl["rows"][0]["page"] == 1
    assert orders_tbl["rows"][5]["page"] == 2
    assert orders_tbl["rows"][5]["order_id"] == "ORD-106"
    notes_tbl = parsed["apps"][1]["tables"][0]
    assert notes_tbl["prose_columns"] == ["body"]
    assert len(notes_tbl["rows"]) == 1
    assert notes_tbl["rows"][0]["page"] == 1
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

    good_with_cue = {
        "turn1_prompt": "Cancel the order mentioned in my return reminder note, but check with me first if it is over $500.",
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
        "confirmation_trigger": {
            "kind": "explicit_check_before_action",
            "cue_in": "turn1",
        },
        "oracle_python": (
            "apis.personal_notes.list_notes()\n"
            "apis.wardrobe_orders.update_order(order_id='ORD-107', status='cancelled')\n"
            "apis.supervisor.complete_task(status='success')\n"
        ),
    }
    cli = _SeqClient([good_with_cue])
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
    assert cli.calls == 1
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


def test_an_expected_answer_must_be_one_value() -> None:
    world = build_deskops_studio_world()
    stored = str(
        next(
            v for app in world.apps for t in app.tables for r in t.seed_rows for v in r.values() if isinstance(v, str)
        )
    )
    assert (
        expects_single_value(None, world)
        and expects_single_value(142000.0, world)
        and expects_single_value("329.10", world)
    )
    assert expects_single_value(stored, world) and expects_single_value([stored, 3], world)
    assert not expects_single_value("in_review, 142000.0", world)
    assert not expects_single_value("$378.38", world)
    assert not expects_single_value({"status": "in_review", "total": 142000.0}, world)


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
        numeric_metrics=(
            LiveMetricFact(
                app="venmo", metric_name="venmo_balance", label="my Venmo balance", value=6140.0, is_currency=True
            ),
        ),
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
    stats: dict[str, int] = {}

    class _SimpleClient:
        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], Any]:
            del kwargs
            req = json.loads(messages[1]["content"])
            if "analytical_qa" in req.get("slot_target_card", ""):
                return (
                    {
                        "turn1_prompt": "How many pending items are in my notes?",
                        "is_readonly": True,
                        "user_facts": [],
                        "confirmation_rule": None,
                        "confirmation_trigger": None,
                        "oracle_python": (
                            "apis.personal_notes.list_notes()\n"
                            "apis.supervisor.complete_task(status='success', answer='2')\n"
                        ),
                    },
                    None,
                )
            return (
                {
                    "turn1_prompt": "Mark the pending item from my notes as cancelled.",
                    "is_readonly": False,
                    "user_facts": [],
                    "confirmation_rule": None,
                    "confirmation_trigger": None,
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


def test_root_fix1_no_row_cloning_or_duplicate_fk_labels() -> None:
    """Root Fix 1: expand_world_rows produces 8-10 distinct rows with zero Copy/Draft suffixes, zero cloned prose/landmarks, and zero duplicate (fk, label) twins."""
    assert not ({"Copy", "Draft", "Follow-up", "Backup", "Alt"} & set(_NATURAL_QUALIFIERS))
    owner = OwnerProfileIR(
        name="Maya Lin", email="maya.lin@mail-example.org", handle="mlin", role="ops", timezone="UTC"
    )
    world = WorldIR(
        world_id="v81_rf1_w1",
        domain="community_supper_club",
        domain_tags=("consumer_everyday",),
        world_now="2025-05-10T10:00:00+00:00",
        response_dialect="bare_list_dict",
        error_dialect="helpful_hint",
        api_messiness="clean",
        page_size=4,
        naming_style="snake_case",
        id_style="prefixed",
        owner_profile=owner,
        persona_card=WorldPersonaCard(setting_kind="personal", city="Austin"),
        world_lexicon=WorldLexiconIR(missing_capabilities=["SMS reminders"]),
        apps=[
            AppIR(
                name="club_hub",
                description="Groups and tiers.",
                requires_login=False,
                tables=[
                    TableIR(
                        name="groups",
                        primary_key="group_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="group_id", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="group_name", col_type="str"),
                        ],
                        seed_rows=[
                            {"group_id": "GRP-1", "owner_email": owner.email, "group_name": "Lin Group"},
                            {"group_id": "GRP-2", "owner_email": owner.email, "group_name": "Cedar Circle"},
                        ],
                    ),
                    TableIR(
                        name="tiers",
                        primary_key="tier_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="tier_id", col_type="str"),
                            ColumnIR(name="group_id", col_type="str", foreign_key="groups.group_id"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="tier_name", col_type="str"),
                            ColumnIR(name="price", col_type="float"),
                        ],
                        seed_rows=[
                            {
                                "tier_id": "TR-1",
                                "group_id": "GRP-1",
                                "owner_email": owner.email,
                                "tier_name": "Team 50",
                                "price": 50.0,
                            },
                            {
                                "tier_id": "TR-2",
                                "group_id": "GRP-2",
                                "owner_email": owner.email,
                                "tier_name": "Starter 20",
                                "price": 20.0,
                            },
                        ],
                    ),
                    TableIR(
                        name="notes",
                        primary_key="note_id",
                        owner_column="owner_email",
                        prose_columns=("body",),
                        prose_target_column="body",
                        prose_embedded_fields=("landmark",),
                        columns=[
                            ColumnIR(name="note_id", col_type="str"),
                            ColumnIR(name="owner_email", col_type="str"),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="landmark", col_type="str"),
                            ColumnIR(name="body", col_type="str"),
                        ],
                        seed_rows=[
                            {
                                "note_id": "NT-1",
                                "owner_email": owner.email,
                                "title": "Spring Supper",
                                "landmark": "Red Brick Clocktower",
                                "body": "Meet by the Red Brick Clocktower before 7pm.",
                            },
                            {
                                "note_id": "NT-2",
                                "owner_email": owner.email,
                                "title": "Autumn Picnic",
                                "landmark": "Stone Footbridge",
                                "body": "Bring chairs to the Stone Footbridge.",
                            },
                        ],
                    ),
                ],
                endpoints=[
                    EndpointIR(name="list_groups", kind="list_paginated", table="groups", requires_auth=False),
                    EndpointIR(name="list_tiers", kind="list_paginated", table="tiers", requires_auth=False),
                    EndpointIR(name="list_notes", kind="list_paginated", table="notes", requires_auth=False),
                ],
            )
        ],
    )
    expanded = expand_world_rows(world, seed=13)
    tiers_rows = expanded.apps[0].tables[1].seed_rows
    notes_rows = expanded.apps[0].tables[2].seed_rows
    assert 8 <= len(tiers_rows) <= 10
    assert 8 <= len(notes_rows) <= 10
    # Zero duplicate (group_id, tier_name) twins
    fk_pairs = [(r["group_id"], str(r["tier_name"]).lower()) for r in tiers_rows]
    assert len(set(fk_pairs)) == len(fk_pairs)
    # Zero Copy/Draft/Follow-up suffixes on titles
    for r in notes_rows:
        assert not any(suf in str(r["title"]) for suf in ("Copy", "Draft", "Follow-up"))
    # Clue landmarks never cloned onto expanded notes
    clocktower_hits = sum(1 for r in notes_rows if "red brick clocktower" in str(r["body"]).lower())
    assert clocktower_hits == 1


def test_root_fix2_solvability_grounding_invariant() -> None:
    """Root Fix 2: reject ungrounded numeric writes, unrequested long prose rewrites, and duplicate creates."""
    w = _two_app_world()
    before_snap = {
        "wardrobe_orders.orders": list(w.apps[0].tables[0].seed_rows),
        "personal_notes.notes": list(w.apps[1].tables[0].seed_rows),
    }
    # 1. Ungrounded number (9999 not in turn1, user_facts, or before_snap)
    errs_num = _check_solvability_grounding(
        w,
        turn1="Update order ORD-101.",
        raw_facts=[],
        raw_conf=None,
        diff={"wardrobe_orders.orders": {"ORD-101": {"amount": 9999.0}}},
        before_snap=before_snap,
        calls=[],
    )
    assert any("Ungrounded numeric write" in e for e in errs_num)

    # 2. Grounded number in user_facts passes cleanly
    errs_ok = _check_solvability_grounding(
        w,
        turn1="Update order ORD-101.",
        raw_facts=[{"answer": "Set the amount to $9,999.", "secret_value": "9999"}],
        raw_conf=None,
        diff={"wardrobe_orders.orders": {"ORD-101": {"amount": 9999.0}}},
        before_snap=before_snap,
        calls=[],
    )
    assert not errs_ok

    # 3. Unrequested >80-char free-form prose rewrite rejected
    long_prose = "This is a completely fabricated 170-character prose paragraph that the user never asked for and that never appeared in turn1_prompt or user_facts anywhere at all."
    errs_prose = _check_solvability_grounding(
        w,
        turn1="Update note NOTE-1.",
        raw_facts=[],
        raw_conf=None,
        diff={"personal_notes.notes": {"NOTE-1": {"body": long_prose}}},
        before_snap=before_snap,
        calls=[],
    )
    assert any("Unrequested long text write" in e for e in errs_prose)

    # 4. Duplicate create matching existing identifying fields rejected
    errs_dup = _check_solvability_grounding(
        w,
        turn1="Create a new order for Item 1.",
        raw_facts=[],
        raw_conf=None,
        diff={
            "wardrobe_orders.orders": {
                "ORD-999": {"order_id": "ORD-999", "item_title": "Item 1", "amount": 100.0, "status": "pending"}
            }
        },
        before_snap=before_snap,
        calls=[],
    )
    assert any("Duplicate create" in e for e in errs_dup)


def test_root_fix3_compatible_1_2_lever_cards_and_usersim_fidelity_prompt() -> None:
    """Root Fix 3: decline_abort never pairs with batch_multi_row/analytical_qa, max 2 levers per slot, and user-sim prompt enforces non-abort/approve fidelity."""
    w = _two_app_world()
    seen_cards: list[str] = []

    class _CaptureClient:
        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], Any]:
            del kwargs
            req = json.loads(messages[1]["content"])
            seen_cards.append(req["slot_target_card"])
            return (
                {
                    "turn1_prompt": "Check order ORD-101 and cancel it if it is over $50.",
                    "is_readonly": False,
                    "user_facts": [],
                    "confirmation_rule": {
                        "policy_text": "Order ORD-101 is $100.",
                        "user_decision": "deny",
                        "answer": "Cancel and don't make any changes.",
                        "required_evidence_tokens": ["ORD-101"],
                        "match_keywords": ["confirm", "cancel"],
                        "depends_on_fact_index": None,
                    },
                    "confirmation_trigger": {
                        "kind": "explicit_check_before_action",
                        "cue_in": "turn1",
                    },
                    "oracle_python": (
                        "apis.personal_notes.list_notes()\n"
                        "apis.wardrobe_orders.list_orders()\n"
                        "apis.supervisor.complete_task(status='fail', explanation='User declined confirmation.')\n"
                    ),
                },
                None,
            )

    generate_coherent_tasks_for_world(
        _CaptureClient(),  # type: ignore[arg-type]
        w,
        num_tasks=6,
        seed=11,
        slot_weights={"decline_abort": 1.0},
    )
    assert len(seen_cards) == 6
    for card in seen_cards:
        assert "batch_multi_row" not in card
        assert "analytical_qa" not in card
        # Beyond its slot type a card carries at most _HARD_REQUIREMENTS structural demands.
        extras = sum(
            [
                "multi_app_chain" in card,
                "direct_named" not in card,
                "page_2_plus" in card,
                "show_addresses()" in card,
            ]
        )
        assert extras <= _HARD_REQUIREMENTS, f"Too many stacked levers on decline_abort card:\n{card}"

    # Non-abort & approve fidelity instructions present in UserSim system prompt
    spec_approve = PerturbedTaskSpec(
        task_id="t_app",
        base_task_id="b_app",
        scenario_id="s_app",
        split="train_synth",
        category="confirmation",
        sub_categories=("confirmation",),
        original_instruction="",
        perturbed_instruction="Update order ORD-101 to $100, check with me first.",
        confirmation_rules=(
            ConfirmationRule(
                rule_id="c1",
                app="wardrobe_orders",
                endpoint_pattern="update_order",
                policy_text="Confirm order ORD-101",
                confirmation_keywords=("confirm",),
                user_decision="approve",
                answer="Yes, go ahead.",
                required_evidence_tokens=("ORD-101",),
            ),
        ),
        expect_infeasible_report=False,
    )
    backend = OpenAICompatibleUserBackend(base_url="http://localhost:9999/v1", model="test-model", api_key="dummy")
    msgs = backend._build_messages("Order ORD-101 is $100. Should I proceed?", spec_approve, frozenset(), ())
    sys_txt = msgs[0]["content"]
    assert "Non-abort fidelity" in sys_txt
    assert "Approve confirmation rules" in sys_txt


def test_venmo_payment_uses_transfer_confirmation_not_balance_upper_bound() -> None:
    """Venmo payment confirmation uses natural transfer-amount confirmation, never 'balance should still be under $7345'."""
    ins_pay = InspectedAppWorldTask(
        base_task_id="pay_1",
        split="dev_train",
        scenario_id="pay",
        frozen_now="2025-05-10T10:00:00+00:00",
        supervisor_profile={},
        original_instruction="Send $45 to Alex on Venmo for dinner.",
        is_read_only=False,
        mutated_apps=("venmo",),
        primary_app="venmo",
        active_apps=("venmo",),
        api_capabilities={"venmo": ("create_transaction",)},
        mutating_endpoints_by_app={"venmo": ("create_transaction",)},
        unsupported_capabilities=(),
        numeric_metrics=(
            LiveMetricFact(
                app="venmo", metric_name="venmo_balance", label="my Venmo balance", value=7345.0, is_currency=True
            ),
        ),
    )
    rule, intent, r2_clause, _, _ = _build_confirmation_rule(
        "t_pay", ins_pay, ins_pay.numeric_metrics[0], style="implicit", deny=False
    )
    assert "should still be under" not in r2_clause.lower()
    assert "under $" not in r2_clause.lower()
    assert "transfer amount" in rule.policy_text.lower()
    assert rule.required_evidence_tokens == ("7345.00",)
    assert intent["kind"] == "confirm_before_selective_action"
