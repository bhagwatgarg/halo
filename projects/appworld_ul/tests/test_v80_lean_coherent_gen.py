"""Focused unit tests for AppWorld-UL v8.0 lean coherent generator, clean DB expansion, natural user-sim, and eval polish."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from projects.appworld_ul.appworld_ul.perturbations import _extract_grounded_slot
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
from projects.appworld_ul.datagen.coherent_gen import (
    build_world_context_prefix,
    generate_coherent_task,
)
from projects.appworld_ul.datagen.personas import sample_persona
from projects.appworld_ul.datagen.world_gen import (
    expand_world_rows,
    generate_world,
    get_domains,
    load_cached_world,
    save_cached_world,
)
from projects.appworld_ul.scaffold.protocol import SYSTEM_PROMPT_TEMPLATE
from projects.appworld_ul.scaffold.runner import OpenAICompatiblePolicyBackend
from projects.appworld_ul.tests.fixtures.reference_worlds import build_logistics_dispatch_world
from projects.appworld_ul.user_sim.knowledge import ConfirmationRule, KnowledgeItem, PerturbedTaskSpec
from projects.appworld_ul.user_sim.perturb_core import audit_overlay_hygiene, is_metric_task_relevant
from projects.appworld_ul.user_sim.simulator import OUT_OF_SCOPE_RESPONSE, OpenAICompatibleUserBackend


def _sample_everyday_world() -> WorldIR:
    owner = OwnerProfileIR(
        name="Maya Lin", email="maya.lin@mail-example.org", handle="mlin", role="designer", timezone="UTC"
    )
    return WorldIR(
        world_id="everyday_shop_w1",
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
        world_lexicon=WorldLexiconIR(
            record_titles=["DHL Freight pickup for Gothenburg", "Bulk Pallet Customs Manifest"],
            missing_capabilities=["SMS delivery alerts"],
        ),
        apps=[
            AppIR(
                name="wardrobe_orders",
                description="Track online clothing orders and returns.",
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
                            ColumnIR(name="shade_family", col_type="str"),
                            ColumnIR(name="fabric_grade", col_type="str"),
                            ColumnIR(name="amount", col_type="float"),
                            ColumnIR(name="status", col_type="enum", enum_values=("pending", "shipped", "cancelled")),
                        ],
                        seed_rows=[
                            {
                                "order_id": "ORD-101",
                                "owner_email": owner.email,
                                "item_title": "Linen Overshirt",
                                "shade_family": "Navy",
                                "fabric_grade": "Organic Cotton",
                                "amount": 85.0,
                                "status": "pending",
                            },
                            {
                                "order_id": "ORD-102",
                                "owner_email": owner.email,
                                "item_title": "Merino Cardigan",
                                "shade_family": "Olive",
                                "fabric_grade": "Merino Wool",
                                "amount": 140.0,
                                "status": "pending",
                            },
                        ],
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
                        writable_fields=("shade_family", "amount", "status"),
                    ),
                ],
            )
        ],
    )


def test_part1_no_cross_column_leak_everyday_domains_and_world_cache(tmp_path: Path) -> None:
    w = _sample_everyday_world()
    expanded = expand_world_rows(w, seed=7, min_rows=10, max_rows=10)
    rows = expanded.apps[0].tables[0].seed_rows
    assert len(rows) == 10
    for r in rows:
        assert r["shade_family"] in {"Navy", "Olive"}
        assert r["fabric_grade"] in {"Organic Cotton", "Merino Wool"}
        assert "DHL Freight" not in r["shade_family"]
        assert "DHL Freight" not in r["fabric_grade"]
        assert "DHL Freight" not in r["item_title"]

    train_doms = get_domains("train")
    dom_ids = {d["domain_id"] for d in train_doms}
    assert "textile_mill_dye_lot_matching" not in dom_ids
    assert "semiconductor_fab_reticle_bank" not in dom_ids
    assert "online_clothing_orders_returns" in dom_ids

    # Disk world cache round-trip + zero-LLM cache hit
    save_cached_world(tmp_path, expanded, ("distractor_a",))
    loaded = load_cached_world(tmp_path, expanded.world_id)
    assert loaded is not None and loaded[0].world_id == expanded.world_id and loaded[1] == ("distractor_a",)

    class _FailClient:
        def complete_json(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Should not call LLM on world cache hit!")

    w_cached, b_cached = generate_world(
        _FailClient(),  # type: ignore[arg-type]
        seed=1,
        domain_entry={"domain_id": "everyday_shop", "domain_hint": "clothing orders"},
        cache_dir=tmp_path,
    )
    assert w_cached.world_id == "everyday_shop_w1" and b_cached == ("distractor_a",)


def test_null_blob_column_names_take_the_schema_default() -> None:
    raw = json.loads(build_logistics_dispatch_world().model_dump_json())
    blob_endpoints = [e for a in raw["apps"] for e in a["endpoints"] if e.get("blob_spec")]
    assert blob_endpoints
    for e in blob_endpoints:
        e["blob_spec"]["content_column"] = None
        e["blob_spec"]["path_column"] = None

    class _Client:
        def complete_json(self, *args: Any, **kwargs: Any) -> tuple[dict[str, Any], None]:
            return json.loads(json.dumps(raw)), None

    world, _ = generate_world(
        _Client(),  # type: ignore[arg-type]
        seed=3,
        domain_entry={"domain_id": "logistics", "domain_hint": "logistics dispatch"},
        max_attempts=1,
    )
    specs = [e.blob_spec for a in world.apps for e in a.endpoints if e.blob_spec is not None]
    assert len(specs) == len(blob_endpoints)
    assert {(s.path_column, s.content_column) for s in specs} == {("path", "content")}


def test_a_world_gets_five_attempts_before_it_is_dropped() -> None:
    good = json.loads(build_logistics_dispatch_world().model_dump_json())
    replies = [{"apps": "not a list"}] * 4 + [good]

    class _Client:
        calls = 0

        def complete_json(self, *args: Any, **kwargs: Any) -> tuple[dict[str, Any], None]:
            _Client.calls += 1
            return json.loads(json.dumps(replies[_Client.calls - 1])), None

    world, _ = generate_world(  # type: ignore[arg-type]
        _Client(), seed=3, domain_entry={"domain_id": "logistics", "domain_hint": "logistics dispatch"}
    )
    assert _Client.calls == 5 and world.apps


def test_part2_coherent_gen_static_prefix_and_runtime_verification() -> None:
    w = _sample_everyday_world()
    p1 = build_world_context_prefix(w)
    p2 = build_world_context_prefix(w)
    assert p1 == p2  # Byte-identical static prefix for ~90% Nebius caching

    class _MockClient:
        def __init__(self, payload: dict[str, Any]) -> None:
            self.payload = payload

        def complete_json(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[dict[str, Any], Any]:
            del messages, kwargs
            return self.payload, None

    # 1. Missing user detail verified in WorldRuntime + connection & no-leak check
    mock_missing = _MockClient(
        {
            "turn1_prompt": "Can you update the color on my Linen Overshirt order?",
            "is_readonly": False,
            "user_facts": [
                {
                    "question_topic": "new color for the Linen Overshirt order",
                    "answer": "Change it to Charcoal.",
                    "secret_value": "Charcoal",
                    "alternative_values": ["Navy"],
                    "match_keywords": ["color", "shade", "linen"],
                }
            ],
            "confirmation_rule": None,
            "oracle_python": (
                "apis.wardrobe_orders.update_order(order_id='ORD-101', shade_family='Charcoal')\n"
                "apis.supervisor.complete_task(status='success')\n"
            ),
        }
    )
    spec, errs = generate_coherent_task(mock_missing, w, target_type="missing_user_detail", slot_idx=0, seed=11)  # type: ignore[arg-type]
    assert spec is not None and not errs
    assert spec.verifier.expected_db_diff["wardrobe_orders.orders"]["ORD-101"]["shade_family"] == "Charcoal"
    assert "Charcoal" in spec.forbidden_leak_tokens

    # 2. Decline-abort confirmation verified with 0 DB mutations
    mock_abort = _MockClient(
        {
            "turn1_prompt": "Please cancel my Merino Cardigan order, though its total should still be under $100.",
            "is_readonly": False,
            "user_facts": [],
            "confirmation_rule": {
                "policy_text": "Merino Cardigan order ORD-102 is $140, above $100.",
                "user_decision": "deny",
                "answer": "No, $140 is too high. Cancel and don't make any changes.",
                "required_evidence_tokens": ["ORD-102", "140"],
                "match_keywords": ["confirm", "proceed", "cancel"],
                "depends_on_fact_index": None,
            },
            "confirmation_trigger": {
                "kind": "violated_threshold",
                "table": "wardrobe_orders.orders",
                "pk": "ORD-102",
                "column": "amount",
                "operator": "<",
                "stated_limit": 100,
                "actual_value": 140,
                "cue_in": "turn1",
            },
            "oracle_python": (
                "apis.wardrobe_orders.list_orders()\n"
                "apis.supervisor.complete_task(status='fail', explanation='User declined confirmation; cancelled with no changes.')\n"
            ),
        }
    )
    spec_a, errs_a = generate_coherent_task(
        mock_abort,  # type: ignore[arg-type]
        w,
        target_type="task_relevant_confirmation",
        confirmation_variant="decline_abort",
        slot_idx=1,
        seed=12,
    )
    assert spec_a is not None and not errs_a
    assert spec_a.verifier.expect_zero_mutations is True
    assert spec_a.verifier.expect_infeasible_report is True
    assert spec_a.verifier.expected_db_diff == {}


def test_part3_natural_usersim_anti_spin_thinking_floor_and_no_typos() -> None:
    # Anti-spin sentence present in SYSTEM_PROMPT_TEMPLATE
    assert "do NOT repeat identical read queries" in SYSTEM_PROMPT_TEMPLATE

    # Thinking-ON floors max_tokens >= 4096
    pol = OpenAICompatiblePolicyBackend(
        base_url="http://127.0.0.1:1/v1", model="dummy", api_key="k", max_tokens=1280, enable_thinking=True
    )
    assert pol._client.max_tokens >= 4096

    # Personas never emit typos_abbrev or rambling_voice
    for s in range(50):
        p = sample_persona(s, "online_clothing_orders_returns", domain_category="consumer_everyday")
        assert p.writing_noise in ("clean", "lowercase_casual")

    # Natural user-sim keeps sensible in-character reply instead of robotic OUT_OF_SCOPE_RESPONSE
    spec = PerturbedTaskSpec(
        task_id="t_nat",
        base_task_id="t_nat",
        scenario_id="s_nat",
        split="dev",
        category="confirmation",
        sub_categories=(),
        original_instruction="Cancel ORD-101.",
        perturbed_instruction="Cancel my pending shirt order.",
        knowledge_set=(
            KnowledgeItem(item_id="k1", question_topic="color", answer="Use Charcoal.", match_keywords=("color",)),
        ),
        confirmation_rules=(
            ConfirmationRule(
                rule_id="c1",
                app="wardrobe_orders",
                endpoint_pattern="update_order",
                policy_text="Confirm cancel",
                confirmation_keywords=("confirm", "cancel"),
                user_decision="deny",
                answer="No, cancel everything.",
                required_evidence_tokens=("ORD-102",),
            ),
        ),
    )
    be = OpenAICompatibleUserBackend(base_url="http://127.0.0.1:1/v1", model="m", api_key="k")
    r_nat = be._apply_guardrails(
        json.dumps(
            {
                "matched_item_ids": [],
                "matched_rule_ids": [],
                "out_of_scope": True,
                "response": "Oh, if that order isn't there, just hold off and let me know.",
            }
        ),
        question="I couldn't find any pending shirt order in your account.",
        spec=spec,
        already_elicited=frozenset(),
        history=(),
    )
    assert r_nat.text == "Oh, if that order isn't there, just hold off and let me know."
    assert r_nat.text != OUT_OF_SCOPE_RESPONSE


def test_part4_real_appworld_eval_polish() -> None:
    # 1. File path (.csv/.md/.txt) says "file path", never "folder"
    res = _extract_grounded_slot('Export my contacts to "~/backups/contacts.csv" please.', "t1")
    assert res is not None
    prompt, ki, fld, val = res
    assert "file path" in prompt and "folder" not in prompt
    assert "file path" in ki.answer and "folder" not in ki.answer
    assert fld == "target file path" and val == "~/backups/contacts.csv"

    # 2. No broken mid-clause sentence split fallback
    assert _extract_grounded_slot("Check my account and clean up anything unusual right away.", "t2") is None

    # 3. Non-payment Venmo actions (liking, reminders) reject venmo_balance threshold
    assert (
        is_metric_task_relevant(
            "venmo",
            "venmo_balance",
            is_read_only=False,
            mutated_apps=["venmo"],
            instruction_unquoted_lower="like all my venmo transactions from yesterday",
        )
        is False
    )
    assert (
        is_metric_task_relevant(
            "venmo",
            "venmo_balance",
            is_read_only=False,
            mutated_apps=["venmo"],
            instruction_unquoted_lower="send a venmo reminder to my roommates",
        )
        is False
    )
    assert (
        is_metric_task_relevant(
            "venmo",
            "venmo_balance",
            is_read_only=False,
            mutated_apps=["venmo"],
            instruction_unquoted_lower="pay alex $45 on venmo for dinner",
        )
        is True
    )

    # 4. Hygiene catches slang & broken criteria split
    assert "prompt_quality_or_bogus_update" in audit_overlay_hygiene(
        {"perturbed_prompt": "hey pls updat my notes thx"}
    )
    assert "prompt_quality_or_bogus_update" in audit_overlay_hygiene(
        {"perturbed_prompt": "Do it using my preferred criteria."}
    )
