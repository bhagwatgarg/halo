"""Unit tests for offline dataset diversity, concentration, n-gram, duplicate, and CLI evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from projects.appworld_ul.compiler.distribution import TRAIN_SYNTHETIC_DOMAINS
from projects.appworld_ul.compiler.fake_data import (
    append_qualifier_tag,
    fake_capability_prefix,
    fake_email,
    fake_org_identity,
    fake_person_name,
    fake_qualifier_pair,
    fake_record_title,
)
from projects.appworld_ul.compiler.row_expander import expand_world_rows
from projects.appworld_ul.compiler.runtime import export_arrow_jsonl
from projects.appworld_ul.compiler.schema import (
    ALL_API_MESSINESS,
    ALL_ERROR_DIALECTS,
    ALL_RESPONSE_DIALECTS,
    ALL_WORKFLOW_ARCHETYPES,
    AppIR,
    CoarsePromptSpec,
    ColumnIR,
    CompiledTaskSpec,
    EndpointIR,
    KnowledgePairSpec,
    OwnerProfileIR,
    PerturbationOp,
    PerturbationSpec,
    PlanStepIR,
    TableIR,
    TaskCategory,
    TaskPlanIR,
    VerifierSpec,
    WorldIR,
    WorldLexiconIR,
)
from projects.appworld_ul.scripts.eval_dataset_diversity import (
    evaluate_dataset_diversity,
    format_markdown_report,
    load_dataset_records,
    main,
)
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite

_DIVERSE_PROMPT_TEMPLATES: tuple[str, ...] = (
    "Could you check {app} for {title} and advance its lifecycle state once verified?",
    "Hey {first}, audit the {domain_word} queue inside {app} and update {title} right away.",
    "Following up from morning standup: locate {title} under {app} and record the revised metric.",
    "Before end of shift, reconcile {title} in {app} against our {domain_word} targets.",
    "Quick request on {app}: inspect {title} and apply the scheduled {domain_word} adjustment.",
    "Please review active entries in {app}, specifically {title}, and finalize the pending change.",
    "We need {title} in {app} updated for the upcoming {domain_word} cycle.",
    "Take a look at {app} when free and process the {domain_word} entry titled {title}.",
    "Can you verify {title} inside {app} and post the {domain_word} status transition?",
    "From the {domain_word} backlog in {app}, pull up {title} and complete the update.",
    "Double-check {app} records for {title} so the {domain_word} ledger stays accurate.",
    "Hi {first}, please handle {title} in {app} as part of today's {domain_word} review.",
)


def _build_synthetic_world(
    idx: int,
    *,
    domain: str,
    owner_name: str,
    email_domain: str,
    app_name: str,
    table_name: str,
    person_names: list[str],
    titles: list[str],
    lexicon: WorldLexiconIR | None = None,
    expand_seed: int | None = None,
) -> WorldIR:
    owner_email = fake_email(owner_name, email_domain)
    seed_rows = [
        {
            "rec_id": r_i + 1,
            "member_name": person_names[r_i % len(person_names)],
            "contact_email": fake_email(person_names[r_i % len(person_names)], email_domain, suffix=str(r_i + 1)),
            "title": titles[r_i % len(titles)],
            "amount": 25.0 + r_i * 10.0,
            "status": "open" if r_i < 2 else "closed",
            "owner_email": owner_email,
        }
        for r_i in range(max(3, len(titles)))
    ]
    world = WorldIR(
        world_id=f"synth_world_{idx:03d}",
        domain=domain,
        domain_tags=("ops",),
        world_now="2026-04-10T09:00:00+00:00",
        owner_profile=OwnerProfileIR(
            name=owner_name,
            email=owner_email,
            handle=f"user{idx:03d}",
            role="Coordinator",
            timezone="America/Chicago",
        ),
        response_dialect=ALL_RESPONSE_DIALECTS[idx % len(ALL_RESPONSE_DIALECTS)],
        error_dialect=ALL_ERROR_DIALECTS[idx % len(ALL_ERROR_DIALECTS)],
        api_messiness=ALL_API_MESSINESS[idx % len(ALL_API_MESSINESS)],
        page_size=5,
        naming_style="snake_case" if idx % 2 == 0 else "camelCase",
        id_style=("prefixed", "numeric", "slug")[idx % 3],
        apps=[
            AppIR(
                name=app_name,
                description=f"Operations service for {domain}.",
                tables=[
                    TableIR(
                        name=table_name,
                        primary_key="rec_id",
                        owner_column="owner_email",
                        columns=[
                            ColumnIR(name="rec_id", col_type="int"),
                            ColumnIR(name="member_name", col_type="str"),
                            ColumnIR(name="contact_email", col_type="str"),
                            ColumnIR(name="title", col_type="str"),
                            ColumnIR(name="amount", col_type="float"),
                            ColumnIR(name="status", col_type="enum", enum_values=("open", "closed")),
                            ColumnIR(name="owner_email", col_type="str"),
                        ],
                        seed_rows=seed_rows,
                    )
                ],
                endpoints=[
                    EndpointIR(name="login", kind="login", requires_auth=False, required_fields=("email", "password")),
                    EndpointIR(name="list_records", kind="list_paginated", table=table_name),
                    EndpointIR(name="get_record", kind="get_by_id", table=table_name, required_fields=("rec_id",)),
                    EndpointIR(
                        name="update_record",
                        kind="update",
                        table=table_name,
                        required_fields=("rec_id",),
                        writable_fields=("title", "amount"),
                    ),
                ],
            )
        ],
        world_lexicon=lexicon or WorldLexiconIR(),
    )
    if expand_seed is not None:
        world = expand_world_rows(world, target_rows_range=(12, 18), seed=expand_seed, validate=False)
    return world


def _build_synthetic_task(
    world: WorldIR,
    *,
    task_id: str,
    scenario_id: str,
    prompt: str,
    archetype_idx: int = 0,
    category: TaskCategory = "normal",
    ops: tuple[PerturbationOp, ...] = (),
    twin_of: str | None = None,
    voice_style: str = "direct_concise",
    k_allowed: list[KnowledgePairSpec] | None = None,
    req_tokens: tuple[str, ...] = (),
    leak_tokens: tuple[str, ...] = (),
) -> CompiledTaskSpec:
    app_n = world.apps[0].name
    tbl_n = world.apps[0].tables[0].name
    arch = ALL_WORKFLOW_ARCHETYPES[archetype_idx % len(ALL_WORKFLOW_ARCHETYPES)]
    return CompiledTaskSpec(
        task_id=task_id,
        world_id=world.world_id,
        scenario_id=scenario_id,
        split="train_synth",
        archetype=arch,
        category=category,
        world_ir=world,
        task_plan_ir=TaskPlanIR(
            plan_id=f"plan_{scenario_id}",
            archetype=arch,
            primary_apps=(app_n,),
            target_table=tbl_n,
            target_pk="1",
            steps=[
                PlanStepIR(step_id="s1", op="login", app=app_n),
                PlanStepIR(step_id="s2", op="complete", params={"answer": None}, depends_on=("s1",)),
            ],
        ),
        perturbation=PerturbationSpec(
            perturbation_id=f"pert_{task_id}",
            ops=ops,
            category=category,
            seed=archetype_idx,
            twin_of=twin_of,
        ),
        prompt=prompt,
        coarse_prompt=CoarsePromptSpec(
            task_id=task_id,
            world_id=world.world_id,
            archetype=arch,
            owner_name=world.owner_profile.name,
            goal_action=prompt,
            required_verbatim_tokens=req_tokens,
            style_persona=voice_style,
        ),
        k_allowed=k_allowed or [],
        verifier=VerifierSpec(),
        forbidden_leak_tokens=leak_tokens,
    )


def test_mode_collapsed_static_pool_vs_diverse_faker_lexicon_batch() -> None:
    # 1. Mode-collapsed / static-pool batch across 12 unique worlds
    collapsed_tasks: list[CompiledTaskSpec] = []
    collapsed_owners = ("Elena Vance", "Marcus Chen")
    static_qualifiers = ("North Bay", "South Bay", "Primary", "Regional")

    for i in range(12):
        owner = collapsed_owners[i % 2]
        q_a = static_qualifiers[i % 2]
        q_b = static_qualifiers[2 + (i % 2)]
        world = _build_synthetic_world(
            i,
            domain="enterprise_procurement",
            owner_name=owner,
            email_domain="acmeops.org",
            app_name="ops_hub",
            table_name="records",
            person_names=["Elena Vance", "Marcus Chen", "Elena Vance"],
            titles=[
                append_qualifier_tag("Quarterly Audit", q_a),
                append_qualifier_tag("Quarterly Audit", q_b),
                "Vendor Invoice (North Bay)",
            ],
        )
        tid = f"collapsed_task_{i:02d}"
        collapsed_tasks.append(
            _build_synthetic_task(
                world,
                task_id=tid,
                scenario_id=f"collapsed_sc_{i:02d}",
                prompt=f"Please process the urgent quarterly audit record in ops_hub right now for batch {i}.",
                archetype_idx=0,
                category="infeasible",
                ops=("F4_missing_api_capability_pivot",),
                req_tokens=("bulk_auto_records",),
                k_allowed=[
                    KnowledgePairSpec(
                        item_id=f"{tid}__f4",
                        kind="allowed",
                        question="bulk_auto_records is missing. Pivot?",
                        answer="Yes, pivot to update_record.",
                        match_keywords=("missing", "capability", "pivot", "bulk_auto_records"),
                    )
                ],
            )
        )

    collapsed_rep = evaluate_dataset_diversity(collapsed_tasks, min_worlds_for_flags=10)
    assert collapsed_rep["summary"]["unique_worlds"] == 12
    assert collapsed_rep["health"]["small_sample"] is False
    assert collapsed_rep["health"]["healthy"] is False

    codes = set(collapsed_rep["health"]["flag_codes"])
    assert "FIRST_NAME_CONCENTRATION" in codes
    assert "FULL_NAME_CONCENTRATION" in codes
    assert "QUALIFIER_CONCENTRATION" in codes
    assert "LOW_FIRST_NAME_ENTROPY" in codes
    assert "LOW_FULL_NAME_ENTROPY" in codes
    assert "LOW_QUALIFIER_ENTROPY" in codes
    assert "LOW_PROMPT_DISTINCT_2" in codes

    ec_col = collapsed_rep["entity_concentration"]
    assert ec_col["f4_missing_capabilities"]["unique_count"] == 1
    assert ec_col["f4_missing_capabilities"]["total_count"] == 12
    assert ec_col["f4_missing_capabilities"]["normalized_entropy"] == 0.0
    assert collapsed_rep["structural_distributions"]["app_name_reuse"]["reuse_rate"] > 0.8

    avoid = collapsed_rep["suggested_avoid_tokens"]
    assert {"Elena", "Marcus"}.issubset(set(avoid["first_names"]))
    assert {"Elena Vance", "Marcus Chen"}.issubset(set(avoid["full_names"]))
    assert "North Bay" in avoid["qualifier_tags"]
    assert len(avoid["content_bigrams"]) >= 1

    # 2. Diverse Faker + world_lexicon batch across 12 unique worlds passes cleanly
    diverse_tasks: list[CompiledTaskSpec] = []
    used_people: set[str] = set()
    used_qualifiers: set[str] = set()
    used_titles: set[str] = set()

    for i in range(12):
        dom_entry = TRAIN_SYNTHETIC_DOMAINS[i]
        dom_hint = str(dom_entry["domain_hint"])
        dom_words = [w for w in dom_hint.split("_") if len(w) >= 4] or ["operations"]

        owner = fake_person_name(100 + i * 37, existing=used_people)
        used_people.add(owner.lower())
        row_people: list[str] = []
        for p_idx in range(3):
            p_name = fake_person_name(500 + i * 97 + p_idx * 13, existing=used_people)
            used_people.add(p_name.lower())
            row_people.append(p_name)

        _org_disp, org_slug, email_dom = fake_org_identity(900 + i * 53)
        email_dom = f"{org_slug}{i}.org"

        lex_titles: list[str] = []
        for t_idx in range(6):
            t_cand = fake_record_title(1200 + i * 71 + t_idx * 19, domain_terms=dom_words, existing=used_titles)
            used_titles.add(t_cand.lower())
            lex_titles.append(t_cand)

        lex_mods: list[str] = []
        lex_pairs: list[tuple[str, str]] = []
        for q_idx in range(4):
            qa, qb = fake_qualifier_pair(2000 + i * 83 + q_idx * 29, avoid_text=" ".join(used_qualifiers))
            used_qualifiers.update((qa.lower(), qb.lower()))
            lex_mods.extend((qa, qb))
            lex_pairs.append((qa, qb))

        cap_name = f"{fake_capability_prefix(3000 + i * 41, domain_terms=dom_words)}_{dom_words[0]}_{i}"
        lexicon = WorldLexiconIR(
            record_titles=lex_titles,
            row_modifiers=lex_mods,
            qualifier_pairs=lex_pairs,
            missing_capabilities=[cap_name],
        )
        app_n = f"{dom_words[0]}_desk_{i}"
        tbl_n = f"{dom_words[-1]}_items_{i}"
        world = _build_synthetic_world(
            i,
            domain=dom_hint,
            owner_name=owner,
            email_domain=email_dom,
            app_name=app_n,
            table_name=tbl_n,
            person_names=row_people,
            titles=lex_titles[:3],
            lexicon=lexicon,
            expand_seed=4000 + i * 61,
        )
        tpl = _DIVERSE_PROMPT_TEMPLATES[i % len(_DIVERSE_PROMPT_TEMPLATES)]
        prompt_text = tpl.format(
            app=app_n,
            title=lex_titles[0],
            first=owner.split()[0],
            domain_word=dom_words[0],
        )
        tid = f"diverse_task_{i:02d}"
        diverse_tasks.append(
            _build_synthetic_task(
                world,
                task_id=tid,
                scenario_id=f"diverse_sc_{i:02d}",
                prompt=prompt_text,
                archetype_idx=i,
                category="infeasible" if i % 3 == 0 else "normal",
                ops=("F4_missing_api_capability_pivot",) if i % 3 == 0 else (),
                voice_style=("terse_slack", "direct_concise", "friendly_followup", "ops_ticket")[i % 4],
                req_tokens=(cap_name,) if i % 3 == 0 else (),
                k_allowed=(
                    [
                        KnowledgePairSpec(
                            item_id=f"{tid}__f4",
                            kind="allowed",
                            question=f"{cap_name} is missing. Pivot?",
                            answer="Yes, pivot.",
                            match_keywords=("missing", "capability", "pivot", cap_name.lower()),
                        )
                    ]
                    if i % 3 == 0
                    else []
                ),
            )
        )

    div_rep = evaluate_dataset_diversity(diverse_tasks, min_worlds_for_flags=10)
    assert div_rep["summary"]["unique_worlds"] == 12
    assert div_rep["health"]["small_sample"] is False
    assert div_rep["health"]["healthy"] is True, f"Unexpected flags on diverse batch: {div_rep['health']['flags']}"
    assert div_rep["health"]["flags"] == []
    assert div_rep["entity_concentration"]["first_names"]["normalized_entropy"] >= 0.90
    assert div_rep["entity_concentration"]["full_names"]["normalized_entropy"] >= 0.95
    assert div_rep["entity_concentration"]["qualifier_tags"]["normalized_entropy"] >= 0.90
    assert div_rep["structural_distributions"]["table_row_counts"]["share_in_target_band_10_25"] == 1.0
    assert div_rep["suggested_avoid_tokens"] == {
        "first_names": [],
        "last_names": [],
        "full_names": [],
        "qualifier_tags": [],
        "content_bigrams": [],
    }

    # 3. Verify 50-world tighter 2% name-share cap activates at >= 50 unique worlds
    large_tasks: list[CompiledTaskSpec] = []
    seen_50: set[str] = {"elena vance"}
    for i in range(50):
        # "Elena Vance" appears in 2 of 50 owner-only worlds -> 2/50 = 4.0% (> 2%, <= 5%)
        owner_50 = "Elena Vance" if i in (0, 1) else fake_person_name(7000 + i * 47, existing=seen_50)
        seen_50.add(owner_50.lower())
        p1 = fake_person_name(9500 + i * 31, existing=seen_50)
        seen_50.add(p1.lower())
        # Keep Elena Vance in 3 worlds so share across 100 total names is 3/99 = 3.03% (> 2%, <= 5%)
        row_p = "Elena Vance" if i == 2 else p1
        w50 = _build_synthetic_world(
            i,
            domain=f"domain_{i}",
            owner_name=owner_50,
            email_domain=f"org{i}.io",
            app_name=f"svc_{i}",
            table_name=f"tbl_{i}",
            person_names=[row_p, row_p, row_p],
            titles=[f"Alpha Title {i}", f"Beta Title {i}", f"Gamma Title {i}"],
        )
        large_tasks.append(
            _build_synthetic_task(
                w50,
                task_id=f"large_t_{i:02d}",
                scenario_id=f"large_sc_{i:02d}",
                prompt=f"{_DIVERSE_PROMPT_TEMPLATES[i % len(_DIVERSE_PROMPT_TEMPLATES)].format(app=f'svc_{i}', title=f'Alpha {i}', first=owner_50.split()[0], domain_word=f'sector{i}')}",
                archetype_idx=i,
            )
        )
    large_rep = evaluate_dataset_diversity(large_tasks, min_worlds_for_flags=10)
    assert large_rep["health"]["name_share_threshold"] == 0.02
    assert 0.02 < large_rep["entity_concentration"]["full_names"]["max_share"] <= 0.05
    assert "FULL_NAME_CONCENTRATION" in large_rep["health"]["flag_codes"]


def test_stacked_parenthetical_detection_below_min_worlds_for_flags() -> None:
    w0 = _build_synthetic_world(
        0,
        domain="clinic_scheduling",
        owner_name="Elena Vance",
        email_domain="clinic.org",
        app_name="appointments",
        table_name="visits",
        person_names=["Elena Vance"],
        titles=[" Morning Visit (Wing A) ", "Followup Check"],
    )
    w1 = _build_synthetic_world(
        1,
        domain="clinic_scheduling",
        owner_name="Elena Vance",
        email_domain="clinic.org",
        app_name="appointments",
        table_name="visits",
        person_names=["Elena Vance"],
        titles=["Afternoon Visit (Wing A)", "Annual Check"],
    )
    clean_small = [
        _build_synthetic_task(w0, task_id="t0", scenario_id="sc0", prompt="Check Morning Visit (Wing A) in visits."),
        _build_synthetic_task(
            w1, task_id="t1", scenario_id="sc1", prompt="Update Afternoon Visit (Wing A) in visits."
        ),
    ]
    clean_rep = evaluate_dataset_diversity(clean_small, min_worlds_for_flags=10)
    assert clean_rep["health"]["small_sample"] is True
    assert clean_rep["health"]["healthy"] is True
    assert clean_rep["health"]["flags"] == []

    # Inject stacked "(...) (...)" into 1 DB row cell and 1 user prompt on this 2-world (< 10) sample
    w0_bad = w0.model_copy(deep=True)
    w0_bad.apps[0].tables[0].seed_rows[0]["title"] = "Morning Visit (Wing A) (Floor 2)"
    stacked_small = [
        _build_synthetic_task(
            w0_bad,
            task_id="t0_bad",
            scenario_id="sc0",
            prompt="Check Morning Visit in visits.",
        ),
        _build_synthetic_task(
            w1,
            task_id="t1_bad",
            scenario_id="sc1",
            prompt="Reschedule Afternoon Visit (Wing A) (East Annex) for tomorrow.",
        ),
    ]
    bad_rep = evaluate_dataset_diversity(stacked_small, min_worlds_for_flags=10)
    assert bad_rep["health"]["small_sample"] is True
    assert bad_rep["health"]["healthy"] is False
    assert bad_rep["health"]["flag_codes"] == ["STACKED_PARENTHETICAL_LABELS"]
    assert bad_rep["entity_concentration"]["stacked_parentheticals"]["db_cell_count"] == 1
    assert bad_rep["entity_concentration"]["stacked_parentheticals"]["prompt_count"] == 1
    assert bad_rep["entity_concentration"]["stacked_parentheticals"]["count"] == 2


def test_twin_pairs_excluded_while_distinct_scenario_near_duplicates_caught() -> None:
    tasks: list[CompiledTaskSpec] = []
    seen_names: set[str] = set()

    for i in range(10):
        owner = fake_person_name(8100 + i * 59, existing=seen_names)
        seen_names.add(owner.lower())
        member = fake_person_name(8600 + i * 67, existing=seen_names)
        seen_names.add(member.lower())
        qa, qb = fake_qualifier_pair(9100 + i * 43)
        world = _build_synthetic_world(
            i,
            domain=str(TRAIN_SYNTHETIC_DOMAINS[i]["domain_hint"]),
            owner_name=owner,
            email_domain=f"twinorg{i}.net",
            app_name=f"ledger_app_{i}",
            table_name=f"entries_{i}",
            person_names=[member],
            titles=[f"Entry Alpha ({qa})", f"Entry Beta ({qb})", f"Entry Gamma {i}"],
        )
        shared_sc = f"twin_scenario_{i:02d}"
        shared_prompt = _DIVERSE_PROMPT_TEMPLATES[i % len(_DIVERSE_PROMPT_TEMPLATES)].format(
            app=f"ledger_app_{i}",
            title=f"Entry Alpha {i}",
            first=owner.split()[0],
            domain_word=f"workflow_{i}",
        )
        if i < 5:
            c1_id = f"task_{i:02d}__twin_c1"
            c0_id = f"task_{i:02d}__twin_c0"
            tasks.append(
                _build_synthetic_task(
                    world,
                    task_id=c1_id,
                    scenario_id=shared_sc,
                    prompt=shared_prompt,
                    archetype_idx=i,
                    category="confirmation",
                    ops=("C1_conditional_trigger_positive",),
                    twin_of=c0_id,
                )
            )
            tasks.append(
                _build_synthetic_task(
                    world,
                    task_id=c0_id,
                    scenario_id=shared_sc,
                    prompt=shared_prompt,
                    archetype_idx=i,
                    category="normal",
                    ops=("C0_negative_control",),
                    twin_of=c1_id,
                )
            )
        else:
            tasks.append(
                _build_synthetic_task(
                    world,
                    task_id=f"task_{i:02d}__solo",
                    scenario_id=shared_sc,
                    prompt=shared_prompt,
                    archetype_idx=i,
                )
            )

    clean_twin_rep = evaluate_dataset_diversity(tasks, min_worlds_for_flags=10)
    dups_clean = clean_twin_rep["text_distributions"]["prompt_duplicates"]
    assert dups_clean["twin_pairs_excluded"] == 5
    assert dups_clean["exact_duplicate_pairs"] == 0
    assert dups_clean["near_duplicate_pairs"] == 0
    assert dups_clean["near_duplicate_rate"] == 0.0
    assert "NEAR_DUPLICATE_PROMPTS" not in clean_twin_rep["health"]["flag_codes"]

    # Inject a distinct-scenario near-duplicate prompt pair (Jaccard >= 0.80 on word 3-grams)
    near_prompt_a = (
        "Please inspect the regional freight manifest queue in warehouse dispatch and confirm "
        "every pending outbound pallet shipment scheduled before Friday afternoon."
    )
    near_prompt_b = (
        "Please inspect the regional freight manifest queue in warehouse dispatch and confirm "
        "every pending outbound pallet shipment scheduled before Friday evening."
    )
    tasks_with_near_dup = [
        *tasks,
        _build_synthetic_task(
            tasks[0].world_ir,
            task_id="distinct_dup_a",
            scenario_id="distinct_scenario_dup_a",
            prompt=near_prompt_a,
        ),
        _build_synthetic_task(
            tasks[1].world_ir,
            task_id="distinct_dup_b",
            scenario_id="distinct_scenario_dup_b",
            prompt=near_prompt_b,
        ),
    ]
    dup_rep = evaluate_dataset_diversity(tasks_with_near_dup, min_worlds_for_flags=10)
    dups_bad = dup_rep["text_distributions"]["prompt_duplicates"]
    assert dups_bad["twin_pairs_excluded"] == 5
    assert dups_bad["near_duplicate_pairs"] == 1
    assert dups_bad["near_duplicate_task_count"] == 2
    assert dups_bad["near_duplicate_rate"] > 0.05
    assert "NEAR_DUPLICATE_PROMPTS" in dup_rep["health"]["flag_codes"]


def test_reference_suite_jsonl_task_dir_and_cli_outputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    suite_tasks = compile_reference_suite(seed=42)
    direct_rep = evaluate_dataset_diversity(suite_tasks, min_worlds_for_flags=10)

    assert direct_rep["summary"]["total_tasks"] == len(suite_tasks)
    assert direct_rep["summary"]["unique_worlds"] == 3
    assert direct_rep["health"]["small_sample"] is True
    assert direct_rep["entity_concentration"]["stacked_parentheticals"]["count"] == 0
    assert direct_rep["entity_concentration"]["f4_missing_capabilities"]["total_count"] >= 1
    assert direct_rep["entity_concentration"]["qualifier_tags"]["total_count"] >= 2
    assert direct_rep["text_distributions"]["prompt_duplicates"]["near_duplicate_pairs"] == 0

    # 1. Exported Arrow JSONL round-trip
    jsonl_path = export_arrow_jsonl(suite_tasks, tmp_path / "ref_suite.jsonl", include_oracle=False)
    jsonl_records = load_dataset_records(jsonl_path)
    assert len(jsonl_records) == len(suite_tasks)
    jsonl_rep = evaluate_dataset_diversity(jsonl_records, min_worlds_for_flags=10)
    assert jsonl_rep["entity_concentration"] == direct_rep["entity_concentration"]
    assert jsonl_rep["text_distributions"] == direct_rep["text_distributions"]
    assert jsonl_rep["structural_distributions"]["domains"] == direct_rep["structural_distributions"]["domains"]

    # 2. task_*.json directory with outer wrapper metadata
    wave_dir = tmp_path / "wave_preview"
    wave_dir.mkdir(parents=True)
    for idx, spec in enumerate(suite_tasks):
        wrapper: dict[str, Any] = {
            "task": spec.model_dump(),
            "lint_ok": True,
            "proof_ok": True,
            "generator_model": "synth-unit-test-v1",
            "complexity_tier": spec.task_plan_ir.complexity_tier,
            "voice_style": spec.coarse_prompt.style_persona,
            "total_apps": len(spec.world_ir.apps),
        }
        (wave_dir / f"task_{idx:02d}_{spec.task_id}.json").write_text(
            json.dumps(wrapper, indent=2),
            encoding="utf-8",
        )

    dir_records = load_dataset_records(wave_dir)
    assert len(dir_records) == len(suite_tasks)
    dir_rep = evaluate_dataset_diversity(dir_records, min_worlds_for_flags=10)
    assert dir_rep["entity_concentration"] == direct_rep["entity_concentration"]
    assert dir_rep["structural_distributions"]["task_distributions"]["generator_model"]["counts"] == {
        "synth-unit-test-v1": len(suite_tasks)
    }

    # 3. CLI execution with --json-out and --md-out
    json_out = tmp_path / "out" / "diversity_report.json"
    md_out = tmp_path / "out" / "diversity_report.md"
    rc = main(
        [
            "--input",
            str(wave_dir),
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
            "--min-worlds-for-flags",
            "10",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    stdout_payload = json.loads(captured.out)
    file_payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert file_payload["summary"]["total_tasks"] == len(suite_tasks)

    md_text = md_out.read_text(encoding="utf-8")
    assert md_text == format_markdown_report(file_payload)
    assert "# Dataset Diversity & Distribution Evaluation" in md_text
    assert "## 1. Entity & Name Concentration" in md_text
    assert "## 2. Word, N-gram & Character Distributions" in md_text
    assert "## 3. Theme, Domain & Structural Distributions" in md_text
    assert "## 4. Suggested Avoid-List Tokens" in md_text
