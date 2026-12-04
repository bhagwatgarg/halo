"""Dataset diversity audit covering persona levers, Page-2+ target share, entity concentration, and n-grams."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST
from projects.appworld_ul.compiler.schema import ALL_DISCOVERY_MODES, CompiledTaskSpec
from projects.appworld_ul.datagen.balancer import (
    DiversityBalancer,
    extract_app_topology,
    extract_discovery_mode,
    extract_interaction_rounds,
    extract_task_action_kind,
    task_uses_supervisor_details,
)

_TOK_RE = re.compile(r"[a-z0-9']+")


def verify_compiled_zero_appworld_overlap(
    tasks: Sequence[CompiledTaskSpec],
    appworld_prompts: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify compiled worlds and prompts have zero AppWorld app-name leaks or 8-gram overlap."""
    app_overlap = sorted(
        {app.name for t in tasks for app in t.world_ir.apps if app.name.lower() in APPWORLD_BANLIST}
    )
    forbidden_mentions: list[str] = []
    for t in tasks:
        p_low = t.prompt.lower()
        for banned in APPWORLD_BANLIST:
            if re.search(rf"(?<![a-z0-9_]){re.escape(banned)}(?![a-z0-9_])", p_low):
                forbidden_mentions.append(f"{t.task_id}:{banned}")
    dev_8g = {g for p in appworld_prompts for g in _ngrams(_TOK_RE.findall(p.lower()), 8)}
    overlap_count = sum(
        1
        for t in tasks
        if any(g in dev_8g for g in _ngrams(_TOK_RE.findall(t.prompt.lower()), 8))
    )
    clean = not app_overlap and not forbidden_mentions and overlap_count == 0
    return {
        "clean": clean,
        "app_overlap": app_overlap,
        "forbidden_mentions": forbidden_mentions,
        "ngram8_overlap_count": overlap_count,
    }


def _ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))]


def _target_page_bucket(task: CompiledTaskSpec) -> str:
    """Return ``page_2_plus`` if primary target row index >= effective ``app.page_size``, else ``page_1``."""
    pk = task.task_plan_ir.target_pk
    if not pk:
        return "unknown"
    diff_tables = list(task.verifier.expected_db_diff.keys())
    target_tbl = task.task_plan_ir.target_table
    for app in task.world_ir.apps:
        page_sz = app.page_size if app.page_size is not None else task.world_ir.page_size
        for tbl in app.tables:
            full = f"{app.name}.{tbl.name}"
            if tbl.name == target_tbl or full in diff_tables:
                for idx, row in enumerate(tbl.seed_rows):
                    if str(row.get(tbl.primary_key)) == str(pk) or (
                        full in task.verifier.expected_db_diff and str(row.get(tbl.primary_key)) in task.verifier.expected_db_diff[full]
                    ):
                        return "page_2_plus" if idx >= page_sz else "page_1"
    return "unknown"


def audit_dataset_diversity(
    tasks: Sequence[CompiledTaskSpec],
    *,
    appworld_dev_prompts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute realized structural, behavioral persona-lever, pagination, and lexical diversity metrics."""
    if not tasks:
        return {"total_tasks": 0, "total_worlds": 0}

    cats: Counter[str] = Counter()
    arches: Counter[str] = Counter()
    ops: Counter[str] = Counter()
    tiers: Counter[str] = Counter()
    presets: Counter[str] = Counter()
    regions: Counter[str] = Counter()
    settings: Counter[str] = Counter()
    pages: Counter[str] = Counter()
    native_app_counts: Counter[int] = Counter()
    entity_ref_modes: Counter[str] = Counter()
    domain_categories: Counter[str] = Counter()
    action_kinds: Counter[str] = Counter()
    app_topologies: Counter[str] = Counter()
    discovery_modes: Counter[str] = Counter()
    interaction_rounds: Counter[str] = Counter()
    sup_details_cnt = 0
    levers: dict[str, Counter[str]] = {
        "disclosure": Counter(),
        "memory_reliability": Counter(),
        "scrutiny": Counter(),
        "patience_and_tone": Counter(),
        "writing_noise": Counter(),
    }
    entities: Counter[str] = Counter()
    all_2g: list[tuple[str, ...]] = []
    all_3g: list[tuple[str, ...]] = []
    worlds: set[str] = set()
    multi_app_comp = 0

    for task in tasks:
        worlds.add(task.world_id)
        native_cnt = max(1, len(task.world_ir.apps) - len(task.borrowed_distractors))
        native_app_counts[native_cnt] += 1
        cats[task.category] += 1
        arches[task.archetype] += 1
        action_kinds[extract_task_action_kind(task)] += 1
        app_topologies[extract_app_topology(task)] += 1
        discovery_modes[extract_discovery_mode(task)] += 1
        interaction_rounds[extract_interaction_rounds(task)] += 1
        if task_uses_supervisor_details(task):
            sup_details_cnt += 1
        tiers[task.task_plan_ir.complexity_tier] += 1
        for op in task.perturbation.ops:
            ops[op] += 1
        if (
            len(task.task_plan_ir.primary_apps) >= 2
            or task.task_plan_ir.complexity_tier == "multi_app_write"
            or task.category == "compositional"
        ):
            multi_app_comp += 1
        pages[_target_page_bucket(task)] += 1

        pctx = task.coarse_prompt.persona_context or {}
        pc = task.world_ir.persona_card
        presets[str(pctx.get("preset") or "default")] += 1
        regions[str(pctx.get("region") or pc.region)] += 1
        settings[str(pctx.get("setting_kind") or pc.setting_kind)] += 1
        entity_ref_modes[str(task.coarse_prompt.entity_ref_mode or "natural_label")] += 1
        dcat = str(pctx.get("domain_category") or (task.world_ir.domain_tags[0] if task.world_ir.domain_tags else "unknown"))
        domain_categories[dcat] += 1
        for lk in levers:
            levers[lk][str(pctx.get(lk) or ("clean" if lk == "writing_noise" else "unset"))] += 1

        for term in task.coarse_prompt.target_surface_terms:
            if term:
                entities[str(term).lower()] += 1
        toks = _TOK_RE.findall(task.prompt.lower())
        all_2g.extend(_ngrams(toks, 2))
        all_3g.extend(_ngrams(toks, 3))

    overlaps = 0
    if appworld_dev_prompts:
        dev_8g = {g for p in appworld_dev_prompts for g in _ngrams(_TOK_RE.findall(p.lower()), 8)}
        overlaps = sum(
            1
            for t in tasks
            if any(g in dev_8g for g in _ngrams(_TOK_RE.findall(t.prompt.lower()), 8))
        )

    total_ent = sum(entities.values())
    top_ent_share = (entities.most_common(1)[0][1] / total_ent) if total_ent > 0 else 0.0
    known_pages = pages["page_1"] + pages["page_2_plus"]
    return {
        "total_tasks": len(tasks),
        "total_worlds": len(worlds),
        "multi_app_or_compositional_share": round(multi_app_comp / len(tasks), 4),
        "page_positions": dict(pages),
        "page_2_plus_share": round(pages["page_2_plus"] / known_pages, 4) if known_pages > 0 else 0.0,
        "category_counts": dict(cats),
        "archetype_counts": dict(arches),
        "op_counts": dict(ops),
        "complexity_tier_counts": dict(tiers),
        "native_app_count_distribution": {str(k): v for k, v in sorted(native_app_counts.items())},
        "persona_preset_counts": dict(presets),
        "lever_distributions": {k: dict(v) for k, v in levers.items()},
        "region_counts": dict(regions),
        "setting_kind_counts": dict(settings),
        "writing_noise_counts": dict(levers["writing_noise"]),
        "entity_ref_mode_counts": dict(entity_ref_modes),
        "domain_category_counts": dict(domain_categories),
        "mutate_action_kind_counts": dict(action_kinds),
        "app_topology_counts": dict(app_topologies),
        "discovery_mode_counts": dict(discovery_modes),
        "discovery_mode_shares": {m: round(discovery_modes.get(m, 0) / len(tasks), 4) for m in ALL_DISCOVERY_MODES},
        "interaction_rounds_counts": dict(interaction_rounds),
        "supervisor_details_share": round(sup_details_cnt / len(tasks), 4),
        "distribution_coverage": DiversityBalancer().coverage_report(tasks),
        "distinct_2": round(len(set(all_2g)) / len(all_2g), 4) if all_2g else 0.0,
        "distinct_3": round(len(set(all_3g)) / len(all_3g), 4) if all_3g else 0.0,
        "top_entity_concentration": round(top_ent_share, 4),
        "appworld_dev_8gram_overlaps": overlaps,
    }


def format_diversity_markdown(audit: dict[str, Any]) -> str:
    """Format a compact Markdown summary of realized dataset diversity."""
    lines = [
        "# AppWorld-UL Clean Modular Dataset Diversity Audit",
        "",
        f"- **Tasks:** {audit.get('total_tasks', 0)} across **{audit.get('total_worlds', 0)}** worlds",
        f"- **Multi-app / Compositional share:** {audit.get('multi_app_or_compositional_share', 0.0):.1%}",
        f"- **Page-2+ target share:** {audit.get('page_2_plus_share', 0.0):.1%} (`{audit.get('page_positions', {})}`)",
        f"- **Lexical diversity:** `distinct-2={audit.get('distinct_2', 0.0)}`, `distinct-3={audit.get('distinct_3', 0.0)}`, `top_entity={audit.get('top_entity_concentration', 0.0)}`",
        f"- **AppWorld dev 8-gram overlaps:** {audit.get('appworld_dev_8gram_overlaps', 0)}",
        "",
        "## Breakdowns",
        f"- **Categories:** `{audit.get('category_counts', {})}`",
        f"- **Archetypes:** `{audit.get('archetype_counts', {})}`",
        f"- **App Topologies:** `{audit.get('app_topology_counts', {})}`",
        f"- **Discovery Modes:** `{audit.get('discovery_mode_counts', {})}` (shares=`{audit.get('discovery_mode_shares', {})}`)",
        f"- **Interaction Rounds:** `{audit.get('interaction_rounds_counts', {})}`",
        f"- **Supervisor Details Share:** {audit.get('supervisor_details_share', 0.0):.1%}",
        f"- **Operators:** `{audit.get('op_counts', {})}`",
        f"- **Persona Presets:** `{audit.get('persona_preset_counts', {})}`",
        f"- **Persona Levers:** `{audit.get('lever_distributions', {})}`",
        f"- **Regions & Settings:** regions=`{audit.get('region_counts', {})}`, settings=`{audit.get('setting_kind_counts', {})}`",
    ]
    return "\n".join(lines) + "\n"


def format_sample_inspection_markdown(tasks: Sequence[CompiledTaskSpec], *, max_samples: int = 10) -> str:
    """Render concise side-by-side sample cards highlighting behavioral persona levers and Turn-1 prompts."""
    lines = ["# Sample Task & Persona-Lever Inspection", ""]
    for idx, t in enumerate(tasks[:max_samples], 1):
        pctx = t.coarse_prompt.persona_context or {}
        drip = dict(pctx.get("drip_hints") or {})
        dg = pctx.get("decision_gate")
        n_native = max(1, len(t.world_ir.apps) - len(t.borrowed_distractors))
        lines.extend(
            [
                f"## {idx}. `{t.task_id}`",
                f"- **Apps / Archetype / Category / Discovery / Ops:** native_apps={n_native} (+{len(t.borrowed_distractors)} distractors) | `{t.archetype}` | `{t.category}` | discovery=`{extract_discovery_mode(t)}` (discoverable={len(t.coarse_prompt.discoverable_from_db)}) | `{list(t.perturbation.ops)}`",
                f"- **Persona:** preset=`{pctx.get('preset', '?')}`, region=`{pctx.get('region', '?')}`, "
                f"disclosure=`{pctx.get('disclosure', '?')}`, memory=`{pctx.get('memory_reliability', '?')}`, "
                f"scrutiny=`{pctx.get('scrutiny', '?')}`, tone=`{pctx.get('patience_and_tone', '?')}`",
                f"- **Turn-1 Prompt:** {t.prompt}",
                f"- **DecisionGate:** `{dg}`" if dg else "- **DecisionGate:** `skipped/offline`",
                f"- **K_allowed ({len(t.k_allowed)}):** {[(k.item_id, k.answer, drip.get(k.item_id, '')) for k in t.k_allowed]}",
                "",
            ]
        )
    return "\n".join(lines)
