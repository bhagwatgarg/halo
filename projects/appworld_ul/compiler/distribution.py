"""Realized dataset distribution telemetry across compiler modes, workflows, perturbations, and dialects."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.schema import CompiledTaskSpec


def _perturbation_family_bucket(op: str) -> str:
    if op.startswith("U"):
        return "U"
    if op.startswith("F"):
        return "F"
    if op.startswith("C") and not op.startswith("CASCADE"):
        return "C"
    if op.startswith("CASCADE"):
        return "CASCADE"
    return "other"


def _budget_bucket(op_count: int) -> str:
    if op_count <= 0:
        return "B=0"
    if op_count == 1:
        return "B=1"
    if op_count == 2:
        return "B=2"
    return "B>=3"


def _bump(bucket: dict[str, dict[str, int]], key: str, *, generated: bool, surviving: bool) -> None:
    entry = bucket.setdefault(str(key), {"generated": 0, "surviving": 0})
    if generated:
        entry["generated"] += 1
    if surviving:
        entry["surviving"] += 1


def _normalize_task_record(raw: Any, *, default_source_mode: str = "firecrawl") -> dict[str, Any]:
    if isinstance(raw, CompiledTaskSpec):
        task_dict = raw.model_dump()
        lint_ok = True
        proof_ok = True
        source_mode = default_source_mode
    elif isinstance(raw, dict) and "task" in raw and isinstance(raw["task"], dict):
        task_dict = raw["task"]
        lint_ok = bool(raw.get("lint_ok", True))
        proof_ok = bool(raw.get("proof_ok", True))
        source_mode = str(raw.get("source_mode") or default_source_mode)
    elif isinstance(raw, dict):
        task_dict = raw
        lint_ok = bool(raw.get("lint_ok", True))
        proof_ok = bool(raw.get("proof_ok", True))
        source_mode = str(raw.get("source_mode") or default_source_mode)
    else:
        raise TypeError(f"Unsupported task record type: {type(raw).__name__}")

    world_ir = task_dict.get("world_ir") or {}
    pert = task_dict.get("perturbation") or {}
    ops = [str(op) for op in (pert.get("ops") or ())]
    apps = world_ir.get("apps") or []
    prose_embed_tables = sum(1 for a in apps for t in (a.get("tables") or ()) if t.get("prose_embedded_fields"))
    archetype = str(task_dict.get("archetype") or "")
    workflow_short = archetype.split("_", 1)[0] if archetype else "unknown"

    return {
        "task_id": str(task_dict.get("task_id") or ""),
        "world_id": str(task_dict.get("world_id") or world_ir.get("world_id") or ""),
        "scenario_id": str(task_dict.get("scenario_id") or ""),
        "source_mode": source_mode,
        "domain_archetype": str(world_ir.get("domain") or "unknown"),
        "archetype": archetype,
        "workflow_short": workflow_short,
        "category": str(task_dict.get("category") or ""),
        "ops": ops,
        "twin_of": pert.get("twin_of"),
        "response_dialect": str(world_ir.get("response_dialect") or "unknown"),
        "error_dialect": str(world_ir.get("error_dialect") or "unknown"),
        "api_messiness": str(world_ir.get("api_messiness") or "unknown"),
        "page_size": str(world_ir.get("page_size") or "unknown"),
        "naming_style": str(world_ir.get("naming_style") or "unknown"),
        "id_style": str(world_ir.get("id_style") or "unknown"),
        "prose_embedded_bucket": "present" if prose_embed_tables > 0 else "none",
        "prose_embedded_table_count": prose_embed_tables,
        "k_allowed_count": len(task_dict.get("k_allowed") or ()),
        "k_prohibited_count": len(task_dict.get("k_prohibited") or ()),
        "lint_ok": lint_ok,
        "proof_ok": proof_ok,
        "surviving": bool(lint_ok and proof_ok),
    }


def compute_realized_distribution(
    records: Sequence[Any],
    *,
    attempted_records: Sequence[Any] = (),
    default_source_mode: str = "firecrawl",
) -> dict[str, Any]:
    """Compute realized generated vs. surviving distribution histograms for Phase 2 engineering."""
    norm_all = [_normalize_task_record(r, default_source_mode=default_source_mode) for r in records]
    norm_attempted = (
        [_normalize_task_record(r, default_source_mode=default_source_mode) for r in attempted_records]
        if attempted_records
        else norm_all
    )

    by_source_mode: dict[str, dict[str, int]] = {}
    by_domain_archetype: dict[str, dict[str, int]] = {}
    by_workflow: dict[str, dict[str, int]] = {}
    by_category: dict[str, dict[str, int]] = {}
    by_operator: dict[str, dict[str, int]] = {}
    by_family_bucket: dict[str, dict[str, int]] = {}
    by_complication_budget: dict[str, dict[str, int]] = {}
    by_response_dialect: dict[str, dict[str, int]] = {}
    by_error_dialect: dict[str, dict[str, int]] = {}
    by_api_messiness: dict[str, dict[str, int]] = {}
    by_page_size: dict[str, dict[str, int]] = {}
    by_naming_style: dict[str, dict[str, int]] = {}
    by_id_style: dict[str, dict[str, int]] = {}
    by_prose_embedded: dict[str, dict[str, int]] = {}

    def _record_dims(item: dict[str, Any], *, generated: bool, surviving: bool) -> None:
        _bump(by_source_mode, item["source_mode"], generated=generated, surviving=surviving)
        _bump(by_domain_archetype, item["domain_archetype"], generated=generated, surviving=surviving)
        _bump(by_workflow, item["workflow_short"], generated=generated, surviving=surviving)
        _bump(by_category, item["category"], generated=generated, surviving=surviving)
        _bump(by_response_dialect, item["response_dialect"], generated=generated, surviving=surviving)
        _bump(by_error_dialect, item["error_dialect"], generated=generated, surviving=surviving)
        _bump(by_api_messiness, item["api_messiness"], generated=generated, surviving=surviving)
        _bump(by_page_size, item["page_size"], generated=generated, surviving=surviving)
        _bump(by_naming_style, item["naming_style"], generated=generated, surviving=surviving)
        _bump(by_id_style, item["id_style"], generated=generated, surviving=surviving)
        _bump(by_prose_embedded, item["prose_embedded_bucket"], generated=generated, surviving=surviving)
        _bump(by_complication_budget, _budget_bucket(len(item["ops"])), generated=generated, surviving=surviving)

        if not item["ops"]:
            _bump(by_family_bucket, "none", generated=generated, surviving=surviving)
        else:
            seen_families: set[str] = set()
            for op in item["ops"]:
                _bump(by_operator, op, generated=generated, surviving=surviving)
                seen_families.add(_perturbation_family_bucket(op))
            for fam in sorted(seen_families):
                _bump(by_family_bucket, fam, generated=generated, surviving=surviving)

    if attempted_records:
        for item in norm_attempted:
            _record_dims(item, generated=True, surviving=False)
        for item in norm_all:
            if item["surviving"]:
                _record_dims(item, generated=False, surviving=True)
    else:
        for item in norm_all:
            _record_dims(item, generated=True, surviving=item["surviving"])

    # Counterfactual C1/C0 twin pairing survival tracking (scoped per world)
    twins_by_scenario: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for item in norm_attempted:
        sc_key = (item["world_id"], item["scenario_id"] or item["task_id"])
        if "C1_conditional_trigger_positive" in item["ops"]:
            twins_by_scenario.setdefault(sc_key, {})["C1"] = item
        elif "C0_negative_control" in item["ops"]:
            twins_by_scenario.setdefault(sc_key, {})["C0"] = item

    surviving_ids = {item["task_id"] for item in norm_all if item["surviving"]}
    twin_pairs_total = 0
    twin_pairs_both_survived = 0
    for roles in twins_by_scenario.values():
        if "C1" in roles and "C0" in roles:
            twin_pairs_total += 1
            if roles["C1"]["task_id"] in surviving_ids and roles["C0"]["task_id"] in surviving_ids:
                twin_pairs_both_survived += 1

    surviving_items = [item for item in norm_all if item["surviving"]]
    k_allowed_hist: dict[str, int] = {}
    k_prohib_hist: dict[str, int] = {}
    k_allowed_total = 0
    k_prohib_total = 0
    for item in surviving_items:
        ka = int(item["k_allowed_count"])
        kp = int(item["k_prohibited_count"])
        k_allowed_total += ka
        k_prohib_total += kp
        k_allowed_hist[str(ka)] = k_allowed_hist.get(str(ka), 0) + 1
        k_prohib_hist[str(kp)] = k_prohib_hist.get(str(kp), 0) + 1

    gen_count = len(norm_attempted)
    surv_count = len(surviving_items)
    worlds_generated = len({item["world_id"] for item in norm_attempted if item["world_id"]})
    worlds_surviving = len({item["world_id"] for item in surviving_items if item["world_id"]})

    return {
        "totals": {
            "generated_tasks": gen_count,
            "surviving_tasks": surv_count,
            "survival_rate": round(surv_count / gen_count, 4) if gen_count else 0.0,
            "worlds_generated": worlds_generated,
            "worlds_surviving": worlds_surviving,
        },
        "source_mode": dict(sorted(by_source_mode.items())),
        "domain_archetype": dict(sorted(by_domain_archetype.items())),
        "workflow": dict(sorted(by_workflow.items())),
        "category": dict(sorted(by_category.items())),
        "perturbation_family": {
            "by_operator": dict(sorted(by_operator.items())),
            "by_family_bucket": dict(sorted(by_family_bucket.items())),
            "by_complication_budget": dict(sorted(by_complication_budget.items())),
        },
        "emitter_dialects": {
            "response_dialect": dict(sorted(by_response_dialect.items())),
            "error_dialect": dict(sorted(by_error_dialect.items())),
            "api_messiness": dict(sorted(by_api_messiness.items())),
            "page_size": dict(sorted(by_page_size.items())),
            "naming_style": dict(sorted(by_naming_style.items())),
            "id_style": dict(sorted(by_id_style.items())),
            "prose_embedded_fields": dict(sorted(by_prose_embedded.items())),
        },
        "counterfactual_twins": {
            "twin_pairs_total": twin_pairs_total,
            "twin_pairs_both_survived": twin_pairs_both_survived,
            "twin_pairing_survival_rate": (
                round(twin_pairs_both_survived / twin_pairs_total, 4) if twin_pairs_total else 0.0
            ),
        },
        "knowledge_counts": {
            "k_allowed_total": k_allowed_total,
            "k_prohibited_total": k_prohib_total,
            "k_allowed_mean": round(k_allowed_total / surv_count, 4) if surv_count else 0.0,
            "k_prohibited_mean": round(k_prohib_total / surv_count, 4) if surv_count else 0.0,
            "by_k_allowed_len": dict(sorted(k_allowed_hist.items())),
            "by_k_prohibited_len": dict(sorted(k_prohib_hist.items())),
        },
    }


def build_realized_distribution_summary(
    validation_dir: Path | str,
    *,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Scan ``iter*/task_*.json`` under ``validation_dir``, summarize distribution, and optionally write JSON."""
    vdir = Path(validation_dir)
    records: list[dict[str, Any]] = []
    by_iteration: dict[str, Any] = {}

    for iter_dir in sorted(p for p in vdir.glob("iter*") if p.is_dir()):
        task_paths = sorted(iter_dir.glob("task_*.json"))
        iter_records = [json.loads(p.read_text(encoding="utf-8")) for p in task_paths]
        records.extend(iter_records)
        summary_file = iter_dir / "summary.json"
        funnel = {}
        if summary_file.is_file():
            funnel = dict(json.loads(summary_file.read_text(encoding="utf-8")).get("funnel") or {})
        by_iteration[iter_dir.name] = {
            "saved_task_count": len(iter_records),
            "surviving_task_count": sum(
                1 for r in iter_records if bool(r.get("lint_ok", True)) and bool(r.get("proof_ok", True))
            ),
            "funnel": funnel,
        }

    dist = compute_realized_distribution(records, default_source_mode="firecrawl")
    payload = {
        "schema_version": 1,
        "validation_dir_name": vdir.name,
        "iterations": by_iteration,
        **dist,
    }
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload
