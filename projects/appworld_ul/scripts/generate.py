#!/usr/bin/env python
"""Parallel AppWorld-UL clean modular dataset generator with checkpoints, budget caps, and diversity audit."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.providers import BudgetExceededError, CallBudgetTracker  # noqa: E402
from projects.appworld_ul.compiler.runtime import export_arrow_jsonl, load_arrow_jsonl  # noqa: E402
from projects.appworld_ul.compiler.schema import ArrowTaskRow, CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.datagen.allocation import Allocator, load_allocation_targets, pick_domain  # noqa: E402
from projects.appworld_ul.datagen.balancer import DiversityBalancer  # noqa: E402
from projects.appworld_ul.datagen.coherent_gen import (  # noqa: E402
    apply_strict_workflow_targets,
    generate_coherent_tasks_for_world,
)
from projects.appworld_ul.datagen.diversity import (  # noqa: E402
    audit_dataset_diversity,
    format_diversity_markdown,
    format_sample_inspection_markdown,
)
from projects.appworld_ul.datagen.firecrawl import load_domain_blueprints, pick_blueprint  # noqa: E402
from projects.appworld_ul.datagen.personas import sample_domain_entry, sample_persona  # noqa: E402
from projects.appworld_ul.datagen.world_gen import (  # noqa: E402
    AppPool,
    generate_world,
    get_domains,
    load_cached_world,
)
from projects.appworld_ul.halo_env import AppWorldULSyntheticEnvironment, load_reward_tiers  # noqa: E402
from projects.appworld_ul.llm.client import ChatClient  # noqa: E402
from projects.appworld_ul.llm.decision import DecisionGate  # noqa: E402
from projects.appworld_ul.scripts._cli_common import (  # noqa: E402
    add_provider_and_budget_args,
    load_budget_ledger,
    make_tracker_from_ledger,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate clean modular AppWorld-UL synthetic dataset.")
    add_provider_and_budget_args(
        parser,
        default_max_calls=200,
        default_max_total_tokens=1_200_000,
        default_max_cost_usd=0.20,
    )
    parser.add_argument("--num-worlds", type=int, default=5)
    parser.add_argument("--tasks-per-world", type=int, default=8)
    parser.add_argument("--world-workers", type=int, default=8)
    parser.add_argument(
        "--slot-workers", type=int, default=8, help="Task slots of one world written at once (Nebius allows 1000 requests/min)."
    )
    parser.add_argument("--model", default=None, help="Optional LLM model override across generation roles.")
    parser.add_argument("--decision-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--firecrawl-ratio", type=float, default=0.4)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/appworld_ul_gen"))
    parser.add_argument("--export-jsonl", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-halo-env", action="store_true")
    parser.add_argument(
        "--strict-contract",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable strict auth/401, strict schema/422, opaque IDs, and 13-18 row pagination on generated worlds.",
    )
    parser.add_argument(
        "--slot-weights",
        default=None,
        help="Optional JSON object overriding coherent slot mix weights (e.g. '{\"causal_two_round\":0.40,\"clean_control\":0.15}').",
    )
    parser.add_argument(
        "--simple-app-fraction",
        type=float,
        default=None,
        help="Optional fraction (0..1) of simpler single-app write shapes; defaults to 0.28 when --strict-contract is set.",
    )
    parser.add_argument(
        "--blob-store-fraction",
        type=float,
        default=0.0,
        help="Deterministic fraction (0..1) of worlds requiring a blob_store table for CSV/text export coverage.",
    )
    parser.add_argument(
        "--dense-rows",
        action="store_true",
        default=False,
        help="Expand tables to 22-38 rows across 3 date buckets and omit server-side date_from/date_to on >=50%% of dated endpoints.",
    )
    parser.add_argument(
        "--companion-comms-fraction",
        type=float,
        default=0.0,
        help="Deterministic fraction (0..1) of worlds equipped with a companion comms/directory app for unprompted cross-app lookup.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def should_require_blob_store(world_idx: int, blob_store_fraction: float) -> bool:
    """Deterministically decide whether world ``world_idx`` requires a blob_store table."""
    if not (0.0 <= blob_store_fraction <= 1.0):
        raise ValueError(f"blob_store_fraction must be in [0, 1], got {blob_store_fraction}")
    if blob_store_fraction == 0.0:
        return False
    if blob_store_fraction == 1.0:
        return True
    return ((world_idx * 0.6180339887498949) % 1.0) < blob_store_fraction


def should_require_companion_comms(world_idx: int, companion_comms_fraction: float) -> bool:
    """Deterministically decide whether world ``world_idx`` includes the companion comms/directory app."""
    if not (0.0 <= companion_comms_fraction <= 1.0):
        raise ValueError(f"companion_comms_fraction must be in [0, 1], got {companion_comms_fraction}")
    if companion_comms_fraction == 0.0:
        return False
    if companion_comms_fraction == 1.0:
        return True
    return (((world_idx + 1) * 0.6180339887498949) % 1.0) < companion_comms_fraction


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class _FunnelStats:
    """Thread-safe acceptance-funnel counter for dataset generation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {
            "worlds_attempted": 0,
            "worlds_compiled": 0,
            "worlds_cache_hits": 0,
            "coherent_slots_attempted": 0,
            "coherent_slots_passed": 0,
            "tasks_survived": 0,
            "proof_gate_candidates_skipped": 0,
            "call_a_recovered_on_retry": 0,
        }

        self._timings: dict[str, float] = {
            "world_compile_s": 0.0,
            "coherent_gen_s": 0.0,
        }

    def inc(self, key: str, delta: int = 1) -> None:
        with self._lock:
            self._counts[key] = self._counts.get(key, 0) + delta

    def add_time(self, key: str, seconds: float) -> None:
        with self._lock:
            self._timings[key] = round(self._timings.get(key, 0.0) + max(0.0, seconds), 3)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def timings_snapshot(self) -> dict[str, float]:
        with self._lock:
            return dict(self._timings)


def _generate_one_world(
    world_idx: int,
    *,
    args: argparse.Namespace,
    domains: list[dict[str, Any]],
    blueprints: list[dict[str, Any]],
    app_pool: AppPool,
    world_client: ChatClient,
    task_client: ChatClient,
    ckpt_dir: Path,
    world_cache_dir: Path,
    funnel: _FunnelStats | None = None,
    balancer: DiversityBalancer | None = None,
    decision_gate: DecisionGate | None = None,
    allocator: Allocator | None = None,
) -> list[CompiledTaskSpec]:
    def _inc(k: str, d: int = 1) -> None:
        if funnel is not None:
            funnel.inc(k, d)

    _inc("worlds_attempted")
    w_seed = args.seed + world_idx * 101
    dom = pick_domain(allocator, domains, w_seed) if allocator is not None else sample_domain_entry(domains, w_seed)
    dom_cat = str(dom.get("category") or "")
    persona = sample_persona(w_seed, str(dom.get("domain_hint", "")), domain_category=dom_cat or None)
    target_n_apps = balancer.pick_native_app_count(w_seed, setting_kind=persona.setting_kind) if balancer is not None else 2
    target_n_apps = max(2, min(3, int(target_n_apps or 2)))
    use_fc = bool(blueprints) and dom_cat in {"ops_enterprise", "ops_logistics"} and ((world_idx / max(1, args.num_worlds)) < args.firecrawl_ratio)
    bp = pick_blueprint(w_seed, blueprints) if use_fc else None
    features = {
        "require_temporal_columns": True,
        "require_prose_embedded": world_idx % 2 == 0,
        "require_container_endpoint": True,
        "require_delete_endpoint": True,
        "require_search_and_date": True,
        "require_summary_detail_api": bool(getattr(args, "strict_contract", False)),
    }
    if should_require_blob_store(world_idx, float(getattr(args, "blob_store_fraction", 0.0))):
        features["require_blob_store"] = True
    world_id = f"{dom['domain_id']}_w{w_seed}"
    was_cached = load_cached_world(world_cache_dir, world_id) is not None
    t_w0 = time.monotonic()
    world_ir, borrowed = generate_world(
        world_client,
        seed=w_seed,
        domain_entry=dom,
        persona=persona,
        blueprint=bp,
        features=features,
        app_pool=app_pool,
        target_num_apps=target_n_apps,
        cache_dir=world_cache_dir,
        strict_contract=bool(getattr(args, "strict_contract", False)),
        dense_rows=bool(getattr(args, "dense_rows", False)),
        attach_companion_comms=should_require_companion_comms(
            world_idx, float(getattr(args, "companion_comms_fraction", 0.0))
        ),
    )
    if funnel is not None:
        funnel.add_time("world_compile_s", time.monotonic() - t_w0)
    _inc("worlds_compiled")
    if allocator is not None:
        allocator.record_pass("domain_category", dom_cat)
        allocator.record_pass("domain", str(dom["domain_id"]), within=dom_cat)
    if was_cached:
        _inc("worlds_cache_hits")
    native_apps = [a for a in world_ir.apps if a.name not in set(borrowed)] or list(world_ir.apps)
    if balancer is not None:
        balancer.record_world(persona.setting_kind, len(native_apps))

    coh_stats: dict[str, int] = {}
    slot_outcomes: list[dict[str, Any]] = []
    slot_weights = json.loads(args.slot_weights) if getattr(args, "slot_weights", None) else None
    t_c0 = time.monotonic()
    tasks = generate_coherent_tasks_for_world(
        task_client,
        world_ir,
        num_tasks=max(1, args.tasks_per_world),
        seed=w_seed,
        borrowed_distractors=borrowed,
        persona=persona,
        slot_weights=None if allocator is not None else slot_weights,
        decision_gate=decision_gate,
        stats=coh_stats,
        allocator=allocator,
        outcomes=slot_outcomes,
        slot_workers=args.slot_workers,
    )
    _write_json_atomic(
        ckpt_dir.parent / "slot_outcomes" / f"world_{world_idx:03d}_{world_ir.world_id}.json",
        {"world_id": world_ir.world_id, "slots": slot_outcomes},
    )
    if funnel is not None:
        funnel.add_time("coherent_gen_s", time.monotonic() - t_c0)
    for k_stat, v_stat in coh_stats.items():
        _inc(k_stat, v_stat)
    _inc("tasks_survived", len(tasks))
    if balancer is not None:
        for t in tasks:
            balancer.record_task(t)

    if tasks:
        _write_json_atomic(
            ckpt_dir / f"world_{world_idx:03d}_{world_ir.world_id}.json",
            {"world_idx": world_idx, "world_id": world_ir.world_id, "tasks": [t.model_dump() for t in tasks]},
        )
    return tasks


def _verify_halo_env_rows(rows: list[ArrowTaskRow]) -> dict[str, Any]:
    if not rows:
        return {"checked": 0, "passed": 0}
    env = AppWorldULSyntheticEnvironment(reward_tiers=load_reward_tiers(), max_turns=6)
    passed = 0
    for row in rows[:4]:
        ep_ids, steps = env.reset([row.prompt], [row.model_dump()])
        out = env.step(ep_ids, ['```python\napis.supervisor.complete_task(status="success")\n```'])
        if out and out[0].done and steps[0].trajectory is not None:
            passed += 1
        env.cleanup(ep_ids)
    return {"checked": min(4, len(rows)), "passed": passed}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    should_require_blob_store(0, args.blob_store_fraction)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "worlds"
    world_cache_dir = out_dir / "compiled_worlds"
    ledger_path = out_dir / "budget_ledger.json"
    jsonl_path = args.export_jsonl or (out_dir / "train.jsonl")
    trace_path = out_dir / "llm_traces.jsonl"

    ledger = load_budget_ledger(ledger_path, reset=args.reset_ledger)
    tracker: CallBudgetTracker = make_tracker_from_ledger(
        ledger,
        max_calls=args.max_calls,
        max_total_tokens=args.max_total_tokens,
        max_cost_usd=args.max_cost_usd,
    )
    sem = threading.Semaphore(max(2, args.world_workers * args.slot_workers))

    def _client(role: str) -> ChatClient:
        return ChatClient(
            role=role,
            provider=args.provider,
            model=args.model,
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            fallback_provider=args.fallback_provider,
            budget=tracker,
            trace_path=trace_path,
            concurrency_semaphore=sem,
            require_api_key=True,
        )

    domains = get_domains("train")
    blueprints = load_domain_blueprints()
    app_pool = AppPool(out_dir / "app_pool.json")
    all_tasks: list[CompiledTaskSpec] = []
    done_indices: set[int] = set()
    if args.resume and ckpt_dir.is_dir():
        for ck in sorted(ckpt_dir.glob("world_*.json")):
            data = json.loads(ck.read_text(encoding="utf-8"))
            done_indices.add(int(data.get("world_idx", -1)))
            for raw_t in data.get("tasks", []):
                t = CompiledTaskSpec.model_validate(raw_t)
                all_tasks.append(t)
                app_pool.register_world(t.world_ir)

    errors: list[str] = []
    funnel = _FunnelStats()
    t_gen_start = time.monotonic()
    balancer = DiversityBalancer()
    alloc_targets = load_allocation_targets(
        slot_weights=json.loads(args.slot_weights) if args.slot_weights else None
    )
    if args.strict_contract or args.simple_app_fraction is not None:
        alloc_targets = apply_strict_workflow_targets(
            alloc_targets,
            simple_app_fraction=0.28 if args.simple_app_fraction is None else args.simple_app_fraction,
        )
    allocator = Allocator(alloc_targets)
    if all_tasks:
        balancer.seed_from_tasks(all_tasks)
    try:
        w_cli, t_cli = _client("world_codegen"), _client("task_codegen")
        d_gate: DecisionGate | None = None
        if args.decision_gate:
            dg = DecisionGate(
                config_path=args.provider_config,
                secrets_dir=args.secrets_dir,
                budget=tracker,
                trace_path=trace_path,
                concurrency_semaphore=sem,
            )
            if dg.available:
                d_gate = dg
        todo = [i for i in range(args.num_worlds) if i not in done_indices]
        with ThreadPoolExecutor(max_workers=max(1, args.world_workers)) as wpool:
            futs = {
                wpool.submit(
                    _generate_one_world,
                    idx,
                    args=args,
                    domains=domains,
                    blueprints=blueprints,
                    app_pool=app_pool,
                    world_client=w_cli,
                    task_client=t_cli,
                    ckpt_dir=ckpt_dir,
                    world_cache_dir=world_cache_dir,
                    funnel=funnel,
                    balancer=balancer,
                    decision_gate=d_gate,
                    allocator=allocator,
                ): idx
                for idx in todo
            }
            for fut in as_completed(futs):
                try:
                    all_tasks.extend(fut.result())
                except BudgetExceededError as exc:
                    errors.append(str(exc))
                    break
                except Exception as exc:
                    errors.append(f"world_{futs[fut]}: {exc}")
    finally:
        export_arrow_jsonl(all_tasks, jsonl_path, include_oracle=False)
        rows = load_arrow_jsonl(jsonl_path)
        schema_keys = {tuple(sorted(r.model_dump().keys())) for r in rows}
        assert len(schema_keys) <= 1, f"Non-uniform ArrowTaskRow schema: {schema_keys}"
        halo_dry = _verify_halo_env_rows(rows) if args.verify_halo_env else {}
        audit = audit_dataset_diversity(all_tasks)
        audit["distribution_coverage"] = balancer.coverage_report(all_tasks)
        audit["halo_env_dry_run"] = halo_dry
        audit["allocation"] = allocator.report()
        stage_timings = {**funnel.timings_snapshot(), "total_wall_s": round(time.monotonic() - t_gen_start, 3)}
        audit["acceptance_funnel"] = funnel.snapshot()
        audit["stage_timings"] = stage_timings
        audit["budget"] = tracker.summary()
        audit["errors"] = errors
        _write_json_atomic(out_dir / "diversity_audit.json", audit)
        (out_dir / "diversity_summary.md").write_text(format_diversity_markdown(audit), encoding="utf-8")
        (out_dir / "sample_inspection.md").write_text(format_sample_inspection_markdown(all_tasks), encoding="utf-8")
        _write_json_atomic(ledger_path, {"cumulative": tracker.summary(), "acceptance_funnel": funnel.snapshot(), "stage_timings": stage_timings, "errors": errors})

    sys.stdout.write(
        json.dumps(
            {
                "tasks": len(all_tasks),
                "worlds": audit.get("total_worlds", 0),
                "jsonl": str(jsonl_path),
                "halo_env_dry_run": audit.get("halo_env_dry_run", {}),
                "acceptance_funnel": funnel.snapshot(),
                "stage_timings": stage_timings,
                "budget": tracker.summary(),
                "errors": errors,
            },
            indent=2,
        )
        + "\n"
    )
    return 0 if all_tasks else 1


if __name__ == "__main__":
    raise SystemExit(main())
