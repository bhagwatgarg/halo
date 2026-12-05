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

from projects.appworld_ul.compiler.proof_gate import run_proof_gate  # noqa: E402
from projects.appworld_ul.compiler.providers import BudgetExceededError, CallBudgetTracker  # noqa: E402
from projects.appworld_ul.compiler.runtime import export_arrow_jsonl, load_arrow_jsonl  # noqa: E402
from projects.appworld_ul.compiler.schema import ArrowTaskRow, CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.datagen.authoring import author_and_gate_task  # noqa: E402
from projects.appworld_ul.datagen.balancer import (  # noqa: E402
    DiversityBalancer,
    extract_discovery_mode,
    filter_action_kinds_for_archetype,
)
from projects.appworld_ul.datagen.diversity import (  # noqa: E402
    audit_dataset_diversity,
    format_diversity_markdown,
    format_sample_inspection_markdown,
)
from projects.appworld_ul.datagen.firecrawl import load_domain_blueprints, pick_blueprint  # noqa: E402
from projects.appworld_ul.datagen.personas import (  # noqa: E402
    sample_domain_entry,
    sample_persona,
    sample_target_category,
)
from projects.appworld_ul.datagen.perturb import (  # noqa: E402
    PerturbationConflictError,
    apply_perturbations,
    sample_op_combos,
    sample_op_combos_for_category,
    sample_op_combos_for_rounds,
)
from projects.appworld_ul.datagen.task_plan import (  # noqa: E402
    WorkflowCompileError,
    discover_cross_app_links,
    discover_hub_prose_links,
    generate_task_plan,
    sample_plan_specs,
)
from projects.appworld_ul.datagen.world_gen import AppPool, generate_world, get_domains  # noqa: E402
from projects.appworld_ul.halo_env import AppWorldULSyntheticEnvironment  # noqa: E402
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
    parser.add_argument("--world-workers", type=int, default=2)
    parser.add_argument("--slot-workers", type=int, default=2)
    parser.add_argument("--model", default=None, help="Optional LLM model override across generation roles.")
    parser.add_argument("--decision-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--firecrawl-ratio", type=float, default=0.4)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/appworld_ul_gen"))
    parser.add_argument("--export-jsonl", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-halo-env", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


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
            "task_plan_slots_attempted": 0,
            "task_plan_slots_compiled": 0,
            "fallback_slots_used": 0,
            "proof_gate_candidates_checked": 0,
            "proof_gate_candidates_passed": 0,
            "proof_gate_candidates_skipped": 0,
            "tasks_authored_attempted": 0,
            "tasks_survived": 0,
            "call_a_recovered_on_retry": 0,
        }

        self._timings: dict[str, float] = {
            "world_compile_s": 0.0,
            "task_planning_s": 0.0,
            "authoring_s": 0.0,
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
    plan_client: ChatClient,
    prose_client: ChatClient,
    decision_gate: DecisionGate | None,
    ckpt_dir: Path,
    funnel: _FunnelStats | None = None,
    balancer: DiversityBalancer | None = None,
) -> list[CompiledTaskSpec]:
    def _inc(k: str, d: int = 1) -> None:
        if funnel is not None:
            funnel.inc(k, d)

    _inc("worlds_attempted")
    w_seed = args.seed + world_idx * 101
    if balancer is not None:
        target_setting = balancer.pick_setting_kind(w_seed)
        dom = balancer.pick_domain(domains, w_seed, setting_kind=target_setting)
    else:
        dom = sample_domain_entry(domains, w_seed)
    dom_cat = str(dom.get("category") or "")
    persona = sample_persona(w_seed, str(dom.get("domain_hint", "")), domain_category=dom_cat or None)
    target_n_apps = balancer.pick_native_app_count(w_seed, setting_kind=persona.setting_kind) if balancer is not None else None
    use_fc = bool(blueprints) and dom_cat in {"ops_enterprise", "ops_logistics"} and ((world_idx / max(1, args.num_worlds)) < args.firecrawl_ratio)
    bp = pick_blueprint(w_seed, blueprints) if use_fc else None
    features = {
        "require_temporal_columns": True,
        "require_prose_embedded": (target_n_apps is None or target_n_apps >= 2) or (world_idx % 2 == 0),
        "require_container_endpoint": world_idx % 2 == 1 or args.num_worlds == 1,
        "require_search_and_date": True,
    }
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
    )
    if funnel is not None:
        funnel.add_time("world_compile_s", time.monotonic() - t_w0)
    _inc("worlds_compiled")
    native_apps = [a for a in world_ir.apps if a.name not in set(borrowed)] or list(world_ir.apps)
    has_cross_links = bool(discover_cross_app_links(world_ir, exclude_apps=borrowed, max_links=4))
    has_hub_prose = bool(discover_hub_prose_links(world_ir, exclude_apps=borrowed, max_links=4))
    if balancer is not None:
        balancer.record_world(dom_cat, persona.setting_kind, len(native_apps))
    avail_action_kinds = list(
        dict.fromkeys(
            e.kind
            for a in native_apps
            for e in a.endpoints
            if e.kind in ("update", "state_transition", "create", "delete", "collection_membership", "blob_store")
            and not (e.kind == "collection_membership" and e.membership_spec and e.membership_spec.action == "list")
            and not (e.kind == "blob_store" and e.blob_spec and e.blob_spec.action == "list_path")
        )
    )
    plan_specs = sample_plan_specs(
        world_ir,
        max(1, args.tasks_per_world),
        w_seed,
        exclude_apps=borrowed,
        balancer=balancer,
    )
    world_personas = persona.world_persona_variants(count=4, seed=w_seed)
    seen_plan_sigs: set[tuple[Any, ...]] = set()
    plan_sig_lock = threading.Lock()
    tasks: list[CompiledTaskSpec] = []

    def _plan_signature(bt: Any) -> tuple[Any, ...]:
        tp = bt.task_plan_ir
        mut_eps = tuple((s.app, s.endpoint) for s in tp.steps if s.op == "mutate")
        return (
            str(tp.archetype),
            str(tp.discovery_mode),
            tuple(tp.primary_apps),
            str(tp.target_table),
            str(tp.target_pk),
            mut_eps,
        )

    def _run_slot(slot_idx: int, arch: Any, tier: Any, mix_bucket: str, *, seed_override: int | None = None) -> list[CompiledTaskSpec]:
        _inc("task_plan_slots_attempted")
        s_seed = seed_override if seed_override is not None else (w_seed + slot_idx * 17)
        pref_action: str | None = None
        if arch != "W8_readonly_analytical_qa":
            compat_kinds = filter_action_kinds_for_archetype(str(arch), avail_action_kinds)
            if arch == "W6_container_lifecycle":
                pref_action = balancer.pick_action_kind(compat_kinds, s_seed, archetype=str(arch)) if (balancer is not None and compat_kinds) else (compat_kinds[0] if compat_kinds else None)
            elif balancer is not None and compat_kinds:
                pref_action = balancer.pick_action_kind(compat_kinds, s_seed, archetype=str(arch))
        inc_sup = bool(
            balancer is not None
            and arch != "W8_readonly_analytical_qa"
            and (
                balancer.needs_supervisor_details()
                or balancer.should_include_supervisor_lookup(persona.setting_kind, s_seed)
            )
        )
        picked_topo: Any = (
            balancer.pick_app_topology(len(native_apps), has_cross_links, str(arch), s_seed)
            if balancer is not None
            else None
        )
        picked_discovery: Any = (
            balancer.pick_discovery_mode(
                native_app_count=len(native_apps),
                has_hub_prose_links=has_hub_prose,
                app_topology=picked_topo,
                archetype=str(arch),
                seed=s_seed + 13,
            )
            if balancer is not None
            else "direct_named"
        )
        eff_tier = "multi_app_write" if picked_topo == "two_app_write" else tier
        if picked_topo:
            _inc(f"topology_attempted_{picked_topo}")
        _inc(f"discovery_attempted_{picked_discovery}")
        t_p0 = time.monotonic()
        base_task = generate_task_plan(
            plan_client,
            world_ir,
            archetype=arch,
            complexity_tier=eff_tier,
            seed=s_seed,
            exclude_apps=borrowed,
            preferred_action_kind=pref_action,
            include_supervisor_lookup=inc_sup,
            app_topology=picked_topo,
            discovery_mode=picked_discovery,
        )
        if funnel is not None:
            funnel.add_time("task_planning_s", time.monotonic() - t_p0)
        sig = _plan_signature(base_task)
        with plan_sig_lock:
            if sig in seen_plan_sigs:
                _inc("duplicate_base_plans_skipped")
                return []
            seen_plan_sigs.add(sig)
        _inc("task_plan_slots_compiled")
        if picked_topo:
            _inc(f"topology_compiled_{picked_topo}")
        _inc(f"discovery_compiled_{extract_discovery_mode(base_task)}")
        if borrowed:
            base_task.world_ir = world_ir
        # Strictly at most 1 task per unique compiled base workflow plan.
        built: list[CompiledTaskSpec] = []
        q_seed = s_seed
        t_cat = (
            balancer.pick_category(q_seed, readonly=base_task.verifier.expect_zero_mutations)
            if balancer is not None
            else sample_target_category(q_seed, readonly=base_task.verifier.expect_zero_mutations)
        )
        if balancer is not None:
            target_rounds = balancer.pick_interaction_rounds(base_task, q_seed)
            candidates = (
                sample_op_combos_for_rounds(base_task, target_rounds, q_seed, target_category=t_cat)
                + sample_op_combos_for_category(base_task, t_cat, q_seed)
            )
        else:
            candidates = sample_op_combos_for_category(base_task, t_cat, q_seed) + sample_op_combos(base_task, q_seed, mix_bucket=mix_bucket)
        for op_i, ops in enumerate(candidates):
            try:
                cand = apply_perturbations(base_task, ops, seed=q_seed + op_i * 7)
            except PerturbationConflictError:
                continue
            _inc("proof_gate_candidates_checked")
            if not run_proof_gate(cand).passed:
                _inc("proof_gate_candidates_skipped")
                continue
            _inc("proof_gate_candidates_passed")
            built.append(cand)
            break
        surviving: list[CompiledTaskSpec] = []
        base_variant = world_personas[slot_idx % len(world_personas)]
        for raw_task in built[:1]:
            if borrowed:
                raw_task = raw_task.model_copy(update={"borrowed_distractors": borrowed})
            _inc("tasks_authored_attempted")
            auth_stats: dict[str, int] = {}
            t_a0 = time.monotonic()
            authored, _ = author_and_gate_task(
                raw_task,
                llm_client=prose_client,
                persona=base_variant,
                decision_gate=decision_gate,
                stats=auth_stats,
            )
            if funnel is not None:
                funnel.add_time("authoring_s", time.monotonic() - t_a0)
            if auth_stats.get("call_a_recovered_on_retry"):
                _inc("call_a_recovered_on_retry", auth_stats["call_a_recovered_on_retry"])
            if authored is not None:
                _inc("tasks_survived")
                if balancer is not None:
                    balancer.record_task(authored)
                surviving.append(authored)
        return surviving

    with ThreadPoolExecutor(max_workers=max(1, args.slot_workers)) as pool:
        futs = [pool.submit(_run_slot, idx, arch, tier, bucket) for idx, (arch, tier, bucket) in enumerate(plan_specs)]
        for fut in as_completed(futs):
            try:
                tasks.extend(fut.result())
            except (WorkflowCompileError, PerturbationConflictError):
                continue
            except BudgetExceededError:
                break

    # Up to 3 sequential fallback TaskPlan slots on the already-compiled world if under target tasks_per_world.
    for fb_i in range(3):
        if len(tasks) >= args.tasks_per_world:
            break
        fb_seed = w_seed + 503 + fb_i * 37
        fb_specs = sample_plan_specs(world_ir, 1, fb_seed, exclude_apps=borrowed, balancer=balancer)
        if not fb_specs:
            break
        fb_arch, fb_tier, fb_bucket = fb_specs[0]
        _inc("fallback_slots_used")
        try:
            tasks.extend(_run_slot(len(plan_specs) + fb_i, fb_arch, fb_tier, fb_bucket, seed_override=fb_seed))
        except (WorkflowCompileError, PerturbationConflictError):
            continue
        except BudgetExceededError:
            break

    tasks = tasks[: args.tasks_per_world]
    if tasks:
        _write_json_atomic(
            ckpt_dir / f"world_{world_idx:03d}_{world_ir.world_id}.json",
            {"world_idx": world_idx, "world_id": world_ir.world_id, "tasks": [t.model_dump() for t in tasks]},
        )
    return tasks


def _verify_halo_env_rows(rows: list[ArrowTaskRow]) -> dict[str, Any]:
    if not rows:
        return {"checked": 0, "passed": 0}
    env = AppWorldULSyntheticEnvironment(max_turns=6)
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
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "worlds"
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

    decision_gate = (
        DecisionGate(
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            budget=tracker,
            trace_path=trace_path,
            concurrency_semaphore=sem,
        )
        if args.decision_gate
        else None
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
    if all_tasks:
        balancer.seed_from_tasks(all_tasks)
    try:
        w_cli, p_cli, pr_cli = _client("world_codegen"), _client("task_codegen"), _client("prose_gen")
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
                    plan_client=p_cli,
                    prose_client=pr_cli,
                    decision_gate=decision_gate,
                    ckpt_dir=ckpt_dir,
                    funnel=funnel,
                    balancer=balancer,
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
