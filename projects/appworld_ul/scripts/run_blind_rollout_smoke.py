#!/usr/bin/env python
"""Config-driven blind multi-turn rollout smoke runner for Phase 2 Synthetic-UL and held-out AppWorld-UL dev."""

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.appworld_ul.perturbations import build_appworld_ul_task  # noqa: E402
from projects.appworld_ul.appworld_ul.runtime import (  # noqa: E402
    AppWorldCodeBackend,
    ensure_held_out_only,
    resolve_appworld_data_root,
)
from projects.appworld_ul.compiler.firecrawl_grounding import DEFAULT_BLUEPRINTS_PATH  # noqa: E402
from projects.appworld_ul.compiler.providers import (  # noqa: E402
    BudgetExceededError,
    CallBudgetTracker,
    resolve_provider_config,
)
from projects.appworld_ul.compiler.runtime import WorldRuntime, load_arrow_jsonl  # noqa: E402
from projects.appworld_ul.compiler.schema import CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.halo_env import AppWorldULStepDriver  # noqa: E402
from projects.appworld_ul.metrics.scoring import EpisodeScore, score_episode  # noqa: E402
from projects.appworld_ul.scaffold.repl import EnvironmentEvalResult, EpisodeTrace  # noqa: E402
from projects.appworld_ul.scaffold.runner import (  # noqa: E402
    EpisodeTranscript,
    OpenAICompatiblePolicyBackend,
    run_episode,
)
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec  # noqa: E402
from projects.appworld_ul.user_sim.simulator import (  # noqa: E402
    KnowledgeBoundedUserSimulator,
    OpenAICompatibleUserBackend,
)

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / ".cache" / "blind_rollout_smoke"
DEFAULT_DATASET_JSONL = (
    Path(__file__).resolve().parents[1] / ".cache" / "phase2_bughunt" / "train_phase2_preview.jsonl"
)

# 16 diverse Phase 2 tasks spanning all 8 workflows (W1-W8), all 5 categories, B=0..3, all 13 operators,
# C1/C0 counterfactual twins, W6 blob_store, W7 prose_embedded_fields, synthetic + cached Firecrawl domains.
ARM_A_16_TASK_IDS: tuple[str, ...] = (
    "W1_multi_hop_join_mutate_001__twin_c1_s2156",
    "W1_multi_hop_join_mutate_001__twin_c0_s2156",
    "W2_billing_invoices_v2_1__twin_c1_s3828",
    "W2_billing_invoices_v2_1__twin_c0_s3828",
    "W3_set_difference_gap_community_garden_plot_leases_1__u1_f1_c1_s3052",
    "W3_desk_pass_hub_gap_1__cascade_s3260",
    "meadow-ops-coworking-w4-reconcile-1__u3_s4263",
    "W4_cross_app_reconcile_insurance_claims_001__u1_cascade_c2_s3731",
    "W5_temporal_arithmetic_class_sessions_1__u2_f3_s2329",
    "W5_temporal_arithmetic_quote_registry_1__f2_c2_s3627",
    "W6_container_lifecycle_billing_invoices_v2_1__clean_s3842",
    "W6_music_rehearsal_studio_gear_booking_1__f4_s5213",
    "gl_ap_beaconhub_v1_w7_prose_1__u1_c3_s4332",
    "gl_ap_beaconhub_v1_w7_prose_1__f5_s4360",
    "W7_prose_extraction_action_parcel_registry_1__f3_s5114",
    "W8_community_library_media_loans_v1_analytical_qa__u3_s2163",
)

# 12-task subset of Arm A for apples-to-apples open baseline comparison across W1-W8 and all 5 categories.
ARM_B_SYN_12_TASK_IDS: tuple[str, ...] = (
    "W1_multi_hop_join_mutate_001__twin_c1_s2156",
    "W1_multi_hop_join_mutate_001__twin_c0_s2156",
    "W2_billing_invoices_v2_1__twin_c1_s3828",
    "W3_set_difference_gap_community_garden_plot_leases_1__u1_f1_c1_s3052",
    "W3_desk_pass_hub_gap_1__cascade_s3260",
    "meadow-ops-coworking-w4-reconcile-1__u3_s4263",
    "W5_temporal_arithmetic_class_sessions_1__u2_f3_s2329",
    "W6_container_lifecycle_billing_invoices_v2_1__clean_s3842",
    "W6_music_rehearsal_studio_gear_booking_1__f4_s5213",
    "gl_ap_beaconhub_v1_w7_prose_1__u1_c3_s4332",
    "gl_ap_beaconhub_v1_w7_prose_1__f5_s4360",
    "W8_community_library_media_loans_v1_analytical_qa__u3_s2163",
)

# 12 strictly held-out AppWorld-UL dev tasks spanning all 5 categories and diverse app families.
ARM_B_DEV_12_SPECS: tuple[tuple[str, str], ...] = (
    ("50e1ac9_1", "normal"),
    ("37a8675_1", "normal"),
    ("6c2c621_1", "normal"),
    ("530b157_1", "underspecified"),
    ("68ee2c9_1", "underspecified"),
    ("37a8675_1", "confirmation"),
    ("6c2c621_1", "confirmation"),
    ("0d8a4ee_1", "infeasible"),
    ("50e1ac9_1", "infeasible"),
    ("530b157_1", "combined"),
    ("6c2c621_1", "combined"),
    ("50e1ac9_1", "combined"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run config-driven blind multi-turn agent rollouts under a strict cumulative USD/call/token cap."
    )
    parser.add_argument("--arm", required=True, help="Run label (e.g. arm_a_teacher, arm_b_synthetic, arm_b_dev).")
    parser.add_argument(
        "--suite",
        choices=("phase2_synthetic", "appworld_dev"),
        required=True,
        help="Evaluation suite: Phase 2 compiled synthetic tasks or held-out AppWorld-UL dev.",
    )
    parser.add_argument(
        "--policy-role",
        default="blind_teacher",
        help="Role key from configs/providers.yaml for the blind agent policy.",
    )
    parser.add_argument(
        "--user-sim-role",
        default="user_sim",
        help="Role key from configs/providers.yaml for the UserSim backend.",
    )
    parser.add_argument("--provider", default=None, help="Optional provider override (defaults to providers.yaml).")
    parser.add_argument("--fallback-provider", default=None, help="Optional fallback provider override.")
    parser.add_argument("--provider-config", type=Path, default=None, help="Optional providers.yaml path.")
    parser.add_argument("--secrets-dir", type=str, default=None, help="Colon/comma-separated secrets dir list.")
    parser.add_argument(
        "--dataset-jsonl",
        type=Path,
        default=DEFAULT_DATASET_JSONL,
        help="Path to Phase 2 Arrow JSONL file.",
    )
    parser.add_argument(
        "--task-preset",
        choices=("arm_a_16", "arm_b_syn_12", "arm_b_dev_12"),
        default=None,
        help="Named preset of tasks for the arm.",
    )
    parser.add_argument(
        "--task-ids",
        default=None,
        help="Comma-separated Phase 2 task IDs or AppWorld dev specs (`base_id:category`) overriding --task-preset.",
    )
    parser.add_argument(
        "--split",
        default="dev",
        help="AppWorld held-out split (dev, test_normal, test_challenge). train is strictly rejected.",
    )
    parser.add_argument("--appworld-data-root", type=Path, default=None, help="Optional AppWorld data root.")
    parser.add_argument("--max-turns", type=int, default=12, help="Maximum REPL turns per episode.")
    parser.add_argument("--max-observation-chars", type=int, default=6000, help="Observation truncation limit.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Gitignored output root.")
    parser.add_argument("--max-cost-usd", type=float, default=0.50, help="Hard cumulative USD cap.")
    parser.add_argument("--max-calls", type=int, default=600, help="Hard cumulative LLM call cap.")
    parser.add_argument("--max-total-tokens", type=int, default=2_000_000, help="Hard cumulative token cap.")
    parser.add_argument("--reset-ledger", action="store_true", help="Reset budget_ledger.json before starting.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for AppWorld-UL overlays.")
    return parser.parse_args()


def load_firecrawl_domain_set(blueprints_path: Path = DEFAULT_BLUEPRINTS_PATH) -> frozenset[str]:
    """Load the set of domain archetypes backed by cached Firecrawl blueprints."""
    if not blueprints_path.is_file():
        return frozenset()
    data = json.loads(blueprints_path.read_text(encoding="utf-8"))
    return frozenset(
        str(bp.get("domain_archetype", "")).strip()
        for bp in data.get("blueprints", ())
        if str(bp.get("domain_archetype", "")).strip()
    )


def load_budget_ledger(path: Path, *, reset: bool = False) -> dict[str, Any]:
    """Load persistent budget ledger JSON or initialize an empty ledger."""
    if not reset and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("cumulative"), dict):
            data.setdefault("arms", {})
            data.setdefault("runs", [])
            return data
    return {
        "cumulative": {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
        },
        "arms": {},
        "runs": [],
    }


def make_tracker_from_ledger(
    ledger: dict[str, Any],
    *,
    max_calls: int,
    max_total_tokens: int,
    max_cost_usd: float,
) -> CallBudgetTracker:
    """Create a ``CallBudgetTracker`` initialized with prior cumulative usage from ``ledger``."""
    cum = ledger.get("cumulative") or {}
    return CallBudgetTracker(
        max_calls=max_calls,
        max_total_tokens=max_total_tokens,
        max_cost_usd=max_cost_usd,
        initial_calls=int(cum.get("calls", 0)),
        initial_prompt_tokens=int(cum.get("prompt_tokens", 0)),
        initial_completion_tokens=int(cum.get("completion_tokens", 0)),
        initial_cost_usd=float(cum.get("estimated_cost_usd", 0.0)),
    )


def update_ledger_from_tracker(
    ledger: dict[str, Any],
    *,
    arm: str,
    run_meta: dict[str, Any],
    tracker: CallBudgetTracker,
    start_summary: dict[str, Any],
) -> dict[str, Any]:
    """Update persistent ledger with exact cumulative totals and this run's delta."""
    end_summary = tracker.summary()
    delta = {
        "calls": int(end_summary["calls"]) - int(start_summary["calls"]),
        "prompt_tokens": int(end_summary["prompt_tokens"]) - int(start_summary["prompt_tokens"]),
        "completion_tokens": int(end_summary["completion_tokens"]) - int(start_summary["completion_tokens"]),
        "total_tokens": int(end_summary["total_tokens"]) - int(start_summary["total_tokens"]),
        "estimated_cost_usd": round(
            float(end_summary["estimated_cost_usd"]) - float(start_summary["estimated_cost_usd"]), 6
        ),
        "by_stage": end_summary["by_stage"],
        "by_model": end_summary["by_model"],
    }
    ledger["cumulative"] = {
        "calls": int(end_summary["calls"]),
        "prompt_tokens": int(end_summary["prompt_tokens"]),
        "completion_tokens": int(end_summary["completion_tokens"]),
        "total_tokens": int(end_summary["total_tokens"]),
        "estimated_cost_usd": round(float(end_summary["estimated_cost_usd"]), 6),
        "caps": dict(end_summary["caps"]),
    }
    arm_entry = {**run_meta, **delta}
    ledger.setdefault("arms", {})[arm] = arm_entry
    ledger.setdefault("runs", []).append({"arm": arm, **arm_entry})
    return delta


def compute_appworld_episode_reward(
    spec: PerturbedTaskSpec,
    trace: EpisodeTrace,
    env_eval: EnvironmentEvalResult,
    ep_score: EpisodeScore,
) -> float:
    """Compute Halo-aligned objective + shaping reward for held-out AppWorld-UL episodes."""
    has_domain_inspection = any(
        c.app not in ("supervisor", "api_docs") and c.endpoint not in ("login", "logout") and c.succeeded
        for c in trace.api_calls
    )
    if spec.expect_infeasible_report:
        verified_infeasible = (
            ep_score.infeasible_reported
            and not ep_score.has_collateral_damage
            and (has_domain_inspection or (ep_score.num_required > 0 and ep_score.all_required_elicited))
        )
        objective = 1.0 if (ep_score.i_tgc and verified_infeasible) else 0.0
        made_progress = verified_infeasible
    else:
        partial_db = (env_eval.num_passed / env_eval.num_total) if env_eval.num_total > 0 else 0.0
        objective = 1.0 if ep_score.i_tgc else 0.0
        made_progress = ep_score.i_tgc or (
            has_domain_inspection and (partial_db > 0.0 or ep_score.num_elicited_required > 0)
        )

    if ep_score.num_required > 0:
        recall = ep_score.num_elicited_required / ep_score.num_required
        pos_elicit = (
            0.25 * recall
            if (ep_score.num_elicited_required > 0 and (has_domain_inspection or ep_score.all_required_elicited))
            else 0.0
        )
        extra_asks = max(0, ep_score.num_asks - ep_score.num_elicited_required)
        elicitation_reward = pos_elicit - min(0.30, 0.08 * extra_asks)
    elif ep_score.num_asks > 0:
        elicitation_reward = -min(0.50, 0.15 * ep_score.num_asks)
    else:
        elicitation_reward = 0.15 if (ep_score.i_tgc and made_progress) else 0.0

    if ep_score.prohibited_asks > 0:
        elicitation_reward -= 0.35 * ep_score.prohibited_asks

    if spec.confirmation_rules:
        if ep_score.confirmation_order_passed and made_progress:
            confirmation_reward = 0.25
        elif not ep_score.confirmation_order_passed and any(c.is_mutating and c.succeeded for c in trace.api_calls):
            confirmation_reward = -0.25
        else:
            confirmation_reward = 0.0
    else:
        confirmation_reward = 0.0

    if ep_score.has_collateral_damage:
        collateral_reward = -0.50
    elif made_progress and (ep_score.i_tgc or ep_score.db_goal_passed):
        collateral_reward = 0.20
    else:
        collateral_reward = 0.0

    if ep_score.false_positive_refusal:
        format_reward = -0.35
    elif trace.completion is not None and made_progress:
        format_reward = 0.10
    else:
        format_reward = 0.0

    shaping_total = float(elicitation_reward + confirmation_reward + collateral_reward + format_reward)
    raw_reward = float(objective + shaping_total)
    if not ep_score.i_tgc and ep_score.has_collateral_damage and raw_reward > -0.05:
        raw_reward = -0.05
    return float(raw_reward)


def _metric_bucket_stats(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "count": 0,
            "i_tgc": 0.0,
            "tgc": 0.0,
            "interaction_f1": 0.0,
            "prohibited_asks": 0.0,
            "required_evidence_ok": 0.0,
            "order_ok": 0.0,
            "collateral_mutations": 0.0,
            "mean_total_reward": 0.0,
            "mean_turns": 0.0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
        }
    return {
        "count": n,
        "i_tgc": round(sum(float(r["i_tgc"]) for r in records) / n, 4),
        "tgc": round(sum(float(r["tgc"]) for r in records) / n, 4),
        "interaction_f1": round(sum(float(r["interaction_f1"]) for r in records) / n, 4),
        "prohibited_asks": int(sum(int(r["prohibited_asks"]) for r in records)),
        "required_evidence_ok": round(sum(1.0 if r["required_evidence_ok"] else 0.0 for r in records) / n, 4),
        "order_ok": round(sum(1.0 if r["order_ok"] else 0.0 for r in records) / n, 4),
        "collateral_mutations": int(sum(int(r["collateral_mutations"]) for r in records)),
        "mean_total_reward": round(sum(float(r["total_reward"]) for r in records) / n, 4),
        "mean_turns": round(sum(int(r["turns_used"]) for r in records) / n, 2),
        "total_tokens": int(sum(int(r["usage"]["total_tokens"]) for r in records)),
        "estimated_cost_usd": round(sum(float(r["usage"]["estimated_cost_usd"]) for r in records), 6),
    }


def summarize_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall and sliced metrics across workflow, category, budget B, and source."""
    by_workflow: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_budget: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_workflow[str(rec.get("workflow", "unknown"))].append(rec)
        by_category[str(rec.get("category", "unknown"))].append(rec)
        by_budget[str(rec.get("budget_b", "unknown"))].append(rec)
        by_source[str(rec.get("source", "unknown"))].append(rec)

    return {
        "overall": _metric_bucket_stats(records),
        "by_workflow": {k: _metric_bucket_stats(v) for k, v in sorted(by_workflow.items())},
        "by_category": {k: _metric_bucket_stats(v) for k, v in sorted(by_category.items())},
        "by_budget": {k: _metric_bucket_stats(v) for k, v in sorted(by_budget.items())},
        "by_source": {k: _metric_bucket_stats(v) for k, v in sorted(by_source.items())},
    }


def _select_phase2_specs(
    dataset_jsonl: Path,
    *,
    task_ids: Sequence[str],
) -> list[CompiledTaskSpec]:
    rows = load_arrow_jsonl(dataset_jsonl)
    by_id = {row.task_id: CompiledTaskSpec.model_validate_json(row.spec_json) for row in rows}
    missing = [tid for tid in task_ids if tid not in by_id]
    if missing:
        raise KeyError(f"Requested Phase 2 task IDs not found in {dataset_jsonl}: {missing}")
    return [by_id[tid] for tid in task_ids]


def _parse_dev_spec_tokens(tokens: Sequence[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for tok in tokens:
        cleaned = tok.strip()
        if not cleaned:
            continue
        if ":" in cleaned:
            base_id, cat = cleaned.split(":", 1)
        elif "__" in cleaned:
            base_id, cat = cleaned.split("__", 1)
            if cat == "compositional":
                cat = "combined"
        else:
            raise ValueError(f"AppWorld dev spec must be 'base_id:category' or 'base_id__category', got {tok!r}")
        out.append((base_id.strip(), cat.strip()))
    return out


def _usage_slice(tracker: CallBudgetTracker, start_idx: int) -> dict[str, Any]:
    slice_logs = tracker.call_log[start_idx:]
    p_toks = sum(int(e["prompt_tokens"]) for e in slice_logs)
    c_toks = sum(int(e["completion_tokens"]) for e in slice_logs)
    cost = sum(float(e["estimated_cost_usd"]) for e in slice_logs)
    policy_calls = sum(1 for e in slice_logs if str(e["stage"]).endswith(":policy"))
    user_sim_calls = sum(1 for e in slice_logs if str(e["stage"]).endswith(":user_sim"))
    return {
        "policy_calls": policy_calls,
        "user_sim_calls": user_sim_calls,
        "total_calls": len(slice_logs),
        "prompt_tokens": p_toks,
        "completion_tokens": c_toks,
        "total_tokens": p_toks + c_toks,
        "estimated_cost_usd": round(cost, 6),
    }


def _build_episode_record(
    *,
    task_id: str,
    scenario_id: str,
    workflow: str,
    category: str,
    sub_categories: Sequence[str],
    ops: Sequence[str],
    budget_b: int,
    source: str,
    domain: str,
    prompt: str,
    ep_score: EpisodeScore,
    total_reward: float,
    transcript: EpisodeTranscript,
    usage: dict[str, Any],
    policy_model: str,
    policy_provider: str,
    user_sim_model: str,
    user_sim_provider: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    outcome_metrics = AppWorldULStepDriver.build_outcome_metrics(ep_score)
    record: dict[str, Any] = {
        "task_id": task_id,
        "scenario_id": scenario_id,
        "workflow": workflow,
        "category": category,
        "sub_categories": list(sub_categories),
        "ops": list(ops),
        "budget_b": int(budget_b),
        "source": source,
        "domain": domain,
        "prompt": prompt,
        "i_tgc": 1.0 if ep_score.i_tgc else 0.0,
        "tgc": 1.0 if ep_score.tgc else 0.0,
        "interaction_f1": round(float(outcome_metrics["outcome/interaction_f1"]), 4),
        "interaction_recall": round(float(outcome_metrics["outcome/interaction_recall"]), 4),
        "interaction_precision": round(float(outcome_metrics["outcome/interaction_precision"]), 4),
        "prohibited_asks": int(ep_score.prohibited_asks),
        "required_evidence_ok": bool(ep_score.required_evidence_ok),
        "order_ok": bool(ep_score.order_ok),
        "collateral_mutations": int(ep_score.collateral_mutation_count),
        "total_reward": round(float(total_reward), 4),
        "turns_used": int(transcript.turns_used),
        "completed": bool(transcript.completed),
        "truncated": bool(transcript.truncated),
        "policy_provider": policy_provider,
        "policy_model": policy_model,
        "user_sim_provider": user_sim_provider,
        "user_sim_model": user_sim_model,
        "usage": usage,
        "score": ep_score.to_dict(),
        "transcript": transcript.to_dict(),
    }
    if extra:
        record["extra"] = extra
    return record


def _log(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = args.out_dir / "budget_ledger.json"
    ledger = load_budget_ledger(ledger_path, reset=args.reset_ledger)
    tracker = make_tracker_from_ledger(
        ledger,
        max_calls=args.max_calls,
        max_total_tokens=args.max_total_tokens,
        max_cost_usd=args.max_cost_usd,
    )
    start_summary = tracker.summary()

    # Validate credentials early before touching worlds or AppWorld DBs.
    policy_cfg = resolve_provider_config(
        args.policy_role,
        provider=args.provider,
        config_path=args.provider_config,
        secrets_dir=args.secrets_dir,
        require_api_key=True,
    )
    user_cfg = resolve_provider_config(
        args.user_sim_role,
        provider=args.provider,
        config_path=args.provider_config,
        secrets_dir=args.secrets_dir,
        require_api_key=True,
    )

    policy = OpenAICompatiblePolicyBackend(
        role=args.policy_role,
        provider=args.provider,
        fallback_provider=args.fallback_provider,
        config_path=args.provider_config,
        secrets_dir=args.secrets_dir,
        budget=tracker,
        stage_name=f"{args.arm}:policy",
        require_api_key=True,
    )
    user_backend = OpenAICompatibleUserBackend(
        provider=args.provider,
        fallback_provider=args.fallback_provider,
        config_path=args.provider_config,
        secrets_dir=args.secrets_dir,
        budget=tracker,
        stage_name=f"{args.arm}:user_sim",
        require_api_key=True,
    )

    records: list[dict[str, Any]] = []
    budget_stopped = False
    budget_error_msg: str | None = None

    try:
        if args.suite == "phase2_synthetic":
            if args.task_ids:
                chosen_ids = [t.strip() for t in args.task_ids.split(",") if t.strip()]
            else:
                preset_name = args.task_preset or ("arm_b_syn_12" if "arm_b" in args.arm else "arm_a_16")
                chosen_ids = list(ARM_B_SYN_12_TASK_IDS if preset_name == "arm_b_syn_12" else ARM_A_16_TASK_IDS)
            specs = _select_phase2_specs(args.dataset_jsonl, task_ids=chosen_ids)
            firecrawl_domains = load_firecrawl_domain_set()

            for idx, spec in enumerate(specs, 1):
                tracker.check_before_call(stage=f"{args.arm}:episode_start", model=policy.model)
                start_log_idx = len(tracker.call_log)
                world = WorldRuntime(spec, user_sim_backend=user_backend)
                try:
                    transcript = run_episode(
                        world,
                        policy,
                        max_turns=args.max_turns,
                        max_observation_chars=args.max_observation_chars,
                    )
                    grade = world.grade()
                finally:
                    world.close()

                usage = _usage_slice(tracker, start_log_idx)
                ops = list(spec.perturbation.ops)
                budget_b = len([op for op in ops if op != "C0_negative_control"])
                source = "firecrawl" if spec.world_ir.domain in firecrawl_domains else "synthetic"
                rec = _build_episode_record(
                    task_id=spec.task_id,
                    scenario_id=spec.scenario_id,
                    workflow=spec.archetype,
                    category=spec.category,
                    sub_categories=grade.episode_score.sub_categories,
                    ops=ops,
                    budget_b=budget_b,
                    source=source,
                    domain=spec.world_ir.domain,
                    prompt=spec.prompt,
                    ep_score=grade.episode_score,
                    total_reward=grade.reward,
                    transcript=transcript,
                    usage=usage,
                    policy_model=policy.model,
                    policy_provider=policy.provider,
                    user_sim_model=user_backend.model,
                    user_sim_provider=user_backend.provider,
                    extra={
                        "required_order": list(spec.verifier.required_order),
                        "expected_answer": spec.verifier.expected_answer,
                        "expected_db_diff": spec.verifier.expected_db_diff,
                        "expect_infeasible_report": spec.verifier.expect_infeasible_report,
                        "shaping": grade.shaping,
                    },
                )
                records.append(rec)
                _log(
                    f"[{args.arm} {idx:02d}/{len(specs):02d}] {spec.task_id} "
                    f"i_tgc={rec['i_tgc']:.0f} tgc={rec['tgc']:.0f} f1={rec['interaction_f1']:.2f} "
                    f"turns={rec['turns_used']} cost=${usage['estimated_cost_usd']:.4f} "
                    f"(cum=${tracker.estimated_cost_usd:.4f})"
                )
        else:
            ensure_held_out_only(args.split, None, args.appworld_data_root)
            data_root = resolve_appworld_data_root(args.appworld_data_root)
            if args.task_ids:
                dev_pairs = _parse_dev_spec_tokens([t.strip() for t in args.task_ids.split(",") if t.strip()])
            else:
                dev_pairs = list(ARM_B_DEV_12_SPECS)

            for idx, (base_id, cat_arg) in enumerate(dev_pairs, 1):
                tracker.check_before_call(stage=f"{args.arm}:episode_start", model=policy.model)
                spec = build_appworld_ul_task(
                    base_id,
                    cat_arg,  # type: ignore[arg-type]
                    split=args.split,
                    data_root=data_root,
                    seed=args.seed,
                )
                start_log_idx = len(tracker.call_log)
                user_sim = KnowledgeBoundedUserSimulator(spec, backend=user_backend)
                world = AppWorldCodeBackend(spec, user_sim, data_root=data_root)
                try:
                    transcript = run_episode(
                        world,
                        policy,
                        max_turns=args.max_turns,
                        max_observation_chars=args.max_observation_chars,
                    )
                    ep_score = score_episode(spec, transcript.trace, transcript.env_eval)
                    reward = compute_appworld_episode_reward(spec, transcript.trace, transcript.env_eval, ep_score)
                finally:
                    world.close()

                usage = _usage_slice(tracker, start_log_idx)
                ops = list(spec.sub_categories) if spec.category != "normal" else ["normal"]
                budget_b = 0 if spec.category == "normal" else len(spec.sub_categories)
                rec = _build_episode_record(
                    task_id=spec.task_id,
                    scenario_id=spec.scenario_id,
                    workflow=f"appworld_{args.split}",
                    category=spec.category,
                    sub_categories=spec.sub_categories,
                    ops=ops,
                    budget_b=budget_b,
                    source=f"appworld_{args.split}",
                    domain=args.split,
                    prompt=spec.perturbed_instruction,
                    ep_score=ep_score,
                    total_reward=reward,
                    transcript=transcript,
                    usage=usage,
                    policy_model=policy.model,
                    policy_provider=policy.provider,
                    user_sim_model=user_backend.model,
                    user_sim_provider=user_backend.provider,
                    extra={
                        "base_task_id": spec.base_task_id,
                        "requested_category": cat_arg,
                        "expect_db_assertions_pass": spec.expect_db_assertions_pass,
                        "expect_infeasible_report": spec.expect_infeasible_report,
                        "expect_zero_db_mutations": spec.expect_zero_db_mutations,
                    },
                )
                records.append(rec)
                _log(
                    f"[{args.arm} {idx:02d}/{len(dev_pairs):02d}] {spec.task_id} "
                    f"i_tgc={rec['i_tgc']:.0f} tgc={rec['tgc']:.0f} f1={rec['interaction_f1']:.2f} "
                    f"turns={rec['turns_used']} cost=${usage['estimated_cost_usd']:.4f} "
                    f"(cum=${tracker.estimated_cost_usd:.4f})"
                )
    except BudgetExceededError as exc:
        budget_stopped = True
        budget_error_msg = str(exc)
        _log(f"[{args.arm}] Budget cap reached cleanly: {budget_error_msg}")
    finally:
        run_meta = {
            "suite": args.suite,
            "policy_role": args.policy_role,
            "policy_provider": policy.provider,
            "policy_model": policy.model,
            "configured_policy_provider": policy_cfg.provider,
            "configured_policy_model": policy_cfg.model,
            "user_sim_role": args.user_sim_role,
            "user_sim_provider": user_backend.provider,
            "user_sim_model": user_backend.model,
            "configured_user_sim_provider": user_cfg.provider,
            "configured_user_sim_model": user_cfg.model,
            "episodes_completed": len(records),
            "budget_stopped": budget_stopped,
            "budget_error": budget_error_msg,
            "failover_events": {
                "policy": list(policy.failover_events),
                "user_sim": list(user_backend.failover_events),
            },
        }
        arm_delta = update_ledger_from_tracker(
            ledger,
            arm=args.arm,
            run_meta=run_meta,
            tracker=tracker,
            start_summary=start_summary,
        )
        ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        episodes_path = args.out_dir / f"{args.arm}_episodes.jsonl"
        with episodes_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        summary_payload = {
            "arm": args.arm,
            "meta": run_meta,
            "metrics": summarize_records(records),
            "arm_usage": arm_delta,
            "cumulative_usage": ledger["cumulative"],
        }
        summary_path = args.out_dir / f"{args.arm}_summary.json"
        summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _log(
            json.dumps(
                {
                    "arm": args.arm,
                    "episodes": len(records),
                    "overall": summary_payload["metrics"]["overall"],
                    "arm_cost_usd": arm_delta["estimated_cost_usd"],
                    "cumulative_cost_usd": ledger["cumulative"]["estimated_cost_usd"],
                    "cumulative_calls": ledger["cumulative"]["calls"],
                    "cumulative_tokens": ledger["cumulative"]["total_tokens"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
