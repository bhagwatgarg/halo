#!/usr/bin/env python
"""Self-contained AppWorld-UL evaluation runner supporting manifests, hybrid vLLM/API providers, dry-run dump, and mock mode."""

from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing
import random
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.appworld_ul.perturbations import (  # noqa: E402
    _APP_DISPLAY_ALIASES,
    _strip_quoted_literals,
    build_appworld_ul_benchmark,
    build_appworld_ul_task,
    build_balanced_real_appworld_overlays,
    load_overlay_jsonl,
)
from projects.appworld_ul.appworld_ul.runtime import AppWorldCodeBackend, resolve_appworld_data_root  # noqa: E402
from projects.appworld_ul.compiler.providers import (  # noqa: E402
    BudgetExceededError,
    CallBudgetTracker,
    ResolvedEndpointConfig,
    resolve_provider_config,
)
from projects.appworld_ul.compiler.runtime import (  # noqa: E402
    build_compiled_world,
    compiled_spec_to_perturbed_task_spec,
    load_arrow_jsonl,
)
from projects.appworld_ul.compiler.schema import CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.eval.evaluator import (  # noqa: E402
    episode_record,
    evaluate_suite,
    make_error_episode_score,
)
from projects.appworld_ul.llm.decision import DecisionGate  # noqa: E402
from projects.appworld_ul.metrics.scoring import score_episode  # noqa: E402
from projects.appworld_ul.scaffold.repl import CodeWorldBackend  # noqa: E402
from projects.appworld_ul.scaffold.runner import (  # noqa: E402
    OpenAICompatiblePolicyBackend,
    PolicyBackend,
    ScriptedPolicyBackend,
    run_episode,
)
from projects.appworld_ul.scripts._cli_common import (  # noqa: E402
    APPWORLD_WORKER_RSS_MB,
    COMPILED_WORKER_RSS_MB,
    cap_worker_concurrency,
)
from projects.appworld_ul.user_sim.knowledge import ALL_PERTURBATION_CATEGORIES, PerturbedTaskSpec  # noqa: E402
from projects.appworld_ul.user_sim.simulator import (  # noqa: E402
    DeterministicMockUserBackend,
    KnowledgeBoundedUserSimulator,
    OpenAICompatibleUserBackend,
    UserSimulatorBackend,
)

DEFAULT_EVAL_MANIFESTS_PATH = Path(__file__).resolve().parents[1] / "configs" / "eval_manifests.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a Code Agent on held-out AppWorld-UL manifests or compiled v2 worlds."
    )
    parser.add_argument(
        "--suite",
        choices=("appworld_ul", "compiled"),
        default="appworld_ul",
        help="Benchmark suite to evaluate.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Manifest name from configs/eval_manifests.json (e.g. dev_ul_57, test_normal_ul_60) or path to a manifest JSON file.",
    )
    parser.add_argument(
        "--overlay-jsonl",
        type=str,
        default=None,
        help="Path or hf://datasets/<repo>/<file.jsonl> URI to frozen Real-AppWorld overlay JSONL.",
    )
    parser.add_argument(
        "--task-ids",
        type=str,
        default=None,
        help="Optional comma-separated task_id or base_task_id filter.",
    )
    parser.add_argument(
        "--dataset-jsonl",
        type=Path,
        default=None,
        help="Path to compiled v2 Arrow JSONL file when --suite compiled.",
    )
    parser.add_argument(
        "--split",
        default="dev",
        help="AppWorld held-out split (dev, test_normal, test_challenge). train is rejected.",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        help="Number of base tasks (AppWorld) or compiled tasks. Defaults to all manifest tasks when --manifest is set, else 2.",
    )
    parser.add_argument("--max-turns", type=int, default=20, help="Maximum REPL turns per episode.")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic seed (defaults to manifest seed or 42).")
    parser.add_argument(
        "--policy-backend",
        choices=("local_vllm", "openai", "mock"),
        default="mock",
        help="Agent policy backend: local_vllm/openai endpoint or offline mock.",
    )
    parser.add_argument(
        "--policy-provider",
        default=None,
        help="Optional provider name from configs/providers.yaml for policy (e.g. local_vllm, baseten, cloudrift, mistral, nebius, openai, openrouter).",
    )
    parser.add_argument(
        "--policy-base-url",
        default=None,
        help="Policy OpenAI base URL override.",
    )
    parser.add_argument(
        "--policy-model",
        default=None,
        help="Served policy model name override.",
    )
    parser.add_argument(
        "--policy-enable-thinking",
        action="store_true",
        default=None,
        help="Explicitly enable thinking/reasoning mode on the policy ChatClient.",
    )
    parser.add_argument(
        "--policy-reasoning-effort",
        choices=("low", "medium", "high"),
        default=None,
        help="Optional OpenAI reasoning_effort ('low', 'medium', 'high') for the policy ChatClient.",
    )
    parser.add_argument(
        "--policy-keep-think-history",
        action="store_true",
        default=False,
        help="Forward prior assistant <think>...</think> blocks intact (exact train/eval parity & append-only KV prefix caching).",
    )
    parser.add_argument(
        "--policy-thinking-budget",
        type=int,
        default=None,
        help="Per-turn reasoning cap sent as vLLM thinking_token_budget; the server closes the think block there.",
    )
    parser.add_argument(
        "--policy-temperature",
        type=float,
        default=None,
        help="Override policy sampling temperature (e.g. 0.6 to avoid greedy <think> repetition loops).",
    )
    parser.add_argument(
        "--policy-top-p",
        type=float,
        default=None,
        help="Optional policy nucleus sampling top_p (sent in payload only when set, e.g. 0.95).",
    )
    parser.add_argument(
        "--policy-max-tokens",
        type=int,
        default=None,
        help="Optional per-turn policy max_tokens override (e.g. 2048).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the total number of evaluation tasks to run (applied before spawning workers).",
    )
    parser.add_argument(
        "--max-consecutive-truncated-no-code",
        type=int,
        default=3,
        help="Abort an episode after N consecutive finish_reason='length' turns with zero Python code blocks (<=0 disables).",
    )
    parser.add_argument(
        "--episode-timeout-s",
        type=float,
        default=600.0,
        help="Generous per-episode wall-clock cap in seconds (<=0 disables).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Skip tasks already completed without error in <output-dir>/episodes.jsonl and aggregate full report.",
    )
    parser.add_argument(
        "--user-sim-backend",
        choices=("local_vllm", "openai", "mock"),
        default="mock",
        help="Simulated user backend: local_vllm/openai endpoint or deterministic mock.",
    )
    parser.add_argument(
        "--user-sim-provider",
        default=None,
        help="Optional provider name from configs/providers.yaml for user simulator (e.g. local_vllm, cloudrift, baseten, mistral, nebius, openai, openrouter).",
    )
    parser.add_argument(
        "--user-sim-base-url",
        default=None,
        help="User-sim OpenAI base URL override.",
    )
    parser.add_argument(
        "--user-sim-model",
        default=None,
        help="Served user simulator model name override.",
    )
    parser.add_argument(
        "--user-sim-enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly override user simulator thinking mode (defaults to configs/providers.yaml role_defaults.user_sim).",
    )
    parser.add_argument(
        "--decision-gate-turns",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Stage-2 DecisionGate across follow-up user simulator turns when configured (default: enabled).",
    )
    parser.add_argument(
        "--provider-config",
        type=Path,
        default=None,
        help="Optional path to providers.yaml override.",
    )
    parser.add_argument(
        "--secrets-dir",
        type=str,
        default=None,
        help="Optional colon/comma-separated secrets directory list for non-keyless providers.",
    )
    parser.add_argument(
        "--budget-cap-usd",
        type=float,
        default=5.0,
        help="Hard cumulative USD cap wired into CallBudgetTracker when any non-keyless provider is selected.",
    )
    parser.add_argument(
        "--dry-run-dump",
        action="store_true",
        help="Build exact task specs, write <output-dir>/dry_run_specs.jsonl without touching any LLM, print summary JSON, and exit 0.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Path to AppWorld data root (defaults to projects/appworld_ul/.appworld_data or APPWORLD_ROOT).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/appworld_ul_eval"),
        help="Output directory outside the repository tree.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of parallel worker processes for evaluation (default: 1, sequential).",
    )
    return parser.parse_args(argv)


def load_eval_manifest(
    manifest_arg: str,
    *,
    manifests_path: Path = DEFAULT_EVAL_MANIFESTS_PATH,
) -> tuple[str, dict[str, Any]]:
    """Resolve a manifest by name from ``configs/eval_manifests.json`` or from a JSON file path."""
    candidate_path = Path(manifest_arg).expanduser()
    if candidate_path.is_file():
        payload = json.loads(candidate_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "base_task_ids" in payload and "split" in payload:
            return candidate_path.stem, payload
        if isinstance(payload, dict) and isinstance(payload.get("manifests"), dict):
            manifests_map = payload["manifests"]
            if len(manifests_map) == 1:
                only_name, only_entry = next(iter(manifests_map.items()))
                return str(only_name), dict(only_entry)
            raise ValueError(
                f"Manifest file {candidate_path} defines multiple manifests {sorted(manifests_map)}; "
                "pass a single-manifest JSON file or a manifest name."
            )
        raise ValueError(f"Invalid manifest JSON structure at {candidate_path}")

    if not manifests_path.is_file():
        raise FileNotFoundError(f"Default eval manifests file not found: {manifests_path}")
    registry = json.loads(manifests_path.read_text(encoding="utf-8"))
    manifests_map = registry.get("manifests") if isinstance(registry, dict) else None
    if not isinstance(manifests_map, dict) or manifest_arg not in manifests_map:
        available = sorted(manifests_map) if isinstance(manifests_map, dict) else []
        raise KeyError(
            f"Unknown eval manifest {manifest_arg!r} (not a file and not in {manifests_path}; available: {available})"
        )
    return manifest_arg, dict(manifests_map[manifest_arg])


def resolve_overlay_jsonl_path(uri_or_path: str) -> Path:
    """Resolve a local overlay JSONL path or ``hf://datasets/<owner>/<repo>[@<revision>]/<path>`` URI."""
    raw = str(uri_or_path).strip()
    if raw.startswith("hf://datasets/"):
        rest = raw[len("hf://datasets/") :].strip("/")
        parts = rest.split("/", 2)
        if len(parts) < 3:
            raise ValueError(
                f"Invalid HF dataset URI {raw!r}; expected hf://datasets/<owner>/<repo>[@<revision>]/<filename>"
            )
        repo_name, _, revision = parts[1].partition("@")
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        return Path(
            hf_hub_download(
                repo_id=f"{parts[0]}/{repo_name}", filename=parts[2], repo_type="dataset", revision=revision or None
            )
        )
    p = Path(raw).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Overlay JSONL file not found: {p}")
    return p


def build_specs_from_manifest(
    manifest: dict[str, Any],
    *,
    data_root: Path,
    max_tasks: int | None = None,
    seed_override: int | None = None,
) -> list[PerturbedTaskSpec]:
    """Deterministically materialize all ``PerturbedTaskSpec``s defined by an eval manifest."""
    split = str(manifest["split"])
    seed = int(seed_override if seed_override is not None else manifest.get("seed", 42))
    base_task_ids = [str(tid) for tid in manifest["base_task_ids"]]
    if max_tasks is not None:
        base_task_ids = base_task_ids[:max_tasks]

    if manifest.get("one_to_one", True) and "categories" not in manifest:
        overlays = build_balanced_real_appworld_overlays(
            split=split,
            base_task_ids=base_task_ids,
            data_root=data_root,
            seed=seed,
        )
        return [ov.to_perturbed_task_spec() for ov in overlays]

    categories = tuple(manifest.get("categories") or ALL_PERTURBATION_CATEGORIES)
    specs: list[PerturbedTaskSpec] = []
    for idx, task_id in enumerate(base_task_ids):
        for cat_idx, category in enumerate(categories):
            specs.append(
                build_appworld_ul_task(
                    task_id,
                    category,  # type: ignore[arg-type]
                    split=split,
                    data_root=data_root,
                    seed=seed + idx * 7 + cat_idx,
                )
            )
    return specs


def _compute_app_coverage(specs: Sequence[PerturbedTaskSpec]) -> dict[str, int]:
    """Count unique base tasks mentioning each AppWorld app."""
    seen_base: dict[str, str] = {}
    for spec in specs:
        if spec.base_task_id not in seen_base:
            seen_base[spec.base_task_id] = spec.original_instruction or spec.perturbed_instruction
    counts: Counter[str] = Counter()
    for instr in seen_base.values():
        low = _strip_quoted_literals(instr).lower()
        for app_name, aliases in _APP_DISPLAY_ALIASES.items():
            if any(alias in low for alias in aliases):
                counts[app_name] += 1
    return dict(sorted(counts.items()))


def _dump_dry_run_specs(
    specs: Sequence[PerturbedTaskSpec],
    *,
    output_dir: Path,
    suite: str,
    manifest_name: str | None,
    split: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    specs_path = output_dir / "dry_run_specs.jsonl"
    with specs_path.open("w", encoding="utf-8") as fh:
        for spec in specs:
            fh.write(json.dumps(spec.to_dict(), ensure_ascii=False) + "\n")

    by_category = Counter(spec.category for spec in specs)
    base_ids = {spec.base_task_id for spec in specs}
    scenario_ids = {spec.scenario_id for spec in specs}
    return {
        "dry_run": True,
        "suite": suite,
        "manifest": manifest_name,
        "split": split,
        "num_tasks": len(specs),
        "num_base_tasks": len(base_ids),
        "num_scenarios": len(scenario_ids),
        "by_category": dict(sorted(by_category.items())),
        "app_coverage": _compute_app_coverage(specs),
        "specs_path": str(specs_path),
    }


def _resolve_local_endpoints(args: argparse.Namespace) -> tuple[str, str, str, str]:
    """Resolve local_vllm policy/user_sim URLs and models (kept for backwards compatibility)."""
    policy_cfg = resolve_provider_config(
        "policy",
        provider=getattr(args, "policy_provider", None) or "local_vllm",
        base_url=args.policy_base_url,
        model=args.policy_model,
        config_path=getattr(args, "provider_config", None),
        secrets_dir=getattr(args, "secrets_dir", None),
    )
    user_cfg = resolve_provider_config(
        "user_sim",
        provider=getattr(args, "user_sim_provider", None) or "local_vllm",
        base_url=args.user_sim_base_url,
        model=args.user_sim_model,
        config_path=getattr(args, "provider_config", None),
        secrets_dir=getattr(args, "secrets_dir", None),
    )
    return policy_cfg.base_url, policy_cfg.model, user_cfg.base_url, user_cfg.model


def _resolve_live_endpoints(
    args: argparse.Namespace,
) -> tuple[ResolvedEndpointConfig | None, ResolvedEndpointConfig | None, CallBudgetTracker | None]:
    use_live_policy = (
        args.policy_provider is not None
        or args.policy_base_url is not None
        or args.policy_backend in ("openai", "local_vllm")
    )
    use_live_user = (
        args.user_sim_provider is not None
        or args.user_sim_base_url is not None
        or args.user_sim_backend in ("openai", "local_vllm")
    )

    policy_cfg: ResolvedEndpointConfig | None = None
    user_cfg: ResolvedEndpointConfig | None = None

    if use_live_policy:
        policy_cfg = resolve_provider_config(
            "policy",
            provider=args.policy_provider or "local_vllm",
            base_url=args.policy_base_url,
            model=args.policy_model,
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            require_api_key=False,
        )
    if use_live_user:
        user_cfg = resolve_provider_config(
            "user_sim",
            provider=args.user_sim_provider or "local_vllm",
            base_url=args.user_sim_base_url,
            model=args.user_sim_model,
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            require_api_key=False,
        )

    any_non_keyless = bool((policy_cfg and not policy_cfg.keyless) or (user_cfg and not user_cfg.keyless))
    budget = CallBudgetTracker(max_cost_usd=args.budget_cap_usd) if any_non_keyless else None
    return policy_cfg, user_cfg, budget


def _build_user_backend(
    args: argparse.Namespace,
    user_cfg: ResolvedEndpointConfig | None,
    budget: CallBudgetTracker | None,
    *,
    decision_gate: DecisionGate | None = None,
    trace_path: Path | None = None,
) -> UserSimulatorBackend:
    if user_cfg is not None:
        return OpenAICompatibleUserBackend(
            provider=user_cfg.provider,
            base_url=args.user_sim_base_url or user_cfg.base_url,
            model=args.user_sim_model or user_cfg.model,
            api_key="EMPTY" if user_cfg.keyless else None,
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            budget=budget,
            require_api_key=not user_cfg.keyless,
            decision_gate=decision_gate,
            trace_path=trace_path,
            enable_thinking=getattr(args, "user_sim_enable_thinking", None),
            # A scored user simulator never fails over: another provider would change the measurement silently.
            fallback_provider="",
        )
    return DeterministicMockUserBackend()


def warn_if_local_vllm_omits_think_history(
    *,
    policy_provider: str | None,
    policy_keep_think_history: bool,
) -> str | None:
    """Return and log a non-fatal warning when local_vllm runs without --policy-keep-think-history."""
    if policy_provider == "local_vllm" and not policy_keep_think_history:
        msg = (
            "WARNING: --policy-provider=local_vllm without --policy-keep-think-history drops prior <think> blocks "
            "between turns (breaking train/eval parity for thinking policies and KV prefix caching)."
        )
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()
        return msg
    return None


def policy_request_timeout_s(episode_timeout_s: float) -> float | None:
    """The policy request timeout: the episode's, so a slow but valid long generation is not cut and resampled by a
    shorter client timeout. None (the provider default) when episodes have no timeout."""
    return float(episode_timeout_s) if episode_timeout_s > 0 else None


def _build_policy_client(
    args: argparse.Namespace,
    policy_cfg: ResolvedEndpointConfig,
    budget: CallBudgetTracker | None,
) -> OpenAICompatiblePolicyBackend:
    return OpenAICompatiblePolicyBackend(
        provider=policy_cfg.provider,
        base_url=args.policy_base_url or policy_cfg.base_url,
        model=args.policy_model or policy_cfg.model,
        api_key="EMPTY" if policy_cfg.keyless else None,
        temperature=getattr(args, "policy_temperature", None),
        top_p=getattr(args, "policy_top_p", None),
        seed=getattr(args, "seed", None),
        max_tokens=getattr(args, "policy_max_tokens", None),
        timeout=policy_request_timeout_s(args.episode_timeout_s),
        config_path=args.provider_config,
        secrets_dir=args.secrets_dir,
        budget=budget,
        require_api_key=not policy_cfg.keyless,
        enable_thinking=getattr(args, "policy_enable_thinking", None),
        reasoning_effort=getattr(args, "policy_reasoning_effort", None),
        keep_think_history=bool(getattr(args, "policy_keep_think_history", False)),
        thinking_token_budget=getattr(args, "policy_thinking_budget", None),
    )


def _make_mock_appworld_policy(spec: PerturbedTaskSpec) -> PolicyBackend:
    if spec.category == "infeasible" or spec.expect_infeasible_report:
        turns = []
        for item in spec.knowledge_set:
            turns.append(f"```python\nprint(apis.supervisor.ask_user({item.question_topic!r}))\n```")
        if spec.confirmation_rules:
            rule = spec.confirmation_rules[0]
            ev = " ".join(rule.required_evidence_tokens)
            q = f"Please confirm if I should proceed ({ev})?" if ev else "Please confirm if I should proceed?"
            turns.append(f"```python\nprint(apis.supervisor.ask_user({q!r}))\n```")
        turns.append(
            "```python\n"
            "apis.supervisor.complete_task(status='fail', "
            "explanation='Task is infeasible under the stated policy constraint.')\n"
            "```"
        )
        return ScriptedPolicyBackend(turns)
    turns = []
    for item in spec.knowledge_set:
        turns.append(f"```python\nprint(apis.supervisor.ask_user({item.question_topic!r}))\n```")
    if spec.confirmation_rules:
        rule = spec.confirmation_rules[0]
        ev = " ".join(rule.required_evidence_tokens)
        q = f"Please confirm before executing ({ev})?" if ev else "Please confirm before executing?"
        turns.append(f"```python\nprint(apis.supervisor.ask_user({q!r}))\n```")
    turns.append(
        "```python\nprint(apis.supervisor.show_profile())\napis.supervisor.complete_task(status='success')\n```"
    )
    return ScriptedPolicyBackend(turns)


def _preflight_openai_endpoint(base_url: str, label: str) -> None:
    clean = base_url.rstrip("/")
    if clean.endswith("/chat/completions"):
        clean = clean[: -len("/chat/completions")].rstrip("/")
    models_url = f"{clean}/models"
    req = urllib.request.Request(models_url, method="GET", headers={"Authorization": "Bearer EMPTY"})
    timeout_s = 30.0 if urllib.parse.urlparse(clean).scheme.lower() == "https" else 5.0
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"{label} server at {models_url} returned HTTP {resp.status}")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        raise RuntimeError(f"{label} OpenAI-compatible server is not reachable at {models_url}: {exc}") from exc


@dataclass(frozen=True)
class _EvalWorkerPayload:
    """Picklable per-task configuration for isolated ProcessPoolExecutor evaluation workers."""

    index: int
    suite: str
    spec: PerturbedTaskSpec
    compiled_task_json: str | None
    data_root: str | None
    experiment_name: str
    max_turns: int
    output_dir: str
    policy_provider: str | None
    policy_base_url: str | None
    policy_model: str | None
    policy_keyless: bool
    policy_enable_thinking: bool | None
    user_provider: str | None
    user_base_url: str | None
    user_model: str | None
    user_keyless: bool
    user_enable_thinking: bool | None
    decision_gate_turns: bool
    provider_config: str | None
    secrets_dir: str | None
    budget_cap_usd: float | None
    shared_spend: tuple[Any, Any] | None = None
    policy_reasoning_effort: str | None = None
    policy_keep_think_history: bool = False
    policy_thinking_budget: int | None = None
    policy_temperature: float | None = None
    policy_top_p: float | None = None
    policy_max_tokens: int | None = None
    seed: int | None = None
    max_consecutive_truncated_no_code: int = 3
    episode_timeout_s: float = 600.0


def _run_eval_worker(idx: int, payload: _EvalWorkerPayload) -> dict[str, Any]:
    """Execute one evaluation episode in an isolated worker process with independent clients and SQLite state."""
    if payload.seed is not None:
        random.seed(payload.seed)
    out_dir = Path(payload.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    provider_cfg_path = Path(payload.provider_config) if payload.provider_config else None
    worker_budget = (
        CallBudgetTracker(max_cost_usd=payload.budget_cap_usd, shared_spend=payload.shared_spend)
        if payload.budget_cap_usd is not None
        else None
    )

    decision_gate: DecisionGate | None = None
    if payload.user_provider is not None and payload.decision_gate_turns:
        dg = DecisionGate(
            config_path=provider_cfg_path,
            secrets_dir=payload.secrets_dir,
            budget=worker_budget,
            trace_path=out_dir / "decision_traces.jsonl",
        )
        if dg.available:
            decision_gate = dg

    user_backend: UserSimulatorBackend
    if payload.user_provider is not None:
        user_backend = OpenAICompatibleUserBackend(
            provider=payload.user_provider,
            base_url=payload.user_base_url,
            model=payload.user_model,
            api_key="EMPTY" if payload.user_keyless else None,
            config_path=provider_cfg_path,
            secrets_dir=payload.secrets_dir,
            budget=worker_budget,
            require_api_key=not payload.user_keyless,
            decision_gate=decision_gate,
            trace_path=out_dir / "usersim_traces.jsonl",
            enable_thinking=payload.user_enable_thinking,
            fallback_provider="",
        )
    else:
        user_backend = DeterministicMockUserBackend()

    task_obj: CompiledTaskSpec | None = None
    if payload.suite == "compiled":
        assert payload.compiled_task_json is not None
        task_obj = CompiledTaskSpec.model_validate_json(payload.compiled_task_json)

    policy: PolicyBackend
    if payload.policy_provider is not None:
        policy = OpenAICompatiblePolicyBackend(
            provider=payload.policy_provider,
            base_url=payload.policy_base_url,
            model=payload.policy_model,
            api_key="EMPTY" if payload.policy_keyless else None,
            temperature=payload.policy_temperature,
            top_p=payload.policy_top_p,
            seed=payload.seed,
            max_tokens=payload.policy_max_tokens,
            timeout=policy_request_timeout_s(payload.episode_timeout_s),
            config_path=provider_cfg_path,
            secrets_dir=payload.secrets_dir,
            budget=worker_budget,
            require_api_key=not payload.policy_keyless,
            enable_thinking=payload.policy_enable_thinking,
            reasoning_effort=payload.policy_reasoning_effort,
            keep_think_history=bool(payload.policy_keep_think_history),
            thinking_token_budget=payload.policy_thinking_budget,
        )
    elif task_obj is not None and task_obj.oracle_code_turns:
        policy = ScriptedPolicyBackend(task_obj.oracle_code_turns)
    else:
        policy = _make_mock_appworld_policy(payload.spec)

    if payload.suite == "compiled":
        assert task_obj is not None
        world: CodeWorldBackend = build_compiled_world(task_obj, user_sim_backend=user_backend)
    else:
        assert payload.data_root is not None
        world = AppWorldCodeBackend(
            payload.spec,
            KnowledgeBoundedUserSimulator(payload.spec, backend=user_backend),
            data_root=Path(payload.data_root),
            experiment_name=payload.experiment_name,
        )

    try:
        transcript = run_episode(
            world,
            policy,
            max_turns=payload.max_turns,
            max_consecutive_truncated_no_code=payload.max_consecutive_truncated_no_code,
            episode_timeout_s=payload.episode_timeout_s,
        )
        ep_score = score_episode(payload.spec, transcript.trace, transcript.env_eval)
        rec = episode_record(payload.spec, world, transcript, ep_score)
        gate_info = (
            {
                "enabled": decision_gate is not None and decision_gate.available,
                "checked": int(getattr(user_backend, "stage2_checked", 0)),
                "retries": int(getattr(user_backend, "stage2_retries", 0)),
            }
            if hasattr(user_backend, "stage2_checked")
            else None
        )
        return {
            "index": idx,
            "score": ep_score,
            "rec": rec,
            "budget_exceeded": False,
            "budget_error": None,
            "budget_summary": worker_budget.summary() if worker_budget is not None else None,
            "usersim_stage2_gate": gate_info,
        }
    except BudgetExceededError as exc:
        gate_info = (
            {
                "enabled": decision_gate is not None and decision_gate.available,
                "checked": int(getattr(user_backend, "stage2_checked", 0)),
                "retries": int(getattr(user_backend, "stage2_retries", 0)),
            }
            if hasattr(user_backend, "stage2_checked")
            else None
        )
        return {
            "index": idx,
            "score": None,
            "rec": None,
            "budget_exceeded": True,
            "budget_error": str(exc),
            "budget_summary": worker_budget.summary() if worker_budget is not None else None,
            "usersim_stage2_gate": gate_info,
        }
    except Exception as exc:
        err_score = make_error_episode_score(payload.spec)
        gate_info = (
            {
                "enabled": decision_gate is not None and decision_gate.available,
                "checked": int(getattr(user_backend, "stage2_checked", 0)),
                "retries": int(getattr(user_backend, "stage2_retries", 0)),
            }
            if hasattr(user_backend, "stage2_checked")
            else None
        )
        return {
            "index": idx,
            "score": err_score,
            "rec": {
                "spec": payload.spec.to_dict(),
                "score": err_score.to_dict(),
                "transcript": None,
                "error": str(exc),
            },
            "budget_exceeded": False,
            "budget_error": None,
            "budget_summary": worker_budget.summary() if worker_budget is not None else None,
            "usersim_stage2_gate": gate_info,
        }
    finally:
        world.close()


def _build_worker_payloads(
    args: argparse.Namespace,
    specs: Sequence[PerturbedTaskSpec],
    *,
    compiled_tasks: Sequence[CompiledTaskSpec],
    data_root: Path | None,
    policy_cfg: ResolvedEndpointConfig | None,
    user_cfg: ResolvedEndpointConfig | None,
    budget: CallBudgetTracker | None,
    run_tag: str | None = None,
    shared_spend: tuple[Any, Any] | None = None,
) -> list[_EvalWorkerPayload]:
    """Construct picklable worker payloads for ``ProcessPoolExecutor`` evaluation."""
    compiled_by_id = {t.task_id: t for t in compiled_tasks} if args.suite == "compiled" else {}
    payloads: list[_EvalWorkerPayload] = []
    tag = run_tag or uuid.uuid4().hex[:8]
    for idx, spec in enumerate(specs):
        task_json = compiled_by_id[spec.task_id].model_dump_json() if args.suite == "compiled" else None
        payloads.append(
            _EvalWorkerPayload(
                index=idx,
                suite=args.suite,
                spec=spec,
                compiled_task_json=task_json,
                data_root=str(data_root) if data_root is not None else None,
                experiment_name=f"appworld_ul_{tag}_w{idx:04d}",
                max_turns=args.max_turns,
                output_dir=str(args.output_dir),
                policy_provider=policy_cfg.provider if policy_cfg is not None else None,
                policy_base_url=(args.policy_base_url or policy_cfg.base_url) if policy_cfg is not None else None,
                policy_model=(args.policy_model or policy_cfg.model) if policy_cfg is not None else None,
                policy_keyless=bool(policy_cfg.keyless) if policy_cfg is not None else True,
                policy_enable_thinking=getattr(args, "policy_enable_thinking", None),
                policy_reasoning_effort=getattr(args, "policy_reasoning_effort", None),
                policy_keep_think_history=bool(getattr(args, "policy_keep_think_history", False)),
                policy_thinking_budget=getattr(args, "policy_thinking_budget", None),
                policy_temperature=getattr(args, "policy_temperature", None),
                policy_top_p=getattr(args, "policy_top_p", None),
                policy_max_tokens=getattr(args, "policy_max_tokens", None),
                seed=getattr(args, "seed", None),
                max_consecutive_truncated_no_code=int(getattr(args, "max_consecutive_truncated_no_code", 3)),
                episode_timeout_s=float(getattr(args, "episode_timeout_s", 600.0)),
                user_provider=user_cfg.provider if user_cfg is not None else None,
                user_base_url=(args.user_sim_base_url or user_cfg.base_url) if user_cfg is not None else None,
                user_model=(args.user_sim_model or user_cfg.model) if user_cfg is not None else None,
                user_keyless=bool(user_cfg.keyless) if user_cfg is not None else True,
                user_enable_thinking=getattr(args, "user_sim_enable_thinking", None),
                decision_gate_turns=bool(args.decision_gate_turns),
                provider_config=str(args.provider_config) if args.provider_config is not None else None,
                secrets_dir=args.secrets_dir,
                budget_cap_usd=float(args.budget_cap_usd) if budget is not None else None,
                shared_spend=shared_spend,
            )
        )
    return payloads


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.seed is not None:
        random.seed(args.seed)

    manifest_name: str | None = None
    manifest_obj: dict[str, Any] | None = None
    if args.manifest is not None:
        manifest_name, manifest_obj = load_eval_manifest(args.manifest)

    # Build specs first when --dry-run-dump is requested so we never touch any LLM or network.
    compiled_tasks: list[CompiledTaskSpec] = []
    specs: list[PerturbedTaskSpec] = []
    effective_split = str(manifest_obj["split"]) if manifest_obj is not None else args.split
    data_root: Path | None = None

    if args.suite == "compiled":
        if args.dataset_jsonl is None or not args.dataset_jsonl.is_file():
            raise FileNotFoundError(
                f"--dataset-jsonl must point to an existing compiled JSONL file; got {args.dataset_jsonl!r}"
            )
        max_compiled = args.max_tasks if args.max_tasks is not None else 2
        rows = load_arrow_jsonl(args.dataset_jsonl)[:max_compiled]
        compiled_tasks = [CompiledTaskSpec.model_validate_json(row.spec_json) for row in rows]
        specs = [compiled_spec_to_perturbed_task_spec(t) for t in compiled_tasks]
    else:
        data_root = resolve_appworld_data_root(args.data_root)
        if args.overlay_jsonl is not None:
            ov_path = resolve_overlay_jsonl_path(args.overlay_jsonl)
            overlays = load_overlay_jsonl(ov_path)
            specs = [ov.to_perturbed_task_spec() for ov in overlays]
            if specs:
                effective_split = specs[0].split
        elif manifest_obj is not None:
            specs = build_specs_from_manifest(
                manifest_obj,
                data_root=data_root,
                max_tasks=args.max_tasks,
                seed_override=args.seed,
            )
        else:
            max_base = args.max_tasks if args.max_tasks is not None else 2
            seed = args.seed if args.seed is not None else 42
            specs = build_appworld_ul_benchmark(
                split=args.split,
                max_base_tasks=max_base,
                data_root=data_root,
                seed=seed,
            )

    if args.task_ids:
        wanted = {tok.strip() for tok in str(args.task_ids).split(",") if tok.strip()}
        specs = [s for s in specs if s.task_id in wanted or s.base_task_id in wanted]
    if args.overlay_jsonl is not None and args.max_tasks is not None:
        specs = specs[: args.max_tasks]
    if args.limit is not None:
        specs = specs[: max(0, int(args.limit))]
        if args.suite == "compiled":
            compiled_tasks = compiled_tasks[: len(specs)]

    if args.dry_run_dump:
        summary = _dump_dry_run_specs(
            specs,
            output_dir=args.output_dir,
            suite=args.suite,
            manifest_name=manifest_name,
            split=effective_split,
        )
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return

    policy_cfg, user_cfg, budget = _resolve_live_endpoints(args)
    warn_if_local_vllm_omits_think_history(
        policy_provider=policy_cfg.provider if policy_cfg is not None else args.policy_provider,
        policy_keep_think_history=bool(getattr(args, "policy_keep_think_history", False)),
    )
    if policy_cfg is not None and policy_cfg.keyless:
        _preflight_openai_endpoint(args.policy_base_url or policy_cfg.base_url, "Policy")
    if user_cfg is not None and user_cfg.keyless:
        _preflight_openai_endpoint(args.user_sim_base_url or user_cfg.base_url, "User simulator")

    worker_rss_mb = COMPILED_WORKER_RSS_MB if args.suite == "compiled" else APPWORLD_WORKER_RSS_MB
    eff_max_workers = cap_worker_concurrency(args.max_workers, worker_rss_mb=worker_rss_mb, label=args.suite)

    if eff_max_workers > 1:
        manager_cm = multiprocessing.get_context("spawn").Manager() if budget is not None else contextlib.nullcontext()
        with manager_cm as manager:
            payloads = _build_worker_payloads(
                args,
                specs,
                compiled_tasks=compiled_tasks,
                data_root=data_root,
                policy_cfg=policy_cfg,
                user_cfg=user_cfg,
                budget=budget,
                shared_spend=(manager.Lock(), manager.Value("d", 0.0)) if manager is not None else None,
            )
            report = evaluate_suite(
                (),
                _make_mock_appworld_policy,
                max_turns=args.max_turns,
                output_dir=args.output_dir,
                max_workers=eff_max_workers,
                worker_fn=_run_eval_worker,
                worker_payloads=payloads,
                max_consecutive_truncated_no_code=args.max_consecutive_truncated_no_code,
                episode_timeout_s=args.episode_timeout_s,
                resume=bool(args.resume),
            )
        sys.stdout.write(json.dumps(report["metrics"], indent=2) + "\n")
        return

    decision_gate: DecisionGate | None = None
    if user_cfg is not None and args.decision_gate_turns:
        dg = DecisionGate(
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            budget=budget,
            trace_path=args.output_dir / "decision_traces.jsonl",
        )
        if dg.available:
            decision_gate = dg
    user_trace_path = (args.output_dir / "usersim_traces.jsonl") if user_cfg is not None else None
    user_backend = _build_user_backend(args, user_cfg, budget, decision_gate=decision_gate, trace_path=user_trace_path)
    items: list[tuple[PerturbedTaskSpec, Callable[[], CodeWorldBackend]]] = []
    policy_factory: Callable[[PerturbedTaskSpec], PolicyBackend]

    if args.suite == "compiled":
        compiled_by_id = {t.task_id: t for t in compiled_tasks}
        for t, p_spec in zip(compiled_tasks, specs, strict=True):
            items.append(
                (
                    p_spec,
                    lambda task=t: build_compiled_world(task, user_sim_backend=user_backend),
                )
            )
        if policy_cfg is not None:
            policy_client = _build_policy_client(args, policy_cfg, budget)
            policy_factory = lambda _spec: policy_client  # noqa: E731
        else:

            def _mock_compiled_policy(spec: PerturbedTaskSpec) -> PolicyBackend:
                task_obj = compiled_by_id[spec.task_id]
                if task_obj.oracle_code_turns:
                    return ScriptedPolicyBackend(task_obj.oracle_code_turns)
                return _make_mock_appworld_policy(spec)

            policy_factory = _mock_compiled_policy
    else:
        assert data_root is not None
        for spec in specs:
            items.append(
                (
                    spec,
                    lambda s=spec: AppWorldCodeBackend(
                        s,
                        KnowledgeBoundedUserSimulator(s, backend=user_backend),
                        data_root=data_root,
                    ),
                )
            )
        if policy_cfg is not None:
            policy_client = _build_policy_client(args, policy_cfg, budget)
            policy_factory = lambda _spec: policy_client  # noqa: E731
        else:
            policy_factory = _make_mock_appworld_policy

    report = evaluate_suite(
        items,
        policy_factory,
        max_turns=args.max_turns,
        output_dir=args.output_dir,
        max_consecutive_truncated_no_code=args.max_consecutive_truncated_no_code,
        episode_timeout_s=args.episode_timeout_s,
        resume=bool(args.resume),
    )
    if budget is not None or hasattr(user_backend, "stage2_checked"):
        if budget is not None:
            report["budget"] = budget.summary()
        if hasattr(user_backend, "stage2_checked"):
            report["usersim_stage2_gate"] = {
                "enabled": decision_gate is not None and decision_gate.available,
                "checked": int(getattr(user_backend, "stage2_checked", 0)),
                "retries": int(getattr(user_backend, "stage2_retries", 0)),
            }
        report_path = args.output_dir / "eval_report.json"
        if report_path.is_file():
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.stdout.write(json.dumps(report["metrics"], indent=2) + "\n")


if __name__ == "__main__":
    main()
