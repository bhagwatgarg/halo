#!/usr/bin/env python
"""Self-contained AppWorld-UL evaluation runner supporting local OpenAI-compatible/vLLM endpoints and mock mode."""

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.appworld_ul.perturbations import build_appworld_ul_benchmark  # noqa: E402
from projects.appworld_ul.appworld_ul.runtime import AppWorldCodeBackend, resolve_appworld_data_root  # noqa: E402
from projects.appworld_ul.compiler.providers import resolve_provider_config  # noqa: E402
from projects.appworld_ul.compiler.runtime import (  # noqa: E402
    build_compiled_world,
    compiled_spec_to_perturbed_task_spec,
    load_arrow_jsonl,
)
from projects.appworld_ul.compiler.schema import CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.eval.evaluator import evaluate_suite  # noqa: E402
from projects.appworld_ul.scaffold.repl import CodeWorldBackend  # noqa: E402
from projects.appworld_ul.scaffold.runner import (  # noqa: E402
    OpenAICompatiblePolicyBackend,
    PolicyBackend,
    ScriptedPolicyBackend,
)
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec  # noqa: E402
from projects.appworld_ul.user_sim.simulator import (  # noqa: E402
    DeterministicMockUserBackend,
    KnowledgeBoundedUserSimulator,
    OpenAICompatibleUserBackend,
    UserSimulatorBackend,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a Code Agent on held-out AppWorld-UL or compiled v2 worlds with zero paid API keys."
    )
    parser.add_argument(
        "--suite",
        choices=("appworld_ul", "compiled"),
        default="appworld_ul",
        help="Benchmark suite to evaluate.",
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
    parser.add_argument("--max-tasks", type=int, default=2, help="Number of base tasks (AppWorld) or compiled tasks.")
    parser.add_argument("--max-turns", type=int, default=16, help="Maximum REPL turns per episode.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    parser.add_argument(
        "--policy-backend",
        choices=("openai", "mock"),
        default="mock",
        help="Agent policy backend: local OpenAI-compatible/vLLM endpoint or offline mock.",
    )
    parser.add_argument(
        "--policy-base-url",
        default=None,
        help="Policy OpenAI base URL (defaults to local_vllm policy URL from configs/providers.yaml).",
    )
    parser.add_argument(
        "--policy-model",
        default=None,
        help="Served policy model name (defaults to local_vllm policy model from configs/providers.yaml).",
    )
    parser.add_argument(
        "--user-sim-backend",
        choices=("openai", "mock"),
        default="mock",
        help="Simulated user backend: local OpenAI-compatible/vLLM endpoint or deterministic mock.",
    )
    parser.add_argument(
        "--user-sim-base-url",
        default=None,
        help="User-sim OpenAI base URL (defaults to local_vllm user_sim URL from configs/providers.yaml).",
    )
    parser.add_argument(
        "--user-sim-model",
        default=None,
        help="Served user simulator model name (defaults to local_vllm user_sim model from configs/providers.yaml).",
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
    return parser.parse_args()


def _resolve_local_endpoints(args: argparse.Namespace) -> tuple[str, str, str, str]:
    policy_cfg = resolve_provider_config(
        "policy",
        provider="local_vllm",
        base_url=args.policy_base_url,
        model=args.policy_model,
    )
    user_cfg = resolve_provider_config(
        "user_sim",
        provider="local_vllm",
        base_url=args.user_sim_base_url,
        model=args.user_sim_model,
    )
    return policy_cfg.base_url, policy_cfg.model, user_cfg.base_url, user_cfg.model


def _build_user_backend(args: argparse.Namespace, user_sim_base_url: str, user_sim_model: str) -> UserSimulatorBackend:
    if args.user_sim_backend == "openai":
        return OpenAICompatibleUserBackend(
            base_url=user_sim_base_url,
            model=user_sim_model,
            api_key="EMPTY",
        )
    return DeterministicMockUserBackend()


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
    models_url = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(models_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"{label} server at {models_url} returned HTTP {resp.status}")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        raise RuntimeError(f"{label} OpenAI-compatible server is not reachable at {models_url}: {exc}") from exc


def main() -> None:
    args = parse_args()
    policy_base_url, policy_model, user_sim_base_url, user_sim_model = _resolve_local_endpoints(args)
    if args.policy_backend == "openai":
        _preflight_openai_endpoint(policy_base_url, "Policy")
    if args.user_sim_backend == "openai":
        _preflight_openai_endpoint(user_sim_base_url, "User simulator")
    user_backend = _build_user_backend(args, user_sim_base_url, user_sim_model)

    items: list[tuple[PerturbedTaskSpec, Callable[[], CodeWorldBackend]]] = []
    policy_factory: Callable[[PerturbedTaskSpec], PolicyBackend]

    if args.suite == "compiled":
        if args.dataset_jsonl is None or not args.dataset_jsonl.is_file():
            raise FileNotFoundError(
                f"--dataset-jsonl must point to an existing compiled JSONL file; got {args.dataset_jsonl!r}"
            )
        rows = load_arrow_jsonl(args.dataset_jsonl)[: args.max_tasks]
        compiled_tasks = [CompiledTaskSpec.model_validate_json(row.spec_json) for row in rows]
        compiled_by_id = {t.task_id: t for t in compiled_tasks}
        for t in compiled_tasks:
            p_spec = compiled_spec_to_perturbed_task_spec(t)
            items.append(
                (
                    p_spec,
                    lambda task=t: build_compiled_world(task, user_sim_backend=user_backend),
                )
            )
        if args.policy_backend == "openai":
            policy_client = OpenAICompatiblePolicyBackend(
                base_url=policy_base_url,
                model=policy_model,
                api_key="EMPTY",
            )
            policy_factory = lambda _spec: policy_client  # noqa: E731
        else:

            def _mock_compiled_policy(spec: PerturbedTaskSpec) -> PolicyBackend:
                task_obj = compiled_by_id[spec.task_id]
                if task_obj.oracle_code_turns:
                    return ScriptedPolicyBackend(task_obj.oracle_code_turns)
                return _make_mock_appworld_policy(spec)

            policy_factory = _mock_compiled_policy
    else:
        data_root = resolve_appworld_data_root(args.data_root)
        specs = build_appworld_ul_benchmark(
            split=args.split,
            max_base_tasks=args.max_tasks,
            data_root=data_root,
            seed=args.seed,
        )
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
        if args.policy_backend == "openai":
            policy_client = OpenAICompatiblePolicyBackend(
                base_url=policy_base_url,
                model=policy_model,
                api_key="EMPTY",
            )
            policy_factory = lambda _spec: policy_client  # noqa: E731
        else:
            policy_factory = _make_mock_appworld_policy

    report = evaluate_suite(
        items,
        policy_factory,
        max_turns=args.max_turns,
        output_dir=args.output_dir,
    )
    sys.stdout.write(json.dumps(report["metrics"], indent=2) + "\n")


if __name__ == "__main__":
    main()
