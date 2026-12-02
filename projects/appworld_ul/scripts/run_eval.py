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
from projects.appworld_ul.eval.evaluator import evaluate_suite  # noqa: E402
from projects.appworld_ul.scaffold.repl import CodeWorldBackend  # noqa: E402
from projects.appworld_ul.scaffold.runner import (  # noqa: E402
    OpenAICompatiblePolicyBackend,
    PolicyBackend,
    ScriptedPolicyBackend,
)
from projects.appworld_ul.synthetic.generator import build_synthetic_world, generate_synthetic_dataset  # noqa: E402
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec  # noqa: E402
from projects.appworld_ul.user_sim.simulator import (  # noqa: E402
    DeterministicMockUserBackend,
    KnowledgeBoundedUserSimulator,
    OpenAICompatibleUserBackend,
    UserSimulatorBackend,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a Code Agent on held-out AppWorld-UL or synthetic worlds with zero paid API keys."
    )
    parser.add_argument(
        "--suite",
        choices=("appworld_ul", "synthetic"),
        default="appworld_ul",
        help="Benchmark suite to evaluate.",
    )
    parser.add_argument(
        "--split",
        default="dev",
        help="AppWorld held-out split (dev, test_normal, test_challenge). train is rejected.",
    )
    parser.add_argument("--max-tasks", type=int, default=2, help="Number of base tasks (AppWorld) or synthetic tasks.")
    parser.add_argument("--max-turns", type=int, default=16, help="Maximum REPL turns per episode.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    parser.add_argument(
        "--policy-backend",
        choices=("openai", "mock"),
        default="mock",
        help="Agent policy backend: local OpenAI-compatible/vLLM endpoint or offline mock.",
    )
    parser.add_argument("--policy-base-url", default="http://127.0.0.1:8000/v1", help="Policy OpenAI base URL.")
    parser.add_argument("--policy-model", default="local-policy", help="Served policy model name.")
    parser.add_argument(
        "--user-sim-backend",
        choices=("openai", "mock"),
        default="mock",
        help="Simulated user backend: local OpenAI-compatible/vLLM endpoint or deterministic mock.",
    )
    parser.add_argument("--user-sim-base-url", default="http://127.0.0.1:8001/v1", help="User-sim OpenAI base URL.")
    parser.add_argument("--user-sim-model", default="local-user-sim", help="Served user simulator model name.")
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


def _build_user_backend(args: argparse.Namespace) -> UserSimulatorBackend:
    if args.user_sim_backend == "openai":
        return OpenAICompatibleUserBackend(
            base_url=args.user_sim_base_url,
            model=args.user_sim_model,
            api_key="EMPTY",
        )
    return DeterministicMockUserBackend()


def _make_mock_appworld_policy(spec: PerturbedTaskSpec) -> PolicyBackend:
    if spec.category == "infeasible" or spec.expect_infeasible_report:
        turns = []
        for item in spec.knowledge_set:
            turns.append(f"```python\nprint(apis.supervisor.ask_user({item.question_topic!r}))\n```")
        if spec.confirmation_rules:
            turns.append("```python\nprint(apis.supervisor.ask_user('Please confirm if I should proceed?'))\n```")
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
        turns.append("```python\nprint(apis.supervisor.ask_user('Please confirm before executing?'))\n```")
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
    if args.policy_backend == "openai":
        _preflight_openai_endpoint(args.policy_base_url, "Policy")
    if args.user_sim_backend == "openai":
        _preflight_openai_endpoint(args.user_sim_base_url, "User simulator")
    user_backend = _build_user_backend(args)

    items: list[tuple[PerturbedTaskSpec, Callable[[], CodeWorldBackend]]] = []
    policy_factory: Callable[[PerturbedTaskSpec], PolicyBackend]

    if args.suite == "synthetic":
        syn_tasks = generate_synthetic_dataset(num_tasks=args.max_tasks, seed=args.seed, split="eval")
        syn_by_id = {t.perturbed_spec.task_id: t for t in syn_tasks}
        for t in syn_tasks:
            items.append(
                (
                    t.perturbed_spec,
                    lambda task=t: build_synthetic_world(task, user_sim_backend=user_backend),
                )
            )
        if args.policy_backend == "openai":
            policy_client = OpenAICompatiblePolicyBackend(
                base_url=args.policy_base_url,
                model=args.policy_model,
                api_key="EMPTY",
            )
            policy_factory = lambda _spec: policy_client  # noqa: E731
        else:
            policy_factory = lambda spec: ScriptedPolicyBackend(syn_by_id[spec.task_id].oracle_code_turns)  # noqa: E731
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
                base_url=args.policy_base_url,
                model=args.policy_model,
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
