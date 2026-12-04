"""Unified rollout and scoring evaluator for AppWorld-UL and synthetic benchmark suites."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.providers import BudgetExceededError
from projects.appworld_ul.metrics.scoring import EpisodeScore, aggregate_scores, score_episode
from projects.appworld_ul.scaffold.repl import CodeWorldBackend
from projects.appworld_ul.scaffold.runner import PolicyBackend, run_episode
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec


def evaluate_suite(
    items: Sequence[tuple[PerturbedTaskSpec, Callable[[], CodeWorldBackend]]],
    policy_factory: Callable[[PerturbedTaskSpec], PolicyBackend] | PolicyBackend,
    *,
    max_turns: int = 20,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run multi-turn episodes on all tasks, streaming episodes to disk and handling BudgetExceededError gracefully."""
    scores: list[EpisodeScore] = []
    episode_records: list[dict[str, Any]] = []
    budget_exceeded = False
    budget_error: str | None = None

    out_path = Path(output_dir) if output_dir is not None else None
    ep_file = None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        ep_file = (out_path / "episodes.jsonl").open("w", encoding="utf-8")

    try:
        for spec, world_factory in items:
            policy = policy_factory(spec) if callable(policy_factory) else policy_factory
            world = world_factory()
            try:
                transcript = run_episode(world, policy, max_turns=max_turns)
                ep_score = score_episode(spec, transcript.trace, transcript.env_eval)
                scores.append(ep_score)
                rec = {
                    "spec": spec.to_dict(),
                    "score": ep_score.to_dict(),
                    "transcript": transcript.to_dict(),
                }
                episode_records.append(rec)
                if ep_file is not None:
                    ep_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ep_file.flush()
            except BudgetExceededError as exc:
                budget_exceeded = True
                budget_error = str(exc)
                break
            finally:
                world.close()
    finally:
        if ep_file is not None:
            ep_file.close()

    metrics = aggregate_scores(scores)
    report: dict[str, Any] = {
        "metrics": metrics.to_dict(),
        "episodes": [r["score"] for r in episode_records],
        "budget_exceeded": budget_exceeded,
        **({"budget_error": budget_error} if budget_error else {}),
    }

    if out_path is not None:
        (out_path / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report
