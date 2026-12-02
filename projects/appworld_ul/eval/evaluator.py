"""Unified rollout and scoring evaluator for AppWorld-UL and synthetic benchmark suites."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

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
    """Run multi-turn episodes on all tasks, compute AppWorld-UL metrics, and optionally save reports."""
    scores: list[EpisodeScore] = []
    episode_records: list[dict[str, Any]] = []

    for spec, world_factory in items:
        policy = policy_factory(spec) if callable(policy_factory) else policy_factory
        world = world_factory()
        try:
            transcript = run_episode(world, policy, max_turns=max_turns)
            ep_score = score_episode(spec, transcript.trace, transcript.env_eval)
            scores.append(ep_score)
            episode_records.append(
                {
                    "spec": spec.to_dict(),
                    "score": ep_score.to_dict(),
                    "transcript": transcript.to_dict(),
                }
            )
        finally:
            world.close()

    metrics = aggregate_scores(scores)
    report: dict[str, Any] = {
        "metrics": metrics.to_dict(),
        "episodes": [r["score"] for r in episode_records],
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        with (out / "episodes.jsonl").open("w", encoding="utf-8") as f:
            for rec in episode_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return report
