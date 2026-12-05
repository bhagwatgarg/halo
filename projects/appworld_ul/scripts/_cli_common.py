"""Shared CLI parser, budget ledger, and CallBudgetTracker helpers for dataset/eval scripts."""

import argparse
import json
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.providers import CallBudgetTracker


def add_provider_and_budget_args(
    parser: argparse.ArgumentParser,
    *,
    default_max_calls: int,
    default_max_total_tokens: int,
    default_max_cost_usd: float,
    provider_help: str = "Provider name from configs/providers.yaml.",
    max_calls_help: str = "Hard cumulative API call cap.",
) -> None:
    """Register shared provider, secrets, budget cap, and ledger reset CLI flags."""
    parser.add_argument("--provider", default=None, help=provider_help)
    parser.add_argument("--fallback-provider", default=None, help="Optional fallback provider override.")
    parser.add_argument("--provider-config", type=Path, default=None, help="Optional providers.yaml override.")
    parser.add_argument("--secrets-dir", type=str, default=None, help="Colon/comma-separated secrets dir list.")
    parser.add_argument("--max-calls", type=int, default=default_max_calls, help=max_calls_help)
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=default_max_total_tokens,
        help="Hard cumulative token cap.",
    )
    parser.add_argument("--max-cost-usd", type=float, default=default_max_cost_usd, help="Hard cumulative USD cap.")
    parser.add_argument("--reset-ledger", action="store_true", help="Reset budget ledger before running.")


def load_budget_ledger(
    path: Path,
    *,
    reset: bool = False,
    extra_defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load persistent budget ledger JSON or initialize a clean ledger structure."""
    defaults = dict(extra_defaults or {})
    if not reset and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("cumulative"), dict):
            for key, val in defaults.items():
                data.setdefault(key, val() if callable(val) else val)
            return data
    out: dict[str, Any] = {
        "cumulative": {
            "calls": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "uncached_prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
        }
    }
    for key, val in defaults.items():
        out[key] = val() if callable(val) else val
    return out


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
        initial_cached_tokens=int(cum.get("cached_tokens", 0)),
        initial_completion_tokens=int(cum.get("completion_tokens", 0)),
        initial_reasoning_tokens=int(cum.get("reasoning_tokens", 0)),
        initial_cost_usd=float(cum.get("estimated_cost_usd", 0.0)),
    )
