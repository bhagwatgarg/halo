"""Shared CLI parser, budget ledger, and CallBudgetTracker helpers for dataset/eval scripts."""

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.providers import CallBudgetTracker

# Uncompressed RSS per spawned AppWorld worker (~660 MB across 9 FastAPI/SQLModel apps + IPython);
# compiled SQLite worlds are much lighter (~60 MB/process). Keep worker pool <=15% of shared host RAM;
# dedicated containers opt into a higher fraction via APPWORLD_RAM_BUDGET_FRACTION in (0.05, 0.70].
APPWORLD_WORKER_RSS_MB = 700
COMPILED_WORKER_RSS_MB = 250
_HOST_RAM_WORKER_FRACTION = 0.15
_MIN_RAM_WORKER_FRACTION = 0.05
_MAX_RAM_WORKER_FRACTION = 0.70
RAM_BUDGET_FRACTION_ENV = "APPWORLD_RAM_BUDGET_FRACTION"
_CGROUP_MEMORY_LIMIT_PATHS: tuple[Path, ...] = (
    Path("/sys/fs/cgroup/memory.max"),
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
)


def cgroup_memory_limit_bytes(paths: Sequence[Path] = _CGROUP_MEMORY_LIMIT_PATHS) -> int | None:
    """Finite Linux cgroup v2/v1 memory limit in bytes, or None when unset or unlimited."""
    for path in paths:
        if not path.is_file():
            continue
        raw = path.read_text(encoding="utf-8").strip()
        if raw.isdigit():
            limit = int(raw)
            if limit > 0:
                return limit
    return None


def host_total_ram_bytes() -> int:
    """Effective memory limit in bytes: Linux cgroup cap when smaller than physical host RAM."""
    phys = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    cgroup = cgroup_memory_limit_bytes()
    if cgroup is not None and cgroup < phys:
        return cgroup
    return phys


def ram_budget_fraction() -> float:
    """RAM fraction reserved for worker processes (0.15 default; opt-in env override in (0.05, 0.70])."""
    raw = os.environ.get(RAM_BUDGET_FRACTION_ENV, "").strip()
    if not raw:
        return _HOST_RAM_WORKER_FRACTION
    val = float(raw)
    if not math.isfinite(val) or not (_MIN_RAM_WORKER_FRACTION < val <= _MAX_RAM_WORKER_FRACTION):
        raise ValueError(
            f"{RAM_BUDGET_FRACTION_ENV}={raw!r} must be finite and in "
            f"({_MIN_RAM_WORKER_FRACTION}, {_MAX_RAM_WORKER_FRACTION}]"
        )
    return val


def safe_max_workers(
    *,
    worker_rss_mb: int = APPWORLD_WORKER_RSS_MB,
    total_ram_bytes: int | None = None,
) -> int:
    """Maximum concurrent workers that fit within the configured host/container RAM budget."""
    ram_bytes = host_total_ram_bytes() if total_ram_bytes is None else total_ram_bytes
    budget_mb = (ram_bytes / (1024 * 1024)) * ram_budget_fraction()
    return max(1, int(budget_mb // worker_rss_mb))


def cap_worker_concurrency(
    requested: int,
    *,
    worker_rss_mb: int = APPWORLD_WORKER_RSS_MB,
    total_ram_bytes: int | None = None,
    label: str = "appworld",
) -> int:
    """Clamp requested worker count to the host-RAM-safe ceiling, warning on stderr when reduced."""
    req = max(1, int(requested))
    ram_bytes = host_total_ram_bytes() if total_ram_bytes is None else total_ram_bytes
    limit = safe_max_workers(worker_rss_mb=worker_rss_mb, total_ram_bytes=ram_bytes)
    if req > limit:
        ram_gib = ram_bytes / (1024**3)
        sys.stderr.write(
            f"[worker-cap] Clamping {label} workers {req} -> {limit} "
            f"(host RAM {ram_gib:.1f} GiB, ~{worker_rss_mb} MB/worker).\n"
        )
        return limit
    return req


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
