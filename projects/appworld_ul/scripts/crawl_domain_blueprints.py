#!/usr/bin/env python
"""Crawl enterprise SaaS/ops API docs via Firecrawl (capped & cached) into domain_blueprints_v1.json."""

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.firecrawl_grounding import (  # noqa: E402
    DEFAULT_BLUEPRINTS_PATH,
    DEFAULT_CACHE_DIR,
    DEFAULT_SEEDS_PATH,
    HARD_MAX_CREDITS,
    HARD_MAX_URLS,
    crawl_domain_blueprints,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ground AppWorld-UL v2 domain blueprints from enterprise SaaS/ops docs using Firecrawl."
    )
    parser.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS_PATH, help="Path to domain_seeds.yaml.")
    parser.add_argument("--output", type=Path, default=DEFAULT_BLUEPRINTS_PATH, help="Output blueprints JSON path.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Local gitignored cache dir.")
    parser.add_argument(
        "--max-credits",
        type=int,
        default=HARD_MAX_CREDITS,
        help=f"Hard Firecrawl credit cap (max {HARD_MAX_CREDITS}).",
    )
    parser.add_argument(
        "--max-urls",
        type=int,
        default=HARD_MAX_URLS,
        help=f"Hard URL cap (max {HARD_MAX_URLS}).",
    )
    parser.add_argument("--provider-config", type=Path, default=None, help="Optional providers.yaml override.")
    parser.add_argument(
        "--secrets-dir",
        type=str,
        default=None,
        help="Optional secret directory or colon-/comma-separated search list (e.g., dir1:dir2).",
    )
    parser.add_argument("--no-cache", action="store_true", help="Ignore local cache and force live scrapes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = crawl_domain_blueprints(
        seeds_path=args.seeds,
        output_path=args.output,
        cache_dir=args.cache_dir,
        max_credits=args.max_credits,
        max_urls=args.max_urls,
        config_path=args.provider_config,
        secrets_dir=args.secrets_dir,
        use_cache=not args.no_cache,
    )
    summary = {
        "output": str(args.output),
        "bytes": args.output.stat().st_size,
        "blueprint_count": artifact["blueprint_count"],
        "failures": artifact["failures"],
        "credit_telemetry": artifact["credit_telemetry"],
        "compiler_improvement_insights": artifact.get("compiler_improvement_insights", {}),
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
