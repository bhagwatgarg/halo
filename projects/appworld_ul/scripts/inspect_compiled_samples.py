#!/usr/bin/env python
"""Compile 3 rich offline reference worlds, prove via 4-Sandbox Gate & Linter, export flat Arrow JSONL."""

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.linter import lint_compiled_task  # noqa: E402
from projects.appworld_ul.compiler.proof_gate import run_proof_gate  # noqa: E402
from projects.appworld_ul.compiler.runtime import export_arrow_jsonl, load_arrow_jsonl  # noqa: E402
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile AppWorld-UL v2 reference worlds offline ($0) and emit Arrow-safe JSONL + Markdown."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/compiler_v2_smoke.jsonl"),
        help="Output flat Arrow-safe JSONL path.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional Markdown inspection summary output path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--split", default="train_synth", help="Split tag.")
    parser.add_argument(
        "--include-oracle",
        action="store_true",
        help="Include oracle turn traces inside serialized spec_json.",
    )
    return parser.parse_args()


def _render_markdown(tasks: list, out_jsonl: Path) -> str:
    lines = [
        "# AppWorld-UL v2 Compiled Reference Samples",
        "",
        f"- **Compiled tasks**: {len(tasks)}",
        f"- **Arrow JSONL**: `{out_jsonl}`",
        "",
        "## Compiled World Dialects",
        "",
        "| World ID | `world_now` | Response Dialect | Error Dialect | Messiness | Page Size |",
        "|---|---|---|---|---|---|",
    ]
    seen_worlds: set[str] = set()
    for t in tasks:
        w = t.world_ir
        if w.world_id in seen_worlds:
            continue
        seen_worlds.add(w.world_id)
        lines.append(
            f"| `{w.world_id}` | `{w.world_now}` | `{w.response_dialect}` | "
            f"`{w.error_dialect}` | `{w.api_messiness}` | `{w.page_size}` |"
        )
    lines.extend(["", "## Sample Tasks", ""])
    for t in tasks:
        gate = run_proof_gate(t)
        lint = lint_compiled_task(t, rerun_oracle=True)
        lines.extend(
            [
                f"### `{t.task_id}`",
                f"- **World / Archetype / Category**: `{t.world_id}` / `{t.archetype}` / `{t.category}`",
                f"- **Operators**: `{list(t.perturbation.ops)}`",
                f"- **Borrowed Distractors**: `{list(t.borrowed_distractors)}`",
                f"- **Prompt (Call 6A blind)**: {t.prompt}",
                f"- **Proof Gate / Linter**: `proof={gate.passed}` / `lint={lint.ok}`",
                f"- **K_allowed**: `{len(t.k_allowed)}` | **K_prohibited**: `{len(t.k_prohibited)}`",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    tasks = compile_reference_suite(seed=args.seed, split=args.split)
    out_path = export_arrow_jsonl(tasks, args.out, include_oracle=args.include_oracle)
    reloaded = load_arrow_jsonl(out_path)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(_render_markdown(tasks, out_path), encoding="utf-8")
    summary = {
        "compiled_tasks": len(tasks),
        "reloaded_rows": len(reloaded),
        "worlds": sorted({t.world_id for t in tasks}),
        "archetypes": sorted({t.archetype for t in tasks}),
        "output": str(out_path),
        "markdown_out": str(args.markdown_out) if args.markdown_out else None,
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
