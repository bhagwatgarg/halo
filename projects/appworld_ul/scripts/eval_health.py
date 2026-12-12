#!/usr/bin/env python3
"""Infrastructure-failure scan, repair and score summary for ``reproduce_eval.sh`` (stdlib only).

An episode is an infra failure when it timed out or raised (user-sim HTTP errors surface as raised errors).
A run with any unrepaired failure is INVALID and ``summarize`` exits non-zero instead of printing a clean score.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

EXIT_INVALID = 3
EPISODES_FILE = "episodes.jsonl"
REPORT_FILE = "eval_report.json"
SUMMARY_FILE = "summary_3seed.json"


def _task_id(rec: Mapping) -> str:
    spec = rec.get("spec") or {}
    return str(spec.get("task_id") or (rec.get("score") or {}).get("task_id") or "")


def classify_episode(rec: Mapping) -> list[str]:
    """Return the infra-failure reasons of one ``episodes.jsonl`` record (empty when clean)."""
    reasons = []
    if rec.get("error"):
        reasons.append("error: " + str(rec["error"])[:160])
    transcript = rec.get("transcript")
    if isinstance(transcript, Mapping) and transcript.get("episode_timeout"):
        reasons.append("episode_timeout")
    return reasons


def read_episodes(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / EPISODES_FILE
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def check_run(run_dir: Path) -> dict[str, list[str]]:
    """Map task_id -> reasons for every failed episode; a missing report fails the whole run."""
    run_dir = Path(run_dir)
    failures = {}
    for rec in read_episodes(run_dir):
        reasons = classify_episode(rec)
        if reasons:
            failures[_task_id(rec) or "<unknown>"] = reasons
    if not (run_dir / REPORT_FILE).is_file():
        failures["<run>"] = ["missing " + REPORT_FILE]
    return failures


def prune_failed_episodes(run_dir: Path) -> list[str]:
    """Drop failed episodes from ``episodes.jsonl`` so ``run_eval.py --resume`` reruns exactly those."""
    run_dir = Path(run_dir)
    records = read_episodes(run_dir)
    kept = [r for r in records if not classify_episode(r)]
    removed = [_task_id(r) for r in records if classify_episode(r)]
    if removed:
        tmp = run_dir / (EPISODES_FILE + ".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        os.replace(str(tmp), str(run_dir / EPISODES_FILE))
    return removed


def summarize(out_dir: Path, splits: Sequence[str], seeds: Sequence[str]) -> dict:
    """Aggregate per-seed reports; ``valid`` is False when any run has failed or missing episodes."""
    out_dir = Path(out_dir)
    summary = {"valid": True, "invalid_reasons": [], "splits": {}, "combined": {}}
    per_seed_pass = dict.fromkeys(seeds, 0)
    per_seed_total = dict.fromkeys(seeds, 0)
    for split in splits:
        rates, tgc_rates = [], []
        for seed in seeds:
            run_dir = out_dir / f"{split}_seed{seed}"
            failures = check_run(run_dir)
            if failures:
                summary["valid"] = False
                for task, reasons in sorted(failures.items()):
                    summary["invalid_reasons"].append(
                        "{} seed {}: {}: {}".format(split, seed, task, "; ".join(reasons))
                    )
            report = run_dir / REPORT_FILE
            if not report.is_file():
                continue
            metrics = json.loads(report.read_text(encoding="utf-8")).get("metrics", {})
            n = int(metrics.get("num_episodes", 0))
            itgc, tgc = float(metrics.get("i_tgc", 0.0)), float(metrics.get("tgc", 0.0))
            rates.append(itgc * 100.0)
            tgc_rates.append(tgc * 100.0)
            per_seed_pass[seed] += round(itgc * n)
            per_seed_total[seed] += n
        if rates:
            summary["splits"][split] = {
                "seeds": len(rates),
                "i_tgc_mean_pct": round(statistics.mean(rates), 2),
                "i_tgc_sd_pct": round(statistics.stdev(rates), 2) if len(rates) > 1 else 0.0,
                "tgc_mean_pct": round(statistics.mean(tgc_rates), 2),
            }
        else:
            summary["valid"] = False
            summary["invalid_reasons"].append(f"{split}: no seed produced a report")
    comb = [100.0 * per_seed_pass[s] / per_seed_total[s] for s in seeds if per_seed_total[s] > 0]
    if comb:
        summary["combined"] = {
            "tasks_per_seed": per_seed_total[seeds[0]],
            "seeds": len(comb),
            "i_tgc_mean_pct": round(statistics.mean(comb), 2),
            "i_tgc_sd_pct": round(statistics.stdev(comb), 2) if len(comb) > 1 else 0.0,
        }
    return summary


def render_summary(summary: Mapping) -> str:
    body = json.dumps({k: v for k, v in summary.items() if k != "invalid_reasons"}, indent=2)
    if summary["valid"]:
        return "SCORE VALID: no timeouts, errors or user-sim failures.\n" + body
    reasons = "\n".join("  - " + r for r in summary["invalid_reasons"])
    return (
        "SCORE INVALID: infrastructure failures remain; do NOT report these numbers.\n"
        + reasons
        + "\nUnreliable numbers (for debugging only):\n"
        + body
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_check = sub.add_parser("check", help="exit 3 and list failed episodes when a run has infra failures")
    p_check.add_argument("run_dir", type=Path)
    p_prune = sub.add_parser("prune", help="remove failed episodes so --resume reruns them")
    p_prune.add_argument("run_dir", type=Path)
    p_sum = sub.add_parser("summarize", help="write summary_3seed.json and exit 3 when INVALID")
    p_sum.add_argument("out_dir", type=Path)
    p_sum.add_argument("splits")
    p_sum.add_argument("seeds")
    args = parser.parse_args(argv)

    if args.cmd == "check":
        failures = check_run(args.run_dir)
        for task, reasons in sorted(failures.items()):
            sys.stdout.write(f"{task}: {'; '.join(reasons)}\n")
        return EXIT_INVALID if failures else 0
    if args.cmd == "prune":
        removed = prune_failed_episodes(args.run_dir)
        sys.stdout.write(f"pruned {len(removed)} failed episode(s): {', '.join(removed) or '-'}\n")
        return 0
    summary = summarize(
        args.out_dir, [s for s in args.splits.split(",") if s], [s for s in args.seeds.split(",") if s]
    )
    (args.out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(render_summary(summary) + "\n")
    return 0 if summary["valid"] else EXIT_INVALID


if __name__ == "__main__":
    sys.exit(main())
