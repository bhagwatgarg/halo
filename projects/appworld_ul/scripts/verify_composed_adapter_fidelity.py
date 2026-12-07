#!/usr/bin/env python
"""Verify served vLLM prompt_logprobs of a composed rank-64 rsLoRA against HF/PEFT reference log-probs (>20k tokens).

Compares per-token log-probs split at ``--split-pos`` (default 16,384, Ministral-3's llama_4_scaling start) so any
position-scaling mismatch past 16k fails loud before running a multi-seed eval sweep.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def fetch_prompt_logprobs(base_url: str, model: str, ids: list[int]) -> list[float | None]:
    """Query vLLM ``/v1/completions`` with ``prompt_logprobs=0`` for raw token IDs (aligned 1-to-1 with ``ids``)."""
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        entries = json.loads(resp.read().decode("utf-8"))["choices"][0]["prompt_logprobs"]
    return [None if e is None else float(e[str(tok)]["logprob"]) for e, tok in zip(entries, ids, strict=True)]


def summarize_logprob_gaps(
    ref_logps: Sequence[float | None],
    cand_logps: Sequence[float | None],
    *,
    split_pos: int = 16384,
) -> dict[str, Any]:
    """Mean / p95 / max absolute log-prob gap (nats) over all positions, below ``split_pos``, and at/above it."""
    if len(ref_logps) != len(cand_logps):
        raise ValueError(f"Log-prob length mismatch: {len(ref_logps)} vs {len(cand_logps)}")

    below: list[float] = []
    above: list[float] = []
    for pos, (r, c) in enumerate(zip(ref_logps, cand_logps, strict=True)):
        if r is None or c is None:
            continue
        if not (math.isfinite(r) and math.isfinite(c)):
            raise ValueError(f"Non-finite log-prob at position {pos}: ref={r!r}, cand={c!r}")
        gap = abs(float(r) - float(c))
        if pos < split_pos:
            below.append(gap)
        else:
            above.append(gap)

    def _stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "mean": None, "p95": None, "max": None}
        ordered = sorted(vals)
        p95_idx = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
        return {
            "count": len(ordered),
            "mean": round(sum(ordered) / len(ordered), 6),
            "p95": round(ordered[p95_idx], 6),
            "max": round(ordered[-1], 6),
        }

    all_gaps = below + above
    return {
        "split_pos": split_pos,
        "overall": _stats(all_gaps),
        "below_split": _stats(below),
        "above_split": _stats(above),
    }


def check_fidelity_gate(
    report: dict[str, Any],
    *,
    max_mean_gap: float = 0.03,
    max_above_minus_below: float = 0.015,
) -> tuple[bool, list[str]]:
    """Fail if either region exceeds ``max_mean_gap`` or above-16k degrades noticeably relative to below-16k."""
    reasons: list[str] = []
    below = report["below_split"]
    above = report["above_split"]
    if not below["count"] or not above["count"]:
        reasons.append(
            f"Expected tokens both below and above {report['split_pos']}, got {below['count']} / {above['count']}"
        )
        return False, reasons
    if below["mean"] > max_mean_gap:
        reasons.append(f"below_{report['split_pos']} mean gap {below['mean']:.4f} > {max_mean_gap:.4f}")
    if above["mean"] > max_mean_gap:
        reasons.append(f"above_{report['split_pos']} mean gap {above['mean']:.4f} > {max_mean_gap:.4f}")
    if above["mean"] - below["mean"] > max_above_minus_below:
        reasons.append(
            f"above-below drift {above['mean'] - below['mean']:.4f} > {max_above_minus_below:.4f} "
            f"(below={below['mean']:.4f}, above={above['mean']:.4f})"
        )
    return not reasons, reasons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref-json", type=Path, required=True, help="Output of score_hf_episode_logprobs.")
    parser.add_argument("--base-url", required=True, help="Live vLLM OpenAI base URL ending in /v1.")
    parser.add_argument("--model", required=True, help="Served composed model name (e.g. r1_full).")
    parser.add_argument(
        "--compare-model", default="", help="Optional baseline LoRA name (e.g. v3_a) to confirm delta."
    )
    parser.add_argument("--split-pos", type=int, default=16384)
    parser.add_argument("--max-mean-gap", type=float, default=0.03)
    parser.add_argument("--max-above-minus-below", type=float, default=0.015)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    ref = json.loads(args.ref_json.read_text(encoding="utf-8"))
    token_ids: list[int] = [int(t) for t in ref["token_ids"]]
    # HF logps cover positions 1..N-1 (shifted next-token predictions); align with vLLM's [None, lp_1, ..., lp_{N-1}].
    hf_merged_aligned = [None, *[float(x) for x in ref["hf_merged_plus_r1_logps"]]]
    hf_composed_aligned = [None, *[float(x) for x in ref["hf_composed_r1_logps"]]]

    vllm_composed = fetch_prompt_logprobs(args.base_url, args.model, token_ids)
    vllm_vs_hf_merged = summarize_logprob_gaps(hf_merged_aligned, vllm_composed, split_pos=args.split_pos)
    vllm_vs_hf_composed = summarize_logprob_gaps(hf_composed_aligned, vllm_composed, split_pos=args.split_pos)
    hf_composed_vs_merged = summarize_logprob_gaps(hf_merged_aligned, hf_composed_aligned, split_pos=args.split_pos)

    passed, reasons = check_fidelity_gate(
        vllm_vs_hf_composed,
        max_mean_gap=args.max_mean_gap,
        max_above_minus_below=args.max_above_minus_below,
    )
    # Also enforce no above-16k drift relative to the merged-base training reference (HF merged+r1 vs unmerged
    # composed carries an ~0.09 nat all-token BF16 merge_and_unload baseline equally below and above 16k).
    mrg_below = vllm_vs_hf_merged["below_split"]["mean"]
    mrg_above = vllm_vs_hf_merged["above_split"]["mean"]
    if mrg_below is not None and mrg_above is not None and (mrg_above - mrg_below) > args.max_above_minus_below:
        passed = False
        reasons.append(
            f"merged-ref above-below drift {mrg_above - mrg_below:.4f} > {args.max_above_minus_below:.4f} "
            f"(below={mrg_below:.4f}, above={mrg_above:.4f})"
        )

    out: dict[str, Any] = {
        "task_id": ref.get("task_id"),
        "num_tokens": len(token_ids),
        "served_model": args.model,
        "hf_composed_vs_hf_merged_plus_r1": hf_composed_vs_merged,
        "vllm_composed_vs_hf_merged_plus_r1": vllm_vs_hf_merged,
        "vllm_composed_vs_hf_composed": vllm_vs_hf_composed,
        "gate_passed": passed,
        "gate_failures": reasons,
    }
    if args.compare_model:
        vllm_base = fetch_prompt_logprobs(args.base_url, args.compare_model, token_ids)
        out["vllm_composed_vs_compare_model"] = {
            "compare_model": args.compare_model,
            **summarize_logprob_gaps(vllm_base, vllm_composed, split_pos=args.split_pos),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(out, indent=2) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
