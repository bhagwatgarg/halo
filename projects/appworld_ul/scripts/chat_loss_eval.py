#!/usr/bin/env python
"""Held-out general-chat loss: assistant-token loss and perplexity of served models on seeded UltraChat test rows.

The rows come from the replay dataset's test split at the pinned revision the training mix uses, so none was trained
on. Each row is sent as token ids to a vLLM completions endpoint with ``prompt_logprobs``: forward passes only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.scripts.build_train_mix import (  # noqa: E402
    count_chat_tokens,
    load_chat_tokenizer,
    sample_replay_indices,
)

_PROJECT = _REPO_ROOT / "projects/appworld_ul"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True, help="The vLLM server's OpenAI-compatible base URL, ending in /v1.")
    parser.add_argument("--models", required=True, help="Comma-separated served model names.")
    parser.add_argument("--config", type=Path, default=_PROJECT / "configs/sft_runs.yaml")
    parser.add_argument("--tokenizer", default=None, help="Optional HF tokenizer id/path overriding --config.")
    parser.add_argument("--chat-template", type=Path, default=None, help="Optional Jinja chat template file.")
    parser.add_argument("--split", default="test_sft")
    parser.add_argument("--rows", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def _chat_ids(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    enc = tokenizer.apply_chat_template(messages, tokenize=True)
    return list(enc["input_ids"] if hasattr(enc, "keys") else enc)


def assistant_mask(tokenizer: Any, messages: list[dict[str, str]]) -> tuple[list[int], list[bool]]:
    """The conversation's token ids and which of them belong to an assistant turn (the tokens SFT trains on)."""
    ids = _chat_ids(tokenizer, messages)
    mask = [False] * len(ids)
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        start = count_chat_tokens(tokenizer, messages[:i]) if i else 0
        end = count_chat_tokens(tokenizer, messages[: i + 1])
        for j in range(start, min(end, len(ids))):
            mask[j] = True
    return ids, mask


def _prompt_logprobs(base_url: str, model: str, ids: list[int]) -> list[float | None]:
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        entries = json.loads(resp.read())["choices"][0]["prompt_logprobs"]
    return [None if e is None else e[str(tok)]["logprob"] for e, tok in zip(entries, ids, strict=True)]


def score_model(base_url: str, model: str, rows: list[tuple[list[int], list[bool]]], workers: int) -> dict[str, Any]:
    """Mean assistant-token negative log-likelihood and perplexity of ``model`` over ``rows``."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        all_lp = list(pool.map(lambda r: _prompt_logprobs(base_url, model, r[0]), rows))
    nll = [
        -lp
        for lps, (_, mask) in zip(all_lp, rows, strict=True)
        for lp, m in zip(lps, mask, strict=True)
        if m and lp is not None
    ]
    mean = sum(nll) / max(1, len(nll))
    return {"assistant_tokens": len(nll), "mean_nll": round(mean, 4), "perplexity": round(math.exp(mean), 3)}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    replay = cfg["replay"]
    try:
        from datasets import load_dataset  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit("chat_loss_eval needs `datasets` (pinned in requirements-appworld.txt).") from exc
    ds = load_dataset(replay["dataset"], split=args.split, revision=replay["revision"])
    picked = ds.select(sample_replay_indices(len(ds), args.rows, args.seed))
    limit = {
        **cfg["length_limit"],
        **({"tokenizer": args.tokenizer} if args.tokenizer else {}),
        **({"chat_template": str(args.chat_template)} if args.chat_template else {}),
    }
    tokenizer = load_chat_tokenizer(limit)
    limit_max = int(limit["max_tokens"])
    rows = [assistant_mask(tokenizer, r["messages"]) for r in picked]
    rows = [r for r in rows if len(r[0]) <= limit_max]
    report = {
        "dataset": replay["dataset"],
        "split": args.split,
        "revision": replay["revision"],
        "seed": args.seed,
        "rows": len(rows),
        "models": {m: score_model(args.base_url, m, rows, args.workers) for m in args.models.split(",") if m},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report["models"], indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
