#!/usr/bin/env python
"""General-abilities canary: score an OpenAI-compatible endpoint on a frozen IFEval/MMLU/GSM8K/BFCL sample.

`build` downloads the public sets once and freezes a fixed sample (sources recorded in the file); `run` scores a
model on it. Against a vLLM checkpoint: `run --provider local_vllm --base-url <server>/v1 --model <served-name>`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.providers import estimate_cost_usd, resolve_provider_config  # noqa: E402
from projects.appworld_ul.eval.general_canary import (  # noqa: E402
    IFEVAL_CHECKERS,
    build_bfcl_tools,
    score_bfcl,
    score_gsm8k,
    score_ifeval,
    score_mmlu,
)

_PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE = _PROJECT / "eval" / "data" / "general_canary_v1.json"
SOURCES = yaml.safe_load((_PROJECT / "configs" / "general_canary_sources.yaml").read_text(encoding="utf-8"))
_MMLU_PROMPT = "{q}\n\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n\nThink briefly, then end your reply with 'Answer: <letter>'."
_GSM_PROMPT = "{q}\n\nSolve the problem step by step, then end your reply with 'Answer: <number>'."


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "general-canary/1.0"})
    for attempt in range(7):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                time.sleep(0.5)
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503) or attempt == 6:
                raise
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError(f"unreachable: {url}")


def _rows(name: str, offset: int, length: int) -> list[dict[str, Any]]:
    src = SOURCES["datasets"][name]
    q = urllib.parse.urlencode({"dataset": src["dataset"], "config": src["config"], "split": src["split"], "offset": offset, "length": length})
    return [r["row"] for r in json.loads(_get(f"{SOURCES['rows_api']}?{q}"))["rows"]]


def _rows_at(name: str, indices: list[int]) -> dict[int, dict[str, Any]]:
    """Fetch only the 100-row pages that hold ``indices``."""
    out: dict[int, dict[str, Any]] = {}
    for page in sorted({i // 100 for i in indices}):
        for j, row in enumerate(_rows(name, page * 100, 100)):
            out[page * 100 + j] = row
    return {i: out[i] for i in indices}


def build_sample(per_area: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    ifeval = [r for off in range(0, SOURCES["datasets"]["ifeval"]["rows"], 100) for r in _rows("ifeval", off, 100)]
    ifeval = [r for r in ifeval if all(i in IFEVAL_CHECKERS for i in r["instruction_id_list"])]
    items: dict[str, list[dict[str, Any]]] = {
        "ifeval": [
            {"id": f"ifeval_{r['key']}", "prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"],
             "kwargs": [{k: v for k, v in (kw or {}).items() if v is not None} for kw in r["kwargs"]]}
            for r in rng.sample(ifeval, per_area)
        ]
    }
    mmlu = []
    for idx, r in _rows_at("mmlu", sorted(rng.sample(range(SOURCES["datasets"]["mmlu"]["rows"]), per_area))).items():
        mmlu.append({"id": f"mmlu_{idx}", "subject": r["subject"], "question": r["question"], "choices": r["choices"], "answer": "ABCD"[int(r["answer"])]})
    items["mmlu"] = mmlu
    gsm = []
    for idx, r in _rows_at("gsm8k", sorted(rng.sample(range(SOURCES["datasets"]["gsm8k"]["rows"]), per_area))).items():
        gsm.append({"id": f"gsm8k_{idx}", "question": r["question"], "answer": r["answer"].rsplit("####", 1)[-1].strip()})
    items["gsm8k"] = gsm
    q_lines, a_lines = (_get(SOURCES["bfcl"][k]).decode("utf-8").splitlines() for k in ("questions", "answers"))
    answers = {a["id"]: a["ground_truth"] for a in map(json.loads, filter(None, a_lines))}
    bfcl = [json.loads(line) for line in q_lines if line.strip()]
    items["bfcl"] = [
        {"id": b["id"], "messages": b["question"][0], "functions": b["function"], "ground_truth": answers[b["id"]]}
        for b in rng.sample(bfcl, per_area)
    ]
    return {"version": 1, "seed": seed, "per_area": per_area, "sources": SOURCES, "items": items}


def _messages(area: str, item: dict[str, Any]) -> list[dict[str, str]]:
    if area == "ifeval":
        return [{"role": "user", "content": item["prompt"]}]
    if area == "mmlu":
        a, b, c, d = item["choices"]
        return [{"role": "user", "content": _MMLU_PROMPT.format(q=item["question"], a=a, b=b, c=c, d=d)}]
    if area == "gsm8k":
        return [{"role": "user", "content": _GSM_PROMPT.format(q=item["question"])}]
    return list(item["messages"])


class _Endpoint:
    def __init__(self, args: argparse.Namespace) -> None:
        self.cfg = resolve_provider_config(
            "policy",
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            config_path=args.provider_config,
            secrets_dir=args.secrets_dir,
            require_api_key=True,
        )
        self.seed, self.max_tokens, self.seed_key = args.seed, args.max_tokens, args.seed_param

    def chat(self, messages: list[dict[str, str]], tools: list[dict[str, Any]] | None) -> tuple[dict[str, Any], dict[str, int]]:
        body: dict[str, Any] = {"model": self.cfg.model, "messages": messages, "temperature": 0.0, "max_tokens": self.max_tokens}
        if self.seed_key:
            body[self.seed_key] = self.seed
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(
            f"{self.cfg.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.cfg.api_key}"},
        )
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                    data = json.loads(resp.read())
                return data["choices"][0]["message"], data.get("usage") or {}
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 5:
                    raise RuntimeError(f"HTTP {exc.code}: {exc.read()[:300]!r}") from None
                time.sleep(2 ** attempt)
        raise RuntimeError("unreachable")


def _score_one(endpoint: _Endpoint, area: str, item: dict[str, Any]) -> dict[str, Any]:
    tools = build_bfcl_tools(item["functions"]) if area == "bfcl" else None
    try:
        msg, usage = endpoint.chat(_messages(area, item), tools)
    except Exception as exc:  # recorded per item; a failed request scores as wrong
        return {"area": area, "id": item["id"], "correct": False, "error": str(exc)[:300], "usage": {}}
    text = str(msg.get("content") or "")
    if area == "bfcl":
        calls = [c.get("function") or {} for c in (msg.get("tool_calls") or [])]
        res = score_bfcl(item, calls)
        out = {"response": json.dumps(calls)[:2000]}
    else:
        res = {"ifeval": score_ifeval, "mmlu": score_mmlu, "gsm8k": score_gsm8k}[area](item, text)
        out = {"response": text[:4000]}
    return {"area": area, "id": item["id"], **res, **out, "usage": usage}


def run(args: argparse.Namespace) -> dict[str, Any]:
    sample = json.loads(Path(args.sample).read_text(encoding="utf-8"))
    endpoint = _Endpoint(args)
    jobs = [(area, item) for area in args.areas for item in sample["items"][area][: args.limit or None]]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda job: _score_one(endpoint, *job), jobs))
    by_area: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_area[r["area"]].append(r)
    p_tok = sum(int(r["usage"].get("prompt_tokens") or 0) for r in results)
    c_tok = sum(int(r["usage"].get("completion_tokens") or 0) for r in results)
    summary = {
        "provider": endpoint.cfg.provider,
        "model": endpoint.cfg.model,
        "base_url": endpoint.cfg.base_url,
        "seed": args.seed,
        "sample": str(args.sample),
        "sample_version": sample["version"],
        "areas": {
            a: {"n": len(rs), "correct": sum(bool(r["correct"]) for r in rs), "accuracy": round(sum(bool(r["correct"]) for r in rs) / len(rs), 4),
                "request_errors": sum(1 for r in rs if r.get("error"))}
            for a, rs in by_area.items()
        },
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "estimated_cost_usd": round(estimate_cost_usd(p_tok, c_tok, endpoint.cfg.pricing), 6),
    }
    summary["mean_accuracy"] = round(sum(v["accuracy"] for v in summary["areas"].values()) / max(1, len(summary["areas"])), 4)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "canary_results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    (out / "canary_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Download the public sets and freeze the fixed sample.")
    b.add_argument("--per-area", type=int, default=50)
    b.add_argument("--sample-seed", type=int, default=0)
    b.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    r = sub.add_parser("run", help="Score an OpenAI-compatible endpoint on the frozen sample.")
    r.add_argument("--provider", default="local_vllm", help="Profile in providers.yaml (base URL, key, pricing).")
    r.add_argument("--base-url", default=None, help="Override the provider's base URL (e.g. a vLLM server).")
    r.add_argument("--model", required=True)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--seed-param", default="seed", help="Request field that carries --seed (Mistral's API: random_seed; '' to omit).")
    r.add_argument("--max-tokens", type=int, default=4096)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--areas", nargs="+", default=["ifeval", "mmlu", "gsm8k", "bfcl"], choices=["ifeval", "mmlu", "gsm8k", "bfcl"])
    r.add_argument("--limit", type=int, default=0, help="Score only the first N items per area (0 = all).")
    r.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    r.add_argument("--provider-config", type=Path, default=None)
    r.add_argument("--secrets-dir", default=None)
    r.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cmd == "build":
        payload = build_sample(args.per_area, args.sample_seed)
        args.sample.parent.mkdir(parents=True, exist_ok=True)
        args.sample.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        sys.stdout.write(json.dumps({a: len(v) for a, v in payload["items"].items()}) + "\n")
        return 0
    summary = run(args)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 1 if any(v["request_errors"] for v in summary["areas"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
