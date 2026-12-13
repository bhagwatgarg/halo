#!/usr/bin/env python3
"""Fail-fast host checks and model sizing for ``reproduce_eval.sh`` (stdlib only; every network call is bounded)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

GIB = 1024**3
DEFAULT_POLICY_WEIGHT_GIB = 26.2  # Ministral-3-14B in bf16, used when the size cannot be read.
DTYPE_BYTES = {"F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1}
NETWORK_TIMEOUT_S = 15.0
MIN_FREE_GIB = {"output": 2.0, "env": 15.0, "model_cache": 70.0}  # Venv + AppWorld data; both model downloads.

Urlopen = Callable[..., object]


def nearest_existing_parent(path: Path) -> Path:
    path = Path(path).expanduser().absolute()
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def check_disk(label: str, path: Path, need_gib: float) -> str | None:
    free_gib = shutil.disk_usage(str(nearest_existing_parent(path))).free / GIB
    if free_gib < need_gib:
        return f"{label}: only {free_gib:.1f} GiB free under {path} but {need_gib:.0f} GiB needed"
    return None


def check_port_free(label: str, port: int) -> str | None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            return f"{label}: port {port} is not free ({exc}); stop the other process or pass another port"
    return None


def _hf_request(url: str, urlopen: Urlopen, method: str = "GET") -> bytes:
    headers = {"User-Agent": "reproduce-eval-preflight"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, headers=headers, method=method)
    with urlopen(req, timeout=NETWORK_TIMEOUT_S) as resp:  # type: ignore[attr-defined]
        return resp.read()


def hf_endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def weight_gib(model: str, urlopen: Urlopen = urllib.request.urlopen) -> float | None:
    """Weight size in GiB of a local directory or a Hub repo, or None when it cannot be determined."""
    path = Path(model).expanduser()
    if path.is_dir():
        shards = [p for p in path.glob("*.safetensors") if p.name != "consolidated.safetensors"]
        files = shards or list(path.glob("consolidated.safetensors"))
        return sum(p.stat().st_size for p in files) / GIB if files else None
    try:
        info = json.loads(_hf_request(f"{hf_endpoint()}/api/models/{model}", urlopen))
        params = info["safetensors"]["parameters"]
        return sum(count * DTYPE_BYTES.get(dtype, 2) for dtype, count in params.items()) / GIB
    except (OSError, ValueError, KeyError, urllib.error.URLError):
        return None


def check_model(model: str, urlopen: Urlopen = urllib.request.urlopen) -> str | None:
    path = Path(model).expanduser()
    if path.exists():
        return (
            None if path.is_dir() and any(path.iterdir()) else f"model: {path} exists but is not a populated directory"
        )
    if model.count("/") != 1:
        return f"model: {model!r} is neither a local directory nor an '<org>/<name>' Hugging Face repo"
    try:
        _hf_request(f"{hf_endpoint()}/api/models/{model}", urlopen)
    except urllib.error.HTTPError as exc:
        hint = " (private or gated: export HF_TOKEN)" if exc.code in (401, 403) else ""
        return f"model: Hugging Face returned HTTP {exc.code} for {model}{hint}"
    except (OSError, urllib.error.URLError) as exc:
        return f"model: cannot reach Hugging Face within {NETWORK_TIMEOUT_S:.0f}s for {model} ({exc})"
    return None


def check_hf_file(repo: str, revision: str, filename: str, urlopen: Urlopen = urllib.request.urlopen) -> str | None:
    url = f"{hf_endpoint()}/datasets/{repo}/resolve/{revision}/{filename}"
    try:
        _hf_request(url, urlopen, method="HEAD")
    except urllib.error.HTTPError as exc:
        hint = " (private or gated: export HF_TOKEN)" if exc.code in (401, 403) else ""
        return f"eval data: HTTP {exc.code} for {url}{hint}"
    except (OSError, urllib.error.URLError) as exc:
        return f"eval data: cannot reach {url} within {NETWORK_TIMEOUT_S:.0f}s ({exc})"
    return None


def run_checks(
    *,
    output_dir: Path,
    env_root: Path | None,
    cache_dir: Path | None,
    ports: Sequence[int],
    model: str | None,
    evals_repo: str,
    evals_revision: str,
    splits: Sequence[str],
    network: bool,
    urlopen: Urlopen = urllib.request.urlopen,
) -> list[str]:
    errors = [check_disk("output dir", output_dir, MIN_FREE_GIB["output"])]
    if env_root is not None:
        errors.append(check_disk("env root", env_root, MIN_FREE_GIB["env"]))
    if cache_dir is not None:
        errors.append(check_disk("model cache", cache_dir, MIN_FREE_GIB["model_cache"]))
    errors += [check_port_free("vLLM", port) for port in ports]
    if network:
        if model is not None:
            errors.append(check_model(model, urlopen))
        errors += [check_hf_file(evals_repo, evals_revision, f"v3_2_v3_3/{s}.jsonl", urlopen) for s in splits]
    return [e for e in errors if e]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_w = sub.add_parser("weight-gib", help="print the weight size in GiB (default when unknown)")
    p_w.add_argument("model")
    p_c = sub.add_parser("check", help="exit 2 listing every failed host check")
    p_c.add_argument("--output-dir", type=Path, required=True)
    p_c.add_argument("--env-root", type=Path, default=None, help="checked only when the AppWorld env must be built")
    p_c.add_argument("--cache-dir", type=Path, default=None, help="checked only when model weights are downloaded")
    p_c.add_argument("--port", type=int, action="append", default=[])
    p_c.add_argument("--model", default=None, help="checked only when the policy is served locally")
    p_c.add_argument("--evals-repo", required=True)
    p_c.add_argument("--evals-revision", required=True)
    p_c.add_argument("--splits", required=True)
    p_c.add_argument("--no-network", action="store_true")
    args = parser.parse_args(argv)

    if args.cmd == "weight-gib":
        size = weight_gib(args.model)
        if size is None:
            sys.stderr.write(
                f"WARNING: cannot read the size of {args.model}; assuming {DEFAULT_POLICY_WEIGHT_GIB} GiB\n"
            )
        sys.stdout.write(f"{size if size is not None else DEFAULT_POLICY_WEIGHT_GIB:.2f}\n")
        return 0
    errors = run_checks(
        output_dir=args.output_dir,
        env_root=args.env_root,
        cache_dir=args.cache_dir,
        ports=args.port,
        model=args.model,
        evals_repo=args.evals_repo,
        evals_revision=args.evals_revision,
        splits=[s for s in args.splits.split(",") if s],
        network=not args.no_network,
    )
    for err in errors:
        sys.stderr.write(f"PREFLIGHT ERROR: {err}\n")
    return 2 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
