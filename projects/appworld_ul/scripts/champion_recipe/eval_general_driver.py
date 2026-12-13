#!/usr/bin/env python3
"""STEP 3 Eval B: General Canary (BFCL+GSM8K+MMLU+IFEval) + UltraChat NLL/PPL driver (HF 1x H200)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from merge_utils import (  # noqa: E402
    BUCKET_ROOT,
    PRORL_CKPT_ROOT,
    extract_fork_code,
    is_merged_complete,
    log,
    stage_checkpoint_locally,
)

from projects.appworld_ul.hub_repos import EVALS_REPO  # noqa: E402

WORK = Path(os.environ.get("HALO_WORK_DIR", "/tmp/work"))
FORK_DIR = WORK / "fork"
EVAL_VENV = Path(os.environ.get("HALO_EVAL_VENV", "/opt/eval_venv"))
DEFAULT_CKPT_DIR = PRORL_CKPT_ROOT / "round_3_merged"
DEFAULT_OUT_DIR = BUCKET_ROOT / "evals" / "prorl_v3_4_r3" / "general"
DEFAULT_EVAL_PREFIX = "v3_2_v3_3/prorl_v3_4_r3/general"


def setup_eval_venv() -> Path:
    t0 = time.time()
    log("Setting up isolated eval venv (datasets, transformers, pyyaml)...")
    pkgs = [
        "datasets",
        "transformers>=5.24.1,<5.25.0",
        "tokenizers",
        "jinja2",
        "pyyaml",
        "pydantic<2.14",
        "huggingface_hub",
        "faker",
        "openai",
        "httpx",
        "sqlmodel==0.0.44",
        "sqlalchemy==2.0.58",
    ]
    uv_bin = shutil.which("uv")
    if uv_bin:
        subprocess.run([uv_bin, "venv", "--seed", str(EVAL_VENV)], check=True)
        vpy = EVAL_VENV / "bin" / "python"
        subprocess.run([uv_bin, "pip", "install", "--python", str(vpy), *pkgs], check=True)
    else:
        subprocess.run([sys.executable, "-m", "venv", str(EVAL_VENV)], check=True)
        vpy = EVAL_VENV / "bin" / "python"
        subprocess.run([str(EVAL_VENV / "bin" / "pip"), "install", "--no-cache-dir", "-q", *pkgs], check=True)
    log(f"Eval venv ready in {time.time() - t0:.1f}s")
    return vpy


def wait_for_vllm(base_url: str, wanted_model: str, proc: subprocess.Popen, timeout_s: int = 600) -> None:
    t0 = time.time()
    url = base_url.rstrip("/") + "/models"
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited prematurely with rc={proc.returncode}")
        try:
            req = urllib.request.Request(url, headers={"Authorization": "Bearer EMPTY"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ids = [x["id"] for x in data.get("data", [])]
            if wanted_model in ids:
                log(f"vLLM ready in {time.time() - t0:.1f}s; models={ids}")
                return
        except Exception:
            pass
        time.sleep(5)
    raise RuntimeError(f"Timed out waiting for vLLM {wanted_model}")


def run_logged(cmd: list[str], env: dict[str, str], log_fh) -> None:
    log("RUN: " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(FORK_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_fh.write(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed rc={rc}: {' '.join(cmd)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve merged checkpoint on vLLM and run General Canary + UltraChat NLL/PPL.")
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--eval-prefix", default=DEFAULT_EVAL_PREFIX)
    parser.add_argument("--served-model", default="base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_dir = args.ckpt_dir
    out_dir = args.out_dir
    served_model = args.served_model

    t0 = time.time()
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    for d in (WORK, FORK_DIR, out_dir):
        d.mkdir(parents=True, exist_ok=True)
    assert is_merged_complete(ckpt_dir), f"Missing/incomplete checkpoint: {ckpt_dir}"

    extract_fork_code(token, FORK_DIR)

    local_ckpt = stage_checkpoint_locally(ckpt_dir, WORK / "round_3_local")

    vllm_log = out_dir / "vllm.log"
    vllm_cmd = [
        "vllm",
        "serve",
        str(local_ckpt),
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--config-format",
        "mistral",
        "--tokenizer-mode",
        "mistral",
        "--max-model-len",
        "131072",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-prefix-caching",
        "--served-model-name",
        served_model,
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "mistral",
    ]
    log("vLLM CMD: " + " ".join(vllm_cmd))
    vllm_env = os.environ.copy()
    vllm_env["VLLM_SERVER_DEV_MODE"] = "0"
    vllm_fh = vllm_log.open("w", encoding="utf-8")
    vllm_proc = subprocess.Popen(vllm_cmd, env=vllm_env, stdout=vllm_fh, stderr=subprocess.STDOUT)

    venv_result: dict = {}

    def _run_venv() -> None:
        try:
            venv_result["vpy"] = setup_eval_venv()
        except Exception as exc:
            venv_result["err"] = exc

    venv_thread = threading.Thread(target=_run_venv, daemon=False)
    venv_thread.start()

    try:
        wait_for_vllm("http://127.0.0.1:8000/v1", served_model, vllm_proc, timeout_s=600)
        venv_thread.join()
        if "err" in venv_result:
            raise venv_result["err"]
        vpy = venv_result["vpy"]

        eval_env = os.environ.copy()
        eval_env["PYTHONPATH"] = str(FORK_DIR)
        gen_log = out_dir / "general.log"
        with gen_log.open("w", encoding="utf-8") as fh:
            log(f"=== Running general_canary.py (BFCL+GSM8K+MMLU+IFEval, seed {args.seed}, workers {args.workers}) ===")
            run_logged(
                [
                    str(vpy),
                    str(FORK_DIR / "projects" / "appworld_ul" / "scripts" / "general_canary.py"),
                    "run",
                    "--provider",
                    "local_vllm",
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    served_model,
                    "--seed",
                    str(args.seed),
                    "--workers",
                    str(args.workers),
                    "--output-dir",
                    str(out_dir / f"general_{served_model}"),
                ],
                eval_env,
                fh,
            )
            log(f"=== Running chat_loss_eval.py (UltraChat test_sft NLL/PPL, seed {args.seed}) ===")
            run_logged(
                [
                    str(vpy),
                    str(FORK_DIR / "projects" / "appworld_ul" / "scripts" / "chat_loss_eval.py"),
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--models",
                    served_model,
                    "--seed",
                    str(args.seed),
                    "--output",
                    str(out_dir / "chat_loss.json"),
                ],
                eval_env,
                fh,
            )
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()
        vllm_fh.close()
        if venv_thread.is_alive():
            venv_thread.join(timeout=10)
        if out_dir.is_dir():
            api.upload_folder(
                folder_path=str(out_dir),
                path_in_repo=args.eval_prefix,
                repo_id=EVALS_REPO,
                repo_type="dataset",
                ignore_patterns=["README.md"],
                commit_message=f"Upload {served_model} general eval outputs (HF H200)",
            )
            log(f"Uploaded {out_dir} -> {EVALS_REPO}/{args.eval_prefix}")
        log(f"Eval B (general) done in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
