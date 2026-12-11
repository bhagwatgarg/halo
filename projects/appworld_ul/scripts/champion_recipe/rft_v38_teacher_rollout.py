#!/usr/bin/env python3
"""Step 2: Collect spotless compact Teacher solutions with <think> on HF cpu-upgrade ($0 GPU).

Runs projects/appworld_ul/scripts/rollout.py with Nebius Teacher (deepseek-ai/DeepSeek-V4.1-Flash-1017,
--enable-thinking, teacher_suffix_v4_r2.txt) across the mined pure-synthetic hard failure tasks
(Pass@2, temp 0.6, max_turns 22, max_cost_usd 4.0, workers 16, --resume).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

BUCKET_ROOT = Path(os.environ.get("HALO_BUCKET_ROOT", "/mnt/halo"))
CODE_TAR = Path(os.environ.get("HALO_CODE_TAR", str(BUCKET_ROOT / "cispo_v3_5" / "halo_code_65648d1b.tar.gz")))
RFT_DIR = Path(os.environ.get("HALO_RFT_BUCKET_DIR", str(BUCKET_ROOT / "rft_v3_8_tgc")))
TASKS_PATH = RFT_DIR / "hard_tasks_rft.jsonl"
SUFFIX_PATH = RFT_DIR / "teacher_suffix_v4_r2.txt"
OUT_DIR = RFT_DIR / "teacher_rollouts"

WORK = Path(os.environ.get("HALO_WORK_DIR", "/tmp/work"))
FORK_DIR = WORK / "fork"
LOCAL_OUT = WORK / "teacher_rollouts"


def log(msg: str) -> None:
    sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    sys.stdout.flush()


def install_deps() -> None:
    t0 = time.time()
    pkgs = [
        "appworld @ https://github.com/StonyBrookNLP/appworld/archive/42b5bcf3cd334fee33f0c37c02070a9f5807add5.tar.gz",
        "sqlmodel==0.0.44",
        "pydantic<2.14",
        "pydantic-extra-types==2.11.1",
        "fastapi==0.136.3",
        "freezegun==1.5.1",
        "sqlalchemy==2.0.58",
        "sqlalchemy-utils==0.43.0",
        "openai",
        "pyyaml",
        "packaging",
        "huggingface_hub",
        "faker",
        "orjson",
        "text2num",
    ]
    log("Installing rollout dependencies...")
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "-q", *pkgs], check=True)
    log(f"Dependencies installed in {time.time() - t0:.1f}s")


def sync_to_bucket(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file():
            tmp = dst_dir / f".{item.name}.tmp"
            shutil.copy2(item, tmp)
            os.replace(tmp, dst_dir / item.name)


def main() -> None:
    t0 = time.time()
    assert CODE_TAR.is_file(), f"Missing {CODE_TAR}"
    assert TASKS_PATH.is_file(), f"Missing {TASKS_PATH}"
    assert SUFFIX_PATH.is_file(), f"Missing {SUFFIX_PATH}"
    assert os.environ.get("NEBIUS_API_KEY"), "NEBIUS_API_KEY missing"

    for d in (WORK, FORK_DIR, LOCAL_OUT, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Restore any prior checkpoint files for --resume
    for fname in ("attempts_checkpoint.jsonl", "budget_ledger.json"):
        bsrc = OUT_DIR / fname
        if bsrc.is_file():
            shutil.copy2(bsrc, LOCAL_OUT / fname)
            log(f"Restored {fname} from bucket for --resume")

    install_deps()

    log("Extracting fork code archive...")
    with tarfile.open(CODE_TAR, "r:gz") as tf:
        tf.extractall(FORK_DIR)

    local_tasks = WORK / "hard_tasks_rft.jsonl"
    local_suffix = WORK / "teacher_suffix_v4_r2.txt"
    shutil.copy2(TASKS_PATH, local_tasks)
    shutil.copy2(SUFFIX_PATH, local_suffix)
    n_tasks = sum(1 for ln in local_tasks.read_text(encoding="utf-8").splitlines() if ln.strip())
    log(f"Staged {n_tasks} hard tasks + teacher suffix")

    stop_mon = threading.Event()

    def _monitor() -> None:
        ckpt = LOCAL_OUT / "attempts_checkpoint.jsonl"
        while not stop_mon.wait(30.0):
            if not ckpt.is_file():
                continue
            try:
                lines = [ln for ln in ckpt.read_text(encoding="utf-8").splitlines() if ln.strip()]
                tids = set()
                passed = set()
                clean = set()
                cost = 0.0
                for ln in lines:
                    r = json.loads(ln)
                    tid = str(r.get("task_id", ""))
                    tids.add(tid)
                    cost += float(r.get("cost_usd", 0.0))
                    if float(r.get("i_tgc", 0.0)) >= 1.0 and int(r.get("collateral", 0)) == 0:
                        passed.add(tid)
                        if (r.get("hygiene") or {}).get("hygiene_clean"):
                            clean.add(tid)
                elapsed_m = (time.time() - t0) / 60.0
                log(
                    f"[PROGRESS] attempts={len(lines)} tasks_seen={len(tids)}/{n_tasks} "
                    f"passed={len(passed)} clean={len(clean)} cost=${cost:.3f} elapsed={elapsed_m:.1f}m"
                )
                sync_to_bucket(LOCAL_OUT, OUT_DIR)
            except Exception as exc:
                log(f"[PROGRESS] monitor note: {exc}")

    mon = threading.Thread(target=_monitor, daemon=True)
    mon.start()

    env = os.environ.copy()
    env["PYTHONPATH"] = str(FORK_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    env["APPWORLD_RAM_BUDGET_FRACTION"] = "0.70"

    cmd = [
        sys.executable,
        str(FORK_DIR / "projects" / "appworld_ul" / "scripts" / "rollout.py"),
        "--provider",
        "nebius",
        "--dataset-jsonl",
        str(local_tasks),
        "--max-tasks",
        str(n_tasks),
        "--pass-k",
        "2",
        "--temperature",
        "0.6",
        "--retry-temperature",
        "0.6",
        "--max-turns",
        "22",
        "--policy-max-tokens",
        "4096",
        "--enable-thinking",
        "--teacher-system-suffix-file",
        str(local_suffix),
        "--max-cost-usd",
        "4.0",
        "--max-calls",
        "15000",
        "--max-total-tokens",
        "60000000",
        "--workers",
        "16",
        "--no-decision-gate-turns",
        "--no-decision-gate-episodes",
        "--no-decision-gate-agent-turns",
        "--no-require-stage3-pass",
        "--max-sft-turns",
        "18",
        "--max-sft-repl-errors",
        "1",
        "--max-sft-unexpected-api-errors",
        "0",
        "--max-sft-silent-turns",
        "0",
        "--max-sft-code-blocks-per-turn",
        "1",
        "--resume",
        "--output-dir",
        str(LOCAL_OUT),
    ]
    log("RUN: " + " ".join(cmd))
    roll_log = LOCAL_OUT / "teacher_rollout.log"
    rc = 0
    try:
        with roll_log.open("w", encoding="utf-8") as fh:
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
                fh.write(line)
            rc = proc.wait()
    finally:
        stop_mon.set()
        mon.join(timeout=10)
        sync_to_bucket(LOCAL_OUT, OUT_DIR)
        log(f"Synced all rollout outputs -> {OUT_DIR} (rc={rc}, elapsed={time.time() - t0:.1f}s)")

    if rc != 0:
        raise RuntimeError(f"rollout.py failed with rc={rc}")


if __name__ == "__main__":
    main()
