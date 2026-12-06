#!/usr/bin/env python3
"""Run one bounded Modal stage and reconcile its app/container state."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit("usage: gpu_guard.py PHASE COMMAND [ARGS ...]")
    phase, *command = sys.argv[1:]
    state_dir = Path(os.environ.get("HALO_GPU_GUARD_DIR", "/tmp/appworld_ul_gpu_guard"))
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    lock_path = state_dir / "guard.lock"
    log_path = state_dir / f"{phase}.log"
    cap_usd = float(os.environ.get("HALO_GPU_BUDGET_USD", "6"))
    rate = float(os.environ.get("HALO_B200_USD_PER_HOUR", "9.60")) / 3600.0
    max_seconds = cap_usd / rate
    modal = ["uvx", "--from", "modal", "--with", "pyyaml", "--with", "huggingface_hub", "modal"]

    def modal_json(*args: str) -> object:
        return json.loads(subprocess.run(modal + list(args) + ["--json"], check=True, text=True, capture_output=True).stdout)

    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = json.loads(state_path.read_text()) if state_path.exists() else []
        if any(row.get("status") == "running" for row in records):
            raise RuntimeError("an earlier GPU reservation is still running")
        used = sum(float(row.get("seconds", 0.0)) for row in records)
        if used >= max_seconds:
            raise RuntimeError("GPU budget exhausted")
        if modal_json("container", "list"):
            raise RuntimeError("Modal already has an active container")
        entry = {"phase": phase, "command": command, "status": "running"}
        records.append(entry)
        state_path.write_text(json.dumps(records, indent=2) + "\n")
        started = time.monotonic()
        last_log = started
        log_path.parent.mkdir(parents=True, exist_ok=True)

        def stop(_signum: int, _frame: object) -> None:
            raise TimeoutError("stage interrupted")

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        with log_path.open("ab") as log:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                last_size = 0
                while proc.poll() is None:
                    time.sleep(5)
                    elapsed = time.monotonic() - started
                    size = log_path.stat().st_size
                    if size != last_size:
                        last_size = size
                        last_log = time.monotonic()
                    if elapsed + used >= max_seconds:
                        raise TimeoutError("GPU budget reached")
                    if time.monotonic() - last_log > 600:
                        raise TimeoutError("stage log stalled for 10 minutes")
                entry.update(status="done" if proc.returncode == 0 else "failed", returncode=proc.returncode)
            except BaseException as exc:
                entry.update(status="stopped", error=str(exc))
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(12)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
            finally:
                for _ in range(3):
                    for app in modal_json("app", "list"):
                        if app.get("description") == os.environ.get("HALO_MODAL_APP", "halo-appworld-ul-ministral3-14b"):
                            subprocess.run(modal + ["app", "stop", "-y", app["app_id"]], check=False)
                    if not modal_json("container", "list"):
                        break
                    time.sleep(5)
                entry["seconds"] = time.monotonic() - started
                entry["remaining_containers"] = len(modal_json("container", "list"))
                state_path.write_text(json.dumps(records, indent=2) + "\n")
        return 0 if entry.get("status") == "done" and entry.get("remaining_containers") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
