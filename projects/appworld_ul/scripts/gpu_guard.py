#!/usr/bin/env python
"""Run one Modal GPU stage under a cumulative budget, one container at a time, and stop its app when it ends.

Usage: gpu_guard.py --budget-usd 6 --usd-per-hour 9.60 PHASE COMMAND [ARGS ...]. Every stage run with the same
``--state-dir`` draws on one budget, counted in wall seconds from launch to teardown; the stage's output goes to
``<state-dir>/<PHASE>.log``. A stage is stopped when the budget runs out or its log is silent for ``--stall-minutes``.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.scripts.modal_train_and_eval import APP_NAME  # noqa: E402

_MODAL_ENV = Path(__file__).resolve().with_name("modal_env.sh")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budget-usd", type=float, required=True, help="Cumulative cap over every guarded stage.")
    parser.add_argument("--usd-per-hour", type=float, required=True, help="The GPU's Modal rate, billed per second.")
    parser.add_argument("--state-dir", type=Path, default=_REPO_ROOT / "projects/appworld_ul/.cache/gpu_guard")
    parser.add_argument("--stall-minutes", type=float, default=10.0)
    parser.add_argument("phase")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if not args.command:
        parser.error("give the stage's command after PHASE")
    return args


def _modal_json(*args: str) -> list[dict]:
    """A Modal CLI listing, with the credentials and pinned CLI every Modal script here loads from modal_env.sh."""
    script = f'source "{_MODAL_ENV}" && "${{MODAL_CMD[@]}}" "$@" --json'
    out = subprocess.run(["bash", "-c", script, "_", *args], capture_output=True, text=True, timeout=120, check=True)
    return json.loads(out.stdout)


def _stop_app() -> int:
    """Stop this project's live Modal apps and return how many containers remain."""
    for _ in range(3):
        for app in _modal_json("app", "list"):
            if app["description"] == APP_NAME and not app["state"].startswith("stop"):
                script = f'source "{_MODAL_ENV}" && "${{MODAL_CMD[@]}}" app stop -y "$1"'
                subprocess.run(["bash", "-c", script, "_", app["app_id"]], timeout=120, check=False)
        remaining = len(_modal_json("container", "list"))
        if not remaining:
            return 0
        time.sleep(5)
    return remaining


def _run(command: list[str], log_path: Path, seconds_left: float, stall_s: float) -> dict:
    """Run ``command`` into ``log_path`` until it exits, the budget runs out or the log stalls; the stage's record."""
    started = time.monotonic()
    with log_path.open("ab") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=_REPO_ROOT, start_new_session=True)
        last_size, last_change = -1, started
        try:
            while True:
                try:
                    proc.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                size = log_path.stat().st_size
                if size != last_size:
                    last_size, last_change = size, time.monotonic()
                if time.monotonic() - started >= seconds_left:
                    raise TimeoutError("GPU budget reached")
                if time.monotonic() - last_change > stall_s:
                    raise TimeoutError(f"stage log silent for {stall_s / 60:.0f} minutes")
            return {"status": "done" if proc.returncode == 0 else "failed", "returncode": proc.returncode}
        except BaseException as exc:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            return {"status": "stopped", "error": str(exc) or type(exc).__name__}


def _interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # A TERM (a scheduler, a closed terminal) unwinds like Ctrl-C, so the stage and its app are stopped with the guard.
    signal.signal(signal.SIGTERM, _interrupt)
    args.state_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.state_dir / "state.json"
    budget_s = args.budget_usd / args.usd_per_hour * 3600
    with (args.state_dir / "guard.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = json.loads(state_path.read_text()) if state_path.exists() else []
        if any(r["status"] == "running" for r in records):
            raise SystemExit(f"{state_path} holds a stage still marked running; reconcile it before another stage.")
        used = sum(r.get("seconds", 0.0) for r in records)
        if used >= budget_s:
            raise SystemExit(f"The ${args.budget_usd:.2f} GPU budget in {state_path} is spent.")
        if _modal_json("container", "list"):
            raise SystemExit("Modal reports an active container; this guard runs one GPU stage at a time.")
        entry = {"phase": args.phase, "command": args.command, "status": "running", "usd_per_hour": args.usd_per_hour}
        records.append(entry)
        state_path.write_text(json.dumps(records, indent=2) + "\n")
        started = time.monotonic()
        try:
            entry.update(
                _run(args.command, args.state_dir / f"{args.phase}.log", budget_s - used, args.stall_minutes * 60)
            )
        finally:
            entry["remaining_containers"] = _stop_app()
            entry["seconds"] = time.monotonic() - started
            entry["usd"] = round(entry["seconds"] * args.usd_per_hour / 3600, 4)
            if entry["status"] == "running":
                entry["status"] = "stopped"
            state_path.write_text(json.dumps(records, indent=2) + "\n")
    return 0 if entry["status"] == "done" and entry["remaining_containers"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
