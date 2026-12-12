"""Outbound cloud-init execution mode, HF live heartbeat/log monitor, and independent local reaper."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from projects.appworld_ul.scripts.cloud_runner.cloudrift_client import (
    DEFAULT_KEY_PATH,
    TERMINAL_STATUSES,
    CloudRiftClient,
)
from projects.appworld_ul.scripts.cloud_runner.config_builder import ConfigContractError
from projects.appworld_ul.scripts.cloud_runner.paths import load_runner_defaults
from projects.appworld_ul.scripts.cloud_runner.remote_ops import (
    HARD_MAX_COST_USD,
    compute_watchdog_seconds,
)

_DEFAULTS = load_runner_defaults()
CLOUDINIT_MAX_BYTES = 60 * 1024  # Strictly under CloudRift's 64 KiB cloudinit_user_data limit.
DEFAULT_ACTIVE_RUN_PATH = Path.home() / ".cache" / "halo_cloud_runner" / "active_run.json"
DEFAULT_BOOT_DEADMAN_S = 480.0
DEFAULT_STALE_HEARTBEAT_S = 900.0
DEFAULT_POLL_INTERVAL_S = 30.0
DEFAULT_HEARTBEAT_INTERVAL_S = 45

_SECRET_SCAN_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)
_BUNDLE_SKIP_DIRS = frozenset(
    {".venv", ".cache", ".appworld_data", "__pycache__", "experiments", ".pytest_cache", ".git"}
)
_BUNDLE_TEXT_SUFFIXES = frozenset(
    {".py", ".yaml", ".yml", ".json", ".jsonl", ".sh", ".md", ".txt", ".toml", ".cfg", ".ini", ".jinja"}
)
_ACTIVE_STAGES = frozenset(
    {"booted", "downloading_bundle", "running_pipeline", "training", "evaluating", "done", "failed"}
)


@dataclass(frozen=True)
class CloudInitBundleRef:
    """Reference to pre-uploaded secret-free runner bundle assets in a private HF repo."""

    repo_id: str
    repo_type: str
    bundle_prefix: str
    live_prefix: str
    bundle_sha256: str
    yaml_sha256: str
    pipeline_sha256: str

    @property
    def status_path_in_repo(self) -> str:
        return f"{self.live_prefix.strip('/')}/status.json"

    @property
    def master_log_path_in_repo(self) -> str:
        return f"{self.live_prefix.strip('/')}/master.log"


def resolve_execution_mode(mode: str, *, with_public_ip: bool) -> str:
    """Resolve ``auto|ssh|cloudinit``; ``auto`` always selects ``ssh`` (including port-forwarded SSH)."""
    _ = with_public_ip
    norm = mode.strip().lower()
    if norm == "auto":
        return "ssh"
    if norm in ("ssh", "cloudinit"):
        return norm
    raise ConfigContractError(f"Unsupported execution_mode={mode!r}; expected 'auto', 'ssh', or 'cloudinit'")


def _is_secret_filename(name: str) -> bool:
    low = name.lower()
    return (
        low == ".env"
        or low.startswith(".env.")
        or low.endswith(".key")
        or low.endswith(".pem")
        or "secrets" in low
    )


def build_secret_free_bundle_tarball(
    repo_root: Path,
    *,
    forbidden_values: Sequence[str] = (),
) -> tuple[bytes, str]:
    """Build a deterministic, secret-free ``tar.gz`` of ``projects/appworld_ul`` and return ``(bytes, sha256)``."""
    project_abs = repo_root / "projects" / "appworld_ul"
    if not project_abs.is_dir():
        raise ConfigContractError(f"Missing project directory for bundle: {project_abs}")

    non_empty_forbidden = [v for v in forbidden_values if v and len(v) >= 8]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for item in sorted(project_abs.rglob("*")):
            if any(part in _BUNDLE_SKIP_DIRS for part in item.parts):
                continue
            if not item.is_file() or item.is_symlink():
                continue
            if item.suffix == ".bundle" or _is_secret_filename(item.name):
                continue
            raw = item.read_bytes()
            if item.suffix in _BUNDLE_TEXT_SUFFIXES:
                text = raw.decode("utf-8", errors="ignore")
                if _SECRET_SCAN_RE.search(text):
                    raise ConfigContractError(f"Refusing to pack potential secret found in {item}")
                for secret_val in non_empty_forbidden:
                    if secret_val in text:
                        raise ConfigContractError(f"Refusing to pack local secret value found in {item}")
            arcname = item.relative_to(repo_root).as_posix()
            info = tf.gettarinfo(str(item), arcname=arcname)
            tf.addfile(info, io.BytesIO(raw))

    tar_bytes = buf.getvalue()
    return tar_bytes, hashlib.sha256(tar_bytes).hexdigest()


def upload_cloudinit_bundle_to_hf(
    *,
    hf_api: Any,
    repo_root: Path,
    evals_repo: str,
    bundle_prefix: str,
    live_prefix: str,
    yaml_text: str,
    pipeline_script: str,
    repo_type: str = "dataset",
    forbidden_values: Sequence[str] = (),
) -> CloudInitBundleRef:
    """Verify HF repo is private, then pre-upload secret-free bundle tarball, YAML, and pipeline script."""
    info = hf_api.repo_info(evals_repo, repo_type=repo_type)
    if not bool(getattr(info, "private", False)):
        raise ConfigContractError(
            f"Refusing to upload cloudinit bundle to non-private HF repo {evals_repo!r} (repo_type={repo_type!r})"
        )

    non_empty_forbidden = [v for v in forbidden_values if v and len(v) >= 8]
    for label, text in (("cispo_v5_r64_v2.yaml", yaml_text), ("host_pipeline.sh", pipeline_script)):
        if _SECRET_SCAN_RE.search(text) or any(sv in text for sv in non_empty_forbidden):
            raise ConfigContractError(f"Refusing to upload {label}: secret detected")

    tar_bytes, bundle_sha = build_secret_free_bundle_tarball(repo_root, forbidden_values=forbidden_values)
    yaml_bytes = yaml_text.encode("utf-8")
    pipe_bytes = pipeline_script.encode("utf-8")
    b_prefix = bundle_prefix.strip("/")
    l_prefix = live_prefix.strip("/")

    uploads = (
        ("project_bundle.tar.gz", tar_bytes),
        ("cispo_v5_r64_v2.yaml", yaml_bytes),
        ("host_pipeline.sh", pipe_bytes),
    )
    for fname, payload in uploads:
        hf_api.upload_file(
            path_or_fileobj=payload,
            path_in_repo=f"{b_prefix}/{fname}",
            repo_id=evals_repo,
            repo_type=repo_type,
            commit_message=f"Pre-upload cloudinit bundle asset {fname}",
        )

    return CloudInitBundleRef(
        repo_id=evals_repo,
        repo_type=repo_type,
        bundle_prefix=b_prefix,
        live_prefix=l_prefix,
        bundle_sha256=bundle_sha,
        yaml_sha256=hashlib.sha256(yaml_bytes).hexdigest(),
        pipeline_sha256=hashlib.sha256(pipe_bytes).hexdigest(),
    )


def _render_cloudinit_entry_script(
    *,
    run_id: str,
    bundle_ref: CloudInitBundleRef,
    work_dir: Path,
    heartbeat_interval_s: int = DEFAULT_HEARTBEAT_INTERVAL_S,
    ckpt_repo_id: str | None = None,
    ckpt_prefix: str | None = None,
) -> str:
    """Render ``/usr/local/bin/halo_cloudinit_entry.sh`` executed detached by cloud-init."""
    resolved_ckpt_repo = ckpt_repo_id or _DEFAULTS["sft_adapters_repo"]
    resolved_ckpt_prefix = (ckpt_prefix or _DEFAULTS["hf_ckpt_prefix"]).strip("/")
    return f"""#!/usr/bin/env bash
set -uo pipefail

set -a
[ -f /etc/environment ] && source /etc/environment || true
source /root/.halo_secrets.env
set +a
export NO_PROXY="127.0.0.1,localhost,${{NO_PROXY:-}}"
export no_proxy="127.0.0.1,localhost,${{no_proxy:-}}"

export HALO_RUN_ID={shlex.quote(run_id)}
export HALO_HF_REPO={shlex.quote(bundle_ref.repo_id)}
export HALO_HF_REPO_TYPE={shlex.quote(bundle_ref.repo_type)}
export HALO_BUNDLE_PREFIX={shlex.quote(bundle_ref.bundle_prefix)}
export HALO_LIVE_PREFIX={shlex.quote(bundle_ref.live_prefix)}
export HALO_BUNDLE_SHA256={shlex.quote(bundle_ref.bundle_sha256)}
export HALO_CKPT_REPO={shlex.quote(resolved_ckpt_repo)}
export HALO_CKPT_PREFIX={shlex.quote(resolved_ckpt_prefix)}
export HALO_WORK_DIR={shlex.quote(str(work_dir))}
export HALO_HEARTBEAT_S={int(heartbeat_interval_s)}
export HALO_STARTED_AT=$(date +%s)

echo "[$(date +%H:%M:%S)] halo_cloudinit_entry starting run_id=$HALO_RUN_ID"

# 1. Fast bootstrap: ensure huggingface_hub is importable (<30s).
if ! python3 -c "import huggingface_hub" >/dev/null 2>&1; then
  if ! python3 -m pip install --break-system-packages -q huggingface_hub >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq python3-pip >/dev/null 2>&1 || true
    python3 -m pip install --break-system-packages -q huggingface_hub
  fi
fi

# 2. Disk safeguard: if work_dir filesystem has <150 GiB free and a bigger NVMe mount exists, symlink it.
python3 - <<'PY'
import json, os, shutil, subprocess
from pathlib import Path

work_dir = Path(os.environ["HALO_WORK_DIR"])
parent = work_dir.parent if not work_dir.exists() else work_dir
cur_free = shutil.disk_usage(parent).free
min_free = 150 * 1024**3
best_mnt, best_free = None, cur_free
skip_fs = {{"tmpfs", "devtmpfs", "squashfs", "overlay", "proc", "sysfs", "cgroup", "cgroup2", "efivarfs"}}
if cur_free < min_free:
    for line in Path("/proc/mounts").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        dev, mnt, fstype = parts[0], parts[1], parts[2]
        if fstype in skip_fs or mnt.startswith(("/boot", "/snap", "/proc", "/sys", "/dev")):
            continue
        if not dev.startswith("/dev/"):
            continue
        try:
            free = shutil.disk_usage(mnt).free
        except OSError:
            continue
        if free >= min_free and free > best_free:
            best_mnt, best_free = mnt, free
if best_mnt:
    target = Path(best_mnt) / "halo_work"
    target.mkdir(parents=True, exist_ok=True)
    if not work_dir.exists():
        work_dir.symlink_to(target)
    elif work_dir.is_dir() and not work_dir.is_symlink() and not any(work_dir.iterdir()):
        work_dir.rmdir()
        work_dir.symlink_to(target)
    print(f"Symlinked {{work_dir}} -> {{target}} ({{best_free / 1024**3:.1f}} GiB free)")
    if cur_free < 80 * 1024**3 and best_free >= 200 * 1024**3:
        djson = Path("/etc/docker/daemon.json")
        cfg = json.loads(djson.read_text(encoding="utf-8")) if djson.is_file() else {{}}
        cfg["data-root"] = str(Path(best_mnt) / "docker")
        djson.parent.mkdir(parents=True, exist_ok=True)
        djson.write_text(json.dumps(cfg, indent=2) + "\\n", encoding="utf-8")
        subprocess.run(["systemctl", "restart", "docker"], check=False)
else:
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using {{work_dir}} directly ({{cur_free / 1024**3:.1f}} GiB free)")
PY

mkdir -p "$HALO_WORK_DIR/repo" "$HALO_WORK_DIR/checkpoints" "$HALO_WORK_DIR/evals"
STAGE_FILE="$HALO_WORK_DIR/.current_stage"
echo "booted" > "$STAGE_FILE"

cat > /usr/local/bin/halo_hf_status.py <<'PY'
import json, os, re, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi

def _run(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=15).strip()
    except Exception as exc:
        return f"err: {{exc}}"

def _tail(path, n):
    if not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\\n".join(lines[-n:])
    except Exception:
        return ""

def _best_log(work_dir):
    for p in (work_dir / "master.log", work_dir / "pipeline.log", Path("/var/log/halo_cloudinit.log")):
        if p.is_file() and p.stat().st_size > 0:
            return p
    return Path("/var/log/halo_cloudinit.log")

def _ckpts(work_dir):
    d = work_dir / "checkpoints"
    if not d.is_dir():
        return []
    out = []
    for c in d.iterdir():
        if c.is_dir() and re.match(r"^checkpoint-\\d+$", c.name):
            out.append(c.name)
    return sorted(out, key=lambda s: int(s.split("-")[1]))

def post_status(api, stage, exit_code=None, tail_n=60, upload_logs=False):
    work_dir = Path(os.environ["HALO_WORK_DIR"])
    started = float(os.environ.get("HALO_STARTED_AT", "0") or 0)
    now = time.time()
    best = _best_log(work_dir)
    payload = {{
        "run_id": os.environ["HALO_RUN_ID"],
        "stage": stage,
        "started_at": started,
        "updated_at": now,
        "elapsed_s": round(max(0.0, now - started), 1),
        "exit_code": exit_code,
        "gpu_stats": _run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"]),
        "df_h": _run(["df", "-h"]),
        "uptime": _run(["uptime"]),
        "checkpoints_found": _ckpts(work_dir),
        "last_60_lines": _tail(best, 60),
    }}
    if tail_n > 60:
        payload["last_100_lines"] = _tail(best, tail_n)
    repo = os.environ["HALO_HF_REPO"]
    rtype = os.environ["HALO_HF_REPO_TYPE"]
    lprefix = os.environ["HALO_LIVE_PREFIX"].strip("/")
    api.upload_file(
        path_or_fileobj=(json.dumps(payload, indent=2) + "\\n").encode("utf-8"),
        path_in_repo=f"{{lprefix}}/status.json",
        repo_id=repo,
        repo_type=rtype,
        commit_message=f"Heartbeat {{stage}} ({{os.environ['HALO_RUN_ID']}})",
    )
    if upload_logs:
        if best.is_file():
            api.upload_file(
                path_or_fileobj=str(best),
                path_in_repo=f"{{lprefix}}/master.log",
                repo_id=repo,
                repo_type=rtype,
                commit_message=f"Stream master.log ({{os.environ['HALO_RUN_ID']}})",
            )
        for extra_name, extra_path in (
            ("pipeline.log", work_dir / "pipeline.log"),
            ("halo_cloudinit.log", Path("/var/log/halo_cloudinit.log")),
        ):
            if extra_path.is_file() and extra_path.stat().st_size > 0:
                api.upload_file(
                    path_or_fileobj=str(extra_path),
                    path_in_repo=f"{{lprefix}}/{{extra_name}}",
                    repo_id=repo,
                    repo_type=rtype,
                    commit_message=f"Stream {{extra_name}} ({{os.environ['HALO_RUN_ID']}})",
                )

def flush_checkpoints(api):
    work_dir = Path(os.environ["HALO_WORK_DIR"])
    d = work_dir / "checkpoints"
    if not d.is_dir():
        return
    repo = os.environ["HALO_CKPT_REPO"]
    prefix = os.environ["HALO_CKPT_PREFIX"].strip("/")
    for name in _ckpts(work_dir):
        cdir = d / name
        if not ((cdir / "adapter_model.safetensors").is_file() and (cdir / "adapter_config.json").is_file()):
            continue
        readme = cdir / "README.md"
        if readme.exists():
            readme.unlink()
        try:
            api.upload_folder(
                folder_path=str(cdir),
                path_in_repo=f"{{prefix}}/{{name}}",
                repo_id=repo,
                repo_type="model",
                ignore_patterns=["README.md"],
                commit_message=f"Flush {{name}} before VM exit",
            )
        except Exception:
            for fname in ("adapter_model.safetensors", "adapter_config.json"):
                fp = cdir / fname
                if fp.is_file():
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=f"{{prefix}}/{{name}}/{{fname}}",
                        repo_id=repo,
                        repo_type="model",
                        commit_message=f"Flush {{name}}/{{fname}} before VM exit",
                    )

def main():
    api = HfApi(token=os.environ["HF_TOKEN"])
    mode = sys.argv[1]
    if mode == "once":
        stage = sys.argv[2]
        rc = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "" else None
        post_status(api, stage, exit_code=rc, tail_n=60, upload_logs=False)
    elif mode == "loop":
        interval = int(os.environ.get("HALO_HEARTBEAT_S", "45"))
        stage_file = Path(os.environ["HALO_WORK_DIR"]) / ".current_stage"
        while True:
            time.sleep(interval)
            stage = stage_file.read_text(encoding="utf-8").strip() if stage_file.is_file() else "running"
            try:
                post_status(api, stage, exit_code=None, tail_n=60, upload_logs=True)
            except Exception as exc:
                print(f"heartbeat error: {{exc}}", flush=True)
    elif mode == "final":
        rc = int(sys.argv[2])
        try:
            flush_checkpoints(api)
        except Exception as exc:
            print(f"final ckpt flush error: {{exc}}", flush=True)
        stage = "done" if rc == 0 else "failed"
        post_status(api, stage, exit_code=rc, tail_n=100, upload_logs=True)

if __name__ == "__main__":
    main()
PY

# 3. IMMEDIATELY post stage="booted" to HF so host boot deadman is satisfied!
python3 /usr/local/bin/halo_hf_status.py once booted || true

# 4. Start background heartbeat + log uploader loop every 45s.
python3 /usr/local/bin/halo_hf_status.py loop >> /var/log/halo_cloudinit.log 2>&1 &
HB_PID=$!
FINAL_RC=1

on_exit() {{
  local trap_rc=$?
  local eff_rc="$FINAL_RC"
  if [ "$trap_rc" -ne 0 ] && [ "$eff_rc" -eq 0 ]; then
    eff_rc="$trap_rc"
  fi
  kill "$HB_PID" >/dev/null 2>&1 || true
  wait "$HB_PID" >/dev/null 2>&1 || true
  python3 /usr/local/bin/halo_hf_status.py final "$eff_rc" || true
}}
trap on_exit EXIT

# 5. Download secret-free runner bundle from HF, verify SHA256, and unpack into $HALO_WORK_DIR.
echo "downloading_bundle" > "$STAGE_FILE"
python3 - <<'PY'
import hashlib, os, shutil, tarfile
from pathlib import Path
from huggingface_hub import hf_hub_download

tok = os.environ["HF_TOKEN"]
repo = os.environ["HALO_HF_REPO"]
rtype = os.environ["HALO_HF_REPO_TYPE"]
bprefix = os.environ["HALO_BUNDLE_PREFIX"].strip("/")
expected_sha = os.environ["HALO_BUNDLE_SHA256"]
work_dir = Path(os.environ["HALO_WORK_DIR"])

tar_path = Path(hf_hub_download(repo_id=repo, filename=f"{{bprefix}}/project_bundle.tar.gz", repo_type=rtype, token=tok))
actual_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
if actual_sha != expected_sha:
    raise RuntimeError(f"Bundle SHA256 mismatch: expected {{expected_sha}}, got {{actual_sha}}")
with tarfile.open(tar_path, "r:gz") as tf:
    tf.extractall(path=work_dir / "repo")

yaml_path = Path(hf_hub_download(repo_id=repo, filename=f"{{bprefix}}/cispo_v5_r64_v2.yaml", repo_type=rtype, token=tok))
shutil.copy2(yaml_path, work_dir / "train_cispo.yaml")

pipe_path = Path(hf_hub_download(repo_id=repo, filename=f"{{bprefix}}/host_pipeline.sh", repo_type=rtype, token=tok))
shutil.copy2(pipe_path, work_dir / "run_pipeline.sh")
os.chmod(work_dir / "run_pipeline.sh", 0o700)
print("Bundle verified and unpacked successfully")
PY
DL_RC=$?
if [ "$DL_RC" -ne 0 ]; then
  FINAL_RC=$DL_RC
  exit "$FINAL_RC"
fi

umask 077
cp /root/.halo_secrets.env "$HALO_WORK_DIR/.env.secrets"
chmod 0600 "$HALO_WORK_DIR/.env.secrets"

# 6. Execute host Docker pipeline script (halo:blackwell-1.3.0 + vLLM + CheckpointUploader + dev_ul_45).
echo "running_pipeline" > "$STAGE_FILE"
bash "$HALO_WORK_DIR/run_pipeline.sh" > "$HALO_WORK_DIR/pipeline.log" 2>&1
PIPE_RC=$?
if [ "$PIPE_RC" -ne 0 ]; then
  FINAL_RC=$PIPE_RC
elif [ -f "$HALO_WORK_DIR/run.rc" ]; then
  RUN_RC_VAL=$(tr -d '[:space:]' < "$HALO_WORK_DIR/run.rc")
  FINAL_RC=${{RUN_RC_VAL:-0}}
else
  FINAL_RC=0
fi
exit "$FINAL_RC"
"""


def build_cloudinit_user_data(
    *,
    run_id: str,
    secrets_env: str,
    bundle_ref: CloudInitBundleRef,
    work_dir: Path,
    heartbeat_interval_s: int = DEFAULT_HEARTBEAT_INTERVAL_S,
    ckpt_repo_id: str | None = None,
    ckpt_prefix: str | None = None,
) -> str:
    """Build and validate a minimal ``#cloud-config`` YAML (<= 60 KiB) for CloudRift ``cloudinit_user_data``."""
    entry_script = _render_cloudinit_entry_script(
        run_id=run_id,
        bundle_ref=bundle_ref,
        work_dir=work_dir,
        heartbeat_interval_s=heartbeat_interval_s,
        ckpt_repo_id=ckpt_repo_id,
        ckpt_prefix=ckpt_prefix,
    )
    doc = {
        "write_files": [
            {
                "path": "/root/.halo_secrets.env",
                "permissions": "0600",
                "owner": "root:root",
                "encoding": "b64",
                "content": base64.b64encode(secrets_env.encode("utf-8")).decode("ascii"),
            },
            {
                "path": "/usr/local/bin/halo_cloudinit_entry.sh",
                "permissions": "0700",
                "owner": "root:root",
                "encoding": "b64",
                "content": base64.b64encode(entry_script.encode("utf-8")).decode("ascii"),
            },
        ],
        "runcmd": [
            [
                "bash",
                "-lc",
                "setsid nohup /usr/local/bin/halo_cloudinit_entry.sh >/var/log/halo_cloudinit.log 2>&1 < /dev/null &",
            ]
        ],
    }
    rendered = "#cloud-config\n" + yaml.safe_dump(doc, sort_keys=False, width=1000)
    size_bytes = len(rendered.encode("utf-8"))
    if size_bytes > CLOUDINIT_MAX_BYTES:
        raise ConfigContractError(
            f"cloudinit_user_data size {size_bytes} exceeds {CLOUDINIT_MAX_BYTES} byte cap (CloudRift 64 KiB limit)"
        )
    parsed = yaml.safe_load(rendered)
    if not isinstance(parsed, dict) or "write_files" not in parsed or "runcmd" not in parsed:
        raise ConfigContractError("Generated cloudinit_user_data failed YAML structure verification")
    return rendered


def fetch_hf_live_status(
    *,
    repo_id: str,
    status_path_in_repo: str,
    hf_token: str,
    repo_type: str = "dataset",
    timeout_s: float = 20.0,
) -> dict[str, Any] | None:
    """Fetch fresh ``live/status.json`` directly from HF Hub without local cache staleness."""
    from huggingface_hub import hf_hub_url  # noqa: PLC0415

    url = hf_hub_url(repo_id=repo_id, filename=status_path_in_repo, repo_type=repo_type)
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {hf_token}",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def monitor_cloudinit_run(
    *,
    client: CloudRiftClient,
    instance_id: str,
    run_id: str,
    hourly_usd: float,
    max_cost_usd: float = HARD_MAX_COST_USD,
    fetch_status: Callable[[], dict[str, Any] | None],
    boot_deadman_s: float = DEFAULT_BOOT_DEADMAN_S,
    stale_heartbeat_s: float = DEFAULT_STALE_HEARTBEAT_S,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    active_timeout_s: float = 600.0,
    rent_started_monotonic: float | None = None,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Poll HF ``live/status.json`` with zero SSH, enforcing all 4 host kill switches."""
    cost_cap_s = compute_watchdog_seconds(max_cost_usd=max_cost_usd, hourly_usd=hourly_usd)
    rent_start = clock_fn() if rent_started_monotonic is None else rent_started_monotonic

    # Wait for VM to become Active (aborting immediately on terminal status or cost cap).
    active_deadline = rent_start + active_timeout_s
    while True:
        now = clock_fn()
        if now - rent_start >= cost_cap_s:
            return {"kill_reason": "cost_cap", "train_rc": 124, "eval_ran": False, "last_status": None}
        inst = client.get_instance(instance_id)
        if inst is not None:
            vm_status = str(inst.get("status") or "")
            if vm_status in TERMINAL_STATUSES:
                return {
                    "kill_reason": f"vm_terminal_{vm_status.lower()}",
                    "train_rc": 1,
                    "eval_ran": False,
                    "last_status": None,
                }
            if vm_status == "Active":
                break
        if now >= active_deadline:
            return {"kill_reason": "active_timeout", "train_rc": 1, "eval_ran": False, "last_status": None}
        sleep_fn(min(poll_interval_s, 10.0))

    active_at = clock_fn()
    booted_seen = False
    last_remote_updated_at: Any = None
    last_progress_mono = active_at
    last_status: dict[str, Any] | None = None

    while True:
        now = clock_fn()

        # Kill switch 4: hard $10 cost cap wall-clock deadline.
        if now - rent_start >= cost_cap_s:
            return {
                "kill_reason": "cost_cap",
                "train_rc": 124,
                "eval_ran": False,
                "last_status": last_status,
            }

        inst = client.get_instance(instance_id)
        if inst is not None:
            vm_status = str(inst.get("status") or "")
            if vm_status in TERMINAL_STATUSES:
                return {
                    "kill_reason": f"vm_terminal_{vm_status.lower()}",
                    "train_rc": 1,
                    "eval_ran": False,
                    "last_status": last_status,
                }

        raw_status = fetch_status()
        if isinstance(raw_status, Mapping) and raw_status.get("run_id") == run_id:
            last_status = dict(raw_status)
            stage = str(raw_status.get("stage") or "")
            remote_updated = raw_status.get("updated_at")
            if not booted_seen and stage in _ACTIVE_STAGES:
                booted_seen = True
                last_remote_updated_at = remote_updated
                last_progress_mono = now
            elif remote_updated is not None and remote_updated != last_remote_updated_at:
                last_remote_updated_at = remote_updated
                last_progress_mono = now

            # Kill switch 1: stage in ("done", "failed") -> terminate immediately.
            if stage in ("done", "failed"):
                rc = raw_status.get("exit_code")
                resolved_rc = int(rc) if isinstance(rc, int) else (0 if stage == "done" else 1)
                return {
                    "kill_reason": f"stage_{stage}",
                    "train_rc": resolved_rc,
                    "eval_ran": stage == "done",
                    "last_status": last_status,
                }

        # Kill switch 2: boot deadman (480s after Active with no fresh matching heartbeat).
        if not booted_seen and (now - active_at) >= boot_deadman_s:
            return {
                "kill_reason": "boot_deadman",
                "train_rc": 1,
                "eval_ran": False,
                "last_status": last_status,
            }

        # Kill switch 3: stale heartbeat (900s with no updated_at advance).
        if booted_seen and (now - last_progress_mono) >= stale_heartbeat_s:
            return {
                "kill_reason": "stale_heartbeat",
                "train_rc": 1,
                "eval_ran": False,
                "last_status": last_status,
            }

        sleep_fn(poll_interval_s)


# ---------------------------------------------------------------------------
# Active-run persistence + independent detached local reaper
# ---------------------------------------------------------------------------


def write_active_run_file(path: Path, record: Mapping[str, Any]) -> None:
    """Atomically persist active CloudRift rental metadata so an independent reaper can recover it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dict(record), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def remove_active_run_file(path: Path) -> None:
    """Remove ``active_run.json`` after verified VM teardown."""
    if path.exists():
        path.unlink()


def _default_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def run_reaper_loop(
    *,
    active_run_path: Path,
    client: CloudRiftClient,
    poll_interval_s: float = 15.0,
    terminal_grace_s: float = 60.0,
    pid_alive_fn: Callable[[int], bool] = _default_pid_alive,
    clock_fn: Callable[[], float] = time.time,
    sleep_fn: Callable[[float], None] = time.sleep,
    fetch_status: Callable[[], dict[str, Any] | None] | None = None,
) -> str:
    """Watch ``active_run.json``, parent PID, hard deadline, and HF status; reap VM if parent dies or stalls."""
    terminal_seen_at: float | None = None
    while True:
        if not active_run_path.is_file():
            return "cleaned_up"
        try:
            rec = json.loads(active_run_path.read_text(encoding="utf-8"))
        except Exception:
            sleep_fn(poll_interval_s)
            continue

        instance_id = str(rec["instance_id"])
        hourly_usd = float(rec["hourly_usd"])
        max_cost_usd = float(rec.get("max_cost_usd", HARD_MAX_COST_USD))
        started_at = float(rec["started_at"])
        run_id = str(rec["run_id"])
        parent_pid = int(rec["pid"])
        deadline_epoch = started_at + compute_watchdog_seconds(max_cost_usd=max_cost_usd, hourly_usd=hourly_usd)
        now = clock_fn()

        reason: str | None = None
        if not pid_alive_fn(parent_pid):
            reason = "parent_dead"
        elif now >= deadline_epoch:
            reason = "deadline_exceeded"
        elif fetch_status is not None:
            st = fetch_status()
            if isinstance(st, Mapping) and st.get("run_id") == run_id and st.get("stage") in ("done", "failed"):
                if terminal_seen_at is None:
                    terminal_seen_at = now
                elif now - terminal_seen_at >= terminal_grace_s:
                    reason = f"hf_terminal_{st.get('stage')}"

        if reason is not None:
            client.terminate_and_verify(instance_id)
            remove_active_run_file(active_run_path)
            return reason

        sleep_fn(poll_interval_s)


def spawn_detached_reaper(
    *,
    active_run_path: Path,
    key_path: Path,
    repo_root: Path,
    run_id: str,
    poll_interval_s: float = 15.0,
) -> subprocess.Popen[bytes]:
    """Launch an independent detached reaper process immune to parent SIGKILL/SIGTERM."""
    log_path = active_run_path.parent / f"reaper_{run_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    cmd = [
        sys.executable,
        "-m",
        "projects.appworld_ul.scripts.cloud_runner.cloudinit_mode",
        "reap",
        "--active-run-file",
        str(active_run_path),
        "--key-path",
        str(key_path),
        "--poll-interval",
        str(poll_interval_s),
    ]
    logf = log_path.open("ab")
    try:
        return subprocess.Popen(
            cmd,
            stdout=logf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
            close_fds=True,
        )
    finally:
        logf.close()


def _read_hf_token_if_available() -> str | None:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    hf_env = Path.home() / ".config" / "secrets" / "halo" / "huggingface.env"
    if not hf_env.is_file():
        return None
    raw = hf_env.read_text(encoding="utf-8").strip()
    return raw.split("=", 1)[1].strip().strip('"').strip("'") if "=" in raw else raw


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent CloudRift local reaper process.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_reap = sub.add_parser("reap")
    p_reap.add_argument("--active-run-file", type=Path, default=DEFAULT_ACTIVE_RUN_PATH)
    p_reap.add_argument("--key-path", type=Path, default=DEFAULT_KEY_PATH)
    p_reap.add_argument("--poll-interval", type=float, default=15.0)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "reap":
        if not args.active_run_file.is_file():
            return 0
        rec = json.loads(args.active_run_file.read_text(encoding="utf-8"))
        client = CloudRiftClient(key_path=args.key_path, max_attempts=1)
        hf_tok = _read_hf_token_if_available()
        status_repo = rec.get("hf_repo_id")
        status_path = rec.get("hf_status_path")
        fetch_fn = None
        if hf_tok and status_repo and status_path:
            fetch_fn = lambda: fetch_hf_live_status(  # noqa: E731
                repo_id=str(status_repo),
                status_path_in_repo=str(status_path),
                hf_token=hf_tok,
                repo_type=str(rec.get("hf_repo_type", "dataset")),
            )
        reason = run_reaper_loop(
            active_run_path=args.active_run_file,
            client=client,
            poll_interval_s=args.poll_interval,
            fetch_status=fetch_fn,
        )
        sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] reaper exited: reason={reason}\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
