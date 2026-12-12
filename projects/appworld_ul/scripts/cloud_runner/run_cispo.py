"""Single CLI entrypoint for CloudRift CISPO runs (2x >=80GB and 4x L40S 48GB; --dry-run is $0).

Topologies:
  - ``2x_80gb``: GPU 0 Halo trainer (1 rank) + GPU 1 vLLM server (TP=1), >= 80 GB VRAM per GPU.
  - ``4x_l40s_48gb``: GPUs 0,1 Halo trainer (torchrun --nproc_per_node=2 FSDP2, ga=8 -> 16 gens/step)
    + GPUs 2,3 vLLM server (TP=2, --gpu-memory-utilization 0.85), 4x 48 GB L40S.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from projects.appworld_ul.scripts.cloud_runner.cloudinit_mode import (
    DEFAULT_ACTIVE_RUN_PATH,
    CloudInitBundleRef,
    build_cloudinit_user_data,
    fetch_hf_live_status,
    monitor_cloudinit_run,
    remove_active_run_file,
    resolve_execution_mode,
    spawn_detached_reaper,
    upload_cloudinit_bundle_to_hf,
    write_active_run_file,
)
from projects.appworld_ul.scripts.cloud_runner.cloudrift_client import (
    DEFAULT_KEY_PATH,
    HALO_VLLM_IMAGE,
    MIN_VRAM_14B_BF16_GB,
    CloudRiftClient,
    GpuOffer,
    SshTarget,
    pick_priority_2x_offer,
    resolve_docker_image_for_gpu,
)
from projects.appworld_ul.scripts.cloud_runner.config_builder import (
    DEFAULT_TRAINER_PIP_PACKAGES,
    DEFAULT_USER_SIM_MODEL,
    DEFAULT_USER_SIM_PROVIDER,
    TOPOLOGY_2X_80GB,
    TOPOLOGY_4X_L40S_48GB,
    CispoRunSpec,
    ConfigContractError,
    GpuTopology,
    build_cispo_config,
    render_cispo_yaml,
    resolve_topology,
    validate_runner_bundle,
)
from projects.appworld_ul.scripts.cloud_runner.paths import WorkPaths, load_runner_defaults
from projects.appworld_ul.scripts.cloud_runner.remote_ops import (
    CHAMPION_RFT_V3_8_ADAPTER_CHAIN,
    HARD_MAX_COST_USD,
    build_remote_stage_commands,
    compute_watchdog_seconds,
    resolve_adapter_chain,
)

_DEFAULTS = load_runner_defaults()
LOCKED_USER_SIM_PROVIDER = _DEFAULTS["locked_user_sim_provider"]
LOCKED_USER_SIM_MODEL = _DEFAULTS["locked_user_sim_model"]
RUNNER_DIR = Path(__file__).resolve().parent
REPO_ROOT = RUNNER_DIR.parents[3]
RUNNER_BUNDLE_FILES: tuple[Path, ...] = (
    RUNNER_DIR / "__init__.py",
    RUNNER_DIR / "defaults.yaml",
    RUNNER_DIR / "paths.py",
    RUNNER_DIR / "cloudrift_client.py",
    RUNNER_DIR / "cloudinit_mode.py",
    RUNNER_DIR / "config_builder.py",
    RUNNER_DIR / "remote_ops.py",
    RUNNER_DIR / "run_cispo.py",
)

DEFAULT_DRY_RUN_INSTANCE_TYPE = "rtxpro6000-11-50-500-1l.2"
DEFAULT_DRY_RUN_COST_PER_HOUR_USD = 2.68
DEFAULT_L40S_4X_INSTANCE_TYPE = "l40s-24c-kn.4"
DEFAULT_L40S_4X_COST_PER_HOUR_USD = 2.60
DEFAULT_L40S_4X_DC = "ap-east-tw-kn-2"
DEFAULT_WARM_BOOT_VOLUME_ID = "cd055d0e-f5ce-11f1-bb53-cf7eccd7c0c8"
DEFAULT_LOCAL_LOG_ROOT = Path.home() / ".cache" / "halo_cloud_runner" / "logs"
SECRETS_DIR = Path.home() / ".config" / "secrets" / "halo"

RemoteExecutorFn = Callable[[SshTarget, CispoRunSpec], dict[str, Any]]


def _enforce_vram_floor(min_vram_gb: float, topology: GpuTopology) -> None:
    if min_vram_gb < topology.min_vram_gb:
        raise ConfigContractError(
            f"14B BF16 {topology.name} topology requires >= {topology.min_vram_gb} GB VRAM per GPU; "
            f"got min_vram_gb={min_vram_gb}"
        )


def build_detached_remote_launcher(
    paths: WorkPaths,
    *,
    topology: GpuTopology = TOPOLOGY_2X_80GB,
) -> str:
    """Build a ``setsid`` + ``nohup`` detached launcher immune to SSH disconnects."""
    stages = build_remote_stage_commands(paths, topology=topology)
    script = " && ".join(
        [
            f"mkdir -p {shlex.quote(str(paths.work_dir))} {shlex.quote(str(paths.checkpoints_dir))} {shlex.quote(str(paths.evals_dir))}",
            stages["download_assets"],
            stages["fold_adapter"],
            stages["train_cispo"],
        ]
    )
    return f"setsid nohup bash -lc {shlex.quote(script)} >> {shlex.quote(str(paths.master_log))} 2>&1 < /dev/null &"


def _ssh_cmd(target: SshTarget, remote_cmd: str) -> list[str]:
    return [
        "ssh",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "BatchMode=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ConnectTimeout=15",
        "-p",
        str(target.port),
        f"{target.username}@{target.host}",
        remote_cmd,
    ]


def _scp_cmd(target: SshTarget, local_path: str | Path, remote_path: str | Path) -> list[str]:
    return [
        "scp",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-P",
        str(target.port),
        str(local_path),
        f"{target.username}@{target.host}:{remote_path}",
    ]


def _scp_from_remote_cmd(
    target: SshTarget,
    remote_path: str | Path,
    local_path: str | Path,
    *,
    recursive: bool = False,
) -> list[str]:
    cmd = [
        "scp",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-P",
        str(target.port),
    ]
    if recursive:
        cmd.append("-r")
    cmd.extend([f"{target.username}@{target.host}:{remote_path}", str(local_path)])
    return cmd


def _read_local_secrets_env() -> str:
    """Read HF_TOKEN, BASETEN_API_KEY and CLOUDRIFT_API_KEY from local secrets dir (never logged, never OpenRouter)."""
    hf_raw = (SECRETS_DIR / "huggingface.env").read_text(encoding="utf-8").strip()
    hf_token = hf_raw.split("=", 1)[1].strip().strip('"').strip("'") if "=" in hf_raw else hf_raw
    baseten_key = (SECRETS_DIR / "baseten.key").read_text(encoding="utf-8").strip()
    cloudrift_key = (SECRETS_DIR / "cloudrift.key").read_text(encoding="utf-8").strip()
    if not hf_token or not baseten_key or not cloudrift_key:
        raise RuntimeError("Missing HF_TOKEN, BASETEN_API_KEY or CLOUDRIFT_API_KEY in ~/.config/secrets/halo/")
    return f"HF_TOKEN={hf_token}\nBASETEN_API_KEY={baseten_key}\nCLOUDRIFT_API_KEY={cloudrift_key}\n"


def _extract_secret_values(secrets_env: str) -> tuple[str, ...]:
    vals: list[str] = []
    for line in secrets_env.splitlines():
        if "=" in line:
            v = line.split("=", 1)[1].strip().strip('"').strip("'")
            if v:
                vals.append(v)
    return tuple(vals)


def _extract_hf_token(secrets_env: str) -> str:
    for line in secrets_env.splitlines():
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("HF_TOKEN missing from secrets env")


@contextlib.contextmanager
def install_termination_signal_handlers() -> Iterator[None]:
    """Convert SIGTERM/SIGINT into SystemExit(143)/KeyboardInterrupt so ``try/finally`` ALWAYS tears down the VM."""
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        raise SystemExit(143)

    def _handle_sigint(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt("SIGINT received; terminating CloudRift VM")

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigint)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def _resolve_base_merged_dir(paths: WorkPaths, adapter_chain: Sequence[str]) -> Path:
    if not adapter_chain:
        return paths.sft_merged
    if tuple(adapter_chain) == CHAMPION_RFT_V3_8_ADAPTER_CHAIN:
        return paths.work_dir / "champ_rft_v3_8_merged"
    return paths.work_dir / "adapter_chain_merged"


def _resolve_hf_prefixes(
    *,
    run_name: str,
    adapter_chain: Sequence[str],
    hf_ckpt_prefix: str | None = None,
    hf_evals_prefix: str | None = None,
) -> tuple[str, str]:
    default_ckpt = _DEFAULTS["hf_ckpt_prefix"].strip("/")
    default_evals = _DEFAULTS["hf_evals_prefix"].strip("/")
    if adapter_chain:
        clean_run = run_name.strip().strip("/") or "cispo_v5_on_champ"
        default_ckpt = f"v5_on_champ/{clean_run}"
        default_evals = f"v5_on_champ/{clean_run}"
    return (
        (hf_ckpt_prefix or default_ckpt).strip("/"),
        (hf_evals_prefix or default_evals).strip("/"),
    )


def _render_eval_venv_setup_bash(*, fail_cmd: str) -> str:
    """Shared isolated ``/work/eval_venv`` + AppWorld LFS hydration + 1-task smoke check snippet."""
    return f"""# Provision isolated $WORK_DIR/eval_venv + AppWorld data (never polluting halo-trainer system Python).
if ! sudo docker exec halo-trainer "$EVAL_VENV/bin/python" -c \\
    "import fastapi; fastapi.Path(embed=True); from projects.appworld_ul.appworld_ul.runtime import verify_appworld_pins; from appworld.cli import verify_fully_installed; import faker, openai, httpx, yaml, huggingface_hub; verify_fully_installed(); print(verify_appworld_pins())" >/dev/null 2>&1; then
  log "Setting up isolated eval venv at $EVAL_VENV..."
  sudo docker exec halo-trainer bash -lc "
    set -euo pipefail
    if [ ! -x '$EVAL_VENV/bin/python' ]; then
      python3 -m venv '$EVAL_VENV' || uv venv '$EVAL_VENV' --seed
    fi
    # Time-boxed retries: uv hung in futex_wait on a half-installed venv, so each retry rebuilds it.
    for _try in 1 2 3; do
      if command -v uv >/dev/null 2>&1; then
        UV_HTTP_TIMEOUT=60 timeout -k 30 600 uv pip install --python '$EVAL_VENV/bin/python' -q -r '$WORK_DIR/repo/projects/appworld_ul/requirements-appworld.txt' fastapi==0.136.3 faker openai httpx pyyaml huggingface_hub && exit 0
      else
        timeout -k 30 600 '$EVAL_VENV/bin/pip' install -q -r '$WORK_DIR/repo/projects/appworld_ul/requirements-appworld.txt' fastapi==0.136.3 faker openai httpx pyyaml huggingface_hub && exit 0
      fi
      echo 'eval venv install failed or timed out; retrying on a fresh venv' >&2
      rm -rf '$EVAL_VENV' && python3 -m venv '$EVAL_VENV'
    done
    exit 1
  " || {fail_cmd}
  log "Hydrating AppWorld Git LFS bundles (apps.bundle, tests.bundle) with SHA256 verification..."
  sudo docker exec -i halo-trainer "$EVAL_VENV/bin/python" - <<PY || {fail_cmd}
import hashlib
import os
import urllib.request

import appworld

source_dir = os.path.join(os.path.dirname(str(appworld.__file__)), ".source")
bundles = {{
    "apps.bundle": "${{APPS_BUNDLE_SHA256}}",
    "tests.bundle": "${{TESTS_BUNDLE_SHA256}}",
}}
for name, expected_sha in bundles.items():
    dest = os.path.join(source_dir, name)
    if os.path.isfile(dest):
        with open(dest, "rb") as f:
            existing = f.read()
        if hashlib.sha256(existing).hexdigest() == expected_sha:
            continue
    url = f"https://media.githubusercontent.com/media/StonyBrookNLP/appworld/${{APPWORLD_COMMIT}}/src/appworld/.source/{{name}}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        data = resp.read()
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(f"{{name}}: sha256 mismatch ({{actual_sha}} != {{expected_sha}})")
    with open(dest, "wb") as f:
        f.write(data)
PY
  sudo docker exec halo-trainer bash -lc "'$EVAL_VENV/bin/appworld' install" || {fail_cmd}
else
  log "Cached isolated eval venv verified at $EVAL_VENV"
fi
log "Verifying AppWorld dependency pins in $EVAL_VENV..."
sudo docker exec halo-trainer "$EVAL_VENV/bin/python" -c \\
  "import fastapi; fastapi.Path(embed=True); from projects.appworld_ul.appworld_ul.runtime import verify_appworld_pins; from appworld.cli import verify_fully_installed; verify_fully_installed(); print(verify_appworld_pins())" || {fail_cmd}

if [ ! -f "$APPWORLD_DATA/data/datasets/dev.txt" ]; then
  log "Downloading AppWorld data into $APPWORLD_DATA..."
  sudo docker exec halo-trainer bash -lc \\
    "mkdir -p '$APPWORLD_DATA' && APPWORLD_ROOT='$APPWORLD_DATA' '$EVAL_VENV/bin/appworld' download data --root '$APPWORLD_DATA'" || {fail_cmd}
else
  log "Cached AppWorld data found at $APPWORLD_DATA/data/datasets/dev.txt"
fi
test -f "$APPWORLD_DATA/data/datasets/dev.txt" || {fail_cmd}

log "Running 1-task AppWorld smoke check before vLLM launch..."
sudo docker exec halo-trainer "$EVAL_VENV/bin/python" -c "
import os, shutil
from pathlib import Path
from appworld import AppWorld, load_task_ids, update_root
from appworld.common.path_store import path_store

update_root(os.environ['APPWORLD_ROOT'])
tid = load_task_ids('dev')[0]
world = AppWorld(task_id=tid, experiment_name='_smoke_check')
try:
    assert world.apis.api_docs.show_app_descriptions()
finally:
    world.close()
    shutil.rmtree(Path(path_store.experiment_outputs) / '_smoke_check', ignore_errors=True)
print('AppWorld task-open smoke check OK:', tid)
" || {fail_cmd}"""


def _render_eval_helpers_bash(
    *,
    topology: GpuTopology,
    eval_workers: int,
    policy_max_tokens: int,
    hf_evals_prefix: str,
) -> str:
    """Shared bash functions for dual-server 65536-ctx eval vLLM, smoke curl, and resumable dev_ul_45 uploaded per eval."""
    return f"""start_eval_vllm() {{
  local cname="$1"
  local gpus="$2"
  local port="$3"
  local model_dir="$4"
  sudo docker rm -f "$cname" >/dev/null 2>&1 || true
  log "Starting $cname (GPUs=$gpus, TP={topology.eval_tp_size}, port=$port, ctx={topology.eval_max_model_len}, model=$model_dir)..."
  sudo docker run -d --name "$cname" --gpus all --network=host --ipc=host --shm-size=64g \\
    --env-file "$WORK_DIR/.env.secrets" \\
    -e CUDA_VISIBLE_DEVICES="$gpus" \\
    -e NCCL_DEBUG=WARN \\
    -e NCCL_IB_DISABLE=1 \\
    -e NCCL_NET=Socket \\
    -e NCCL_SOCKET_IFNAME=^docker,veth \\
    -e NO_PROXY="127.0.0.1,localhost" \\
    -e no_proxy="127.0.0.1,localhost" \\
    -v "$HOST_WORK_DIR:$WORK_DIR" \\
    "$VLLM_IMAGE" \\
    "$model_dir" --host 127.0.0.1 --port "$port" \\
    --tensor-parallel-size {topology.eval_tp_size} \\
    --config-format mistral --tokenizer-mode mistral \\
    --max-model-len {topology.eval_max_model_len} \\
    --gpu-memory-utilization {topology.vllm_gpu_memory_utilization:.2f} \\
    --enable-prefix-caching --served-model-name policy
}}

wait_vllm_ready() {{
  local cname="$1"
  local port="$2"
  for _ in $(seq 1 120); do
    if curl -fsS "http://127.0.0.1:${{port}}/health" >/dev/null 2>&1; then
      log "$cname (port $port) /health OK!"
      return 0
    fi
    if ! sudo docker ps --format '{{{{.Names}}}}' | grep -qx "$cname"; then
      log "$cname exited early!"
      sudo docker logs "$cname" | tail -n 60 || true
      return 1
    fi
    sleep 5
  done
  log "Timed out waiting for $cname (port $port) /health"
  return 1
}}

smoke_curl_port() {{
  local port="$1"
  log "Running 1-turn smoke curl on port $port..."
  local resp_file="$WORK_DIR/smoke_${{port}}.json"
  local http_code
  http_code=$(curl -sS -o "$resp_file" -w "%{{http_code}}" \\
    -X POST "http://127.0.0.1:${{port}}/v1/chat/completions" \\
    -H "Content-Type: application/json" \\
    -d '{{"model":"policy","messages":[{{"role":"system","content":"Think step by step inside <think>...</think> tags before giving your final answer."}},{{"role":"user","content":"What is 17 * 23?"}}],"temperature":0.0,"max_tokens":256,"skip_special_tokens":false}}')
  if [ "$http_code" != "200" ]; then
    log "Smoke curl on port $port FAILED: HTTP $http_code"
    cat "$resp_file" || true
    return 1
  fi
  sudo docker exec halo-trainer "$EVAL_VENV/bin/python" -c "
import json, sys
from pathlib import Path
data = json.loads(Path('$resp_file').read_text(encoding='utf-8'))
msg = data['choices'][0]['message']
content = str(msg.get('content') or '')
print('Smoke port $port HTTP 200 | content[:160]=' + repr(content[:160]))
if '<think>' not in content.lower():
    print('ERROR: <think> missing from raw content!', file=sys.stderr)
    sys.exit(1)
" || return 1
}}

# Optional 4th arg "locked" swaps the Baseten proxy user-sim for the locked CloudRift serverless one.
run_dev_ul_45() {{
  local port="$1"
  local seed="$2"
  local out_dir="$3"
  local usersim_args="--user-sim-provider {shlex.quote(DEFAULT_USER_SIM_PROVIDER)} --user-sim-model {shlex.quote(DEFAULT_USER_SIM_MODEL)} --user-sim-base-url http://127.0.0.1:8899/v1"
  if [ "${{4:-}}" = "locked" ]; then
    usersim_args="--user-sim-provider {shlex.quote(LOCKED_USER_SIM_PROVIDER)} --user-sim-model {shlex.quote(LOCKED_USER_SIM_MODEL)} --no-user-sim-enable-thinking --no-decision-gate-turns"
  fi
  local rc=0
  sudo docker exec halo-trainer bash -lc \\
    "APPWORLD_ROOT='$APPWORLD_DATA' '$EVAL_VENV/bin/python' '$WORK_DIR/repo/projects/appworld_ul/scripts/run_eval.py' \\
      --suite appworld_ul --manifest dev_ul_45 --overlay-jsonl '$WORK_DIR/dev_ul_45.jsonl' \\
      --data-root '$APPWORLD_DATA' --max-workers {int(eval_workers)} \\
      --seed '$seed' --policy-backend local_vllm --policy-provider local_vllm \\
      --policy-base-url 'http://127.0.0.1:${{port}}/v1' --policy-model policy \\
      --policy-max-tokens {int(policy_max_tokens)} --policy-keep-think-history \\
      --user-sim-backend openai $usersim_args \\
      --resume --output-dir '$out_dir'" || rc=$?
  sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops eval-upload \\
    --evals-dir "$out_dir" --hf-evals-prefix {shlex.quote(hf_evals_prefix.strip("/"))}/evals/"$(basename "$out_dir")" --exact-prefix || true
  return $rc
}}"""


def _render_dual_ckpt_eval_and_gate_bash(
    *,
    topology: GpuTopology,
    seed0_min_passed: int,
    hf_evals_prefix: str,
    fail_cmd: str,
) -> str:
    """Shared dual-checkpoint parallel Seed-0 + gated Seeds 1-2 & General Canary bash block."""
    eval_gpus_0 = shlex.quote(topology.eval_gpu_groups[0])
    eval_gpus_1 = shlex.quote(topology.eval_gpu_groups[1])
    evals_prefix_q = shlex.quote(hf_evals_prefix.strip("/"))
    return f"""# Launch dual eval vLLM servers in parallel (Port 8000 = $CKPT0, Port 8001 = $CKPT1).
start_eval_vllm halo-vllm-eval0 {eval_gpus_0} 8000 "$WORK_DIR/folded_$CKPT0"
if [ -n "$CKPT1" ]; then
  start_eval_vllm halo-vllm-eval1 {eval_gpus_1} 8001 "$WORK_DIR/folded_$CKPT1"
fi

wait_vllm_ready halo-vllm-eval0 8000 || {fail_cmd}
if [ -n "$CKPT1" ]; then
  wait_vllm_ready halo-vllm-eval1 8001 || {fail_cmd}
fi

# 1-turn smoke curl verifying HTTP 200 and <think> in raw content on BOTH ports.
smoke_curl_port 8000 || {fail_cmd}
if [ -n "$CKPT1" ]; then
  smoke_curl_port 8001 || {fail_cmd}
fi

# Parallel dev_ul_45 Seed-0 eval on both checkpoints.
log "Launching parallel dev_ul_45 Seed-0 eval: $CKPT0 (port 8000) and $CKPT1 (port 8001)..."
run_dev_ul_45 8000 0 "$WORK_DIR/evals/${{CKPT0}}_seed0" &
P0=$!
P1=""
if [ -n "$CKPT1" ]; then
  run_dev_ul_45 8001 0 "$WORK_DIR/evals/${{CKPT1}}_seed0" &
  P1=$!
fi
RC0=0
RC1=0
wait $P0 || RC0=$?
if [ -n "$P1" ]; then wait $P1 || RC1=$?; fi
log "Seed-0 eval finished (rc0=$RC0, rc1=$RC1); remaining budget=$(remaining_s)s"

# Save Seed-0 vLLM logs and immediately upload Seed-0 evals to HF for crash resilience.
sudo docker logs halo-vllm-eval0 > "$WORK_DIR/vllm_eval0.log" 2>&1 || true
if [ -n "$CKPT1" ]; then
  sudo docker logs halo-vllm-eval1 > "$WORK_DIR/vllm_eval1.log" 2>&1 || true
fi
sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops eval-upload \\
  --evals-dir "$WORK_DIR/evals" --hf-evals-prefix {evals_prefix_q} || true

# Evaluate Seed-0 gate on both checkpoints (check-gate + select-winner).
for CKPT in $CKPT0 $CKPT1; do
  [ -z "$CKPT" ] && continue
  EP_FILE="$WORK_DIR/evals/${{CKPT}}_seed0/episodes.jsonl"
  if [ -f "$EP_FILE" ]; then
    GATE_OUT=$(sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops check-gate \\
      --episodes-jsonl "$EP_FILE" --min-passed {int(seed0_min_passed)} --max-loops 0 || true)
    log "check-gate ($CKPT Seed-0): $GATE_OUT"
  fi
done

WINNER_JSON=$(sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops select-winner \\
  --evals-dir "$WORK_DIR/evals" --checkpoints "$CKPTS_CSV" --min-passed {int(seed0_min_passed)} --max-loops 0)
WINNER_RC=$?
log "select-winner result (rc=$WINNER_RC): $WINNER_JSON"
WINNER=$(printf '%s' "$WINNER_JSON" | sudo docker exec -i halo-trainer python -c "import json,sys; print(json.load(sys.stdin).get('winner') or '')")

# Conditional Phase B: if winner >= {int(seed0_min_passed)}/45 & 0 loops and remaining budget >= 1200s, run Seeds 1-2 + General Canary!
if [ "$WINNER_RC" -eq 0 ] && [ -n "$WINNER" ] && [ "$(remaining_s)" -ge 1200 ]; then
  log "Winner $WINNER PASSED Seed-0 gate (>={int(seed0_min_passed)}/45, 0 loops)! Restarting BOTH eval servers on $WINNER for Seeds 1-2 + General Canary..."
  start_eval_vllm halo-vllm-eval0 {eval_gpus_0} 8000 "$WORK_DIR/folded_$WINNER"
  start_eval_vllm halo-vllm-eval1 {eval_gpus_1} 8001 "$WORK_DIR/folded_$WINNER"
  wait_vllm_ready halo-vllm-eval0 8000 || {fail_cmd}
  wait_vllm_ready halo-vllm-eval1 8001 || {fail_cmd}

  (
    run_dev_ul_45 8000 1 "$WORK_DIR/evals/${{WINNER}}_seed1"
    log "Running General Canary on $WINNER (port 8000)..."
    sudo docker exec halo-trainer bash -lc \\
      "'$EVAL_VENV/bin/python' '$WORK_DIR/repo/projects/appworld_ul/scripts/general_canary.py' run \\
        --provider local_vllm --base-url http://127.0.0.1:8000/v1 --model policy \\
        --seed 1 --output-dir '$WORK_DIR/evals/${{WINNER}}_general'" || true
  ) &
  PB1=$!
  run_dev_ul_45 8001 2 "$WORK_DIR/evals/${{WINNER}}_seed2" &
  PB2=$!
  wait $PB1 || true
  wait $PB2 || true
  sudo docker logs halo-vllm-eval0 > "$WORK_DIR/vllm_eval0.log" 2>&1 || true
  sudo docker logs halo-vllm-eval1 > "$WORK_DIR/vllm_eval1.log" 2>&1 || true
else
  log "Seed-0 gate NOT passed (winner=$WINNER, rc=$WINNER_RC, rem=$(remaining_s)s); stopping early to preserve budget!"
fi

sudo docker rm -f halo-vllm-eval0 halo-vllm-eval1 >/dev/null 2>&1 || true
sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops eval-upload \\
  --evals-dir "$WORK_DIR/evals" --hf-evals-prefix {evals_prefix_q} || true"""


def build_host_docker_pipeline_script(
    *,
    paths: WorkPaths,
    topology: GpuTopology,
    trainer_image: str,
    watchdog_seconds: int,
    pip_packages: Sequence[str] = DEFAULT_TRAINER_PIP_PACKAGES,
    adapter_chain: Sequence[str] = (),
    base_merged_dir: Path | None = None,
    hf_ckpt_prefix: str | None = None,
    hf_evals_prefix: str | None = None,
    eval_workers: int | None = None,
    policy_max_tokens: int = 4096,
    seed0_min_passed: int = 24,
) -> str:
    """Build the self-contained remote Ubuntu host script orchestrating Halo trainer + vLLM containers."""
    wd = str(paths.work_dir)
    chain = resolve_adapter_chain(adapter_chain)
    merged_path = base_merged_dir or _resolve_base_merged_dir(paths, chain)
    ckpt_prefix = (hf_ckpt_prefix or _DEFAULTS["hf_ckpt_prefix"]).strip("/")
    evals_prefix = (hf_evals_prefix or _DEFAULTS["hf_evals_prefix"]).strip("/")
    evals_repo = _DEFAULTS["evals_repo"]
    resolved_eval_workers = topology.default_eval_workers if eval_workers is None else int(eval_workers)
    pip_pkgs = " ".join(shlex.quote(p) for p in pip_packages)
    train_watchdog = max(600, watchdog_seconds - 2400)
    chain_csv = ",".join(chain)
    chain_args = f" --adapter-chain {shlex.quote(chain_csv)}" if chain else ""
    eval_venv_setup = _render_eval_venv_setup_bash(fail_cmd="EVAL_SETUP_OK=0")
    eval_helpers = _render_eval_helpers_bash(
        topology=topology,
        eval_workers=resolved_eval_workers,
        policy_max_tokens=policy_max_tokens,
        hf_evals_prefix=evals_prefix,
    )
    dual_eval_stage = _render_dual_ckpt_eval_and_gate_bash(
        topology=topology,
        seed0_min_passed=seed0_min_passed,
        hf_evals_prefix=evals_prefix,
        fail_cmd="true",
    )
    return f"""#!/usr/bin/env bash
set -uo pipefail
WORK_DIR={shlex.quote(wd)}
HOST_WORK_DIR=$(readlink -f "$WORK_DIR" 2>/dev/null || echo "$WORK_DIR")
BASE_MERGED={shlex.quote(str(merged_path))}
TRAINER_IMAGE={shlex.quote(trainer_image)}
VLLM_IMAGE={shlex.quote(HALO_VLLM_IMAGE)}
WATCHDOG_S={watchdog_seconds}
TRAIN_WATCHDOG_S={train_watchdog}
START_EPOCH=$(date +%s)
DONE_FILE="$WORK_DIR/pipeline.done"
EVAL_VENV="$WORK_DIR/eval_venv"
APPWORLD_DATA="$WORK_DIR/appworld_data"
APPWORLD_COMMIT="42b5bcf3cd334fee33f0c37c02070a9f5807add5"
APPS_BUNDLE_SHA256="88d21fc526c1655bb3eee4adfca78ccac793921e4506f28f734ecdb19af77a62"
TESTS_BUNDLE_SHA256="7b93343db5efd81b542e68e68150dd5ea5d59d8dcd64137d41bde4027b235dc9"
if [ -s "$WORK_DIR/pipeline.log" ] && [ ! -f "$WORK_DIR/prev_pipeline.log" ]; then
  cp -f "$WORK_DIR/pipeline.log" "$WORK_DIR/prev_pipeline.log"
fi
# Warm-disk hygiene: archive/clear stale per-run state while keeping cached models, data, and Docker images intact.
rm -f "$WORK_DIR/run.rc" "$DONE_FILE"
if [ -d "$WORK_DIR/checkpoints" ] && [ -n "$(ls -A "$WORK_DIR/checkpoints" 2>/dev/null)" ]; then
  mv "$WORK_DIR/checkpoints" "$WORK_DIR/prev_checkpoints_${{START_EPOCH}}"
fi
mkdir -p "$WORK_DIR/checkpoints"
for _stale_log in master.log vllm.log vllm_eval0.log vllm_eval1.log proxy.log; do
  if [ -f "$WORK_DIR/$_stale_log" ]; then
    mv -f "$WORK_DIR/$_stale_log" "$WORK_DIR/prev_${{_stale_log}}"
  fi
done
if [ -d "$WORK_DIR/evals" ] && [ -n "$(ls -A "$WORK_DIR/evals" 2>/dev/null)" ]; then
  mv "$WORK_DIR/evals" "$WORK_DIR/prev_evals_${{START_EPOCH}}"
fi
mkdir -p "$WORK_DIR/evals"
rm -rf "$WORK_DIR"/folded_checkpoint-*

log() {{ echo "[$(date +%H:%M:%S)] $*"; }}

cleanup_containers() {{
  sudo docker rm -f halo-vllm halo-vllm-eval0 halo-vllm-eval1 halo-trainer >/dev/null 2>&1 || true
}}
trap cleanup_containers EXIT

remaining_s() {{
  local now=$(date +%s)
  echo $(( WATCHDOG_S - (now - START_EPOCH) ))
}}

# 1. Ensure Docker + NVIDIA Container Toolkit are installed and usable.
if ! command -v docker >/dev/null 2>&1; then
  log "Installing docker.io..."
  sudo apt-get update -qq && sudo apt-get install -y -qq docker.io curl ca-certificates gnupg
fi
if ! sudo docker info 2>/dev/null | grep -qi nvidia; then
  log "Installing nvidia-container-toolkit..."
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \\
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \\
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update -qq && sudo apt-get install -y -qq nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
fi

log "GPU check:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# 2. Pull Halo trainer + vLLM images in parallel (skip when cached on warm disk).
PID_T=""
PID_V=""
if sudo docker image inspect "$TRAINER_IMAGE" >/dev/null 2>&1; then
  log "Cached trainer image found: $TRAINER_IMAGE (skipping docker pull)"
else
  log "Pulling $TRAINER_IMAGE..."
  sudo docker pull -q "$TRAINER_IMAGE" &
  PID_T=$!
fi
if sudo docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1; then
  log "Cached vLLM image found: $VLLM_IMAGE (skipping docker pull)"
else
  log "Pulling $VLLM_IMAGE..."
  sudo docker pull -q "$VLLM_IMAGE" &
  PID_V=$!
fi
if [ -n "$PID_T" ]; then
  wait $PID_T || {{ log "Failed pulling $TRAINER_IMAGE"; echo 1 > "$WORK_DIR/run.rc"; echo 1 > "$DONE_FILE"; exit 1; }}
fi
if [ -n "$PID_V" ]; then
  wait $PID_V || {{ log "Failed pulling $VLLM_IMAGE"; echo 1 > "$WORK_DIR/run.rc"; echo 1 > "$DONE_FILE"; exit 1; }}
fi

# 3. Start long-lived trainer container and install minimal env deps (NO mistral-common!).
cleanup_containers
sudo docker run -d --name halo-trainer --gpus all --network=host --ipc=host --shm-size=64g \\
  --env-file "$WORK_DIR/.env.secrets" \\
  -e PYTHONPATH="$WORK_DIR/repo:/workspace" \\
  -e HF_HOME="$WORK_DIR/hf_cache" \\
  -e APPWORLD_ROOT="$APPWORLD_DATA" \\
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  -e NCCL_DEBUG=WARN \\
  -e NCCL_IB_DISABLE=1 \\
  -e NCCL_NET=Socket \\
  -e NCCL_SOCKET_IFNAME=^docker,veth \\
  -e APPWORLD_UL_USER_SIM_MODE=openai_compatible \\
  -e APPWORLD_UL_USER_SIM_PROVIDER={shlex.quote(DEFAULT_USER_SIM_PROVIDER)} \\
  -e APPWORLD_UL_USER_SIM_MODEL={shlex.quote(DEFAULT_USER_SIM_MODEL)} \\
  -e APPWORLD_UL_USER_SIM_URL=http://127.0.0.1:8899/v1 \\
  -e APPWORLD_UL_USER_SIM_API_KEY=proxy-local \\
  -e NO_PROXY="127.0.0.1,localhost" \\
  -e no_proxy="127.0.0.1,localhost" \\
  -v "$HOST_WORK_DIR:$WORK_DIR" \\
  "$TRAINER_IMAGE" sleep infinity

log "Installing trainer pip packages (excluding mistral-common)..."
sudo docker exec halo-trainer bash -lc "if command -v uv >/dev/null 2>&1; then uv pip install --system -q {pip_pkgs}; else pip install -q {pip_pkgs}; fi" \\
  || {{ echo 1 > "$WORK_DIR/run.rc"; echo 1 > "$DONE_FILE"; exit 1; }}

# 4. Download assets & fold base checkpoint ($BASE_MERGED).
log "Downloading HF assets..."
sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops download \\
  --work-dir "$WORK_DIR" --base-model "$WORK_DIR/base_model" --sft-adapter "$WORK_DIR/sft_adapter" \\
  --sft-merged "$BASE_MERGED"{chain_args} \\
  --tasks-jsonl "$WORK_DIR/tasks.jsonl" --dev-ul-45 "$WORK_DIR/dev_ul_45.jsonl" \\
  || {{ echo 1 > "$WORK_DIR/run.rc"; echo 1 > "$DONE_FILE"; exit 1; }}

log "Folding base checkpoint -> $BASE_MERGED..."
sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops fold \\
  --work-dir "$WORK_DIR" --base-model "$WORK_DIR/base_model" --sft-adapter "$WORK_DIR/sft_adapter" \\
  --sft-merged "$BASE_MERGED"{chain_args} \\
  || {{ echo 1 > "$WORK_DIR/run.rc"; echo 1 > "$DONE_FILE"; exit 1; }}

# 5. Start Baseten rate-limit proxy inside trainer container.
sudo docker exec -d halo-trainer bash -lc \\
  "python -m projects.appworld_ul.scripts.cloud_runner.remote_ops proxy --host 127.0.0.1 --port 8899 >> $WORK_DIR/proxy.log 2>&1"
sleep 2

# 6. Launch Halo vLLM rollout server container (training stays at {topology.vllm_max_model_len} ctx).
log "Launching Halo vLLM rollout server (GPUs={topology.vllm_gpus}, TP={topology.vllm_tp_size}, model=$BASE_MERGED)..."
sudo docker run -d --name halo-vllm --gpus all --network=host --ipc=host --shm-size=64g \\
  --env-file "$WORK_DIR/.env.secrets" \\
  -e CUDA_VISIBLE_DEVICES={shlex.quote(topology.vllm_gpus)} \\
  -e VLLM_SERVER_DEV_MODE=1 \\
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \\
  -e NCCL_DEBUG=WARN \\
  -e NCCL_IB_DISABLE=1 \\
  -e NCCL_NET=Socket \\
  -e NCCL_SOCKET_IFNAME=^docker,veth \\
  -e NO_PROXY="127.0.0.1,localhost" \\
  -e no_proxy="127.0.0.1,localhost" \\
  -v "$HOST_WORK_DIR:$WORK_DIR" \\
  "$VLLM_IMAGE" \\
  "$BASE_MERGED" --host 127.0.0.1 --port 8000 \\
  --tensor-parallel-size {topology.vllm_tp_size} \\
  --config-format mistral --tokenizer-mode mistral --max-model-len {topology.vllm_max_model_len} \\
  --gpu-memory-utilization {topology.vllm_gpu_memory_utilization:.2f} --dtype auto \\
  --weight-transfer-config '{{"backend": "nccl"}}' \\
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching

log "Waiting for vLLM /health..."
VLLM_READY=0
for _ in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    VLLM_READY=1
    break
  fi
  if ! sudo docker ps --format '{{{{.Names}}}}' | grep -qx halo-vllm; then
    log "halo-vllm exited early!"
    sudo docker logs halo-vllm > "$WORK_DIR/vllm.log" 2>&1 || true
    tail -n 60 "$WORK_DIR/vllm.log"
    echo 1 > "$WORK_DIR/run.rc"
    echo 1 > "$DONE_FILE"
    exit 1
  fi
  sleep 5
done
if [ "$VLLM_READY" -ne 1 ]; then
  log "Timed out waiting for vLLM /health"
  sudo docker logs halo-vllm > "$WORK_DIR/vllm.log" 2>&1 || true
  echo 1 > "$WORK_DIR/run.rc"
  echo 1 > "$DONE_FILE"
  exit 1
fi
log "vLLM /health OK!"

# 7. Run CISPO training (max_attempts=1) with live CheckpointUploader + watchdog.
REM_TRAIN=$(( $(remaining_s) - 2400 ))
if [ "$REM_TRAIN" -lt 600 ]; then REM_TRAIN=600; fi
if [ "$REM_TRAIN" -gt "$TRAIN_WATCHDOG_S" ]; then REM_TRAIN=$TRAIN_WATCHDOG_S; fi
log "Starting train-watch (budget=${{REM_TRAIN}}s, ckpt_prefix={ckpt_prefix}, evals_prefix={evals_prefix})..."
sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops train-watch \\
  --work-dir "$WORK_DIR" --topology {shlex.quote(topology.name)} --watchdog-seconds "$REM_TRAIN" \\
  --hf-ckpt-prefix {shlex.quote(ckpt_prefix)} --hf-evals-prefix {shlex.quote(evals_prefix)}
TRAIN_RC=$?
sudo docker logs halo-vllm > "$WORK_DIR/vllm.log" 2>&1 || true
sudo docker rm -f halo-vllm >/dev/null 2>&1 || true
log "Training finished with rc=$TRAIN_RC; remaining budget=$(remaining_s)s"

{eval_helpers}

# 8. If clean checkpoints exist and budget >= 600s, run isolated /work/eval_venv parallel Seed-0 gate on top-2 checkpoints.
TOP2_CKPTS=$(ls -d "$WORK_DIR/checkpoints"/checkpoint-* 2>/dev/null | sort -V | tail -n 2 || true)
CKPT0=$(printf '%s\\n' "$TOP2_CKPTS" | tail -n 1 | xargs -r basename 2>/dev/null || true)
CKPT1=""
if [ "$(printf '%s\\n' "$TOP2_CKPTS" | grep -c 'checkpoint-' || true)" -ge 2 ]; then
  CKPT1=$(printf '%s\\n' "$TOP2_CKPTS" | head -n 1 | xargs -r basename 2>/dev/null || true)
fi
if [ -n "$CKPT0" ] && [ "$(remaining_s)" -ge 600 ]; then
  CKPTS_CSV="$CKPT0"
  if [ -n "$CKPT1" ]; then CKPTS_CSV="$CKPT0,$CKPT1"; fi
  log "Stage 8 eval: evaluating $CKPTS_CSV in parallel (ctx={topology.eval_max_model_len}, workers={resolved_eval_workers}, gate>={int(seed0_min_passed)}/45)..."
  EVAL_SETUP_OK=1
{eval_venv_setup}
  if [ "$EVAL_SETUP_OK" -eq 1 ]; then
    FOLD_OK=1
    for CKPT in $CKPT0 $CKPT1; do
      [ -z "$CKPT" ] && continue
      log "Folding $CKPT into $BASE_MERGED -> $WORK_DIR/folded_$CKPT..."
      sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops fold \\
        --work-dir "$WORK_DIR" --base-model "$BASE_MERGED" \\
        --sft-adapter "$WORK_DIR/checkpoints/$CKPT" --sft-merged "$WORK_DIR/folded_$CKPT" || FOLD_OK=0
    done
    if [ "$FOLD_OK" -eq 1 ]; then
{dual_eval_stage}
    fi
  fi
fi

# Final log upload to HF evals repo before exit.
sudo docker exec halo-trainer python -c "
import os
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi(token=os.environ.get('HF_TOKEN'))
for name in ('pipeline.log', 'vllm.log', 'vllm_eval0.log', 'vllm_eval1.log', 'proxy.log', 'master.log', 'run.rc', 'train_cispo.yaml'):
    fp = Path('$WORK_DIR') / name
    if fp.is_file():
        api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo='{evals_prefix}/logs/' + name,
            repo_id='{evals_repo}',
            repo_type='dataset',
            commit_message='Upload final log ' + name,
        )
" || true

echo "$TRAIN_RC" > "$DONE_FILE"
log "Pipeline complete (train_rc=$TRAIN_RC)"
exit "$TRAIN_RC"
"""


DEFAULT_EVAL_CHECKPOINTS: tuple[str, ...] = ("checkpoint-15", "checkpoint-10")


def parse_eval_checkpoints(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    """Parse comma-separated or sequence checkpoint names for ``--eval-only`` mode."""
    if raw is None:
        return DEFAULT_EVAL_CHECKPOINTS
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    cleaned = tuple(item.strip() for item in items if item and item.strip())
    if not cleaned:
        raise ConfigContractError("eval_checkpoints must contain at least one checkpoint name")
    if len(cleaned) > 2:
        raise ConfigContractError(f"eval_checkpoints supports at most 2 parallel checkpoints; got {cleaned}")
    return cleaned


def _render_locked_usersim_phase_bash(*, topology: GpuTopology, fail_cmd: str) -> str:
    """Bash block: base merged model vs the most-passing Seed-0 checkpoint, in parallel, under the locked user-sim."""
    return f"""# Locked user-sim phase: $BASE_MERGED (port 8000) vs best Seed-0 checkpoint (port 8001).
BEST=$(sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops select-winner \\
  --evals-dir "$WORK_DIR/evals" --checkpoints "$CKPTS_CSV" --min-passed 0 --max-loops 1000 \\
  | sudo docker exec -i halo-trainer python -c "import json,sys; print(json.load(sys.stdin).get('winner') or '')")
[ -n "$BEST" ] || BEST="$CKPT0"
log "Locked user-sim phase: rft_v3_8_tgc base vs $BEST; remaining budget=$(remaining_s)s"
start_eval_vllm halo-vllm-eval0 {shlex.quote(topology.eval_gpu_groups[0])} 8000 "$BASE_MERGED"
start_eval_vllm halo-vllm-eval1 {shlex.quote(topology.eval_gpu_groups[1])} 8001 "$WORK_DIR/folded_$BEST"
wait_vllm_ready halo-vllm-eval0 8000 || {fail_cmd}
wait_vllm_ready halo-vllm-eval1 8001 || {fail_cmd}
run_dev_ul_45 8000 0 "$WORK_DIR/evals/rft_v3_8_tgc_locked_seed0" locked &
PL0=$!
run_dev_ul_45 8001 0 "$WORK_DIR/evals/${{BEST}}_locked_seed0" locked &
PL1=$!
wait $PL0 || RC0=$?
wait $PL1 || RC1=$?
sudo docker logs halo-vllm-eval0 > "$WORK_DIR/vllm_eval0.log" 2>&1 || true
sudo docker logs halo-vllm-eval1 > "$WORK_DIR/vllm_eval1.log" 2>&1 || true
sudo docker rm -f halo-vllm-eval0 halo-vllm-eval1 >/dev/null 2>&1 || true
log "Locked user-sim phase finished (rc0=$RC0, rc1=$RC1)"
"""


def build_host_eval_only_pipeline_script(
    *,
    paths: WorkPaths,
    topology: GpuTopology,
    trainer_image: str,
    watchdog_seconds: int,
    eval_checkpoints: Sequence[str] = DEFAULT_EVAL_CHECKPOINTS,
    eval_workers: int | None = None,
    policy_max_tokens: int = 4096,
    adapter_chain: Sequence[str] = (),
    base_merged_dir: Path | None = None,
    hf_ckpt_prefix: str | None = None,
    hf_evals_prefix: str | None = None,
    seed0_min_passed: int = 24,
    locked_usersim_phase: bool = False,
) -> str:
    """Build the remote host script for ``--eval-only`` dual-server parallel ``dev_ul_45`` + gated Seeds 1-2/General.

    ``locked_usersim_phase`` then re-evaluates the unfolded base merged model and the best Seed-0 checkpoint
    under the locked CloudRift user-sim.
    """
    ckpts = parse_eval_checkpoints(eval_checkpoints)
    ckpt0 = ckpts[0]
    ckpt1 = ckpts[1] if len(ckpts) > 1 else ""
    ckpts_csv = ",".join(ckpts)
    wd = str(paths.work_dir)
    chain = resolve_adapter_chain(adapter_chain)
    merged_path = base_merged_dir or _resolve_base_merged_dir(paths, chain)
    ckpt_prefix = (hf_ckpt_prefix or _DEFAULTS["hf_ckpt_prefix"]).strip("/")
    evals_repo = _DEFAULTS["evals_repo"]
    evals_prefix = (hf_evals_prefix or _DEFAULTS["hf_evals_prefix"]).strip("/")
    resolved_eval_workers = topology.default_eval_workers if eval_workers is None else int(eval_workers)
    ckpt_list_sh = " ".join(shlex.quote(c) for c in ckpts)
    chain_csv = ",".join(chain)
    chain_args = f" --adapter-chain {shlex.quote(chain_csv)}" if chain else ""
    eval_venv_setup = _render_eval_venv_setup_bash(fail_cmd="fail_exit 1")
    eval_helpers = _render_eval_helpers_bash(
        topology=topology,
        eval_workers=resolved_eval_workers,
        policy_max_tokens=policy_max_tokens,
        hf_evals_prefix=evals_prefix,
    )
    dual_eval_stage = _render_dual_ckpt_eval_and_gate_bash(
        topology=topology,
        seed0_min_passed=seed0_min_passed,
        hf_evals_prefix=evals_prefix,
        fail_cmd="fail_exit 1",
    )
    locked_stage = (
        _render_locked_usersim_phase_bash(topology=topology, fail_cmd="fail_exit 1") if locked_usersim_phase else ""
    )
    return f"""#!/usr/bin/env bash
set -uo pipefail
WORK_DIR={shlex.quote(wd)}
HOST_WORK_DIR=$(readlink -f "$WORK_DIR" 2>/dev/null || echo "$WORK_DIR")
BASE_MERGED={shlex.quote(str(merged_path))}
TRAINER_IMAGE={shlex.quote(trainer_image)}
VLLM_IMAGE={shlex.quote(HALO_VLLM_IMAGE)}
WATCHDOG_S={watchdog_seconds}
START_EPOCH=$(date +%s)
DONE_FILE="$WORK_DIR/pipeline.done"
EVAL_VENV="$WORK_DIR/eval_venv"
APPWORLD_DATA="$WORK_DIR/appworld_data"
APPWORLD_COMMIT="42b5bcf3cd334fee33f0c37c02070a9f5807add5"
APPS_BUNDLE_SHA256="88d21fc526c1655bb3eee4adfca78ccac793921e4506f28f734ecdb19af77a62"
TESTS_BUNDLE_SHA256="7b93343db5efd81b542e68e68150dd5ea5d59d8dcd64137d41bde4027b235dc9"
CKPT0={shlex.quote(ckpt0)}
CKPT1={shlex.quote(ckpt1)}
CKPTS_CSV={shlex.quote(ckpts_csv)}

# Eval-only warm-disk hygiene: NEVER wipe/move checkpoints, base merged model, eval_venv, or appworld_data.
rm -f "$WORK_DIR/run.rc" "$DONE_FILE"
for _stale_log in proxy.log vllm_eval0.log vllm_eval1.log; do
  if [ -f "$WORK_DIR/$_stale_log" ]; then
    mv -f "$WORK_DIR/$_stale_log" "$WORK_DIR/prev_${{_stale_log}}"
  fi
done
if [ -d "$WORK_DIR/evals" ] && [ -n "$(ls -A "$WORK_DIR/evals" 2>/dev/null)" ]; then
  mv "$WORK_DIR/evals" "$WORK_DIR/prev_evals_${{START_EPOCH}}"
fi
mkdir -p "$WORK_DIR/checkpoints" "$WORK_DIR/evals"

log() {{ echo "[$(date +%H:%M:%S)] $*"; }}

# Resume partial Seed-0 evals rotated at this boot only; older prev_evals_* may hold another run's same-named ckpts.
RESUME_SRC=$(ls -d "$WORK_DIR"/prev_evals_* 2>/dev/null | sort | tail -n 1)
if [ -n "$RESUME_SRC" ] && [ "${{RESUME_SRC##*_}}" -ge $(( START_EPOCH - 600 )) ]; then
  for CKPT in $CKPT0 $CKPT1; do
    if [ -f "$RESUME_SRC/${{CKPT}}_seed0/episodes.jsonl" ]; then
      cp -a "$RESUME_SRC/${{CKPT}}_seed0" "$WORK_DIR/evals/"
      log "Resuming $CKPT Seed-0 from $RESUME_SRC ($(wc -l < "$WORK_DIR/evals/${{CKPT}}_seed0/episodes.jsonl") episodes)"
    fi
  done
fi

fail_exit() {{
  local code="${{1:-1}}"
  sudo docker logs halo-vllm-eval0 > "$WORK_DIR/vllm_eval0.log" 2>&1 || true
  sudo docker logs halo-vllm-eval1 > "$WORK_DIR/vllm_eval1.log" 2>&1 || true
  echo "$code" > "$WORK_DIR/run.rc"
  echo "$code" > "$DONE_FILE"
  exit "$code"
}}

cleanup_containers() {{
  sudo docker rm -f halo-vllm halo-vllm-eval0 halo-vllm-eval1 halo-trainer >/dev/null 2>&1 || true
}}
trap cleanup_containers EXIT

remaining_s() {{
  local now=$(date +%s)
  echo $(( WATCHDOG_S - (now - START_EPOCH) ))
}}

# 1. Ensure Docker + NVIDIA Container Toolkit are installed and usable.
if ! command -v docker >/dev/null 2>&1; then
  log "Installing docker.io..."
  sudo apt-get update -qq && sudo apt-get install -y -qq docker.io curl ca-certificates gnupg
fi
if ! sudo docker info 2>/dev/null | grep -qi nvidia; then
  log "Installing nvidia-container-toolkit..."
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \\
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \\
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update -qq && sudo apt-get install -y -qq nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
fi

log "GPU check:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# 2. Pull Halo trainer + vLLM images in parallel (skip when cached on warm disk).
PID_T=""
PID_V=""
if sudo docker image inspect "$TRAINER_IMAGE" >/dev/null 2>&1; then
  log "Cached trainer image found: $TRAINER_IMAGE (skipping docker pull)"
else
  log "Pulling $TRAINER_IMAGE..."
  sudo docker pull -q "$TRAINER_IMAGE" &
  PID_T=$!
fi
if sudo docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1; then
  log "Cached vLLM image found: $VLLM_IMAGE (skipping docker pull)"
else
  log "Pulling $VLLM_IMAGE..."
  sudo docker pull -q "$VLLM_IMAGE" &
  PID_V=$!
fi
if [ -n "$PID_T" ]; then wait $PID_T || fail_exit 1; fi
if [ -n "$PID_V" ]; then wait $PID_V || fail_exit 1; fi

# 3. Start long-lived halo-trainer container (NEVER install packages into halo-trainer's system Python!).
cleanup_containers
sudo docker run -d --name halo-trainer --gpus all --network=host --ipc=host --shm-size=64g \\
  --env-file "$WORK_DIR/.env.secrets" \\
  -e PYTHONPATH="$WORK_DIR/repo:/workspace" \\
  -e HF_HOME="$WORK_DIR/hf_cache" \\
  -e APPWORLD_ROOT="$APPWORLD_DATA" \\
  -e NO_PROXY="127.0.0.1,localhost" \\
  -e no_proxy="127.0.0.1,localhost" \\
  -v "$HOST_WORK_DIR:$WORK_DIR" \\
  "$TRAINER_IMAGE" sleep infinity

# 4. Isolated /work/eval_venv + AppWorld data + 1-task smoke check.
{eval_venv_setup}

# 5. Ensure dev_ul_45, $BASE_MERGED, and requested checkpoints exist, then fold each checkpoint (280/280 modules).
log "Ensuring eval assets (dev_ul_45 + $BASE_MERGED)..."
sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops download \\
  --eval-only --work-dir "$WORK_DIR" --base-model "$WORK_DIR/base_model" --sft-adapter "$WORK_DIR/sft_adapter" \\
  --sft-merged "$BASE_MERGED"{chain_args} \\
  --tasks-jsonl "$WORK_DIR/tasks.jsonl" --dev-ul-45 "$WORK_DIR/dev_ul_45.jsonl" || fail_exit 1

sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops fold \\
  --work-dir "$WORK_DIR" --base-model "$WORK_DIR/base_model" --sft-adapter "$WORK_DIR/sft_adapter" \\
  --sft-merged "$BASE_MERGED"{chain_args} || fail_exit 1

for CKPT in {ckpt_list_sh}; do
  log "Ensuring checkpoint $CKPT is present locally..."
  sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops download-ckpt \\
    --work-dir "$WORK_DIR" --checkpoint "$CKPT" --hf-ckpt-prefix {shlex.quote(ckpt_prefix)} || fail_exit 1
  log "Folding $CKPT into $BASE_MERGED -> $WORK_DIR/folded_$CKPT..."
  sudo docker exec halo-trainer python -m projects.appworld_ul.scripts.cloud_runner.remote_ops fold \\
    --work-dir "$WORK_DIR" --base-model "$BASE_MERGED" \\
    --sft-adapter "$WORK_DIR/checkpoints/$CKPT" --sft-merged "$WORK_DIR/folded_$CKPT" || fail_exit 1
done

# 6. Start Baseten Flash-Fast localhost rate-limit proxy on 127.0.0.1:8899.
sudo docker exec -d halo-trainer bash -lc \\
  "python -m projects.appworld_ul.scripts.cloud_runner.remote_ops proxy --host 127.0.0.1 --port 8899 >> $WORK_DIR/proxy.log 2>&1"
sleep 2

{eval_helpers}

# 7-11. Dual eval servers, smoke curl, parallel Seed-0, gate check, and conditional Seeds 1-2 + General Canary.
{dual_eval_stage}
{locked_stage}
FINAL_RC=0
if [ "$RC0" -ne 0 ] || [ "$RC1" -ne 0 ]; then
  FINAL_RC=1
fi
echo "$FINAL_RC" > "$WORK_DIR/run.rc"

sudo docker exec halo-trainer python -c "
import os
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi(token=os.environ.get('HF_TOKEN'))
for name in ('pipeline.log', 'proxy.log', 'vllm_eval0.log', 'vllm_eval1.log', 'run.rc'):
    fp = Path('$WORK_DIR') / name
    if fp.is_file():
        api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo='{evals_prefix}/logs/' + name,
            repo_id='{evals_repo}',
            repo_type='dataset',
            commit_message='Upload eval-only log ' + name,
        )
" || true

echo "$FINAL_RC" > "$DONE_FILE"
log "Eval-only pipeline complete (rc=$FINAL_RC)"
exit "$FINAL_RC"
"""


def _upload_project_bundle(target: SshTarget, work_dir: Path) -> None:
    """Tar and stream ``projects/appworld_ul`` (excluding caches/.venv) to ``work_dir/repo``."""
    project_rel = Path("projects/appworld_ul")
    project_abs = REPO_ROOT / project_rel
    skip_dirs = {".venv", ".cache", ".appworld_data", "__pycache__", "experiments", ".pytest_cache"}
    with tempfile.NamedTemporaryFile(suffix=".tar.gz") as tmp:
        with tarfile.open(tmp.name, "w:gz") as tf:
            for item in project_abs.rglob("*"):
                if any(part in skip_dirs for part in item.parts):
                    continue
                if item.is_file() and not item.is_symlink() and item.suffix != ".bundle":
                    tf.add(item, arcname=item.relative_to(REPO_ROOT).as_posix())
        tar_bytes = Path(tmp.name).read_bytes()
    remote_cmd = (
        f"sudo mkdir -p {shlex.quote(str(work_dir / 'repo'))} && "
        f"sudo chown -R $(id -u):$(id -g) {shlex.quote(str(work_dir))} && "
        f"tar -xzf - -C {shlex.quote(str(work_dir / 'repo'))}"
    )
    subprocess.run(_ssh_cmd(target, remote_cmd), input=tar_bytes, check=True)


def _fetch_remote_logs(
    target: SshTarget,
    work_dir: Path,
    local_log_dir: Path,
    *,
    train_rc: int,
) -> dict[str, Path]:
    local_log_dir.mkdir(parents=True, exist_ok=True)
    fetched: dict[str, Path] = {}
    for name in (
        "pipeline.log",
        "vllm.log",
        "vllm_eval0.log",
        "vllm_eval1.log",
        "train.log",
        "master.log",
        "proxy.log",
        "prev_pipeline.log",
    ):
        dst = local_log_dir / name
        res = subprocess.run(
            _scp_from_remote_cmd(target, work_dir / name, dst),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and dst.is_file():
            fetched[name] = dst
    evals_dst = local_log_dir / "evals"
    evals_res = subprocess.run(
        _scp_from_remote_cmd(target, work_dir / "evals", evals_dst, recursive=True),
        capture_output=True,
        text=True,
        check=False,
    )
    if evals_res.returncode == 0 and evals_dst.is_dir():
        fetched["evals"] = evals_dst
    if train_rc != 0:
        for name in ("pipeline.log", "vllm.log", "vllm_eval0.log", "vllm_eval1.log"):
            fp = fetched.get(name)
            if fp is not None and fp.is_file():
                tail = "\n".join(fp.read_text(encoding="utf-8", errors="replace").splitlines()[-50:])
                sys.stderr.write(f"=== LAST 50 LINES OF {name} (train_rc={train_rc}) ===\n{tail}\n")
        sys.stderr.flush()
    return fetched


def _default_ssh_remote_executor(
    target: SshTarget,
    spec: CispoRunSpec,
    *,
    trainer_image: str | None = None,
    watchdog_seconds: int = 10800,
    poll_interval_s: float = 30.0,
    run_id: str | None = None,
    local_log_dir: Path | None = None,
    eval_only: bool = False,
    eval_checkpoints: Sequence[str] = DEFAULT_EVAL_CHECKPOINTS,
    eval_workers: int | None = None,
    adapter_chain: Sequence[str] = (),
    hf_ckpt_prefix: str | None = None,
    hf_evals_prefix: str | None = None,
    seed0_min_passed: int = 24,
    locked_usersim_phase: bool = False,
) -> dict[str, Any]:
    """Sync project bundle + secrets + YAML, run Docker pipeline detached under watchdog, poll completion."""
    topo = resolve_topology(spec.topology)
    yaml_text = render_cispo_yaml(spec)
    secrets_env = _read_local_secrets_env()
    img = trainer_image or resolve_docker_image_for_gpu("RTX PRO 6000")
    log_dir = local_log_dir or (DEFAULT_LOCAL_LOG_ROOT / (run_id or target.instance_id))
    chain = resolve_adapter_chain(adapter_chain)
    base_merged = spec.model_name_or_path_override or _resolve_base_merged_dir(spec.paths, chain)

    wd = shlex.quote(str(spec.paths.work_dir))
    train_rc = -1
    try:
        subprocess.run(
            _ssh_cmd(target, f"sudo mkdir -p {wd} && sudo chown -R $(id -u):$(id -g) {wd}"),
            check=True,
        )
        # Preserve warm-disk logs/checkpoints from any earlier run and clear stale done/rc markers before launching.
        ckpt_rotate_cmd = (
            f"mkdir -p {wd}/checkpoints; "
            if eval_only
            else (
                f"if [ -d {wd}/checkpoints ] && [ -n \"$(ls -A {wd}/checkpoints 2>/dev/null)\" ]; then "
                f"  mv {wd}/checkpoints {wd}/prev_checkpoints_$TS; "
                f"fi; "
                f"mkdir -p {wd}/checkpoints; "
                f"rm -rf {wd}/folded_checkpoint-*; "
            )
        )
        prev_probe = subprocess.run(
            _ssh_cmd(
                target,
                f"TS=$(date +%s); "
                f"for f in pipeline.log master.log vllm.log proxy.log; do "
                f"  if [ -f {wd}/$f ]; then mv -f {wd}/$f {wd}/prev_$f; fi; "
                f"done; "
                f"{ckpt_rotate_cmd}"
                f"if [ -d {wd}/evals ] && [ -n \"$(ls -A {wd}/evals 2>/dev/null)\" ]; then "
                f"  mv {wd}/evals {wd}/prev_evals_$TS; "
                f"fi; "
                f"mkdir -p {wd}/evals; "
                f"rm -f {wd}/pipeline.done {wd}/run.rc; "
                f"if [ -f {wd}/prev_pipeline.log ]; then echo '=== PREV_PIPELINE_LOG ==='; tail -n 60 {wd}/prev_pipeline.log; fi; "
                f"if [ -f {wd}/prev_vllm.log ]; then echo '=== PREV_VLLM_LOG ==='; tail -n 60 {wd}/prev_vllm.log; fi",
            ),
            capture_output=True,
            text=True,
            check=True,
        )
        if prev_probe.stdout.strip():
            sys.stderr.write(prev_probe.stdout + "\n")
            sys.stderr.flush()
        _upload_project_bundle(target, spec.paths.work_dir)
        subprocess.run(
            _ssh_cmd(target, f"mkdir -p {wd} && cat > {shlex.quote(str(spec.paths.train_yaml))}"),
            input=yaml_text,
            text=True,
            check=True,
        )
        subprocess.run(
            _ssh_cmd(target, f"umask 077 && cat > {wd}/.env.secrets"),
            input=secrets_env,
            text=True,
            check=True,
        )
        if eval_only:
            host_script = build_host_eval_only_pipeline_script(
                paths=spec.paths,
                topology=topo,
                trainer_image=img,
                watchdog_seconds=watchdog_seconds,
                eval_checkpoints=eval_checkpoints,
                eval_workers=eval_workers,
                adapter_chain=chain,
                base_merged_dir=base_merged,
                hf_ckpt_prefix=hf_ckpt_prefix,
                hf_evals_prefix=hf_evals_prefix,
                seed0_min_passed=seed0_min_passed,
                locked_usersim_phase=locked_usersim_phase,
            )
        else:
            host_script = build_host_docker_pipeline_script(
                paths=spec.paths,
                topology=topo,
                trainer_image=img,
                watchdog_seconds=watchdog_seconds,
                pip_packages=spec.trainer_pip_packages,
                adapter_chain=chain,
                base_merged_dir=base_merged,
                hf_ckpt_prefix=hf_ckpt_prefix,
                hf_evals_prefix=hf_evals_prefix,
                eval_workers=eval_workers,
                seed0_min_passed=seed0_min_passed,
            )
        subprocess.run(
            _ssh_cmd(target, f"cat > {wd}/run_pipeline.sh && chmod +x {wd}/run_pipeline.sh"),
            input=host_script,
            text=True,
            check=True,
        )
        subprocess.run(
            _ssh_cmd(target, f"setsid nohup bash {wd}/run_pipeline.sh > {wd}/pipeline.log 2>&1 < /dev/null &"),
            check=True,
        )

        deadline = time.monotonic() + watchdog_seconds
        done_file = shlex.quote(str(spec.paths.work_dir / "pipeline.done"))
        while time.monotonic() < deadline:
            probe = subprocess.run(
                _ssh_cmd(target, f"test -f {done_file} && cat {done_file}"),
                capture_output=True,
                text=True,
                check=False,
            )
            if probe.returncode == 0 and probe.stdout.strip().lstrip("-").isdigit():
                train_rc = int(probe.stdout.strip())
                return {"train_rc": train_rc, "eval_ran": True, "timed_out": False, "local_log_dir": str(log_dir)}
            time.sleep(poll_interval_s)
        train_rc = 124
        # The cost cap stops the eval and frees the GPUs even when the VM itself is kept.
        subprocess.run(
            _ssh_cmd(
                target,
                "pkill -f run_pipeline.sh; sudo docker rm -f halo-vllm halo-vllm-eval0 halo-vllm-eval1 halo-trainer",
            ),
            check=False,
        )
        return {"train_rc": 124, "eval_ran": False, "timed_out": True, "local_log_dir": str(log_dir)}
    finally:
        _fetch_remote_logs(target, spec.paths.work_dir, log_dir, train_rc=train_rc)


def run_dry_run(
    spec: CispoRunSpec,
    *,
    instance_type: str | None = None,
    datacenter: str | None = None,
    ssh_key_id: str | None = None,
    min_vram_gb: float | None = None,
    max_cost_usd: float = HARD_MAX_COST_USD,
    estimated_hours: float = 2.0,
    cost_per_hour_usd: float | None = None,
    execution_mode: str = "auto",
    boot_volume_id: str | None = None,
    eval_only: bool = False,
    eval_checkpoints: Sequence[str] = DEFAULT_EVAL_CHECKPOINTS,
    eval_workers: int | None = None,
    adapter_chain: Sequence[str] = (),
    run_name: str = "halo-cispo-v5-r64-v2",
    hf_ckpt_prefix: str | None = None,
    hf_evals_prefix: str | None = None,
    seed0_min_passed: int = 24,
    locked_usersim_phase: bool = False,
) -> dict[str, Any]:
    """Validate all contracts & bundle files, and render YAML + commands + CloudRift payload at $0."""
    topo = resolve_topology(spec.topology)
    effective_vram = topo.min_vram_gb if min_vram_gb is None else min_vram_gb
    _enforce_vram_floor(effective_vram, topo)
    chain = resolve_adapter_chain(adapter_chain)
    base_merged = spec.model_name_or_path_override or _resolve_base_merged_dir(spec.paths, chain)
    ckpt_prefix, evals_prefix = _resolve_hf_prefixes(
        run_name=run_name,
        adapter_chain=chain,
        hf_ckpt_prefix=hf_ckpt_prefix,
        hf_evals_prefix=hf_evals_prefix,
    )
    resolved_eval_workers = topo.default_eval_workers if eval_workers is None else int(eval_workers)

    is_4x = topo.name == TOPOLOGY_4X_L40S_48GB.name
    eff_instance = instance_type or (DEFAULT_L40S_4X_INSTANCE_TYPE if is_4x else DEFAULT_DRY_RUN_INSTANCE_TYPE)
    eff_dc = datacenter if datacenter is not None else (DEFAULT_L40S_4X_DC if is_4x else None)
    eff_hourly = cost_per_hour_usd or (DEFAULT_L40S_4X_COST_PER_HOUR_USD if is_4x else DEFAULT_DRY_RUN_COST_PER_HOUR_USD)
    with_public_ip = not is_4x
    resolved_mode = resolve_execution_mode(execution_mode, with_public_ip=with_public_ip)
    watchdog_s = compute_watchdog_seconds(max_cost_usd=max_cost_usd, hourly_usd=eff_hourly)
    trainer_image = resolve_docker_image_for_gpu("L40S" if is_4x else "RTX PRO 6000", eff_instance)

    cfg = build_cispo_config(spec)
    validate_runner_bundle(
        RUNNER_BUNDLE_FILES,
        cfg,
        trainer_pip_packages=spec.trainer_pip_packages,
        user_sim_provider=spec.user_sim_provider,
        user_sim_model=spec.user_sim_model,
        allow_nebius_override=spec.allow_nebius_override,
    )
    yaml_text = render_cispo_yaml(spec)

    cloudinit_user_data: str | None = None
    if resolved_mode == "cloudinit":
        dummy_ref = CloudInitBundleRef(
            repo_id=_DEFAULTS["evals_repo"],
            repo_type="dataset",
            bundle_prefix=f"{evals_prefix}/bundle",
            live_prefix=f"{evals_prefix}/live",
            bundle_sha256="0" * 64,
            yaml_sha256="0" * 64,
            pipeline_sha256="0" * 64,
        )
        cloudinit_user_data = build_cloudinit_user_data(
            run_id="dry-run-preview",
            secrets_env="HF_TOKEN=<redacted>\nBASETEN_API_KEY=<redacted>\n",
            bundle_ref=dummy_ref,
            work_dir=spec.paths.work_dir,
            ckpt_prefix=ckpt_prefix,
        )

    rent_payload = CloudRiftClient.build_rent_payload(
        instance_type=eff_instance,
        datacenter=eff_dc,
        ssh_key_id=ssh_key_id or "<ssh-key-id>",
        cloudinit_user_data=cloudinit_user_data,
        name="halo-cispo-dry-run",
        with_public_ip=with_public_ip,
        boot_volume_id=boot_volume_id,
    )
    summary: dict[str, Any] = {
        "status": "DRY RUN OK",
        "eval_only": eval_only,
        "topology": topo.name,
        "execution_mode": resolved_mode,
        "docker_trainer_image": trainer_image,
        "docker_vllm_image": HALO_VLLM_IMAGE,
        "max_cost_usd": max_cost_usd,
        "watchdog_seconds": watchdog_s,
        "max_attempts": 1,
        "adapter_chain": list(chain),
        "base_merged_dir": str(base_merged),
        "hf_ckpt_prefix": ckpt_prefix,
        "hf_evals_prefix": evals_prefix,
        "eval_workers": resolved_eval_workers,
        "eval_max_model_len": topo.eval_max_model_len,
        "seed0_min_passed": int(seed0_min_passed),
        "paths": spec.paths.as_str_dict(),
        "yaml": yaml_text,
        "remote_stages": build_remote_stage_commands(spec.paths, topology=topo),
        "detached_launcher": build_detached_remote_launcher(spec.paths, topology=topo),
        "cloudrift_rent_payload": rent_payload,
        "estimated_cost_usd": round(estimated_hours * eff_hourly, 2),
        "cost_per_hour_usd": eff_hourly,
        "estimated_hours": estimated_hours,
        "spent_usd": 0.0,
    }
    if eval_only:
        parsed_ckpts = parse_eval_checkpoints(eval_checkpoints)
        summary["eval_checkpoints"] = list(parsed_ckpts)
        summary["eval_pipeline_script"] = build_host_eval_only_pipeline_script(
            paths=spec.paths,
            topology=topo,
            trainer_image=trainer_image,
            watchdog_seconds=watchdog_s,
            eval_checkpoints=parsed_ckpts,
            eval_workers=resolved_eval_workers,
            adapter_chain=chain,
            base_merged_dir=base_merged,
            hf_ckpt_prefix=ckpt_prefix,
            hf_evals_prefix=evals_prefix,
            seed0_min_passed=seed0_min_passed,
            locked_usersim_phase=locked_usersim_phase,
        )
    else:
        summary["pipeline_script"] = build_host_docker_pipeline_script(
            paths=spec.paths,
            topology=topo,
            trainer_image=trainer_image,
            watchdog_seconds=watchdog_s,
            pip_packages=spec.trainer_pip_packages,
            adapter_chain=chain,
            base_merged_dir=base_merged,
            hf_ckpt_prefix=ckpt_prefix,
            hf_evals_prefix=evals_prefix,
            eval_workers=resolved_eval_workers,
            seed0_min_passed=seed0_min_passed,
        )
    if cloudinit_user_data is not None:
        summary["cloudinit_valid"] = True
        summary["cloudinit_bytes"] = len(cloudinit_user_data.encode("utf-8"))
    return summary


def _select_offer(
    client: CloudRiftClient,
    *,
    instance_type: str | None,
    topology: GpuTopology,
    min_vram_gb: float,
) -> GpuOffer:
    offers = client.find_available_gpus(min_vram_gb=min_vram_gb, gpu_count=topology.gpu_count)
    if instance_type:
        for offer in offers:
            if offer.variant_name == instance_type:
                return offer
        raise RuntimeError(f"Requested instance_type={instance_type!r} is not currently available on CloudRift")
    if topology.gpu_count == 2:
        chosen = pick_priority_2x_offer(offers)
        if chosen is not None:
            return chosen
    if not offers:
        raise RuntimeError(
            f"No live CloudRift GPUs available matching >= {min_vram_gb} GB VRAM x {topology.gpu_count} GPUs "
            f"(topology={topology.name})"
        )
    return offers[0]


def poll_for_offer(
    client: CloudRiftClient,
    *,
    topology_mode: str = "auto",
    instance_type: str | None = None,
    poll_timeout_minutes: float = 0.0,
    poll_interval_seconds: float = 180.0,
    fallback_4x_l40s: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[GpuOffer, GpuTopology]:
    """Poll CloudRift for 2x >=80GB (RTX PRO 6000 -> A100 -> H200); optionally fall back to 4x L40S."""
    if topology_mode in (TOPOLOGY_2X_80GB.name, TOPOLOGY_4X_L40S_48GB.name):
        topo = resolve_topology(topology_mode)
        return _select_offer(client, instance_type=instance_type, topology=topo, min_vram_gb=topo.min_vram_gb), topo

    deadline = time.monotonic() + max(0.0, poll_timeout_minutes * 60.0)
    while True:
        offers_2x = client.find_available_gpus(min_vram_gb=MIN_VRAM_14B_BF16_GB, gpu_count=2)
        chosen_2x = pick_priority_2x_offer(offers_2x)
        if chosen_2x is not None:
            return chosen_2x, TOPOLOGY_2X_80GB
        if time.monotonic() >= deadline:
            break
        remaining = deadline - time.monotonic()
        sys.stderr.write(
            f"[{time.strftime('%H:%M:%S')}] No 2x >=80GB NVIDIA available yet; "
            f"{remaining / 60.0:.1f}m left in poll window.\n"
        )
        sys.stderr.flush()
        sleep_fn(min(poll_interval_seconds, remaining))

    if fallback_4x_l40s:
        offers_4x = client.find_available_gpus(min_vram_gb=48, gpu_count=4, brands=("L40S",))
        if offers_4x:
            return offers_4x[0], TOPOLOGY_4X_L40S_48GB
    raise RuntimeError("No 2x >=80GB NVIDIA (or 4x L40S fallback) available on CloudRift after poll window")


def run_live(
    *,
    spec: CispoRunSpec,
    client: CloudRiftClient,
    instance_type: str | None = None,
    datacenter: str | None = None,
    ssh_key_id: str | None = None,
    key_path: Path = DEFAULT_KEY_PATH,
    min_vram_gb: float | None = None,
    gpu_count: int | None = None,
    max_cost_usd: float = HARD_MAX_COST_USD,
    run_name: str = "halo-cispo",
    execution_mode: str = "auto",
    remote_executor: RemoteExecutorFn | None = None,
    cost_out: Path | None = None,
    preselected_offer: GpuOffer | None = None,
    active_run_path: Path = DEFAULT_ACTIVE_RUN_PATH,
    spawn_reaper: bool = True,
    secrets_env_override: str | None = None,
    bundle_uploader: Callable[..., CloudInitBundleRef] | None = None,
    cloudinit_monitor: Callable[..., dict[str, Any]] | None = None,
    on_rented: Callable[[dict[str, Any]], None] | None = None,
    boot_volume_id: str | None = None,
    eval_only: bool = False,
    eval_checkpoints: Sequence[str] = DEFAULT_EVAL_CHECKPOINTS,
    eval_workers: int | None = None,
    adapter_chain: Sequence[str] = (),
    hf_ckpt_prefix: str | None = None,
    hf_evals_prefix: str | None = None,
    seed0_min_passed: int = 24,
    locked_usersim_phase: bool = False,
    keep_vm: bool = False,
) -> dict[str, Any]:
    """Rent one CloudRift VM (max_attempts=1, hard $10 cap), run pipeline, and terminate VM in ``finally``.

    ``keep_vm`` leaves the VM Active for queued work: no reaper, no active-run file, no teardown.
    """
    topo = resolve_topology(spec.topology)
    effective_vram = topo.min_vram_gb if min_vram_gb is None else min_vram_gb
    _enforce_vram_floor(effective_vram, topo)
    if gpu_count is not None and gpu_count != topo.gpu_count:
        raise ConfigContractError(f"gpu_count={gpu_count} mismatches topology {topo.name} (requires {topo.gpu_count})")
    chain = resolve_adapter_chain(adapter_chain)
    base_merged = spec.model_name_or_path_override or _resolve_base_merged_dir(spec.paths, chain)
    ckpt_prefix, evals_prefix = _resolve_hf_prefixes(
        run_name=run_name,
        adapter_chain=chain,
        hf_ckpt_prefix=hf_ckpt_prefix,
        hf_evals_prefix=hf_evals_prefix,
    )

    cfg = build_cispo_config(spec)
    validate_runner_bundle(
        RUNNER_BUNDLE_FILES,
        cfg,
        trainer_pip_packages=spec.trainer_pip_packages,
        user_sim_provider=spec.user_sim_provider,
        user_sim_model=spec.user_sim_model,
        allow_nebius_override=spec.allow_nebius_override,
    )

    offer = preselected_offer or _select_offer(
        client, instance_type=instance_type, topology=topo, min_vram_gb=effective_vram
    )
    watchdog_s = compute_watchdog_seconds(max_cost_usd=max_cost_usd, hourly_usd=offer.cost_per_hour_usd)
    chosen_dc = datacenter or offer.preferred_datacenter()
    with_public_ip = offer.has_public_ip(chosen_dc)
    resolved_mode = resolve_execution_mode(execution_mode, with_public_ip=with_public_ip)
    trainer_image = resolve_docker_image_for_gpu(offer.brand_short, offer.variant_name)

    resolved_ssh_key_id = ssh_key_id
    if not resolved_ssh_key_id:
        keys = client.list_ssh_keys()
        if not keys:
            raise RuntimeError("No SSH keys registered in CloudRift account")
        resolved_ssh_key_id = str(keys[0]["id"])

    run_id = f"{run_name}-{int(time.time())}-{uuid.uuid4().hex[:8]}"
    cloudinit_user_data: str | None = None
    bundle_ref: CloudInitBundleRef | None = None
    hf_token: str | None = None

    if resolved_mode == "cloudinit":
        secrets_env = secrets_env_override if secrets_env_override is not None else _read_local_secrets_env()
        hf_token = _extract_hf_token(secrets_env)
        yaml_text = render_cispo_yaml(spec)
        if eval_only:
            host_script = build_host_eval_only_pipeline_script(
                paths=spec.paths,
                topology=topo,
                trainer_image=trainer_image,
                watchdog_seconds=watchdog_s,
                eval_checkpoints=eval_checkpoints,
                eval_workers=eval_workers,
                adapter_chain=chain,
                base_merged_dir=base_merged,
                hf_ckpt_prefix=ckpt_prefix,
                hf_evals_prefix=evals_prefix,
                seed0_min_passed=seed0_min_passed,
                locked_usersim_phase=locked_usersim_phase,
            )
        else:
            host_script = build_host_docker_pipeline_script(
                paths=spec.paths,
                topology=topo,
                trainer_image=trainer_image,
                watchdog_seconds=watchdog_s,
                pip_packages=spec.trainer_pip_packages,
                adapter_chain=chain,
                base_merged_dir=base_merged,
                hf_ckpt_prefix=ckpt_prefix,
                hf_evals_prefix=evals_prefix,
                eval_workers=eval_workers,
                seed0_min_passed=seed0_min_passed,
            )
        evals_repo = _DEFAULTS["evals_repo"]
        bundle_prefix = f"{evals_prefix}/bundle"
        live_prefix = f"{evals_prefix}/live"
        if bundle_uploader is not None:
            bundle_ref = bundle_uploader(
                repo_root=REPO_ROOT,
                evals_repo=evals_repo,
                bundle_prefix=bundle_prefix,
                live_prefix=live_prefix,
                yaml_text=yaml_text,
                pipeline_script=host_script,
            )
        else:
            from huggingface_hub import HfApi  # noqa: PLC0415

            bundle_ref = upload_cloudinit_bundle_to_hf(
                hf_api=HfApi(token=hf_token),
                repo_root=REPO_ROOT,
                evals_repo=evals_repo,
                bundle_prefix=bundle_prefix,
                live_prefix=live_prefix,
                yaml_text=yaml_text,
                pipeline_script=host_script,
                forbidden_values=_extract_secret_values(secrets_env),
            )
        cloudinit_user_data = build_cloudinit_user_data(
            run_id=run_id,
            secrets_env=secrets_env,
            bundle_ref=bundle_ref,
            work_dir=spec.paths.work_dir,
            ckpt_prefix=ckpt_prefix,
        )

    started_mono = time.monotonic()
    started_epoch = time.time()
    rent_kwargs: dict[str, Any] = {
        "instance_type": offer.variant_name,
        "datacenter": chosen_dc,
        "ssh_key_id": resolved_ssh_key_id,
        "cloudinit_user_data": cloudinit_user_data,
        "name": run_name,
        "with_public_ip": with_public_ip,
    }
    if boot_volume_id is not None:
        rent_kwargs["boot_volume_id"] = boot_volume_id
    instance_id = client.rent_instance(**rent_kwargs)

    active_record: dict[str, Any] = {
        "instance_id": instance_id,
        "hourly_usd": offer.cost_per_hour_usd,
        "max_cost_usd": max_cost_usd,
        "started_at": started_epoch,
        "run_id": run_id,
        "pid": os.getpid(),
        "execution_mode": resolved_mode,
        "datacenter": chosen_dc,
        "instance_type": offer.variant_name,
        "boot_volume_id": boot_volume_id,
    }
    if bundle_ref is not None:
        active_record["hf_repo_id"] = bundle_ref.repo_id
        active_record["hf_repo_type"] = bundle_ref.repo_type
        active_record["hf_status_path"] = bundle_ref.status_path_in_repo

    reaper_proc: subprocess.Popen[bytes] | None = None
    terminated = False
    active_after_teardown: int | None = None
    outcome: dict[str, Any] = {}

    with install_termination_signal_handlers():
        try:
            if not keep_vm:
                write_active_run_file(active_run_path, active_record)
            if spawn_reaper and not keep_vm:
                reaper_proc = spawn_detached_reaper(
                    active_run_path=active_run_path,
                    key_path=key_path,
                    repo_root=REPO_ROOT,
                    run_id=run_id,
                )
                active_record["reaper_pid"] = reaper_proc.pid
            sys.stderr.write(f"RENTED_INSTANCE: {json.dumps(active_record)}\n")
            sys.stderr.flush()
            if on_rented is not None:
                on_rented(dict(active_record))

            if resolved_mode == "cloudinit":
                assert bundle_ref is not None
                if cloudinit_monitor is not None:
                    outcome = cloudinit_monitor(
                        client=client,
                        instance_id=instance_id,
                        run_id=run_id,
                        hourly_usd=offer.cost_per_hour_usd,
                        max_cost_usd=max_cost_usd,
                        bundle_ref=bundle_ref,
                        rent_started_monotonic=started_mono,
                    )
                else:
                    assert hf_token is not None
                    outcome = monitor_cloudinit_run(
                        client=client,
                        instance_id=instance_id,
                        run_id=run_id,
                        hourly_usd=offer.cost_per_hour_usd,
                        max_cost_usd=max_cost_usd,
                        fetch_status=lambda: fetch_hf_live_status(
                            repo_id=bundle_ref.repo_id,
                            status_path_in_repo=bundle_ref.status_path_in_repo,
                            hf_token=hf_token,
                            repo_type=bundle_ref.repo_type,
                        ),
                        rent_started_monotonic=started_mono,
                    )
            else:
                target = client.wait_for_ssh(instance_id, with_public_ip=with_public_ip)
                sys.stderr.write(
                    f"SSH_CONNECTED: {json.dumps({'instance_id': target.instance_id, 'host': target.host, 'port': target.port, 'username': target.username})}\n"
                )
                sys.stderr.flush()
                if remote_executor is not None:
                    outcome = remote_executor(target, spec)
                else:
                    remaining_watchdog = max(60, int(watchdog_s - (time.monotonic() - started_mono)))
                    outcome = _default_ssh_remote_executor(
                        target,
                        spec,
                        trainer_image=trainer_image,
                        watchdog_seconds=remaining_watchdog,
                        run_id=run_id,
                        eval_only=eval_only,
                        eval_checkpoints=eval_checkpoints,
                        eval_workers=eval_workers,
                        adapter_chain=chain,
                        hf_ckpt_prefix=ckpt_prefix,
                        hf_evals_prefix=evals_prefix,
                        seed0_min_passed=seed0_min_passed,
                        locked_usersim_phase=locked_usersim_phase,
                    )
        finally:
            try:
                if not keep_vm:
                    remaining = client.terminate_and_verify(instance_id)
                    active_after_teardown = len(remaining)
                    terminated = True
                    remove_active_run_file(active_run_path)
                    if reaper_proc is not None and reaper_proc.poll() is None:
                        reaper_proc.terminate()
            finally:
                elapsed_s = round(time.monotonic() - started_mono, 2)
                report = {
                    "instance_id": instance_id,
                    "run_id": run_id,
                    "instance_type": offer.variant_name,
                    "brand_short": offer.brand_short,
                    "topology": topo.name,
                    "execution_mode": resolved_mode,
                    "docker_trainer_image": trainer_image,
                    "datacenter": chosen_dc,
                    "boot_volume_id": boot_volume_id,
                    "with_public_ip": with_public_ip,
                    "max_cost_usd": max_cost_usd,
                    "watchdog_seconds": watchdog_s,
                    "cost_per_hour_usd": offer.cost_per_hour_usd,
                    "elapsed_seconds": elapsed_s,
                    "estimated_cost_usd": round((elapsed_s / 3600.0) * offer.cost_per_hour_usd, 4),
                    "terminated": terminated,
                    "kept_vm": keep_vm,
                    "active_instances_after_teardown": active_after_teardown,
                    "kill_reason": outcome.get("kill_reason"),
                    "train_rc": outcome.get("train_rc"),
                    "eval_ran": outcome.get("eval_ran", False),
                    "last_status": outcome.get("last_status"),
                }
                if cost_out is not None:
                    cost_out.parent.mkdir(parents=True, exist_ok=True)
                    cost_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CloudRift CISPO runner (--dry-run is $0).")
    parser.add_argument("--provider", choices=("cloudrift",), default="cloudrift", help="Compute provider (CloudRift only).")
    parser.add_argument(
        "--topology",
        choices=("auto", TOPOLOGY_2X_80GB.name, TOPOLOGY_4X_L40S_48GB.name),
        default=TOPOLOGY_2X_80GB.name,
        help="GPU topology profile (default: 2x_80gb; use 'auto' with --fallback-4x-l40s for polling).",
    )
    parser.add_argument(
        "--execution-mode",
        choices=("auto", "ssh", "cloudinit"),
        default="auto",
        help="Execution mode: auto always selects ssh (including port-forwarded SSH); pass cloudinit explicitly if needed.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate everything and print plan/payload with $0 spent.")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training; run isolated /work/eval_venv dual-server parallel dev_ul_45 eval on requested checkpoints.",
    )
    parser.add_argument(
        "--eval-checkpoints",
        default=",".join(DEFAULT_EVAL_CHECKPOINTS),
        help="Comma-separated checkpoint names to evaluate in --eval-only mode (default: checkpoint-15,checkpoint-10).",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/work"), help="Canonical remote work directory.")
    parser.add_argument("--instance-type", default=None, help="Optional exact CloudRift variant name.")
    parser.add_argument("--datacenter", default=None, help="Optional CloudRift datacenter ID.")
    parser.add_argument(
        "--boot-volume-id",
        default=None,
        help="Optional CloudRift saved boot volume UUID (auto-detects warm L40S volume if Available; 'none' disables).",
    )
    parser.add_argument("--ssh-key-id", default=None, help="Optional CloudRift SSH key UUID.")
    parser.add_argument("--key-path", type=Path, default=DEFAULT_KEY_PATH, help="Path to CloudRift API key file.")
    parser.add_argument("--min-vram-gb", type=float, default=None, help="Min per-GPU VRAM in GB (defaults to topology floor).")
    parser.add_argument("--max-cost-usd", type=float, default=HARD_MAX_COST_USD, help="Hard USD cost cap (<= $10.00).")
    parser.add_argument("--poll-timeout-minutes", type=float, default=0.0, help="Minutes to poll for 2x >=80GB before fallback.")
    parser.add_argument("--poll-interval-seconds", type=float, default=180.0, help="Seconds between availability polls.")
    parser.add_argument("--fallback-4x-l40s", action="store_true", help="Fall back to 4x L40S 48GB if 2x >=80GB stays sold out.")
    parser.add_argument("--max-steps", type=int, default=20, help="Total training steps.")
    parser.add_argument("--save-steps", type=int, default=5, help="Checkpoint save cadence.")
    parser.add_argument("--eval-steps", type=int, default=0, help="Online eval cadence (0 disables mid-train eval).")
    parser.add_argument("--learning-rate", type=float, default=2.5e-6, help="Peak learning rate.")
    parser.add_argument("--warmup-steps", type=int, default=1, help="Warmup steps.")
    parser.add_argument("--beta", type=float, default=0.01, help="KL regularization beta.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Trainer seed; it orders the prompt sampler, so a continuation run must change it to avoid replaying the first run's prompts.",
    )
    parser.add_argument(
        "--adapter-chain",
        default=None,
        help="Optional sequential adapter chain preset (e.g. 'rft_v3_8_tgc') or comma-separated HF subpaths.",
    )
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=None,
        help="Parallel eval workers per vLLM server (defaults to 4 on 4x_l40s_48gb, 8 on 2x_80gb).",
    )
    parser.add_argument(
        "--seed0-min-passed",
        type=int,
        default=24,
        help="Minimum dev_ul_45 Seed-0 I-TGC passes required to unlock Seeds 1-2 + General Canary.",
    )
    parser.add_argument(
        "--locked-usersim-phase",
        action="store_true",
        help="--eval-only: then eval the base merged model and best Seed-0 checkpoint under the locked CloudRift user-sim.",
    )
    parser.add_argument(
        "--keep-vm",
        action="store_true",
        help="Leave the VM Active after the run: the cost cap then stops the eval only, never the VM.",
    )
    parser.add_argument("--hf-ckpt-prefix", default=None, help="Optional HF checkpoints path prefix.")
    parser.add_argument("--hf-evals-prefix", default=None, help="Optional HF evals/logs path prefix.")
    parser.add_argument("--run-name", default="halo-cispo-v5-r64-v2", help="CloudRift VM label.")
    parser.add_argument("--estimated-hours", type=float, default=2.0, help="Dry-run cost estimate duration in hours.")
    parser.add_argument("--cost-out", type=Path, default=None, help="Path to write structured cost JSON report.")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    eval_ckpts = parse_eval_checkpoints(args.eval_checkpoints) if args.eval_only else DEFAULT_EVAL_CHECKPOINTS
    chain = resolve_adapter_chain(args.adapter_chain)
    paths = WorkPaths(args.work_dir)
    base_merged_override = _resolve_base_merged_dir(paths, chain) if chain else None
    if args.dry_run:
        dry_topo = TOPOLOGY_2X_80GB.name if args.topology == "auto" else args.topology
        spec = CispoRunSpec(
            paths=paths,
            model_name_or_path_override=base_merged_override,
            topology=dry_topo,
            max_steps=args.max_steps,
            save_steps=args.save_steps,
            eval_steps=args.eval_steps,
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            beta=args.beta,
            seed=args.seed,
        )
        summary = run_dry_run(
            spec,
            instance_type=args.instance_type,
            datacenter=args.datacenter,
            ssh_key_id=args.ssh_key_id,
            min_vram_gb=args.min_vram_gb,
            max_cost_usd=args.max_cost_usd,
            estimated_hours=args.estimated_hours,
            execution_mode=args.execution_mode,
            boot_volume_id=None if (args.boot_volume_id or "").lower() == "none" else args.boot_volume_id,
            eval_only=args.eval_only,
            eval_checkpoints=eval_ckpts,
            eval_workers=args.eval_workers,
            adapter_chain=chain,
            run_name=args.run_name,
            hf_ckpt_prefix=args.hf_ckpt_prefix,
            hf_evals_prefix=args.hf_evals_prefix,
            seed0_min_passed=args.seed0_min_passed,
            locked_usersim_phase=args.locked_usersim_phase,
        )
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return 0

    client = CloudRiftClient(key_path=args.key_path, max_attempts=1)
    offer, topo = poll_for_offer(
        client,
        topology_mode=args.topology,
        instance_type=args.instance_type,
        poll_timeout_minutes=args.poll_timeout_minutes,
        poll_interval_seconds=args.poll_interval_seconds,
        fallback_4x_l40s=args.fallback_4x_l40s,
    )
    spec = CispoRunSpec(
        paths=paths,
        model_name_or_path_override=base_merged_override,
        topology=topo.name,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        beta=args.beta,
        seed=args.seed,
    )
    resolved_boot_vol: str | None = None
    if (args.boot_volume_id or "").lower() != "none":
        if args.boot_volume_id:
            resolved_boot_vol = client.find_available_boot_volume(args.boot_volume_id)
        elif topo.name == TOPOLOGY_4X_L40S_48GB.name:
            resolved_boot_vol = client.find_available_boot_volume(DEFAULT_WARM_BOOT_VOLUME_ID) or client.find_available_boot_volume()

    report = run_live(
        spec=spec,
        client=client,
        instance_type=offer.variant_name,
        datacenter=args.datacenter,
        ssh_key_id=args.ssh_key_id,
        key_path=args.key_path,
        min_vram_gb=args.min_vram_gb,
        max_cost_usd=args.max_cost_usd,
        run_name=args.run_name,
        execution_mode=args.execution_mode,
        cost_out=args.cost_out,
        preselected_offer=offer,
        boot_volume_id=resolved_boot_vol,
        eval_only=args.eval_only,
        eval_checkpoints=eval_ckpts,
        eval_workers=args.eval_workers,
        adapter_chain=chain,
        hf_ckpt_prefix=args.hf_ckpt_prefix,
        hf_evals_prefix=args.hf_evals_prefix,
        seed0_min_passed=args.seed0_min_passed,
        locked_usersim_phase=args.locked_usersim_phase,
        keep_vm=args.keep_vm,
    )
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
