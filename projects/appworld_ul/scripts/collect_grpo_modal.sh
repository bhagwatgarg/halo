#!/usr/bin/env bash
# Deploy Halo's 128k vLLM eval server and run offline GRPO collection completely on Modal (zero local workers).
#
# Usage:
#   bash projects/appworld_ul/scripts/collect_grpo_modal.sh \
#     --tasks projects/appworld_ul/.cache/hub_28550d17/data/grpo/tasks.jsonl \
#     --output-dir /mnt/halo/datasets/appworld_ul/grpo_offline/v3_a_8attempts \
#     [--start-adapter name=/mnt/halo/.../checkpoint-<n>] [--gpu A100-80GB] [--max-model-len 131072] \
#     [--attempts 8] [--max-workers 32] [--budget-cap-usd 1.0] [--user-sim-provider nebius] \
#     [--max-tasks N] [--secrets-dir DIR] [--wait | --detach]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

TASKS=""
OUTPUT_DIR=""
START_ADAPTER="v3_a=/mnt/halo/checkpoints/appworld-v3-a/checkpoint-117"
START_ADAPTER_EXPLICIT=0
BASE_MODEL=""
PROFILE="${APPWORLD_MODEL_PROFILE:-}"
GPU="A100-80GB"
GPU_EXPLICIT=0
MAX_MODEL_LEN="131072"
ATTEMPTS="8"
MAX_WORKERS="32"
BUDGET_CAP_USD="1.0"
USER_SIM_PROVIDER="nebius"
MAX_TASKS=""
SECRETS_DIR="${SECRETS_DIR:-${HOME}/.config/secrets/halo}"
MODE="detach"
APP_NAME="${APPWORLD_MODAL_APP_NAME:-halo-appworld-ul-ministral3-14b}"
VOLUME_NAME="halo-runs"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --tasks) TASKS="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --start-adapter) START_ADAPTER="$2"; START_ADAPTER_EXPLICIT=1; shift 2 ;;
    --base-model) BASE_MODEL="$2"; shift 2 ;;
    --gpu) GPU="$2"; GPU_EXPLICIT=1; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --attempts) ATTEMPTS="$2"; shift 2 ;;
    --max-workers) MAX_WORKERS="$2"; shift 2 ;;
    --budget-cap-usd) BUDGET_CAP_USD="$2"; shift 2 ;;
    --user-sim-provider) USER_SIM_PROVIDER="$2"; shift 2 ;;
    --max-tasks) MAX_TASKS="$2"; shift 2 ;;
    --secrets-dir) SECRETS_DIR="$2"; shift 2 ;;
    --wait) MODE="wait"; shift ;;
    --detach) MODE="detach"; shift ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${TASKS}" || -z "${OUTPUT_DIR}" ]]; then
  echo "ERROR: --tasks and --output-dir are required" >&2
  exit 2
fi

if [[ "${OUTPUT_DIR}" != /mnt/halo/* ]]; then
  echo "ERROR: --output-dir must start with /mnt/halo/, got ${OUTPUT_DIR}" >&2
  exit 2
fi

if [[ ! -f "${TASKS}" || ! -r "${TASKS}" ]]; then
  echo "ERROR: --tasks file not found or unreadable: ${TASKS}" >&2
  exit 2
fi

if [[ -n "${START_ADAPTER}" && ( "${START_ADAPTER_EXPLICIT}" == "1" || -z "${PROFILE}" ) ]]; then
  START_NAME="${START_ADAPTER%%=*}"
  START_PATH="${START_ADAPTER#*=}"
  if [[ "${START_ADAPTER}" != *=* || -z "${START_NAME}" || "${START_PATH}" != /mnt/halo/*/checkpoint-* ]]; then
    echo "ERROR: --start-adapter must be name=/mnt/halo/<dir>/<run>/checkpoint-<n>, got ${START_ADAPTER}" >&2
    exit 2
  fi
fi

source "${SCRIPT_DIR}/modal_env.sh"

if [[ -n "${PROFILE}" ]]; then
  eval "$("${PYTHON_BIN}" "${SCRIPT_DIR}/model_profiles.py" --profile "${PROFILE}" --mode grpo_sort)"
  export APPWORLD_MODEL_PROFILE="${PROFILE}"
  if [[ -z "${APPWORLD_MODAL_APP_NAME:-}" ]]; then
    APP_NAME="${PROFILE_MODAL_APP_NAME}"
    export APPWORLD_MODAL_APP_NAME="${APP_NAME}"
  fi
  if [[ "${GPU_EXPLICIT}" == "0" ]]; then GPU="${PROFILE_VLLM_GPU}"; fi
  export APPWORLD_VLLM_CONFIG_FORMAT="${APPWORLD_VLLM_CONFIG_FORMAT:-${PROFILE_VLLM_CONFIG_FORMAT}}"
  export APPWORLD_VLLM_TOKENIZER_MODE="${APPWORLD_VLLM_TOKENIZER_MODE:-${PROFILE_VLLM_TOKENIZER_MODE}}"
  if [[ -n "${PROFILE_VLLM_CHAT_TEMPLATE}" ]]; then
    export APPWORLD_VLLM_CHAT_TEMPLATE="${APPWORLD_VLLM_CHAT_TEMPLATE:-${PROFILE_VLLM_CHAT_TEMPLATE}}"
  fi
  if [[ -n "${PROFILE_VLLM_EXTRA_ARGS}" ]]; then
    export APPWORLD_VLLM_EXTRA_ARGS="${APPWORLD_VLLM_EXTRA_ARGS:-${PROFILE_VLLM_EXTRA_ARGS}}"
  fi
  if [[ -n "${PROFILE_VLLM_REASONING_PARSER}" ]]; then
    export APPWORLD_VLLM_REASONING_PARSER="${APPWORLD_VLLM_REASONING_PARSER:-${PROFILE_VLLM_REASONING_PARSER}}"
  fi
  export APPWORLD_VLLM_MODEL="${BASE_MODEL:-${APPWORLD_VLLM_MODEL:-${PROFILE_CACHED_MODEL_DIR}}}"
  export APPWORLD_VLLM_MODEL_ID="${PROFILE_MODEL_ID}"
  if [[ "${START_ADAPTER_EXPLICIT}" == "0" && "${PROFILE_SUPPORTS_VLLM_LORA}" == "0" ]]; then
    START_ADAPTER=""
  fi
elif [[ -n "${BASE_MODEL}" ]]; then
  export APPWORLD_VLLM_MODEL="${BASE_MODEL}"
fi

if [[ -n "${START_ADAPTER}" ]]; then
  START_NAME="${START_ADAPTER%%=*}"
  START_PATH="${START_ADAPTER#*=}"
  if [[ "${START_ADAPTER}" != *=* || -z "${START_NAME}" || "${START_PATH}" != /mnt/halo/*/checkpoint-* ]]; then
    echo "ERROR: --start-adapter must be name=/mnt/halo/<dir>/<run>/checkpoint-<n>, got ${START_ADAPTER}" >&2
    exit 2
  fi
else
  START_NAME="base"
  START_PATH=""
fi

# Resolve API secrets silently without ever echoing key values.
while IFS=$'\t' read -r key val; do
  export "${key}=${val}"
done < <(
  PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" - "${USER_SIM_PROVIDER}" "${SECRETS_DIR}" <<'PY'
import os
import sys
from projects.appworld_ul.compiler.secrets import resolve_secret

provider = sys.argv[1]
secrets_dir = sys.argv[2]
specs = [
    ("NEBIUS_API_KEY", "nebius.key", provider == "nebius"),
    ("OPENROUTER_API_KEY", "openrouter.key", provider == "nebius"),
    ("JARVISLABS_API_KEY", "jarvislabs.key", False),
]
missing = []
resolved = {}
for env_var, secret_file, required in specs:
    val = resolve_secret(env_var=env_var, secret_file=secret_file, secrets_dir=secrets_dir, required=False)
    if not val:
        if required:
            missing.append(env_var)
        continue
    if "\n" in val or "\r" in val or "\t" in val:
        raise SystemExit(f"ERROR: secret {env_var} contains invalid control whitespace")
    resolved[env_var] = val

if missing:
    raise SystemExit(f"ERROR: missing required API credential(s) for user_sim_provider={provider!r}: {', '.join(missing)}")

for k, v in resolved.items():
    print(f"{k}\t{v}")
PY
)

export APPWORLD_VLLM_GPU="${GPU}"
export APPWORLD_VLLM_SERVED_NAME="base"
export APPWORLD_VLLM_LORA_MODULES="${START_ADAPTER}"
export APPWORLD_VLLM_MAX_MODEL_LEN="${MAX_MODEL_LEN}"
unset APPWORLD_VLLM_TOOL_CALL_PARSER || true

STOP_APP_ON_EXIT=1
DEPLOYED_APP_ID=""

cleanup() {
  local rc=$?
  if [[ "${STOP_APP_ON_EXIT}" == "1" ]]; then
    echo ""
    echo "=== [cleanup] Stopping Modal app (${DEPLOYED_APP_ID:-${APP_NAME}}) ==="
    "${MODAL_CMD[@]}" app stop -y "${DEPLOYED_APP_ID:-${APP_NAME}}" >/dev/null 2>&1 || "${MODAL_CMD[@]}" app stop -y "${APP_NAME}" >/dev/null 2>&1 || true
    sleep 3
    echo "=== [cleanup] Active containers ==="
    "${MODAL_CMD[@]}" container list || true
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

cd "${REPO_ROOT}"

echo "=== 1. Deploying serve_vllm_eval (${GPU}, ${MAX_MODEL_LEN} ctx, adapter ${START_NAME}) + collect_grpo_offline ==="
DEPLOY_OUT="$("${MODAL_CMD[@]}" deploy "${REPO_ROOT}/projects/appworld_ul/scripts/modal_train_and_eval.py" 2>&1)"
echo "${DEPLOY_OUT}"

VLLM_BASE_URL="$("${PYTHON_BIN}" - "${DEPLOY_OUT}" <<'PY'
import re
import sys

unwrapped = re.sub(r"\n\s*[│├└─\s]*", "", sys.argv[1])
m = re.search(r"https://[a-zA-Z0-9._-]+serve-vllm-eval[a-zA-Z0-9._-]*\.modal\.run", unwrapped)
if not m:
    m = re.search(r"https://[a-zA-Z0-9._-]+\.modal\.run", unwrapped)
if not m:
    raise SystemExit("Could not parse serve_vllm_eval URL")
print(m.group(0).rstrip("/"))
PY
)"
VLLM_V1_URL="${VLLM_BASE_URL}/v1"
echo "=== Live vLLM endpoint: ${VLLM_V1_URL} ==="

APP_LIST_JSON="$("${MODAL_CMD[@]}" app list --json 2>/dev/null || echo "[]")"
DEPLOYED_APP_ID="$("${PYTHON_BIN}" - "${APP_NAME}" "${APP_LIST_JSON}" <<'PY'
import json
import sys

apps = json.loads(sys.argv[2] or "[]")
for app in apps:
    if app.get("description") == sys.argv[1] and str(app.get("state", "")).startswith("deployed"):
        print(app.get("app_id", ""))
        break
PY
)"
echo "=== Deployed App ID: ${DEPLOYED_APP_ID:-${APP_NAME}} ==="

TASKS_BASENAME="$(basename "${TASKS}")"
TASKS_VOL_REL="/datasets/appworld_ul/grpo_tasks/${TASKS_BASENAME}"
TASKS_REMOTE="/mnt/halo${TASKS_VOL_REL}"

echo "=== 2. Uploading ${TASKS} -> ${VOLUME_NAME}:${TASKS_VOL_REL} ==="
"${MODAL_CMD[@]}" volume put -f "${VOLUME_NAME}" "${TASKS}" "${TASKS_VOL_REL}"

echo "=== 3. Waiting for ${VLLM_V1_URL}/models (${START_NAME}) ==="
"${PYTHON_BIN}" - "${VLLM_V1_URL}" "${START_NAME}" <<'PY'
import json
import sys
import time
import urllib.request

url = sys.argv[1].rstrip("/") + "/models"
wanted = sys.argv[2]
t0 = time.time()
deadline = t0 + 900
while time.time() < deadline:
    try:
        req = urllib.request.Request(url, headers={"Authorization": "Bearer EMPTY"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ids = [x["id"] for x in data.get("data", [])]
        print(f"Registered models ({len(ids)}): {ids}", flush=True)
        if wanted not in ids:
            raise SystemExit(f"Missing expected model {wanted!r} on vLLM: {ids}")
        raise SystemExit(0)
    except SystemExit:
        raise
    except Exception as exc:
        print(f"  waiting ({time.time() - t0:.0f}s): {exc}", flush=True)
        time.sleep(10)
raise SystemExit("Timed out waiting for /v1/models")
PY

echo "=== 4. Checking modal container list for ${APP_NAME} (must be <= 1 container) ==="
CONT_JSON="$("${MODAL_CMD[@]}" container list --json)"
echo "${CONT_JSON}"
CONT_COUNT="$("${PYTHON_BIN}" -c "import json, sys; sys.path.insert(0, '${REPO_ROOT}'); from projects.appworld_ul.scripts.modal_train_and_eval import count_app_containers; print(count_app_containers(json.loads(sys.argv[3] or '[]'), sys.argv[1], app_id=sys.argv[2]))" "${APP_NAME}" "${DEPLOYED_APP_ID}" "${CONT_JSON}")"
echo "Active container count (${APP_NAME}): ${CONT_COUNT}"
if [[ "${CONT_COUNT}" -gt 1 ]]; then
  echo "ERROR: Expected <= 1 active container for ${APP_NAME}, found ${CONT_COUNT}!" >&2
  exit 1
fi

echo "=== 5. Launching collect_grpo_offline on Modal (${MODE} mode) ==="
if [[ "${MODE}" == "wait" ]]; then
  uvx --from modal python - "${APP_NAME}" "${TASKS_REMOTE}" "${OUTPUT_DIR}" "${VLLM_V1_URL}" "${START_NAME}" \
    "${ATTEMPTS}" "${MAX_WORKERS}" "${BUDGET_CAP_USD}" "${USER_SIM_PROVIDER}" "${MAX_TASKS}" "${START_ADAPTER}" "${GPU}" <<'PY'
import json
import sys
import modal

_, app_name, tasks_remote, output_dir, policy_base_url, policy_model, attempts, max_workers, budget_cap_usd, user_sim_provider, max_tasks, start_adapter, vllm_gpu = sys.argv
fn = modal.Function.from_name(app_name, "collect_grpo_offline")
result = fn.remote(
    tasks_remote=tasks_remote,
    output_dir=output_dir,
    policy_base_url=policy_base_url,
    policy_model=policy_model,
    attempts=int(attempts),
    max_workers=int(max_workers),
    budget_cap_usd=float(budget_cap_usd),
    user_sim_provider=user_sim_provider,
    max_tasks=int(max_tasks) if max_tasks else None,
    start_adapter=start_adapter,
    vllm_gpu=vllm_gpu,
)
print(json.dumps(result, indent=2))
PY
else
  CALL_ID="$(uvx --from modal python - "${APP_NAME}" "${TASKS_REMOTE}" "${OUTPUT_DIR}" "${VLLM_V1_URL}" "${START_NAME}" \
    "${ATTEMPTS}" "${MAX_WORKERS}" "${BUDGET_CAP_USD}" "${USER_SIM_PROVIDER}" "${MAX_TASKS}" "${START_ADAPTER}" "${GPU}" <<'PY'
import sys
import modal

_, app_name, tasks_remote, output_dir, policy_base_url, policy_model, attempts, max_workers, budget_cap_usd, user_sim_provider, max_tasks, start_adapter, vllm_gpu = sys.argv
fn = modal.Function.from_name(app_name, "collect_grpo_offline")
call = fn.spawn(
    tasks_remote=tasks_remote,
    output_dir=output_dir,
    policy_base_url=policy_base_url,
    policy_model=policy_model,
    attempts=int(attempts),
    max_workers=int(max_workers),
    budget_cap_usd=float(budget_cap_usd),
    user_sim_provider=user_sim_provider,
    max_tasks=int(max_tasks) if max_tasks else None,
    start_adapter=start_adapter,
    vllm_gpu=vllm_gpu,
)
print(call.object_id)
PY
)"
  STOP_APP_ON_EXIT=0
  VOL_OUT_REL="${OUTPUT_DIR#/mnt/halo}"
  echo "=== Detached collection spawned on Modal ==="
  echo "  call_id:    ${CALL_ID}"
  echo "  app_id:     ${DEPLOYED_APP_ID:-${APP_NAME}}"
  echo "  output_dir: ${OUTPUT_DIR}"
  echo "  note:       serve_vllm_eval automatically scales GPU to 0 after 120s idle once collection finishes."
  echo "Monitor with:"
  echo "  ${MODAL_CMD[*]} app logs ${DEPLOYED_APP_ID:-${APP_NAME}}"
  echo "  ${MODAL_CMD[*]} volume ls ${VOLUME_NAME} ${VOL_OUT_REL}/collect"
  echo "  ${MODAL_CMD[*]} container list"
fi
