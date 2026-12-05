#!/usr/bin/env bash
# Single-command Modal 1x B200 Multi-LoRA vLLM eval sweep with strict 1-container check,
# 5-task canary gate, and guaranteed EXIT/INT/TERM Modal teardown.
#
# Usage:
#   bash projects/appworld_ul/scripts/run_modal_eval_sweep.sh \
#     --lora-modules "armA_ep1=/mnt/halo/runs/.../checkpoint-48,armA_ep2=/mnt/halo/runs/.../checkpoint-98" \
#     --models "armA_ep1,armA_ep2" \
#     --overlay-jsonl /path/to/dev_ul_45.jsonl \
#     --output-root /path/to/out_root
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

LORA_MODULES=""
MODELS=""
OVERLAY_JSONL=""
OUTPUT_ROOT="/tmp/appworld_ul_modal_sweep"
DATA_ROOT="${APPWORLD_ROOT:-}"
SECRETS_DIR="${SECRETS_DIR:-${HOME}/.config/secrets/halo}"
MODAL_TOML="${MODAL_TOML:-${HOME}/.config/secrets/halo/modal.toml}"
APP_NAME="halo-appworld-ul-ministral3-14b"
SEED="42"
MAX_WORKERS="45"
CANARY_LIMIT="5"
BUDGET_CAP_USD="0.25"
USER_SIM_PROVIDER="nebius"
MAX_CANARY_ERRORS="1"
MAX_CANARY_LOOP_ABORTS="2"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lora-modules) LORA_MODULES="$2"; shift 2 ;;
    --models) MODELS="$2"; shift 2 ;;
    --overlay-jsonl) OVERLAY_JSONL="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --secrets-dir) SECRETS_DIR="$2"; shift 2 ;;
    --modal-toml) MODAL_TOML="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --max-workers) MAX_WORKERS="$2"; shift 2 ;;
    --canary-limit) CANARY_LIMIT="$2"; shift 2 ;;
    --budget-cap-usd) BUDGET_CAP_USD="$2"; shift 2 ;;
    --user-sim-provider) USER_SIM_PROVIDER="$2"; shift 2 ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${LORA_MODULES}" || -z "${MODELS}" || -z "${OVERLAY_JSONL}" ]]; then
  echo "ERROR: --lora-modules, --models, and --overlay-jsonl are required" >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${REPO_ROOT}/projects/appworld_ul/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/projects/appworld_ul/.venv/bin/python"
  else
    PYTHON_BIN="$(command -v python3 || command -v python)"
  fi
fi

# Load Modal credentials in memory without ever printing them.
if [[ -z "${MODAL_TOKEN_ID:-}" || -z "${MODAL_TOKEN_SECRET:-}" ]]; then
  if [[ ! -f "${MODAL_TOML}" ]]; then
    echo "ERROR: Modal credentials not set and ${MODAL_TOML} not found" >&2
    exit 1
  fi
  while IFS=$'\t' read -r k v; do
    export "${k}=${v}"
  done < <("${PYTHON_BIN}" - "${MODAL_TOML}" <<'PY'
import sys
kv = {}
with open(sys.argv[1], encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("[") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        kv[k.strip()] = v.strip().strip("\"'")
print(f"MODAL_TOKEN_ID\t{kv['token_id']}")
print(f"MODAL_TOKEN_SECRET\t{kv['token_secret']}")
PY
  )
fi

export MODAL_IMAGE_BUILDER_VERSION="2025.06"
export APPWORLD_VLLM_SERVED_NAME="base"
export APPWORLD_VLLM_LORA_MODULES="${LORA_MODULES}"

MODAL_CMD=(uvx --from modal --with pyyaml modal)
mkdir -p "${OUTPUT_ROOT}"
DEPLOYED_APP_ID=""

cleanup() {
  local rc=$?
  echo ""
  echo "=== [cleanup] Stopping Modal app (${DEPLOYED_APP_ID:-${APP_NAME}}) ==="
  "${MODAL_CMD[@]}" app stop -y "${DEPLOYED_APP_ID:-${APP_NAME}}" || "${MODAL_CMD[@]}" app stop -y "${APP_NAME}" || true
  sleep 5
  echo "=== [cleanup] Verifying modal container list ==="
  "${MODAL_CMD[@]}" container list || true
  echo "=== [cleanup] Verifying modal app list ==="
  "${MODAL_CMD[@]}" app list || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "=== 1. Deploying serve_vllm_eval (strictly max_containers=1, concurrent=100, 64k, Multi-LoRA) ==="
DEPLOY_OUT="$("${MODAL_CMD[@]}" deploy "${REPO_ROOT}/projects/appworld_ul/scripts/modal_train_and_eval.py" 2>&1)"
echo "${DEPLOY_OUT}"

VLLM_BASE_URL="$("${PYTHON_BIN}" - "${DEPLOY_OUT}" <<'PY'
import re, sys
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

# Capture active app ID for reliable teardown.
DEPLOYED_APP_ID="$("${MODAL_CMD[@]}" app list 2>/dev/null | awk '/deployed/ {print $1; exit}' || true)"
echo "=== Deployed App ID: ${DEPLOYED_APP_ID:-${APP_NAME}} ==="

echo "=== 2. Waiting for /v1/models ==="
"${PYTHON_BIN}" - "${VLLM_V1_URL}" "${MODELS}" <<'PY'
import json, sys, time, urllib.request
url = sys.argv[1].rstrip("/") + "/models"
wanted = [m.strip() for m in sys.argv[2].split(",") if m.strip()]
t0 = time.time()
deadline = t0 + 600
while time.time() < deadline:
    try:
        req = urllib.request.Request(url, headers={"Authorization": "Bearer EMPTY"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ids = [x["id"] for x in data.get("data", [])]
        print(f"Registered models ({len(ids)}): {ids}", flush=True)
        missing = [m for m in wanted if m not in ids]
        if missing:
            raise SystemExit(f"Missing expected models on vLLM: {missing}")
        raise SystemExit(0)
    except SystemExit:
        raise
    except Exception as exc:
        print(f"  waiting ({time.time() - t0:.0f}s): {exc}", flush=True)
        time.sleep(10)
raise SystemExit("Timed out waiting for /v1/models")
PY

echo "=== 3. Checking modal container list (must be <= 1 container) ==="
CONT_OUT="$("${MODAL_CMD[@]}" container list 2>&1)"
echo "${CONT_OUT}"
CONT_COUNT="$("${PYTHON_BIN}" - "${CONT_OUT}" <<'PY'
import re, sys
ids = re.findall(r"\bta-[A-Za-z0-9]+\b", sys.argv[1])
print(len(set(ids)))
PY
)"
echo "Active container count: ${CONT_COUNT}"
if [[ "${CONT_COUNT}" -gt 1 ]]; then
  echo "ERROR: Expected <= 1 active container, found ${CONT_COUNT}!" >&2
  exit 1
fi

IFS=',' read -r -a MODEL_ARR <<< "${MODELS}"
FIRST_MODEL="${MODEL_ARR[0]}"

if [[ "${CANARY_LIMIT}" -gt 0 ]]; then
  CANARY_DIR="${OUTPUT_ROOT}/canary_${FIRST_MODEL}"
  echo "=== 4. Running ${CANARY_LIMIT}-task canary on ${FIRST_MODEL} ==="
  T0=$(date +%s)
  CANARY_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/run_eval.py"
    --overlay-jsonl "${OVERLAY_JSONL}"
    --policy-provider local_vllm
    --policy-base-url "${VLLM_V1_URL}"
    --policy-model "${FIRST_MODEL}"
    --policy-temperature 0.6
    --policy-top-p 0.95
    --policy-max-tokens 2048
    --policy-keep-think-history
    --seed "${SEED}"
    --limit "${CANARY_LIMIT}"
    --max-workers "${CANARY_LIMIT}"
    --max-consecutive-truncated-no-code 3
    --episode-timeout-s 600
    --user-sim-provider "${USER_SIM_PROVIDER}"
    --secrets-dir "${SECRETS_DIR}"
    --budget-cap-usd "${BUDGET_CAP_USD}"
    --output-dir "${CANARY_DIR}"
  )
  if [[ -n "${DATA_ROOT}" ]]; then
    CANARY_CMD+=(--data-root "${DATA_ROOT}")
  fi
  "${CANARY_CMD[@]}"
  T1=$(date +%s)
  echo "=== Canary finished in $((T1 - T0))s ==="

  "${PYTHON_BIN}" - "${CANARY_DIR}/eval_report.json" "${MAX_CANARY_ERRORS}" "${MAX_CANARY_LOOP_ABORTS}" <<'PY'
import json, sys
rep = json.loads(open(sys.argv[1], encoding="utf-8").read())
m = rep["metrics"]
errs = int(m.get("errored_episodes", 0))
aborts = int(m.get("truncated_loop_aborts", 0))
print(f"Canary gate: TGC={m.get('tgc'):.3f} I-TGC={m.get('i_tgc'):.3f} errors={errs} loop_aborts={aborts}")
if errs > int(sys.argv[2]) or aborts > int(sys.argv[3]):
    raise SystemExit(f"Canary gate FAILED (errors={errs}, loop_aborts={aborts})")
PY
fi

for MODEL_NAME in "${MODEL_ARR[@]}"; do
  OUT_DIR="${OUTPUT_ROOT}/eval_v2_${MODEL_NAME}"
  echo ""
  echo "=== 5. Running full dev_ul_45 eval on ${MODEL_NAME} -> ${OUT_DIR} ==="
  T0=$(date +%s)
  EVAL_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/run_eval.py"
    --overlay-jsonl "${OVERLAY_JSONL}"
    --policy-provider local_vllm
    --policy-base-url "${VLLM_V1_URL}"
    --policy-model "${MODEL_NAME}"
    --policy-temperature 0.6
    --policy-top-p 0.95
    --policy-max-tokens 2048
    --policy-keep-think-history
    --seed "${SEED}"
    --max-workers "${MAX_WORKERS}"
    --max-consecutive-truncated-no-code 3
    --episode-timeout-s 600
    --user-sim-provider "${USER_SIM_PROVIDER}"
    --secrets-dir "${SECRETS_DIR}"
    --budget-cap-usd "${BUDGET_CAP_USD}"
    --output-dir "${OUT_DIR}"
  )
  if [[ -n "${DATA_ROOT}" ]]; then
    EVAL_CMD+=(--data-root "${DATA_ROOT}")
  fi
  "${EVAL_CMD[@]}"
  T1=$(date +%s)
  echo "=== ${MODEL_NAME} completed in $((T1 - T0))s ==="
done

echo "=== Sweep completed cleanly ==="
