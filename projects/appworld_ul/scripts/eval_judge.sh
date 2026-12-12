#!/usr/bin/env bash
# Single-command judge-facing AppWorld-UL evaluation script (non-interactive, no premature abort).
# Usage:
#   bash projects/appworld_ul/scripts/eval_judge.sh \
#     --model <served_model_name> \
#     --vllm-url http://127.0.0.1:8000/v1 \
#     --overlay-jsonl /path/to/eval.jsonl \
#     --output-dir /tmp/appworld_ul_judge_eval \
#     --seed 42
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

MODEL=""
SEED="42"
VLLM_URL="${VLLM_SERVER_URL:-}"
OVERLAY_JSONL=""
MANIFEST="dev_ul_45"
OUTPUT_DIR="/tmp/appworld_ul_judge_eval"
USER_SIM_PROVIDER="nebius"
USER_SIM_BASE_URL=""
USER_SIM_MODEL=""
MAX_WORKERS=""
DATA_ROOT=""
SECRETS_DIR=""
KEEP_THINK_HISTORY="1"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --vllm-url) VLLM_URL="$2"; shift 2 ;;
    --overlay-jsonl) OVERLAY_JSONL="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --user-sim-provider) USER_SIM_PROVIDER="$2"; shift 2 ;;
    --user-sim-base-url) USER_SIM_BASE_URL="$2"; shift 2 ;;
    --user-sim-model) USER_SIM_MODEL="$2"; shift 2 ;;
    --max-workers) MAX_WORKERS="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --secrets-dir) SECRETS_DIR="$2"; shift 2 ;;
    --no-keep-think-history) KEEP_THINK_HISTORY="0"; shift 1 ;;
    *) EXTRA_ARGS+=("$1"); shift 1 ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "ERROR: --model is required" >&2
  exit 2
fi
if [[ -z "${VLLM_URL}" ]]; then
  echo "ERROR: --vllm-url or VLLM_SERVER_URL is required" >&2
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

if [[ -z "${MAX_WORKERS}" ]]; then
  MAX_WORKERS="$("${PYTHON_BIN}" -c "import sys; sys.path.insert(0, '${REPO_ROOT}'); from projects.appworld_ul.scripts._cli_common import safe_max_workers; print(safe_max_workers())")"
fi

CMD=(
  "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/run_eval.py"
  --policy-provider local_vllm
  --policy-base-url "${VLLM_URL}"
  --policy-model "${MODEL}"
  --policy-temperature 0.6
  --policy-top-p 0.95
  --policy-max-tokens 4096
  --seed "${SEED}"
  --episode-timeout-s 0
  --max-consecutive-truncated-no-code 3
  --max-workers "${MAX_WORKERS}"
  --user-sim-provider "${USER_SIM_PROVIDER}"
  --output-dir "${OUTPUT_DIR}"
)

if [[ -n "${OVERLAY_JSONL}" ]]; then
  CMD+=(--overlay-jsonl "${OVERLAY_JSONL}")
else
  CMD+=(--manifest "${MANIFEST}")
fi
if [[ "${KEEP_THINK_HISTORY}" == "1" ]]; then
  CMD+=(--policy-keep-think-history)
fi
if [[ -n "${USER_SIM_BASE_URL}" ]]; then
  CMD+=(--user-sim-base-url "${USER_SIM_BASE_URL}")
fi
if [[ -n "${USER_SIM_MODEL}" ]]; then
  CMD+=(--user-sim-model "${USER_SIM_MODEL}")
fi
if [[ -n "${DATA_ROOT}" ]]; then
  CMD+=(--data-root "${DATA_ROOT}")
fi
if [[ -n "${SECRETS_DIR}" ]]; then
  CMD+=(--secrets-dir "${SECRETS_DIR}")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

exec "${CMD[@]}"
