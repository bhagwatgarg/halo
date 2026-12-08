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
# --seed N (default 42) writes <out_root>/eval_v2_<model>; --seeds a,b,c repeats the dev eval once per seed into
# <out_root>/seed_<n>/eval_v2_<model>, the layout summarize_pass4.py reads.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

LORA_MODULES=""
MODELS=""
OVERLAY_JSONL=""
OUTPUT_ROOT="/tmp/appworld_ul_modal_sweep"
DATA_ROOT="${APPWORLD_ROOT:-}"
SECRETS_DIR="${SECRETS_DIR:-${HOME}/.config/secrets/halo}"
PROFILE="${APPWORLD_MODEL_PROFILE:-}"
APP_NAME="${APPWORLD_MODAL_APP_NAME:-halo-appworld-ul-ministral3-14b}"
CHAT_LOSS_TOKENIZER=""
CHAT_LOSS_TEMPLATE=""
SEED="42"
SEEDS=""
MAX_WORKERS=""
# REPL turns per dev episode; the answer-format dev scores were measured at 30.
MAX_TURNS="30"
POLICY_MAX_TOKENS="2048"
CANARY_LIMIT="5"
BUDGET_CAP_USD="0.25"
USER_SIM_PROVIDER="nebius"
MAX_CANARY_ERRORS="1"
MAX_CANARY_LOOP_ABORTS="2"
MODE="dev"
# dev: keep the episodes each eval dir already holds without an error and run only the rest (run_eval.py --resume).
RESUME=""
TASKS_JSONL=""
# grpo_sort: attempts per task, one seed each; seeds whose episodes already sit under --output-root are not resampled.
ATTEMPTS="4"
# The served base on the halo-runs volume; a GRPO adapter trained on a merged checkpoint is served on that checkpoint.
BASE_MODEL=""
# Optional pre-sweep >20k-token log-prob fidelity gate (verify_composed_adapter_fidelity.py).
FIDELITY_REF_JSON=""
FIDELITY_MODEL=""
FIDELITY_COMPARE_MODEL=""
FIDELITY_ONLY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --lora-modules) LORA_MODULES="$2"; shift 2 ;;
    --models) MODELS="$2"; shift 2 ;;
    --overlay-jsonl) OVERLAY_JSONL="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --secrets-dir) SECRETS_DIR="$2"; shift 2 ;;
    --modal-toml) MODAL_TOML="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --seeds) SEEDS="${2//,/ }"; shift 2 ;;
    --max-workers) MAX_WORKERS="$2"; shift 2 ;;
    --max-turns) MAX_TURNS="$2"; shift 2 ;;
    --policy-max-tokens) POLICY_MAX_TOKENS="$2"; shift 2 ;;
    --canary-limit) CANARY_LIMIT="$2"; shift 2 ;;
    --budget-cap-usd) BUDGET_CAP_USD="$2"; shift 2 ;;
    --user-sim-provider) USER_SIM_PROVIDER="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --tasks-jsonl) TASKS_JSONL="$2"; shift 2 ;;
    --attempts) ATTEMPTS="$2"; shift 2 ;;
    --base-model) BASE_MODEL="$2"; shift 2 ;;
    --fidelity-ref-json) FIDELITY_REF_JSON="$2"; shift 2 ;;
    --fidelity-model) FIDELITY_MODEL="$2"; shift 2 ;;
    --fidelity-compare-model) FIDELITY_COMPARE_MODEL="$2"; shift 2 ;;
    --fidelity-only) FIDELITY_ONLY=1; shift ;;
    --resume) RESUME="--resume"; shift ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${MODELS}" ]] || [[ -z "${LORA_MODULES}" && "${MODELS}" != "base" ]] \
  || [[ "${MODE}" == "dev" && -z "${OVERLAY_JSONL}" ]] \
  || [[ "${MODE}" == "grpo_sort" && -z "${TASKS_JSONL}" ]]; then
  echo "ERROR: --models is required (--lora-modules unless --models base), --overlay-jsonl for --mode dev, --tasks-jsonl for grpo_sort" >&2
  exit 2
fi
if [[ "${MODE}" != "dev" && "${MODE}" != "general" && "${MODE}" != "grpo_sort" ]]; then
  echo "ERROR: --mode is dev (AppWorld-UL eval), general (general-abilities check) or grpo_sort (sort_grpo_tasks.py)" >&2
  exit 2
fi

source "${SCRIPT_DIR}/modal_env.sh"

if [[ -z "${MAX_WORKERS}" ]]; then
  WORKER_RSS_MB=$([[ "${MODE}" == "grpo_sort" ]] && echo 250 || echo 700)
  MAX_WORKERS="$("${PYTHON_BIN}" -c "import sys; sys.path.insert(0, '${REPO_ROOT}'); from projects.appworld_ul.scripts._cli_common import safe_max_workers; print(safe_max_workers(worker_rss_mb=${WORKER_RSS_MB}))")"
fi

export APPWORLD_VLLM_SERVED_NAME="base"
export APPWORLD_VLLM_LORA_MODULES="${LORA_MODULES}"
if [[ -n "${PROFILE}" ]]; then
  eval "$("${PYTHON_BIN}" "${SCRIPT_DIR}/model_profiles.py" --profile "${PROFILE}" --mode "${MODE}")"
  export APPWORLD_MODEL_PROFILE="${PROFILE}"
  if [[ -z "${APPWORLD_MODAL_APP_NAME:-}" ]]; then
    APP_NAME="${PROFILE_MODAL_APP_NAME}"
    export APPWORLD_MODAL_APP_NAME="${APP_NAME}"
  fi
  export APPWORLD_VLLM_GPU="${APPWORLD_VLLM_GPU:-${PROFILE_VLLM_GPU}}"
  export APPWORLD_VLLM_CONFIG_FORMAT="${APPWORLD_VLLM_CONFIG_FORMAT:-${PROFILE_VLLM_CONFIG_FORMAT}}"
  export APPWORLD_VLLM_TOKENIZER_MODE="${APPWORLD_VLLM_TOKENIZER_MODE:-${PROFILE_VLLM_TOKENIZER_MODE}}"
  export APPWORLD_VLLM_MAX_MODEL_LEN="${APPWORLD_VLLM_MAX_MODEL_LEN:-${PROFILE_VLLM_MAX_MODEL_LEN}}"
  if [[ -n "${PROFILE_VLLM_CHAT_TEMPLATE}" ]]; then
    export APPWORLD_VLLM_CHAT_TEMPLATE="${APPWORLD_VLLM_CHAT_TEMPLATE:-${PROFILE_VLLM_CHAT_TEMPLATE}}"
  fi
  if [[ -n "${PROFILE_VLLM_EXTRA_ARGS}" ]]; then
    export APPWORLD_VLLM_EXTRA_ARGS="${APPWORLD_VLLM_EXTRA_ARGS:-${PROFILE_VLLM_EXTRA_ARGS}}"
  fi
  export APPWORLD_VLLM_MODEL="${BASE_MODEL:-${APPWORLD_VLLM_MODEL:-${PROFILE_CACHED_MODEL_DIR}}}"
  export APPWORLD_VLLM_MODEL_ID="${PROFILE_MODEL_ID}"
  CHAT_LOSS_TOKENIZER="${PROFILE_MODEL_ID}"
  CHAT_LOSS_TEMPLATE="${PROFILE_CHAT_TEMPLATE_LOCAL}"
  if [[ "${MODE}" == "general" ]]; then
    if [[ -n "${PROFILE_VLLM_TOOL_CALL_PARSER}" ]]; then
      export APPWORLD_VLLM_TOOL_CALL_PARSER="${APPWORLD_VLLM_TOOL_CALL_PARSER:-${PROFILE_VLLM_TOOL_CALL_PARSER}}"
    else
      unset APPWORLD_VLLM_TOOL_CALL_PARSER
    fi
    if [[ -n "${PROFILE_VLLM_REASONING_PARSER}" ]]; then
      export APPWORLD_VLLM_REASONING_PARSER="${APPWORLD_VLLM_REASONING_PARSER:-${PROFILE_VLLM_REASONING_PARSER}}"
    else
      unset APPWORLD_VLLM_REASONING_PARSER
    fi
  else
    unset APPWORLD_VLLM_TOOL_CALL_PARSER
    if [[ -n "${PROFILE_VLLM_REASONING_PARSER}" ]]; then
      export APPWORLD_VLLM_REASONING_PARSER="${APPWORLD_VLLM_REASONING_PARSER:-${PROFILE_VLLM_REASONING_PARSER}}"
    else
      unset APPWORLD_VLLM_REASONING_PARSER
    fi
  fi
else
  if [[ -n "${BASE_MODEL}" ]]; then export APPWORLD_VLLM_MODEL="${BASE_MODEL}"; fi
  # BFCL reads message.tool_calls, which the server fills only with a tool parser; mistral is Ministral 3's
  # [TOOL_CALLS] format. The dev and grpo_sort agents write code, not tool calls, so their server runs without one.
  if [[ "${MODE}" == "general" ]]; then
    export APPWORLD_VLLM_TOOL_CALL_PARSER="${APPWORLD_VLLM_TOOL_CALL_PARSER:-mistral}"
    if [[ -n "${APPWORLD_VLLM_REASONING_PARSER:-}" ]]; then
      export APPWORLD_VLLM_REASONING_PARSER
    else
      unset APPWORLD_VLLM_REASONING_PARSER
    fi
  else
    unset APPWORLD_VLLM_TOOL_CALL_PARSER APPWORLD_VLLM_REASONING_PARSER
  fi
fi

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

echo "=== 1. Deploying serve_vllm_eval (strictly max_containers=1, concurrent=100, 128k, Multi-LoRA) ==="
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

# Capture active app ID for this APP_NAME so teardown and container checks ignore parallel apps.
APP_LIST_JSON="$("${MODAL_CMD[@]}" app list --json 2>/dev/null || echo '[]')"
DEPLOYED_APP_ID="$("${PYTHON_BIN}" -c "import json, sys; sys.path.insert(0, '${REPO_ROOT}'); from projects.appworld_ul.scripts.modal_train_and_eval import find_deployed_app_id; print(find_deployed_app_id(json.loads(sys.argv[2] or '[]'), sys.argv[1]))" "${APP_NAME}" "${APP_LIST_JSON}")"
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

echo "=== 3. Checking modal container list for ${APP_NAME} (must be <= 1 container) ==="
CONT_JSON="$("${MODAL_CMD[@]}" container list --json)"
echo "${CONT_JSON}"
CONT_COUNT="$("${PYTHON_BIN}" -c "import json, sys; sys.path.insert(0, '${REPO_ROOT}'); from projects.appworld_ul.scripts.modal_train_and_eval import count_app_containers; print(count_app_containers(json.loads(sys.argv[3] or '[]'), sys.argv[1], app_id=sys.argv[2]))" "${APP_NAME}" "${DEPLOYED_APP_ID}" "${CONT_JSON}")"
echo "Active container count (${APP_NAME}): ${CONT_COUNT}"
if [[ "${CONT_COUNT}" -gt 1 ]]; then
  echo "ERROR: Expected <= 1 active container for ${APP_NAME}, found ${CONT_COUNT}!" >&2
  exit 1
fi

IFS=',' read -r -a MODEL_ARR <<< "${MODELS}"
FIRST_MODEL="${MODEL_ARR[0]}"

if [[ -n "${FIDELITY_REF_JSON}" ]]; then
  FID_MODEL="${FIDELITY_MODEL:-${FIRST_MODEL}}"
  echo "=== 3b. Running >20k-token log-prob fidelity gate on ${FID_MODEL} ==="
  FID_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/verify_composed_adapter_fidelity.py"
    --ref-json "${FIDELITY_REF_JSON}"
    --base-url "${VLLM_V1_URL}"
    --model "${FID_MODEL}"
    --output "${OUTPUT_ROOT}/fidelity_report.json"
  )
  if [[ -n "${FIDELITY_COMPARE_MODEL}" ]]; then
    FID_CMD+=(--compare-model "${FIDELITY_COMPARE_MODEL}")
  fi
  "${FID_CMD[@]}"
  if [[ -n "${FIDELITY_ONLY}" ]]; then
    echo "=== Fidelity gate passed (--fidelity-only); stopping cleanly ==="
    exit 0
  fi
fi

if [[ "${MODE}" == "dev" && "${CANARY_LIMIT}" -gt 0 ]]; then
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
    --policy-max-tokens "${POLICY_MAX_TOKENS}"
    --policy-keep-think-history
    --seed "${SEED}"
    --limit "${CANARY_LIMIT}"
    --max-workers "$(( CANARY_LIMIT < MAX_WORKERS ? CANARY_LIMIT : MAX_WORKERS ))"
    --max-turns "${MAX_TURNS}"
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

if [[ "${MODE}" == "grpo_sort" ]]; then
  echo ""
  echo "=== 5. Sorting ${TASKS_JSONL} by ${FIRST_MODEL}'s solves -> ${OUTPUT_ROOT} ==="
  SORT_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/sort_grpo_tasks.py"
    --tasks "${TASKS_JSONL}" --output "${OUTPUT_ROOT}/kept_tasks.jsonl" --eval-root "${OUTPUT_ROOT}"
    --policy-base-url "${VLLM_V1_URL}" --policy-model "${FIRST_MODEL}" --user-sim-provider "${USER_SIM_PROVIDER}"
    --max-workers "${MAX_WORKERS}" --budget-cap-usd "${BUDGET_CAP_USD}" --secrets-dir "${SECRETS_DIR}"
    --attempts "${ATTEMPTS}"
  )
  if [[ -n "${DATA_ROOT}" ]]; then SORT_CMD+=(--data-root "${DATA_ROOT}"); fi
  "${SORT_CMD[@]}"
  echo "=== Sweep completed cleanly ==="
  exit 0
fi

if [[ "${MODE}" == "general" ]]; then
  for MODEL_NAME in "${MODEL_ARR[@]}"; do
    OUT_DIR="${OUTPUT_ROOT}/general_${MODEL_NAME}"
    echo ""
    echo "=== 5. General-abilities check on ${MODEL_NAME} -> ${OUT_DIR} ==="
    T0=$(date +%s)
    "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/general_canary.py" run \
      --provider local_vllm --base-url "${VLLM_V1_URL}" --model "${MODEL_NAME}" \
      --seed "${SEED}" --workers 16 --output-dir "${OUT_DIR}"
    T1=$(date +%s)
    echo "=== ${MODEL_NAME} completed in $((T1 - T0))s ==="
  done
  echo ""
  echo "=== 6. Held-out UltraChat assistant-token loss on ${MODELS} ==="
  CHAT_LOSS_CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/chat_loss_eval.py"
    --base-url "${VLLM_V1_URL}" --models "${MODELS}" --seed "${SEED}" --output "${OUTPUT_ROOT}/chat_loss.json"
  )
  if [[ -n "${CHAT_LOSS_TOKENIZER}" ]]; then CHAT_LOSS_CMD+=(--tokenizer "${CHAT_LOSS_TOKENIZER}"); fi
  if [[ -n "${CHAT_LOSS_TEMPLATE}" ]]; then CHAT_LOSS_CMD+=(--chat-template "${CHAT_LOSS_TEMPLATE}"); fi
  "${CHAT_LOSS_CMD[@]}"
  echo "=== Sweep completed cleanly ==="
  exit 0
fi

for RUN_SEED in ${SEEDS:-${SEED}}; do
  for MODEL_NAME in "${MODEL_ARR[@]}"; do
    OUT_DIR="${OUTPUT_ROOT}${SEEDS:+/seed_${RUN_SEED}}/eval_v2_${MODEL_NAME}"
    echo ""
    echo "=== 5. Running full dev_ul_45 eval seed=${RUN_SEED} model=${MODEL_NAME} -> ${OUT_DIR} ==="
    T0=$(date +%s)
    EVAL_CMD=(
      "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/run_eval.py"
      --overlay-jsonl "${OVERLAY_JSONL}"
      --policy-provider local_vllm
      --policy-base-url "${VLLM_V1_URL}"
      --policy-model "${MODEL_NAME}"
      --policy-temperature 0.6
      --policy-top-p 0.95
      --policy-max-tokens "${POLICY_MAX_TOKENS}"
      --policy-keep-think-history
      --seed "${RUN_SEED}"
      --max-workers "${MAX_WORKERS}"
      --max-turns "${MAX_TURNS}"
      --max-consecutive-truncated-no-code 3
      --episode-timeout-s 600
      --user-sim-provider "${USER_SIM_PROVIDER}"
      --secrets-dir "${SECRETS_DIR}"
      --budget-cap-usd "${BUDGET_CAP_USD}"
      --output-dir "${OUT_DIR}"
    )
    if [[ -n "${DATA_ROOT}" ]]; then EVAL_CMD+=(--data-root "${DATA_ROOT}"); fi
    if [[ -n "${RESUME}" ]]; then EVAL_CMD+=("${RESUME}"); fi
    "${EVAL_CMD[@]}"
    T1=$(date +%s)
    echo "=== ${MODEL_NAME} seed=${RUN_SEED} completed in $((T1 - T0))s ==="
  done
done

echo "=== Sweep completed cleanly ==="
