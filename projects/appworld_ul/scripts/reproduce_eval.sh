#!/usr/bin/env bash
# Single-command reproducible AppWorld-UL 3-seed evaluation wrapper for Halo Competition judging.
# Writes all virtualenvs, AppWorld data, logs, and reports strictly outside the repository tree.
#
# Keyless judge mode (default — launches a fixed, public Qwen/Qwen3.8-27B-FP8 user-sim on port 8001 so
# Base and Candidate models are always judged by the exact same user simulator with zero API keys):
#   bash projects/appworld_ul/scripts/reproduce_eval.sh \
#     --model livingweights/ministral-3-14b-appworld-ul \
#     --seeds 0,1,2 --output-dir /tmp/appworld_ul_repro_champ --report_to=none
#
# Optional keyed mode (exact competition headline parity with Nebius DeepSeek-V4.1-Flash-1017):
#   NEBIUS_API_KEY=... bash projects/appworld_ul/scripts/reproduce_eval.sh \
#     --model livingweights/ministral-3-14b-appworld-ul \
#     --user-sim-provider nebius --seeds 0,1,2 --output-dir /tmp/appworld_ul_repro --report_to=none
# Hardware sizing: eval_plan.py picks GPU placement, vLLM context, worker count and episode timeout from nvidia-smi
# (see --dry-run). Overrides, all optional: WORKERS (or --max-workers), EPISODE_TIMEOUT_S, POLICY_MAX_MODEL_LEN,
# USER_SIM_MAX_NUM_SEQS, POLICY_GPU_MEM_UTIL, USER_SIM_GPU_MEM_UTIL.
# Fail loud: any timed-out or errored episode is rerun once with fewer workers and a longer timeout; if any remain,
# the run is reported SCORE INVALID and the script exits 3.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PLAN_PY="${REPRODUCE_EVAL_TOOL_PYTHON:-python3}"
RUN_EVAL_SCRIPT="${REPRODUCE_EVAL_RUN_EVAL_SCRIPT:-${REPO_ROOT}/projects/appworld_ul/scripts/run_eval.py}"

usage() {
  sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'
  cat <<'USAGE'

Options: --model <hf-repo-or-dir> (required)  --seeds 0,1,2  --splits dev_ul_45,test_ul_60  --output-dir DIR
  --vllm-url URL  --vllm-port N  --served-model NAME  --user-sim-provider P  --user-sim-base-url URL
  --user-sim-port N  --user-sim-model M  --max-workers N  --episode-timeout-s N  --budget-cap-usd X
  --secrets-dir DIR  --run-general  --gpu-spec "NAME:GiB,..."  --dry-run (print the plan and commands, launch nothing)
  --limit N (first N tasks of each split: a smoke test, never a reported score)
USAGE
}

MODEL=""
SEEDS="0,1,2"
SPLITS="dev_ul_45,test_ul_60"
OUTPUT_DIR="${TMPDIR:-/tmp}/appworld_ul_repro"
VLLM_URL="${VLLM_SERVER_URL:-}"
VLLM_PORT="${VLLM_PORT:-8000}"
SERVED_MODEL=""
USER_SIM_PROVIDER=""
USER_SIM_BASE_URL=""
USER_SIM_PORT="${USER_SIM_PORT:-8001}"
USER_SIM_MODEL="${USER_SIM_MODEL:-Qwen/Qwen3.8-27B-FP8}"
USER_SIM_MODEL_EXPLICIT="0"
MAX_WORKERS_CLI=""
BUDGET_CAP_USD="2.00"
SECRETS_DIR=""
RUN_GENERAL="0"
SKIP_POLICY_VLLM_LAUNCH="0"
DRY_RUN="0"
LIMIT=""
GPU_SPEC="${REPRODUCE_EVAL_GPU_SPEC:-}"
VLLM_START_TIMEOUT_S="${VLLM_START_TIMEOUT_S:-900}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --dry-run) DRY_RUN="1"; shift 1 ;;
    --gpu-spec) GPU_SPEC="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --model=*) MODEL="${1#*=}"; shift 1 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --seeds=*) SEEDS="${1#*=}"; shift 1 ;;
    --splits) SPLITS="$2"; shift 2 ;;
    --splits=*) SPLITS="${1#*=}"; shift 1 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --output-dir=*) OUTPUT_DIR="${1#*=}"; shift 1 ;;
    --vllm-url) VLLM_URL="$2"; SKIP_POLICY_VLLM_LAUNCH="1"; shift 2 ;;
    --vllm-port) VLLM_PORT="$2"; shift 2 ;;
    --served-model) SERVED_MODEL="$2"; shift 2 ;;
    --user-sim-provider) USER_SIM_PROVIDER="$2"; shift 2 ;;
    --user-sim-provider=*) USER_SIM_PROVIDER="${1#*=}"; shift 1 ;;
    --user-sim-base-url) USER_SIM_BASE_URL="$2"; shift 2 ;;
    --user-sim-port) USER_SIM_PORT="$2"; shift 2 ;;
    --user-sim-model) USER_SIM_MODEL="$2"; USER_SIM_MODEL_EXPLICIT="1"; shift 2 ;;
    --user-sim-model=*) USER_SIM_MODEL="${1#*=}"; USER_SIM_MODEL_EXPLICIT="1"; shift 1 ;;
    --max-workers) MAX_WORKERS_CLI="$2"; shift 2 ;;
    --episode-timeout-s) export EPISODE_TIMEOUT_S="$2"; shift 2 ;;
    --budget-cap-usd) BUDGET_CAP_USD="$2"; shift 2 ;;
    --secrets-dir) SECRETS_DIR="$2"; shift 2 ;;
    --run-general) RUN_GENERAL="1"; shift 1 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --report_to=none|--report_to)
      if [[ "$1" == "--report_to" ]]; then shift 2; else shift 1; fi
      ;;
    *)
      echo "ERROR: Unknown argument: $1 (see --help)" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "ERROR: --model <hf-repo-or-local-path> is required." >&2
  exit 2
fi
if ! command -v "${PLAN_PY}" >/dev/null 2>&1 || ! "${PLAN_PY}" -c 'import sys; sys.exit(sys.version_info < (3, 9))'; then
  echo "ERROR: the planning helpers need python3 >= 3.9 on PATH (or REPRODUCE_EVAL_TOOL_PYTHON); ${PLAN_PY} is missing or too old." >&2
  exit 1
fi
read -r EVALS_REPO EVALS_REVISION < <("${PLAN_PY}" "${REPO_ROOT}/projects/appworld_ul/hub_repos.py" evals)
read -r PINNED_MODEL_REPO PINNED_MODEL_REVISION < <("${PLAN_PY}" "${REPO_ROOT}/projects/appworld_ul/hub_repos.py" model)

SERVED_MODEL="${SERVED_MODEL:-${MODEL}}"
ENV_ROOT="${APPWORLD_REPRO_ENV_ROOT:-${TMPDIR:-/tmp}/appworld_ul_repro_env}"

export APPWORLD_VENV="${APPWORLD_VENV:-${ENV_ROOT}/venv}"
export APPWORLD_DATA_ROOT="${APPWORLD_DATA_ROOT:-${ENV_ROOT}/appworld_data}"
PYTHON_BIN="${APPWORLD_VENV}/bin/python"

# 1. Decide user-simulator mode: keyless fixed local vLLM (default) vs explicit keyed provider.
LAUNCH_USER_SIM_VLLM="0"
if [[ -z "${USER_SIM_PROVIDER}" ]]; then
  USER_SIM_PROVIDER="local_vllm"
  if [[ -z "${USER_SIM_BASE_URL}" ]]; then
    LAUNCH_USER_SIM_VLLM="1"
    USER_SIM_BASE_URL="http://127.0.0.1:${USER_SIM_PORT}/v1"
  fi
elif [[ "${USER_SIM_PROVIDER}" == "local_vllm" && -z "${USER_SIM_BASE_URL}" ]]; then
  LAUNCH_USER_SIM_VLLM="1"
  USER_SIM_BASE_URL="http://127.0.0.1:${USER_SIM_PORT}/v1"
else
  # Explicit keyed provider (e.g. nebius, baseten, openai): let providers.yaml choose its role default
  # unless the caller also passed --user-sim-model explicitly.
  if [[ "${USER_SIM_MODEL_EXPLICIT}" == "0" ]]; then
    USER_SIM_MODEL=""
  fi
fi

# 2. Size the run from the hardware: GPU placement, vLLM context, workers and episode timeout.
POLICY_WEIGHT_GIB="${POLICY_WEIGHT_GIB:-}"
if [[ -z "${POLICY_WEIGHT_GIB}" ]]; then
  if [[ "${DRY_RUN}" == "1" ]]; then
    POLICY_WEIGHT_GIB="26.2"
  else
    POLICY_WEIGHT_GIB="$("${PLAN_PY}" "${SCRIPT_DIR}/eval_preflight.py" weight-gib "${MODEL}")"
  fi
fi
PLAN_ARGS=(--policy-weight-gib "${POLICY_WEIGHT_GIB}")
[[ "${SKIP_POLICY_VLLM_LAUNCH}" == "1" ]] && PLAN_ARGS+=(--policy external)
[[ "${LAUNCH_USER_SIM_VLLM}" == "0" ]] && PLAN_ARGS+=(--user-sim external)
[[ -n "${GPU_SPEC}" ]] && PLAN_ARGS+=(--gpu-spec "${GPU_SPEC}")
[[ -n "${MAX_WORKERS_CLI}" ]] && PLAN_ARGS+=(--workers "${MAX_WORKERS_CLI}")
PLAN_SHELL="$("${PLAN_PY}" "${SCRIPT_DIR}/eval_plan.py" plan "${PLAN_ARGS[@]}")" || exit 2
eval "${PLAN_SHELL}"
echo "[reproduce_eval] Plan (policy weights ${POLICY_WEIGHT_GIB} GiB):"
"${PLAN_PY}" "${SCRIPT_DIR}/eval_plan.py" plan "${PLAN_ARGS[@]}" --format text | sed 's/^/[reproduce_eval]   /'

# 3. Server and evaluation commands built once; the dry run prints them, the real run executes them.
POLICY_VLLM_CMD=()
USER_SIM_VLLM_CMD=()
if [[ "${SKIP_POLICY_VLLM_LAUNCH}" == "0" ]]; then
  VLLM_URL="http://127.0.0.1:${VLLM_PORT}/v1"
  POLICY_VLLM_CMD=(
    vllm serve "${MODEL}"
    --host 127.0.0.1
    --port "${VLLM_PORT}"
    --max-model-len "${PLAN_POLICY_MAX_MODEL_LEN}"
    --gpu-memory-utilization "${PLAN_POLICY_GPU_MEM_UTIL}"
    --enable-prefix-caching
    --served-model-name "${SERVED_MODEL}"
  )
  if [[ "${PLAN_POLICY_TP}" -gt 1 ]]; then
    POLICY_VLLM_CMD+=(--tensor-parallel-size "${PLAN_POLICY_TP}")
  fi
  if [[ "${MODEL}" == "${PINNED_MODEL_REPO}" ]]; then
    POLICY_VLLM_CMD+=(--revision "${PINNED_MODEL_REVISION}")
  fi
  if echo "${MODEL}" | grep -qi "ministral"; then
    POLICY_VLLM_CMD+=(--config-format mistral --tokenizer-mode mistral)
  fi
fi
if [[ "${LAUNCH_USER_SIM_VLLM}" == "1" ]]; then
  USER_SIM_VLLM_CMD=(
    vllm serve "${USER_SIM_MODEL}"
    --host 127.0.0.1
    --port "${USER_SIM_PORT}"
    --max-model-len "${PLAN_USER_SIM_MAX_MODEL_LEN}"
    --gpu-memory-utilization "${PLAN_USER_SIM_GPU_MEM_UTIL}"
    --max-num-seqs "${PLAN_USER_SIM_MAX_NUM_SEQS}"
    --enable-prefix-caching
    --served-model-name "${USER_SIM_MODEL}"
  )
  if [[ "${PLAN_USER_SIM_TP}" -gt 1 ]]; then
    USER_SIM_VLLM_CMD+=(--tensor-parallel-size "${PLAN_USER_SIM_TP}")
  fi
fi

build_eval_cmd() {
  local split="$1" seed="$2" workers="$3" timeout_s="$4"
  EVAL_CMD=(
    "${PYTHON_BIN}" "${RUN_EVAL_SCRIPT}"
    --overlay-jsonl "hf://datasets/${EVALS_REPO}@${EVALS_REVISION}/v3_2_v3_3/${split}.jsonl"
    --policy-provider local_vllm
    --policy-base-url "${VLLM_URL}"
    --policy-model "${SERVED_MODEL}"
    --policy-temperature 0.6
    --policy-top-p 0.95
    --policy-max-tokens 4096
    --policy-keep-think-history
    --seed "${seed}"
    --max-workers "${workers}"
    --max-turns 30
    --max-consecutive-truncated-no-code 3
    --episode-timeout-s "${timeout_s}"
    --resume
    --no-decision-gate-turns
    --user-sim-provider "${USER_SIM_PROVIDER}"
    --budget-cap-usd "${BUDGET_CAP_USD}"
    --data-root "${APPWORLD_DATA_ROOT}"
    --output-dir "${OUTPUT_DIR}/${split}_seed${seed}"
  )
  if [[ -n "${USER_SIM_BASE_URL}" ]]; then
    EVAL_CMD+=(--user-sim-base-url "${USER_SIM_BASE_URL}")
  fi
  if [[ -n "${USER_SIM_MODEL}" ]]; then
    EVAL_CMD+=(--user-sim-model "${USER_SIM_MODEL}")
  fi
  # providers.yaml defaults the user-sim to thinking; the local Qwen judge must not, launched here or shared.
  if [[ "${USER_SIM_PROVIDER}" == "local_vllm" ]]; then
    EVAL_CMD+=(--no-user-sim-enable-thinking)
  fi
  if [[ -n "${SECRETS_DIR}" ]]; then
    EVAL_CMD+=(--secrets-dir "${SECRETS_DIR}")
  fi
  if [[ -n "${LIMIT}" ]]; then
    EVAL_CMD+=(--limit "${LIMIT}")
  fi
}

IFS=',' read -r -a SPLIT_ARR <<< "${SPLITS}"
IFS=',' read -r -a SEED_ARR <<< "${SEEDS}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[dry-run] nothing is launched, installed or downloaded."
  [[ ${#POLICY_VLLM_CMD[@]} -gt 0 ]] && printf '[dry-run] policy GPUs=%s: %s\n' "${PLAN_POLICY_CUDA_DEVICES}" "$(printf '%q ' "${POLICY_VLLM_CMD[@]}")"
  [[ ${#USER_SIM_VLLM_CMD[@]} -gt 0 ]] && printf '[dry-run] user-sim GPUs=%s: %s\n' "${PLAN_USER_SIM_CUDA_DEVICES}" "$(printf '%q ' "${USER_SIM_VLLM_CMD[@]}")"
  [[ "${PLAN_SHARED_GPU}" == "1" ]] && echo "[dry-run] policy and user-sim share one GPU: started one after the other"
  for split in "${SPLIT_ARR[@]}"; do
    for seed in "${SEED_ARR[@]}"; do
      build_eval_cmd "${split}" "${seed}" "${PLAN_WORKERS}" "${PLAN_EPISODE_TIMEOUT_S}"
      printf '[dry-run] eval %s seed %s: %s\n' "${split}" "${seed}" "$(printf '%q ' "${EVAL_CMD[@]}")"
    done
  done
  echo "[dry-run] a failed or timed-out episode is rerun once with $(( PLAN_WORKERS > 1 ? PLAN_WORKERS / 2 : 1 )) worker(s) and a $(( PLAN_EPISODE_TIMEOUT_S * 2 ))s timeout"
  exit 0
fi

if [[ "${USER_SIM_PROVIDER}" == "nebius" && -z "${NEBIUS_API_KEY:-}" && -z "${SECRETS_DIR}" ]]; then
  echo "ERROR: --user-sim-provider nebius needs NEBIUS_API_KEY in the environment (or --secrets-dir holding nebius.key)." >&2
  exit 2
fi

mkdir -p "${OUTPUT_DIR}"

# 4. Host preflight: disk, ports, model and eval data reachable (each network call is bounded).
PREFLIGHT_ARGS=(check --output-dir "${OUTPUT_DIR}" --evals-repo "${EVALS_REPO}" --evals-revision "${EVALS_REVISION}"
  --splits "${SPLITS}")
if [[ ! -x "${APPWORLD_VENV}/bin/python" ]] || [[ ! -d "${APPWORLD_DATA_ROOT}/data/tasks" ]]; then
  PREFLIGHT_ARGS+=(--env-root "${ENV_ROOT}")
fi
if [[ "${SKIP_POLICY_VLLM_LAUNCH}" == "0" ]]; then
  PREFLIGHT_ARGS+=(--port "${VLLM_PORT}" --model "${MODEL}" --cache-dir "${HF_HOME:-${HOME}/.cache/huggingface}")
fi
[[ "${LAUNCH_USER_SIM_VLLM}" == "1" ]] && PREFLIGHT_ARGS+=(--port "${USER_SIM_PORT}")
[[ "${REPRODUCE_EVAL_SKIP_PREFLIGHT_NETWORK:-0}" == "1" ]] && PREFLIGHT_ARGS+=(--no-network)
"${PLAN_PY}" "${SCRIPT_DIR}/eval_preflight.py" "${PREFLIGHT_ARGS[@]}" || exit 2

# 5. Bootstrap isolated AppWorld venv & data OUTSIDE the repository tree if missing (bounded, one retry).
if [[ ! -x "${APPWORLD_VENV}/bin/python" ]] || [[ ! -d "${APPWORLD_DATA_ROOT}/data/tasks" ]]; then
  echo "[reproduce_eval] Bootstrapping isolated AppWorld venv & data under ${ENV_ROOT}..."
  bootstrap_ok="0"
  for attempt in 1 2; do
    if timeout "${BOOTSTRAP_TIMEOUT_S:-1200}" bash "${REPO_ROOT}/projects/appworld_ul/setup_appworld.sh"; then
      bootstrap_ok="1"
      break
    fi
    echo "[reproduce_eval] bootstrap attempt ${attempt} failed or timed out" >&2
  done
  if [[ "${bootstrap_ok}" != "1" ]]; then
    echo "ERROR: AppWorld bootstrap failed twice; check network access to GitHub and PyPI." >&2
    exit 1
  fi
fi

# 6. Launch local vLLM server(s) with clean trap teardown of BOTH PIDs on exit.
POLICY_VLLM_PID=""
USER_SIM_VLLM_PID=""
terminate_pid() {
  local pid="$1"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    kill -TERM "${pid}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "${pid}" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "${pid}" 2>/dev/null || true
  fi
}
cleanup() {
  local rc=$?
  terminate_pid "${USER_SIM_VLLM_PID}"
  terminate_pid "${POLICY_VLLM_PID}"
  exit "${rc}"
}
trap cleanup EXIT

wait_for_vllm() {
  local base_url="$1" wanted_model="$2" pid="$3" label="$4" log_file="$5"
  "${PYTHON_BIN}" - "${base_url}" "${wanted_model}" "${pid}" "${label}" "${log_file}" "${VLLM_START_TIMEOUT_S}" <<'PY'
import json
import os
import sys
import time
import urllib.request

base_url, wanted, pid, label, log_file, timeout_s = sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], float(sys.argv[6])


def fail(message):
    try:
        tail = "".join(open(log_file, encoding="utf-8", errors="replace").readlines()[-25:])
    except OSError:
        tail = "(no log)"
    raise SystemExit(f"ERROR: {message}\n--- last lines of {log_file} ---\n{tail}")


deadline = time.time() + timeout_s
while time.time() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        fail(f"{label} vLLM process {pid} exited before becoming ready (out of GPU memory? wrong model?)")
    try:
        req = urllib.request.Request(f"{base_url}/models", headers={"Authorization": "Bearer EMPTY"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            ids = [x["id"] for x in json.loads(resp.read()).get("data", [])]
        if wanted in ids:
            print(f"[reproduce_eval] {label} vLLM ready; models={ids}")
            sys.exit(0)
    except Exception:
        pass
    time.sleep(5)
fail(f"timed out after {timeout_s:.0f}s waiting for {label} vLLM server ({wanted})")
PY
}

if [[ "${SKIP_POLICY_VLLM_LAUNCH}" == "0" || "${LAUNCH_USER_SIM_VLLM}" == "1" ]]; then
  if ! command -v vllm >/dev/null 2>&1; then
    echo "ERROR: vllm is not on PATH. Start vLLM server(s) (e.g. halo:vllm-0.32.0-1.3.0) and pass --vllm-url (and --user-sim-base-url or --user-sim-provider)." >&2
    exit 1
  fi
fi

launch_policy() {
  echo "[reproduce_eval] Starting Policy vLLM on GPU(s) ${PLAN_POLICY_CUDA_DEVICES}: ${POLICY_VLLM_CMD[*]}"
  CUDA_VISIBLE_DEVICES="${PLAN_POLICY_CUDA_DEVICES}" VLLM_SERVER_DEV_MODE=0 "${POLICY_VLLM_CMD[@]}" > "${OUTPUT_DIR}/vllm_policy.log" 2>&1 &
  POLICY_VLLM_PID=$!
}
launch_user_sim() {
  echo "[reproduce_eval] Starting fixed keyless User-Sim vLLM on GPU(s) ${PLAN_USER_SIM_CUDA_DEVICES}: ${USER_SIM_VLLM_CMD[*]}"
  echo "[reproduce_eval] NOTE: Keyless judge mode uses fixed local ${USER_SIM_MODEL} user simulator; pass --user-sim-provider nebius for exact headline parity." >&2
  CUDA_VISIBLE_DEVICES="${PLAN_USER_SIM_CUDA_DEVICES}" VLLM_SERVER_DEV_MODE=0 "${USER_SIM_VLLM_CMD[@]}" > "${OUTPUT_DIR}/vllm_usersim.log" 2>&1 &
  USER_SIM_VLLM_PID=$!
}

if [[ "${PLAN_SHARED_GPU}" == "1" ]]; then
  # Two servers sizing themselves against one GPU's free memory must not profile at the same time.
  launch_policy
  wait_for_vllm "${VLLM_URL}" "${SERVED_MODEL}" "${POLICY_VLLM_PID}" "policy" "${OUTPUT_DIR}/vllm_policy.log"
  launch_user_sim
  wait_for_vllm "${USER_SIM_BASE_URL}" "${USER_SIM_MODEL}" "${USER_SIM_VLLM_PID}" "user_sim" "${OUTPUT_DIR}/vllm_usersim.log"
else
  [[ ${#POLICY_VLLM_CMD[@]} -gt 0 ]] && launch_policy
  [[ ${#USER_SIM_VLLM_CMD[@]} -gt 0 ]] && launch_user_sim
  [[ -n "${POLICY_VLLM_PID}" ]] && wait_for_vllm "${VLLM_URL}" "${SERVED_MODEL}" "${POLICY_VLLM_PID}" "policy" "${OUTPUT_DIR}/vllm_policy.log"
  [[ -n "${USER_SIM_VLLM_PID}" ]] && wait_for_vllm "${USER_SIM_BASE_URL}" "${USER_SIM_MODEL}" "${USER_SIM_VLLM_PID}" "user_sim" "${OUTPUT_DIR}/vllm_usersim.log"
fi

# 7. Run each seed/split; repair infra failures (timeouts, errors) once, then fail loud.
HEALTH_PY="${SCRIPT_DIR}/eval_health.py"
run_eval_once() {
  local split="$1" seed="$2" workers="$3" timeout_s="$4" rc=0
  build_eval_cmd "${split}" "${seed}" "${workers}" "${timeout_s}"
  echo "[reproduce_eval] Running split=${split} seed=${seed} workers=${workers} timeout=${timeout_s}s -> ${OUTPUT_DIR}/${split}_seed${seed}"
  PYTHONPATH="${REPO_ROOT}" "${EVAL_CMD[@]}" || rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    echo "[reproduce_eval] run_eval exited with status ${rc}" >&2
  fi
}

for split in "${SPLIT_ARR[@]}"; do
  for seed in "${SEED_ARR[@]}"; do
    run_dir="${OUTPUT_DIR}/${split}_seed${seed}"
    mkdir -p "${run_dir}"
    "${PLAN_PY}" "${HEALTH_PY}" prune "${run_dir}"  # failures of an earlier invocation are rerun, not resumed
    run_eval_once "${split}" "${seed}" "${PLAN_WORKERS}" "${PLAN_EPISODE_TIMEOUT_S}"
    if ! "${PLAN_PY}" "${HEALTH_PY}" check "${run_dir}"; then
      retry_workers=$(( PLAN_WORKERS > 1 ? PLAN_WORKERS / 2 : 1 ))
      retry_timeout=$(( PLAN_EPISODE_TIMEOUT_S * 2 ))
      echo "[reproduce_eval] infrastructure failures in ${run_dir}; rerunning only those episodes (workers=${retry_workers}, timeout=${retry_timeout}s)" >&2
      "${PLAN_PY}" "${HEALTH_PY}" prune "${run_dir}"
      run_eval_once "${split}" "${seed}" "${retry_workers}" "${retry_timeout}"
    fi
  done
done

# 8. Optional General Capabilities + UltraChat perplexity check (seed 42).
if [[ "${RUN_GENERAL}" == "1" ]]; then
  echo "[reproduce_eval] Running General Capabilities canary & UltraChat chat loss (seed 42)..."
  PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/general_canary.py" run \
    --provider local_vllm --base-url "${VLLM_URL}" --model "${SERVED_MODEL}" \
    --seed 42 --workers "${PLAN_WORKERS}" --output-dir "${OUTPUT_DIR}/general"
  PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/chat_loss_eval.py" \
    --base-url "${VLLM_URL}" --models "${SERVED_MODEL}" \
    --seed 42 --output "${OUTPUT_DIR}/chat_loss.json"
fi

# 9. Aggregate the 3-seed summary; exits 3 and prints SCORE INVALID when any infra failure remains.
summary_rc=0
"${PLAN_PY}" "${HEALTH_PY}" summarize "${OUTPUT_DIR}" "${SPLITS}" "${SEEDS}" || summary_rc=$?
exit "${summary_rc}"
