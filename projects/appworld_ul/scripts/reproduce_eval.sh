#!/usr/bin/env bash
# Single-command reproducible AppWorld-UL 3-seed evaluation wrapper for Halo Competition judging.
# Writes all virtualenvs, AppWorld data, logs, and reports strictly outside the repository tree.
#
# Example (base model):
#   bash projects/appworld_ul/scripts/reproduce_eval.sh \
#     --model mistralai/Ministral-3-14B-Instruct-2512-BF16 \
#     --seeds 0,1,2 --output-dir /tmp/appworld_ul_repro_base --report_to=none
#
# Example (post-trained checkpoint):
#   bash projects/appworld_ul/scripts/reproduce_eval.sh \
#     --model livingweights/ministral-3-14b-appworld-ul \
#     --seeds 0,1,2 --output-dir /tmp/appworld_ul_repro_champ --report_to=none
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

MODEL=""
SEEDS="0,1,2"
SPLITS="dev_ul_45,test_ul_60"
EVALS_REPO="${APPWORLD_EVALS_REPO:-livingweights/appworld-ul-evals}"
OUTPUT_DIR="${TMPDIR:-/tmp}/appworld_ul_repro"
VLLM_URL="${VLLM_SERVER_URL:-}"
VLLM_PORT="${VLLM_PORT:-8000}"
SERVED_MODEL=""
USER_SIM_PROVIDER=""
USER_SIM_BASE_URL=""
USER_SIM_MODEL=""
MAX_WORKERS="${APPWORLD_MAX_WORKERS:-16}"
BUDGET_CAP_USD="2.00"
SECRETS_DIR=""
RUN_GENERAL="0"
SKIP_VLLM_LAUNCH="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --model=*) MODEL="${1#*=}"; shift 1 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --seeds=*) SEEDS="${1#*=}"; shift 1 ;;
    --splits) SPLITS="$2"; shift 2 ;;
    --splits=*) SPLITS="${1#*=}"; shift 1 ;;
    --evals-repo) EVALS_REPO="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --output-dir=*) OUTPUT_DIR="${1#*=}"; shift 1 ;;
    --vllm-url) VLLM_URL="$2"; SKIP_VLLM_LAUNCH="1"; shift 2 ;;
    --vllm-port) VLLM_PORT="$2"; shift 2 ;;
    --served-model) SERVED_MODEL="$2"; shift 2 ;;
    --user-sim-provider) USER_SIM_PROVIDER="$2"; shift 2 ;;
    --user-sim-base-url) USER_SIM_BASE_URL="$2"; shift 2 ;;
    --user-sim-model) USER_SIM_MODEL="$2"; shift 2 ;;
    --max-workers) MAX_WORKERS="$2"; shift 2 ;;
    --budget-cap-usd) BUDGET_CAP_USD="$2"; shift 2 ;;
    --secrets-dir) SECRETS_DIR="$2"; shift 2 ;;
    --run-general) RUN_GENERAL="1"; shift 1 ;;
    --report_to=none|--report_to)
      if [[ "$1" == "--report_to" ]]; then shift 2; else shift 1; fi
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${MODEL}" ]]; then
  echo "ERROR: --model <hf-repo-or-local-path> is required." >&2
  exit 2
fi

SERVED_MODEL="${SERVED_MODEL:-${MODEL}}"
mkdir -p "${OUTPUT_DIR}"

# 1. Bootstrap isolated AppWorld venv & data OUTSIDE the repository tree if missing.
ENV_ROOT="${APPWORLD_REPRO_ENV_ROOT:-${TMPDIR:-/tmp}/appworld_ul_repro_env}"
export APPWORLD_VENV="${APPWORLD_VENV:-${ENV_ROOT}/venv}"
export APPWORLD_DATA_ROOT="${APPWORLD_DATA_ROOT:-${ENV_ROOT}/appworld_data}"

if [[ ! -x "${APPWORLD_VENV}/bin/python" ]] || [[ ! -d "${APPWORLD_DATA_ROOT}/data/tasks" ]]; then
  echo "[reproduce_eval] Bootstrapping isolated AppWorld venv & data under ${ENV_ROOT}..."
  bash "${REPO_ROOT}/projects/appworld_ul/setup_appworld.sh"
fi
PYTHON_BIN="${APPWORLD_VENV}/bin/python"

# 2. Launch local vLLM server if --vllm-url was not supplied.
VLLM_PID=""
cleanup() {
  local rc=$?
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill -TERM "${VLLM_PID}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "${VLLM_PID}" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "${VLLM_PID}" 2>/dev/null || true
  fi
  exit "${rc}"
}
trap cleanup EXIT

if [[ "${SKIP_VLLM_LAUNCH}" == "0" ]]; then
  if ! command -v vllm >/dev/null 2>&1; then
    echo "ERROR: vllm is not on PATH. Start a vLLM server (e.g. halo:vllm-0.32.0-1.3.0) and pass --vllm-url http://127.0.0.1:8000/v1." >&2
    exit 1
  fi
  VLLM_URL="http://127.0.0.1:${VLLM_PORT}/v1"
  VLLM_CMD=(
    vllm serve "${MODEL}"
    --host 127.0.0.1
    --port "${VLLM_PORT}"
    --max-model-len 131072
    --gpu-memory-utilization 0.90
    --enable-prefix-caching
    --served-model-name "${SERVED_MODEL}"
  )
  if echo "${MODEL}" | grep -qi "ministral"; then
    VLLM_CMD+=(--config-format mistral --tokenizer-mode mistral)
  fi
  echo "[reproduce_eval] Starting vLLM: ${VLLM_CMD[*]}"
  VLLM_SERVER_DEV_MODE=0 "${VLLM_CMD[@]}" > "${OUTPUT_DIR}/vllm.log" 2>&1 &
  VLLM_PID=$!

  "${PYTHON_BIN}" - "${VLLM_URL}" "${SERVED_MODEL}" "${VLLM_PID}" <<'PY'
import json
import os
import sys
import time
import urllib.request

base_url, wanted, pid = sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3])
deadline = time.time() + 600
while time.time() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        raise SystemExit(f"ERROR: vLLM process {pid} exited before becoming ready")
    try:
        req = urllib.request.Request(f"{base_url}/models", headers={"Authorization": "Bearer EMPTY"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            ids = [x["id"] for x in json.loads(resp.read()).get("data", [])]
        if wanted in ids:
            print(f"[reproduce_eval] vLLM ready; models={ids}")
            sys.exit(0)
    except Exception:
        pass
    time.sleep(5)
raise SystemExit("ERROR: Timed out waiting for vLLM server")
PY
fi

# 3. Resolve user-simulator backend (uses Nebius if keyed for exact headline parity, else keyless local_vllm).
if [[ -z "${USER_SIM_PROVIDER}" ]]; then
  if [[ -n "${NEBIUS_API_KEY:-}" ]]; then
    USER_SIM_PROVIDER="nebius"
  elif [[ -n "${BASETEN_API_KEY:-}" ]]; then
    USER_SIM_PROVIDER="baseten"
    USER_SIM_MODEL="${USER_SIM_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast}"
  elif [[ -n "${OPENAI_API_KEY:-}" ]]; then
    USER_SIM_PROVIDER="openai"
  else
    USER_SIM_PROVIDER="local_vllm"
    USER_SIM_BASE_URL="${USER_SIM_BASE_URL:-${VLLM_URL}}"
    USER_SIM_MODEL="${USER_SIM_MODEL:-${SERVED_MODEL}}"
    echo "[reproduce_eval] NOTE: No NEBIUS_API_KEY/BASETEN_API_KEY/OPENAI_API_KEY set; falling back to keyless local_vllm user simulator." >&2
    echo "[reproduce_eval]       Headline competition numbers used Nebius deepseek-ai/DeepSeek-V4.1-Flash-1017." >&2
  fi
fi

# 4. Run 3-seed AppWorld-UL evaluation across all requested splits.
IFS=',' read -r -a SPLIT_ARR <<< "${SPLITS}"
IFS=',' read -r -a SEED_ARR <<< "${SEEDS}"

for split in "${SPLIT_ARR[@]}"; do
  overlay_uri="hf://datasets/${EVALS_REPO}/v3_2_v3_3/${split}.jsonl"
  for seed in "${SEED_ARR[@]}"; do
    run_out="${OUTPUT_DIR}/${split}_seed${seed}"
    echo "[reproduce_eval] Running split=${split} seed=${seed} -> ${run_out}"
    CMD=(
      "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/run_eval.py"
      --overlay-jsonl "${overlay_uri}"
      --policy-provider local_vllm
      --policy-base-url "${VLLM_URL}"
      --policy-model "${SERVED_MODEL}"
      --policy-temperature 0.6
      --policy-top-p 0.95
      --policy-max-tokens 4096
      --policy-keep-think-history
      --seed "${seed}"
      --max-workers "${MAX_WORKERS}"
      --max-turns 30
      --max-consecutive-truncated-no-code 3
      --episode-timeout-s 600
      --resume
      --user-sim-provider "${USER_SIM_PROVIDER}"
      --budget-cap-usd "${BUDGET_CAP_USD}"
      --data-root "${APPWORLD_DATA_ROOT}"
      --output-dir "${run_out}"
    )
    if [[ -n "${USER_SIM_BASE_URL}" ]]; then
      CMD+=(--user-sim-base-url "${USER_SIM_BASE_URL}")
    fi
    if [[ -n "${USER_SIM_MODEL}" ]]; then
      CMD+=(--user-sim-model "${USER_SIM_MODEL}")
    fi
    if [[ -n "${SECRETS_DIR}" ]]; then
      CMD+=(--secrets-dir "${SECRETS_DIR}")
    fi
    PYTHONPATH="${REPO_ROOT}" "${CMD[@]}"
  done
done

# 5. Optional General Capabilities + UltraChat perplexity check (seed 42).
if [[ "${RUN_GENERAL}" == "1" ]]; then
  echo "[reproduce_eval] Running General Capabilities canary & UltraChat chat loss (seed 42)..."
  PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/general_canary.py" run \
    --provider local_vllm --base-url "${VLLM_URL}" --model "${SERVED_MODEL}" \
    --seed 42 --workers "${MAX_WORKERS}" --output-dir "${OUTPUT_DIR}/general"
  PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" "${REPO_ROOT}/projects/appworld_ul/scripts/chat_loss_eval.py" \
    --base-url "${VLLM_URL}" --models "${SERVED_MODEL}" \
    --seed 42 --output "${OUTPUT_DIR}/chat_loss.json"
fi

# 6. Aggregate 3-seed summary table.
"${PYTHON_BIN}" - "${OUTPUT_DIR}" "${SPLITS}" "${SEEDS}" <<'PY'
import json
import statistics
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
splits = [s for s in sys.argv[2].split(",") if s]
seeds = [s for s in sys.argv[3].split(",") if s]

summary = {"splits": {}, "combined": {}}
per_seed_pass = {s: 0 for s in seeds}
per_seed_total = {s: 0 for s in seeds}

for sp in splits:
    rates = []
    tgc_rates = []
    for sd in seeds:
        rep_path = out_dir / f"{sp}_seed{sd}" / "eval_report.json"
        if not rep_path.is_file():
            continue
        m = json.loads(rep_path.read_text(encoding="utf-8")).get("metrics", {})
        n = int(m.get("num_episodes", 0))
        itgc = float(m.get("i_tgc", 0.0))
        tgc = float(m.get("tgc", 0.0))
        rates.append(itgc * 100.0)
        tgc_rates.append(tgc * 100.0)
        per_seed_pass[sd] += round(itgc * n)
        per_seed_total[sd] += n
    if rates:
        summary["splits"][sp] = {
            "seeds": len(rates),
            "i_tgc_mean_pct": round(statistics.mean(rates), 2),
            "i_tgc_sd_pct": round(statistics.stdev(rates), 2) if len(rates) > 1 else 0.0,
            "tgc_mean_pct": round(statistics.mean(tgc_rates), 2),
        }

comb_rates = [100.0 * per_seed_pass[s] / per_seed_total[s] for s in seeds if per_seed_total[s] > 0]
if comb_rates:
    summary["combined"] = {
        "tasks_per_seed": per_seed_total[seeds[0]],
        "seeds": len(comb_rates),
        "i_tgc_mean_pct": round(statistics.mean(comb_rates), 2),
        "i_tgc_sd_pct": round(statistics.stdev(comb_rates), 2) if len(comb_rates) > 1 else 0.0,
    }

(out_dir / "summary_3seed.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
PY
