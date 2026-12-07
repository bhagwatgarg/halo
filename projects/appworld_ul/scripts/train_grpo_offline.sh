#!/usr/bin/env bash
# One offline GRPO round on Modal 1x B200, with this checkout's Halo:
#   1. collect: the current checkpoint attempts every kept task --attempts times (default 4), one seed each, with the
#      GRPO recipe's sampling (sort_grpo_tasks.py through the eval sweep), each attempt graded by the deterministic
#      database checker and priced with the recipe's tiered reward. --reuse-attempts DIR starts from the seed_<n>
#      attempts an earlier sort of that checkpoint left in DIR and samples only the seeds it lacks; --rollouts skips
#      collection and reuses a finished <kept_tasks>.rollouts.jsonl;
#   2. group: one offline GRPO row per task (build_offline_grpo_rows.py);
#   3. train: configs/grpo_ministral3_14b_offline.yaml on the rows, assistant turns only.
# Usage:
#   bash projects/appworld_ul/scripts/train_grpo_offline.sh --kept-tasks <kept_tasks.jsonl> --out <local dir outside
#     the repo> --output-dir /mnt/halo/runs/<name> [--attempts N [--reuse-attempts DIR] | --rollouts <rollouts.jsonl>]
#     [--lora-modules name=/mnt/halo/... --models name [--base-model /mnt/halo/...]] [--config FILE]
# Needs Modal credentials (MODAL_TOML or MODAL_TOKEN_ID/SECRET), and for collection the user simulator's key.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEPT_TASKS=""
ROLLOUTS=""
REUSE_ATTEMPTS=""
OUT=""
OUTPUT_DIR=""
CONFIG="projects/appworld_ul/configs/grpo_ministral3_14b_offline.yaml"
COLLECT_ARGS=()
APP_NAME="halo-appworld-ul-ministral3-14b"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --kept-tasks) KEPT_TASKS="$2"; shift 2 ;;
    --rollouts) ROLLOUTS="$2"; shift 2 ;;
    --reuse-attempts) REUSE_ATTEMPTS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --attempts|--lora-modules|--models|--base-model|--user-sim-provider|--budget-cap-usd|--max-workers)
      COLLECT_ARGS+=("$1" "$2"); shift 2 ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "${KEPT_TASKS}" || -z "${OUT}" || -z "${OUTPUT_DIR}" ]]; then
  echo "ERROR: --kept-tasks, --out and --output-dir are required" >&2
  exit 2
fi
source "${SCRIPT_DIR}/modal_env.sh"
OUT="$(realpath -m "${OUT}")"
case "${OUT}/" in
  "${REPO_ROOT}/"*) echo "ERROR: --out must be outside the checkout (${REPO_ROOT})" >&2; exit 2 ;;
esac
mkdir -p "${OUT}"

cd "${REPO_ROOT}"
if [[ -n "${ROLLOUTS}" && -n "${REUSE_ATTEMPTS}" ]]; then
  echo "ERROR: --rollouts skips collection, so --reuse-attempts has nothing to add to" >&2
  exit 2
fi
if [[ -z "${ROLLOUTS}" ]]; then
  if [[ -n "${REUSE_ATTEMPTS}" ]]; then
    mkdir -p "${OUT}/collect"
    cp -r "${REUSE_ATTEMPTS}"/seed_* "${OUT}/collect/"
    echo "=== Reusing the sampled seeds of ${REUSE_ATTEMPTS}: $(cd "${OUT}/collect" && echo seed_*) ==="
  fi
  echo "=== 1. Collecting attempts on ${KEPT_TASKS} ==="
  bash "${SCRIPT_DIR}/run_modal_eval_sweep.sh" --mode grpo_sort --tasks-jsonl "${KEPT_TASKS}" \
    --output-root "${OUT}/collect" --canary-limit 0 "${COLLECT_ARGS[@]}"
  ROLLOUTS="${OUT}/collect/kept_tasks.rollouts.jsonl"
fi

echo "=== 2. Grouping ${ROLLOUTS} into offline GRPO rows ==="
"${PYTHON_BIN}" "${SCRIPT_DIR}/build_offline_grpo_rows.py" --rollouts "${ROLLOUTS}" --tasks "${KEPT_TASKS}" \
  --output "${OUT}/rows.jsonl"

cleanup() {
  local rc=$?
  "${MODAL_CMD[@]}" app stop -y "${APP_NAME}" >/dev/null 2>&1 || true
  echo "=== [cleanup] running containers after training ==="
  "${MODAL_CMD[@]}" container list || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "=== 3. Training ${CONFIG} -> ${OUTPUT_DIR} ==="
"${MODAL_CMD[@]}" run "${SCRIPT_DIR}/modal_train_and_eval.py" --action train_grpo_offline \
  --local-dataset "${OUT}/rows.jsonl" --local-config "${CONFIG}" \
  --remote-dataset-dir "/datasets/appworld_ul/grpo_offline/$(basename "${OUTPUT_DIR}")" --output-dir "${OUTPUT_DIR}" \
  2>&1 | tee "${OUT}/train.log"
