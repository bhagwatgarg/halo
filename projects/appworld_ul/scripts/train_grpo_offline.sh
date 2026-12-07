#!/usr/bin/env bash
# One offline GRPO round from a chosen SFT adapter, with this checkout's Halo:
#   1. collect: the adapter, served on Modal (APPWORLD_VLLM_GPU, default H100), attempts every task in --tasks
#      --attempts times (default 8), one seed each, with the GRPO recipe's sampling (sort_grpo_tasks.py through the
#      eval sweep); the deterministic database checker grades each attempt and the recipe's tiered reward prices it.
#      The sort keeps the tasks solved on some but not all attempts. --reuse-attempts DIR starts from the seed_<n>
#      attempts an earlier sort of the same adapter left in DIR and samples only the seeds it lacks. --rollouts skips
#      collection and reuses a finished kept_tasks.rollouts.jsonl, with --tasks then the kept tasks;
#   2. group: one offline GRPO row per kept task (build_offline_grpo_rows.py);
#   3. train (Modal 1x B200): merge the adapter into the base unless --merged-dir already holds that merge, then train
#      configs/grpo_ministral3_14b_offline.yaml on the rows from it, assistant turns only.
# Usage:
#   bash projects/appworld_ul/scripts/train_grpo_offline.sh --tasks <grpo_tasks.jsonl> --out <local dir outside the
#     repo> --output-dir /mnt/halo/runs/<name> [--start-adapter name=/mnt/halo/runs/<sft run>/checkpoint-<n>]
#     [--merged-dir /mnt/halo/checkpoints/<merge>] [--attempts N] [--reuse-attempts DIR | --rollouts FILE]
#     [--user-sim-provider P] [--budget-cap-usd X] [--max-workers N] [--data-root D] [--secrets-dir D] [--config FILE]
#     [--collect-only]
#   --collect-only stops after step 2, to read the kept count before paying for training; rerun with --rollouts
#   <out>/collect/kept_tasks.rollouts.jsonl --tasks <out>/collect/kept_tasks.jsonl to train.
#   --start-adapter defaults to the answer-format SFT epoch 2; --merged-dir to /mnt/halo/checkpoints/<sft run>-<n>-merged.
# Needs Modal credentials (MODAL_TOML or MODAL_TOKEN_ID/SECRET), and for collection the user simulator's key.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASKS=""
ROLLOUTS=""
REUSE_ATTEMPTS=""
OUT=""
OUTPUT_DIR=""
START_ADAPTER="ep2=/mnt/halo/runs/answer_format_reroll/checkpoint-396"
MERGED_DIR=""
ATTEMPTS=8
COLLECT_ONLY=""
CONFIG="projects/appworld_ul/configs/grpo_ministral3_14b_offline.yaml"
COLLECT_ARGS=()
APP_NAME="halo-appworld-ul-ministral3-14b"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tasks) TASKS="$2"; shift 2 ;;
    --rollouts) ROLLOUTS="$2"; shift 2 ;;
    --reuse-attempts) REUSE_ATTEMPTS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --start-adapter) START_ADAPTER="$2"; shift 2 ;;
    --merged-dir) MERGED_DIR="$2"; shift 2 ;;
    --attempts) ATTEMPTS="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --collect-only) COLLECT_ONLY=1; shift ;;
    --user-sim-provider|--budget-cap-usd|--max-workers|--data-root|--secrets-dir) COLLECT_ARGS+=("$1" "$2"); shift 2 ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "${TASKS}" || -z "${OUT}" || -z "${OUTPUT_DIR}" ]]; then
  echo "ERROR: --tasks, --out and --output-dir are required" >&2
  exit 2
fi
START_NAME="${START_ADAPTER%%=*}"
START_PATH="${START_ADAPTER#*=}"
if [[ "${START_ADAPTER}" != *=* || -z "${START_NAME}" || "${START_PATH}" != /mnt/halo/*/checkpoint-* ]]; then
  echo "ERROR: --start-adapter is name=/mnt/halo/<dir>/<run>/checkpoint-<n>, got ${START_ADAPTER}" >&2
  exit 2
fi
if [[ -z "${MERGED_DIR}" ]]; then
  MERGED_DIR="/mnt/halo/checkpoints/$(basename "$(dirname "${START_PATH}")")-${START_PATH##*checkpoint-}-merged"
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
KEPT_TASKS="${TASKS}"
if [[ -z "${ROLLOUTS}" ]]; then
  if [[ -n "${REUSE_ATTEMPTS}" ]]; then
    mkdir -p "${OUT}/collect"
    cp -r "${REUSE_ATTEMPTS}"/seed_* "${OUT}/collect/"
    echo "=== Reusing the sampled seeds of ${REUSE_ATTEMPTS}: $(cd "${OUT}/collect" && echo seed_*) ==="
  fi
  echo "=== 1. Collecting ${ATTEMPTS} attempts of ${START_ADAPTER} on ${TASKS} ==="
  bash "${SCRIPT_DIR}/run_modal_eval_sweep.sh" --mode grpo_sort --tasks-jsonl "${TASKS}" \
    --output-root "${OUT}/collect" --canary-limit 0 --attempts "${ATTEMPTS}" \
    --lora-modules "${START_ADAPTER}" --models "${START_NAME}" "${COLLECT_ARGS[@]}"
  ROLLOUTS="${OUT}/collect/kept_tasks.rollouts.jsonl"
  KEPT_TASKS="${OUT}/collect/kept_tasks.jsonl"
fi

echo "=== 2. Grouping ${ROLLOUTS} into offline GRPO rows ==="
"${PYTHON_BIN}" "${SCRIPT_DIR}/build_offline_grpo_rows.py" --rollouts "${ROLLOUTS}" --tasks "${KEPT_TASKS}" \
  --output "${OUT}/rows.jsonl"
if [[ -n "${COLLECT_ONLY}" ]]; then
  echo "=== Stopping before training (--collect-only): kept tasks in ${KEPT_TASKS}, rows in ${OUT}/rows.jsonl ==="
  exit 0
fi

cleanup() {
  local rc=$?
  "${MODAL_CMD[@]}" app stop -y "${APP_NAME}" >/dev/null 2>&1 || true
  echo "=== [cleanup] running containers after training ==="
  "${MODAL_CMD[@]}" container list || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "=== 3. Training ${CONFIG} from ${MERGED_DIR} (${START_PATH} merged) -> ${OUTPUT_DIR} ==="
"${MODAL_CMD[@]}" run "${SCRIPT_DIR}/modal_train_and_eval.py" --action train_grpo_offline \
  --local-dataset "${OUT}/rows.jsonl" --local-config "${CONFIG}" \
  --remote-dataset-dir "/datasets/appworld_ul/grpo_offline/$(basename "${OUTPUT_DIR}")" --output-dir "${OUTPUT_DIR}" \
  --adapter-dir "${START_PATH}" --merged-output-dir "${MERGED_DIR}" 2>&1 | tee "${OUT}/train.log"
