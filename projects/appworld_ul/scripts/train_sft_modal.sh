#!/usr/bin/env bash
# Train the SFT adapter on Modal 1x B200 with the checked-in recipe (configs/sft_ministral3_14b_rslora.yaml), from
# the training-data Hub repo at a pinned revision; the file is checked against its manifest's sha256 first.
# Usage: bash projects/appworld_ul/scripts/train_sft_modal.sh \
#          --dataset hf://<org>/<repo>@<revision>/data/sft/train.jsonl --output-dir /mnt/halo/runs/<name>
# Needs Modal credentials (MODAL_TOML or MODAL_TOKEN_ID/SECRET) and, for a private repo, HF_TOKEN (or HF_ENV_FILE).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET=""
OUTPUT_DIR=""
CONFIG="projects/appworld_ul/configs/sft_ministral3_14b_rslora.yaml"
HF_ENV_FILE="${HF_ENV_FILE:-${HOME}/.config/secrets/halo/huggingface.env}"
APP_NAME="${APPWORLD_MODAL_APP_NAME:-halo-appworld-ul-ministral3-14b}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "${DATASET}" || -z "${OUTPUT_DIR}" ]]; then
  echo "ERROR: --dataset and --output-dir are required" >&2
  exit 2
fi
source "${SCRIPT_DIR}/modal_env.sh"
if [[ -z "${HF_TOKEN:-}" && -f "${HF_ENV_FILE}" ]]; then
  set -a; source "${HF_ENV_FILE}"; set +a
fi

cleanup() {
  local rc=$?
  "${MODAL_CMD[@]}" app stop -y "${APP_NAME}" >/dev/null 2>&1 || true
  echo "=== [cleanup] running containers after training ==="
  "${MODAL_CMD[@]}" container list || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

cd "${REPO_ROOT}"
"${MODAL_CMD[@]}" run "${SCRIPT_DIR}/modal_train_and_eval.py" --action train_sft \
  --dataset-remote "${DATASET}" --local-config "${CONFIG}" --output-dir "${OUTPUT_DIR}"
