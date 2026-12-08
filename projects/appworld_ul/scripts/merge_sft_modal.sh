#!/usr/bin/env bash
# Merge an SFT LoRA checkpoint on the Modal volume into a standalone bf16 model that keeps Mistral's params.json and
# tokenizer, so vLLM can serve it with --config-format mistral and GRPO can start from it.
# Usage: bash projects/appworld_ul/scripts/merge_sft_modal.sh \
#          --adapter-dir /mnt/halo/runs/<name>/checkpoint-<n> --output-dir /mnt/halo/checkpoints/<name>-<n>-merged
# Needs Modal credentials (MODAL_TOML or MODAL_TOKEN_ID/SECRET).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADAPTER_DIR=""
OUTPUT_DIR=""
APP_NAME="${APPWORLD_MODAL_APP_NAME:-halo-appworld-ul-ministral3-14b}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --adapter-dir) ADAPTER_DIR="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "${ADAPTER_DIR}" || -z "${OUTPUT_DIR}" ]]; then
  echo "ERROR: --adapter-dir and --output-dir are required" >&2
  exit 2
fi
source "${SCRIPT_DIR}/modal_env.sh"

cleanup() {
  local rc=$?
  "${MODAL_CMD[@]}" app stop -y "${APP_NAME}" >/dev/null 2>&1 || true
  echo "=== [cleanup] running containers after the merge ==="
  "${MODAL_CMD[@]}" container list || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

cd "${REPO_ROOT}"
"${MODAL_CMD[@]}" run "${SCRIPT_DIR}/modal_train_and_eval.py" --action merge_checkpoint \
  --adapter-dir "${ADAPTER_DIR}" --merged-output-dir "${OUTPUT_DIR}"
