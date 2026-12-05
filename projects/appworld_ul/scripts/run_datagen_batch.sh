#!/usr/bin/env bash
# One datagen batch: generate worlds+tasks -> thinking-on blind teacher rollout -> Halo SFT export of UL rows.
# Usage: bash projects/appworld_ul/scripts/run_datagen_batch.sh <out_dir> <num_worlds> <seed> <gen_cap_usd> <rollout_cap_usd>
# Optional env: TASKS_PER_WORLD (10), WORLD_WORKERS (8), SLOT_WORKERS (3), ROLLOUT_WORKERS (8), SECRETS_DIR,
# EVAL_DEV / EVAL_TEST (eval JSONLs whose worlds are excluded from the export), PYTHON (interpreter).
set -euo pipefail

if [ "$#" -ne 5 ]; then
  sed -n '3,5p' "$0" >&2
  exit 2
fi
OUT=$1 NUM_WORLDS=$2 SEED=$3 GEN_CAP=$4 ROLLOUT_CAP=$5
HERE=$(cd "$(dirname "$0")" && pwd)
PROJECT=$(dirname "$HERE")
PY=${PYTHON:-python}
SECRETS_DIR=${SECRETS_DIR:-$HOME/.config/secrets/halo}
EVAL_DEV=${EVAL_DEV:-$PROJECT/.cache/eval_frozen_v82/dev_ul_45.jsonl}
EVAL_TEST=${EVAL_TEST:-$PROJECT/.cache/eval_frozen_v82/test_ul_60.jsonl}
for f in "$EVAL_DEV" "$EVAL_TEST"; do
  [ -f "$f" ] || { echo "missing eval file for the overlap exclusion: $f" >&2; exit 2; }
done
mkdir -p "$OUT"

"$PY" "$HERE/generate.py" \
  --num-worlds "$NUM_WORLDS" --tasks-per-world "${TASKS_PER_WORLD:-10}" --seed "$SEED" \
  --world-workers "${WORLD_WORKERS:-8}" --slot-workers "${SLOT_WORKERS:-3}" \
  --max-cost-usd "$GEN_CAP" --max-calls 20000 --max-total-tokens 150000000 \
  --secrets-dir "$SECRETS_DIR" --output-dir "$OUT/gen" --resume

"$PY" "$HERE/rollout.py" \
  --dataset-jsonl "$OUT/gen/train.jsonl" --max-tasks 100000 --enable-thinking --pass-k 2 \
  --workers "${ROLLOUT_WORKERS:-8}" \
  --max-cost-usd "$ROLLOUT_CAP" --max-calls 40000 --max-total-tokens 400000000 \
  --secrets-dir "$SECRETS_DIR" --output-dir "$OUT/rollout" --resume

mkdir -p "$OUT/sft_exports"
"$PY" "$HERE/format_sft.py" \
  --input-jsonl "$OUT/rollout/sft_filtered.jsonl" "$OUT/rollout/sft_review.jsonl" \
  --output-jsonl "$OUT/sft_exports/ministral3_sft_ul.jsonl" \
  --conversation-field messages --max-normal-ratio 0.30 --seed 42 \
  --exclude-worlds-from-jsonl "$EVAL_DEV" "$EVAL_TEST" \
  --summary-out "$OUT/sft_exports/ministral3_sft_ul.summary.json"
