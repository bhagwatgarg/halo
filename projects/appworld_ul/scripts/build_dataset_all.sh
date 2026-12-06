#!/usr/bin/env bash
# Reproduce the whole AppWorld-UL SFT training set from configs/sft_runs.yaml: build every listed run
# (build_sft_data.sh), mix their clean rows with UltraChat replay (build_train_mix.sh), write the review page.
# Usage: bash projects/appworld_ul/scripts/build_dataset_all.sh [--dry-run] [--out DIR]. PYTHON picks the interpreter.
set -euo pipefail
exec "${PYTHON:-python}" "$(dirname "$0")/build_dataset_all.py" "$@"
