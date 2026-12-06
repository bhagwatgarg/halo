#!/usr/bin/env bash
# Reproduce one AppWorld-UL SFT mix named in configs/sft_runs.yaml: build the runs it holds (build_sft_data.sh), mix
# their clean rows with its replay (build_train_mix.sh), write the review page.
# Usage: bash projects/appworld_ul/scripts/build_dataset_all.sh [--mix NAME] [--dry-run] [--out DIR]. PYTHON picks the
# interpreter.
set -euo pipefail
exec "${PYTHON:-python}" "$(dirname "$0")/build_dataset_all.py" "$@"
