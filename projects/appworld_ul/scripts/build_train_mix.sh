#!/usr/bin/env bash
# Build one named SFT mix from configs/sft_runs.yaml: the clean episodes of its runs plus its seeded UltraChat and
# function-calling replay, written as a Hub dataset folder with a manifest.
# Usage: bash projects/appworld_ul/scripts/build_train_mix.sh [--mix NAME] [--out DIR] [--config FILE]. PYTHON picks
# the interpreter.
set -euo pipefail
exec "${PYTHON:-python}" "$(dirname "$0")/build_train_mix.py" "$@"
