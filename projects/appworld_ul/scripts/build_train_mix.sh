#!/usr/bin/env bash
# Build the SFT training set: the clean episodes of every run in configs/sft_runs.yaml plus seeded UltraChat
# replay, written as a Hub dataset folder with a manifest. Usage: bash projects/appworld_ul/scripts/build_train_mix.sh
# [--out DIR] [--replay-frac 0.25] [--config FILE]. PYTHON picks the interpreter.
set -euo pipefail
exec "${PYTHON:-python}" "$(dirname "$0")/build_train_mix.py" "$@"
