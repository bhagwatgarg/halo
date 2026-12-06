#!/usr/bin/env bash
# Build AppWorld-UL SFT data: generate worlds and tasks, run the blind thinking teacher (Pass@2), keep the
# clean episodes and export Halo SFT rows.
# Usage: bash projects/appworld_ul/scripts/build_sft_data.sh --out DIR --num-worlds N --seed S --max-cost-usd USD [--tasks-per-world 10] ...
# --from-tasks RUN_DIR reruns only the teacher and the export on that run's worlds and tasks.
# All options: python projects/appworld_ul/scripts/build_dataset.py --help. PYTHON picks the interpreter.
set -euo pipefail
exec "${PYTHON:-python}" "$(dirname "$0")/build_dataset.py" sft "$@"
