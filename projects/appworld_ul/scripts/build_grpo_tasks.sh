#!/usr/bin/env bash
# Build AppWorld-UL GRPO tasks: generate fresh worlds and tasks (no teacher rollout) and export them as GRPO
# environment rows, graded by the deterministic database checker.
# Usage: bash projects/appworld_ul/scripts/build_grpo_tasks.sh --out DIR --num-worlds N --seed S --max-cost-usd USD [--tasks-per-world 10] ...
# All options: python projects/appworld_ul/scripts/build_dataset.py --help. PYTHON picks the interpreter.
set -euo pipefail
exec "${PYTHON:-python}" "$(dirname "$0")/build_dataset.py" grpo "$@"
