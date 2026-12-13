#!/usr/bin/env bash
# Retrains the champion rft_v3_8_tgc from the base model: each stage's own config (configs/champion/) on the rows that
# stage trained on (the data repo at the revision hub_repos.py pins), its rsLoRA adapter folded into the model the next
# stage starts from. Run it in the Halo 1.3.0 image with this checkout at /workspace (stages 2-4 need the fork's halo/).
# Usage: bash projects/appworld_ul/scripts/champion_recipe/train_chain.sh WORK_DIR [trainer args for every stage]
#   e.g. `... /scratch/chain --max_steps=2 --gradient_accumulation_steps=1 --eval_strategy=no` for a smoke test.
# The final model is WORK_DIR/models/5_rft_v3_8_tgc.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
CONFIGS="${REPO_ROOT}/projects/appworld_ul/configs/champion"
BASE_MODEL="mistralai/Ministral-3-14B-Instruct-2512-BF16"
read -r TRAIN_REPO TRAIN_REVISION < <(python3 "${REPO_ROOT}/projects/appworld_ul/hub_repos.py" train)
STAGES=(
  "1_sft_v3_3 scripts/training/sft.py"
  "2_grpo_v3_3_r1 scripts/training/grpo/offline.py"
  "3_opsd_v3_3_r1_jsd scripts/training/distillation/self_distill.py"
  "4_prorl_v3_4_r1 scripts/training/grpo/offline.py"
  "4_prorl_v3_4_r2 scripts/training/grpo/offline.py"
  "4_prorl_v3_4_r3 scripts/training/grpo/offline.py"
  "5_rft_v3_8_tgc scripts/training/sft.py"
)

if [[ $# -lt 1 ]]; then
  sed -n '2,7p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
  exit 2
fi
WORK="$1"
shift
mkdir -p "${WORK}"
cd "${WORK}"

# The configs name their data relative to WORK, under the dataset repo's own layout.
mapfile -t DATA_FILES < <(sed -n 's#^  - data/##p' "${CONFIGS}"/*.yaml | sort -u)
hf download "${TRAIN_REPO}" --repo-type dataset --revision "${TRAIN_REVISION}" --local-dir data "${DATA_FILES[@]}"
prev="$(hf download "${BASE_MODEL}" --quiet)"

for entry in "${STAGES[@]}"; do
  read -r name script <<< "${entry}"
  echo "[train_chain] ${name}: training from ${prev}"
  python "${REPO_ROOT}/${script}" "${CONFIGS}/${name}.yaml" "$@"
  # Halo saves no model at the run root: the stage's adapter is its last checkpoint.
  last="$(ls -d "runs/${name}"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -n 1)"
  if [[ ! -f "${last}/adapter_model.safetensors" ]]; then
    echo "ERROR: ${name} saved no adapter checkpoint under ${WORK}/runs/${name}" >&2
    exit 1
  fi
  python "${REPO_ROOT}/projects/appworld_ul/scripts/champion_recipe/merge_utils.py" \
    --base "${prev}" --adapter "${last}" --out "models/${name}"
  prev="${WORK}/models/${name}"
done
echo "[train_chain] final model: ${prev}"
