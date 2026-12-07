#!/usr/bin/env bash
# The project tests and Halo's CPU conventions in the stock Halo image, with the AppWorld venv beside the image's
# packages. setup_appworld.sh builds the venv on Halo's uv.lock, so a shared package is the image's version.
# The venv is mounted under a site-packages path: dill pickles a module by value unless its file sits under
# sys.prefix or a site-packages directory, and datasets' fingerprinting then fails on pyarrow's MonthDayNano.
# Usage: bash projects/appworld_ul/scripts/run_tests_in_image.sh [pytest targets and flags]
#   (default targets: projects/appworld_ul/tests tests/cpu/conventions)
# Without HF_CACHE_DIR a test whose tokenizer or config is not cached skips; HF_CACHE_DIR mounts a writable
# HuggingFace cache for them, which they fill from the Hub.
# Env: HALO_IMAGE, APPWORLD_VENV (default projects/appworld_ul/.venv), APPWORLD_DATA_ROOT
#   (default projects/appworld_ul/.appworld_data), PYTEST_WORKERS (default 4), DOCKER_MEMORY (default 16g).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
REPO_ROOT="$(cd "${PROJECT_DIR}/../.." && pwd)"
HALO_IMAGE="${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:blackwell-1.3.0}"
APPWORLD_VENV="${APPWORLD_VENV:-${PROJECT_DIR}/.venv}"
APPWORLD_DATA_ROOT="${APPWORLD_DATA_ROOT:-${PROJECT_DIR}/.appworld_data}"
SITE_PACKAGES="$(echo "${APPWORLD_VENV}"/lib/python3.12/site-packages)"
for path in "${SITE_PACKAGES}" "${APPWORLD_DATA_ROOT}/data"; do
  if [[ ! -d "${path}" ]]; then
    echo "ERROR: ${path} is missing; run projects/appworld_ul/setup_appworld.sh first" >&2
    exit 2
  fi
done
if [[ $# -eq 0 ]]; then set -- projects/appworld_ul/tests tests/cpu/conventions; fi

# Tests write experiment outputs under the data root, so its data mounts read-only beside a throwaway outputs dir.
EXPERIMENTS="$(mktemp -d)"
trap 'rm -rf "${EXPERIMENTS}"' EXIT
EXTRA_MOUNTS=()
if [[ -d "${HOME}/.cache/appworld" ]]; then EXTRA_MOUNTS+=(-v "${HOME}/.cache/appworld:/root/.cache/appworld:ro"); fi
if [[ -n "${HF_CACHE_DIR:-}" ]]; then EXTRA_MOUNTS+=(-v "${HF_CACHE_DIR}:/root/.cache/huggingface"); fi
# A worktree's .git names a directory outside the checkout; the hygiene tests read git, so mount it at its own path.
GIT_COMMON_DIR="$(git -C "${REPO_ROOT}" rev-parse --path-format=absolute --git-common-dir)"
case "${GIT_COMMON_DIR}/" in
  "${REPO_ROOT}/"*) ;;
  *) EXTRA_MOUNTS+=(-v "${GIT_COMMON_DIR}:${GIT_COMMON_DIR}:ro") ;;
esac

docker run --rm --memory="${DOCKER_MEMORY:-16g}" \
  -v "${REPO_ROOT}:/workspace" -w /workspace \
  -v "${SITE_PACKAGES}:/appworld/site-packages:ro" \
  -v "${APPWORLD_DATA_ROOT}/data:/appworld/root/data:ro" -v "${EXPERIMENTS}:/appworld/root/experiments" \
  "${EXTRA_MOUNTS[@]}" \
  -e PYTHONPATH=/appworld/site-packages:/workspace -e APPWORLD_DATA_ROOT=/appworld/root \
  "${HALO_IMAGE}" \
  bash -c 'git config --global --add safe.directory "*" && exec pytest -q -p no:cacheprovider \
    -n "$0" --dist loadfile "$@"' "${PYTEST_WORKERS:-4}" "$@"
