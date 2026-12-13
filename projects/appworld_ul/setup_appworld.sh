#!/usr/bin/env bash
# Reproducible setup for the isolated AppWorld-UL Python 3.12 virtualenv and data directory.
# Safe to run on a host or inside the stock Halo 1.3.0 Docker image (using TMPDIR/scratch paths).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APPWORLD_VENV="${APPWORLD_VENV:-${SCRIPT_DIR}/.venv}"
APPWORLD_DATA_ROOT="${APPWORLD_DATA_ROOT:-${SCRIPT_DIR}/.appworld_data}"
APPWORLD_COMMIT="42b5bcf3cd334fee33f0c37c02070a9f5807add5"
APPS_BUNDLE_SHA256="88d21fc526c1655bb3eee4adfca78ccac793921e4506f28f734ecdb19af77a62"
TESTS_BUNDLE_SHA256="7b93343db5efd81b542e68e68150dd5ea5d59d8dcd64137d41bde4027b235dc9"

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: setup_appworld.sh needs uv: it pins every package the Halo image ships to Halo's uv.lock." >&2
    echo "Install uv (https://docs.astral.sh/uv/) or run inside the Halo image, which has it." >&2
    exit 1
fi
# The image's versions for every shared package, so the venv never shadows the image with a newer copy.
HALO_CONSTRAINTS="$(mktemp)"
trap 'rm -f "${HALO_CONSTRAINTS}"' EXIT
uv export --project "${SCRIPT_DIR}/../.." --frozen --no-hashes --no-header --no-emit-project --all-extras \
    -o "${HALO_CONSTRAINTS}" >/dev/null
uv venv --python 3.12 "${APPWORLD_VENV}"
uv pip install --python "${APPWORLD_VENV}/bin/python" -r "${SCRIPT_DIR}/requirements-appworld.lock" \
    -c "${HALO_CONSTRAINTS}"

# Hydrate Git LFS bundle files inside the venv site-packages (uv/pip git+ installs do not pull LFS objects).
"${APPWORLD_VENV}/bin/python" - <<PY
import hashlib
import os
import urllib.request

import appworld

source_dir = os.path.join(os.path.dirname(str(appworld.__file__)), ".source")
bundles = {
    "apps.bundle": "${APPS_BUNDLE_SHA256}",
    "tests.bundle": "${TESTS_BUNDLE_SHA256}",
}
for name, expected_sha in bundles.items():
    dest = os.path.join(source_dir, name)
    if os.path.isfile(dest):
        with open(dest, "rb") as f:
            existing = f.read()
        if hashlib.sha256(existing).hexdigest() == expected_sha:
            continue
    url = f"https://media.githubusercontent.com/media/StonyBrookNLP/appworld/${APPWORLD_COMMIT}/src/appworld/.source/{name}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        data = resp.read()
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(f"{name}: sha256 mismatch ({actual_sha} != {expected_sha})")
    with open(dest, "wb") as f:
        f.write(data)
PY

"${APPWORLD_VENV}/bin/appworld" install
mkdir -p "${APPWORLD_DATA_ROOT}"
APPWORLD_ROOT="${APPWORLD_DATA_ROOT}" "${APPWORLD_VENV}/bin/appworld" download data --root "${APPWORLD_DATA_ROOT}"
