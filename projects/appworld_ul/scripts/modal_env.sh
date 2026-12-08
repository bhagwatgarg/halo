# Sourced by the Modal scripts: picks the Python interpreter and loads Modal credentials into the environment
# without printing them. Reads MODAL_TOML (default ~/.config/secrets/halo/modal.toml) unless MODAL_TOKEN_ID and
# MODAL_TOKEN_SECRET are already set, and defines MODAL_CMD, the pinned way these scripts call the Modal CLI.
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
MODAL_TOML="${MODAL_TOML:-${HOME}/.config/secrets/halo/modal.toml}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${REPO_ROOT}/projects/appworld_ul/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/projects/appworld_ul/.venv/bin/python"
  else
    PYTHON_BIN="$(command -v python3 || command -v python)"
  fi
fi
if [[ -z "${MODAL_TOKEN_ID:-}" || -z "${MODAL_TOKEN_SECRET:-}" ]]; then
  if [[ ! -f "${MODAL_TOML}" ]]; then
    echo "ERROR: Modal credentials not set and ${MODAL_TOML} not found" >&2
    exit 1
  fi
  while IFS=$'\t' read -r k v; do
    export "${k}=${v}"
  done < <("${PYTHON_BIN}" - "${MODAL_TOML}" <<'PY'
import sys
kv = {}
with open(sys.argv[1], encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("[") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        kv[k.strip()] = v.strip().strip("\"'")
print(f"MODAL_TOKEN_ID\t{kv['token_id']}")
print(f"MODAL_TOKEN_SECRET\t{kv['token_secret']}")
PY
  )
fi
export MODAL_IMAGE_BUILDER_VERSION="2025.06"
MODAL_CMD=(uvx --python 3.12 --from modal --with pyyaml --with huggingface_hub --with pydantic modal)
