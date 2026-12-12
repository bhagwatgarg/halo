"""Portable secret resolution and secret-safe log redaction helpers."""

import logging
import os
import tomllib
from collections.abc import Iterable
from pathlib import Path

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_REDACTED_PLACEHOLDER = "[REDACTED]"


class SecretNotFoundError(RuntimeError):
    """Raised when a required credential cannot be resolved from any configured source."""


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Replace any non-trivial secret values in ``text`` with a safe placeholder."""
    out = str(text or "")
    if not out:
        return out
    for raw in secrets:
        val = str(raw or "").strip()
        if len(val) >= 4 and val in out:
            out = out.replace(val, _DEFAULT_REDACTED_PLACEHOLDER)
    return out


def _strip_matching_quotes(value: str) -> str:
    val = value.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        return val[1:-1]
    return val


def parse_dotenv_file(path: Path) -> dict[str, str]:
    """Parse a ``KEY=VALUE`` .env file (ignoring comments and empty lines)."""
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        k = key.strip()
        if not k:
            continue
        val = _strip_matching_quotes(raw_val.strip())
        if val:
            out[k] = val
    return out


def parse_toml_or_ini_secrets(path: Path, *, profile: str = "default") -> dict[str, str]:
    """Parse a standard TOML file or INI-style ``[section]`` file with optional unquoted values."""
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8")
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        parsed = None

    if isinstance(parsed, dict):
        selected: dict[str, str] = {}
        sec = parsed.get(profile)
        if isinstance(sec, dict):
            for k, v in sec.items():
                if v is not None and str(v).strip():
                    selected[str(k)] = str(v).strip()
        for k, v in parsed.items():
            if not isinstance(v, dict) and v is not None and str(v).strip():
                selected.setdefault(str(k), str(v).strip())
        if selected:
            return selected
        for v in parsed.values():
            if isinstance(v, dict):
                return {str(k): str(val).strip() for k, val in v.items() if val is not None and str(val).strip()}
        return {}

    # Fallback parser for INI-style files such as unquoted modal.toml entries.
    sections: dict[str, dict[str, str]] = {"": {}}
    current_section = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current_section = line[1:-1].strip()
            sections.setdefault(current_section, {})
            continue
        if "=" in line:
            k, raw_val = line.split("=", 1)
            key = k.strip()
            val = _strip_matching_quotes(raw_val.strip())
            if key and val:
                sections.setdefault(current_section, {})[key] = val

    out: dict[str, str] = dict(sections.get(profile, {}))
    for k, v in sections.get("", {}).items():
        out.setdefault(k, v)
    if not out:
        for sec_vals in sections.values():
            if sec_vals:
                out.update(sec_vals)
                break
    return out


def _read_secret_from_file(
    path: Path,
    *,
    env_var: str = "",
    toml_key: str = "",
    toml_profile: str = "default",
) -> str:
    if not path.is_file():
        return ""
    suffix = path.suffix.lower()
    if suffix == ".env":
        entries = parse_dotenv_file(path)
        if env_var and env_var in entries:
            return entries[env_var]
        if toml_key and toml_key in entries:
            return entries[toml_key]
        if len(entries) == 1:
            return next(iter(entries.values()))
        return ""

    if suffix == ".toml":
        entries = parse_toml_or_ini_secrets(path, profile=toml_profile)
        for cand in (toml_key, env_var, "api_key", "token_secret", "token"):
            if cand and cand in entries:
                return entries[cand]
        if len(entries) == 1:
            return next(iter(entries.values()))
        return ""

    # Raw .key or plain secret file (or optional single KEY=VALUE line).
    lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not lines:
        return ""
    if env_var:
        kv_entries = parse_dotenv_file(path)
        if env_var in kv_entries:
            return kv_entries[env_var]
    if len(lines) == 1 and "=" in lines[0] and not lines[0].endswith("="):
        # Only treat as KEY=VALUE when the LHS is a clean identifier (not e.g. base64 padding).
        lhs, rhs = lines[0].split("=", 1)
        if lhs.strip().isidentifier():
            return _strip_matching_quotes(rhs)
    return _strip_matching_quotes(lines[0])


def _candidate_dotenv_paths(dotenv_path: Path | str | None) -> list[Path]:
    if dotenv_path is not None:
        return [Path(dotenv_path).expanduser()]
    return [_PROJECT_ROOT / ".env", _REPO_ROOT / ".env"]


def parse_secrets_dirs(raw: Path | str | Iterable[Path | str] | None) -> list[Path]:
    """Parse colon- or comma-separated secret directory search paths cleanly."""
    if raw is None:
        return []
    raw_items: Iterable[Path | str] = (raw,) if isinstance(raw, (Path, str)) else raw
    dirs: list[Path] = []
    seen: set[str] = set()
    for item in raw_items:
        if isinstance(item, Path):
            p = item.expanduser()
            key = str(p)
            if key and key not in seen:
                seen.add(key)
                dirs.append(p)
            continue
        text = str(item or "").strip()
        if not text:
            continue
        for chunk in text.replace(",", ":").split(":"):
            part = chunk.strip()
            if not part:
                continue
            p = Path(part).expanduser()
            key = str(p)
            if key not in seen:
                seen.add(key)
                dirs.append(p)
    return dirs


def resolve_secret(
    *,
    explicit_value: str | None = None,
    env_var: str = "",
    secret_file: str = "",
    secrets_dir: Path | str | Iterable[Path | str] | None = None,
    dotenv_path: Path | str | None = None,
    toml_key: str = "",
    toml_profile: str = "default",
    required: bool = False,
) -> str:
    """Resolve a secret in portable precedence order without leaking or hardcoding personal paths.

    Resolution order:
      1. ``explicit_value`` argument (non-empty after stripping)
      2. Standard environment variable ``env_var``
      3. Optional local ``.env`` file (explicit ``dotenv_path``, project ``.env``, or repo ``.env``)
      4. Optional ``secrets_dir`` / ``$HALO_SECRETS_DIR`` (single dir or ``dir1:dir2`` / ``dir1,dir2``) + ``secret_file``
    """
    if explicit_value is not None and explicit_value.strip():
        return explicit_value.strip()

    def from_secrets_dir() -> str:
        dir_raw = secrets_dir if secrets_dir is not None else os.environ.get("HALO_SECRETS_DIR")
        if not (dir_raw and secret_file):
            return ""
        for resolved_dir in parse_secrets_dirs(dir_raw):
            secret_val = _read_secret_from_file(
                resolved_dir / secret_file,
                env_var=env_var,
                toml_key=toml_key,
                toml_profile=toml_profile,
            )
            if secret_val:
                return secret_val
        return ""

    if env_var:
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            file_val = from_secrets_dir()
            if file_val and file_val != env_val:
                logger.warning(
                    "Using %s from the environment although %s in the secrets dir holds a different key; "
                    "unset %s to use the file.",
                    env_var,
                    secret_file,
                    env_var,
                )
            return env_val

    if env_var or toml_key:
        for cand_env in _candidate_dotenv_paths(dotenv_path):
            env_map = parse_dotenv_file(cand_env)
            if env_var and env_var in env_map:
                return env_map[env_var]
            if toml_key and toml_key in env_map:
                return env_map[toml_key]

    secret_val = from_secrets_dir()
    if secret_val:
        return secret_val

    if required:
        hints: list[str] = []
        if env_var:
            hints.append(f"env var {env_var}")
        if secret_file:
            hints.append(f"secrets-dir file {secret_file!r}")
        joined = " or ".join(hints) if hints else "configured credential source"
        raise SecretNotFoundError(f"Required credential not found in explicit argument, {joined}, or local .env.")
    return ""
