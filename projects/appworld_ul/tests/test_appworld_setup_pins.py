"""setup_appworld.sh installs the AppWorld venv from a lock that pins every package, transitive ones included."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
LOCK = PROJECT / "requirements-appworld.lock"
_PIN_RE = re.compile(r"^([A-Za-z0-9_.-]+)==[^=\s]+$|^appworld @ git\+https://\S+@[0-9a-f]{40}$")


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _lock_lines() -> list[str]:
    return [
        line.strip()
        for line in LOCK.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def test_setup_installs_the_lock() -> None:
    setup = (PROJECT / "setup_appworld.sh").read_text(encoding="utf-8")
    assert '-r "${SCRIPT_DIR}/requirements-appworld.lock"' in setup
    assert "requirements-appworld.txt" not in setup


def test_every_lock_line_is_an_exact_pin() -> None:
    unpinned = [line for line in _lock_lines() if not _PIN_RE.match(line)]
    assert unpinned == []


def test_lock_covers_every_top_level_requirement() -> None:
    locked = {_norm(re.split(r"[=@ ]", line)[0]) for line in _lock_lines()}
    wanted = {
        _norm(re.split(r"[<>=!~@ ;\[]", line.strip())[0])
        for line in (PROJECT / "requirements-appworld.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert wanted - locked == set()


def test_lock_agrees_with_halo_uv_lock_on_shared_packages() -> None:
    halo = {
        _norm(p["name"]): p["version"]
        for p in tomllib.loads((REPO / "uv.lock").read_text())["package"]
        if "version" in p
    }
    disagree = {}
    for line in _lock_lines():
        if "==" in line:
            name, version = line.split("==", 1)
            if _norm(name) in halo and halo[_norm(name)] != version:
                disagree[name] = (version, halo[_norm(name)])
    assert disagree == {}
