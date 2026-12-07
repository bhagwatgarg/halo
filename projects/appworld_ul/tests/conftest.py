"""Shared pytest configuration and read-only AppWorld data isolation helpers."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.appworld_ul.appworld_ul.runtime import resolve_appworld_data_root  # noqa: E402


def make_isolated_appworld_root(tmp_path: Path) -> Path:
    """Create a write-isolated AppWorld root symlinking read-only data inside pytest's ``tmp_path``."""
    source_root = resolve_appworld_data_root()
    isolated = tmp_path / "aw_isolated"
    isolated.mkdir(parents=True, exist_ok=True)
    data_link = isolated / "data"
    if not data_link.exists():
        data_link.symlink_to(source_root / "data")
    (isolated / "experiments").mkdir(exist_ok=True)
    return isolated


def check_js_syntax(script: str, tmp_path: Path) -> None:
    """Fail on a script ``node --check`` rejects; skip when node is absent, as in the stock Halo image."""
    if shutil.which("node") is None:
        pytest.skip("node is not installed, so the rendered page's script cannot be syntax-checked")
    js_path = tmp_path / "check.js"
    js_path.write_text(script, encoding="utf-8")
    proc = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"node --check failed: {proc.stderr}"
