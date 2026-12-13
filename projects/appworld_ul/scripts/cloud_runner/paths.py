"""Single source of truth for remote workspace paths and container mounts."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from projects.appworld_ul.hub_repos import EVALS_REPO, EVALS_REVISION

DEFAULTS_YAML = Path(__file__).resolve().parent / "defaults.yaml"


@lru_cache(maxsize=1)
def load_runner_defaults() -> dict[str, str]:
    """Load runner endpoint, image, and provider defaults from ``defaults.yaml``, plus the pinned evals repo."""
    defaults = {str(k): str(v) for k, v in yaml.safe_load(DEFAULTS_YAML.read_text(encoding="utf-8")).items()}
    return {**defaults, "evals_repo": EVALS_REPO, "evals_revision": EVALS_REVISION}


def local_endpoint(port: int, *, host: str | None = None, path: str = "") -> str:
    """Build a localhost HTTP endpoint URL from ``defaults.yaml`` without hardcoding URL literals."""
    defaults = load_runner_defaults()
    resolved_host = host or defaults["local_host"]
    scheme = defaults["local_scheme"]
    return f"{scheme}://{resolved_host}:{port}{path}"


@dataclass(frozen=True)
class WorkPaths:
    """Canonical path layout shared by every download, fold, train, and eval stage."""

    work_dir: Path = Path("/work")

    def __post_init__(self) -> None:
        if not isinstance(self.work_dir, Path):
            object.__setattr__(self, "work_dir", Path(self.work_dir))

    @property
    def base_model(self) -> Path:
        return self.work_dir / "base_model"

    @property
    def sft_adapter(self) -> Path:
        return self.work_dir / "sft_adapter"

    @property
    def sft_merged(self) -> Path:
        return self.work_dir / "sft_merged"

    @property
    def tasks_jsonl(self) -> Path:
        return self.work_dir / "tasks.jsonl"

    @property
    def dev_ul_45(self) -> Path:
        return self.work_dir / "dev_ul_45.jsonl"

    @property
    def checkpoints_dir(self) -> Path:
        return self.work_dir / "checkpoints"

    @property
    def evals_dir(self) -> Path:
        return self.work_dir / "evals"

    @property
    def train_yaml(self) -> Path:
        return self.work_dir / "train_cispo.yaml"

    @property
    def master_log(self) -> Path:
        return self.work_dir / "master.log"

    @property
    def run_rc(self) -> Path:
        return self.work_dir / "run.rc"

    @property
    def repo_dir(self) -> Path:
        return self.work_dir / "repo"

    @property
    def cost_json(self) -> Path:
        return self.work_dir / "cost_report.json"

    def docker_volume_arg(self, host_dir: str | Path) -> str:
        """Return a Docker ``-v`` mount spec binding ``host_dir`` to ``work_dir``."""
        return f"{Path(host_dir)}:{self.work_dir}"

    def as_str_dict(self) -> dict[str, str]:
        """Return all canonical stage paths as strings for dry-run inspection and logging."""
        return {
            "work_dir": str(self.work_dir),
            "base_model": str(self.base_model),
            "sft_adapter": str(self.sft_adapter),
            "sft_merged": str(self.sft_merged),
            "tasks_jsonl": str(self.tasks_jsonl),
            "dev_ul_45": str(self.dev_ul_45),
            "checkpoints_dir": str(self.checkpoints_dir),
            "evals_dir": str(self.evals_dir),
            "train_yaml": str(self.train_yaml),
            "master_log": str(self.master_log),
            "run_rc": str(self.run_rc),
            "repo_dir": str(self.repo_dir),
            "cost_json": str(self.cost_json),
        }
