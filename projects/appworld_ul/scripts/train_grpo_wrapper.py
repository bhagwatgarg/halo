#!/usr/bin/env python
"""Halo 1.3.0 Environmental GRPO wrapper registering ``appworld_ul_synthetic`` before launching training."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.halo_env import HALO_AVAILABLE, register_appworld_ul_environments  # noqa: E402

if HALO_AVAILABLE:
    from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
    from scripts.training.grpo.environmental import main  # noqa: E402

    register_appworld_ul_environments()
else:  # pragma: no cover - host outside Halo Docker image
    with_distributed_teardown = None
    main = None

if __name__ == "__main__":
    if not HALO_AVAILABLE or with_distributed_teardown is None or main is None:
        raise RuntimeError(
            "train_grpo_wrapper.py must be launched inside the Halo 1.3.0 runtime image (torch/halo unavailable)."
        )
    with_distributed_teardown(main)()
