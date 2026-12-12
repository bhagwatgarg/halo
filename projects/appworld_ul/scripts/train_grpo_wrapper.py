#!/usr/bin/env python
"""Halo 1.3.0 Environmental GRPO wrapper registering ``appworld_ul_synthetic`` before launching training."""

import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.halo_env import HALO_AVAILABLE, register_appworld_ul_environments  # noqa: E402

logger = logging.getLogger(__name__)


def audit_gradient_checkpointing(model: object) -> dict[str, int | bool]:
    """Report gradient-checkpointing status across decoder layers without mutating Halo internals."""
    layers = [m for m in model.modules() if hasattr(m, "gradient_checkpointing")]
    active = sum(1 for m in layers if bool(getattr(m, "gradient_checkpointing", False)))
    return {
        "is_gradient_checkpointing": bool(getattr(model, "is_gradient_checkpointing", active > 0)),
        "active_layers": active,
        "total_layers": len(layers),
    }


def _install_step1_gc_diagnostic() -> None:
    import torch  # noqa: PLC0415
    from trl import GRPOConfig  # noqa: PLC0415

    from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer  # noqa: PLC0415

    orig_step = DistributedAsyncEnvironmentalGRPOTrainer.training_step
    logged = {"gc": False, "step1_vram": False}

    def _wrapped_step(self, model, inputs, num_items_in_batch=None):
        if not logged["gc"]:
            logged["gc"] = True
            stats = audit_gradient_checkpointing(model)
            has_offload = "activation_offloading" in GRPOConfig.__dataclass_fields__
            logger.info(
                "Step-1 GC audit: %s | args.gradient_checkpointing=%s | GRPOConfig.activation_offloading_supported=%s",
                stats,
                getattr(self.args, "gradient_checkpointing", None),
                has_offload,
            )
        out = orig_step(self, model, inputs, num_items_in_batch)
        if not logged["step1_vram"] and getattr(self.state, "global_step", 0) >= 1 and torch.cuda.is_available():
            logged["step1_vram"] = True
            alloc = torch.cuda.max_memory_allocated() / (1024**3)
            resv = torch.cuda.max_memory_reserved() / (1024**3)
            logger.info("Step-1 peak VRAM: allocated=%.2f GiB reserved=%.2f GiB", alloc, resv)
        return out

    DistributedAsyncEnvironmentalGRPOTrainer.training_step = _wrapped_step


if HALO_AVAILABLE:
    from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
    from scripts.training.grpo.environmental import main  # noqa: E402

    register_appworld_ul_environments()
    _install_step1_gc_diagnostic()
else:  # pragma: no cover - host outside Halo Docker image
    with_distributed_teardown = None
    main = None

if __name__ == "__main__":
    if not HALO_AVAILABLE or with_distributed_teardown is None or main is None:
        raise RuntimeError(
            "train_grpo_wrapper.py must be launched inside the Halo 1.3.0 runtime image (torch/halo unavailable)."
        )
    with_distributed_teardown(main)()
