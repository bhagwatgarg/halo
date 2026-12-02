"""Clean-room IP-safe synthetic multi-app world and task generator package."""

from projects.appworld_ul.synthetic.apps import APP_BUILDERS, APP_DESCRIPTIONS, APPWORLD_RESERVED_APPS
from projects.appworld_ul.synthetic.generator import (
    ALL_TASK_FAMILIES,
    SyntheticTaskSpec,
    build_synthetic_world,
    export_halo_grpo_jsonl,
    generate_synthetic_dataset,
    verify_zero_appworld_overlap,
)
from projects.appworld_ul.synthetic.world import DBAssertion, SyntheticCodeWorld

__all__ = [
    "ALL_TASK_FAMILIES",
    "APPWORLD_RESERVED_APPS",
    "APP_BUILDERS",
    "APP_DESCRIPTIONS",
    "DBAssertion",
    "SyntheticCodeWorld",
    "SyntheticTaskSpec",
    "build_synthetic_world",
    "export_halo_grpo_jsonl",
    "generate_synthetic_dataset",
    "verify_zero_appworld_overlap",
]
