#!/usr/bin/env python
"""Halo 1.3.0 Environmental GRPO wrapper registering ``appworld_ul_synthetic`` before launching training."""

from halo.entrypoints.script import with_distributed_teardown
from projects.appworld_ul.halo_env import register_appworld_ul_environments
from scripts.training.grpo.environmental import main

register_appworld_ul_environments()

if __name__ == "__main__":
    with_distributed_teardown(main)()
