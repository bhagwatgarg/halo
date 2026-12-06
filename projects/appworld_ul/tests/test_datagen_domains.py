"""Training domains and world features: everyday personal domains, balanced, with delete endpoints."""

from __future__ import annotations

from collections import Counter

from projects.appworld_ul.compiler.schema import EndpointIR
from projects.appworld_ul.datagen.allocation import (
    Allocator,
    load_allocation_targets,
    pick_domain,
)
from projects.appworld_ul.datagen.personas import PERSONAL_DOMAIN_CATS
from projects.appworld_ul.datagen.world_gen import get_domains, missing_feature_issues
from projects.appworld_ul.tests.test_v83_clean_datagen_and_rl import _build_world


def test_training_domains_are_personal_and_balanced_per_domain() -> None:
    domains = get_domains("train")
    assert {str(d["category"]) for d in domains} <= PERSONAL_DOMAIN_CATS
    assert sum(d["category"] == "personal_apps" for d in domains) >= 15
    alloc = Allocator(load_allocation_targets())
    picks = []
    for i in range(60):
        dom = pick_domain(alloc, domains, i)
        alloc.record_pass("domain_category", str(dom["category"]))
        alloc.record_pass("domain", str(dom["domain_id"]), within=str(dom["category"]))
        picks.append(dom)
    cats = Counter(str(d["category"]) for d in picks)
    assert 0.55 <= cats["personal_apps"] / len(picks) <= 0.75
    assert max(Counter(d["domain_id"] for d in picks).values()) / len(picks) <= 0.08


def test_world_feature_check_requires_a_delete_endpoint() -> None:
    world = _build_world()
    assert any("MISSING_DELETE_ENDPOINT" in i for i in missing_feature_issues(world, {"require_delete_endpoint": True}))
    app = world.apps[0]
    with_delete = app.model_copy(update={"endpoints": [*app.endpoints, EndpointIR(name="delete_pass", kind="delete", table="passes")]})
    assert missing_feature_issues(world.model_copy(update={"apps": [with_delete]}), {"require_delete_endpoint": True}) == []

