"""SFT export rebalancing: no domain may exceed its share of rows, and normal rows go first."""

from __future__ import annotations

from collections import Counter

from projects.appworld_ul.scripts.format_sft import _cap_domain_ratio, _domain_of


def _row(i: int, domain: str, category: str) -> dict[str, str]:
    return {"task_id": f"t{i}", "world_id": f"{domain}_w{100 + i % 3}", "category": category}


def test_domain_of_strips_the_world_seed() -> None:
    assert _domain_of("music_playlists_podcast_queue_w2733") == "music_playlists_podcast_queue"
    assert _domain_of("no_seed_here") == "no_seed_here"


def test_domain_cap_trims_the_largest_domain_normal_rows_first() -> None:
    rows = [_row(i, "courier", "normal" if i < 20 else "confirmation") for i in range(40)]
    rows += [_row(100 + i, f"d{i}", "underspecified") for i in range(30)]
    kept, dropped = _cap_domain_ratio(rows, max_domain_ratio=0.10, seed=1)
    courier = [r for r in kept if r["world_id"].startswith("courier_")]
    assert len(courier) <= 0.10 * len(kept) + 1e-9 and dropped == len(rows) - len(kept)
    assert Counter(r["category"] for r in courier) == {"confirmation": len(courier)}
    assert _cap_domain_ratio(rows, max_domain_ratio=1.0, seed=1) == (rows, 0)
