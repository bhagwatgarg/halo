"""SFT export rebalancing: no domain may exceed its share of rows, and normal rows go first."""

from __future__ import annotations

import io
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from projects.appworld_ul.scripts import format_sft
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


def test_normalize_conversation_rejects_zero_code_bad_think_and_no_valid_obs_for_ul_only() -> None:
    user_turn = {"role": "user", "content": "Check order 42."}
    good_code = {"role": "assistant", "content": "[THINK]plan[/THINK]\nChecking.\n```python\nprint(1)\n```"}
    bad_cases = [
        ("zero_code", [user_turn, {"role": "assistant", "content": "I will check that right away."}]),
        ("empty_vis_angle", [user_turn, {"role": "assistant", "content": "<think>only thoughts</think>"}]),
        ("empty_vis_bracket", [user_turn, {"role": "assistant", "content": "[THINK]only thoughts[/THINK]"}]),
        ("unclosed_angle", [user_turn, {"role": "assistant", "content": "<think>truncated"}]),
        ("unclosed_bracket", [user_turn, {"role": "assistant", "content": "[THINK]truncated"}]),
        ("orphan_close_angle", [user_turn, {"role": "assistant", "content": "x</think>\n```python\nprint(1)\n```"}]),
        ("orphan_close_bracket", [user_turn, {"role": "assistant", "content": "x[/THINK]\n```python\nprint(1)\n```"}]),
        (
            "no_valid_obs",
            [
                user_turn,
                good_code,
                {"role": "user", "content": "Observation:\nNo valid ```python ... ``` code block found in your response."},
            ],
        ),
    ]
    for label, msgs in bad_cases:
        norm_ul, err_ul = format_sft.normalize_conversation(msgs, max_code_blocks_per_turn=1)
        assert norm_ul is None and err_ul is not None, label
        norm_replay, err_replay = format_sft.normalize_conversation(msgs, max_code_blocks_per_turn=None)
        assert norm_replay is not None and err_replay is None, label

    norm_ok, err_ok = format_sft.normalize_conversation([user_turn, good_code], max_code_blocks_per_turn=1)
    assert norm_ok is not None and err_ok is None


def test_category_ratio_caps_hold_jointly_across_multiple_categories(tmp_path: Path) -> None:
    rows = (
        [_row(i, f"d{i}", "normal") for i in range(40)]
        + [_row(100 + i, f"d{i}", "compositional") for i in range(40)]
        + [_row(200 + i, f"d{i}", "underspecified") for i in range(20)]
    )
    kept, dropped = format_sft._cap_category_ratios(
        rows,
        max_category_ratios={"normal": 0.30, "compositional": 0.25},
        seed=42,
    )
    counts = Counter(r["category"] for r in kept)
    assert counts["normal"] / len(kept) <= 0.30 + 1e-9
    assert counts["compositional"] / len(kept) <= 0.25 + 1e-9
    assert counts["underspecified"] == 20
    assert sum(dropped.values()) == len(rows) - len(kept)

    # Also verify CLI --max-category-ratio end-to-end
    in_path = tmp_path / "ul.jsonl"
    out_path = tmp_path / "out.jsonl"
    summary_path = tmp_path / "summary.json"
    msgs = [
        {"role": "user", "content": "Do task."},
        {"role": "assistant", "content": "```python\nprint(1)\n```"},
    ]
    in_path.write_text("\n".join(json.dumps({**r, "messages": msgs}) for r in rows) + "\n", encoding="utf-8")
    with patch("sys.stdout", io.StringIO()):
        rc = format_sft.main(
            [
                "--input-jsonl",
                str(in_path),
                "--output-jsonl",
                str(out_path),
                "--max-normal-ratio",
                "0.30",
                "--max-category-ratio",
                "compositional=0.25",
                "--summary-out",
                str(summary_path),
            ]
        )
    assert rc == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    by_cat = summary["train_by_category"]
    total = summary["train_ul_rows"]
    assert by_cat["normal"] / total <= 0.30 + 1e-9
    assert by_cat["compositional"] / total <= 0.25 + 1e-9
    assert summary["dropped_reasons"]["compositional_ratio_cap"] > 0
