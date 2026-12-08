"""SFT export rebalancing: no domain may exceed its share of rows, and normal rows go first."""

from __future__ import annotations

import io
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from projects.appworld_ul.scaffold.protocol import _FENCED_CODE_RE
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


def test_strict_platinum_rejects_every_defect_and_passes_clean_rollout(tmp_path: Path) -> None:
    ns_default = format_sft.parse_args(["--input-jsonl", "in.jsonl", "--output-jsonl", "out.jsonl"])
    assert ns_default.strict_platinum is False

    clean_msgs = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "Check my orders."},
        {
            "role": "assistant",
            "content": (
                "<think>Login and store token in a variable, then paginate with page_limit=10.</think>\n"
                "Logging in.\n```python\ntok = apis.shop.login(username='u', password='p')['access_token']\n"
                "print(apis.shop.list_orders(access_token=tok, page_index=0, page_limit=20))\n```"
            ),
        },
        {"role": "user", "content": "Observation:\n{'items': [], 'has_more': False}"},
        {
            "role": "assistant",
            "content": "<think>Done.</think>\nFinished.\n```python\napis.supervisor.complete_task(status='success')\n```",
        },
    ]
    assert format_sft.check_strict_platinum(clean_msgs) is None

    def _with_asst(content: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "Do task."},
            {"role": "assistant", "content": content},
        ]

    # (a) Hardcoded token literals (eyJ... and tok_...)
    assert format_sft.check_strict_platinum(
        _with_asst("<think>ok</think>\nCall.\n```python\ntok = 'eyJhbGciOiJIUzI1NiJ9.abc'\n```")
    ) == "strict_platinum:hardcoded_token"
    assert format_sft.check_strict_platinum(
        _with_asst('<think>ok</think>\nCall.\n```python\ntok = "tok_shop_1234abcd"\n```')
    ) == "strict_platinum:hardcoded_token"
    # Short non-token literal (<12 chars) is NOT flagged.
    assert format_sft.check_strict_platinum(
        _with_asst('<think>ok</think>\nCall.\n```python\nk = "tok_short"\n```')
    ) is None

    # (b) page_limit / pageLimit > 20 in assistant code (<=20 passes; >20 fails)
    assert format_sft.check_strict_platinum(
        _with_asst("<think>ok</think>\nCall.\n```python\napis.shop.list(page_limit=21)\n```")
    ) == "strict_platinum:page_limit_gt_20"
    assert format_sft.check_strict_platinum(
        _with_asst("<think>ok</think>\nCall.\n```python\napis.shop.list(pageLimit = 100)\n```")
    ) == "strict_platinum:page_limit_gt_20"
    # Mentioning page_limit=50 only inside <think> (not code) does not false-positive.
    assert format_sft.check_strict_platinum(
        _with_asst("<think>Never pass page_limit=50.</think>\nCall.\n```python\napis.shop.list(page_limit=10)\n```")
    ) is None

    # (c) ANY forbidden error marker in user/observation turns
    for marker in (
        "HTTP 401 Unauthorized",
        "HTTP 422 Unprocessable",
        "Traceback (most recent call last):",
        "ExecutionError: boom",
        "SecurityError: import os forbidden",
        "ERR_UNAUTHORIZED",
        "ERR_INVALID_PARAM",
        "ERR_EXTRA_PARAM",
        "ERR_SCHEMA_VALIDATION",
    ):
        bad_obs = [
            *clean_msgs[:3],
            {"role": "user", "content": f"Observation:\n{marker}"},
            clean_msgs[4],
        ]
        assert format_sft.check_strict_platinum(bad_obs) == "strict_platinum:observation_error", marker

    # (d) unbalanced <think>, zero-code turn, and [THINK] leak
    assert format_sft.check_strict_platinum(
        _with_asst("<think>unclosed\n```python\nprint(1)\n```")
    ) == "strict_platinum:unbalanced_think"
    assert format_sft.check_strict_platinum(
        _with_asst("<think>ok</think>\nNo code here.")
    ) == "strict_platinum:zero_code_turn"
    assert format_sft.check_strict_platinum(
        _with_asst("[THINK]leaked bracket[/THINK]\nGo.\n```python\nprint(1)\n```")
    ) == "strict_platinum:bracket_think_leak"

    # (e) verbose <think>: single > 1800 chars, or avg > 850 chars/turn
    assert format_sft.check_strict_platinum(
        _with_asst(f"<think>{'a' * 1801}</think>\nGo.\n```python\nprint(1)\n```")
    ) == "strict_platinum:verbose_think_single"
    avg_verbose = [
        {"role": "user", "content": "Task."},
        {"role": "assistant", "content": f"<think>{'a' * 900}</think>\nGo.\n```python\nprint(1)\n```"},
        {"role": "user", "content": "Observation:\n1"},
        {"role": "assistant", "content": f"<think>{'b' * 900}</think>\nDone.\n```python\nprint(2)\n```"},
    ]
    assert format_sft.check_strict_platinum(avg_verbose) == "strict_platinum:verbose_think_avg"
    # Boundary: single == 1800 across 3 turns (avg 600 <= 850) passes!
    boundary_ok = [
        {"role": "user", "content": "Task."},
        {"role": "assistant", "content": f"<think>{'a' * 1800}</think>\nGo.\n```python\nprint(1)\n```"},
        {"role": "user", "content": "Observation:\n1"},
        {"role": "assistant", "content": "<think>ok</think>\nGo.\n```python\nprint(2)\n```"},
        {"role": "user", "content": "Observation:\n2"},
        {"role": "assistant", "content": "<think>ok</think>\nDone.\n```python\nprint(3)\n```"},
    ]
    assert format_sft.check_strict_platinum(boundary_ok) is None

    # End-to-end CLI: default keeps noisy rows; --strict-platinum drops with exact per-reason counts.
    rows = [
        {"task_id": "t_clean", "world_id": "d1_w1", "category": "underspecified", "messages": clean_msgs},
        {
            "task_id": "t_tok",
            "world_id": "d2_w2",
            "category": "underspecified",
            "messages": _with_asst('<think>ok</think>\nCall.\n```python\ntok = "tok_shop_1234abcd"\n```'),
        },
        {
            "task_id": "t_plim",
            "world_id": "d3_w3",
            "category": "underspecified",
            "messages": _with_asst("<think>ok</think>\nCall.\n```python\napis.shop.list(page_limit=50)\n```"),
        },
        {
            "task_id": "t_422",
            "world_id": "d4_w4",
            "category": "underspecified",
            "messages": [*clean_msgs[:3], {"role": "user", "content": "Observation:\nHTTP 422 invalid"}],
        },
        {
            "task_id": "t_bracket",
            "world_id": "d5_w5",
            "category": "underspecified",
            "messages": _with_asst("[THINK]leak[/THINK]\nGo.\n```python\nprint(1)\n```"),
        },
        {
            "task_id": "t_verbose",
            "world_id": "d6_w6",
            "category": "underspecified",
            "messages": _with_asst(f"<think>{'x' * 1850}</think>\nGo.\n```python\nprint(1)\n```"),
        },
    ]
    in_path = tmp_path / "plat_in.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Backward compatibility: without --strict-platinum, all 6 rows pass.
    out_legacy = tmp_path / "legacy.jsonl"
    with patch("sys.stdout", io.StringIO()):
        assert format_sft.main(["--input-jsonl", str(in_path), "--output-jsonl", str(out_legacy), "--max-normal-ratio", "1.0"]) == 0
    assert len(out_legacy.read_text(encoding="utf-8").splitlines()) == 6

    # With --strict-platinum: only t_clean survives, and every reason is counted in summary.
    out_plat = tmp_path / "plat.jsonl"
    sum_plat = tmp_path / "plat_summary.json"
    with patch("sys.stdout", io.StringIO()):
        assert format_sft.main([
            "--input-jsonl", str(in_path),
            "--output-jsonl", str(out_plat),
            "--max-normal-ratio", "1.0",
            "--strict-platinum",
            "--summary-out", str(sum_plat),
        ]) == 0
    assert len(out_plat.read_text(encoding="utf-8").splitlines()) == 1
    summary = json.loads(sum_plat.read_text(encoding="utf-8"))
    dropped = summary["dropped_reasons"]
    assert dropped["ul:strict_platinum:hardcoded_token"] == 1
    assert dropped["ul:strict_platinum:page_limit_gt_20"] == 1
    assert dropped["ul:strict_platinum:observation_error"] == 1
    assert dropped["ul:strict_platinum:bracket_think_leak"] == 1
    assert dropped["ul:strict_platinum:verbose_think_single"] == 1


def test_compositional_cap_preserves_causal_two_round_over_multi_gap() -> None:
    rows = (
        [{"task_id": f"w1__coh_{i:02d}_causa", "world_id": "d1_w1", "category": "compositional"} for i in range(4)]
        + [{"task_id": f"w1__coh_{i + 10:02d}_multi", "world_id": "d1_w1", "category": "compositional"} for i in range(8)]
        + [{"task_id": f"u{i}", "world_id": "d2_w2", "category": "underspecified"} for i in range(12)]
    )
    kept, dropped = format_sft._cap_category_ratios(rows, max_category_ratios={"compositional": 0.25}, seed=42)
    comp_ids = [r["task_id"] for r in kept if r["category"] == "compositional"]
    # limit = floor((0.25 / 0.75) * 12) = 4 -> ALL 4 causal_two_round rows preserved!
    assert len(comp_ids) == 4
    assert all("_causa" in tid for tid in comp_ids)
    assert dropped == {"compositional": 8}


def test_strict_platinum_obs_error_scoped_to_observation_turns_and_reuses_fenced_re() -> None:
    # format_sft reuses _FENCED_CODE_RE from scaffold/protocol.py (no duplicate regex).
    assert not hasattr(format_sft, "_CODE_BLOCK_RE")
    assert format_sft._FENCED_CODE_RE is _FENCED_CODE_RE

    # User Turn 1 mentioning HTTP 401 / Traceback in plain task text MUST NOT false-positive.
    turn1_mentions_error = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "Find my note about the HTTP 401 Traceback from yesterday and archive it."},
        {"role": "assistant", "content": "<think>Inspect notes.</think>\nChecking.\n```python\nprint(1)\n```"},
        {"role": "user", "content": "Observation:\n1"},
        {"role": "assistant", "content": "<think>Done.</think>\nDone.\n```python\napis.supervisor.complete_task()\n```"},
    ]
    assert format_sft.check_strict_platinum(turn1_mentions_error) is None

    # Observation turn containing HTTP 401 IS rejected.
    obs_error = [
        *turn1_mentions_error[:3],
        {"role": "user", "content": "Observation:\nHTTP 401 Unauthorized"},
        turn1_mentions_error[4],
    ]
    assert format_sft.check_strict_platinum(obs_error) == "strict_platinum:observation_error"
