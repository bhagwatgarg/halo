"""The training-mix build: only clean rows enter, eval overlap stops it, replay sampling is fixed by its seed."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml
from datasets import load_dataset

from projects.appworld_ul.scaffold import protocol
from projects.appworld_ul.scripts import build_dataset_all, build_train_mix, review_dataset

_EVAL_PROMPT = "please tell me how many songs across my spotify song and album libraries came out last year"


def test_regrade_diagnostics_keep_file_content_exact() -> None:
    mismatch = {"column": "content", "actual": "a,b\n", "expected": "a,b"}
    row = {"env_eval": {"failed_details": [mismatch]}}
    assert build_train_mix._env_passes_now(row, "2025-01-01T00:00:00Z")

    mismatch["kind"] = "file_content"
    assert not build_train_mix._env_passes_now(row, "2025-01-01T00:00:00Z")


def _messages(prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": prompt},
        {
            "role": "assistant",
            "content": "<think>look</think>Checking.\n```python\nprint(apis.notes.list_notes())\n```",
        },
        {"role": "user", "content": "Observation:\n[]"},
        {"role": "assistant", "content": "Done.\n```python\napis.supervisor.complete_task(status='success')\n```"},
    ]


def _row(
    task: str, world: str, *, clean: bool, passing: bool, prompt: str = "archive my old grocery note"
) -> dict[str, Any]:
    return {
        "task_id": task,
        "world_id": world,
        "scenario_id": world,
        "category": "normal",
        "archetype": "W4",
        "i_tgc": 1.0 if passing else 0.0,
        "tgc": 1.0 if passing else 0.0,
        "collateral": 0,
        "prohibited_asks": 0,
        "decision_episode_gate": {"verdict": "pass"},
        "hygiene": {"hygiene_clean": clean},
        "env_eval": {"passed": passing, "failed_details": [], "collateral_mutations": []},
        "messages": _messages(prompt),
    }


def _write_run(root: Path, seed: int, rows: list[dict[str, Any]]) -> None:
    (root / "gen").mkdir(parents=True)
    (root / "rollout").mkdir()
    spec = json.dumps({"world_ir": {"world_now": "2025-01-01T09:00:00+01:00"}})
    (root / "gen/train.jsonl").write_text(
        "".join(
            json.dumps({"task_id": r["task_id"], "world_id": r["world_id"], "spec_json": spec}) + "\n" for r in rows
        )
    )
    (root / "rollout/results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _config(tmp: Path, runs: list[tuple[str, int, list[dict[str, Any]]]], fraction: float = 0.0) -> Path:
    eval_path = tmp / "eval.jsonl"
    eval_path.write_text(json.dumps({"task_id": "aw_1", "perturbed_prompt": _EVAL_PROMPT}) + "\n")
    cfg_runs = []
    for name, seed, rows in runs:
        _write_run(tmp / name, seed, rows)
        cfg_runs.append({"name": name, "out": str(tmp / name), "commit": "HEAD", "seed": seed, "num_worlds": 3})
    cfg = {
        "runs": cfg_runs,
        "default_mix": "test",
        "mixes": {"test": {"runs": [name for name, _, _ in runs], "replay_fraction": fraction}},
        "replay": {
            "dataset": "org/chat",
            "url": "https://example.org/chat",
            "split": "train",
            "revision": "abc",
            "license": "mit",
            "seed": 42,
        },
        "function_calling": {
            "dataset": "org/functions",
            "url": "https://example.org/functions",
            "config": "calls",
            "split": "train",
            "revision": "def",
            "license": "apache-2.0",
            "seed": 11,
        },
        "max_normal_ratio": 1.0,
        "length_limit": {"sft_recipe": "unused.yaml", "tokenizer_revision": "r", "max_tokens": 100_000},
        "eval_jsonl": [str(eval_path)],
    }
    path = tmp / "runs.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


class _CharTokenizer:
    """One token per character of the rendered conversation."""

    def apply_chat_template(
        self, messages: list[dict[str, Any]], tokenize: bool = True, tools: list | None = None
    ) -> list[int]:
        return [0] * (sum(len(m["content"]) for m in messages) + len(json.dumps(tools) if tools else ""))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [0] * len(text)


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_train_mix, "generator_hash", lambda commit: f"hash-of-{commit}")
    monkeypatch.setattr(build_train_mix, "load_chat_tokenizer", lambda limit: _CharTokenizer())


def _train_rows(out: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (out / build_train_mix.TRAIN_FILE).read_text().splitlines()]


def test_only_clean_rows_enter_the_mix(tmp_path: Path) -> None:
    rows = [
        _row("t_clean", "home_w100", clean=True, passing=True),
        _row("t_review", "home_w100", clean=False, passing=True),
        _row("t_failed", "home_w201", clean=True, passing=False),
    ]
    cfg = _config(tmp_path, [("run_a", 100, rows)])
    build_train_mix.main(["--config", str(cfg), "--out", str(tmp_path / "mix")])
    assert [r["task_id"] for r in _train_rows(tmp_path / "mix")] == ["t_clean"]
    manifest = json.loads((tmp_path / "mix" / build_train_mix.MANIFEST_FILE).read_text())
    assert manifest["runs"][0]["counts"] == {"episodes": 3, "passing": 2, "clean": 1, "review_dropped": 1}


def test_a_row_sharing_eight_words_with_an_eval_prompt_stops_the_build(tmp_path: Path) -> None:
    leaky = _row("t_leak", "home_w100", clean=True, passing=True, prompt=f"hey {_EVAL_PROMPT} thanks")
    cfg = _config(tmp_path, [("run_a", 100, [leaky, _row("t_ok", "home_w201", clean=True, passing=True)])])
    with pytest.raises(SystemExit, match="overlap the eval sets"):
        build_train_mix.main(["--config", str(cfg), "--out", str(tmp_path / "mix")])
    assert not (tmp_path / "mix" / build_train_mix.TRAIN_FILE).exists()


def test_two_runs_sharing_a_world_seed_are_refused(tmp_path: Path) -> None:
    cfg = _config(
        tmp_path,
        [
            ("run_a", 100, [_row("t1", "home_w100", clean=True, passing=True)]),
            ("run_b", 100, [_row("t2", "shop_w100", clean=True, passing=True)]),
        ],
    )
    with pytest.raises(SystemExit, match="world seed 100"):
        build_train_mix.main(["--config", str(cfg), "--out", str(tmp_path / "mix")])


def test_replay_sampling_is_fixed_by_its_seed() -> None:
    first = build_train_mix.sample_replay_indices(10_000, 50, seed=42)
    assert first == build_train_mix.sample_replay_indices(10_000, 50, seed=42)
    assert first == sorted(set(first)) and len(first) == 50
    assert first != build_train_mix.sample_replay_indices(10_000, 50, seed=43)


def _hermes(calls: str, results: str, *, extra_turns: tuple[dict[str, str], ...] = ()) -> dict[str, Any]:
    tools = [
        {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}} for n in ("weather", "time")
    ]
    return {
        "id": "h1",
        "tools": json.dumps(tools),
        "conversations": [
            {"from": "system", "value": "You are a function calling AI model. <tools>[...]</tools> Use <tool_call>."},
            {"from": "human", "value": "Weather and time in Seoul?"},
            {"from": "gpt", "value": calls},
            {"from": "tool", "value": results},
            *extra_turns,
        ],
    }


_TWO_CALLS = (
    '<tool_call>\n{"name": "weather", "arguments": {"city": "Seoul"}}\n</tool_call>\n'
    '<tool_call>\n{"name": "time", "arguments": {"city": "Seoul"}}\n</tool_call>'
)
_TWO_RESULTS = (
    '<tool_response>\n{"name": "weather", "content": {"celsius": 12}}\n</tool_response>\n'
    '<tool_response>\n{"name": "time", "content": "09:00"}\n</tool_response>'
)
_ANSWER = ({"from": "gpt", "value": "It is 12 degrees at 09:00."},)


def test_hermes_rows_become_native_tool_calls_with_one_result_per_call() -> None:
    row = build_train_mix.hermes_to_native(_hermes(_TWO_CALLS, _TWO_RESULTS, extra_turns=_ANSWER))
    assert row is not None
    assert [m["role"] for m in row["messages"]] == ["user", "assistant", "tool", "tool", "assistant"]
    calls = row["messages"][1]["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["weather", "time"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Seoul"}
    assert row["messages"][1]["content"] == ""
    assert [(m["tool_call_id"], m["content"]) for m in row["messages"][2:4]] == [
        (calls[0]["id"], '{"celsius": 12}'),
        (calls[1]["id"], "09:00"),
    ]
    assert isinstance(row["tools"], str) and [t["function"]["name"] for t in json.loads(row["tools"])] == [
        "weather",
        "time",
    ]


@pytest.mark.parametrize(
    ("calls", "results", "extra"),
    [
        (_TWO_CALLS, _TWO_RESULTS, ()),  # ends on a tool result: no final answer to train
        (_TWO_CALLS, _TWO_RESULTS.split("\n<tool_response>")[0], _ANSWER),  # one call left unanswered
        (_TWO_CALLS.replace('"time"', '"missing"'), _TWO_RESULTS, _ANSWER),  # undeclared tool
        (_TWO_CALLS.replace('{"city"', "{'city'"), _TWO_RESULTS, _ANSWER),  # not JSON
        (_TWO_CALLS.replace("</tool_call>", "", 1), _TWO_RESULTS, _ANSWER),  # unbalanced tag
        (_TWO_CALLS, _TWO_RESULTS.replace('"name": "time"', '"name": "weather"'), _ANSWER),  # result for another call
    ],
    ids=["no_final_answer", "unanswered_call", "undeclared_tool", "not_json", "unbalanced_tag", "mismatched_result"],
)
def test_hermes_rows_that_would_train_a_broken_call_are_refused(calls: str, results: str, extra) -> None:
    assert build_train_mix.hermes_to_native(_hermes(calls, results, extra_turns=extra)) is None


def test_function_calling_rows_are_a_seeded_permutation_within_the_length(monkeypatch: pytest.MonkeyPatch) -> None:
    good = [{**_hermes(_TWO_CALLS, _TWO_RESULTS, extra_turns=_ANSWER), "id": f"g{i}"} for i in range(40)]
    broken = [{**_hermes(_TWO_CALLS, _TWO_RESULTS), "id": f"b{i}"} for i in range(40)]
    monkeypatch.setattr(build_train_mix, "_load_pinned", lambda source: good + broken)
    source = {"dataset": "org/functions", "seed": 11}
    rows, rejected = build_train_mix.fetch_function_calling(source, 10, _CharTokenizer(), 10_000)
    again, _ = build_train_mix.fetch_function_calling(source, 10, _CharTokenizer(), 10_000)
    ids = [r["id"] for r in rows]
    assert ids == [r["id"] for r in again] and len(set(ids)) == 10 and all(i.startswith("g") for i in ids)
    assert ids != sorted(ids, key=lambda i: int(i[1:]))
    assert set(rejected) == {"malformed"}
    with pytest.raises(SystemExit, match="usable rows"):
        build_train_mix.fetch_function_calling(source, 41, _CharTokenizer(), 10_000)


def test_a_function_calling_mix_records_its_source_and_keeps_its_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = [{**_hermes(_TWO_CALLS, _TWO_RESULTS, extra_turns=_ANSWER), "id": f"g{i}"} for i in range(50)]
    monkeypatch.setattr(build_train_mix, "_load_pinned", lambda source: pool)
    rows = [
        _row(f"t{k}", f"home_w{100 + 101 * (k % 3)}", clean=True, passing=True, prompt=f"task number {k}")
        for k in range(13)
    ]
    path = _config(tmp_path, [("run_a", 100, rows)])
    cfg = yaml.safe_load(path.read_text())
    cfg["mixes"]["test"]["function_calling_fraction"] = 0.35
    path.write_text(yaml.safe_dump(cfg))
    build_train_mix.main(["--config", str(path), "--out", str(tmp_path / "mix")])
    sources = Counter(r["source"] for r in _train_rows(tmp_path / "mix"))
    assert sources == {"appworld_ul": 13, "org/functions": 7}
    manifest = json.loads((tmp_path / "mix" / build_train_mix.MANIFEST_FILE).read_text())
    assert manifest["mix"] == "test"
    assert {k: manifest["function_calling"][k] for k in ("license", "revision", "fraction")} == {
        "license": "apache-2.0",
        "revision": "def",
        "fraction": 0.35,
    }
    card = (tmp_path / "mix" / "README.md").read_text()
    assert "APACHE-2.0 license" in card and "revision `def`" in card
    loaded = load_dataset(
        "json", data_files=str(tmp_path / "mix" / build_train_mix.TRAIN_FILE), split="train", chunksize=1024
    )
    assert len(loaded) == 20
    plain = next(row for row in loaded if row["source"] == "appworld_ul")
    native = next(row for row in loaded if row["source"] == "org/functions")
    assert plain["tools"] is None and plain["id"] is None
    assert all(message["tool_calls"] is None and message["tool_call_id"] is None for message in plain["messages"])
    assert isinstance(native["tools"], str) and len(json.loads(native["tools"])) == 2
    call = native["messages"][1]["tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == {"city": "Seoul"}
    assert native["messages"][2]["tool_call_id"] == call["id"]


def test_a_mix_without_function_calling_records_none(tmp_path: Path) -> None:
    cfg = _config(tmp_path, [("run_a", 100, [_row("t1", "home_w100", clean=True, passing=True)])])
    build_train_mix.main(["--config", str(cfg), "--out", str(tmp_path / "mix")])
    manifest = json.loads((tmp_path / "mix" / build_train_mix.MANIFEST_FILE).read_text())
    assert "function_calling" not in manifest and "function_calling" not in manifest["stages"]
    assert "function calling" not in (tmp_path / "mix" / "README.md").read_text().lower()


def test_each_mix_keeps_its_own_runs_and_shares() -> None:
    cfg = yaml.safe_load(build_train_mix._DEFAULT_CONFIG.read_text())
    published = {name: cfg["mixes"][name] for name in ("hub_a785c784", "hub_28550d17")}
    assert all(m["replay_fraction"] == 0.25 and "function_calling_fraction" not in m for m in published.values())
    name, runs, replay, fc = build_train_mix.resolve_mix(cfg, "v3")
    assert (name, replay["fraction"], fc["fraction"]) == ("v3", 0.20, 0.15)
    assert [r["name"] for r in runs] == [
        "sft_final_7b969fe4_answer_format",
        "batch4_answer_format",
        "sft_question_60000",
    ]
    with pytest.raises(SystemExit, match="not in the config"):
        build_train_mix.resolve_mix(cfg, "missing")


def test_the_mix_is_byte_identical_across_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = [
        {
            "id": f"chat{i}",
            "messages": [{"role": "user", "content": f"hi {i}"}, {"role": "assistant", "content": f"hello {i}"}],
        }
        for i in range(500)
    ]

    def _fetch(replay: dict[str, Any], count: int) -> list[dict[str, Any]]:
        return [pool[i] for i in build_train_mix.sample_replay_indices(len(pool), count, int(replay["seed"]))]

    monkeypatch.setattr(build_train_mix, "fetch_replay", _fetch)
    rows = [
        _row(f"t{k}", f"home_w{100 + 101 * (k % 3)}", clean=True, passing=True, prompt=f"task number {k}")
        for k in range(9)
    ]
    cfg = _config(tmp_path, [("run_a", 100, rows)], fraction=0.25)
    digests = []
    for out in ("mix1", "mix2"):
        build_train_mix.main(["--config", str(cfg), "--out", str(tmp_path / out)])
        digests.append(hashlib.sha256((tmp_path / out / build_train_mix.TRAIN_FILE).read_bytes()).hexdigest())
    assert digests[0] == digests[1]
    sources = [r["source"] for r in _train_rows(tmp_path / "mix1")]
    assert sources.count("org/chat") == 3 and sources.count("appworld_ul") == 9


def test_review_sample_is_seeded_and_keeps_the_extremes() -> None:
    infos = [{"source": "synthetic", "category": c, "agent_turns": t} for t, c in enumerate(["a", "b"] * 20)]
    infos += [{"source": "UltraChat", "category": "general_replay", "agent_turns": 1}] * 10
    picked = review_dataset.pick_samples(infos, seed=7)
    assert picked == review_dataset.pick_samples(infos, seed=7)
    turns = [infos[i]["agent_turns"] for i in picked if infos[i]["source"] == "synthetic"]
    assert {0, 1, 37, 38, 39} <= set(turns)
    assert sum(infos[i]["source"] == "UltraChat" for i in picked) == 3


def test_the_top_level_plan_skips_built_runs(tmp_path: Path) -> None:
    cfg = yaml.safe_load(
        _config(tmp_path, [("built", 100, [_row("t1", "home_w100", clean=True, passing=True)])]).read_text()
    )
    cfg["runs"].append(
        {
            "name": "fresh",
            "out": str(tmp_path / "fresh"),
            "seed": 900,
            "num_worlds": 10,
            "tasks_per_world": 10,
            "max_cost_usd": 5.0,
        }
    )
    cfg["estimated_usd_per_world"] = 0.33
    cfg["runs"].append({**cfg["runs"][-1], "name": "rerun", "out": str(tmp_path / "rerun"), "from_tasks": "fresh"})
    cfg["runs"].append({**cfg["runs"][-1], "name": "unused", "out": str(tmp_path / "unused")})
    cfg["mixes"]["test"]["runs"] = ["built", "rerun"]
    steps, estimate, cap = build_dataset_all.plan_steps(cfg, tmp_path / "runs.yaml", "test", tmp_path / "mix")
    assert steps[0][1] == [] and "build_sft_data.sh" in steps[1][1][1] and "--from-tasks" not in steps[1][1]
    assert steps[2][1][-2:] == ["--from-tasks", str(tmp_path / "fresh")]
    assert "--mix" in steps[3][1] and len(steps) == 5
    assert (round(estimate, 2), cap) == (6.6, 10.0)


def test_rows_longer_than_max_tokens_are_dropped_and_recorded(tmp_path: Path) -> None:
    short = _row("t_short", "home_w100", clean=True, passing=True)
    fits = sum(len(m["content"]) for m in short["messages"])
    long_row = _row("t_long", "home_w201", clean=True, passing=True, prompt="x" * 50)
    cfg = _config(tmp_path, [("run_a", 100, [short, long_row])])
    build_train_mix.main(["--config", str(cfg), "--out", str(tmp_path / "mix"), "--max-tokens", str(fits)])
    assert [r["task_id"] for r in _train_rows(tmp_path / "mix")] == ["t_short"]
    rule = json.loads((tmp_path / "mix" / build_train_mix.MANIFEST_FILE).read_text())["length_rule"]
    assert rule["max_tokens"] == fits and [d["id"] for d in rule["dropped_synthetic"]] == ["t_long"]


def test_token_weights_count_assistant_parts_and_long_rows() -> None:
    def _chat(category: str, think: str, code: str, reply: str) -> dict[str, Any]:
        content = (f"<think>{think}</think>" if think else "") + reply + (f"```{code}```" if code else "")
        return {
            "category": category,
            "messages": [{"role": "user", "content": "q" * 50}, {"role": "assistant", "content": content}],
        }

    rows = [_chat("long", "t" * 60, "c" * 24, "v" * 10)] + [_chat("short", "", "", "v" * 10) for _ in range(3)]
    tw = build_train_mix.token_weight_report(rows, _CharTokenizer())
    assert tw["trained_tokens"] == 130 and tw["share_from_longest_25pct_rows"] == round(100 / 130, 4)
    assert tw["share_by_part"] == {
        "thinking": round(60 / 130, 4),
        "code": round(30 / 130, 4),
        "visible": round(40 / 130, 4),
    }
    assert tw["by_task_type"]["long"] == {"token_share": round(100 / 130, 4), "row_share": 0.25}


def test_split_assistant_tokens_supports_bracket_think_case_sensitively() -> None:
    upper = build_train_mix.split_assistant_tokens(
        _CharTokenizer(), "[THINK]aaaaaa[/THINK]vvv```cccc```"
    )
    assert upper == {"thinking": 6, "code": 10, "visible": 3}
    lower = build_train_mix.split_assistant_tokens(
        _CharTokenizer(), "[think]aaaaaa[/think]vvv"
    )
    assert lower["thinking"] == 0 and lower["visible"] == len("[think]aaaaaa[/think]vvv")


def test_max_turn_tokens_drops_long_assistant_turns_for_ul_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    short = _row("t_short", "home_w100", clean=True, passing=True)
    long_turn = _row("t_long_turn", "home_w201", clean=True, passing=True)
    long_turn["messages"] = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "archive my old grocery note"},
        {
            "role": "assistant",
            "content": f"<think>{'z' * 300}</think>Checking.\n```python\nprint(1)\n```",
        },
    ]
    replay_pool = [
        {
            "id": f"chat{i}",
            "messages": [{"role": "user", "content": f"q {i}"}, {"role": "assistant", "content": "a" * 350}],
        }
        for i in range(20)
    ]
    monkeypatch.setattr(build_train_mix, "fetch_replay", lambda replay, count: replay_pool[:count])
    cfg = _config(tmp_path, [("run_a", 100, [short, long_turn])], fraction=0.5)
    build_train_mix.main(["--config", str(cfg), "--out", str(tmp_path / "mix"), "--max-turn-tokens", "150"])
    rows = _train_rows(tmp_path / "mix")
    assert [r["task_id"] for r in rows if r["source"] == "appworld_ul"] == ["t_short"]
    assert any(r["source"] == "org/chat" for r in rows)
    rule = json.loads((tmp_path / "mix" / build_train_mix.MANIFEST_FILE).read_text())["length_rule"]
    assert rule["max_turn_tokens"] == 150
    assert [d["id"] for d in rule["dropped_synthetic"]] == ["t_long_turn"]


def test_build_train_mix_applies_max_category_ratios_from_config(tmp_path: Path) -> None:
    rows = [
        {**_row(f"c{i}", f"home_w{100 + 101 * (i % 3)}", clean=True, passing=True, prompt=f"comp {i}"), "category": "compositional"}
        for i in range(8)
    ] + [
        {**_row(f"u{i}", f"home_w{100 + 101 * (i % 3)}", clean=True, passing=True, prompt=f"under {i}"), "category": "underspecified"}
        for i in range(6)
    ]
    path = _config(tmp_path, [("run_a", 100, rows)])
    cfg = yaml.safe_load(path.read_text())
    cfg["max_category_ratios"] = {"compositional": 0.25}
    path.write_text(yaml.safe_dump(cfg))
    build_train_mix.main(["--config", str(path), "--out", str(tmp_path / "mix")])
    final_rows = _train_rows(tmp_path / "mix")
    counts = Counter(r["category"] for r in final_rows)
    assert counts["compositional"] / len(final_rows) <= 0.25 + 1e-9
    assert counts["underspecified"] == 6


def test_convert_think_tags_rewrites_angle_and_bracket_cleanly() -> None:
    assert protocol.convert_think_tags("<THINK>a</think>\nhi", "bracket") == "[THINK]a[/THINK]\nhi"
    assert protocol.convert_think_tags("[THINK]a[/THINK]\nhi", "bracket") == "[THINK]a[/THINK]\nhi"
    assert protocol.convert_think_tags("[think]lower[/think]", "bracket") == "[think]lower[/think]"
    assert protocol.convert_think_tags("[THINK]a[/THINK]\nhi", "angle") == "<think>a</think>\nhi"
    assert protocol.convert_think_tags("<Think>a</THINK>", "angle") == "<think>a</think>"
    with pytest.raises(ValueError, match="think_format"):
        protocol.convert_think_tags("hi", "curly")


def test_from_train_jsonl_filters_ul_rewrites_think_and_preserves_replay(tmp_path: Path) -> None:
    def _ul_row(tid: str, category: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "category": category,
            "id": None,
            "messages": [{**m, "tool_call_id": None, "tool_calls": None} for m in messages],
            "source": "appworld_ul",
            "task_id": tid,
            "tools": None,
            "world_id": "home_w100",
        }

    def _ok_msgs(prompt: str, think: str = "plan") -> list[dict[str, str]]:
        return [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "content": f"<think>{think}</think>Checking.\n```python\nprint(1)\n```",
            },
        ]

    # 8 clean compositional + 6 clean underspecified (cap compositional=0.25 -> keeps <= 2 compositional + 6 underspecified)
    ul_good = [_ul_row(f"c{i}", "compositional", _ok_msgs(f"comp {i}")) for i in range(8)] + [
        _ul_row(f"u{i}", "underspecified", _ok_msgs(f"under {i}")) for i in range(6)
    ]
    ul_bad = [
        _ul_row("bad_zero_code", "underspecified", [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>t</think>no code"}]),
        _ul_row("bad_empty_vis", "underspecified", [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>only</think>"}]),
        _ul_row("bad_unbal", "underspecified", [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>unclosed\n```python\nprint(1)\n```"}]),
        _ul_row(
            "bad_obs",
            "underspecified",
            [
                *_ok_msgs("obs task"),
                {"role": "user", "content": "Observation:\nNo valid ```python ... ``` code block found."},
            ],
        ),
        _ul_row("bad_long_turn", "underspecified", _ok_msgs("long turn", think="z" * 300)),
    ]
    # Replay rows (UltraChat + Hermes) include <think> text and >150 char turns — MUST stay untouched!
    chat_replay = {
        "category": "general_replay",
        "id": None,
        "messages": [
            {"role": "user", "content": "explain tags", "tool_call_id": None, "tool_calls": None},
            {"role": "assistant", "content": "<think>literal</think>" + "x" * 250, "tool_call_id": None, "tool_calls": None},
        ],
        "source": "org/chat",
        "task_id": "chat_1",
        "tools": None,
        "world_id": "",
    }
    hermes_native = build_train_mix.hermes_to_native(_hermes(_TWO_CALLS, _TWO_RESULTS, extra_turns=_ANSWER))
    assert hermes_native is not None
    hermes_replay = {
        **hermes_native,
        "category": "function_calling",
        "source": "org/functions",
        "task_id": "function_calling_h1",
        "world_id": "function_calling",
        "messages": [
            {
                "content": m.get("content"),
                "role": m.get("role"),
                "tool_call_id": m.get("tool_call_id"),
                "tool_calls": m.get("tool_calls"),
            }
            for m in hermes_native["messages"]
        ],
    }

    src_jsonl = tmp_path / "v3_train.jsonl"
    all_in = [hermes_replay, chat_replay, *ul_good, *ul_bad]
    src_jsonl.write_text("".join(json.dumps(r) + "\n" for r in all_in), encoding="utf-8")

    cfg = _config(tmp_path, [("run_a", 100, [_row("t0", "home_w100", clean=True, passing=True)])])
    out1 = tmp_path / "out1/train.jsonl"
    out2 = tmp_path / "out2/train.jsonl"
    argv = [
        "--config",
        str(cfg),
        "--from-train-jsonl",
        str(src_jsonl),
        "--max-turn-tokens",
        "150",
        "--max-category-ratio",
        "compositional=0.25",
        "--think-format",
        "bracket",
    ]
    assert build_train_mix.main([*argv, "--out", str(out1)]) == 0
    assert build_train_mix.main([*argv, "--out", str(out2)]) == 0
    assert out1.read_bytes() == out2.read_bytes()

    rows = [json.loads(line) for line in out1.read_text().splitlines() if line.strip()]
    ul_out = [r for r in rows if r["source"] == "appworld_ul"]
    chat_out = [r for r in rows if r["source"] == "org/chat"]
    fc_out = [r for r in rows if r["source"] == "org/functions"]

    ul_ids = {r["task_id"] for r in ul_out}
    for bad in ("bad_zero_code", "bad_empty_vis", "bad_unbal", "bad_obs", "bad_long_turn"):
        assert bad not in ul_ids
    cats = Counter(r["category"] for r in ul_out)
    assert cats["underspecified"] == 6
    assert cats["compositional"] / len(ul_out) <= 0.25 + 1e-9

    # Bracket think rewrite applied to UL assistant turns only; replay rows completely untouched.
    for r in ul_out:
        asst = [m["content"] for m in r["messages"] if m["role"] == "assistant"]
        assert all("[THINK]" in c and "[/THINK]" in c and "<think>" not in c.lower() for c in asst)
    assert len(chat_out) == 1 and chat_out[0]["messages"] == chat_replay["messages"]
    assert len(fc_out) == 1 and fc_out[0]["messages"] == hermes_replay["messages"]

    # Arrow JSON reader still loads mixed UL + Hermes tool_calls rows cleanly.
    loaded = load_dataset("json", data_files=str(out1), split="train", chunksize=1024)
    assert len(loaded) == len(rows)

    manifest = json.loads(out1.with_name("manifest.json").read_text())
    assert manifest["think_format"] == "bracket"
    assert manifest["stages"]["input_total"] == len(all_in)
    assert manifest["stages"]["final"] == len(rows)
    assert manifest["final"]["synthetic_rows"] == len(ul_out)
    assert manifest["final"]["replay_rows"] == 1
    assert manifest["final"]["function_calling_rows"] == 1
    assert manifest["length_rule"]["max_turn_tokens"] == 150
    assert [d["id"] for d in manifest["length_rule"]["dropped_synthetic"]] == ["bad_long_turn"]


def test_require_train_split_blocks_test_and_eval_splits() -> None:
    assert build_train_mix._require_train_split("train", "openai/gsm8k") == "train"
    assert build_train_mix._require_train_split("train_sft", "HuggingFaceH4/ultrachat_200k") == "train_sft"
    for bad in ("test", "test_sft", "eval", "validation", "dev", "train_test"):
        with pytest.raises(ValueError, match="train-only"):
            build_train_mix._require_train_split(bad, "openai/gsm8k")


def test_four_pillar_replay_train_only_token_caps_compositional_cap_and_pillar_pct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default CLI args preserve backward compatibility while exposing concise UltraChat cap.
    ns_default = build_train_mix.parse_args([])
    assert ns_default.ultrachat_max_tokens == 1024
    assert ns_default.gsm8k_rows == 0
    assert ns_default.tulu_if_rows == 0
    assert ns_default.compositional_ratio_cap is None

    # Mocked offline datasets: verify ONLY train splits are requested (zero network calls).
    loaded_splits: list[tuple[str, str | None, str]] = []
    gsm8k_pool = [
        {"question": f"What is {i} + 2?", "answer": f"Add <<{i}+2={i + 2}>>{i + 2}.\n#### {i + 2}"}
        for i in range(10)
    ]
    tulu_pool = [
        # Half exceed the 1024-token assistant cap; half fit cleanly.
        {
            "id": f"tulu_long_{i}",
            "messages": [{"role": "user", "content": f"Follow constraint {i}"}, {"role": "assistant", "content": "x" * 1200}],
        }
        for i in range(6)
    ] + [
        {
            "id": f"tulu_ok_{i}",
            "messages": [{"role": "user", "content": f"Follow constraint {i}"}, {"role": "assistant", "content": f"Exact reply {i}"}],
        }
        for i in range(6)
    ]
    uc_pool = [
        {"id": f"uc_long_{i}", "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "y" * 1500}]}
        for i in range(10)
    ] + [
        {"id": f"uc_short_{i}", "messages": [{"role": "user", "content": f"hi {i}"}, {"role": "assistant", "content": f"short reply {i}"}]}
        for i in range(20)
    ]
    fc_pool = [{**_hermes(_TWO_CALLS, _TWO_RESULTS, extra_turns=_ANSWER), "id": f"fc{i}"} for i in range(20)]

    def _fake_load_pinned(source: dict[str, Any]) -> list[dict[str, Any]]:
        build_train_mix._require_train_split(source["split"], source["dataset"])
        loaded_splits.append((source["dataset"], source.get("config"), source["split"]))
        ds_name = source["dataset"]
        if ds_name == "openai/gsm8k":
            return gsm8k_pool
        if ds_name == "allenai/tulu-3-sft-personas-instruction-following":
            return tulu_pool
        if ds_name == "org/functions":
            return fc_pool
        return uc_pool

    monkeypatch.setattr(build_train_mix, "_load_pinned", _fake_load_pinned)
    monkeypatch.setattr(build_train_mix, "fetch_replay", lambda replay, count: uc_pool[:count])

    # UL rows: 2 causal_two_round + 6 multi_gap compositional + 6 underspecified -> cap 0.25 keeps the 2 causal_two_round!
    ul_rows = (
        [{**_row(f"home_w100__coh_{i:02d}_causa", "home_w100", clean=True, passing=True, prompt=f"causal {i}"), "category": "compositional"} for i in range(2)]
        + [{**_row(f"home_w100__coh_{i + 10:02d}_multi", "home_w100", clean=True, passing=True, prompt=f"multi {i}"), "category": "compositional"} for i in range(6)]
        + [{**_row(f"u{i}", f"home_w{100 + 101 * (i % 3)}", clean=True, passing=True, prompt=f"under {i}"), "category": "underspecified"} for i in range(6)]
    )
    path = _config(tmp_path, [("run_a", 100, ul_rows)], fraction=0.20)
    cfg = yaml.safe_load(path.read_text())
    cfg["mixes"]["test"]["function_calling_fraction"] = 0.20
    path.write_text(yaml.safe_dump(cfg))

    out_dir = tmp_path / "mix4"
    build_train_mix.main([
        "--config", str(path),
        "--out", str(out_dir),
        "--ultrachat-max-tokens", "1024",
        "--gsm8k-rows", "3",
        "--tulu-if-rows", "3",
        "--compositional-ratio-cap", "0.25",
    ])

    # Every loaded external split was strictly a train split.
    assert loaded_splits
    assert all(split.startswith("train") for _, _, split in loaded_splits)
    assert ("openai/gsm8k", "main", "train") in loaded_splits
    assert ("allenai/tulu-3-sft-personas-instruction-following", None, "train") in loaded_splits

    final_rows = _train_rows(out_dir)
    by_source = Counter(r["source"] for r in final_rows)
    assert by_source["openai/gsm8k"] == 3
    assert by_source["allenai/tulu-3-sft-personas-instruction-following"] == 3
    assert by_source["org/functions"] > 0
    assert by_source["org/chat"] > 0

    # Token-cap filtering worked on both UltraChat and Tulu-IF, and GSM8K cleaned <<...>> calculator tags.
    for r in final_rows:
        if r["source"] == "org/chat":
            assert sum(len(m["content"]) for m in r["messages"]) <= 1024
        if r["source"] == "allenai/tulu-3-sft-personas-instruction-following":
            asst_toks = sum(len(m["content"]) for m in r["messages"] if m["role"] == "assistant")
            assert asst_toks <= 1024
        if r["source"] == "openai/gsm8k":
            asst = r["messages"][-1]["content"]
            assert "<<" not in asst and "Final answer:" in asst

    # Compositional cap preserved BOTH causal_two_round rows!
    comp_ids = [r["task_id"] for r in final_rows if r["source"] == "appworld_ul" and r["category"] == "compositional"]
    assert len(comp_ids) == 2 and all("_causa" in tid for tid in comp_ids)

    # Manifest reports exact per-pillar trained assistant token % summing to ~100%.
    manifest = json.loads((out_dir / build_train_mix.MANIFEST_FILE).read_text())
    pillars = manifest["token_weights"]["by_pillar"]
    assert set(pillars) == {
        "appworld_ul",
        "org/chat",
        "org/functions",
        "openai/gsm8k",
        "allenai/tulu-3-sft-personas-instruction-following",
    }
    assert abs(sum(p["token_pct"] for p in pillars.values()) - 100.0) <= 0.1


def test_ultrachat_oversampling_fills_exact_target_and_mix_strict_platinum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 80 long UltraChat rows (>1024) precede 12 short ones (<=1024); need=5 must oversample past the 80 long rows!
    uc_pool = [
        {"id": f"uc_long_{i}", "messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "y" * 1500}]}
        for i in range(80)
    ] + [
        {"id": f"uc_short_{i}", "messages": [{"role": "user", "content": f"hi {i}"}, {"role": "assistant", "content": f"ok {i}"}]}
        for i in range(12)
    ]
    monkeypatch.setattr(build_train_mix, "fetch_replay", lambda replay, count: uc_pool[:count])

    clean_ul = [
        {**_row(f"u{i}", f"home_w{100 + 101 * (i % 3)}", clean=True, passing=True, prompt=f"clean task {i}"), "category": "underspecified"}
        for i in range(10)
    ]
    dirty_ul = {
        **_row("u_dirty", "home_w100", clean=True, passing=True, prompt="dirty task"),
        "category": "underspecified",
        "messages": [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "dirty task"},
            {"role": "assistant", "content": '<think>ok</think>\nCall.\n```python\ntok = "tok_shop_1234abcd"\n```'},
        ],
    }
    cfg = _config(tmp_path, [("run_a", 100, [*clean_ul, dirty_ul])], fraction=0.25)
    out_dir = tmp_path / "mix_oversample"
    build_train_mix.main([
        "--config", str(cfg),
        "--out", str(out_dir),
        "--ultrachat-max-tokens", "1024",
        "--strict-platinum",
    ])
    final_rows = _train_rows(out_dir)
    ul_ids = {r["task_id"] for r in final_rows if r["source"] == "appworld_ul"}
    assert "u_dirty" not in ul_ids
    assert len(ul_ids) == 10
    uc_rows = [r for r in final_rows if r["source"] == "org/chat"]
    # target = round(0.25 / 0.75 * 10) = 3 exact short UltraChat rows (NEVER under-filled to 0!)
    assert len(uc_rows) == 3
    assert all(r["task_id"].startswith("uc_short_") for r in uc_rows)
    manifest = json.loads((out_dir / build_train_mix.MANIFEST_FILE).read_text())
    assert manifest["stages"]["dropped"]["ul:strict_platinum:hardcoded_token"] == 1

    # When source truly lacks enough fitting rows, raise instead of silently under-filling.
    monkeypatch.setattr(build_train_mix, "fetch_replay", lambda replay, count: uc_pool[:81][:count])
    with pytest.raises(SystemExit, match="within 1024 tokens"):
        build_train_mix.main(["--config", str(cfg), "--out", str(tmp_path / "mix_short"), "--ultrachat-max-tokens", "1024"])


def test_from_train_jsonl_wires_ultrachat_cap_extra_replay_counts_and_strict_platinum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gsm8k_pool = [{"question": f"What is {i}+1?", "answer": f"Compute.\n#### {i + 1}"} for i in range(6)]
    tulu_pool = [
        {"id": f"t_{i}", "messages": [{"role": "user", "content": f"q {i}"}, {"role": "assistant", "content": f"a {i}"}]}
        for i in range(6)
    ]

    def _fake_load(source: dict[str, Any]) -> list[dict[str, Any]]:
        if source["dataset"] == "openai/gsm8k":
            return gsm8k_pool
        return tulu_pool

    monkeypatch.setattr(build_train_mix, "_load_pinned", _fake_load)
    ul_ok = {
        "category": "underspecified",
        "messages": [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "clean task"},
            {"role": "assistant", "content": "<think>ok</think>\nRun.\n```python\nprint(1)\n```"},
        ],
        "source": "appworld_ul",
        "task_id": "ul_ok",
        "world_id": "home_w100",
    }
    ul_dirty = {
        **ul_ok,
        "task_id": "ul_dirty",
        "messages": [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "dirty task"},
            {"role": "assistant", "content": "<think>ok</think>\nRun.\n```python\napis.shop.list(page_limit=50)\n```"},
        ],
    }
    uc_short = {
        "category": "general_replay",
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "short"}],
        "source": "org/chat",
        "task_id": "uc_short",
        "world_id": "",
    }
    uc_long = {
        "category": "general_replay",
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "z" * 1500}],
        "source": "org/chat",
        "task_id": "uc_long",
        "world_id": "",
    }
    src = tmp_path / "in.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in [ul_ok, ul_dirty, uc_short, uc_long]), encoding="utf-8")
    cfg = _config(tmp_path, [("run_a", 100, [_row("t0", "home_w100", clean=True, passing=True)])])
    out = tmp_path / "out/train.jsonl"
    build_train_mix.main([
        "--config", str(cfg),
        "--from-train-jsonl", str(src),
        "--out", str(out),
        "--ultrachat-max-tokens", "1024",
        "--gsm8k-rows", "2",
        "--tulu-if-rows", "2",
        "--strict-platinum",
    ])
    rows = [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()]
    ids = {r["task_id"] for r in rows}
    assert "ul_ok" in ids and "ul_dirty" not in ids
    assert "uc_short" in ids and "uc_long" not in ids
    manifest = json.loads(out.with_name("manifest.json").read_text())
    assert manifest["stages"]["gsm8k"] == 2
    assert manifest["stages"]["tulu_if"] == 2
    assert manifest["stages"]["dropped"]["ul:strict_platinum:page_limit_gt_20"] == 1
    assert [d["id"] for d in manifest["length_rule"]["dropped_replay_candidates"]] == ["uc_long"]
