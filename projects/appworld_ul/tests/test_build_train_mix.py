"""The training-mix build: only clean rows enter, eval overlap stops it, replay sampling is fixed by its seed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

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
        "replay": {
            "dataset": "org/chat",
            "url": "https://example.org/chat",
            "split": "train",
            "revision": "abc",
            "license": "mit",
            "fraction": fraction,
            "seed": 42,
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

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = True) -> list[int]:
        return [0] * sum(len(m["content"]) for m in messages)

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


def test_function_call_rows_use_native_tool_schema_and_reject_unknown_calls() -> None:
    raw = {
        "id": "native-1",
        "tools": [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}],
        "conversations": [
            {"from": "system", "value": "Use tools when needed."},
            {"from": "human", "value": "Weather?"},
            {"from": "gpt", "value": '<tool_call>{"name":"weather","arguments":{"city":"Seoul"}}</tool_call>'},
            {"from": "tool", "value": '{"temperature": 12}'},
            {"from": "gpt", "value": "It is cool."},
        ],
    }
    row = build_train_mix._tool_call_messages(raw)
    assert row is not None
    assert row["messages"][2]["tool_calls"][0]["function"]["name"] == "weather"
    assert row["messages"][3]["tool_call_id"] == "call_native-1_0"
    raw["tools"] = json.dumps(raw["tools"])
    assert build_train_mix._tool_call_messages(raw) is not None
    raw["conversations"][2]["value"] = '<tool_call>{"name":"missing","arguments":{}}</tool_call>'
    assert build_train_mix._tool_call_messages(raw) is None


def test_function_replay_rows_use_the_same_eval_overlap_guard() -> None:
    row = {
        "id": "function-1",
        "task_id": "function-1",
        "messages": [{"role": "user", "content": _EVAL_PROMPT}, {"role": "assistant", "content": "No call."}],
        "tools": [],
    }
    assert build_train_mix.find_eval_overlap([row], set(), build_train_mix._ngrams(_EVAL_PROMPT)) == ["function-1"]


def test_function_calling_metadata_records_license_and_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = yaml.safe_load(_config(tmp_path, [("run_a", 100, [_row("t1", "home_w100", clean=True, passing=True)])]).read_text())
    cfg["function_calling"] = {
        "dataset": "org/functions", "url": "https://example.org/functions", "config": "default",
        "split": "train", "revision": "deadbeef", "license": "apache-2.0", "fraction": 0.0, "seed": 11,
    }
    path = tmp_path / "runs.yaml"
    path.write_text(yaml.safe_dump(cfg))
    build_train_mix.main(["--config", str(path), "--out", str(tmp_path / "mix")])
    manifest = json.loads((tmp_path / "mix" / build_train_mix.MANIFEST_FILE).read_text())
    assert manifest["function_calling"]["license"] == "apache-2.0"
    assert manifest["function_calling"]["revision"] == "deadbeef"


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
    steps, estimate, cap = build_dataset_all.plan_steps(cfg, tmp_path / "runs.yaml", tmp_path / "mix")
    assert steps[0][1] == [] and "build_sft_data.sh" in steps[1][1][1]
    assert (round(estimate, 2), cap) == (3.3, 5.0)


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
