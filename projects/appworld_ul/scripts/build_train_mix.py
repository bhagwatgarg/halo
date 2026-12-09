#!/usr/bin/env python
"""Build one named SFT mix: the clean episodes of its runs plus seeded general-chat and function-calling replay.

Each mix in the runs config pins its runs and row shares, so a published revision rebuilds byte for byte. The output
folder is the training-data Hub repo's ``sft`` config (``data/sft/train.jsonl``, ``README.md``) with a
``manifest.json`` beside the data that records each input run, every stage's row count and each file's sha256.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import random
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.runtime import values_equal  # noqa: E402
from projects.appworld_ul.compiler.schema_helpers import parse_iso_datetime  # noqa: E402
from projects.appworld_ul.scaffold.protocol import (  # noqa: E402
    convert_think_tags,
    extract_think_blocks,
    strip_think_blocks,
)
from projects.appworld_ul.scripts import format_sft  # noqa: E402
from projects.appworld_ul.scripts.build_dataset import generator_hash  # noqa: E402
from projects.appworld_ul.scripts.rollout import is_clean_pass, is_passing_episode  # noqa: E402

_PROJECT = _REPO_ROOT / "projects/appworld_ul"
_DEFAULT_CONFIG = _PROJECT / "configs/sft_runs.yaml"
_EVAL_MANIFESTS = _PROJECT / "configs/eval_manifests.json"
_EVAL_SPLITS = ("dev_ul_45", "test_ul_60")
# Words in a row the eval prompts may not share: long enough that ordinary phrasing never collides.
_OVERLAP_NGRAM = 8
_WORLD_SEED_RE = re.compile(r"_w(\d+)$")
_FENCE_RE = re.compile(r"```.*?(?:```|$)", re.DOTALL)
_GSM8K_CALC_TAG_RE = re.compile(r"<<[^<>]*>>")
_FORBIDDEN_SPLIT_RE = re.compile(r"(?:test|eval|val|dev)", re.IGNORECASE)
_DEFAULT_GSM8K_SOURCE: dict[str, Any] = {"dataset": "openai/gsm8k", "config": "main", "split": "train", "seed": 42}
_DEFAULT_TULU_IF_SOURCE: dict[str, Any] = {
    "dataset": "allenai/tulu-3-sft-personas-instruction-following",
    "split": "train",
    "seed": 42,
}
_TULU_IF_MAX_ASSISTANT_TOKENS = 1024
# Training lengths whose row counts the manifest reports beside the one the rule applies.
_REPORTED_LENGTHS = (16384, 20480, 24576, 32768)
# Where the SFT config lives in the training-data repo; a GRPO config sits beside it.
TRAIN_FILE = "data/sft/train.jsonl"
MANIFEST_FILE = "data/sft/manifest.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--mix", default=None, help="A mix named in the config (its default_mix when unset).")
    parser.add_argument(
        "--out", type=Path, default=None, help="Hub dataset folder to write (default .cache/mixes/<mix>)."
    )
    parser.add_argument(
        "--max-tokens", type=int, default=None, help="Drop rows longer than this many tokens (config default)."
    )
    parser.add_argument(
        "--max-turn-tokens",
        type=int,
        default=None,
        help="Drop appworld_ul rows with any assistant turn exceeding this many tokens (config default).",
    )
    parser.add_argument(
        "--max-category-ratio",
        action="append",
        default=[],
        help="Optional per-category share cap on appworld_ul rows as category=ratio (e.g. compositional=0.15).",
    )
    parser.add_argument(
        "--compositional-ratio-cap",
        type=float,
        default=None,
        help="Optional cap on compositional UL row share (preserves causal_two_round over multi_gap).",
    )
    parser.add_argument(
        "--ultrachat-max-tokens",
        type=int,
        default=1024,
        help="Max tokens for concise UltraChat replay rows (0 disables extra cap).",
    )
    parser.add_argument(
        "--gsm8k-rows",
        type=int,
        default=0,
        help="Number of train-only openai/gsm8k ('main' train split) CoT rows to mix in.",
    )
    parser.add_argument(
        "--tulu-if-rows",
        type=int,
        default=0,
        help="Number of train-only allenai/tulu-3-sft-personas-instruction-following rows (<=1024 assistant tokens) to mix in.",
    )
    parser.add_argument(
        "--from-train-jsonl",
        type=Path,
        default=None,
        help="Filter/rewrite an existing combined train.jsonl instead of rebuilding from runs.",
    )
    parser.add_argument(
        "--think-format",
        choices=("angle", "bracket"),
        default=None,
        help="Rewrite think tags on appworld_ul assistant turns to angle (<think>) or bracket ([THINK]).",
    )
    parser.add_argument(
        "--strict-platinum",
        action="store_true",
        default=False,
        help="Enforce strict-platinum UL hygiene gates in both --mix and --from-train-jsonl modes.",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Optional HF tokenizer id/path overriding the config's sft_recipe tokenizer.",
    )
    parser.add_argument(
        "--chat-template",
        type=Path,
        default=None,
        help="Optional Jinja chat template file overriding the tokenizer's default template for length counting.",
    )
    return parser.parse_args(argv)


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _world_seed(world_id: str) -> int:
    match = _WORLD_SEED_RE.search(world_id)
    if match is None:
        raise SystemExit(f"world id {world_id!r} carries no _w<seed> suffix.")
    return int(match.group(1))


def _env_passes_now(row: dict[str, Any], world_now: str) -> bool:
    """Whether the stored database check passes under today's grader comparison (failed cells re-compared)."""
    env = row.get("env_eval") or {}
    if env.get("passed"):
        return True
    if env.get("collateral_mutations"):
        return False
    tz = getattr(parse_iso_datetime(world_now), "tzinfo", None)
    failed = env.get("failed_details") or []
    return bool(failed) and all(
        "column" in d
        and d.get("kind") != "file_content"
        and values_equal(d.get("actual"), d.get("expected"), local_tz=tz)
        for d in failed
    )


def load_run(run: dict[str, Any]) -> dict[str, Any]:
    """Read one run's best episodes and keep the clean ones; raise when its provenance or worlds disagree with ``run``."""
    root = _REPO_ROOT / run["out"]
    results_path = root / "rollout/results.jsonl"
    if not results_path.is_file():
        raise SystemExit(f"{run['name']}: {results_path} is missing; build the run with build_sft_data.sh first.")
    prov_path = root / "provenance.json"
    if prov_path.is_file():
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        if prov.get("git_commit") != run["commit"] or prov.get("seed") != run["seed"]:
            raise SystemExit(f"{run['name']}: provenance.json disagrees with the runs config on commit or seed.")
        gen_hash, models = prov["generator_hash"], prov.get("models")
    else:
        gen_hash, models = generator_hash(run["commit"]), None

    tasks = {t["task_id"]: t for t in _read_jsonl(root / "gen/train.jsonl")}
    expected_seeds = {run["seed"] + 101 * k for k in range(run["num_worlds"])}
    worlds = sorted({t["world_id"] for t in tasks.values()})
    stray = sorted(w for w in worlds if _world_seed(w) not in expected_seeds)
    if stray:
        raise SystemExit(
            f"{run['name']}: worlds {stray} do not come from seed {run['seed']} and {run['num_worlds']} worlds."
        )

    rows = _read_jsonl(results_path)
    clean, passing, flips = [], 0, []
    for row in rows:
        world_now = json.loads(tasks[row["task_id"]]["spec_json"])["world_ir"]["world_now"]
        if not (row.get("env_eval") or {}).get("passed") and _env_passes_now(row, world_now):
            flips.append(row["task_id"])
        passing += is_passing_episode(row)
        if is_clean_pass(row):
            clean.append(row)
    return {
        "name": run["name"],
        "path": run["out"],
        "commit": run["commit"],
        "generator_hash": gen_hash,
        "models": models,
        "seed": run["seed"],
        "num_worlds": run["num_worlds"],
        "worlds": worlds,
        "tasks": tasks,
        "counts": {
            "episodes": len(rows),
            "passing": passing,
            "clean": len(clean),
            "review_dropped": passing - len(clean),
        },
        # A database check that passes only under today's grader changes a verdict the stored episode cannot
        # re-score without its replay, so such rows are reported and stay out.
        "regrade_flips_not_admitted": flips,
        "clean_rows": clean,
    }


def reject_shared_worlds(runs: list[dict[str, Any]]) -> None:
    """Refuse two runs that share a world or a world seed."""
    seen: dict[int, str] = {}
    for run in runs:
        for world in run["worlds"]:
            seed = _world_seed(world)
            if seed in seen:
                raise SystemExit(
                    f"world seed {seed} appears in both {seen[seed]} and {run['name']}; use disjoint seeds."
                )
            seen[seed] = run["name"]


def sample_replay_indices(total: int, count: int, seed: int) -> list[int]:
    """The replay rows drawn from a split of ``total`` rows: fixed by ``seed`` and the split's pinned revision."""
    return sorted(random.Random(seed).sample(range(total), min(count, total)))


def _require_train_split(split: str, dataset: str) -> str:
    """Enforce train-only replay splits to prevent eval/test leakage."""
    s = str(split or "").strip()
    if not s.lower().startswith("train") or _FORBIDDEN_SPLIT_RE.search(s):
        raise ValueError(f"Replay source {dataset!r} must use a train-only split, got {split!r}.")
    return s


def _load_pinned(source: dict[str, Any]) -> Any:
    """The pinned split of a replay source: dataset, optional config name, split and optional revision."""
    split = _require_train_split(source["split"], source["dataset"])
    try:
        from datasets import load_dataset  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit(
            "The replay step needs `datasets` (in the Halo image, and pinned in requirements-appworld.txt): "
            "run inside the image, or `uv pip install -r projects/appworld_ul/requirements-appworld.txt`."
        ) from exc
    return load_dataset(source["dataset"], source.get("config"), split=split, revision=source.get("revision"))


def gsm8k_to_chat(row: Mapping[str, Any], idx: int) -> dict[str, Any] | None:
    """Convert one GSM8K train row to concise step-by-step CoT + final answer chat."""
    q = str(row.get("question") or "").strip()
    raw_a = str(row.get("answer") or "").strip()
    if not q or not raw_a:
        return None
    if "####" in raw_a:
        steps, _, final = raw_a.partition("####")
        clean_steps = _GSM8K_CALC_TAG_RE.sub("", steps).strip()
        final_ans = final.strip()
        content = f"{clean_steps}\n\nFinal answer: {final_ans}" if clean_steps else f"Final answer: {final_ans}"
    else:
        content = raw_a
    return {"id": f"gsm8k_{idx}", "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": content}]}


def _sample_train_pillar(
    source: dict[str, Any],
    count: int,
    convert: Any,
    tokenizer: Any,
    max_tokens: int,
    *,
    max_assistant_tokens: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    _require_train_split(source["split"], source["dataset"])
    ds = _load_pinned(source)
    rows: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    for index in random.Random(int(source.get("seed", 42))).sample(range(len(ds)), len(ds)):
        if len(rows) == count:
            break
        row = convert(ds[index], index)
        if row is None:
            rejected["malformed"] += 1
            continue
        if max_assistant_tokens is not None:
            asst_toks = sum(
                len(tokenizer.encode(m["content"], add_special_tokens=False))
                for m in row["messages"]
                if m["role"] == "assistant"
            )
            if asst_toks > max_assistant_tokens:
                rejected["assistant_too_long"] += 1
                continue
        if count_chat_tokens(tokenizer, row["messages"]) > max_tokens:
            rejected["too_long"] += 1
            continue
        rows.append(row)
    if len(rows) < count:
        raise SystemExit(f"{source['dataset']} holds {len(rows)} usable rows; requested {count}.")
    return rows, dict(rejected)


def fetch_gsm8k_replay(
    source: dict[str, Any], count: int, tokenizer: Any, max_tokens: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Sample ``count`` train-only GSM8K CoT rows fitting ``max_tokens``."""
    return _sample_train_pillar(source, count, gsm8k_to_chat, tokenizer, max_tokens)


def fetch_tulu_if_replay(
    source: dict[str, Any],
    count: int,
    tokenizer: Any,
    max_tokens: int,
    *,
    max_assistant_tokens: int = _TULU_IF_MAX_ASSISTANT_TOKENS,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Sample ``count`` train-only instruction-following rows with total assistant tokens <= ``max_assistant_tokens``."""

    def _conv(raw: Mapping[str, Any], idx: int) -> dict[str, Any] | None:
        norm, _ = format_sft.normalize_conversation(raw.get("messages"), max_code_blocks_per_turn=None)
        return None if norm is None else {"id": str(raw.get("id") or f"tulu_if_{idx}"), "messages": norm}

    return _sample_train_pillar(
        source, count, _conv, tokenizer, max_tokens, max_assistant_tokens=max_assistant_tokens
    )


def _fetch_extra_replay_pillars(
    args: argparse.Namespace, cfg: dict[str, Any], tokenizer: Any, max_tokens: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Fetch optional train-only GSM8K and Tulu-IF replay pillars as standard mix rows."""
    extra_rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    if args.gsm8k_rows > 0:
        src = {**_DEFAULT_GSM8K_SOURCE, **(cfg.get("gsm8k") or {})}
        picked, _ = fetch_gsm8k_replay(src, args.gsm8k_rows, tokenizer, max_tokens)
        extra_rows.extend(
            {
                **r,
                "source": src["dataset"],
                "task_id": r["id"],
                "world_id": "math_cot",
                "category": "math_cot",
            }
            for r in picked
        )
        counts["gsm8k"] = len(picked)
    if args.tulu_if_rows > 0:
        src = {**_DEFAULT_TULU_IF_SOURCE, **(cfg.get("tulu_if") or {})}
        picked, _ = fetch_tulu_if_replay(src, args.tulu_if_rows, tokenizer, max_tokens)
        extra_rows.extend(
            {
                **r,
                "source": src["dataset"],
                "task_id": f"tulu_if_{r['id']}" if not str(r["id"]).startswith("tulu_if_") else str(r["id"]),
                "world_id": "instruction_following",
                "category": "instruction_following",
            }
            for r in picked
        )
        counts["tulu_if"] = len(picked)
    return extra_rows, counts


def fetch_replay(replay: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """Download the pinned replay split and return ``count`` seeded rows as ``{id, messages}``."""
    ds = _load_pinned(replay)
    picked = ds.select(sample_replay_indices(len(ds), count, int(replay["seed"])))
    return [{"id": str(r["prompt_id"]), "messages": r["messages"]} for r in picked]


def _collect_fitting_replay(
    replay: dict[str, Any],
    need: int,
    tokenizer: Any,
    uc_cap: int,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Oversample seeded replay candidates until at least ``need`` fit ``uc_cap`` tokens (never silently under-fill)."""
    if need <= 0:
        return [], []
    draw_count = need * 5 + 20 if uc_cap < max_tokens else need + need // 10 + 5
    checked: dict[str, tuple[bool, dict[str, Any]]] = {}
    while True:
        candidates = fetch_replay(replay, draw_count)
        new_rows = [r for r in candidates if str(r["id"]) not in checked]
        if new_rows:
            kept_new, dropped_new, _ = split_by_length(new_rows, tokenizer, uc_cap, id_field="id")
            for r in kept_new:
                checked[str(r["id"])] = (True, r)
            for d in dropped_new:
                checked[d["id"]] = (False, d)
        pool = [checked[str(r["id"])][1] for r in candidates if checked[str(r["id"])][0]]
        too_long = [checked[str(r["id"])][1] for r in candidates if not checked[str(r["id"])][0]]
        if len(pool) >= need:
            return pool, too_long
        if len(candidates) < draw_count:
            raise SystemExit(
                f"{replay['dataset']} holds {len(pool)} rows within {uc_cap} tokens; the mix needs {need}."
            )
        draw_count *= 2


def _tagged_blocks(text: str, tag: str) -> tuple[str, list[str]] | None:
    """The text outside ``<tag>...</tag>`` blocks and each block's inner text; ``None`` when a tag is unbalanced."""
    opener, closer = f"<{tag}>", f"</{tag}>"
    outside, blocks, rest = [], [], text
    while True:
        before, found, after = rest.partition(opener)
        outside.append(before)
        if not found:
            break
        inner, found, rest = after.partition(closer)
        if not found:
            return None
        blocks.append(inner.strip())
    visible = "".join(outside).strip()
    return None if closer in visible else (visible, blocks)


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def hermes_to_native(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """One Hermes function-calling row as native chat: assistant ``tool_calls``, one ``tool`` message per result and
    ``tools`` as a JSON string, or ``None`` when a call or result is malformed, names an undeclared tool, or is left
    unanswered. The Hermes system prompt is dropped: it teaches its own XML call format, which the native template
    replaces with the declared tools."""
    tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
    declared = {t["function"]["name"] for t in tools}
    roles = {"human": "user", "gpt": "assistant", "tool": "tool"}
    messages: list[dict[str, Any]] = []
    pending: list[tuple[str, str]] = []
    for turn in row["conversations"]:
        if turn["from"] == "system":
            continue
        role, value = roles[turn["from"]], turn["value"]
        if role == "tool":
            parsed = _tagged_blocks(value, "tool_response")
            if parsed is None or parsed[0] or not parsed[1]:
                return None
            for block in parsed[1]:
                result = _json_object(block)
                if result is None or not pending or pending[0][1] != result.get("name") or "content" not in result:
                    return None
                call_id, _ = pending.pop(0)
                content = result["content"]
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                    }
                )
            continue
        if pending:
            return None
        if role == "user":
            messages.append({"role": "user", "content": value})
            continue
        parsed = _tagged_blocks(value, "tool_call")
        if parsed is None:
            return None
        visible, blocks = parsed
        calls = []
        for block in blocks:
            call = _json_object(block)
            if call is None or call.get("name") not in declared or not isinstance(call.get("arguments"), dict):
                return None
            call_id = f"call{sum(m['role'] == 'tool' for m in messages) + len(calls)}"
            pending.append((call_id, call["name"]))
            calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False)},
                }
            )
        if not visible and not calls:
            return None
        messages.append({"role": "assistant", "content": visible, **({"tool_calls": calls} if calls else {})})
    if pending or not messages or messages[-1]["role"] != "assistant":
        return None
    return {"id": str(row["id"]), "messages": messages, "tools": json.dumps(tools, ensure_ascii=False)}


def fetch_function_calling(
    source: dict[str, Any], count: int, tokenizer: Any, max_tokens: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """``count`` native function-calling rows that convert cleanly and fit ``max_tokens``, taken in a permutation of
    the pinned split fixed by the source's seed, and how many candidates each rule rejected; raises when the split
    runs out first."""
    ds = _load_pinned(source)
    rows: list[dict[str, Any]] = []
    rejected = Counter()
    for index in random.Random(int(source["seed"])).sample(range(len(ds)), len(ds)):
        if len(rows) == count:
            break
        row = hermes_to_native(ds[index])
        if row is None:
            rejected["malformed"] += 1
        elif count_row_tokens(tokenizer, row) > max_tokens:
            rejected["too_long"] += 1
        else:
            rows.append(row)
    if len(rows) < count:
        raise SystemExit(f"{source['dataset']} holds {len(rows)} usable rows; the mix needs {count}.")
    return rows, dict(rejected)


def load_chat_tokenizer(limit: dict[str, Any]) -> Any:
    """The trained model's tokenizer at its pinned revision, as Halo SFT loads it (default regex, own template)."""
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit(
            "The length rule needs `transformers` and `jinja2` (in the Halo image, and pinned in "
            "requirements-appworld.txt): `uv pip install -r projects/appworld_ul/requirements-appworld.txt`."
        ) from exc
    if limit.get("tokenizer"):
        tokenizer = AutoTokenizer.from_pretrained(limit["tokenizer"])
    else:
        recipe = yaml.safe_load((_REPO_ROOT / limit["sft_recipe"]).read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(recipe["model_name_or_path"], revision=limit["tokenizer_revision"])
    template_path = limit.get("chat_template")
    if template_path:
        path = Path(template_path)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        if not path.is_file():
            raise FileNotFoundError(f"Chat template file not found: {path}")
        tokenizer.chat_template = path.read_text(encoding="utf-8")
    return tokenizer


def _parse_tool_call_arguments(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert wire-form JSON string tool-call arguments to mappings for templates that iterate ``arguments|items``."""
    converted: list[dict[str, Any]] = []
    for msg in messages:
        row = dict(msg)
        raw_calls = row.get("tool_calls")
        if raw_calls:
            parsed_calls = []
            for call in raw_calls:
                call_copy = dict(call)
                fn = call_copy.get("function")
                if isinstance(fn, Mapping):
                    fn_copy = dict(fn)
                    if isinstance(fn_copy.get("arguments"), str):
                        with contextlib.suppress(ValueError):
                            fn_copy["arguments"] = json.loads(fn_copy["arguments"])
                    call_copy["function"] = fn_copy
                parsed_calls.append(call_copy)
            row["tool_calls"] = parsed_calls
        converted.append(row)
    return converted


def count_chat_tokens(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    """Tokens of ``messages`` rendered through the tokenizer's chat template."""
    enc = tokenizer.apply_chat_template(messages, tokenize=True)
    return len(enc["input_ids"] if isinstance(enc, Mapping) else enc)


def count_row_tokens(tokenizer: Any, row: Mapping[str, Any]) -> int:
    """Tokens of a mix row rendered through the chat template, with its declared tools when it has them."""
    if not row.get("tools"):
        return count_chat_tokens(tokenizer, row["messages"])
    tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
    try:
        enc = tokenizer.apply_chat_template(row["messages"], tools=tools, tokenize=True)
    except Exception:
        enc = tokenizer.apply_chat_template(_parse_tool_call_arguments(row["messages"]), tools=tools, tokenize=True)
    return len(enc["input_ids"] if isinstance(enc, Mapping) else enc)


def max_assistant_turn_tokens(tokenizer: Any, messages: Sequence[Mapping[str, Any]]) -> int:
    """Largest token count across assistant messages in ``messages``."""
    return max(
        (
            len(tokenizer.encode(str(m.get("content") or ""), add_special_tokens=False))
            for m in messages
            if m.get("role") == "assistant"
        ),
        default=0,
    )


def split_by_length(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_tokens: int,
    *,
    id_field: str,
    max_turn_tokens: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Keep the rows whose rendered conversation fits ``max_tokens`` (and optional ``max_turn_tokens`` per assistant turn)."""
    kept, dropped, counts = [], [], {}
    for row in rows:
        msgs, _ = format_sft.normalize_conversation(row["messages"], max_code_blocks_per_turn=None)
        norm = msgs or row["messages"]
        n = count_chat_tokens(tokenizer, norm)
        counts[str(row[id_field])] = n
        if n > max_tokens:
            dropped.append({"id": str(row[id_field]), "tokens": n})
            continue
        if max_turn_tokens is not None:
            turn_max = max_assistant_turn_tokens(tokenizer, norm)
            if turn_max > max_turn_tokens:
                dropped.append({"id": str(row[id_field]), "tokens": n, "max_turn_tokens": turn_max})
                continue
        kept.append(row)
    return kept, dropped, counts


def split_assistant_tokens(tokenizer: Any, content: str) -> dict[str, int]:
    """Tokens of one assistant message by part: reasoning, fenced tool-call code, and the visible reply."""
    think = "".join(extract_think_blocks(content))
    rest = strip_think_blocks(content)
    code = "".join(_FENCE_RE.findall(rest))
    visible = _FENCE_RE.sub("", rest)
    return {
        k: len(tokenizer.encode(v, add_special_tokens=False)) if v.strip() else 0
        for k, v in (("thinking", think), ("code", code), ("visible", visible))
    }


def token_weight_report(rows: list[dict[str, Any]], tokenizer: Any) -> dict[str, Any]:
    """Where the trained (assistant) tokens sit: long rows, message parts, and task types against their row share."""
    trained: list[int] = []
    parts: Counter[str] = Counter()
    by_type: Counter[str] = Counter()
    by_pillar: Counter[str] = Counter()
    rows_by_pillar: Counter[str] = Counter()
    for row in rows:
        n = 0
        for msg in row["messages"]:
            if msg["role"] == "assistant":
                split = split_assistant_tokens(tokenizer, msg["content"])
                # A native call's name and arguments train like a fenced code cell.
                for call in msg.get("tool_calls") or ():
                    text = call["function"]["name"] + call["function"]["arguments"]
                    split["code"] += len(tokenizer.encode(text, add_special_tokens=False))
                parts.update(split)
                n += sum(split.values())
        trained.append(n)
        by_type[row["category"]] += n
        pillar = str(row.get("source") or row.get("category") or "unknown")
        by_pillar[pillar] += n
        rows_by_pillar[pillar] += 1
    total = max(1, sum(trained))
    ranked = sorted(trained, reverse=True)
    rows_by_type = Counter(row["category"] for row in rows)
    return {
        "trained_tokens": sum(trained),
        "share_from_longest_10pct_rows": round(sum(ranked[: max(1, len(ranked) // 10)]) / total, 4),
        "share_from_longest_25pct_rows": round(sum(ranked[: max(1, len(ranked) // 4)]) / total, 4),
        "share_by_part": {k: round(v / total, 4) for k, v in parts.items()},
        "by_task_type": {
            cat: {"token_share": round(by_type[cat] / total, 4), "row_share": round(rows_by_type[cat] / len(rows), 4)}
            for cat in sorted(rows_by_type, key=lambda c: -by_type[c])
        },
        "by_pillar": {
            pillar: {
                "rows": rows_by_pillar[pillar],
                "trained_tokens": by_pillar[pillar],
                "token_share": round(by_pillar[pillar] / total, 4),
                "token_pct": round(100.0 * by_pillar[pillar] / total, 2),
                "row_share": round(rows_by_pillar[pillar] / max(1, len(rows)), 4),
            }
            for pillar in sorted(rows_by_pillar, key=lambda p: -by_pillar[p])
        },
    }


def _format_pillar_pct_line(token_weights: Mapping[str, Any]) -> str:
    by_pillar = token_weights.get("by_pillar") or {}
    return ", ".join(f"{name}={info['token_pct']:.2f}% ({info['rows']} rows)" for name, info in by_pillar.items())


def _eval_ids_and_ngrams(eval_paths: list[Path]) -> tuple[set[str], set[tuple[str, ...]]]:
    manifests = json.loads(_EVAL_MANIFESTS.read_text(encoding="utf-8"))["manifests"]
    ids = {str(t) for split in _EVAL_SPLITS for t in manifests[split]["base_task_ids"]}
    ngrams: set[tuple[str, ...]] = set()
    for path in eval_paths:
        if not path.is_file():
            raise SystemExit(f"eval file {path} is missing; the overlap check needs every eval prompt.")
        for row in _read_jsonl(path):
            ids.update(str(row[k]) for k in ("task_id", "base_task_id", "scenario_id") if row.get(k))
            for field in ("perturbed_prompt", "original_instruction"):
                ngrams |= _ngrams(str(row.get(field) or ""))
    return ids, ngrams


def _ngrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(words[i : i + _OVERLAP_NGRAM]) for i in range(len(words) - _OVERLAP_NGRAM + 1)}


def find_eval_overlap(rows: list[dict[str, Any]], eval_ids: set[str], eval_ngrams: set[tuple[str, ...]]) -> list[str]:
    """Rows of the training file that share an id or an 8-word run with the eval sets."""
    hits = []
    for row in rows:
        ids = {str(row.get(k) or "") for k in ("task_id", "world_id")} - {""}
        text = " ".join(m["content"] for m in row["messages"] if m["role"] != "system")
        if ids & eval_ids or _ngrams(text) & eval_ngrams:
            hits.append(str(row.get("task_id") or row.get("world_id")))
    return hits


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset_card(manifest: dict[str, Any]) -> str:
    replay, fin, rule, fc = (
        manifest["replay"],
        manifest["final"],
        manifest["length_rule"],
        manifest.get("function_calling"),
    )
    runs = "\n".join(
        f"| `{r['name']}` | `{r['commit'][:12]}` | `{r['generator_hash'][:12]}` | {r['seed']} | {len(r['worlds'])} | "
        f"{r['counts']['clean']} |"
        for r in manifest["runs"]
    )
    models = next((r["models"] for r in manifest["runs"] if r.get("models")), {})
    model_lines = "\n".join(f"- {role}: `{name}`" for role, name in models.items())
    types = "\n".join(f"| {cat} | {n} |" for cat, n in fin["by_category"].items())
    fc_rows, fc_section = "", ""
    if fc:
        fc_rows = (
            f"{fin['function_calling_rows']} more are native function-calling chats, "
            f"{fin['function_calling_token_share']:.1%} of the tokens, which also carry `tools`. "
        )
        fc_section = (
            "## Native function calling\n\n"
            f"{fin['function_calling_rows']} rows of [{fc['dataset']}]({fc['url']}) ({fc['config']}, {fc['split']}, "
            f"revision `{fc['revision']}`), taken in a permutation fixed by seed {fc['seed']}. Each call becomes an "
            "assistant `tool_calls` entry and each result a `tool` message, and the tools are declared in `tools`, so "
            "the trained model's own chat template renders them; the source's system prompt, which teaches its XML "
            "call format, is dropped. Rows with a malformed, undeclared or unanswered call are left out. The source "
            f"is released under the {fc['license'].upper()} license by its authors; credit to them.\n\n"
        )
    return (
        f"---\nconfigs:\n- config_name: sft\n  data_files:\n  - split: train\n    path: {TRAIN_FILE}\n---\n\n"
        "# AppWorld-UL training data\n\n"
        f"The `sft` config holds {manifest['stages']['final']} chats for supervised fine-tuning. "
        f"{fin['synthetic_rows']} are synthetic AppWorld-UL episodes and {fin['replay_rows']} are general chat from "
        f"UltraChat, {fin['replay_token_share']:.1%} of the tokens. {fc_rows}Each row has `messages` and a `source` "
        "column, plus `task_id`, `world_id` and `category`.\n\n"
        "## How the synthetic rows were made\n\n"
        "A language model invents small personal-app worlds (apps, their API and a database) and writes tasks in "
        "them. Some tasks leave out a detail the user must be asked for, need a confirmation, rest on a wrong user "
        "belief, or take several steps. Each task is checked by running a reference solution against the database. "
        "A blind teacher model then solves every task in a sandbox, talking to a simulated user, and only episodes "
        "that reach the right database state, ask what they should and pass every hygiene check are kept. Rows "
        f"longer than {rule['max_tokens']:,} tokens of the trained model's tokenizer are left out "
        f"({len(rule['dropped_synthetic'])} row).\n\n"
        "| Run | Generator commit | Generator hash | Seed | Worlds | Clean rows |\n|---|---|---|---|---|---|\n"
        f"{runs}\n\n"
        f"Models:\n{model_lines}\n\n"
        "| Task type | Rows |\n|---|---|\n"
        f"{types}\n\n"
        "## General chat\n\n"
        f"{fin['replay_rows']} rows of [{replay['dataset']}]({replay['url']}) ({replay['split']}, revision "
        f"`{replay['revision']}`), sampled with seed {replay['seed']}. UltraChat is released under the "
        f"{replay['license'].upper()} license by its authors; credit to them.\n\n"
        f"{fc_section}"
        "## Evaluation overlap\n\n"
        "No row shares a task or world id, or any run of eight words, with the dev_ul_45 and test_ul_60 evaluation "
        "sets; the build fails if one does. The worlds, apps and tasks are synthetic: no AppWorld task, app, API "
        "doc or database text is included. Tool outputs repeat the descriptions of two utility APIs, `supervisor` "
        "and `api_docs`, as AppWorld's public Apache-2.0 code words them, because the sandbox keeps AppWorld's "
        "interface.\n\n"
        "## Rebuilding\n\n"
        f"`bash projects/appworld_ul/scripts/build_dataset_all.sh --mix {manifest['mix']}` at commit "
        f"`{manifest['built_at_commit'][:12]}` of the code rebuilds this mix and every run it holds; `manifest.json` "
        "beside the data records every stage and each file's sha256.\n"
    )


def resolve_mix(
    cfg: dict[str, Any], name: str | None
) -> tuple[str, list[dict[str, Any]], dict[str, Any], dict | None]:
    """The named mix's runs, its UltraChat replay and its function-calling source, each with the mix's row share
    (``None`` for a mix without function calling); raises on an unknown mix or run, or shares that leave no room."""
    name = name or cfg["default_mix"]
    if name not in cfg["mixes"]:
        raise SystemExit(f"mix {name!r} is not in the config; it lists {sorted(cfg['mixes'])}.")
    mix = cfg["mixes"][name]
    runs_by_name = {r["name"]: r for r in cfg["runs"]}
    unknown = [r for r in mix["runs"] if r not in runs_by_name]
    if unknown:
        raise SystemExit(f"mix {name!r} names runs {unknown} the config does not list.")
    replay = {**cfg["replay"], "fraction": float(mix["replay_fraction"])}
    fc_share = float(mix.get("function_calling_fraction", 0.0))
    function_calling = {**cfg["function_calling"], "fraction": fc_share} if fc_share else None
    if min(replay["fraction"], fc_share) < 0.0 or replay["fraction"] + fc_share >= 1.0:
        raise SystemExit(f"mix {name!r}: replay and function-calling shares must be >= 0 and sum below 1.")
    return name, [runs_by_name[r] for r in mix["runs"]], replay, function_calling


def _align_row_columns(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Unify row and message keys so Arrow infers a single schema across mixed tool-calling and plain chats."""
    if not rows:
        return []
    columns = sorted({key for row in rows for key in row})
    message_columns = sorted({key for row in rows for message in row["messages"] for key in message})
    return [
        {
            **{key: row.get(key) for key in columns},
            "messages": [{key: message.get(key) for key in message_columns} for message in row["messages"]],
        }
        for row in rows
    ]


def _rewrite_ul_think_format(rows: list[dict[str, Any]], think_format: str) -> list[dict[str, Any]]:
    """Rewrite think tags on ``appworld_ul`` assistant messages, leaving replay rows untouched."""
    rewritten: list[dict[str, Any]] = []
    for row in rows:
        if row.get("source", "appworld_ul") != "appworld_ul":
            rewritten.append(row)
            continue
        msgs = [
            {**m, "content": convert_think_tags(str(m.get("content") or ""), think_format)}
            if m.get("role") == "assistant"
            else m
            for m in row["messages"]
        ]
        rewritten.append({**row, "messages": msgs})
    return rewritten


def _build_from_train_jsonl(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    limit: dict[str, Any],
    max_tokens: int,
    max_turn_tokens: int | None,
) -> int:
    """Filter/rewrite an existing combined ``train.jsonl`` (UL rows filtered, replay rows untouched)."""
    if args.out is None:
        raise SystemExit("--out is required with --from-train-jsonl.")
    out = args.out.resolve()
    if out.suffix == ".jsonl":
        train_path, manifest_path = out, out.with_name("manifest.json")
    else:
        train_path, manifest_path = out / TRAIN_FILE, out / MANIFEST_FILE
    train_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    raw_rows = _read_jsonl(args.from_train_jsonl)
    ul_raw = [r for r in raw_rows if r.get("source") == "appworld_ul"]
    fc_rows = [r for r in raw_rows if r.get("source") != "appworld_ul" and r.get("tools")]
    chat_replay_rows = [r for r in raw_rows if r.get("source") != "appworld_ul" and not r.get("tools")]

    dropped_reasons: Counter[str] = Counter()
    ul_valid: list[dict[str, Any]] = []
    for row in ul_raw:
        norm_msgs, err = format_sft.normalize_conversation(row["messages"], max_code_blocks_per_turn=1)
        if norm_msgs is None:
            dropped_reasons[f"ul:{err}"] += 1
            continue
        if args.strict_platinum:
            plat_err = format_sft.check_strict_platinum(norm_msgs)
            if plat_err is not None:
                dropped_reasons[f"ul:{plat_err}"] += 1
                continue
        ul_valid.append(row)

    if args.think_format:
        ul_valid = _rewrite_ul_think_format(ul_valid, args.think_format)

    tokenizer = load_chat_tokenizer(limit)
    ul_fitting, too_long, synth_tokens = split_by_length(
        ul_valid, tokenizer, max_tokens, id_field="task_id", max_turn_tokens=max_turn_tokens
    )
    replay_too_long: list[dict[str, Any]] = []
    if args.ultrachat_max_tokens > 0 and chat_replay_rows:
        uc_cap = min(max_tokens, args.ultrachat_max_tokens)
        uc_source = cfg["replay"]["dataset"]
        uc_in = [r for r in chat_replay_rows if r.get("category") == "general_replay" or r.get("source") == uc_source]
        other_chat = [
            r for r in chat_replay_rows if not (r.get("category") == "general_replay" or r.get("source") == uc_source)
        ]
        uc_keep, replay_too_long, _ = split_by_length(uc_in, tokenizer, uc_cap, id_field="task_id")
        chat_replay_rows = [*uc_keep, *other_chat]
    cat_ratio_specs = list(args.max_category_ratio)
    if args.compositional_ratio_cap is not None:
        cat_ratio_specs.append(f"compositional={args.compositional_ratio_cap}")
    category_caps = format_sft._parse_category_ratios(cat_ratio_specs, max_normal_ratio=1.0)
    seed = int(cfg["replay"]["seed"])
    ul_capped, cat_dropped = format_sft._cap_category_ratios(
        ul_fitting, max_category_ratios=category_caps, seed=seed
    )
    for cat, count in cat_dropped.items():
        dropped_reasons[f"{cat}_ratio_cap"] += count

    extra_replay, extra_replay_counts = _fetch_extra_replay_pillars(args, cfg, tokenizer, max_tokens)
    non_fc = [*ul_capped, *chat_replay_rows, *extra_replay]
    random.Random(seed + 1).shuffle(non_fc)
    # Keep native tool-calling rows first so Arrow infers the tool_calls struct before null-only rows.
    final_rows = _align_row_columns([*fc_rows, *non_fc])

    eval_paths = [_REPO_ROOT / p for p in cfg.get("eval_jsonl", ()) if (_REPO_ROOT / p).is_file()]
    eval_ids, eval_ngrams = _eval_ids_and_ngrams(eval_paths)
    overlap = find_eval_overlap(final_rows, eval_ids, eval_ngrams)
    if overlap:
        raise SystemExit(f"{len(overlap)} training rows overlap the eval sets (ids or 8-word runs): {overlap[:10]}")

    train_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in final_rows), encoding="utf-8")

    row_tokens = {row["task_id"]: count_row_tokens(tokenizer, row) for row in final_rows}
    tokens: Counter[str] = Counter()
    for row in final_rows:
        tokens[row["source"]] += row_tokens[row["task_id"]]
    by_source = Counter(row["source"] for row in final_rows)
    manifest: dict[str, Any] = {
        "source_train_jsonl": str(args.from_train_jsonl),
        **({"think_format": args.think_format} if args.think_format else {}),
        "built_at_commit": _git_head(),
        "length_rule": {
            **limit,
            "max_tokens": max_tokens,
            **({"max_turn_tokens": max_turn_tokens} if max_turn_tokens is not None else {}),
            "dropped_synthetic": too_long,
            "dropped_replay_candidates": replay_too_long,
            "clean_rows_over": {str(n): sum(t > n for t in synth_tokens.values()) for n in _REPORTED_LENGTHS},
        },
        "stages": {
            "input_total": len(raw_rows),
            "input_ul": len(ul_raw),
            "valid_ul": len(ul_valid),
            "fit_max_tokens": len(ul_fitting),
            "after_caps": len(ul_capped),
            "dropped": dict(sorted(dropped_reasons.items())),
            "replay": len(chat_replay_rows),
            **extra_replay_counts,
            "function_calling": len(fc_rows),
            "final": len(final_rows),
        },
        "final": {
            "synthetic_rows": by_source.get("appworld_ul", 0),
            "replay_rows": len(chat_replay_rows),
            "function_calling_rows": len(fc_rows),
            "by_source": dict(by_source),
            "by_category": dict(Counter(row["category"] for row in final_rows).most_common()),
            "ul_by_category": dict(Counter(row["category"] for row in ul_capped).most_common()),
            "tokens": dict(tokens),
            "max_assistant_turn_tokens_ul": max(
                (max_assistant_turn_tokens(tokenizer, r["messages"]) for r in ul_capped), default=0
            ),
        },
        "token_weights": token_weight_report(final_rows, tokenizer),
        "row_tokens": row_tokens,
        "eval_overlap": {"checked_against": [*_EVAL_SPLITS, *(str(p) for p in eval_paths)], "rows": 0},
        "sha256": {train_path.name: _sha256(train_path)},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _say(
        f"[from-train-jsonl] {len(ul_raw)} UL -> {len(ul_valid)} valid -> {len(ul_fitting)} fit length -> "
        f"{len(ul_capped)} after caps + {len(chat_replay_rows)} replay + {len(fc_rows)} fc = {len(final_rows)} rows"
    )
    _say(f"[pillars] {_format_pillar_pct_line(manifest['token_weights'])}")
    _say(f"[out] {train_path} (manifest: {manifest_path})")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    limit = {
        **cfg["length_limit"],
        **({"tokenizer": args.tokenizer} if args.tokenizer else {}),
        **({"chat_template": str(args.chat_template)} if args.chat_template else {}),
    }
    if args.from_train_jsonl is not None:
        max_tokens = int(limit["max_tokens"] if args.max_tokens is None else args.max_tokens)
        return _build_from_train_jsonl(args, cfg, limit, max_tokens, args.max_turn_tokens)

    mix_name, run_cfgs, replay, function_calling = resolve_mix(cfg, args.mix)
    frac = replay["fraction"]
    fc_frac = function_calling["fraction"] if function_calling else 0.0
    # Shares are of the final rows; each source's count is drawn relative to the synthetic rows, which hold the rest.
    synth_frac = 1.0 - frac - fc_frac
    out: Path = (args.out or _PROJECT / ".cache/mixes" / mix_name).resolve()
    work = out.with_name(out.name + ".work")
    (out / TRAIN_FILE).parent.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    runs = [load_run(r) for r in run_cfgs]
    reject_shared_worlds(runs)
    mix_cfg = cfg["mixes"][mix_name]
    max_tokens = int(limit["max_tokens"] if args.max_tokens is None else args.max_tokens)
    raw_turn_cap = (
        args.max_turn_tokens
        if args.max_turn_tokens is not None
        else mix_cfg.get("max_turn_tokens", limit.get("max_turn_tokens"))
    )
    max_turn_tokens = int(raw_turn_cap) if raw_turn_cap is not None else None
    tokenizer = load_chat_tokenizer(limit)
    clean_rows = [row for r in runs for row in r["clean_rows"]]
    if args.think_format:
        clean_rows = _rewrite_ul_think_format(clean_rows, args.think_format)
    fitting, too_long, synth_tokens = split_by_length(
        clean_rows, tokenizer, max_tokens, id_field="task_id", max_turn_tokens=max_turn_tokens
    )
    clean_path = work / "clean_rows.jsonl"
    clean_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in fitting), encoding="utf-8")

    replay_args: list[str] = []
    replay_too_long: list[dict[str, Any]] = []
    if frac > 0:
        # Oversample replay candidates until at least ``need`` fit ``uc_cap``, so filtering never under-fills its share.
        need = int(round(frac / synth_frac * len(fitting)))
        uc_cap = min(max_tokens, args.ultrachat_max_tokens) if args.ultrachat_max_tokens > 0 else max_tokens
        pool, replay_too_long = _collect_fitting_replay(replay, need, tokenizer, uc_cap, max_tokens)
        pool_path = work / "replay_pool.jsonl"
        pool_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pool), encoding="utf-8")
        replay_args = [
            "--general-replay-jsonl",
            str(pool_path),
            # format_sft takes replay as a share of its own output, which holds no function-calling rows.
            "--replay-ratio",
            str(frac / (1.0 - fc_frac)),
            "--replay-conversation-field",
            "messages",
            "--replay-source",
            replay["dataset"],
        ]
    category_ratio_args: list[str] = []
    raw_cat_ratios = {**(cfg.get("max_category_ratios") or {}), **(mix_cfg.get("max_category_ratios") or {})}
    cat_ratio_specs = list(args.max_category_ratio)
    if args.compositional_ratio_cap is not None:
        cat_ratio_specs.append(f"compositional={args.compositional_ratio_cap}")
    if cat_ratio_specs:
        raw_cat_ratios.update(
            format_sft._parse_category_ratios(cat_ratio_specs, max_normal_ratio=cfg["max_normal_ratio"])
        )
    for cat, ratio in sorted(raw_cat_ratios.items()):
        category_ratio_args.extend(["--max-category-ratio", f"{cat}={ratio}"])
    train_path = out / TRAIN_FILE
    summary_path = work / "format_summary.json"
    with contextlib.redirect_stdout(io.StringIO()):
        format_sft.main(
            [
                "--input-jsonl",
                str(clean_path),
                "--output-jsonl",
                str(train_path),
                "--conversation-field",
                "messages",
                "--max-normal-ratio",
                str(cfg["max_normal_ratio"]),
                *category_ratio_args,
                "--seed",
                str(replay["seed"]),
                "--source-columns",
                *(["--strict-platinum"] if args.strict_platinum else []),
                "--summary-out",
                str(summary_path),
                *replay_args,
            ]
        )
    fmt = json.loads(summary_path.read_text(encoding="utf-8"))

    final_rows = _read_jsonl(train_path)
    extra_replay_rows, extra_replay_counts = _fetch_extra_replay_pillars(args, cfg, tokenizer, max_tokens)
    fc_rejected: dict[str, int] = {}
    fc_rows: list[dict[str, Any]] = []
    if function_calling:
        synthetic = sum(r["source"] == "appworld_ul" for r in final_rows)
        fc_rows, fc_rejected = fetch_function_calling(
            function_calling, int(round(fc_frac / synth_frac * synthetic)), tokenizer, max_tokens
        )
        fc_rows = [
            {
                **row,
                "source": function_calling["dataset"],
                "task_id": f"function_calling_{row['id']}",
                "world_id": "function_calling",
                "category": "function_calling",
            }
            for row in fc_rows
        ]
    if fc_rows or extra_replay_rows:
        if extra_replay_rows:
            final_rows = [*final_rows, *extra_replay_rows]
            random.Random(int(replay["seed"]) + 2).shuffle(final_rows)
        # Infer native-call types in the first JSON reader batch, before rows with only null call fields.
        final_rows = _align_row_columns([*fc_rows, *final_rows])
        train_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in final_rows), encoding="utf-8"
        )
    eval_ids, eval_ngrams = _eval_ids_and_ngrams([_REPO_ROOT / p for p in cfg["eval_jsonl"]])
    overlap = find_eval_overlap(final_rows, eval_ids, eval_ngrams)
    if overlap:
        train_path.unlink()
        raise SystemExit(f"{len(overlap)} training rows overlap the eval sets (ids or 8-word runs): {overlap[:10]}")

    row_tokens = {row["task_id"]: count_row_tokens(tokenizer, row) for row in final_rows}
    tokens = Counter()
    for row in final_rows:
        tokens[row["source"]] += row_tokens[row["task_id"]]
    by_source = Counter(row["source"] for row in final_rows)
    manifest: dict[str, Any] = {
        "mix": mix_name,
        "built_at_commit": _git_head(),
        "runs": [{k: v for k, v in r.items() if k not in ("clean_rows", "tasks")} for r in runs],
        "replay": replay,
        **({"function_calling": function_calling} if function_calling else {}),
        "length_rule": {
            **limit,
            "max_tokens": max_tokens,
            **({"max_turn_tokens": max_turn_tokens} if max_turn_tokens is not None else {}),
            "dropped_synthetic": too_long,
            "dropped_replay_candidates": replay_too_long,
            **({"rejected_function_calling_candidates": fc_rejected} if function_calling else {}),
            "clean_rows_over": {str(n): sum(t > n for t in synth_tokens.values()) for n in _REPORTED_LENGTHS},
        },
        "stages": {
            "episodes": sum(r["counts"]["episodes"] for r in runs),
            "passing": sum(r["counts"]["passing"] for r in runs),
            "clean": len(clean_rows),
            "fit_max_tokens": len(fitting),
            "deduped": fmt["deduped_ul_rows"],
            "after_caps": fmt["train_ul_rows"],
            "dropped": fmt["dropped_reasons"],
            "replay": fmt["train_replay_rows"],
            **extra_replay_counts,
            **({"function_calling": by_source[function_calling["dataset"]]} if function_calling else {}),
            "final": len(final_rows),
        },
        "final": {
            "synthetic_rows": by_source.get("appworld_ul", 0),
            "replay_rows": by_source.get(replay["dataset"], 0),
            "by_category": dict(Counter(row["category"] for row in final_rows).most_common()),
            "tokens": dict(tokens),
            "replay_token_share": round(tokens.get(replay["dataset"], 0) / max(1, sum(tokens.values())), 4),
        },
        "token_weights": token_weight_report(final_rows, tokenizer),
        "row_tokens": row_tokens,
        "eval_overlap": {"checked_against": [*_EVAL_SPLITS, *cfg["eval_jsonl"]], "rows": 0},
    }
    if function_calling:
        fc_tokens = tokens[function_calling["dataset"]]
        manifest["final"]["function_calling_rows"] = by_source[function_calling["dataset"]]
        manifest["final"]["function_calling_token_share"] = round(fc_tokens / max(1, sum(tokens.values())), 4)
    (out / "README.md").write_text(_dataset_card(manifest), encoding="utf-8")
    manifest["sha256"] = {p.relative_to(out).as_posix(): _sha256(p) for p in (train_path, out / "README.md")}
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    for r in runs:
        c = r["counts"]
        _say(
            f"[{r['name']}] {c['episodes']} episodes -> {c['passing']} passing -> {c['clean']} clean "
            f"({c['review_dropped']} review rows dropped, {len(r['regrade_flips_not_admitted'])} re-grade flips not admitted)"
        )
    st = manifest["stages"]
    _say(
        f"[mix] {st['clean']} clean -> {st['fit_max_tokens']} within {max_tokens} tokens "
        f"(dropped {[d['id'] for d in too_long]}) -> {st['deduped']} deduped -> {st['after_caps']} after caps {st['dropped']} "
        f"+ {st['replay']} replay + {st.get('function_calling', 0)} function calling = {st['final']} rows; "
        f"replay token share {manifest['final']['replay_token_share']:.1%}; "
        f"eval overlap 0"
    )
    _say(f"[pillars] {_format_pillar_pct_line(manifest['token_weights'])}")
    _say(f"[out] {out} ({TRAIN_FILE}, {MANIFEST_FILE}, README.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
