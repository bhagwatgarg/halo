#!/usr/bin/env python
"""Build the SFT training set: the clean episodes of every run in the runs config plus seeded general-chat replay.

The output folder is the training-data Hub repo's ``sft`` config (``data/sft/train.jsonl``, ``README.md``) with a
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
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.runtime import values_equal  # noqa: E402
from projects.appworld_ul.compiler.schema_helpers import parse_iso_datetime  # noqa: E402
from projects.appworld_ul.scripts import format_sft  # noqa: E402
from projects.appworld_ul.scripts.build_dataset import generator_hash  # noqa: E402
from projects.appworld_ul.scripts.rollout import is_clean_pass, is_passing_episode  # noqa: E402

_PROJECT = _REPO_ROOT / "projects/appworld_ul"
_DEFAULT_CONFIG = _PROJECT / "configs/sft_runs.yaml"
_EVAL_MANIFESTS = _PROJECT / "configs/eval_manifests.json"
_EVAL_SPLITS = ("dev_ul_45", "test_ul_60")
# Words in a row the eval prompts may not share: long enough that ordinary phrasing never collides.
_OVERLAP_NGRAM = 8
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_WORLD_SEED_RE = re.compile(r"_w(\d+)$")
_THINK_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.DOTALL)
_FENCE_RE = re.compile(r"```.*?(?:```|$)", re.DOTALL)
# Training lengths whose row counts the manifest reports beside the one the rule applies.
_REPORTED_LENGTHS = (16384, 20480, 24576, 32768)
# Where the SFT config lives in the training-data repo; a GRPO config sits beside it.
TRAIN_FILE = "data/sft/train.jsonl"
MANIFEST_FILE = "data/sft/manifest.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=_PROJECT / ".cache/train_mix", help="Hub dataset folder to write.")
    parser.add_argument(
        "--replay-frac", type=float, default=None, help="Share of rows that are replay (config default)."
    )
    parser.add_argument(
        "--max-tokens", type=int, default=None, help="Drop rows longer than this many tokens (config default)."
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


def fetch_replay(replay: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """Download the pinned replay split and return ``count`` seeded rows as ``{id, messages}``."""
    try:
        from datasets import load_dataset  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit(
            "The replay step needs `datasets` (in the Halo image, and pinned in requirements-appworld.txt): "
            "run inside the image, or `uv pip install -r projects/appworld_ul/requirements-appworld.txt`."
        ) from exc
    kwargs = {"split": replay["split"], "revision": replay["revision"]}
    if replay.get("config"):
        kwargs["name"] = replay["config"]
    ds = load_dataset(replay["dataset"], **kwargs)
    picked = ds.select(sample_replay_indices(len(ds), count, int(replay["seed"])))
    return [{"id": str(r["prompt_id"]), "messages": r["messages"]} for r in picked]


def _tool_call_messages(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Convert one Hermes row to the OpenAI-native tool message schema, or reject it."""
    tools = row.get("tools")
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            return None
    if not isinstance(tools, list) or not tools:
        return None
    names = {
        str(t.get("function", {}).get("name"))
        for t in tools
        if isinstance(t, Mapping) and isinstance(t.get("function"), Mapping)
    }
    if len(names) != len(tools) or not all(isinstance(t, Mapping) for t in tools):
        return None
    messages: list[dict[str, Any]] = []
    pending: list[str] = []
    for raw in row.get("conversations", []):
        if not isinstance(raw, Mapping):
            return None
        role = {"human": "user", "gpt": "assistant", "system": "system", "tool": "tool"}.get(str(raw.get("from")))
        value = raw.get("value")
        if role is None or not isinstance(value, str) or not value.strip():
            return None
        if role == "assistant":
            calls = []
            spans = list(_TOOL_CALL_RE.finditer(value))
            visible = _TOOL_CALL_RE.sub("", value).strip()
            for index, match in enumerate(spans):
                try:
                    payload = json.loads(match.group(1))
                    name = str(payload["name"])
                    arguments = payload["arguments"]
                    if name not in names or not isinstance(arguments, Mapping):
                        return None
                    json.dumps(arguments, allow_nan=False)
                except (KeyError, TypeError, ValueError):
                    return None
                call_id = f"call_{row.get('id', 'row')}_{len(pending) + index}"
                pending.append(call_id)
                calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments, separators=(",", ":"))},
                    }
                )
            message: dict[str, Any] = {"role": role, "content": visible}
            if calls:
                message["tool_calls"] = calls
            messages.append(message)
        elif role == "tool":
            if not pending:
                return None
            messages.append({"role": role, "tool_call_id": pending.pop(0), "content": value})
        else:
            messages.append({"role": role, "content": value})
    return {"id": str(row.get("id", "")), "messages": messages, "tools": tools}


def fetch_function_replay(replay: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """Fetch and validate native function-calling rows from a pinned dataset revision."""
    if count <= 0:
        return []
    try:
        from datasets import load_dataset  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit("The function-calling replay step needs `datasets`.") from exc
    ds = load_dataset(replay["dataset"], name=replay["config"], split=replay["split"], revision=replay["revision"])
    rows = []
    for index in sample_replay_indices(len(ds), min(len(ds), count * 2 + 10), int(replay["seed"])):
        converted = _tool_call_messages(ds[index])
        if converted is not None:
            rows.append(converted)
        if len(rows) >= count:
            break
    return rows


def load_chat_tokenizer(limit: dict[str, Any]) -> Any:
    """The trained model's tokenizer at its pinned revision, as Halo SFT loads it (default regex, own template)."""
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit(
            "The length rule needs `transformers` and `jinja2` (in the Halo image, and pinned in "
            "requirements-appworld.txt): `uv pip install -r projects/appworld_ul/requirements-appworld.txt`."
        ) from exc
    recipe = yaml.safe_load((_REPO_ROOT / limit["sft_recipe"]).read_text(encoding="utf-8"))
    return AutoTokenizer.from_pretrained(recipe["model_name_or_path"], revision=limit["tokenizer_revision"])


def count_chat_tokens(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    """Tokens of ``messages`` rendered through the tokenizer's chat template."""
    enc = tokenizer.apply_chat_template(messages, tokenize=True)
    return len(enc["input_ids"] if isinstance(enc, Mapping) else enc)


def count_row_tokens(tokenizer: Any, row: Mapping[str, Any]) -> int:
    """Count a row through the model template, passing native tool declarations when present."""
    kwargs = {"tools": row["tools"]} if row.get("tools") else {}
    enc = tokenizer.apply_chat_template(row["messages"], tokenize=True, **kwargs)
    return len(enc["input_ids"] if isinstance(enc, Mapping) else enc)


def split_by_length(
    rows: list[dict[str, Any]], tokenizer: Any, max_tokens: int, *, id_field: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Keep the rows whose rendered conversation fits ``max_tokens``; return kept, dropped and every row's count."""
    kept, dropped, counts = [], [], {}
    for row in rows:
        if row.get("tools"):
            n = count_row_tokens(tokenizer, row)
        else:
            msgs, _ = format_sft.normalize_conversation(row["messages"], max_code_blocks_per_turn=None)
            n = count_chat_tokens(tokenizer, msgs or row["messages"])
        counts[str(row[id_field])] = n
        if n <= max_tokens:
            kept.append(row)
        else:
            dropped.append({"id": str(row[id_field]), "tokens": n})
    return kept, dropped, counts


def split_assistant_tokens(tokenizer: Any, content: str) -> dict[str, int]:
    """Tokens of one assistant message by part: ``<think>`` reasoning, fenced tool-call code, and the visible reply."""
    think = "".join(_THINK_RE.findall(content))
    rest = _THINK_RE.sub("", content)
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
    for row in rows:
        n = 0
        for msg in row["messages"]:
            if msg["role"] == "assistant":
                split = split_assistant_tokens(tokenizer, msg["content"])
                parts.update(split)
                n += sum(split.values())
        trained.append(n)
        by_type[row["category"]] += n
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
    }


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
    replay, function_replay = manifest["replay"], manifest["function_calling"]
    fin, rule = manifest["final"], manifest["length_rule"]
    runs = "\n".join(
        f"| `{r['name']}` | `{r['commit'][:12]}` | `{r['generator_hash'][:12]}` | {r['seed']} | {len(r['worlds'])} | "
        f"{r['counts']['clean']} |"
        for r in manifest["runs"]
    )
    models = next((r["models"] for r in manifest["runs"] if r.get("models")), {})
    model_lines = "\n".join(f"- {role}: `{name}`" for role, name in models.items())
    types = "\n".join(f"| {cat} | {n} |" for cat, n in fin["by_category"].items())
    return (
        f"---\nconfigs:\n- config_name: sft\n  data_files:\n  - split: train\n    path: {TRAIN_FILE}\n---\n\n"
        "# AppWorld-UL training data\n\n"
        f"The `sft` config holds {manifest['stages']['final']} chats for supervised fine-tuning. "
        f"{fin['synthetic_rows']} are synthetic AppWorld-UL episodes, {fin['replay_rows']} are general chat from "
        f"UltraChat, and {fin['function_calling_rows']} are native function-calling conversations. UltraChat holds "
        f"{fin['replay_token_share']:.1%} and function-calling holds "
        f"{fin['function_calling_token_share']:.1%} of the tokens. "
        "Each row has `messages` and a `source` column, "
        "plus `task_id`, `world_id` and `category`.\n\n"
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
        "## Native function calling\n\n"
        f"{manifest['final']['function_calling_rows']} rows from "
        f"[{function_replay['dataset']}]({function_replay['url']}) "
        f"({function_replay['config']}, revision `{function_replay['revision']}`), sampled with seed "
        f"{function_replay['seed']}. The source is released under Apache-2.0. Rows carry `tools`, assistant "
        "`tool_calls`, "
        "and `tool` messages so the model's own chat template renders native calls. Malformed calls and calls to "
        "undefined "
        "tools are dropped.\n\n"
        "## Evaluation overlap\n\n"
        "No row shares a task or world id, or any run of eight words, with the dev_ul_45 and test_ul_60 evaluation "
        "sets; the build fails if one does. The worlds, apps and tasks are synthetic: no AppWorld task, app, API "
        "doc or database text is included. Tool outputs repeat the descriptions of two utility APIs, `supervisor` "
        "and `api_docs`, as AppWorld's public Apache-2.0 code words them, because the sandbox keeps AppWorld's "
        "interface.\n\n"
        "## Rebuilding\n\n"
        f"`bash projects/appworld_ul/scripts/build_dataset_all.sh` at commit `{manifest['built_at_commit'][:12]}` of "
        "the code rebuilds every run and this mix; `manifest.json` beside the data records every stage and each "
        "file's sha256.\n"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    replay = dict(cfg["replay"])
    frac = float(replay["fraction"] if args.replay_frac is None else args.replay_frac)
    function_replay = dict(
        cfg.get(
            "function_calling",
            {
                "dataset": "function_calling",
                "url": "https://example.org/function-calling",
                "config": "default",
                "split": "train",
                "revision": "",
                "license": "apache-2.0",
                "fraction": 0.0,
                "seed": 314159,
            },
        )
    )
    function_frac = float(function_replay["fraction"])
    if not 0.0 <= frac < 1.0:
        raise SystemExit("--replay-frac must be in [0, 1).")
    out: Path = args.out.resolve()
    work = out.with_name(out.name + ".work")
    (out / TRAIN_FILE).parent.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    runs = [load_run(r) for r in cfg["runs"]]
    reject_shared_worlds(runs)
    limit = dict(cfg["length_limit"])
    max_tokens = int(limit["max_tokens"] if args.max_tokens is None else args.max_tokens)
    tokenizer = load_chat_tokenizer(limit)
    clean_rows = [row for r in runs for row in r["clean_rows"]]
    fitting, too_long, synth_tokens = split_by_length(clean_rows, tokenizer, max_tokens, id_field="task_id")
    clean_path = work / "clean_rows.jsonl"
    clean_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in fitting), encoding="utf-8")

    replay_args: list[str] = []
    replay_too_long: list[dict[str, Any]] = []
    if frac > 0:
        # Draw a margin over the rows the mix takes, so replay rows that are too long cannot shrink its share.
        need = int(round(frac / (1.0 - frac - function_frac) * len(fitting)))
        pool, replay_too_long, _ = split_by_length(
            fetch_replay(replay, need + need // 10 + 5), tokenizer, max_tokens, id_field="id"
        )
        pool_path = work / "replay_pool.jsonl"
        pool_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pool), encoding="utf-8")
        replay_args = [
            "--general-replay-jsonl",
            str(pool_path),
            "--replay-ratio",
            str(frac / (1.0 - function_frac)),
            "--replay-conversation-field",
            "messages",
            "--replay-source",
            replay["dataset"],
        ]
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
                "--seed",
                str(replay["seed"]),
                "--source-columns",
                "--summary-out",
                str(summary_path),
                *replay_args,
            ]
        )
    fmt = json.loads(summary_path.read_text(encoding="utf-8"))

    final_rows = _read_jsonl(train_path)
    synthetic_count = sum(r["source"] == "appworld_ul" for r in final_rows)
    function_need = int(round(function_frac / (1.0 - frac - function_frac) * synthetic_count))
    function_pool = fetch_function_replay(function_replay, function_need)
    function_fit, function_too_long, _ = split_by_length(function_pool, tokenizer, max_tokens, id_field="id")
    function_rows = function_fit[:function_need]
    for row in function_rows:
        row.update(
            {
                "task_id": f"function_calling_{row['id']}",
                "world_id": "function_calling",
                "source": function_replay["dataset"],
                "category": "function_calling",
            }
        )
    with train_path.open("a", encoding="utf-8") as handle:
        for row in function_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    final_rows.extend(function_rows)
    eval_ids, eval_ngrams = _eval_ids_and_ngrams([_REPO_ROOT / p for p in cfg["eval_jsonl"]])
    overlap = find_eval_overlap(final_rows, eval_ids, eval_ngrams)
    if overlap:
        train_path.unlink()
        raise SystemExit(f"{len(overlap)} training rows overlap the eval sets (ids or 8-word runs): {overlap[:10]}")

    row_tokens = {str(row.get("task_id") or row.get("id")): count_row_tokens(tokenizer, row) for row in final_rows}
    tokens = Counter()
    for row in final_rows:
        tokens[row["source"]] += row_tokens[str(row.get("task_id") or row.get("id"))]
    replay_tokens = tokens.get(replay["dataset"], 0)
    by_source = Counter(row["source"] for row in final_rows)
    manifest: dict[str, Any] = {
        "built_at_commit": _git_head(),
        "runs": [{k: v for k, v in r.items() if k not in ("clean_rows", "tasks")} for r in runs],
        "replay": {**replay, "fraction": frac},
        "function_calling": {**function_replay, "fraction": function_frac},
        "length_rule": {
            **limit,
            "max_tokens": max_tokens,
            "dropped_synthetic": too_long,
            "dropped_replay_candidates": replay_too_long,
            "dropped_function_candidates": function_too_long,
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
            "function_calling": len(function_rows),
            "final": len(final_rows),
        },
        "final": {
            "synthetic_rows": by_source.get("appworld_ul", 0),
            "replay_rows": by_source.get(replay["dataset"], 0),
            "function_calling_rows": by_source.get(function_replay["dataset"], 0),
            "by_category": dict(Counter(row["category"] for row in final_rows).most_common()),
            "tokens": dict(tokens),
            "replay_token_share": round(replay_tokens / max(1, sum(tokens.values())), 4),
            "function_calling_token_share": round(
                tokens.get(function_replay["dataset"], 0) / max(1, sum(tokens.values())), 4
            ),
        },
        "token_weights": token_weight_report(final_rows, tokenizer),
        "row_tokens": row_tokens,
        "eval_overlap": {"checked_against": [*_EVAL_SPLITS, *cfg["eval_jsonl"]], "rows": 0},
    }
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
        f"+ {st['replay']} replay = {st['final']} rows; replay token share {manifest['final']['replay_token_share']:.1%}; "
        f"eval overlap 0"
    )
    _say(f"[out] {out} ({TRAIN_FILE}, {MANIFEST_FILE}, README.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
