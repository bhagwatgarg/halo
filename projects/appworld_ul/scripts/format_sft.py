#!/usr/bin/env python
"""Format AppWorld-UL SFT episodes (plus optional general replay) into Halo 1.3.0 JSONL."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.scaffold.protocol import (  # noqa: E402
    NO_VALID_CODE_OBSERVATION_MARKER,
    count_code_blocks,
    extract_think_blocks,
    has_unbalanced_think_tags,
    strip_think_blocks,
)

_VALID_ROLES = frozenset({"system", "user", "assistant"})
_ROLE_ALIASES: dict[str, str] = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "model": "assistant",
}
_AUTO_CONV_FIELDS: tuple[str, ...] = ("prompt", "messages", "conversations")
_CHARS_PER_TOKEN_EST = 3.5
_HARDCODED_TOKEN_RE = re.compile(r"['\"](?:Bearer\s+)?(?:eyJ[A-Za-z0-9_.-]{10,}|tok_[A-Za-z0-9_-]{8,})['\"]")
_PAGE_LIMIT_RE = re.compile(r"(?:\b|['\"])(?:page_limit|pageLimit)['\"]?\s*[:=]\s*(\d+)\b")
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_OBS_ERROR_RE = re.compile(
    r"\b(?:HTTP\s*401|HTTP\s*422|Traceback|ExecutionError|SecurityError|"
    r"ERR_UNAUTHORIZED|ERR_INVALID_PARAM|ERR_EXTRA_PARAM|ERR_SCHEMA_VALIDATION)\b"
)
_PLATINUM_MAX_SINGLE_THINK_CHARS = 1800
_PLATINUM_MAX_AVG_THINK_CHARS = 850


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Format AppWorld-UL filtered episodes into Halo 1.3.0 uniform-schema SFT JSONL."
    )
    parser.add_argument("--input-jsonl", nargs="+", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--conversation-field", default="prompt")
    parser.add_argument("--exclude-world-ids", nargs="*", default=[])
    parser.add_argument("--exclude-worlds-from-jsonl", nargs="*", type=Path, default=[])
    parser.add_argument("--holdout-world-fraction", type=float, default=0.0)
    parser.add_argument("--holdout-out", type=Path, default=None)
    parser.add_argument("--max-normal-ratio", type=float, default=0.20)
    parser.add_argument(
        "--max-category-ratio",
        action="append",
        default=[],
        help="Optional per-category share cap as category=ratio (e.g. compositional=0.25); repeatable.",
    )
    parser.add_argument(
        "--max-domain-ratio",
        type=float,
        default=1.0,
        help="Largest share of rows one domain may hold (domain = world_id without its _w<seed> suffix); 1.0 keeps all.",
    )
    parser.add_argument("--general-replay-jsonl", type=Path, default=None)
    parser.add_argument("--replay-ratio", type=float, default=0.0)
    parser.add_argument("--replay-conversation-field", default=None)
    parser.add_argument("--replay-source", default="general_replay", help="Source name written on replay rows.")
    parser.add_argument(
        "--source-columns",
        action="store_true",
        help="Also write source, task_id, world_id and category on every row (a Hub dataset that credits its sources).",
    )
    parser.add_argument("--warn-max-tokens", type=int, default=16384)
    parser.add_argument("--max-code-blocks-per-turn", type=int, default=1)
    parser.add_argument("--strict-platinum", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metadata-out", type=Path, default=None)
    parser.add_argument("--summary-out", type=Path, default=None)
    return parser.parse_args(argv)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parsed = json.loads(line)
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def _extract_world_id(row: Mapping[str, Any]) -> str:
    direct = row.get("world_id")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    spec = row.get("spec")
    if isinstance(spec, Mapping):
        spec_wid = spec.get("world_id")
        if isinstance(spec_wid, str) and spec_wid.strip():
            return spec_wid.strip()
    spec_json = row.get("spec_json")
    if isinstance(spec_json, str) and spec_json.strip():
        try:
            parsed = json.loads(spec_json)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("world_id"), str) and parsed["world_id"].strip():
                return parsed["world_id"].strip()
        except json.JSONDecodeError:
            pass
    for fallback_key in ("scenario_id", "task_id"):
        val = row.get(fallback_key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def collect_excluded_world_ids(
    raw_items: Sequence[str],
    jsonl_paths: Sequence[Path],
) -> set[str]:
    excluded: set[str] = set()
    for item in raw_items:
        text = str(item).strip()
        if not text:
            continue
        maybe_path = Path(text)
        if maybe_path.is_file():
            for line in maybe_path.read_text(encoding="utf-8").splitlines():
                for part in line.split(","):
                    if part.strip():
                        excluded.add(part.strip())
        else:
            for part in text.split(","):
                if part.strip():
                    excluded.add(part.strip())
    for path in jsonl_paths:
        if not path.is_file():
            continue
        for row in _read_jsonl(path):
            wid = _extract_world_id(row)
            if wid:
                excluded.add(wid)
    return excluded


def normalize_conversation(
    raw_messages: Any,
    *,
    max_code_blocks_per_turn: int | None = 1,
) -> tuple[list[dict[str, str]] | None, str | None]:
    """Validate and normalize a conversation list to strict Halo ``role``/``content`` dicts."""
    if not isinstance(raw_messages, list) or not raw_messages:
        return None, "empty_or_non_list_messages"
    normalized: list[dict[str, str]] = []
    has_assistant = False
    for msg in raw_messages:
        if not isinstance(msg, Mapping):
            return None, "non_dict_message"
        raw_role = msg.get("role") if "role" in msg else msg.get("from")
        raw_content = msg.get("content") if "content" in msg else msg.get("value")
        role_key = str(raw_role or "").strip().lower()
        role = _ROLE_ALIASES.get(role_key)
        if role not in _VALID_ROLES:
            return None, f"invalid_role:{role_key or 'missing'}"
        if not isinstance(raw_content, str) or not raw_content.strip():
            return None, "empty_or_non_string_content"
        if role == "assistant":
            has_assistant = True
            if max_code_blocks_per_turn is not None:
                if has_unbalanced_think_tags(raw_content):
                    return None, "unbalanced_think_tags"
                if not strip_think_blocks(raw_content):
                    return None, "empty_visible_assistant_turn"
                blocks = count_code_blocks(raw_content)
                if blocks == 0:
                    return None, "zero_code_block_assistant_turn"
                if blocks > max_code_blocks_per_turn:
                    return None, "multi_block_assistant_turn"
        elif role == "user" and max_code_blocks_per_turn is not None:
            if NO_VALID_CODE_OBSERVATION_MARKER in raw_content:
                return None, "no_valid_code_observation"
        normalized.append({"role": role, "content": raw_content})
    if not has_assistant:
        return None, "missing_assistant_turn"
    return normalized, None


def check_strict_platinum(messages: Sequence[Mapping[str, Any]]) -> str | None:
    """Return a deterministic rejection reason if a UL rollout violates any strict-platinum hygiene gate."""
    think_total = 0
    assistant_turns = 0
    for msg in messages:
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        if role == "user":
            if _OBS_ERROR_RE.search(content):
                return "strict_platinum:observation_error"
            continue
        if role != "assistant":
            continue
        assistant_turns += 1
        if "[THINK]" in content or "[/THINK]" in content:
            return "strict_platinum:bracket_think_leak"
        if has_unbalanced_think_tags(content):
            return "strict_platinum:unbalanced_think"
        if count_code_blocks(content) == 0:
            return "strict_platinum:zero_code_turn"
        if _HARDCODED_TOKEN_RE.search(content):
            return "strict_platinum:hardcoded_token"
        for code_match in _CODE_BLOCK_RE.finditer(strip_think_blocks(content)):
            if any(int(m.group(1)) > 20 for m in _PAGE_LIMIT_RE.finditer(code_match.group(1))):
                return "strict_platinum:page_limit_gt_20"
        for block in extract_think_blocks(content):
            if len(block) > _PLATINUM_MAX_SINGLE_THINK_CHARS:
                return "strict_platinum:verbose_think_single"
            think_total += len(block)
    if assistant_turns and (think_total / assistant_turns) > _PLATINUM_MAX_AVG_THINK_CHARS:
        return "strict_platinum:verbose_think_avg"
    return None


def _extract_raw_conversation(row: Mapping[str, Any], preferred_field: str | None = None) -> Any:
    if preferred_field:
        return row.get(preferred_field)
    for field_name in _AUTO_CONV_FIELDS:
        if field_name in row:
            return row.get(field_name)
    return None


def _episode_quality_key(row: Mapping[str, Any]) -> tuple[int, float, int, float]:
    hygiene = row.get("hygiene")
    hygiene_clean = bool(hygiene.get("hygiene_clean", True)) if isinstance(hygiene, Mapping) else True
    reward = float(row.get("reward", 0.0) or 0.0)
    turns_used = int(row.get("turns_used", 0) or 0)
    interaction_f1 = float(row.get("interaction_f1", 0.0) or 0.0)
    return (int(hygiene_clean), reward, -turns_used, interaction_f1)


def estimate_tokens(messages: Sequence[Mapping[str, str]]) -> tuple[int, int]:
    chars = sum(len(m["content"]) for m in messages)
    return chars, int(math.ceil(chars / _CHARS_PER_TOKEN_EST))


def _deduplicate_ul_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    best_by_task: dict[str, dict[str, Any]] = {}
    passthrough: list[dict[str, Any]] = []
    for row in rows:
        tid = str(row.get("task_id") or "").strip()
        if not tid:
            passthrough.append(row)
            continue
        prev = best_by_task.get(tid)
        if prev is None or _episode_quality_key(row) > _episode_quality_key(prev):
            best_by_task[tid] = row
    ordered = [best_by_task[tid] for tid in sorted(best_by_task)]
    ordered.extend(passthrough)
    return ordered


def _split_holdout_worlds(
    records: Sequence[dict[str, Any]],
    *,
    holdout_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    if holdout_fraction <= 0.0 or not records:
        return list(records), [], set()
    worlds = sorted({str(r["world_id"]) for r in records if str(r["world_id"])})
    if len(worlds) <= 1:
        return list(records), [], set()
    rng = random.Random(seed)
    shuffled = list(worlds)
    rng.shuffle(shuffled)
    raw_count = int(round(len(shuffled) * holdout_fraction))
    n_holdout = max(1, min(len(shuffled) - 1, raw_count))
    holdout_worlds = set(shuffled[:n_holdout])
    train_recs = [r for r in records if r["world_id"] not in holdout_worlds]
    holdout_recs = [r for r in records if r["world_id"] in holdout_worlds]
    return train_recs, holdout_recs, holdout_worlds


def _parse_category_ratios(raw_items: Sequence[str], *, max_normal_ratio: float) -> dict[str, float]:
    caps: dict[str, float] = {"normal": float(max_normal_ratio)}
    for item in raw_items:
        cat, sep, val = str(item).partition("=")
        cat = cat.strip()
        if not sep or not cat:
            raise ValueError(f"Invalid --max-category-ratio {item!r}; expected 'category=ratio'.")
        ratio = float(val.strip())
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"Category ratio for {cat!r} must be in [0, 1], got {ratio}.")
        caps[cat] = ratio
    return caps


def _is_causal_two_round(row: Mapping[str, Any]) -> bool:
    ut = str(row.get("unified_type") or "")
    if ut == "causal_two_round":
        return True
    tid = str(row.get("task_id") or "")
    return "_causa" in tid or "causal_two_round" in tid


def _cap_category_ratios(
    records: Sequence[dict[str, Any]],
    *,
    max_category_ratios: Mapping[str, float],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Cap each named category to at most its share of the remaining rows, iterating until every cap holds."""
    caps = {str(cat): float(ratio) for cat, ratio in max_category_ratios.items() if float(ratio) < 1.0}
    if not caps or not records:
        return list(records), {}
    uncapped = [r for r in records if r["category"] not in caps]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for cat in sorted(caps):
        cat_recs = sorted((r for r in records if r["category"] == cat), key=lambda r: str(r["task_id"]))
        random.Random(seed).shuffle(cat_recs)
        if cat == "compositional":
            # Keep causal_two_round rows ahead of 1-ask multi_gap/multi_slot rows when trimming compositional.
            cat_recs.sort(key=lambda r: not _is_causal_two_round(r))
        by_cat[cat] = cat_recs
    dropped: dict[str, int] = {}
    changed = True
    while changed:
        changed = False
        for cat in sorted(caps):
            cat_recs = by_cat[cat]
            if not cat_recs:
                continue
            ratio = caps[cat]
            if ratio <= 0.0:
                limit = 0
            else:
                other = len(uncapped) + sum(len(v) for k, v in by_cat.items() if k != cat)
                limit = int(math.floor((ratio / (1.0 - ratio)) * other))
            if len(cat_recs) > limit:
                dropped[cat] = dropped.get(cat, 0) + (len(cat_recs) - limit)
                by_cat[cat] = cat_recs[:limit]
                changed = True
    if not dropped:
        return list(records), {}
    kept = list(uncapped)
    for cat in sorted(by_cat):
        kept.extend(by_cat[cat])
    return kept, dropped


def _domain_of(world_id: str) -> str:
    """The domain a world was generated for: world ids are ``<domain_id>_w<seed>``."""
    head, sep, tail = world_id.rpartition("_w")
    return head if sep and tail.isdigit() else world_id


def _cap_domain_ratio(
    records: Sequence[dict[str, Any]],
    *,
    max_domain_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    """Drop rows from the largest domain until every domain holds at most ``max_domain_ratio`` of the rows.

    Within an over-cap domain, ``normal`` rows go first, then the rest in a seeded order.
    """
    if max_domain_ratio >= 1.0 or not records:
        return list(records), 0
    rng = random.Random(seed)
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(records, key=lambda r: str(r["task_id"])):
        by_domain.setdefault(_domain_of(str(r["world_id"])), []).append(r)
    for rows in by_domain.values():
        rng.shuffle(rows)
        rows.sort(key=lambda r: r["category"] != "normal")
    dropped = 0
    while True:
        total = sum(len(rows) for rows in by_domain.values())
        domain, rows = max(by_domain.items(), key=lambda kv: (len(kv[1]), kv[0]))
        if len(rows) <= max_domain_ratio * total or len(rows) <= 1:
            break
        rows.pop(0)
        dropped += 1
    kept_ids = {id(r) for rows in by_domain.values() for r in rows}
    return [r for r in records if id(r) in kept_ids], dropped


def _load_replay_records(
    path: Path | None,
    *,
    preferred_field: str | None,
    source: str = "general_replay",
) -> tuple[list[dict[str, Any]], Counter[str]]:
    dropped: Counter[str] = Counter()
    if path is None:
        return [], dropped
    valid: list[dict[str, Any]] = []
    for idx, row in enumerate(_read_jsonl(path)):
        raw_msgs = _extract_raw_conversation(row, preferred_field)
        norm_msgs, err = normalize_conversation(raw_msgs, max_code_blocks_per_turn=None)
        if norm_msgs is None:
            dropped[f"replay:{err}"] += 1
            continue
        chars, tok_est = estimate_tokens(norm_msgs)
        valid.append(
            {
                "task_id": str(row.get("id") or row.get("task_id") or f"replay_{idx}"),
                "world_id": "",
                "category": "general_replay",
                "archetype": "general_replay",
                "source_type": source,
                "messages": norm_msgs,
                "approx_chars": chars,
                "approx_tokens_est": tok_est,
            }
        )
    return valid, dropped


def _mix_general_replay(
    ul_records: Sequence[dict[str, Any]],
    replay_records: Sequence[dict[str, Any]],
    *,
    replay_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    if not replay_records or replay_ratio <= 0.0:
        combined = list(ul_records)
        random.Random(seed).shuffle(combined)
        return combined, 0
    if replay_ratio >= 1.0 or not ul_records:
        chosen = list(replay_records)
    else:
        target = int(round((replay_ratio / (1.0 - replay_ratio)) * len(ul_records)))
        rng = random.Random(seed)
        pool = list(replay_records)
        rng.shuffle(pool)
        chosen = pool[: min(len(pool), max(0, target))]
    combined = list(ul_records) + chosen
    random.Random(seed + 1).shuffle(combined)
    return combined, len(chosen)


def _write_halo_jsonl(
    path: Path, records: Sequence[dict[str, Any]], conversation_field: str, *, source_columns: bool = False
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = ("source_type", "task_id", "world_id", "category") if source_columns else ()
    lines = [
        json.dumps(
            {conversation_field: r["messages"], **{("source" if k == "source_type" else k): r[k] for k in meta}},
            ensure_ascii=False,
        )
        for r in records
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _write_metadata_jsonl(
    path: Path,
    train_records: Sequence[dict[str, Any]],
    holdout_records: Sequence[dict[str, Any]],
    *,
    warn_max_tokens: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for split_name, group in (("train", train_records), ("holdout", holdout_records)):
        for r in group:
            meta = {
                "split": split_name,
                "task_id": r["task_id"],
                "world_id": r["world_id"],
                "category": r["category"],
                "archetype": r["archetype"],
                "source_type": r["source_type"],
                "approx_chars": r["approx_chars"],
                "approx_tokens_est": r["approx_tokens_est"],
                "exceeds_warn_max_tokens": r["approx_tokens_est"] > warn_max_tokens,
            }
            lines.append(json.dumps(meta, ensure_ascii=False))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _format_summary_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Halo SFT Dataset Format Summary",
        "",
        f"- **Conversation field:** `{summary['conversation_field']}`",
        f"- **Train rows:** {summary['train_rows']} (AppWorld-UL: {summary['train_ul_rows']}, General replay: {summary['train_replay_rows']})",
        f"- **Holdout rows:** {summary['holdout_rows']} ({len(summary['holdout_world_ids'])} worlds, 0 overlap)",
        f"- **Normal rows dropped by cap:** {summary['normal_dropped_by_cap']}",
        f"- **Rows exceeding `warn_max_tokens` ({summary['warn_max_tokens']}):** {summary['exceeds_warn_max_tokens_count']}",
        f"- **Category counts (train):** `{json.dumps(summary['train_by_category'], sort_keys=True)}`",
        f"- **Dropped counts:** `{json.dumps(summary['dropped_reasons'], sort_keys=True)}`",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    excluded_worlds = collect_excluded_world_ids(args.exclude_world_ids, args.exclude_worlds_from_jsonl)

    raw_ul_rows: list[dict[str, Any]] = []
    for path in args.input_jsonl:
        raw_ul_rows.extend(_read_jsonl(path))

    deduped_ul = _deduplicate_ul_rows(raw_ul_rows)
    dropped_reasons: Counter[str] = Counter()
    valid_ul: list[dict[str, Any]] = []
    for row in deduped_ul:
        world_id = _extract_world_id(row)
        if world_id and world_id in excluded_worlds:
            dropped_reasons["excluded_world_id"] += 1
            continue
        raw_msgs = _extract_raw_conversation(row)
        norm_msgs, err = normalize_conversation(raw_msgs, max_code_blocks_per_turn=args.max_code_blocks_per_turn)
        if norm_msgs is None:
            dropped_reasons[f"ul:{err}"] += 1
            continue
        if args.strict_platinum:
            plat_err = check_strict_platinum(norm_msgs)
            if plat_err is not None:
                dropped_reasons[f"ul:{plat_err}"] += 1
                continue
        chars, tok_est = estimate_tokens(norm_msgs)
        valid_ul.append(
            {
                "task_id": str(row.get("task_id") or ""),
                "world_id": world_id,
                "category": str(row.get("category") or "unknown"),
                "archetype": str(row.get("archetype") or "unknown"),
                "source_type": "appworld_ul",
                "messages": norm_msgs,
                "approx_chars": chars,
                "approx_tokens_est": tok_est,
            }
        )

    train_ul, holdout_ul, holdout_worlds = _split_holdout_worlds(
        valid_ul,
        holdout_fraction=args.holdout_world_fraction,
        seed=args.seed,
    )
    category_caps = _parse_category_ratios(args.max_category_ratio, max_normal_ratio=args.max_normal_ratio)
    train_ul_capped, cat_dropped = _cap_category_ratios(
        train_ul,
        max_category_ratios=category_caps,
        seed=args.seed,
    )
    for cat, count in cat_dropped.items():
        dropped_reasons[f"{cat}_ratio_cap"] += count
    train_ul_capped, domain_dropped = _cap_domain_ratio(
        train_ul_capped, max_domain_ratio=args.max_domain_ratio, seed=args.seed
    )
    if domain_dropped:
        dropped_reasons["domain_ratio_cap"] += domain_dropped
        # Trimming domains can raise capped category shares again, so category caps are re-applied.
        train_ul_capped, recat_dropped = _cap_category_ratios(
            train_ul_capped, max_category_ratios=category_caps, seed=args.seed
        )
        for cat, count in recat_dropped.items():
            cat_dropped[cat] = cat_dropped.get(cat, 0) + count
            dropped_reasons[f"{cat}_ratio_cap"] += count
    normal_dropped = cat_dropped.get("normal", 0)

    replay_pool, replay_dropped = _load_replay_records(
        args.general_replay_jsonl,
        preferred_field=args.replay_conversation_field,
        source=args.replay_source,
    )
    dropped_reasons.update(replay_dropped)

    train_final, replay_used = _mix_general_replay(
        train_ul_capped,
        replay_pool,
        replay_ratio=args.replay_ratio,
        seed=args.seed,
    )

    _write_halo_jsonl(args.output_jsonl, train_final, args.conversation_field, source_columns=args.source_columns)
    if args.holdout_out is not None:
        _write_halo_jsonl(args.holdout_out, holdout_ul, args.conversation_field, source_columns=args.source_columns)
    if args.metadata_out is not None:
        _write_metadata_jsonl(args.metadata_out, train_final, holdout_ul, warn_max_tokens=args.warn_max_tokens)

    long_rows = [
        {"task_id": r["task_id"], "source_type": r["source_type"], "approx_tokens_est": r["approx_tokens_est"]}
        for r in train_final
        if r["approx_tokens_est"] > args.warn_max_tokens
    ]
    train_by_cat = dict(sorted(Counter(r["category"] for r in train_final).items()))
    train_ul_worlds = sorted({r["world_id"] for r in train_ul_capped if r["world_id"]})
    summary: dict[str, Any] = {
        "conversation_field": args.conversation_field,
        "input_ul_rows": len(raw_ul_rows),
        "deduped_ul_rows": len(deduped_ul),
        "valid_ul_rows": len(valid_ul),
        "train_ul_rows": len(train_ul_capped),
        "train_replay_rows": replay_used,
        "train_rows": len(train_final),
        "holdout_rows": len(holdout_ul),
        "train_world_ids": train_ul_worlds,
        "holdout_world_ids": sorted(holdout_worlds),
        "excluded_world_ids_count": len(excluded_worlds),
        "normal_dropped_by_cap": normal_dropped,
        "train_by_category": train_by_cat,
        "train_ul_by_domain": dict(Counter(_domain_of(str(r["world_id"])) for r in train_ul_capped).most_common()),
        "warn_max_tokens": args.warn_max_tokens,
        "exceeds_warn_max_tokens_count": len(long_rows),
        "exceeds_warn_max_tokens_rows": long_rows,
        "dropped_reasons": dict(sorted(dropped_reasons.items())),
    }

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        if args.summary_out.suffix.lower() == ".md":
            args.summary_out.write_text(_format_summary_markdown(summary), encoding="utf-8")
        else:
            args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
