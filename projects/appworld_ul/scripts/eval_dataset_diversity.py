#!/usr/bin/env python
"""Offline dataset diversity, entity-concentration, n-gram, and structural distribution evaluator."""

from __future__ import annotations

import argparse
import json
import math
import re
import string
import sys
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.appworld_ul.compiler.fake_data import strip_trailing_parenthetical  # noqa: E402
from projects.appworld_ul.compiler.schema import ArrowTaskRow, CompiledTaskSpec  # noqa: E402
from projects.appworld_ul.compiler.schema_helpers import (  # noqa: E402
    PERSON_LABEL_EXCLUDE_WORDS,
    humanize_identifier,
    is_person_label_col,
)

DEFAULT_MIN_WORLDS_FOR_FLAGS = 10
NAME_SHARE_CAP_DEFAULT = 0.05
NAME_SHARE_CAP_LARGE = 0.02
LARGE_WORLD_THRESHOLD = 50
QUALIFIER_SHARE_CAP = 0.05
DISTINCT_2_FLOOR = 0.45
NEAR_DUP_JACCARD_THRESHOLD = 0.80
NEAR_DUP_RATE_CAP = 0.05
ENTITY_ENTROPY_FLOOR = 0.75
BIGRAM_AVOID_SHARE_CAP = 0.05

_STACKED_PARENS_RE = re.compile(r"\([^()]+\)\s*\([^()]+\)")
_TRAILING_PARENS_SPAN_RE = re.compile(r"(?:\s*\([^()]+\))+\s*$")
_PAREN_GROUP_RE = re.compile(r"\([^()]*\)")
_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_NAME_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_ID_COL_RE = re.compile(
    r"(?:^id$|_id$|[a-z0-9]Id$|_code$|[a-z0-9]Code$|_num$|[a-z0-9]Num$|_number$|[a-z0-9]Number$|"
    r"_key$|[a-z0-9]Key$|_no$|[a-z0-9]No$|_ref$|[a-z0-9]Ref$|_seq$|[a-z0-9]Seq$|"
    r"_idx$|[a-z0-9]Idx$|_index$|[a-z0-9]Index$|^(?:code|key|pk|fk|sku|handle)$)"
)

_HONORIFICS_AND_SUFFIXES: frozenset[str] = frozenset("dr mr ms mrs mx prof jr sr ii iii iv md phd".split())
_EXTRA_PERSON_ROLE_WORDS: frozenset[str] = frozenset(
    "volunteer player coach guardian parent speaker trainer inspector technician engineer "
    "organizer participant candidate host borrower lender".split()
)
_EXTRA_PERSON_EXCLUDES: frozenset[str] = PERSON_LABEL_EXCLUDE_WORDS | frozenset(
    "opponent team squad club venue branch store shop studio clinic school agency carrier "
    "supplier plot kit batch session course match event path url status".split()
)
_PROSE_OR_META_COLS: frozenset[str] = frozenset(
    "body content description notes note memo details comment comments path src_path dest_path "
    "url uri email phone timezone status".split()
)
_TITLE_COL_WORDS: frozenset[str] = frozenset(
    "title subject label name summary headline topic item venue supplies".split()
)
_F4_GENERIC_KEYWORDS: frozenset[str] = frozenset("missing unavailable capability pivot alternative".split())
_U2_GENERIC_KEYWORDS: frozenset[str] = frozenset("partial recipient disambiguate".split())
_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    "a about above across after again against all almost along already also although always am among an and "
    "another any anyone anything are around as at be because been before being below between both but by can "
    "could did do does doing done down during each either else every few for from further get got had has have "
    "having he hello her here hers herself hey hi him himself his how however i if in into is it its itself "
    "just may me might more most much must my myself neither no nor not now of off on once one only onto or "
    "other others our ours ourselves out over own per please rather same shall she should since so some such "
    "than thank thanks that the their theirs them themselves then there these they this those through thus to "
    "too toward towards under until up upon us very via was we were what whatever when where whether which "
    "while who whom whose why will with within without would you your yours yourself yourselves".split()
)


class _CanonicalCounter:
    """Case-insensitive frequency counter preserving the first-seen display spelling."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.display: dict[str, str] = {}

    def add(self, raw_value: str) -> None:
        cleaned = str(raw_value or "").strip()
        if not cleaned:
            return
        key = cleaned.lower()
        self.counts[key] += 1
        self.display.setdefault(key, cleaned)

    def add_unique(self, values: Sequence[str] | set[str]) -> None:
        seen_keys: set[str] = set()
        for val in values:
            cleaned = str(val or "").strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen_keys:
                continue
            seen_keys.add(key)
            self.counts[key] += 1
            self.display.setdefault(key, cleaned)

    def summarize(self, *, top_k: int = 10) -> dict[str, Any]:
        total = sum(self.counts.values())
        unique = len(self.counts)
        if total == 0:
            return {
                "unique_count": 0,
                "total_count": 0,
                "unique_ratio": 0.0,
                "normalized_entropy": 0.0,
                "max_share": 0.0,
                "max_count": 0,
                "max_item": None,
                "top_10": [],
            }
        if total == 1:
            norm_entropy = 1.0
        else:
            raw_h = -sum((cnt / total) * math.log2(cnt / total) for cnt in self.counts.values() if cnt > 0)
            norm_entropy = min(1.0, max(0.0, raw_h / math.log2(total)))

        ranked = sorted(self.counts.items(), key=lambda kv: (-kv[1], self.display[kv[0]].lower()))
        top_key, top_cnt = ranked[0]
        top_items = [
            {
                "value": self.display[k],
                "count": cnt,
                "share": round(cnt / total, 4),
            }
            for k, cnt in ranked[:top_k]
        ]
        return {
            "unique_count": unique,
            "total_count": total,
            "unique_ratio": round(unique / total, 4),
            "normalized_entropy": round(norm_entropy, 4),
            "max_share": round(top_cnt / total, 4),
            "max_count": top_cnt,
            "max_item": self.display[top_key],
            "top_10": top_items,
        }

    def items_above_share(self, share_cap: float, *, min_count: int = 2, limit: int = 25) -> list[str]:
        total = sum(self.counts.values())
        if total == 0:
            return []
        ranked = sorted(self.counts.items(), key=lambda kv: (-kv[1], self.display[kv[0]].lower()))
        return [self.display[k] for k, cnt in ranked if cnt >= min_count and (cnt / total) > share_cap][:limit]


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _numeric_summary(values: Sequence[int | float]) -> dict[str, int | float]:
    if not values:
        return {"min": 0, "p10": 0.0, "median": 0.0, "mean": 0.0, "p90": 0.0, "max": 0}
    ordered = sorted(float(v) for v in values)
    all_ints = all(isinstance(v, int) and not isinstance(v, bool) for v in values)
    return {
        "min": int(ordered[0]) if all_ints else round(ordered[0], 2),
        "p10": round(_percentile(ordered, 0.10), 2),
        "median": round(_percentile(ordered, 0.50), 2),
        "mean": round(sum(ordered) / len(ordered), 2),
        "p90": round(_percentile(ordered, 0.90), 2),
        "max": int(ordered[-1]) if all_ints else round(ordered[-1], 2),
    }


def _normalize_record(raw: Any) -> dict[str, Any]:
    if (
        isinstance(raw, Mapping)
        and isinstance(raw.get("spec"), Mapping)
        and isinstance(raw.get("meta"), Mapping)
        and "ops" in raw
    ):
        return dict(raw)
    if isinstance(raw, CompiledTaskSpec):
        spec = raw.model_dump()
        meta: dict[str, Any] = {}
    elif isinstance(raw, ArrowTaskRow):
        spec = json.loads(raw.spec_json)
        meta = raw.model_dump(exclude={"spec_json"})
    elif isinstance(raw, Mapping):
        if "spec_json" in raw and raw["spec_json"] is not None:
            raw_spec = raw["spec_json"]
            spec = json.loads(raw_spec) if isinstance(raw_spec, str) else dict(raw_spec)
            meta = {k: v for k, v in raw.items() if k != "spec_json"}
        elif "task" in raw and raw["task"] is not None:
            inner = raw["task"]
            spec = inner.model_dump() if isinstance(inner, CompiledTaskSpec) else dict(inner)
            meta = {k: v for k, v in raw.items() if k != "task"}
        else:
            spec = dict(raw)
            meta = {}
    else:
        raise TypeError(f"Unsupported dataset record type: {type(raw).__name__}")

    world_ir = dict(spec.get("world_ir") or {})
    pert = dict(spec.get("perturbation") or {})
    plan = dict(spec.get("task_plan_ir") or {})
    coarse = dict(spec.get("coarse_prompt") or {})

    task_id = str(spec.get("task_id") or meta.get("task_id") or "")
    world_id = str(spec.get("world_id") or world_ir.get("world_id") or meta.get("world_id") or "")
    scenario_id = str(spec.get("scenario_id") or meta.get("scenario_id") or "")
    prompt = str(spec.get("prompt") or meta.get("prompt") or "")
    archetype = str(spec.get("archetype") or meta.get("archetype") or plan.get("archetype") or "unknown")
    category = str(spec.get("category") or meta.get("category") or pert.get("category") or "unknown")
    complexity_tier = str(meta.get("complexity_tier") or plan.get("complexity_tier") or "single_write")
    voice_style = str(meta.get("voice_style") or coarse.get("style_persona") or "unknown")
    generator_model = str(meta.get("generator_model") or spec.get("generator_model") or "unspecified")
    ops = tuple(str(op) for op in (pert.get("ops") or ()))

    return {
        "task_id": task_id,
        "world_id": world_id,
        "scenario_id": scenario_id,
        "prompt": prompt,
        "archetype": archetype,
        "category": category,
        "complexity_tier": complexity_tier,
        "voice_style": voice_style,
        "generator_model": generator_model,
        "ops": ops,
        "twin_of": pert.get("twin_of"),
        "borrowed_distractors": tuple(str(a) for a in (spec.get("borrowed_distractors") or ())),
        "world_ir": world_ir,
        "spec": spec,
        "meta": meta,
    }


def load_dataset_records(path: str | Path) -> list[dict[str, Any]]:
    """Load dataset task records from an exported JSONL file, JSON file, or task_*.json directory."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Dataset input path does not exist: {src}")

    if src.is_dir():
        task_files = sorted(src.glob("task_*.json"))
        if not task_files:
            task_files = sorted(p for p in src.rglob("task_*.json") if p.is_file())
        if not task_files:
            jsonl_files = sorted(p for p in src.glob("*.jsonl") if p.is_file() and "trace" not in p.name.lower())
            if len(jsonl_files) == 1:
                return load_dataset_records(jsonl_files[0])
            raise FileNotFoundError(f"No task_*.json files found under directory: {src}")
        return [_normalize_record(json.loads(p.read_text(encoding="utf-8"))) for p in task_files]

    text = src.read_text(encoding="utf-8")
    if src.suffix.lower() == ".jsonl":
        out: list[dict[str, Any]] = []
        for line_no, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw_obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {src}: {exc}") from exc
            out.append(_normalize_record(raw_obj))
        return out

    parsed = json.loads(text)
    if isinstance(parsed, list):
        return [_normalize_record(item) for item in parsed]
    if isinstance(parsed, Mapping):
        return [_normalize_record(parsed)]
    raise ValueError(f"Unsupported JSON root type in {src}: {type(parsed).__name__}")


def _is_person_col(col_name: str, tbl_name: str) -> bool:
    if is_person_label_col(col_name, tbl_name):
        return True
    words = set(humanize_identifier(col_name).split())
    if words & _EXTRA_PERSON_EXCLUDES:
        return False
    return bool(words & _EXTRA_PERSON_ROLE_WORDS)


def _is_first_name_only_col(col_name: str) -> bool:
    return humanize_identifier(col_name) in {"first name", "given name", "forename"}


def _is_last_name_only_col(col_name: str) -> bool:
    return humanize_identifier(col_name) in {"last name", "surname", "family name"}


def _is_record_title_col(col: Mapping[str, Any], tbl: Mapping[str, Any]) -> bool:
    if col.get("col_type") != "str":
        return False
    col_name = str(col.get("name") or "")
    tbl_name = str(tbl.get("name") or "")
    if (
        not col_name
        or col_name == tbl.get("primary_key")
        or col_name == tbl.get("owner_column")
        or col.get("foreign_key") is not None
        or _ID_COL_RE.search(col_name)
    ):
        return False
    prose_cols = set(tbl.get("prose_columns") or ())
    if tbl.get("prose_target_column"):
        prose_cols.add(str(tbl["prose_target_column"]))
    if col_name in prose_cols or col_name.lower() in _PROSE_OR_META_COLS:
        return False
    if _is_person_col(col_name, tbl_name) or _is_first_name_only_col(col_name) or _is_last_name_only_col(col_name):
        return False
    words = set(humanize_identifier(col_name).split())
    if words & {"email", "path", "url", "uri", "phone", "status", "code", "id"}:
        return False
    return bool(words & _TITLE_COL_WORDS)


def _parse_person_name(raw_name: str) -> tuple[str, str, str] | None:
    stripped = strip_trailing_parenthetical(raw_name).strip()
    if not stripped or "@" in stripped or any(ch.isdigit() for ch in stripped):
        return None
    words = [
        w
        for w in _NAME_WORD_RE.findall(stripped)
        if w.lower().strip("'-") not in _HONORIFICS_AND_SUFFIXES and len(w.strip("'-")) >= 2
    ]
    if not words:
        return None
    if len(words) == 1:
        return words[0], "", words[0]
    return words[0], words[-1], " ".join(words)


def _extract_trailing_qualifiers(text: str) -> list[str]:
    match = _TRAILING_PARENS_SPAN_RE.search(str(text or ""))
    if match is None:
        return []
    out: list[str] = []
    for raw_tag in re.findall(r"\(([^()]+)\)", match.group(0)):
        cleaned = raw_tag.strip()
        if cleaned:
            out.append(cleaned)
    return out


def _extract_u1_qualifiers(spec: Mapping[str, Any]) -> list[str]:
    pert = spec.get("perturbation") or {}
    ops = pert.get("ops") or ()
    if "U1_db_entity_collision" not in ops:
        return []
    u1_item = next(
        (k for k in (spec.get("k_allowed") or ()) if str(k.get("item_id") or "").endswith("__u1")),
        None,
    )
    if u1_item is None:
        return []
    u1_kw = {str(x).lower() for x in (u1_item.get("match_keywords") or ())}
    out: list[str] = []
    for tok in spec.get("forbidden_leak_tokens") or ():
        tok_s = str(tok).strip()
        if not tok_s or tok_s.isdigit():
            continue
        if tok_s.lower() in u1_kw and not _ID_COL_RE.search(tok_s) and not re.fullmatch(r"[A-Za-z]+[-_]\d+", tok_s):
            out.append(tok_s)
    return out


def _extract_u2_qualifiers(spec: Mapping[str, Any]) -> list[str]:
    pert = spec.get("perturbation") or {}
    ops = pert.get("ops") or ()
    if "U2_cross_app_partial_ref" not in ops:
        return []
    coarse = spec.get("coarse_prompt") or {}
    req_tokens = [str(t).strip() for t in (coarse.get("required_verbatim_tokens") or ()) if str(t).strip()]
    leak_tokens = [str(t).strip() for t in (spec.get("forbidden_leak_tokens") or ()) if str(t).strip()]
    out: list[str] = []
    for ptok in req_tokens:
        prefix = f"{ptok.lower()} "
        for ltok in leak_tokens:
            if ltok.lower().startswith(prefix):
                rem = strip_trailing_parenthetical(ltok[len(ptok) :]).strip("()[] ")
                if rem:
                    out.append(rem)
    if out:
        return list(dict.fromkeys(out))

    u2_item = next(
        (k for k in (spec.get("k_allowed") or ()) if str(k.get("item_id") or "").endswith("__u2")),
        None,
    )
    if u2_item is None:
        return []
    req_lower = {t.lower() for t in req_tokens}
    leak_lower = {t.lower() for t in leak_tokens}
    for kw in u2_item.get("match_keywords") or ():
        kw_s = str(kw).strip()
        if (
            kw_s
            and kw_s.lower() not in _U2_GENERIC_KEYWORDS
            and kw_s.lower() not in req_lower
            and kw_s.lower() not in leak_lower
        ):
            out.append(kw_s)
    return list(dict.fromkeys(out))


def _extract_f4_capabilities(spec: Mapping[str, Any]) -> list[str]:
    pert = spec.get("perturbation") or {}
    ops = pert.get("ops") or ()
    if "F4_missing_api_capability_pivot" not in ops:
        return []
    params = pert.get("params") or {}
    if isinstance(params, Mapping) and params.get("missing_capability"):
        return [str(params["missing_capability"]).strip()]

    coarse = spec.get("coarse_prompt") or {}
    req_tokens = [str(t).strip() for t in (coarse.get("required_verbatim_tokens") or ()) if str(t).strip()]
    req_by_lower = {t.lower(): t for t in req_tokens}

    f4_item = next(
        (k for k in (spec.get("k_allowed") or ()) if str(k.get("item_id") or "").endswith("__f4")),
        None,
    )
    out: list[str] = []
    if f4_item is not None:
        for kw in f4_item.get("match_keywords") or ():
            kw_s = str(kw).strip().lower()
            if kw_s and kw_s not in _F4_GENERIC_KEYWORDS:
                out.append(req_by_lower.get(kw_s, kw_s))
    if out:
        return list(dict.fromkeys(out))

    for tok in req_tokens:
        if "_" in tok or any(ch.isupper() for ch in tok[1:]):
            out.append(tok)
    return list(dict.fromkeys(out))


def _group_records_by_world(records: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for idx, rec in enumerate(records):
        wid = rec["world_id"] or f"__unnamed_world_{idx}"
        grouped.setdefault(wid, []).append(rec)
    return grouped


def _native_apps_for_task(rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    apps = list(rec["world_ir"].get("apps") or ())
    borrowed = set(rec.get("borrowed_distractors") or ())
    native = [a for a in apps if str(a.get("name") or "") not in borrowed]
    return native if native else apps


def _collect_entity_concentration(
    records: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    first_names = _CanonicalCounter()
    last_names = _CanonicalCounter()
    full_names = _CanonicalCounter()
    org_domains = _CanonicalCounter()
    record_titles = _CanonicalCounter()
    qualifier_tags = _CanonicalCounter()
    f4_capabilities = _CanonicalCounter()

    db_label_texts: list[str] = []
    stacked_db_hits: dict[tuple[str, str, str, str, str, str], str] = {}
    stacked_prompt_hits: dict[str, str] = {}

    for rec in records:
        tid = rec["task_id"] or f"task_{len(stacked_prompt_hits)}"
        prompt_txt = rec["prompt"]
        if prompt_txt and _STACKED_PARENS_RE.search(prompt_txt):
            stacked_prompt_hits[tid] = prompt_txt
        for cap in _extract_f4_capabilities(rec["spec"]):
            f4_capabilities.add(cap)

        for app in rec["world_ir"].get("apps") or ():
            app_n = str(app.get("name") or "")
            for tbl in app.get("tables") or ():
                tbl_n = str(tbl.get("name") or "")
                pk_col = str(tbl.get("primary_key") or "")
                for r_idx, row in enumerate(tbl.get("seed_rows") or ()):
                    if not isinstance(row, Mapping):
                        continue
                    pk_s = str(row.get(pk_col, r_idx))
                    for col_n, val in row.items():
                        if isinstance(val, str) and _STACKED_PARENS_RE.search(val):
                            key = (rec["world_id"], app_n, tbl_n, pk_s, str(col_n), val)
                            stacked_db_hits[key] = f"{rec['world_id']}:{app_n}.{tbl_n}[{pk_s}].{col_n}={val}"

    by_world = _group_records_by_world(records)
    for wid, w_records in by_world.items():
        ordered_w_recs = sorted(w_records, key=lambda r: (len(r["ops"]), r["task_id"]))
        rep_world = ordered_w_recs[0]["world_ir"]
        owner = rep_world.get("owner_profile") or {}

        w_full_names: dict[str, str] = {}
        w_standalone_first: dict[str, str] = {}
        w_standalone_last: dict[str, str] = {}
        w_domains: dict[str, str] = {}
        w_titles: dict[str, str] = {}
        w_qualifiers: dict[str, str] = {}

        owner_parsed = _parse_person_name(str(owner.get("name") or ""))
        if owner_parsed is not None:
            _, _, full_n = owner_parsed
            w_full_names.setdefault(full_n.lower(), full_n)
        for dom in _EMAIL_RE.findall(str(owner.get("email") or "")):
            w_domains.setdefault(dom.lower(), dom.lower())

        seen_rows: set[tuple[str, str, str]] = set()
        seen_label_cells: set[tuple[str, str, str, str]] = set()

        for rec in ordered_w_recs:
            for tag in _extract_u1_qualifiers(rec["spec"]):
                w_qualifiers.setdefault(tag.lower(), tag)
            for tag in _extract_u2_qualifiers(rec["spec"]):
                w_qualifiers.setdefault(tag.lower(), tag)

            for app in _native_apps_for_task(rec):
                app_n = str(app.get("name") or "")
                for tbl in app.get("tables") or ():
                    tbl_n = str(tbl.get("name") or "")
                    pk_col = str(tbl.get("primary_key") or "")
                    owner_col = str(tbl.get("owner_column") or "")
                    cols = list(tbl.get("columns") or ())
                    prose_cols = set(tbl.get("prose_columns") or ())
                    if tbl.get("prose_target_column"):
                        prose_cols.add(str(tbl["prose_target_column"]))

                    first_cols = [str(c["name"]) for c in cols if _is_first_name_only_col(str(c.get("name") or ""))]
                    last_cols = [str(c["name"]) for c in cols if _is_last_name_only_col(str(c.get("name") or ""))]
                    person_cols = [
                        str(c["name"])
                        for c in cols
                        if c.get("col_type") == "str" and _is_person_col(str(c.get("name") or ""), tbl_n)
                    ]
                    title_cols = [str(c["name"]) for c in cols if _is_record_title_col(c, tbl)]

                    for r_idx, row in enumerate(tbl.get("seed_rows") or ()):
                        if not isinstance(row, Mapping):
                            continue
                        pk_s = str(row.get(pk_col, r_idx))
                        row_key = (app_n, tbl_n, pk_s)
                        is_new_base_row = row_key not in seen_rows
                        if is_new_base_row:
                            seen_rows.add(row_key)

                        for col in cols:
                            if col.get("col_type") != "str":
                                continue
                            c_name = str(col.get("name") or "")
                            val = row.get(c_name)
                            if not isinstance(val, str) or not val.strip():
                                continue
                            val_s = val.strip()

                            if (
                                c_name != pk_col
                                and c_name != owner_col
                                and c_name not in prose_cols
                                and c_name.lower() not in {"body", "content"}
                            ):
                                for q_tag in _extract_trailing_qualifiers(val_s):
                                    w_qualifiers.setdefault(q_tag.lower(), q_tag)

                            if not is_new_base_row:
                                continue

                            if c_name != owner_col and ("@" in val_s or "email" in c_name.lower()):
                                for dom in _EMAIL_RE.findall(val_s):
                                    w_domains.setdefault(dom.lower(), dom.lower())

                            if c_name in person_cols:
                                parsed_p = _parse_person_name(val_s)
                                if parsed_p is not None:
                                    w_full_names.setdefault(parsed_p[2].lower(), parsed_p[2])
                                cell_key = (app_n, tbl_n, pk_s, c_name)
                                if cell_key not in seen_label_cells:
                                    seen_label_cells.add(cell_key)
                                    db_label_texts.append(val_s)
                            elif c_name in title_cols and len(val_s) <= 160 and not val_s.startswith("/"):
                                stem = strip_trailing_parenthetical(val_s).strip()
                                if stem:
                                    w_titles.setdefault(stem.lower(), stem)
                                cell_key = (app_n, tbl_n, pk_s, c_name)
                                if cell_key not in seen_label_cells:
                                    seen_label_cells.add(cell_key)
                                    db_label_texts.append(val_s)

                        if is_new_base_row and (first_cols or last_cols):
                            f_raw = str(row.get(first_cols[0], "") or "").strip() if first_cols else ""
                            l_raw = str(row.get(last_cols[0], "") or "").strip() if last_cols else ""
                            if f_raw and l_raw:
                                parsed_fl = _parse_person_name(f"{f_raw} {l_raw}")
                                if parsed_fl is not None:
                                    w_full_names.setdefault(parsed_fl[2].lower(), parsed_fl[2])
                            elif f_raw:
                                parsed_f = _parse_person_name(f_raw)
                                if parsed_f is not None:
                                    w_standalone_first.setdefault(parsed_f[0].lower(), parsed_f[0])
                            elif l_raw:
                                parsed_l = _parse_person_name(l_raw)
                                if parsed_l is not None:
                                    w_standalone_last.setdefault(parsed_l[0].lower(), parsed_l[0])

        del wid
        full_names.add_unique(list(w_full_names.values()))
        for f_full in w_full_names.values():
            parsed = _parse_person_name(f_full)
            if parsed is not None:
                first_n, last_n, _ = parsed
                if first_n:
                    first_names.add(first_n)
                if last_n:
                    last_names.add(last_n)
        for sf in w_standalone_first.values():
            first_names.add(sf)
        for sl in w_standalone_last.values():
            last_names.add(sl)

        org_domains.add_unique(list(w_domains.values()))
        record_titles.add_unique(list(w_titles.values()))
        qualifier_tags.add_unique(list(w_qualifiers.values()))

    stacked_examples = [
        *list(stacked_db_hits.values())[:6],
        *[f"prompt[{tid}]: {txt}" for tid, txt in list(stacked_prompt_hits.items())[:4]],
    ][:10]
    stacked_summary = {
        "count": len(stacked_db_hits) + len(stacked_prompt_hits),
        "db_cell_count": len(stacked_db_hits),
        "prompt_count": len(stacked_prompt_hits),
        "examples": stacked_examples,
    }

    return (
        {
            "first_names": first_names,
            "last_names": last_names,
            "full_names": full_names,
            "org_email_domains": org_domains,
            "record_titles": record_titles,
            "qualifier_tags": qualifier_tags,
            "f4_missing_capabilities": f4_capabilities,
            "stacked_parentheticals": stacked_summary,
        },
        db_label_texts,
    )


def _tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(str(text or "").lower())


def _is_content_word(tok: str) -> bool:
    return len(tok) >= 2 and not tok.isdigit() and tok not in _ENGLISH_STOPWORDS


def _analyze_text_corpus(
    texts: Sequence[str],
    *,
    include_openers: bool = False,
) -> tuple[dict[str, Any], Counter[str]]:
    clean_texts = [str(t) for t in texts if str(t).strip()]
    n_docs = len(clean_texts)
    if n_docs == 0:
        base: dict[str, Any] = {
            "count": 0,
            "char_length": _numeric_summary(()),
            "char_classes": {
                "ascii_only_pct": 0.0,
                "digit_pct": 0.0,
                "punctuation_pct": 0.0,
                "avg_parenthetical_count": 0.0,
            },
            "word_length": _numeric_summary(()),
            "distinct_1": 0.0,
            "distinct_2": 0.0,
            "distinct_3": 0.0,
            "top_25_content_unigrams": [],
            "top_20_content_bigrams": [],
        }
        if include_openers:
            base["top_10_opener_3grams"] = []
            base["top_10_opener_4grams"] = []
        return base, Counter()

    char_lengths = [len(t) for t in clean_texts]
    total_chars = sum(char_lengths)
    ascii_docs = sum(1 for t in clean_texts if t.isascii())
    digit_chars = sum(1 for t in clean_texts for ch in t if ch.isdigit())
    punct_chars = sum(
        1 for t in clean_texts for ch in t if ch in string.punctuation or unicodedata.category(ch).startswith("P")
    )
    paren_groups = sum(len(_PAREN_GROUP_RE.findall(t)) for t in clean_texts)

    doc_tokens = [_tokenize_words(t) for t in clean_texts]
    word_lengths = [len(w) for w in doc_tokens]

    unigrams = [tok for words in doc_tokens for tok in words]
    bigrams = [tuple(words[i : i + 2]) for words in doc_tokens for i in range(len(words) - 1)]
    trigrams = [tuple(words[i : i + 3]) for words in doc_tokens for i in range(len(words) - 2)]

    distinct_1 = round(len(set(unigrams)) / len(unigrams), 4) if unigrams else 0.0
    distinct_2 = round(len(set(bigrams)) / len(bigrams), 4) if bigrams else 0.0
    distinct_3 = round(len(set(trigrams)) / len(trigrams), 4) if trigrams else 0.0

    content_uni_counts: Counter[str] = Counter(tok for tok in unigrams if _is_content_word(tok))
    content_bi_counts: Counter[str] = Counter(
        f"{w1} {w2}"
        for words in doc_tokens
        for w1, w2 in zip(words, words[1:], strict=False)
        if _is_content_word(w1) and _is_content_word(w2)
    )
    total_content_uni = sum(content_uni_counts.values())
    total_content_bi = sum(content_bi_counts.values())

    top_uni = [
        {"token": tok, "count": cnt, "share": round(cnt / total_content_uni, 4)}
        for tok, cnt in sorted(content_uni_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:25]
    ]
    top_bi = [
        {"bigram": bg, "count": cnt, "share": round(cnt / total_content_bi, 4)}
        for bg, cnt in sorted(content_bi_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
    ]

    result: dict[str, Any] = {
        "count": n_docs,
        "char_length": _numeric_summary(char_lengths),
        "char_classes": {
            "ascii_only_pct": round(100.0 * ascii_docs / n_docs, 2),
            "digit_pct": round(100.0 * digit_chars / total_chars, 2) if total_chars else 0.0,
            "punctuation_pct": round(100.0 * punct_chars / total_chars, 2) if total_chars else 0.0,
            "avg_parenthetical_count": round(paren_groups / n_docs, 4),
        },
        "word_length": _numeric_summary(word_lengths),
        "distinct_1": distinct_1,
        "distinct_2": distinct_2,
        "distinct_3": distinct_3,
        "top_25_content_unigrams": top_uni,
        "top_20_content_bigrams": top_bi,
    }

    if include_openers:
        op3_counts: Counter[str] = Counter(" ".join(words[:3]) for words in doc_tokens if len(words) >= 3)
        op4_counts: Counter[str] = Counter(" ".join(words[:4]) for words in doc_tokens if len(words) >= 4)
        tot_op3 = sum(op3_counts.values())
        tot_op4 = sum(op4_counts.values())
        result["top_10_opener_3grams"] = [
            {"ngram": ng, "count": cnt, "share": round(cnt / tot_op3, 4)}
            for ng, cnt in sorted(op3_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        ]
        result["top_10_opener_4grams"] = [
            {"ngram": ng, "count": cnt, "share": round(cnt / tot_op4, 4)}
            for ng, cnt in sorted(op4_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        ]

    return result, content_bi_counts


def _word_3gram_shingles(words: Sequence[str]) -> set[tuple[str, ...]]:
    if not words:
        return set()
    if len(words) < 3:
        return {tuple(words)}
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def _is_intentional_twin_pair(rec_a: Mapping[str, Any], rec_b: Mapping[str, Any]) -> bool:
    sc_a = str(rec_a.get("scenario_id") or "").strip()
    sc_b = str(rec_b.get("scenario_id") or "").strip()
    if sc_a and sc_b and sc_a == sc_b:
        return True
    tid_a = str(rec_a.get("task_id") or "").strip()
    tid_b = str(rec_b.get("task_id") or "").strip()
    twin_a = str(rec_a.get("twin_of") or "").strip()
    twin_b = str(rec_b.get("twin_of") or "").strip()
    return bool((twin_a and twin_a == tid_b) or (twin_b and twin_b == tid_a))


def _compute_prompt_duplicates(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    dedup_by_task: list[dict[str, Any]] = []
    seen_task_ids: set[str] = set()
    for idx, rec in enumerate(records):
        tid = rec["task_id"] or f"__row_{idx}"
        if tid in seen_task_ids:
            continue
        seen_task_ids.add(tid)
        dedup_by_task.append(rec)

    n = len(dedup_by_task)
    if n < 2:
        return {
            "distinct_tasks_compared": n,
            "twin_pairs_excluded": 0,
            "exact_duplicate_pairs": 0,
            "near_duplicate_pairs": 0,
            "exact_duplicate_task_count": 0,
            "near_duplicate_task_count": 0,
            "exact_duplicate_rate": 0.0,
            "near_duplicate_rate": 0.0,
            "examples": [],
        }

    norm_texts = [" ".join(_tokenize_words(r["prompt"])) for r in dedup_by_task]
    shingles = [_word_3gram_shingles(_tokenize_words(r["prompt"])) for r in dedup_by_task]

    twin_excluded = 0
    exact_pairs = 0
    near_pairs = 0
    exact_tasks: set[str] = set()
    near_tasks: set[str] = set()
    pair_hits: list[dict[str, Any]] = []

    for i in range(n):
        for j in range(i + 1, n):
            ra, rb = dedup_by_task[i], dedup_by_task[j]
            if _is_intentional_twin_pair(ra, rb):
                twin_excluded += 1
                continue
            tid_a = ra["task_id"] or f"__row_{i}"
            tid_b = rb["task_id"] or f"__row_{j}"
            is_exact = bool(norm_texts[i] and norm_texts[i] == norm_texts[j])
            union = shingles[i] | shingles[j]
            jac = 1.0 if is_exact else (len(shingles[i] & shingles[j]) / len(union) if union else 0.0)
            if is_exact:
                exact_pairs += 1
                exact_tasks.update((tid_a, tid_b))
            if jac >= NEAR_DUP_JACCARD_THRESHOLD:
                near_pairs += 1
                near_tasks.update((tid_a, tid_b))
                pair_hits.append(
                    {
                        "task_id_a": tid_a,
                        "task_id_b": tid_b,
                        "scenario_id_a": ra["scenario_id"],
                        "scenario_id_b": rb["scenario_id"],
                        "jaccard": round(jac, 4),
                        "exact": is_exact,
                    }
                )

    pair_hits.sort(key=lambda h: (-h["jaccard"], h["task_id_a"], h["task_id_b"]))
    return {
        "distinct_tasks_compared": n,
        "twin_pairs_excluded": twin_excluded,
        "exact_duplicate_pairs": exact_pairs,
        "near_duplicate_pairs": near_pairs,
        "exact_duplicate_task_count": len(exact_tasks),
        "near_duplicate_task_count": len(near_tasks),
        "exact_duplicate_rate": round(len(exact_tasks) / n, 4),
        "near_duplicate_rate": round(len(near_tasks) / n, 4),
        "examples": pair_hits[:10],
    }


def _summarize_categorical(values: Sequence[str]) -> dict[str, Any]:
    counts: Counter[str] = Counter(str(v) for v in values if str(v))
    total = sum(counts.values())
    unique = len(counts)
    if total == 0 or unique <= 1:
        norm_h = 0.0
    else:
        raw_h = -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)
        norm_h = min(1.0, max(0.0, raw_h / math.log2(unique)))
    ordered = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    shares = {k: round(v / total, 4) for k, v in ordered.items()} if total else {}
    return {
        "total_count": total,
        "unique_count": unique,
        "normalized_entropy": round(norm_h, 4),
        "counts": ordered,
        "shares": shares,
    }


def _summarize_reuse(counter: _CanonicalCounter) -> dict[str, Any]:
    summary = counter.summarize(top_k=10)
    total = summary["total_count"]
    unique = summary["unique_count"]
    reused_unique = sum(1 for cnt in counter.counts.values() if cnt >= 2)
    return {
        "total_count": total,
        "unique_count": unique,
        "reuse_rate": round(1.0 - (unique / total), 4) if total else 0.0,
        "reused_unique_count": reused_unique,
        "reused_unique_rate": round(reused_unique / unique, 4) if unique else 0.0,
        "normalized_entropy": summary["normalized_entropy"],
        "max_share": summary["max_share"],
        "top_10": summary["top_10"],
    }


def _collect_structural_distributions(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_world = _group_records_by_world(records)
    domain_counter = _CanonicalCounter()
    native_app_counter = _CanonicalCounter()
    all_app_counter = _CanonicalCounter()
    native_table_counter = _CanonicalCounter()
    row_counts: list[int] = []

    for _wid, w_records in by_world.items():
        ordered_w_recs = sorted(w_records, key=lambda r: (len(r["ops"]), r["task_id"]))
        rep_rec = ordered_w_recs[0]
        rep_world = rep_rec["world_ir"]
        domain_counter.add(str(rep_world.get("domain") or "unknown"))

        w_native_apps: set[str] = set()
        w_all_apps: set[str] = set()
        w_native_tables: set[str] = set()
        seen_tables_in_world: set[tuple[str, str]] = set()

        for rec in ordered_w_recs:
            native_names = {str(a.get("name") or "") for a in _native_apps_for_task(rec)}
            for app in rec["world_ir"].get("apps") or ():
                app_n = str(app.get("name") or "")
                if not app_n:
                    continue
                w_all_apps.add(app_n)
                is_native = app_n in native_names
                if is_native:
                    w_native_apps.add(app_n)
                for tbl in app.get("tables") or ():
                    tbl_n = str(tbl.get("name") or "")
                    if not tbl_n:
                        continue
                    if is_native:
                        w_native_tables.add(tbl_n)
                    t_key = (app_n, tbl_n)
                    if t_key not in seen_tables_in_world:
                        seen_tables_in_world.add(t_key)
                        row_counts.append(len(tbl.get("seed_rows") or ()))

        native_app_counter.add_unique(sorted(w_native_apps))
        all_app_counter.add_unique(sorted(w_all_apps))
        native_table_counter.add_unique(sorted(w_native_tables))

    in_band = sum(1 for n in row_counts if 10 <= n <= 25)
    row_summary = _numeric_summary(row_counts)
    table_row_dist = {
        "table_count": len(row_counts),
        "min": row_summary["min"],
        "p10": row_summary["p10"],
        "median": row_summary["median"],
        "mean": row_summary["mean"],
        "p90": row_summary["p90"],
        "max": row_summary["max"],
        "in_target_band_10_25_count": in_band,
        "share_in_target_band_10_25": round(in_band / len(row_counts), 4) if row_counts else 0.0,
    }

    op_values = [op for r in records for op in r["ops"]]
    budget_values = [
        "B=0" if len(r["ops"]) == 0 else ("B=1" if len(r["ops"]) == 1 else ("B=2" if len(r["ops"]) == 2 else "B>=3"))
        for r in records
    ]
    task_distributions = {
        "archetype": _summarize_categorical([r["archetype"] for r in records]),
        "category": _summarize_categorical([r["category"] for r in records]),
        "perturbation_operators": _summarize_categorical(op_values),
        "complication_budget": _summarize_categorical(budget_values),
        "complexity_tier": _summarize_categorical([r["complexity_tier"] for r in records]),
        "voice_style": _summarize_categorical([r["voice_style"] for r in records]),
        "naming_style": _summarize_categorical([str(r["world_ir"].get("naming_style") or "unknown") for r in records]),
        "id_style": _summarize_categorical([str(r["world_ir"].get("id_style") or "unknown") for r in records]),
        "response_dialect": _summarize_categorical(
            [str(r["world_ir"].get("response_dialect") or "unknown") for r in records]
        ),
        "error_dialect": _summarize_categorical(
            [str(r["world_ir"].get("error_dialect") or "unknown") for r in records]
        ),
        "api_messiness": _summarize_categorical(
            [str(r["world_ir"].get("api_messiness") or "unknown") for r in records]
        ),
        "generator_model": _summarize_categorical([r["generator_model"] for r in records]),
    }

    domain_summary = domain_counter.summarize(top_k=10)
    domain_counts = {
        domain_counter.display[k]: cnt
        for k, cnt in sorted(domain_counter.counts.items(), key=lambda kv: (-kv[1], domain_counter.display[kv[0]]))
    }

    return {
        "domains": {
            "unique_worlds": len(by_world),
            "unique_domains": domain_summary["unique_count"],
            "unique_ratio": domain_summary["unique_ratio"],
            "normalized_entropy": domain_summary["normalized_entropy"],
            "max_share": domain_summary["max_share"],
            "counts": domain_counts,
            "top_10": domain_summary["top_10"],
        },
        "app_name_reuse": _summarize_reuse(native_app_counter),
        "all_app_name_reuse_incl_borrowed": _summarize_reuse(all_app_counter),
        "table_name_reuse": _summarize_reuse(native_table_counter),
        "table_row_counts": table_row_dist,
        "task_distributions": task_distributions,
    }


def _make_flag(code: str, metric: str, value: int | float, threshold: int | float, message: str) -> dict[str, Any]:
    return {
        "code": code,
        "severity": "warning",
        "metric": metric,
        "value": value,
        "threshold": threshold,
        "message": message,
    }


def _evaluate_health_and_avoid_list(
    *,
    unique_worlds: int,
    min_worlds_for_flags: int,
    raw_counters: Mapping[str, Any],
    entity_summaries: Mapping[str, Any],
    prompt_text_dist: Mapping[str, Any],
    prompt_bigram_counts: Counter[str],
    prompt_dups: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    small_sample = unique_worlds < min_worlds_for_flags
    name_share_cap = NAME_SHARE_CAP_LARGE if unique_worlds >= LARGE_WORLD_THRESHOLD else NAME_SHARE_CAP_DEFAULT
    flags: list[dict[str, Any]] = []

    stacked = entity_summaries["stacked_parentheticals"]
    if stacked["count"] > 0:
        flags.append(
            _make_flag(
                "STACKED_PARENTHETICAL_LABELS",
                "entity_concentration.stacked_parentheticals.count",
                stacked["count"],
                0,
                f"Detected {stacked['count']} stacked parenthetical '(...) (...)' label(s) "
                f"(db={stacked['db_cell_count']}, prompts={stacked['prompt_count']}).",
            )
        )

    if not small_sample:
        for bucket_key, code_name, label, cap in (
            ("first_names", "FIRST_NAME_CONCENTRATION", "First name", name_share_cap),
            ("full_names", "FULL_NAME_CONCENTRATION", "Full name", name_share_cap),
            ("qualifier_tags", "QUALIFIER_CONCENTRATION", "Qualifier", QUALIFIER_SHARE_CAP),
        ):
            b_s = entity_summaries[bucket_key]
            if b_s["max_count"] >= 2 and b_s["max_share"] > cap:
                flags.append(
                    _make_flag(
                        code_name,
                        f"entity_concentration.{bucket_key}.max_share",
                        b_s["max_share"],
                        cap,
                        f"{label} {b_s['max_item']!r} share {b_s['max_share']:.2%} "
                        f"({b_s['max_count']}/{b_s['total_count']}) exceeds {cap:.0%}.",
                    )
                )

        for bucket_key, code_name in (
            ("first_names", "LOW_FIRST_NAME_ENTROPY"),
            ("full_names", "LOW_FULL_NAME_ENTROPY"),
            ("qualifier_tags", "LOW_QUALIFIER_ENTROPY"),
        ):
            b_sum = entity_summaries[bucket_key]
            if b_sum["total_count"] >= min_worlds_for_flags and b_sum["normalized_entropy"] < ENTITY_ENTROPY_FLOOR:
                flags.append(
                    _make_flag(
                        code_name,
                        f"entity_concentration.{bucket_key}.normalized_entropy",
                        b_sum["normalized_entropy"],
                        ENTITY_ENTROPY_FLOOR,
                        f"{bucket_key} normalized Shannon entropy {b_sum['normalized_entropy']:.4f} "
                        f"is below {ENTITY_ENTROPY_FLOOR:.2f}.",
                    )
                )

        if prompt_text_dist["count"] >= 2 and prompt_text_dist["distinct_2"] < DISTINCT_2_FLOOR:
            flags.append(
                _make_flag(
                    "LOW_PROMPT_DISTINCT_2",
                    "text_distributions.prompts.distinct_2",
                    prompt_text_dist["distinct_2"],
                    DISTINCT_2_FLOOR,
                    f"Prompt distinct-2 ratio {prompt_text_dist['distinct_2']:.4f} is below {DISTINCT_2_FLOOR:.2f}.",
                )
            )

        if prompt_dups["near_duplicate_rate"] > NEAR_DUP_RATE_CAP:
            flags.append(
                _make_flag(
                    "NEAR_DUPLICATE_PROMPTS",
                    "text_distributions.prompt_duplicates.near_duplicate_rate",
                    prompt_dups["near_duplicate_rate"],
                    NEAR_DUP_RATE_CAP,
                    f"Non-twin near-duplicate prompt rate {prompt_dups['near_duplicate_rate']:.2%} "
                    f"({prompt_dups['near_duplicate_task_count']}/{prompt_dups['distinct_tasks_compared']}) "
                    f"exceeds {NEAR_DUP_RATE_CAP:.0%}.",
                )
            )

    total_bi = sum(prompt_bigram_counts.values())
    avoid_bigrams = (
        [
            bg
            for bg, cnt in sorted(prompt_bigram_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if cnt >= 3 and (cnt / total_bi) > BIGRAM_AVOID_SHARE_CAP
        ][:25]
        if total_bi > 0
        else []
    )
    first_c: _CanonicalCounter = raw_counters["first_names"]
    last_c: _CanonicalCounter = raw_counters["last_names"]
    full_c: _CanonicalCounter = raw_counters["full_names"]
    qual_c: _CanonicalCounter = raw_counters["qualifier_tags"]

    suggested_avoid = {
        "first_names": first_c.items_above_share(name_share_cap, min_count=2),
        "last_names": last_c.items_above_share(name_share_cap, min_count=2),
        "full_names": full_c.items_above_share(name_share_cap, min_count=2),
        "qualifier_tags": qual_c.items_above_share(QUALIFIER_SHARE_CAP, min_count=2),
        "content_bigrams": avoid_bigrams,
    }

    health = {
        "small_sample": small_sample,
        "min_worlds_for_flags": min_worlds_for_flags,
        "unique_worlds": unique_worlds,
        "name_share_threshold": name_share_cap,
        "qualifier_share_threshold": QUALIFIER_SHARE_CAP,
        "distinct_2_floor": DISTINCT_2_FLOOR,
        "near_duplicate_rate_threshold": NEAR_DUP_RATE_CAP,
        "entropy_floor": ENTITY_ENTROPY_FLOOR,
        "healthy": len(flags) == 0,
        "flag_codes": [f["code"] for f in flags],
        "flags": flags,
    }
    return health, suggested_avoid


def evaluate_dataset_diversity(
    records: Sequence[Any],
    *,
    min_worlds_for_flags: int = DEFAULT_MIN_WORLDS_FOR_FLAGS,
) -> dict[str, Any]:
    """Compute offline entity concentration, lexical/n-gram stats, structural distributions, and health flags."""
    if min_worlds_for_flags < 1:
        raise ValueError(f"min_worlds_for_flags must be >= 1; got {min_worlds_for_flags}")

    norm_records = [_normalize_record(r) for r in records]
    unique_worlds = len(_group_records_by_world(norm_records))
    unique_scenarios = len({(r["world_id"], r["scenario_id"]) for r in norm_records if r["scenario_id"]})

    raw_counters, db_label_texts = _collect_entity_concentration(norm_records)
    entity_concentration = {
        key: val.summarize(top_k=10) if isinstance(val, _CanonicalCounter) else val
        for key, val in raw_counters.items()
    }

    prompt_dist, prompt_bigram_counts = _analyze_text_corpus(
        [r["prompt"] for r in norm_records],
        include_openers=True,
    )
    db_label_dist, _ = _analyze_text_corpus(db_label_texts, include_openers=False)
    prompt_dups = _compute_prompt_duplicates(norm_records)

    structural = _collect_structural_distributions(norm_records)
    health, suggested_avoid = _evaluate_health_and_avoid_list(
        unique_worlds=unique_worlds,
        min_worlds_for_flags=min_worlds_for_flags,
        raw_counters=raw_counters,
        entity_summaries=entity_concentration,
        prompt_text_dist=prompt_dist,
        prompt_bigram_counts=prompt_bigram_counts,
        prompt_dups=prompt_dups,
    )

    return {
        "summary": {
            "total_tasks": len(norm_records),
            "unique_worlds": unique_worlds,
            "unique_scenarios": unique_scenarios,
            "small_sample": health["small_sample"],
            "healthy": health["healthy"],
            "flag_count": len(health["flags"]),
            "flag_codes": list(health["flag_codes"]),
        },
        "entity_concentration": entity_concentration,
        "text_distributions": {
            "prompts": prompt_dist,
            "db_record_labels": db_label_dist,
            "prompt_duplicates": prompt_dups,
        },
        "structural_distributions": structural,
        "health": health,
        "suggested_avoid_tokens": suggested_avoid,
    }


def _fmt_top_list(items: Sequence[Mapping[str, Any]], key_name: str = "value", limit: int = 5) -> str:
    if not items:
        return "none"
    return ", ".join(f"`{it[key_name]}` ({it['count']}, {it['share']:.1%})" for it in items[:limit])


def format_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a concise Markdown summary from an ``evaluate_dataset_diversity`` report dict."""
    summary = report["summary"]
    health = report["health"]
    ec = report["entity_concentration"]
    td = report["text_distributions"]
    sd = report["structural_distributions"]
    avoid = report["suggested_avoid_tokens"]

    status_str = "HEALTHY" if health["healthy"] else f"WARNINGS ({len(health['flags'])})"
    if health["small_sample"]:
        status_str += f" [small_sample: {summary['unique_worlds']} < {health['min_worlds_for_flags']} worlds]"

    lines = [
        "# Dataset Diversity & Distribution Evaluation",
        "",
        f"- **Tasks**: `{summary['total_tasks']}` | **Unique Worlds**: `{summary['unique_worlds']}` | **Scenarios**: `{summary['unique_scenarios']}`",
        f"- **Health Status**: **{status_str}**",
        f"- **Stacked Parentheticals `(...) (...)`**: `{ec['stacked_parentheticals']['count']}` (DB: `{ec['stacked_parentheticals']['db_cell_count']}`, Prompts: `{ec['stacked_parentheticals']['prompt_count']}`)",
        "",
    ]

    if health["flags"]:
        lines.extend(["## Health Warnings", ""])
        for flg in health["flags"]:
            lines.append(f"- **`{flg['code']}`**: {flg['message']}")
        lines.append("")

    lines.extend(
        [
            "## 1. Entity & Name Concentration (Deduplicated per Unique World)",
            "",
            "| Bucket | Unique | Total | Unique Ratio | Norm Entropy | Max Share | Top Items |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for label, key in (
        ("First Names", "first_names"),
        ("Last Names", "last_names"),
        ("Full Names", "full_names"),
        ("Org / Email Domains", "org_email_domains"),
        ("Record Titles", "record_titles"),
        ("Qualifiers (`(...)` / U1 / U2)", "qualifier_tags"),
        ("F4 Missing Capabilities", "f4_missing_capabilities"),
    ):
        b = ec[key]
        lines.append(
            f"| {label} | {b['unique_count']} | {b['total_count']} | {b['unique_ratio']:.4f} | "
            f"{b['normalized_entropy']:.4f} | {b['max_share']:.2%} | {_fmt_top_list(b['top_10'])} |"
        )

    p_dist = td["prompts"]
    l_dist = td["db_record_labels"]
    dups = td["prompt_duplicates"]
    lines.extend(
        [
            "",
            "## 2. Word, N-gram & Character Distributions",
            "",
            "| Corpus | Count | Chars (min/med/max) | Words (min/med/max) | ASCII % | Digit % | Punct % | Avg `(...)` | dist-1 | dist-2 | dist-3 |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
            (
                f"| Prompts | {p_dist['count']} | "
                f"{p_dist['char_length']['min']}/{p_dist['char_length']['median']}/{p_dist['char_length']['max']} | "
                f"{p_dist['word_length']['min']}/{p_dist['word_length']['median']}/{p_dist['word_length']['max']} | "
                f"{p_dist['char_classes']['ascii_only_pct']:.1f}% | {p_dist['char_classes']['digit_pct']:.1f}% | "
                f"{p_dist['char_classes']['punctuation_pct']:.1f}% | {p_dist['char_classes']['avg_parenthetical_count']:.2f} | "
                f"{p_dist['distinct_1']:.4f} | {p_dist['distinct_2']:.4f} | {p_dist['distinct_3']:.4f} |"
            ),
            (
                f"| DB Labels | {l_dist['count']} | "
                f"{l_dist['char_length']['min']}/{l_dist['char_length']['median']}/{l_dist['char_length']['max']} | "
                f"{l_dist['word_length']['min']}/{l_dist['word_length']['median']}/{l_dist['word_length']['max']} | "
                f"{l_dist['char_classes']['ascii_only_pct']:.1f}% | {l_dist['char_classes']['digit_pct']:.1f}% | "
                f"{l_dist['char_classes']['punctuation_pct']:.1f}% | {l_dist['char_classes']['avg_parenthetical_count']:.2f} | "
                f"{l_dist['distinct_1']:.4f} | {l_dist['distinct_2']:.4f} | {l_dist['distinct_3']:.4f} |"
            ),
            "",
            f"- **Prompt Duplicates (non-twin)**: exact=`{dups['exact_duplicate_rate']:.2%}` (`{dups['exact_duplicate_pairs']}` pairs), "
            f"near (`Jaccard >= 0.8`)=`{dups['near_duplicate_rate']:.2%}` (`{dups['near_duplicate_pairs']}` pairs), "
            f"twin pairs excluded=`{dups['twin_pairs_excluded']}`",
            f"- **Top Prompt Content Unigrams**: {_fmt_top_list(p_dist['top_25_content_unigrams'], 'token', 8)}",
            f"- **Top Prompt Content Bigrams**: {_fmt_top_list(p_dist['top_20_content_bigrams'], 'bigram', 8)}",
            f"- **Top Prompt Opener 3-grams**: {_fmt_top_list(p_dist.get('top_10_opener_3grams', ()), 'ngram', 5)}",
            f"- **Top Prompt Opener 4-grams**: {_fmt_top_list(p_dist.get('top_10_opener_4grams', ()), 'ngram', 5)}",
        ]
    )

    dom = sd["domains"]
    app_r = sd["app_name_reuse"]
    tbl_r = sd["table_name_reuse"]
    rows_d = sd["table_row_counts"]
    lines.extend(
        [
            "",
            "## 3. Theme, Domain & Structural Distributions",
            "",
            f"- **Domains**: `{dom['unique_domains']}` unique across `{dom['unique_worlds']}` worlds (`entropy={dom['normalized_entropy']:.4f}`)",
            f"- **Native App Reuse**: `{app_r['unique_count']}/{app_r['total_count']}` unique (`reuse_rate={app_r['reuse_rate']:.2%}`)",
            f"- **Native Table Reuse**: `{tbl_r['unique_count']}/{tbl_r['total_count']}` unique (`reuse_rate={tbl_r['reuse_rate']:.2%}`)",
            f"- **Table Row Counts**: `{rows_d['table_count']}` tables, min=`{rows_d['min']}`, median=`{rows_d['median']}`, max=`{rows_d['max']}`, in `10-25` band=`{rows_d['share_in_target_band_10_25']:.1%}`",
            "",
            "### Task-Level Dimensions",
            "",
            "| Dimension | Unique | Norm Entropy | Counts |",
            "|---|---:|---:|---|",
        ]
    )
    for dim_key, dim_val in sd["task_distributions"].items():
        counts_str = ", ".join(f"`{k}`: {v}" for k, v in list(dim_val["counts"].items())[:8]) or "none"
        lines.append(
            f"| `{dim_key}` | {dim_val['unique_count']} | {dim_val['normalized_entropy']:.4f} | {counts_str} |"
        )

    lines.extend(
        [
            "",
            "## 4. Suggested Avoid-List Tokens",
            "",
            f"- **First Names**: {avoid['first_names'] or 'none'}",
            f"- **Full Names**: {avoid['full_names'] or 'none'}",
            f"- **Qualifiers**: {avoid['qualifier_tags'] or 'none'}",
            f"- **Content Bigrams**: {avoid['content_bigrams'] or 'none'}",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for offline dataset diversity evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate entity concentration, lexical n-grams, and structural diversity offline ($0)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input exported Arrow JSONL file or directory of task_*.json files.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON diversity report.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional path to write formatted Markdown diversity report.",
    )
    parser.add_argument(
        "--min-worlds-for-flags",
        type=int,
        default=DEFAULT_MIN_WORLDS_FOR_FLAGS,
        help="Minimum unique worlds required before firing sample-sensitive concentration warnings.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run offline diversity evaluation from CLI arguments."""
    args = parse_args(argv)
    records = load_dataset_records(args.input)
    report = evaluate_dataset_diversity(records, min_worlds_for_flags=args.min_worlds_for_flags)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(format_markdown_report(report), encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
