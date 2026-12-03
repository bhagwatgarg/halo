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
from collections.abc import Iterable, Mapping, Sequence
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
TARGET_PAGE_1_SHARE_CAP = 0.75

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

_HONORIFICS = frozenset("dr mr ms mrs mx prof jr sr ii iii iv md phd".split())
_FIRST_NAME_COLS = frozenset({"first name", "given name", "forename"})
_LAST_NAME_COLS = frozenset({"last name", "surname", "family name"})
_EXTRA_PERSON_ROLES = frozenset(
    "volunteer player coach guardian parent speaker trainer inspector technician engineer "
    "organizer participant candidate host borrower lender".split()
)
_EXTRA_PERSON_EXCLUDES = PERSON_LABEL_EXCLUDE_WORDS | frozenset(
    "opponent team squad club venue branch store shop studio clinic school agency carrier "
    "supplier plot kit batch session course match event path url status".split()
)
_PROSE_OR_META_COLS = frozenset(
    "body content description notes note memo details comment comments path src_path dest_path "
    "url uri email phone timezone status".split()
)
_TITLE_COL_WORDS = frozenset("title subject label name summary headline topic item venue supplies".split())
_NON_TITLE_WORDS = frozenset("email path url uri phone status code id".split())
_F4_GENERIC_KW = frozenset("missing unavailable capability pivot alternative".split())
_U2_GENERIC_KW = frozenset("partial recipient disambiguate".split())
_STOPWORDS = frozenset(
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


def _norm_entropy(counts: Iterable[int], denom_n: int) -> float:
    vals = [c for c in counts if c > 0]
    total = sum(vals)
    if total == 0 or denom_n <= 1:
        return 0.0
    raw_h = -sum((c / total) * math.log2(c / total) for c in vals)
    return min(1.0, max(0.0, raw_h / math.log2(denom_n)))


def _top_ranked(counts: Counter[str], key_name: str, limit: int) -> list[dict[str, Any]]:
    total = sum(counts.values())
    if not total:
        return []
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return [{key_name: k, "count": cnt, "share": round(cnt / total, 4)} for k, cnt in ranked]


class _CanonicalCounter:
    """Case-insensitive frequency counter preserving first-seen display spelling."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.display: dict[str, str] = {}

    def add(self, raw_value: str) -> None:
        if cleaned := str(raw_value or "").strip():
            key = cleaned.lower()
            self.counts[key] += 1
            self.display.setdefault(key, cleaned)

    def add_unique(self, values: Iterable[str]) -> None:
        seen: set[str] = set()
        for val in values:
            cleaned = str(val or "").strip()
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                self.counts[key] += 1
                self.display.setdefault(key, cleaned)

    def _ranked(self) -> list[tuple[str, int]]:
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], self.display[kv[0]].lower()))

    def summarize(self, *, top_k: int = 10) -> dict[str, Any]:
        total = sum(self.counts.values())
        ranked = self._ranked()
        top_key, top_cnt = ranked[0] if ranked else (None, 0)
        norm_h = 0.0 if total == 0 else (1.0 if total == 1 else _norm_entropy(self.counts.values(), total))
        return {
            "unique_count": len(self.counts),
            "total_count": total,
            "unique_ratio": round(len(self.counts) / total, 4) if total else 0.0,
            "normalized_entropy": round(norm_h, 4),
            "max_share": round(top_cnt / total, 4) if total else 0.0,
            "max_count": top_cnt,
            "max_item": self.display[top_key] if top_key is not None else None,
            "top_10": [
                {"value": self.display[k], "count": cnt, "share": round(cnt / total, 4)} for k, cnt in ranked[:top_k]
            ],
        }

    def items_above_share(self, share_cap: float, *, min_count: int = 2, limit: int = 25) -> list[str]:
        total = sum(self.counts.values())
        if not total:
            return []
        return [self.display[k] for k, cnt in self._ranked() if cnt >= min_count and (cnt / total) > share_cap][:limit]


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    pos = (len(sorted_vals) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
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
        spec, meta = raw.model_dump(), {}
    elif isinstance(raw, ArrowTaskRow):
        spec, meta = json.loads(raw.spec_json), raw.model_dump(exclude={"spec_json"})
    elif isinstance(raw, Mapping):
        if raw.get("spec_json") is not None:
            raw_spec = raw["spec_json"]
            spec = json.loads(raw_spec) if isinstance(raw_spec, str) else dict(raw_spec)
            meta = {k: v for k, v in raw.items() if k != "spec_json"}
        elif raw.get("task") is not None:
            inner = raw["task"]
            spec = inner.model_dump() if isinstance(inner, CompiledTaskSpec) else dict(inner)
            meta = {k: v for k, v in raw.items() if k != "task"}
        else:
            spec, meta = dict(raw), {}
    else:
        raise TypeError(f"Unsupported dataset record type: {type(raw).__name__}")

    world_ir = dict(spec.get("world_ir") or {})
    pert = dict(spec.get("perturbation") or {})
    plan = dict(spec.get("task_plan_ir") or {})
    coarse = dict(spec.get("coarse_prompt") or {})
    return {
        "task_id": str(spec.get("task_id") or meta.get("task_id") or ""),
        "world_id": str(spec.get("world_id") or world_ir.get("world_id") or meta.get("world_id") or ""),
        "scenario_id": str(spec.get("scenario_id") or meta.get("scenario_id") or ""),
        "prompt": str(spec.get("prompt") or meta.get("prompt") or ""),
        "archetype": str(spec.get("archetype") or meta.get("archetype") or plan.get("archetype") or "unknown"),
        "category": str(spec.get("category") or meta.get("category") or pert.get("category") or "unknown"),
        "complexity_tier": str(meta.get("complexity_tier") or plan.get("complexity_tier") or "single_write"),
        "voice_style": str(meta.get("voice_style") or coarse.get("style_persona") or "unknown"),
        "generator_model": str(meta.get("generator_model") or spec.get("generator_model") or "unspecified"),
        "ops": tuple(str(op) for op in (pert.get("ops") or ())),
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
        task_files = sorted(src.glob("task_*.json")) or sorted(p for p in src.rglob("task_*.json") if p.is_file())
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
            if stripped := line.strip():
                try:
                    out.append(_normalize_record(json.loads(stripped)))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_no} of {src}: {exc}") from exc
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
    return bool(words & _EXTRA_PERSON_ROLES) and not (words & _EXTRA_PERSON_EXCLUDES)


def _prose_col_set(tbl: Mapping[str, Any]) -> set[str]:
    cols = set(tbl.get("prose_columns") or ())
    if tbl.get("prose_target_column"):
        cols.add(str(tbl["prose_target_column"]))
    return cols


def _is_record_title_col(col: Mapping[str, Any], tbl: Mapping[str, Any]) -> bool:
    col_name = str(col.get("name") or "")
    human = humanize_identifier(col_name)
    if (
        col.get("col_type") != "str"
        or not col_name
        or col_name in {tbl.get("primary_key"), tbl.get("owner_column")}
        or col.get("foreign_key") is not None
        or _ID_COL_RE.search(col_name)
        or col_name in _prose_col_set(tbl)
        or col_name.lower() in _PROSE_OR_META_COLS
        or _is_person_col(col_name, str(tbl.get("name") or ""))
        or human in _FIRST_NAME_COLS
        or human in _LAST_NAME_COLS
    ):
        return False
    words = set(human.split())
    return bool(words & _TITLE_COL_WORDS) and not (words & _NON_TITLE_WORDS)


def _parse_person_name(raw_name: str) -> tuple[str, str, str] | None:
    stripped = strip_trailing_parenthetical(raw_name).strip()
    if not stripped or "@" in stripped or any(ch.isdigit() for ch in stripped):
        return None
    words = [
        w
        for w in _NAME_WORD_RE.findall(stripped)
        if w.lower().strip("'-") not in _HONORIFICS and len(w.strip("'-")) >= 2
    ]
    if not words:
        return None
    return (words[0], "", words[0]) if len(words) == 1 else (words[0], words[-1], " ".join(words))


def _extract_pert_qualifiers(spec: Mapping[str, Any]) -> list[str]:
    ops = set((spec.get("perturbation") or {}).get("ops") or ())
    k_items = spec.get("k_allowed") or ()
    out: list[str] = []

    if "U1_db_entity_collision" in ops and (
        u1 := next((k for k in k_items if str(k.get("item_id") or "").endswith("__u1")), None)
    ):
        u1_kw = {str(x).lower() for x in (u1.get("match_keywords") or ())}
        out.extend(
            tok_s
            for tok in (spec.get("forbidden_leak_tokens") or ())
            if (tok_s := str(tok).strip())
            and not tok_s.isdigit()
            and tok_s.lower() in u1_kw
            and not _ID_COL_RE.search(tok_s)
            and not re.fullmatch(r"[A-Za-z]+[-_]\d+", tok_s)
        )

    if "U2_cross_app_partial_ref" in ops:
        req = [
            str(t).strip()
            for t in ((spec.get("coarse_prompt") or {}).get("required_verbatim_tokens") or ())
            if str(t).strip()
        ]
        leaks = [str(t).strip() for t in (spec.get("forbidden_leak_tokens") or ()) if str(t).strip()]
        u2_out = [
            rem
            for ptok in req
            for ltok in leaks
            if ltok.lower().startswith(f"{ptok.lower()} ")
            and (rem := strip_trailing_parenthetical(ltok[len(ptok) :]).strip("()[] "))
        ]
        if not u2_out and (u2 := next((k for k in k_items if str(k.get("item_id") or "").endswith("__u2")), None)):
            excl = _U2_GENERIC_KW | {t.lower() for t in req} | {t.lower() for t in leaks}
            u2_out = [
                kw_s
                for kw in (u2.get("match_keywords") or ())
                if (kw_s := str(kw).strip()) and kw_s.lower() not in excl
            ]
        out.extend(dict.fromkeys(u2_out))
    return out


def _extract_f4_capabilities(spec: Mapping[str, Any]) -> list[str]:
    pert = spec.get("perturbation") or {}
    if "F4_missing_api_capability_pivot" not in (pert.get("ops") or ()):
        return []
    params = pert.get("params") or {}
    if isinstance(params, Mapping) and params.get("missing_capability"):
        return [str(params["missing_capability"]).strip()]
    req = [
        str(t).strip()
        for t in ((spec.get("coarse_prompt") or {}).get("required_verbatim_tokens") or ())
        if str(t).strip()
    ]
    req_by_lower = {t.lower(): t for t in req}
    if f4 := next((k for k in (spec.get("k_allowed") or ()) if str(k.get("item_id") or "").endswith("__f4")), None):
        from_kw = [
            req_by_lower.get(kw_s, kw_s)
            for kw in (f4.get("match_keywords") or ())
            if (kw_s := str(kw).strip().lower()) and kw_s not in _F4_GENERIC_KW
        ]
        if from_kw:
            return list(dict.fromkeys(from_kw))
    return list(dict.fromkeys(t for t in req if "_" in t or any(ch.isupper() for ch in t[1:])))


def _group_records_by_world(records: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for idx, rec in enumerate(records):
        grouped.setdefault(rec["world_id"] or f"__unnamed_world_{idx}", []).append(rec)
    return grouped


def _native_apps_for_task(rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    apps = list(rec["world_ir"].get("apps") or ())
    borrowed = set(rec.get("borrowed_distractors") or ())
    return [a for a in apps if str(a.get("name") or "") not in borrowed] or apps


def _scan_stacked_and_f4(records: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], _CanonicalCounter]:
    f4_caps = _CanonicalCounter()
    db_hits: dict[tuple[str, str, str, str, str, str], str] = {}
    prompt_hits: dict[str, str] = {}
    for rec in records:
        if rec["prompt"] and _STACKED_PARENS_RE.search(rec["prompt"]):
            prompt_hits[rec["task_id"] or f"task_{len(prompt_hits)}"] = rec["prompt"]
        for cap in _extract_f4_capabilities(rec["spec"]):
            f4_caps.add(cap)
        for app in rec["world_ir"].get("apps") or ():
            app_n = str(app.get("name") or "")
            for tbl in app.get("tables") or ():
                tbl_n, pk_col = str(tbl.get("name") or ""), str(tbl.get("primary_key") or "")
                for r_idx, row in enumerate(tbl.get("seed_rows") or ()):
                    if not isinstance(row, Mapping):
                        continue
                    pk_s = str(row.get(pk_col, r_idx))
                    for col_n, val in row.items():
                        if isinstance(val, str) and _STACKED_PARENS_RE.search(val):
                            db_hits[(rec["world_id"], app_n, tbl_n, pk_s, str(col_n), val)] = (
                                f"{rec['world_id']}:{app_n}.{tbl_n}[{pk_s}].{col_n}={val}"
                            )
    examples = [*list(db_hits.values())[:6], *[f"prompt[{t}]: {p}" for t, p in list(prompt_hits.items())[:4]]][:10]
    return {
        "count": len(db_hits) + len(prompt_hits),
        "db_cell_count": len(db_hits),
        "prompt_count": len(prompt_hits),
        "examples": examples,
    }, f4_caps


def _collect_world_entities(
    w_records: Sequence[dict[str, Any]], db_label_texts: list[str]
) -> tuple[dict[str, str], ...]:
    ordered = sorted(w_records, key=lambda r: (len(r["ops"]), r["task_id"]))
    owner = ordered[0]["world_ir"].get("owner_profile") or {}
    w_full, w_first, w_last, w_domains, w_titles, w_quals = ({} for _ in range(6))

    if parsed_o := _parse_person_name(str(owner.get("name") or "")):
        w_full.setdefault(parsed_o[2].lower(), parsed_o[2])
    for dom in _EMAIL_RE.findall(str(owner.get("email") or "")):
        w_domains.setdefault(dom.lower(), dom.lower())

    seen_rows: set[tuple[str, str, str]] = set()
    seen_cells: set[tuple[str, str, str, str]] = set()
    for rec in ordered:
        for tag in _extract_pert_qualifiers(rec["spec"]):
            w_quals.setdefault(tag.lower(), tag)
        for app in _native_apps_for_task(rec):
            app_n = str(app.get("name") or "")
            for tbl in app.get("tables") or ():
                tbl_n = str(tbl.get("name") or "")
                pk_col, owner_col = str(tbl.get("primary_key") or ""), str(tbl.get("owner_column") or "")
                cols = list(tbl.get("columns") or ())
                prose_cols = _prose_col_set(tbl)
                first_cols = [
                    str(c["name"]) for c in cols if humanize_identifier(str(c.get("name") or "")) in _FIRST_NAME_COLS
                ]
                last_cols = [
                    str(c["name"]) for c in cols if humanize_identifier(str(c.get("name") or "")) in _LAST_NAME_COLS
                ]
                person_cols = {
                    str(c["name"])
                    for c in cols
                    if c.get("col_type") == "str" and _is_person_col(str(c.get("name") or ""), tbl_n)
                }
                title_cols = {str(c["name"]) for c in cols if _is_record_title_col(c, tbl)}

                for r_idx, row in enumerate(tbl.get("seed_rows") or ()):
                    if not isinstance(row, Mapping):
                        continue
                    pk_s = str(row.get(pk_col, r_idx))
                    row_key = (app_n, tbl_n, pk_s)
                    is_new = row_key not in seen_rows
                    seen_rows.add(row_key)

                    for col in cols:
                        if col.get("col_type") != "str":
                            continue
                        c_name = str(col.get("name") or "")
                        val = row.get(c_name)
                        if not isinstance(val, str) or not (val_s := val.strip()):
                            continue
                        if (
                            c_name not in {pk_col, owner_col}
                            and c_name not in prose_cols
                            and c_name.lower() not in {"body", "content"}
                            and (m := _TRAILING_PARENS_SPAN_RE.search(val_s))
                        ):
                            for q_tag in re.findall(r"\(([^()]+)\)", m.group(0)):
                                if qt := q_tag.strip():
                                    w_quals.setdefault(qt.lower(), qt)
                        if not is_new:
                            continue
                        if c_name != owner_col and ("@" in val_s or "email" in c_name.lower()):
                            for dom in _EMAIL_RE.findall(val_s):
                                w_domains.setdefault(dom.lower(), dom.lower())
                        cell_key = (app_n, tbl_n, pk_s, c_name)
                        if c_name in person_cols:
                            if p := _parse_person_name(val_s):
                                w_full.setdefault(p[2].lower(), p[2])
                            if cell_key not in seen_cells:
                                seen_cells.add(cell_key)
                                db_label_texts.append(val_s)
                        elif c_name in title_cols and len(val_s) <= 160 and not val_s.startswith("/"):
                            if stem := strip_trailing_parenthetical(val_s).strip():
                                w_titles.setdefault(stem.lower(), stem)
                            if cell_key not in seen_cells:
                                seen_cells.add(cell_key)
                                db_label_texts.append(val_s)

                    if is_new and (first_cols or last_cols):
                        f_raw = str(row.get(first_cols[0], "") or "").strip() if first_cols else ""
                        l_raw = str(row.get(last_cols[0], "") or "").strip() if last_cols else ""
                        if f_raw and l_raw and (p := _parse_person_name(f"{f_raw} {l_raw}")):
                            w_full.setdefault(p[2].lower(), p[2])
                        elif f_raw and not l_raw and (p := _parse_person_name(f_raw)):
                            w_first.setdefault(p[0].lower(), p[0])
                        elif l_raw and not f_raw and (p := _parse_person_name(l_raw)):
                            w_last.setdefault(p[0].lower(), p[0])

    return w_full, w_first, w_last, w_domains, w_titles, w_quals


def _collect_entity_concentration(records: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    first_names, last_names, full_names = _CanonicalCounter(), _CanonicalCounter(), _CanonicalCounter()
    org_domains, record_titles, qualifier_tags = _CanonicalCounter(), _CanonicalCounter(), _CanonicalCounter()
    stacked_summary, f4_capabilities = _scan_stacked_and_f4(records)
    db_label_texts: list[str] = []

    for w_records in _group_records_by_world(records).values():
        w_full, w_first, w_last, w_domains, w_titles, w_quals = _collect_world_entities(w_records, db_label_texts)
        full_names.add_unique(w_full.values())
        for full_n in w_full.values():
            if parsed := _parse_person_name(full_n):
                if parsed[0]:
                    first_names.add(parsed[0])
                if parsed[1]:
                    last_names.add(parsed[1])
        for sf in w_first.values():
            first_names.add(sf)
        for sl in w_last.values():
            last_names.add(sl)
        org_domains.add_unique(w_domains.values())
        record_titles.add_unique(w_titles.values())
        qualifier_tags.add_unique(w_quals.values())

    return {
        "first_names": first_names,
        "last_names": last_names,
        "full_names": full_names,
        "org_email_domains": org_domains,
        "record_titles": record_titles,
        "qualifier_tags": qualifier_tags,
        "f4_missing_capabilities": f4_capabilities,
        "stacked_parentheticals": stacked_summary,
    }, db_label_texts


def _is_content_word(tok: str) -> bool:
    return len(tok) >= 2 and not tok.isdigit() and tok not in _STOPWORDS


def _analyze_text_corpus(
    texts: Sequence[str], *, include_openers: bool = False
) -> tuple[dict[str, Any], Counter[str]]:
    clean = [str(t) for t in texts if str(t).strip()]
    n_docs = len(clean)
    char_lengths = [len(t) for t in clean]
    total_chars = sum(char_lengths)
    doc_tokens = [_WORD_RE.findall(t.lower()) for t in clean]
    unigrams = [tok for words in doc_tokens for tok in words]
    bigrams = [tuple(words[i : i + 2]) for words in doc_tokens for i in range(len(words) - 1)]
    trigrams = [tuple(words[i : i + 3]) for words in doc_tokens for i in range(len(words) - 2)]

    content_uni = Counter(tok for tok in unigrams if _is_content_word(tok))
    content_bi = Counter(
        f"{w1} {w2}"
        for words in doc_tokens
        for w1, w2 in zip(words, words[1:], strict=False)
        if _is_content_word(w1) and _is_content_word(w2)
    )
    digit_chars = sum(ch.isdigit() for t in clean for ch in t)
    punct_chars = sum(ch in string.punctuation or unicodedata.category(ch).startswith("P") for t in clean for ch in t)

    result: dict[str, Any] = {
        "count": n_docs,
        "char_length": _numeric_summary(char_lengths),
        "char_classes": {
            "ascii_only_pct": round(100.0 * sum(t.isascii() for t in clean) / n_docs, 2) if n_docs else 0.0,
            "digit_pct": round(100.0 * digit_chars / total_chars, 2) if total_chars else 0.0,
            "punctuation_pct": round(100.0 * punct_chars / total_chars, 2) if total_chars else 0.0,
            "avg_parenthetical_count": round(sum(len(_PAREN_GROUP_RE.findall(t)) for t in clean) / n_docs, 4)
            if n_docs
            else 0.0,
        },
        "word_length": _numeric_summary([len(w) for w in doc_tokens]),
        "distinct_1": round(len(set(unigrams)) / len(unigrams), 4) if unigrams else 0.0,
        "distinct_2": round(len(set(bigrams)) / len(bigrams), 4) if bigrams else 0.0,
        "distinct_3": round(len(set(trigrams)) / len(trigrams), 4) if trigrams else 0.0,
        "top_25_content_unigrams": _top_ranked(content_uni, "token", 25),
        "top_20_content_bigrams": _top_ranked(content_bi, "bigram", 20),
    }
    if include_openers:
        result["top_10_opener_3grams"] = _top_ranked(
            Counter(" ".join(w[:3]) for w in doc_tokens if len(w) >= 3), "ngram", 10
        )
        result["top_10_opener_4grams"] = _top_ranked(
            Counter(" ".join(w[:4]) for w in doc_tokens if len(w) >= 4), "ngram", 10
        )
    return result, content_bi


def _is_intentional_twin_pair(rec_a: Mapping[str, Any], rec_b: Mapping[str, Any]) -> bool:
    sc_a, sc_b = str(rec_a.get("scenario_id") or "").strip(), str(rec_b.get("scenario_id") or "").strip()
    if sc_a and sc_a == sc_b:
        return True
    tid_a, tid_b = str(rec_a.get("task_id") or "").strip(), str(rec_b.get("task_id") or "").strip()
    return bool(tid_b and (rec_a.get("twin_of") or "") == tid_b) or bool(
        tid_a and (rec_b.get("twin_of") or "") == tid_a
    )


def _compute_prompt_duplicates(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    dedup: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, rec in enumerate(records):
        tid = rec["task_id"] or f"__row_{idx}"
        if tid not in seen:
            seen.add(tid)
            dedup.append(rec)

    n = len(dedup)
    tokenized = [_WORD_RE.findall(str(r["prompt"] or "").lower()) for r in dedup]
    norm_texts = [" ".join(w) for w in tokenized]
    shingles = [
        set() if not w else ({tuple(w)} if len(w) < 3 else {tuple(w[i : i + 3]) for i in range(len(w) - 2)})
        for w in tokenized
    ]

    twin_excluded = exact_pairs = near_pairs = 0
    exact_tasks: set[str] = set()
    near_tasks: set[str] = set()
    hits: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            ra, rb = dedup[i], dedup[j]
            if _is_intentional_twin_pair(ra, rb):
                twin_excluded += 1
                continue
            tid_a, tid_b = ra["task_id"] or f"__row_{i}", rb["task_id"] or f"__row_{j}"
            is_exact = bool(norm_texts[i] and norm_texts[i] == norm_texts[j])
            union = shingles[i] | shingles[j]
            jac = 1.0 if is_exact else (len(shingles[i] & shingles[j]) / len(union) if union else 0.0)
            if is_exact:
                exact_pairs += 1
                exact_tasks.update((tid_a, tid_b))
            if jac >= NEAR_DUP_JACCARD_THRESHOLD:
                near_pairs += 1
                near_tasks.update((tid_a, tid_b))
                hits.append(
                    {
                        "task_id_a": tid_a,
                        "task_id_b": tid_b,
                        "scenario_id_a": ra["scenario_id"],
                        "scenario_id_b": rb["scenario_id"],
                        "jaccard": round(jac, 4),
                        "exact": is_exact,
                    }
                )

    hits.sort(key=lambda h: (-h["jaccard"], h["task_id_a"], h["task_id_b"]))
    return {
        "distinct_tasks_compared": n,
        "twin_pairs_excluded": twin_excluded,
        "exact_duplicate_pairs": exact_pairs,
        "near_duplicate_pairs": near_pairs,
        "exact_duplicate_task_count": len(exact_tasks),
        "near_duplicate_task_count": len(near_tasks),
        "exact_duplicate_rate": round(len(exact_tasks) / n, 4) if n else 0.0,
        "near_duplicate_rate": round(len(near_tasks) / n, 4) if n else 0.0,
        "examples": hits[:10],
    }


def _summarize_categorical(values: Sequence[str]) -> dict[str, Any]:
    counts: Counter[str] = Counter(str(v) for v in values if str(v))
    total, unique = sum(counts.values()), len(counts)
    ordered = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return {
        "total_count": total,
        "unique_count": unique,
        "normalized_entropy": round(_norm_entropy(counts.values(), unique), 4),
        "counts": ordered,
        "shares": {k: round(v / total, 4) for k, v in ordered.items()} if total else {},
    }


def _summarize_reuse(counter: _CanonicalCounter) -> dict[str, Any]:
    s = counter.summarize(top_k=10)
    total, unique = s["total_count"], s["unique_count"]
    reused_unique = sum(cnt >= 2 for cnt in counter.counts.values())
    return {
        "total_count": total,
        "unique_count": unique,
        "reuse_rate": round(1.0 - (unique / total), 4) if total else 0.0,
        "reused_unique_count": reused_unique,
        "reused_unique_rate": round(reused_unique / unique, 4) if unique else 0.0,
        "normalized_entropy": s["normalized_entropy"],
        "max_share": s["max_share"],
        "top_10": s["top_10"],
    }


def _compute_target_page_distribution(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {"page_1": 0, "page_2": 0, "page_3_plus": 0}
    pages: list[int] = []
    for rec in records:
        plan = rec["spec"].get("task_plan_ir") or {}
        target_tbl = str(plan.get("target_table") or "").strip()
        target_pk = str(plan.get("target_pk") or "").strip()
        if not target_tbl or not target_pk:
            continue
        primary_apps = {str(a) for a in (plan.get("primary_apps") or ())}
        apps = list(rec["world_ir"].get("apps") or ())
        ordered_apps = sorted(apps, key=lambda a: (0 if str(a.get("name") or "") in primary_apps else 1))
        found_page: int | None = None
        for app in ordered_apps:
            for tbl in app.get("tables") or ():
                if str(tbl.get("name") or "") != target_tbl:
                    continue
                pk_col = str(tbl.get("primary_key") or "")
                pk_col_type = next(
                    (
                        str(c.get("col_type") or "")
                        for c in (tbl.get("columns") or ())
                        if isinstance(c, Mapping) and str(c.get("name") or "") == pk_col
                    ),
                    "",
                )
                seed_rows = [r for r in (tbl.get("seed_rows") or ()) if isinstance(r, Mapping)]
                if pk_col_type == "int":

                    def _pk_int_key(r: Mapping[str, Any], _pk_col: str = pk_col) -> tuple[int, int, str]:
                        raw = r.get(_pk_col)
                        try:
                            return (0, int(raw), "")
                        except (TypeError, ValueError):
                            return (1, 0, str(raw if raw is not None else ""))

                    sorted_rows = sorted(seed_rows, key=_pk_int_key)
                else:
                    sorted_rows = sorted(seed_rows, key=lambda r: str(r.get(pk_col, "")))
                for sorted_idx, row in enumerate(sorted_rows):
                    if str(row.get(pk_col, "")) == target_pk:
                        ps = max(1, int(app.get("page_size") or rec["world_ir"].get("page_size") or 5))
                        found_page = (sorted_idx // ps) + 1
                        break
                if found_page is not None:
                    break
            if found_page is not None:
                break
        if found_page is not None:
            pages.append(found_page)
            if found_page == 1:
                counts["page_1"] += 1
            elif found_page == 2:
                counts["page_2"] += 1
            else:
                counts["page_3_plus"] += 1

    located = len(pages)
    return {
        "tasks_located": located,
        "tasks_total": len(records),
        "mean_page": round(sum(pages) / located, 2) if located else 0.0,
        "page_1_share": round(counts["page_1"] / located, 4) if located else 0.0,
        "counts": counts,
        "shares": {k: round(v / located, 4) for k, v in counts.items()} if located else {k: 0.0 for k in counts},
    }


def _collect_structural_distributions(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_world = _group_records_by_world(records)
    domain_c, native_app_c, all_app_c, native_tbl_c = (_CanonicalCounter() for _ in range(4))
    row_counts: list[int] = []
    world_regions: list[str] = []
    world_settings: list[str] = []
    app_dialects: dict[str, list[str]] = {
        "response_dialect": [],
        "error_dialect": [],
        "api_messiness": [],
        "page_size": [],
    }
    mixed_app_worlds = 0

    for w_records in by_world.values():
        ordered = sorted(w_records, key=lambda r: (len(r["ops"]), r["task_id"]))
        w_ir0 = ordered[0]["world_ir"]
        domain_c.add(str(w_ir0.get("domain") or "unknown"))
        pcard = w_ir0.get("persona_card") if isinstance(w_ir0.get("persona_card"), Mapping) else {}
        world_regions.append(str(pcard.get("region") or "unspecified"))
        world_settings.append(str(pcard.get("setting_kind") or "unspecified"))
        w_native_apps, w_all_apps, w_native_tbls = set(), set(), set()
        seen_tbls: set[tuple[str, str]] = set()
        native_dialect_sigs: dict[str, tuple[str, str, str, str]] = {}
        for rec in ordered:
            native_names = {str(a.get("name") or "") for a in _native_apps_for_task(rec)}
            for app in rec["world_ir"].get("apps") or ():
                if not (app_n := str(app.get("name") or "")):
                    continue
                w_all_apps.add(app_n)
                is_native = app_n in native_names
                if is_native:
                    w_native_apps.add(app_n)
                    if app_n not in native_dialect_sigs:
                        eff_r = str(
                            app.get("response_dialect") or rec["world_ir"].get("response_dialect") or "unknown"
                        )
                        eff_e = str(app.get("error_dialect") or rec["world_ir"].get("error_dialect") or "unknown")
                        eff_m = str(app.get("api_messiness") or rec["world_ir"].get("api_messiness") or "unknown")
                        eff_p = str(app.get("page_size") or rec["world_ir"].get("page_size") or "unknown")
                        native_dialect_sigs[app_n] = (eff_r, eff_e, eff_m, eff_p)
                        app_dialects["response_dialect"].append(eff_r)
                        app_dialects["error_dialect"].append(eff_e)
                        app_dialects["api_messiness"].append(eff_m)
                        app_dialects["page_size"].append(eff_p)
                for tbl in app.get("tables") or ():
                    if not (tbl_n := str(tbl.get("name") or "")):
                        continue
                    if is_native:
                        w_native_tbls.add(tbl_n)
                    if (app_n, tbl_n) not in seen_tbls:
                        seen_tbls.add((app_n, tbl_n))
                        row_counts.append(len(tbl.get("seed_rows") or ()))
        if len(set(native_dialect_sigs.values())) >= 2:
            mixed_app_worlds += 1
        native_app_c.add_unique(sorted(w_native_apps))
        all_app_c.add_unique(sorted(w_all_apps))
        native_tbl_c.add_unique(sorted(w_native_tbls))

    in_band = sum(10 <= n <= 25 for n in row_counts)
    dom_s = domain_c.summarize(top_k=10)
    target_page_dist = _compute_target_page_distribution(records)
    clean_parity = {"c2_negative_control": 0, "c3_negative_control": 0, "plain_clean": 0}
    intent_non_empty = 0
    for rec in records:
        spec_d = rec.get("spec") if isinstance(rec.get("spec"), Mapping) else {}
        coarse_d = spec_d.get("coarse_prompt") if isinstance(spec_d.get("coarse_prompt"), Mapping) else {}
        if coarse_d.get("constraint_intents"):
            intent_non_empty += 1
        if rec.get("category") == "normal":
            pert_d = spec_d.get("perturbation") if isinstance(spec_d.get("perturbation"), Mapping) else {}
            params_d = pert_d.get("params") if isinstance(pert_d.get("params"), Mapping) else {}
            pc = str(params_d.get("parity_control") or "").strip()
            if pc == "c2_negative_control":
                clean_parity["c2_negative_control"] += 1
            elif pc == "c3_negative_control":
                clean_parity["c3_negative_control"] += 1
            else:
                clean_parity["plain_clean"] += 1
    constraint_intents_share = round(intent_non_empty / len(records), 4) if records else 0.0
    return {
        "domains": {
            "unique_worlds": len(by_world),
            "unique_domains": dom_s["unique_count"],
            "unique_ratio": dom_s["unique_ratio"],
            "normalized_entropy": dom_s["normalized_entropy"],
            "max_share": dom_s["max_share"],
            "counts": {
                domain_c.display[k]: cnt
                for k, cnt in sorted(domain_c.counts.items(), key=lambda kv: (-kv[1], domain_c.display[kv[0]]))
            },
            "top_10": dom_s["top_10"],
        },
        "app_name_reuse": _summarize_reuse(native_app_c),
        "all_app_name_reuse_incl_borrowed": _summarize_reuse(all_app_c),
        "table_name_reuse": _summarize_reuse(native_tbl_c),
        "table_row_counts": {
            "table_count": len(row_counts),
            **_numeric_summary(row_counts),
            "in_target_band_10_25_count": in_band,
            "share_in_target_band_10_25": round(in_band / len(row_counts), 4) if row_counts else 0.0,
        },
        "target_page_distribution": target_page_dist,
        "persona_distributions": {
            "region": _summarize_categorical(world_regions),
            "setting_kind": _summarize_categorical(world_settings),
        },
        "per_app_dialect_spread": {
            "worlds_with_mixed_app_dialects": mixed_app_worlds,
            "mixed_app_dialect_world_share": round(mixed_app_worlds / len(by_world), 4) if by_world else 0.0,
            **{k: _summarize_categorical(vals) for k, vals in app_dialects.items()},
        },
        "clean_parity_controls": clean_parity,
        "constraint_intents_share": constraint_intents_share,
        "task_distributions": {
            "archetype": _summarize_categorical([r["archetype"] for r in records]),
            "category": _summarize_categorical([r["category"] for r in records]),
            "perturbation_operators": _summarize_categorical([op for r in records for op in r["ops"]]),
            "complication_budget": _summarize_categorical(
                ["B>=3" if len(r["ops"]) >= 3 else f"B={len(r['ops'])}" for r in records]
            ),
            "complexity_tier": _summarize_categorical([r["complexity_tier"] for r in records]),
            "voice_style": _summarize_categorical([r["voice_style"] for r in records]),
            **{
                k: _summarize_categorical([str(r["world_ir"].get(k) or "unknown") for r in records])
                for k in ("naming_style", "id_style", "response_dialect", "error_dialect", "api_messiness")
            },
            "generator_model": _summarize_categorical([r["generator_model"] for r in records]),
        },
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
    target_page_dist: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    small_sample = unique_worlds < min_worlds_for_flags
    name_cap = NAME_SHARE_CAP_LARGE if unique_worlds >= LARGE_WORLD_THRESHOLD else NAME_SHARE_CAP_DEFAULT
    flags: list[dict[str, Any]] = []

    def add_flag(code: str, metric: str, value: int | float, threshold: int | float, message: str) -> None:
        flags.append(
            {
                "code": code,
                "severity": "warning",
                "metric": metric,
                "value": value,
                "threshold": threshold,
                "message": message,
            }
        )

    stacked = entity_summaries["stacked_parentheticals"]
    if stacked["count"] > 0:
        add_flag(
            "STACKED_PARENTHETICAL_LABELS",
            "entity_concentration.stacked_parentheticals.count",
            stacked["count"],
            0,
            f"Detected {stacked['count']} stacked parenthetical '(...) (...)' label(s) "
            f"(db={stacked['db_cell_count']}, prompts={stacked['prompt_count']}).",
        )

    if not small_sample:
        for bucket, code, label, cap in (
            ("first_names", "FIRST_NAME_CONCENTRATION", "First name", name_cap),
            ("full_names", "FULL_NAME_CONCENTRATION", "Full name", name_cap),
            ("qualifier_tags", "QUALIFIER_CONCENTRATION", "Qualifier", QUALIFIER_SHARE_CAP),
        ):
            bs = entity_summaries[bucket]
            if bs["max_count"] >= 2 and bs["max_share"] > cap:
                add_flag(
                    code,
                    f"entity_concentration.{bucket}.max_share",
                    bs["max_share"],
                    cap,
                    f"{label} {bs['max_item']!r} share {bs['max_share']:.2%} ({bs['max_count']}/{bs['total_count']}) exceeds {cap:.0%}.",
                )
        for bucket, code in (
            ("first_names", "LOW_FIRST_NAME_ENTROPY"),
            ("full_names", "LOW_FULL_NAME_ENTROPY"),
            ("qualifier_tags", "LOW_QUALIFIER_ENTROPY"),
        ):
            bs = entity_summaries[bucket]
            if bs["total_count"] >= min_worlds_for_flags and bs["normalized_entropy"] < ENTITY_ENTROPY_FLOOR:
                add_flag(
                    code,
                    f"entity_concentration.{bucket}.normalized_entropy",
                    bs["normalized_entropy"],
                    ENTITY_ENTROPY_FLOOR,
                    f"{bucket} normalized Shannon entropy {bs['normalized_entropy']:.4f} is below {ENTITY_ENTROPY_FLOOR:.2f}.",
                )
        if prompt_text_dist["count"] >= 2 and prompt_text_dist["distinct_2"] < DISTINCT_2_FLOOR:
            add_flag(
                "LOW_PROMPT_DISTINCT_2",
                "text_distributions.prompts.distinct_2",
                prompt_text_dist["distinct_2"],
                DISTINCT_2_FLOOR,
                f"Prompt distinct-2 ratio {prompt_text_dist['distinct_2']:.4f} is below {DISTINCT_2_FLOOR:.2f}.",
            )
        if prompt_dups["near_duplicate_rate"] > NEAR_DUP_RATE_CAP:
            add_flag(
                "NEAR_DUPLICATE_PROMPTS",
                "text_distributions.prompt_duplicates.near_duplicate_rate",
                prompt_dups["near_duplicate_rate"],
                NEAR_DUP_RATE_CAP,
                f"Non-twin near-duplicate prompt rate {prompt_dups['near_duplicate_rate']:.2%} "
                f"({prompt_dups['near_duplicate_task_count']}/{prompt_dups['distinct_tasks_compared']}) exceeds {NEAR_DUP_RATE_CAP:.0%}.",
            )
        if (
            target_page_dist
            and target_page_dist.get("tasks_located", 0) >= 2
            and float(target_page_dist.get("page_1_share", 0.0)) > TARGET_PAGE_1_SHARE_CAP
        ):
            add_flag(
                "TARGET_PAGE_1_CONCENTRATION",
                "structural_distributions.target_page_distribution.page_1_share",
                target_page_dist["page_1_share"],
                TARGET_PAGE_1_SHARE_CAP,
                f"Target row Page 1 share {target_page_dist['page_1_share']:.2%} "
                f"({target_page_dist['counts'].get('page_1', 0)}/{target_page_dist['tasks_located']}) exceeds {TARGET_PAGE_1_SHARE_CAP:.0%}.",
            )

    total_bi = sum(prompt_bigram_counts.values())
    suggested_avoid = {
        "first_names": raw_counters["first_names"].items_above_share(name_cap, min_count=2),
        "last_names": raw_counters["last_names"].items_above_share(name_cap, min_count=2),
        "full_names": raw_counters["full_names"].items_above_share(name_cap, min_count=2),
        "qualifier_tags": raw_counters["qualifier_tags"].items_above_share(QUALIFIER_SHARE_CAP, min_count=2),
        "content_bigrams": (
            [
                bg
                for bg, cnt in sorted(prompt_bigram_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                if cnt >= 3 and (cnt / total_bi) > BIGRAM_AVOID_SHARE_CAP
            ][:25]
            if total_bi
            else []
        ),
    }
    health = {
        "small_sample": small_sample,
        "min_worlds_for_flags": min_worlds_for_flags,
        "unique_worlds": unique_worlds,
        "name_share_threshold": name_cap,
        "qualifier_share_threshold": QUALIFIER_SHARE_CAP,
        "distinct_2_floor": DISTINCT_2_FLOOR,
        "near_duplicate_rate_threshold": NEAR_DUP_RATE_CAP,
        "entropy_floor": ENTITY_ENTROPY_FLOOR,
        "healthy": not flags,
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
        k: v.summarize(top_k=10) if isinstance(v, _CanonicalCounter) else v for k, v in raw_counters.items()
    }
    prompt_texts = [r["prompt"] for r in norm_records]
    prompt_dist, prompt_bi = _analyze_text_corpus(prompt_texts, include_openers=True)
    db_label_dist, _ = _analyze_text_corpus(db_label_texts, include_openers=False)
    prompt_dups = _compute_prompt_duplicates(norm_records)
    robotic_glue_phrases = (
        "Use path '",
        "Reference:",
        "Apply the coordinator's active filtering criteria",
        "Process the requested number of recent",
    )
    robotic_glue_hits = sum(1 for p in prompt_texts if any(g in p for g in robotic_glue_phrases))
    structural = _collect_structural_distributions(norm_records)
    health, suggested_avoid = _evaluate_health_and_avoid_list(
        unique_worlds=unique_worlds,
        min_worlds_for_flags=min_worlds_for_flags,
        raw_counters=raw_counters,
        entity_summaries=entity_concentration,
        prompt_text_dist=prompt_dist,
        prompt_bigram_counts=prompt_bi,
        prompt_dups=prompt_dups,
        target_page_dist=structural["target_page_distribution"],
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
            "robotic_glue_hits": robotic_glue_hits,
        },
        "structural_distributions": structural,
        "health": health,
        "suggested_avoid_tokens": suggested_avoid,
    }


def _fmt_top_list(items: Sequence[Mapping[str, Any]], key_name: str = "value", limit: int = 5) -> str:
    return ", ".join(f"`{it[key_name]}` ({it['count']}, {it['share']:.1%})" for it in items[:limit]) or "none"


def _fmt_corpus_row(label: str, d: Mapping[str, Any]) -> str:
    cc, cl, wl = d["char_classes"], d["char_length"], d["word_length"]
    return (
        f"| {label} | {d['count']} | {cl['min']}/{cl['median']}/{cl['max']} | "
        f"{wl['min']}/{wl['median']}/{wl['max']} | {cc['ascii_only_pct']:.1f}% | {cc['digit_pct']:.1f}% | "
        f"{cc['punctuation_pct']:.1f}% | {cc['avg_parenthetical_count']:.2f} | "
        f"{d['distinct_1']:.4f} | {d['distinct_2']:.4f} | {d['distinct_3']:.4f} |"
    )


def format_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a concise Markdown summary from an ``evaluate_dataset_diversity`` report dict."""
    summary, health = report["summary"], report["health"]
    ec, td, sd, avoid = (
        report["entity_concentration"],
        report["text_distributions"],
        report["structural_distributions"],
        report["suggested_avoid_tokens"],
    )
    status = "HEALTHY" if health["healthy"] else f"WARNINGS ({len(health['flags'])})"
    if health["small_sample"]:
        status += f" [small_sample: {summary['unique_worlds']} < {health['min_worlds_for_flags']} worlds]"

    sp, p_dist, dups = ec["stacked_parentheticals"], td["prompts"], td["prompt_duplicates"]
    dom, app_r, tbl_r, rows_d = sd["domains"], sd["app_name_reuse"], sd["table_name_reuse"], sd["table_row_counts"]
    tpg = sd.get("target_page_distribution") or {}
    pdist = sd.get("persona_distributions") or {}
    app_d = sd.get("per_app_dialect_spread") or {}
    lines = [
        "# Dataset Diversity & Distribution Evaluation",
        "",
        f"- **Tasks**: `{summary['total_tasks']}` | **Unique Worlds**: `{summary['unique_worlds']}` | **Scenarios**: `{summary['unique_scenarios']}`",
        f"- **Health Status**: **{status}**",
        f"- **Stacked Parentheticals `(...) (...)`**: `{sp['count']}` (DB: `{sp['db_cell_count']}`, Prompts: `{sp['prompt_count']}`)",
        "",
        *(
            ["## Health Warnings", "", *(f"- **`{f['code']}`**: {f['message']}" for f in health["flags"]), ""]
            if health["flags"]
            else []
        ),
        "## 1. Entity & Name Concentration (Deduplicated per Unique World)",
        "",
        "| Bucket | Unique | Total | Unique Ratio | Norm Entropy | Max Share | Top Items |",
        "|---|---:|---:|---:|---:|---:|---|",
        *(
            f"| {label} | {ec[k]['unique_count']} | {ec[k]['total_count']} | {ec[k]['unique_ratio']:.4f} | "
            f"{ec[k]['normalized_entropy']:.4f} | {ec[k]['max_share']:.2%} | {_fmt_top_list(ec[k]['top_10'])} |"
            for label, k in (
                ("First Names", "first_names"),
                ("Last Names", "last_names"),
                ("Full Names", "full_names"),
                ("Org / Email Domains", "org_email_domains"),
                ("Record Titles", "record_titles"),
                ("Qualifiers (`(...)` / U1 / U2)", "qualifier_tags"),
                ("F4 Missing Capabilities", "f4_missing_capabilities"),
            )
        ),
        "",
        "## 2. Word, N-gram & Character Distributions",
        "",
        "| Corpus | Count | Chars (min/med/max) | Words (min/med/max) | ASCII % | Digit % | Punct % | Avg `(...)` | dist-1 | dist-2 | dist-3 |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        _fmt_corpus_row("Prompts", p_dist),
        _fmt_corpus_row("DB Labels", td["db_record_labels"]),
        "",
        f"- **Prompt Duplicates (non-twin)**: exact=`{dups['exact_duplicate_rate']:.2%}` (`{dups['exact_duplicate_pairs']}` pairs), "
        f"near (`Jaccard >= 0.8`)=`{dups['near_duplicate_rate']:.2%}` (`{dups['near_duplicate_pairs']}` pairs), "
        f"twin pairs excluded=`{dups['twin_pairs_excluded']}`",
        f"- **Top Prompt Content Unigrams**: {_fmt_top_list(p_dist['top_25_content_unigrams'], 'token', 8)}",
        f"- **Top Prompt Content Bigrams**: {_fmt_top_list(p_dist['top_20_content_bigrams'], 'bigram', 8)}",
        f"- **Top Prompt Opener 3-grams**: {_fmt_top_list(p_dist.get('top_10_opener_3grams', ()), 'ngram', 5)}",
        f"- **Top Prompt Opener 4-grams**: {_fmt_top_list(p_dist.get('top_10_opener_4grams', ()), 'ngram', 5)}",
        "",
        "## 3. Theme, Domain & Structural Distributions",
        "",
        f"- **Domains**: `{dom['unique_domains']}` unique across `{dom['unique_worlds']}` worlds (`entropy={dom['normalized_entropy']:.4f}`)",
        f"- **Native App Reuse**: `{app_r['unique_count']}/{app_r['total_count']}` unique (`reuse_rate={app_r['reuse_rate']:.2%}`)",
        f"- **Native Table Reuse**: `{tbl_r['unique_count']}/{tbl_r['total_count']}` unique (`reuse_rate={tbl_r['reuse_rate']:.2%}`)",
        f"- **Table Row Counts**: `{rows_d['table_count']}` tables, min=`{rows_d['min']}`, median=`{rows_d['median']}`, max=`{rows_d['max']}`, in `10-25` band=`{rows_d['share_in_target_band_10_25']:.1%}`",
        f"- **Target Page Distribution**: located=`{tpg.get('tasks_located', 0)}/{tpg.get('tasks_total', 0)}`, "
        f"page_1=`{tpg.get('shares', {}).get('page_1', 0.0):.1%}`, "
        f"page_2=`{tpg.get('shares', {}).get('page_2', 0.0):.1%}`, "
        f"page_3+=`{tpg.get('shares', {}).get('page_3_plus', 0.0):.1%}` (mean page `{tpg.get('mean_page', 0.0)}`)",
        f"- **World Regions / Settings**: regions=`{pdist.get('region', {}).get('unique_count', 0)}` unique, "
        f"settings={pdist.get('setting_kind', {}).get('counts', {})}",
        f"- **Per-App Dialect Spread**: mixed-dialect worlds=`{app_d.get('worlds_with_mixed_app_dialects', 0)}` "
        f"(`{app_d.get('mixed_app_dialect_world_share', 0.0):.1%}`)",
        f"- **Prompt Realism Telemetry**: constraint_intents_share=`{sd.get('constraint_intents_share', 0.0):.1%}`, "
        f"robotic_glue_hits=`{td.get('robotic_glue_hits', 0)}`, "
        f"clean_parity_controls={sd.get('clean_parity_controls', {})}",
        "",
        "### Task-Level Dimensions",
        "",
        "| Dimension | Unique | Norm Entropy | Counts |",
        "|---|---:|---:|---|",
        *(
            f"| `{dk}` | {dv['unique_count']} | {dv['normalized_entropy']:.4f} | "
            f"{', '.join(f'`{k}`: {v}' for k, v in list(dv['counts'].items())[:8]) or 'none'} |"
            for dk, dv in sd["task_distributions"].items()
        ),
        "",
        "## 4. Suggested Avoid-List Tokens",
        "",
        f"- **First Names**: {avoid['first_names'] or 'none'}",
        f"- **Full Names**: {avoid['full_names'] or 'none'}",
        f"- **Qualifiers**: {avoid['qualifier_tags'] or 'none'}",
        f"- **Content Bigrams**: {avoid['content_bigrams'] or 'none'}",
        "",
    ]
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for offline dataset diversity evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate entity concentration, lexical n-grams, and structural diversity offline ($0)."
    )
    parser.add_argument("--input", type=Path, required=True, help="Exported Arrow JSONL or task_*.json directory.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON report.")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional path to write Markdown report.")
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
    report = evaluate_dataset_diversity(
        load_dataset_records(args.input), min_worlds_for_flags=args.min_worlds_for_flags
    )
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload, encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(format_markdown_report(report), encoding="utf-8")
    sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
