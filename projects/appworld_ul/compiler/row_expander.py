"""Deterministic $0 schema-aware background row expander for compiled WorldIR tables."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from projects.appworld_ul.compiler.consistency import validate_world_ir
from projects.appworld_ul.compiler.fake_data import (
    append_qualifier_tag,
    extract_world_domain_terms,
    fake_email,
    fake_modifier,
    fake_person_name,
    fake_record_title,
    is_safe_synthetic_text,
    strip_trailing_parenthetical,
)
from projects.appworld_ul.compiler.schema import (
    BatchFromCollectionSpec,
    ColumnIR,
    StateMachineIR,
    TableIR,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import (
    contains_purpose_leak,
    generate_native_sibling_pk,
    humanize_identifier,
    is_person_label_col,
    parse_foreign_key_ref,
)

BG_PROSE_MARKER = "<FILL_BG_PROSE>"

_HISTORICAL_DATETIME_LOWER = frozenset(
    "created_at createdat created_time createdtime updated_at updatedat updated_time updatedtime "
    "sent_at sentat posted_at postedat added_at addedat logged_at loggedat attached_at attachedat".split()
)
_NON_NEGATIVE_LOWER = frozenset(
    "stock qty quantity price unit_price total amount fee budget limit remaining balance "
    "copay points hours duration minutes days capacity seats credits".split()
)
_GROUPING_COLUMN_LOWER = frozenset(
    "category department dept region zone tier priority type kind channel location branch campus "
    "wing folder tag queue bay section bucket currency unit method role level group grade timeframe "
    "shift severity team".split()
)
_CODE_LOC_TAGS: tuple[str, ...] = (
    "NORTH",
    "SOUTH",
    "EAST",
    "WEST",
    "CORE",
    "BAY",
    "DOCK",
    "WING",
    "HUB",
    "DECK",
    "ANNEX",
    "VAULT",
    "LOFT",
    "HALL",
    "YARD",
    "GATE",
)
_CODE_PREFIX_NUM_RE = re.compile(r"^([A-Za-z][A-Za-z0-9]*)([-_])(\d+)$")
_CODE_PREFIX_LETNUM_RE = re.compile(r"^([A-Za-z][A-Za-z0-9]*)([-_])([A-Za-z]{1,2})(\d+)$")
_CODE_PREFIX_LET_RE = re.compile(r"^([A-Za-z][A-Za-z0-9]*)([-_])([A-Za-z]{1,2})$")
_CODE_ALNUM_SEP_WORD_RE = re.compile(r"^([A-Za-z]+)(\d+)([-_])([A-Za-z][A-Za-z0-9]*)$")
_CODE_GENERIC_SEP_RE = re.compile(r"^([A-Za-z0-9]{1,10})([-_])([A-Za-z0-9]{1,10})$")
_CODE_COMPACT_NUM_RE = re.compile(r"^([A-Za-z]{1,5})(\d+)$")


@dataclass
class _WorldConstraints:
    sm_by_table: dict[tuple[str, str], StateMachineIR]
    membership_by_table: dict[tuple[str, str], tuple[str, str]]
    blob_by_table: dict[tuple[str, str], tuple[str, str]]
    batch_col_by_table: dict[tuple[str, str], list[BatchFromCollectionSpec]]
    unique_cols: dict[tuple[str, str], set[str]]
    lte_pairs: dict[tuple[str, str], list[tuple[str, str]]]


@dataclass
class _TableExpandState:
    app_name: str
    tbl: TableIR
    tbl_seed: int
    rng: random.Random
    col_map: dict[str, ColumnIR]
    existing_pks: set[Any]
    unique_set: set[str]
    unique_seen: dict[str, set[Any]]
    str_existing: dict[str, set[str]]
    code_seed_vals: dict[str, tuple[str, ...]]
    grouping_pools: dict[str, list[str]]
    fk_parent_pools: dict[str, list[dict[str, Any]]]
    membership_queue: list[tuple[Any, Any]]
    numeric_stats: dict[str, tuple[str, float, float, bool]]
    sm: StateMachineIR | None
    mem_pair: tuple[str, str] | None
    blob_pair: tuple[str, str] | None
    is_batch_col_tbl: bool
    lte_pairs: list[tuple[str, str]]
    email_domain: str
    lexicon_titles: tuple[str, ...]
    lexicon_modifiers: tuple[str, ...]
    domain_terms: tuple[str, ...]


def _topological_table_order(world_ir: WorldIR) -> list[tuple[str, str]]:
    """Order ``(app_name, table_name)`` deterministically so FK parents expand before children."""
    nodes = [(app.name, tbl.name) for app in world_ir.apps for tbl in app.tables]
    node_set = set(nodes)
    deps: dict[tuple[str, str], set[tuple[str, str]]] = {n: set() for n in nodes}
    children: dict[tuple[str, str], list[tuple[str, str]]] = {n: [] for n in nodes}

    for app in world_ir.apps:
        for tbl in app.tables:
            cur = (app.name, tbl.name)
            for col in tbl.columns:
                if col.foreign_key:
                    p_app, p_tbl, _ = parse_foreign_key_ref(col.foreign_key, app.name)
                    parent = (p_app, p_tbl)
                    if parent in node_set and parent != cur:
                        deps[cur].add(parent)
                        children[parent].append(cur)

    ordered: list[tuple[str, str]] = []
    ready = sorted(n for n, d in deps.items() if not d)
    seen: set[tuple[str, str]] = set()
    while ready:
        cur = ready.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        ordered.append(cur)
        for ch in sorted(children[cur]):
            deps[ch].discard(cur)
            if not deps[ch] and ch not in seen:
                ready.append(ch)
                ready.sort()

    ordered.extend(n for n in sorted(nodes) if n not in seen)
    return ordered


def _collect_table_constraints(world_ir: WorldIR) -> _WorldConstraints:
    sm_by_table: dict[tuple[str, str], StateMachineIR] = {}
    membership_by_table: dict[tuple[str, str], tuple[str, str]] = {}
    blob_by_table: dict[tuple[str, str], tuple[str, str]] = {}
    batch_col_by_table: dict[tuple[str, str], list[BatchFromCollectionSpec]] = {}
    unique_cols: dict[tuple[str, str], set[str]] = {}
    lte_pairs: dict[tuple[str, str], list[tuple[str, str]]] = {}

    def _record_rule(key: tuple[str, str], rule: Any) -> None:
        if rule.kind == "unique_key" and rule.field:
            unique_cols.setdefault(key, set()).add(rule.field)
        elif rule.kind == "lte_field" and rule.field and rule.compare_field:
            lte_pairs.setdefault(key, []).append((rule.field, rule.compare_field))

    for app in world_ir.apps:
        for sm in app.state_machines:
            sm_key = (app.name, sm.table)
            sm_by_table[sm_key] = sm
            for tr in sm.transitions:
                for g in tr.guards:
                    _record_rule(sm_key, g)
        for ep in app.endpoints:
            if ep.kind == "collection_membership" and ep.membership_spec is not None:
                ms = ep.membership_spec
                membership_by_table[(app.name, ms.table)] = (ms.container_fk, ms.member_fk)
            if ep.kind == "blob_store" and ep.blob_spec is not None:
                bs = ep.blob_spec
                blob_by_table[(app.name, bs.table)] = (bs.path_column, bs.content_column)
                unique_cols.setdefault((app.name, bs.table), set()).add(bs.path_column)
            if ep.kind == "batch_from_collection" and ep.batch_spec is not None:
                batch_col_by_table.setdefault((app.name, ep.batch_spec.collection_table), []).append(ep.batch_spec)
            if ep.table:
                for v in ep.validators:
                    _record_rule((app.name, ep.table), v)

    return _WorldConstraints(
        sm_by_table, membership_by_table, blob_by_table, batch_col_by_table, unique_cols, lte_pairs
    )


def _pick_sm_status(sm: StateMachineIR, row_idx: int, rng: random.Random) -> str:
    intermediate = [s for s in sm.states if s not in sm.initial_states and s not in sm.terminal_states]
    roll = rng.random()
    if roll < 0.58 or (not intermediate and roll < 0.70):
        return sm.initial_states[row_idx % len(sm.initial_states)]
    if intermediate and roll < 0.78:
        return intermediate[row_idx % len(intermediate)]
    return sm.terminal_states[row_idx % len(sm.terminal_states)]


_PROSE_TEXT_COL_WORDS = frozenset("body content note notes message comment comments description memo details".split())
_OPTIONAL_NULLABLE_PROTECTED_WORDS = frozenset(
    "title subject name label status code path email url uri id key".split()
)


def _is_bg_prose_col(col: ColumnIR, tbl: TableIR, state: _TableExpandState) -> bool:
    if col.col_type != "str" or col.name in (tbl.primary_key, tbl.owner_column) or col.foreign_key:
        return False
    if col.name in state.unique_set or col.name in tbl.prose_embedded_fields:
        return False
    if state.blob_pair is not None and col.name == state.blob_pair[1]:
        return True
    if col.name in tbl.prose_columns or col.name == tbl.prose_target_column:
        return True
    if col.name in state.grouping_pools or is_person_label_col(col.name, tbl.name) or _is_code_col(col.name):
        return False
    tokens = set(humanize_identifier(col.name).split())
    return bool(tokens & _PROSE_TEXT_COL_WORDS)


def _can_null_optional_text(col: ColumnIR, tbl: TableIR, state: _TableExpandState) -> bool:
    if not col.nullable or col.col_type != "str":
        return False
    if col.name in (tbl.primary_key, tbl.owner_column) or col.foreign_key or col.name in state.unique_set:
        return False
    if col.name in tbl.prose_embedded_fields or col.name in tbl.prose_columns or col.name == tbl.prose_target_column:
        return False
    if state.sm is not None and col.name == state.sm.status_column:
        return False
    if state.blob_pair is not None and col.name in state.blob_pair:
        return False
    if col.name in state.grouping_pools or _is_code_col(col.name):
        return False
    tokens = set(humanize_identifier(col.name).split())
    return not bool(tokens & _OPTIONAL_NULLABLE_PROTECTED_WORDS)


def _next_unique_path(base_path: str, existing_paths: set[str], idx: int) -> str:
    cleaned = (base_path or "/docs/entry.txt").strip()
    if not cleaned.startswith("/"):
        cleaned = f"/{cleaned.lstrip('/')}"
    tail = cleaned.rsplit("/", 1)[-1]
    stem, suffix = (cleaned.rsplit(".", 1)[0], f".{cleaned.rsplit('.', 1)[1]}") if "." in tail else (cleaned, "")
    stem = re.sub(r"-\d+$", "", stem)
    cand_num = idx + 1
    while (cand := f"{stem}-{cand_num}{suffix}") in existing_paths:
        cand_num += 1
    return cand


def _is_code_col(col_name: str) -> bool:
    """Return True for identifier/code columns such as ``bike_code``, ``zoneCode``, or ``code``."""
    name = col_name.strip()
    low = name.lower()
    return low == "code" or low.endswith("_code") or (len(name) > 4 and name.endswith("Code"))


def _synthesize_code_value(
    seed_vals: tuple[str, ...],
    existing_vals: set[str],
    *,
    col_name: str,
    row_idx: int,
    rng: random.Random,
) -> str:
    """Synthesize a unique short alphanumeric code matching the seed column's shape."""
    clean_seeds = [s.strip() for s in seed_vals if s and s.strip() and " " not in s.strip() and "(" not in s]
    sample = clean_seeds[row_idx % len(clean_seeds)] if clean_seeds else ""

    if m := _CODE_PREFIX_NUM_RE.match(sample):
        prefix, sep, digits = m.groups()
        width = len(digits)
        nums = [
            int(sm.group(3)) for s in clean_seeds if (sm := _CODE_PREFIX_NUM_RE.match(s)) and sm.group(1) == prefix
        ]
        n = (max(nums) if nums else int(digits)) + 1
        while (cand := f"{prefix}{sep}{n:0{width}d}").lower() in existing_vals:
            n += 1
        return cand

    if m := _CODE_PREFIX_LETNUM_RE.match(sample):
        prefix, sep, let_part, digits = m.groups()
        width = len(digits)
        is_upper = let_part.isupper()
        for offset in range(1, 260):
            letter = chr(ord("A") + ((ord(let_part[0].upper()) - ord("A") + offset + row_idx) % 26))
            if not is_upper:
                letter = letter.lower()
            num = ((int(digits) + offset) % (10**width - 1)) + 1 if width <= 2 else int(digits) + offset
            cand = f"{prefix}{sep}{letter}{num:0{width}d}"
            if cand.lower() not in existing_vals:
                return cand

    if m := _CODE_PREFIX_LET_RE.match(sample):
        prefix, sep, let_part = m.groups()
        is_upper = let_part.isupper()
        for offset in range(1, 27):
            letter = chr(ord("A") + ((ord(let_part[0].upper()) - ord("A") + offset + row_idx) % 26))
            if not is_upper:
                letter = letter.lower()
            cand = f"{prefix}{sep}{letter}"
            if cand.lower() not in existing_vals:
                return cand
        for num in range(1, 100):
            letter = chr(ord("A") + ((row_idx + num) % 26))
            cand = f"{prefix}{sep}{letter if is_upper else letter.lower()}{num}"
            if cand.lower() not in existing_vals:
                return cand

    if m := _CODE_ALNUM_SEP_WORD_RE.match(sample):
        let_part, digits, sep, word_part = m.groups()
        is_upper = word_part.isupper()
        base_num = int(digits)
        tags = (word_part.upper(), *_CODE_LOC_TAGS)
        for offset in range(1, 128):
            num = base_num + ((offset - 1) // len(tags)) + (1 if offset <= len(tags) else 0)
            tag = tags[(row_idx + offset) % len(tags)]
            cand = f"{let_part}{num}{sep}{tag if is_upper else tag.capitalize()}"
            if cand.lower() not in existing_vals:
                return cand

    if m := _CODE_GENERIC_SEP_RE.match(sample):
        head, sep, tail = m.groups()
        is_upper = sample.upper() == sample
        for offset in range(1, 200):
            suf = f"{chr(ord('A') + ((row_idx + offset) % 26))}{(offset % 9) + 1}"
            cand = f"{head}{sep}{suf if is_upper else suf.lower()}"
            if cand.lower() not in existing_vals:
                return cand

    if m := _CODE_COMPACT_NUM_RE.match(sample):
        prefix, digits = m.groups()
        width = len(digits)
        n = int(digits) + row_idx + 1
        while (cand := f"{prefix}{n:0{width}d}").lower() in existing_vals:
            n += 1
        return cand

    stem = re.sub(r"(_code|Code)$", "", col_name.strip())
    alpha = re.sub(r"[^A-Za-z]", "", stem).upper()
    prefix = alpha[:2] if len(alpha) >= 2 else "CD"
    n = 100 + ((row_idx * 17 + rng.randint(1, 89)) % 899)
    while (cand := f"{prefix}-{n:03d}").lower() in existing_vals:
        n += 1
    return cand


def _is_grouping_str_col(col: ColumnIR, tbl: TableIR, seeded_strs: list[str], unique_set: set[str]) -> bool:
    if col.name in unique_set or col.name in (tbl.primary_key, tbl.owner_column):
        return False
    low = col.name.lower()
    if low in _GROUPING_COLUMN_LOWER:
        return True
    if any(t in low for t in ("title", "subject", "summary", "body", "note", "desc", "email", "phone", "url", "path")):
        return False
    return len(seeded_strs) >= 3 and len(set(seeded_strs)) < len(seeded_strs)


def _generate_distinct_label(
    base_val: str,
    existing_vals: set[str],
    *,
    seed: int,
    row_idx: int,
    rng: random.Random,
    lexicon_titles: tuple[str, ...],
    lexicon_modifiers: tuple[str, ...],
    domain_terms: tuple[str, ...],
) -> str:
    if lexicon_titles and (row_idx % 3 == 0):
        start = abs(seed + row_idx) % len(lexicon_titles)
        for off in range(len(lexicon_titles)):
            cand = strip_trailing_parenthetical(lexicon_titles[(start + off) % len(lexicon_titles)])
            if cand and cand.lower() not in existing_vals and is_safe_synthetic_text(cand):
                return cand

    stem = re.sub(r"\s+—\s+.*$", "", strip_trailing_parenthetical(str(base_val or ""))).strip()
    if not stem or contains_purpose_leak(stem) is not None:
        stem = fake_record_title(seed + row_idx * 13, domain_terms=domain_terms, existing=existing_vals)
        if stem.lower() not in existing_vals:
            return stem

    if lexicon_modifiers:
        mods = list(lexicon_modifiers)
        rng.shuffle(mods)
        for mod in mods:
            cand = append_qualifier_tag(stem, mod)
            if cand.lower() not in existing_vals and is_safe_synthetic_text(cand):
                return cand

    for attempt in range(8):
        cand = append_qualifier_tag(stem, fake_modifier(seed + row_idx * 29 + attempt * 7))
        if cand.lower() not in existing_vals and is_safe_synthetic_text(cand):
            return cand

    n = row_idx + 10
    while f"{stem} #{n}".lower() in existing_vals:
        n += 1
    return f"{stem} #{n}"


def _build_datetimes_for_row(
    tbl: TableIR, *, world_now_dt: datetime, row_idx: int, rng: random.Random
) -> dict[str, str]:
    dt_cols = [c for c in tbl.columns if c.col_type == "datetime"]
    if not dt_cols:
        return {}
    tz = world_now_dt.tzinfo
    created_dt = world_now_dt - timedelta(days=rng.randint(7, 45), hours=rng.randint(1, 20))
    updated_dt = max(
        created_dt, min(world_now_dt - timedelta(minutes=15), created_dt + timedelta(days=rng.randint(1, 6)))
    )
    is_future = (row_idx % 9) < 5
    raw_sched = (
        world_now_dt + timedelta(days=rng.randint(1, 35), hours=rng.randint(1, 18))
        if is_future
        else min(world_now_dt - timedelta(minutes=5), updated_dt + timedelta(hours=rng.randint(2, 72)))
    )
    sched_dt = max(updated_dt, raw_sched)

    out: dict[str, str] = {}
    for col in dt_cols:
        low = col.name.lower()
        if low in ("created_at", "createdat", "created_time", "createdtime"):
            dt_val = created_dt
        elif low in ("updated_at", "updatedat", "updated_time", "updatedtime"):
            dt_val = updated_dt
        elif low in _HISTORICAL_DATETIME_LOWER:
            dt_val = max(
                created_dt, min(world_now_dt - timedelta(minutes=5), created_dt + timedelta(days=rng.randint(0, 5)))
            )
        elif low in ("delivered_at", "deliveredat", "completed_at", "completedat", "end_at", "endat"):
            dt_val = sched_dt + timedelta(hours=rng.randint(1, 24))
            if not is_future and dt_val > world_now_dt:
                dt_val = sched_dt
        else:
            dt_val = sched_dt
        if tz is not None and dt_val.tzinfo is None:
            dt_val = dt_val.replace(tzinfo=tz)
        out[col.name] = dt_val.isoformat()
    return out


def _build_fk_parent_pools(
    app_name: str,
    tbl: TableIR,
    table_lookup: dict[tuple[str, str], TableIR],
    owner_email: str,
) -> dict[str, list[dict[str, Any]]]:
    pools: dict[str, list[dict[str, Any]]] = {}
    for col in tbl.columns:
        if not col.foreign_key:
            continue
        p_app, p_tbl, _ = parse_foreign_key_ref(col.foreign_key, app_name)
        parent_tbl = table_lookup.get((p_app, p_tbl))
        if parent_tbl is None:
            continue
        parent_rows = parent_tbl.seed_rows
        if tbl.owner_column and parent_tbl.owner_column:
            owner_matched = [pr for pr in parent_rows if pr.get(parent_tbl.owner_column) == owner_email]
            if owner_matched:
                parent_rows = owner_matched
        pools[col.name] = parent_rows
    return pools


def _build_membership_queue(
    app_name: str,
    tbl: TableIR,
    orig_rows: list[dict[str, Any]],
    mem_pair: tuple[str, str] | None,
    col_map: dict[str, ColumnIR],
    fk_parent_pools: dict[str, list[dict[str, Any]]],
    rng: random.Random,
) -> list[tuple[Any, Any]]:
    if mem_pair is None:
        return []
    c_fk, m_fk = mem_pair
    c_col, m_col = col_map.get(c_fk), col_map.get(m_fk)
    c_target = parse_foreign_key_ref(c_col.foreign_key, app_name)[2] if c_col and c_col.foreign_key else c_fk
    m_target = parse_foreign_key_ref(m_col.foreign_key, app_name)[2] if m_col and m_col.foreign_key else m_fk
    c_vals = [v for r in fk_parent_pools.get(c_fk, orig_rows) if (v := r.get(c_target, r.get(c_fk))) is not None]
    m_vals = [v for r in fk_parent_pools.get(m_fk, orig_rows) if (v := r.get(m_target, r.get(m_fk))) is not None]
    used_pairs = {(r.get(c_fk), r.get(m_fk)) for r in tbl.seed_rows}
    core_c, core_m = set(c_vals[:4]), set(m_vals[:4])
    expanded_pairs: list[tuple[Any, Any]] = []
    core_pairs: list[tuple[Any, Any]] = []
    for cv in dict.fromkeys(c_vals):
        for mv in dict.fromkeys(m_vals):
            if (cv, mv) not in used_pairs:
                (core_pairs if cv in core_c and mv in core_m else expanded_pairs).append((cv, mv))
    rng.shuffle(expanded_pairs)
    rng.shuffle(core_pairs)
    all_avail = expanded_pairs + core_pairs
    # Always reserve >= 2 pairs so W6 collection_membership(add) has unused combinations
    return all_avail[: max(0, len(all_avail) - 2)]


def _compute_numeric_stats(tbl: TableIR, orig_rows: list[dict[str, Any]]) -> dict[str, tuple[str, float, float, bool]]:
    stats: dict[str, tuple[str, float, float, bool]] = {}
    for col in tbl.columns:
        if col.col_type not in ("int", "float"):
            continue
        vals = [
            float(r[col.name])
            for r in orig_rows
            if r.get(col.name) is not None and not isinstance(r.get(col.name), bool)
        ]
        if vals:
            stats[col.name] = (col.col_type, min(vals), max(vals), all(v > 0 for v in vals))
    return stats


def _populate_fks(state: _TableExpandState, row: dict[str, Any], row_idx: int) -> None:
    if state.mem_pair is not None and state.membership_queue:
        row[state.mem_pair[0]], row[state.mem_pair[1]] = state.membership_queue.pop(0)
        return
    for col in state.tbl.columns:
        if col.foreign_key and (parent_rows := state.fk_parent_pools.get(col.name)):
            _, _, p_col = parse_foreign_key_ref(col.foreign_key, state.app_name)
            cluster_n = min(len(parent_rows), max(2, min(5, len(parent_rows))))
            chosen = parent_rows[(row_idx + state.rng.randint(0, cluster_n - 1)) % len(parent_rows)]
            if chosen.get(p_col) is not None:
                row[col.name] = chosen[p_col]


def _populate_numeric_and_bool(state: _TableExpandState, row: dict[str, Any], row_idx: int) -> None:
    pk_col = state.tbl.primary_key
    for col in state.tbl.columns:
        if col.name == pk_col or col.foreign_key or col.name in state.unique_set:
            continue
        if col.col_type == "bool":
            row[col.name] = False if col.name == "is_deleted" else bool((row_idx + state.rng.randint(0, 1)) % 2 == 0)
            continue
        if col.name not in state.numeric_stats or (row.get(col.name) is None and col.nullable):
            continue
        ctype, lo, hi, all_pos = state.numeric_stats[col.name]
        if state.is_batch_col_tbl and col.name.lower() in ("qty", "quantity", "amount", "units"):
            val_f = float(max(1.0, min(2.0, lo)))
        else:
            val_f = state.rng.uniform(max(0.0, lo * 0.65), max(lo + (2.0 if ctype == "int" else 1.5), hi * 1.65))
        if all_pos and val_f <= 0:
            val_f = 1.0
        if col.name.lower() in _NON_NEGATIVE_LOWER and val_f < 0:
            val_f = 0.0
        row[col.name] = int(max(1 if all_pos else 0, round(val_f))) if ctype == "int" else round(val_f, 2)

    if "remaining" in state.col_map and "limit" in state.col_map:
        lim_v, rem_v = row.get("limit"), row.get("remaining")
        if lim_v is not None and rem_v is not None and float(rem_v) > float(lim_v):
            clipped = max(0.0, float(lim_v) * state.rng.uniform(0.2, 0.9))
            row["remaining"] = (
                int(round(clipped)) if state.col_map["remaining"].col_type == "int" else round(clipped, 2)
            )
    for f_col, cmp_col in state.lte_pairs:
        f_v, c_v = row.get(f_col), row.get(cmp_col)
        if isinstance(f_v, (int, float)) and isinstance(c_v, (int, float)) and float(f_v) > float(c_v):
            row[f_col] = int(round(float(c_v))) if state.col_map[f_col].col_type == "int" else round(float(c_v), 2)


def _populate_string_columns(state: _TableExpandState, row: dict[str, Any], row_idx: int, new_pk: Any) -> None:
    tbl = state.tbl
    prose_cols = set(tbl.prose_columns) | ({tbl.prose_target_column} if tbl.prose_target_column else set())
    person_seed = state.tbl_seed + row_idx * 31
    chosen_person = fake_person_name(person_seed)

    for col in tbl.columns:
        if (
            col.col_type != "str"
            or col.name in (tbl.primary_key, tbl.owner_column)
            or col.foreign_key
            or col.name in prose_cols
            or (row.get(col.name) is None and col.nullable)
        ):
            continue
        cur_val = str(row.get(col.name) or "")

        if state.blob_pair is not None and col.name == state.blob_pair[0]:
            existing_paths = state.str_existing.setdefault(col.name, set())
            new_path = _next_unique_path(cur_val, existing_paths, row_idx)
            existing_paths.add(new_path)
            row[col.name] = new_path
        elif _is_bg_prose_col(col, tbl, state):
            row[col.name] = BG_PROSE_MARKER
        elif _can_null_optional_text(col, tbl, state) and state.rng.random() < 0.18:
            row[col.name] = None
        elif col.name in state.grouping_pools:
            pool_vals = state.grouping_pools[col.name]
            row[col.name] = pool_vals[(row_idx // 3) % len(pool_vals)]
        elif is_person_label_col(col.name, tbl.name):
            existing_vals = state.str_existing.setdefault(col.name, set())
            chosen_person = fake_person_name(person_seed, existing=existing_vals)
            existing_vals.add(chosen_person.lower())
            row[col.name] = chosen_person
        elif "email" in col.name.lower() or "@" in cur_val:
            email_cand = fake_email(chosen_person, state.email_domain, suffix=str(row_idx))
            state.str_existing.setdefault(col.name, set()).add(email_cand.lower())
            row[col.name] = email_cand
        elif _is_code_col(col.name):
            existing_vals = state.str_existing.setdefault(col.name, set())
            seed_vals = state.code_seed_vals.get(col.name) or ((cur_val,) if cur_val else ())
            new_code = _synthesize_code_value(
                seed_vals,
                existing_vals,
                col_name=col.name,
                row_idx=row_idx,
                rng=state.rng,
            )
            existing_vals.add(new_code.lower())
            if col.name in state.unique_set:
                state.unique_seen.setdefault(col.name, set()).add(new_code)
            row[col.name] = new_code
        elif col.name in state.unique_set:
            u_seen = state.unique_seen.setdefault(col.name, set())
            base_u = re.sub(r"-\d+$", "", cur_val or col.name).strip()
            bump = 1
            while (u_cand := f"{base_u}-{row_idx + bump}") in u_seen:
                bump += 1
            u_seen.add(u_cand)
            row[col.name] = u_cand
        else:
            existing_vals = state.str_existing.setdefault(col.name, set())
            new_label = _generate_distinct_label(
                cur_val,
                existing_vals,
                seed=state.tbl_seed,
                row_idx=row_idx,
                rng=state.rng,
                lexicon_titles=state.lexicon_titles,
                lexicon_modifiers=state.lexicon_modifiers,
                domain_terms=state.domain_terms,
            )
            existing_vals.add(new_label.lower())
            row[col.name] = new_label


def _populate_prose_columns(tbl: TableIR, row: dict[str, Any]) -> None:
    target_prose_col = tbl.prose_target_column or (tbl.prose_columns[0] if tbl.prose_columns else None)
    if target_prose_col is not None:
        row[target_prose_col] = BG_PROSE_MARKER
    for pcol in tbl.prose_columns:
        if pcol != target_prose_col:
            row[pcol] = BG_PROSE_MARKER


def _expand_single_table(
    app_name: str,
    tbl: TableIR,
    *,
    min_rows: int,
    max_rows: int,
    seed: int,
    world_now_dt: datetime,
    owner_email: str,
    email_domain: str,
    table_lookup: dict[tuple[str, str], TableIR],
    constraints: _WorldConstraints,
    lexicon_titles: tuple[str, ...],
    lexicon_modifiers: tuple[str, ...],
    domain_terms: tuple[str, ...],
    shuffle_rows: bool = True,
) -> None:
    orig_rows = [dict(r) for r in tbl.seed_rows]
    orig_n = len(orig_rows)
    if orig_n == 0:
        return
    tbl_seed = seed * 131 + sum((idx + 1) * ord(ch) for idx, ch in enumerate(f"{app_name}.{tbl.name}"))
    rng = random.Random(tbl_seed)
    target_n = max(orig_n, rng.randint(min_rows, max_rows))
    if orig_n >= target_n:
        return

    key = (app_name, tbl.name)
    col_map = {c.name: c for c in tbl.columns}
    unique_set = constraints.unique_cols.get(key, set())
    mem_pair = constraints.membership_by_table.get(key)
    fk_parent_pools = _build_fk_parent_pools(app_name, tbl, table_lookup, owner_email)
    membership_queue = _build_membership_queue(app_name, tbl, orig_rows, mem_pair, col_map, fk_parent_pools, rng)
    if mem_pair is not None:
        target_n = min(target_n, orig_n + len(membership_queue))

    grouping_pools = {
        col.name: list(dict.fromkeys(seeded_vals))
        for col in tbl.columns
        if col.col_type == "str"
        and (
            seeded_vals := [
                str(r[col.name]) for r in orig_rows if isinstance(r.get(col.name), str) and str(r[col.name]).strip()
            ]
        )
        and _is_grouping_str_col(col, tbl, seeded_vals, unique_set)
    }

    state = _TableExpandState(
        app_name=app_name,
        tbl=tbl,
        tbl_seed=tbl_seed,
        rng=rng,
        col_map=col_map,
        existing_pks={r.get(tbl.primary_key) for r in tbl.seed_rows if r.get(tbl.primary_key) is not None},
        unique_set=unique_set,
        unique_seen={uc: {r.get(uc) for r in tbl.seed_rows if r.get(uc) is not None} for uc in unique_set},
        str_existing={
            c.name: {str(r.get(c.name, "")).strip().lower() for r in tbl.seed_rows if r.get(c.name) is not None}
            for c in tbl.columns
            if c.col_type == "str"
        },
        code_seed_vals={
            c.name: tuple(
                str(r[c.name]).strip() for r in orig_rows if isinstance(r.get(c.name), str) and str(r[c.name]).strip()
            )
            for c in tbl.columns
            if c.col_type == "str" and _is_code_col(c.name)
        },
        grouping_pools=grouping_pools,
        fk_parent_pools=fk_parent_pools,
        membership_queue=membership_queue,
        numeric_stats=_compute_numeric_stats(tbl, orig_rows),
        sm=constraints.sm_by_table.get(key),
        mem_pair=mem_pair,
        blob_pair=constraints.blob_by_table.get(key),
        is_batch_col_tbl=key in constraints.batch_col_by_table,
        lte_pairs=constraints.lte_pairs.get(key, []),
        email_domain=email_domain,
        lexicon_titles=lexicon_titles,
        lexicon_modifiers=lexicon_modifiers,
        domain_terms=domain_terms,
    )

    while len(tbl.seed_rows) < target_n:
        row_idx = len(tbl.seed_rows)
        row = dict(orig_rows[row_idx % orig_n])
        new_pk = generate_native_sibling_pk(tbl, state.existing_pks, tbl_seed + row_idx * 17)
        state.existing_pks.add(new_pk)
        row[tbl.primary_key] = new_pk
        if tbl.owner_column:
            row[tbl.owner_column] = owner_email

        _populate_fks(state, row, row_idx)
        if state.sm is not None:
            row[state.sm.status_column] = _pick_sm_status(state.sm, row_idx, rng)
        for col in tbl.columns:
            if col.col_type == "enum" and (state.sm is None or col.name != state.sm.status_column):
                row[col.name] = col.enum_values[
                    (row_idx // 2 + rng.randint(0, len(col.enum_values) - 1)) % len(col.enum_values)
                ]
        row.update(_build_datetimes_for_row(tbl, world_now_dt=world_now_dt, row_idx=row_idx, rng=rng))
        _populate_numeric_and_bool(state, row, row_idx)
        _populate_string_columns(state, row, row_idx, new_pk)
        _populate_prose_columns(tbl, row)
        tbl.seed_rows.append(row)

    if shuffle_rows and len(tbl.seed_rows) > 1:
        rng.shuffle(tbl.seed_rows)


def expand_world_rows(
    world_ir: WorldIR,
    *,
    target_rows_range: tuple[int, int] = (10, 25),
    seed: int = 0,
    validate: bool = True,
    shuffle_rows: bool = True,
) -> WorldIR:
    """Deterministically expand every seeded table in ``world_ir`` to ``target_rows_range`` ($0, schema-safe)."""
    min_rows, max_rows = int(target_rows_range[0]), int(target_rows_range[1])
    if min_rows < 0 or max_rows < min_rows:
        raise ValueError(f"Invalid target_rows_range={target_rows_range!r}; expected 0 <= min <= max.")
    expanded = world_ir.model_copy(deep=True)
    if max_rows == 0:
        return expanded

    world_now_dt = datetime.fromisoformat(expanded.world_now)
    table_lookup = {(app.name, tbl.name): tbl for app in expanded.apps for tbl in app.tables}
    constraints = _collect_table_constraints(expanded)
    owner_email = expanded.owner_profile.email
    email_domain = owner_email.split("@", 1)[1] if "@" in owner_email else "example.org"
    lexicon = expanded.world_lexicon
    domain_terms = extract_world_domain_terms(expanded)

    for app_name, tbl_name in _topological_table_order(expanded):
        _expand_single_table(
            app_name,
            table_lookup[(app_name, tbl_name)],
            min_rows=min_rows,
            max_rows=max_rows,
            seed=seed,
            world_now_dt=world_now_dt,
            owner_email=owner_email,
            email_domain=email_domain,
            table_lookup=table_lookup,
            constraints=constraints,
            lexicon_titles=tuple(lexicon.record_titles),
            lexicon_modifiers=tuple(lexicon.row_modifiers),
            domain_terms=domain_terms,
            shuffle_rows=shuffle_rows,
        )

    if validate:
        rep = validate_world_ir(expanded, enforce_app_count=False, run_runtime_smoke=True)
        if not rep.ok:
            summary = "; ".join(f"{i.code}@{i.path}: {i.message}" for i in rep.issues[:6])
            raise ValueError(f"expand_world_rows produced invalid world {expanded.world_id!r}: {summary}")
    return expanded
