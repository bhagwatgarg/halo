"""Deterministic $0 schema-aware background row expander for compiled WorldIR tables."""

import random
import re
from datetime import datetime, timedelta
from typing import Any

from projects.appworld_ul.compiler.consistency import validate_world_ir
from projects.appworld_ul.compiler.schema import (
    AppIR,
    BatchFromCollectionSpec,
    ColumnIR,
    StateMachineIR,
    TableIR,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import (
    NEUTRAL_PERSON_NAMES,
    NEUTRAL_RECORD_QUALIFIERS,
    contains_purpose_leak,
    generate_native_sibling_pk,
    humanize_identifier,
    is_person_label_col,
    parse_foreign_key_ref,
)

_HISTORICAL_DATETIME_LOWER: frozenset[str] = frozenset(
    {
        "created_at",
        "createdat",
        "created_time",
        "createdtime",
        "updated_at",
        "updatedat",
        "updated_time",
        "updatedtime",
        "sent_at",
        "sentat",
        "posted_at",
        "postedat",
        "added_at",
        "addedat",
        "logged_at",
        "loggedat",
        "attached_at",
        "attachedat",
    }
)

_NON_NEGATIVE_LOWER: frozenset[str] = frozenset(
    {
        "stock",
        "qty",
        "quantity",
        "price",
        "unit_price",
        "total",
        "amount",
        "fee",
        "budget",
        "limit",
        "remaining",
        "balance",
        "copay",
        "points",
        "hours",
        "duration",
        "minutes",
        "days",
        "capacity",
        "seats",
        "credits",
    }
)

_GROUPING_COLUMN_LOWER: frozenset[str] = frozenset(
    {
        "category",
        "department",
        "dept",
        "region",
        "zone",
        "tier",
        "priority",
        "type",
        "kind",
        "channel",
        "location",
        "branch",
        "campus",
        "wing",
        "folder",
        "tag",
        "queue",
        "bay",
        "section",
        "bucket",
        "currency",
        "unit",
        "method",
        "role",
        "level",
        "group",
        "grade",
        "timeframe",
        "shift",
        "severity",
        "team",
    }
)

_EXPANDED_PERSON_POOL: tuple[str, ...] = (
    *NEUTRAL_PERSON_NAMES,
    "Gideon Mercer",
    "Lydia Sorensen",
    "Bram Vandenberg",
    "Yuna Nakashima",
    "Tariq Barakat",
    "Maren Albrecht",
    "Idris Osei",
    "Sora Fujimoto",
    "Rafael Montoya",
    "Klara Choudhary",
    "Henrik Keller",
    "Noor Castellanos",
    "Victor Ferraro",
    "Leila Bauer",
    "Caleb Ribeiro",
    "Amina Petrov",
)

_EXPANDED_MODIFIERS: tuple[str, ...] = (
    *NEUTRAL_RECORD_QUALIFIERS,
    "Q1",
    "Q2",
    "Q3",
    "Q4",
    "Floor 1",
    "Floor 3",
    "Morning Shift",
    "Afternoon Shift",
    "Central Hub",
    "Harbor Annex",
    "South Corridor",
    "Unit C",
    "Line 2",
    "Batch B",
    "Track 2",
    "Zone D",
)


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
                if not col.foreign_key:
                    continue
                p_app, p_tbl, _ = parse_foreign_key_ref(col.foreign_key, app.name)
                parent = (p_app, p_tbl)
                if parent in node_set and parent != cur:
                    deps[cur].add(parent)
                    children[parent].append(cur)

    ordered: list[tuple[str, str]] = []
    ready = sorted([n for n, d in deps.items() if not d])
    seen: set[tuple[str, str]] = set()
    while ready:
        cur = ready.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        ordered.append(cur)
        for ch in sorted(children.get(cur, ())):
            deps[ch].discard(cur)
            if not deps[ch] and ch not in seen:
                ready.append(ch)
                ready.sort()

    for n in sorted(nodes):
        if n not in seen:
            ordered.append(n)
    return ordered


def _collect_table_constraints(world_ir: WorldIR) -> dict[str, Any]:
    sm_by_table: dict[tuple[str, str], StateMachineIR] = {}
    membership_by_table: dict[tuple[str, str], tuple[str, str]] = {}
    blob_by_table: dict[tuple[str, str], tuple[str, str]] = {}
    batch_col_by_table: dict[tuple[str, str], list[BatchFromCollectionSpec]] = {}
    unique_cols: dict[tuple[str, str], set[str]] = {}
    lte_pairs: dict[tuple[str, str], list[tuple[str, str]]] = {}

    for app in world_ir.apps:
        for sm in app.state_machines:
            sm_by_table[(app.name, sm.table)] = sm
        for ep in app.endpoints:
            if ep.kind == "collection_membership" and ep.membership_spec is not None:
                ms = ep.membership_spec
                membership_by_table[(app.name, ms.table)] = (ms.container_fk, ms.member_fk)
            if ep.kind == "blob_store" and ep.blob_spec is not None:
                bs = ep.blob_spec
                blob_by_table[(app.name, bs.table)] = (bs.path_column, bs.content_column)
                unique_cols.setdefault((app.name, bs.table), set()).add(bs.path_column)
            if ep.kind == "batch_from_collection" and ep.batch_spec is not None:
                bs = ep.batch_spec
                batch_col_by_table.setdefault((app.name, bs.collection_table), []).append(bs)
            if ep.table:
                for v in ep.validators:
                    if v.kind == "unique_key" and v.field:
                        unique_cols.setdefault((app.name, ep.table), set()).add(v.field)
                    elif v.kind == "lte_field" and v.field and v.compare_field:
                        lte_pairs.setdefault((app.name, ep.table), []).append((v.field, v.compare_field))
        for sm in app.state_machines:
            for tr in sm.transitions:
                for g in tr.guards:
                    if g.kind == "unique_key" and g.field:
                        unique_cols.setdefault((app.name, sm.table), set()).add(g.field)
                    elif g.kind == "lte_field" and g.field and g.compare_field:
                        lte_pairs.setdefault((app.name, sm.table), []).append((g.field, g.compare_field))
    return {
        "sm_by_table": sm_by_table,
        "membership_by_table": membership_by_table,
        "blob_by_table": blob_by_table,
        "batch_col_by_table": batch_col_by_table,
        "unique_cols": unique_cols,
        "lte_pairs": lte_pairs,
    }


def _pick_sm_status(sm: StateMachineIR, row_idx: int, rng: random.Random) -> str:
    intermediate = [s for s in sm.states if s not in sm.initial_states and s not in sm.terminal_states]
    roll = rng.random()
    if roll < 0.58 or (not intermediate and roll < 0.70):
        return sm.initial_states[row_idx % len(sm.initial_states)]
    if intermediate and roll < 0.78:
        return intermediate[row_idx % len(intermediate)]
    return sm.terminal_states[row_idx % len(sm.terminal_states)]


def _build_clean_prose(tbl: TableIR, row: dict[str, Any], target_col: str) -> str:
    label_val = ""
    for cand in ("title", "subject", "name", "label", "summary"):
        if cand != target_col and isinstance(row.get(cand), str) and row[cand].strip():
            label_val = row[cand].strip()
            break
    if not label_val:
        label_val = f"{humanize_identifier(tbl.name) or 'record'} {row.get(tbl.primary_key, '')}".strip()
    parts = [f"Operational note for {label_val}."]
    for ef in tbl.prose_embedded_fields:
        val = row.get(ef)
        if val is None or str(val) == "":
            continue
        ef_h = humanize_identifier(ef) or ef
        parts.append(f"Recorded {ef_h}: {val}.")
    text = " ".join(parts).strip()
    for ef in tbl.prose_embedded_fields:
        val = row.get(ef)
        if val is not None and str(val) != "" and str(val) not in text:
            text = f"{text} {ef}: {val}.".strip()
    return text


def _next_unique_path(base_path: str, existing_paths: set[str], idx: int) -> str:
    cleaned = (base_path or "/docs/entry.txt").strip()
    if not cleaned.startswith("/"):
        cleaned = f"/{cleaned.lstrip('/')}"
    tail = cleaned.rsplit("/", 1)[-1]
    if "." in tail:
        stem, ext = cleaned.rsplit(".", 1)
        suffix = f".{ext}"
    else:
        stem, suffix = cleaned, ""
    stem = re.sub(r"-\d+$", "", stem)
    cand_num = idx + 1
    cand = f"{stem}-{cand_num}{suffix}"
    while cand in existing_paths:
        cand_num += 1
        cand = f"{stem}-{cand_num}{suffix}"
    return cand


def _is_grouping_str_col(col: ColumnIR, tbl: TableIR, seeded_strs: list[str], unique_set: set[str]) -> bool:
    if col.name in unique_set or col.name == tbl.primary_key or col.name == tbl.owner_column:
        return False
    low = col.name.lower()
    if low in _GROUPING_COLUMN_LOWER:
        return True
    if any(
        tok in low for tok in ("title", "subject", "summary", "body", "note", "desc", "email", "phone", "url", "path")
    ):
        return False
    return len(seeded_strs) >= 3 and len(set(seeded_strs)) < len(seeded_strs)


def _generate_distinct_label(
    base_val: str,
    existing_vals: set[str],
    row_idx: int,
    rng: random.Random,
) -> str:
    stem = re.sub(r"\s*\([^)]*\)\s*$", "", str(base_val or "")).strip()
    stem = re.sub(r"\s+—\s+.*$", "", stem).strip()
    if not stem or contains_purpose_leak(stem) is not None:
        stem = "Service Record"
    mods = list(_EXPANDED_MODIFIERS)
    rng.shuffle(mods)
    for mod in mods:
        cand = f"{stem} ({mod})"
        if cand.lower() not in existing_vals and contains_purpose_leak(cand) is None:
            return cand
    n = row_idx + 10
    while f"{stem} #{n}".lower() in existing_vals:
        n += 1
    return f"{stem} #{n}"


def _build_datetimes_for_row(
    tbl: TableIR,
    *,
    world_now_dt: datetime,
    row_idx: int,
    rng: random.Random,
) -> dict[str, str]:
    dt_cols = [c for c in tbl.columns if c.col_type == "datetime"]
    if not dt_cols:
        return {}
    tz = world_now_dt.tzinfo
    created_dt = world_now_dt - timedelta(days=rng.randint(7, 45), hours=rng.randint(1, 20))
    updated_dt = min(world_now_dt - timedelta(minutes=15), created_dt + timedelta(days=rng.randint(1, 6)))
    if updated_dt < created_dt:
        updated_dt = created_dt

    is_future = (row_idx % 9) < 5
    sched_dt = (
        world_now_dt + timedelta(days=rng.randint(1, 35), hours=rng.randint(1, 18))
        if is_future
        else min(world_now_dt - timedelta(minutes=5), updated_dt + timedelta(hours=rng.randint(2, 72)))
    )
    if sched_dt < updated_dt:
        sched_dt = updated_dt

    out: dict[str, str] = {}
    for col in dt_cols:
        low = col.name.lower()
        if low in ("created_at", "createdat", "created_time", "createdtime"):
            dt_val = created_dt
        elif low in ("updated_at", "updatedat", "updated_time", "updatedtime"):
            dt_val = updated_dt
        elif low in _HISTORICAL_DATETIME_LOWER:
            dt_val = min(world_now_dt - timedelta(minutes=5), created_dt + timedelta(days=rng.randint(0, 5)))
            if dt_val < created_dt:
                dt_val = created_dt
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


def expand_world_rows(
    world_ir: WorldIR,
    *,
    target_rows_range: tuple[int, int] = (10, 25),
    seed: int = 0,
    validate: bool = True,
) -> WorldIR:
    """Deterministically expand every seeded table in ``world_ir`` to ``target_rows_range`` ($0, schema-safe)."""
    min_rows, max_rows = int(target_rows_range[0]), int(target_rows_range[1])
    if min_rows < 0 or max_rows < min_rows:
        raise ValueError(f"Invalid target_rows_range={target_rows_range!r}; expected 0 <= min <= max.")
    expanded = world_ir.model_copy(deep=True)
    if max_rows == 0:
        return expanded

    world_now_dt = datetime.fromisoformat(expanded.world_now)
    table_lookup: dict[tuple[str, str], tuple[AppIR, TableIR]] = {
        (app.name, tbl.name): (app, tbl) for app in expanded.apps for tbl in app.tables
    }
    constraints = _collect_table_constraints(expanded)
    sm_by_table: dict[tuple[str, str], StateMachineIR] = constraints["sm_by_table"]
    membership_by_table: dict[tuple[str, str], tuple[str, str]] = constraints["membership_by_table"]
    blob_by_table: dict[tuple[str, str], tuple[str, str]] = constraints["blob_by_table"]
    batch_col_by_table: dict[tuple[str, str], list[BatchFromCollectionSpec]] = constraints["batch_col_by_table"]
    unique_cols: dict[tuple[str, str], set[str]] = constraints["unique_cols"]
    lte_pairs: dict[tuple[str, str], list[tuple[str, str]]] = constraints["lte_pairs"]

    email_domain = (
        expanded.owner_profile.email.split("@", 1)[1] if "@" in expanded.owner_profile.email else "example.org"
    )

    for app_name, tbl_name in _topological_table_order(expanded):
        app, tbl = table_lookup[(app_name, tbl_name)]
        orig_rows = [dict(r) for r in tbl.seed_rows]
        orig_n = len(orig_rows)
        if orig_n == 0:
            continue

        tbl_seed = seed * 131 + sum((idx + 1) * ord(ch) for idx, ch in enumerate(f"{app_name}.{tbl_name}"))
        rng = random.Random(tbl_seed)
        target_n = max(orig_n, rng.randint(min_rows, max_rows))
        if orig_n >= target_n:
            continue

        pk_col = tbl.primary_key
        existing_pks: set[Any] = {r.get(pk_col) for r in tbl.seed_rows if r.get(pk_col) is not None}
        col_map = {c.name: c for c in tbl.columns}
        unique_set = unique_cols.get((app_name, tbl_name), set())
        sm = sm_by_table.get((app_name, tbl_name))
        mem_pair = membership_by_table.get((app_name, tbl_name))
        blob_pair = blob_by_table.get((app_name, tbl_name))
        is_batch_col_tbl = (app_name, tbl_name) in batch_col_by_table

        # Track existing unique column values & grouping str pools
        unique_seen: dict[str, set[Any]] = {
            uc: {r.get(uc) for r in tbl.seed_rows if r.get(uc) is not None} for uc in unique_set
        }
        str_existing: dict[str, set[str]] = {
            c.name: {str(r.get(c.name, "")).strip().lower() for r in tbl.seed_rows if r.get(c.name) is not None}
            for c in tbl.columns
            if c.col_type == "str"
        }
        grouping_pools: dict[str, list[str]] = {}
        for col in tbl.columns:
            if col.col_type == "str":
                seeded_vals = [
                    str(r[col.name])
                    for r in orig_rows
                    if isinstance(r.get(col.name), str) and str(r[col.name]).strip()
                ]
                if _is_grouping_str_col(col, tbl, seeded_vals, unique_set) and seeded_vals:
                    grouping_pools[col.name] = list(dict.fromkeys(seeded_vals))

        # Precompute parent pools for FKs
        fk_parent_pools: dict[str, list[dict[str, Any]]] = {}
        for col in tbl.columns:
            if not col.foreign_key:
                continue
            p_app, p_tbl, _p_col = parse_foreign_key_ref(col.foreign_key, app_name)
            p_entry = table_lookup.get((p_app, p_tbl))
            if p_entry is None:
                continue
            parent_rows = p_entry[1].seed_rows
            if tbl.owner_column and p_entry[1].owner_column:
                owner_matched = [
                    pr for pr in parent_rows if pr.get(p_entry[1].owner_column) == expanded.owner_profile.email
                ]
                if owner_matched:
                    parent_rows = owner_matched
            fk_parent_pools[col.name] = parent_rows

        # Precompute unused (container_fk, member_fk) pairs for collection_membership tables
        membership_queue: list[tuple[Any, Any]] = []
        if mem_pair is not None:
            c_fk, m_fk = mem_pair
            c_col = col_map.get(c_fk)
            m_col = col_map.get(m_fk)
            c_target_col = (
                parse_foreign_key_ref(c_col.foreign_key, app_name)[2] if c_col and c_col.foreign_key else c_fk
            )
            m_target_col = (
                parse_foreign_key_ref(m_col.foreign_key, app_name)[2] if m_col and m_col.foreign_key else m_fk
            )
            c_rows = fk_parent_pools.get(c_fk, orig_rows)
            m_rows = fk_parent_pools.get(m_fk, orig_rows)
            c_vals = [r.get(c_target_col, r.get(c_fk)) for r in c_rows if r.get(c_target_col, r.get(c_fk)) is not None]
            m_vals = [r.get(m_target_col, r.get(m_fk)) for r in m_rows if r.get(m_target_col, r.get(m_fk)) is not None]
            used_pairs = {(r.get(c_fk), r.get(m_fk)) for r in tbl.seed_rows}
            core_c = set(c_vals[:4])
            core_m = set(m_vals[:4])
            expanded_pairs: list[tuple[Any, Any]] = []
            core_pairs: list[tuple[Any, Any]] = []
            for cv in dict.fromkeys(c_vals):
                for mv in dict.fromkeys(m_vals):
                    if (cv, mv) in used_pairs:
                        continue
                    if cv in core_c and mv in core_m:
                        core_pairs.append((cv, mv))
                    else:
                        expanded_pairs.append((cv, mv))
            rng.shuffle(expanded_pairs)
            rng.shuffle(core_pairs)
            all_avail = expanded_pairs + core_pairs
            # Always reserve >= 2 pairs so W6 collection_membership(add) has unused combinations
            max_addable = max(0, len(all_avail) - 2)
            membership_queue = all_avail[:max_addable]
            target_n = min(target_n, orig_n + len(membership_queue))

        # Precompute numeric distribution stats
        numeric_stats: dict[str, tuple[str, float, float, bool]] = {}
        for col in tbl.columns:
            if col.col_type not in ("int", "float"):
                continue
            vals = [
                float(r[col.name])
                for r in orig_rows
                if r.get(col.name) is not None and not isinstance(r.get(col.name), bool)
            ]
            if not vals:
                continue
            lo, hi = min(vals), max(vals)
            all_pos = all(v > 0 for v in vals)
            numeric_stats[col.name] = (col.col_type, lo, hi, all_pos)

        while len(tbl.seed_rows) < target_n:
            row_idx = len(tbl.seed_rows)
            tmpl = orig_rows[row_idx % orig_n]
            row = dict(tmpl)

            # 1. Primary key
            new_pk = generate_native_sibling_pk(tbl, existing_pks, tbl_seed + row_idx * 17)
            existing_pks.add(new_pk)
            row[pk_col] = new_pk

            # 2. Owner
            if tbl.owner_column:
                row[tbl.owner_column] = expanded.owner_profile.email

            # 3. Foreign keys (or unique membership pairs)
            if mem_pair is not None and membership_queue:
                c_val, m_val = membership_queue.pop(0)
                row[mem_pair[0]] = c_val
                row[mem_pair[1]] = m_val
            else:
                for col in tbl.columns:
                    if not col.foreign_key:
                        continue
                    parent_rows = fk_parent_pools.get(col.name)
                    if not parent_rows:
                        continue
                    _, _, p_col = parse_foreign_key_ref(col.foreign_key, app_name)
                    # Cluster across up to 5 parent rows so batch joins have multi-row groups
                    cluster_n = min(len(parent_rows), max(2, min(5, len(parent_rows))))
                    chosen_parent = parent_rows[(row_idx + rng.randint(0, cluster_n - 1)) % len(parent_rows)]
                    if chosen_parent.get(p_col) is not None:
                        row[col.name] = chosen_parent[p_col]

            # 4. State machine & enums
            if sm is not None:
                row[sm.status_column] = _pick_sm_status(sm, row_idx, rng)
            for col in tbl.columns:
                if col.col_type == "enum" and (sm is None or col.name != sm.status_column):
                    row[col.name] = col.enum_values[
                        (row_idx // 2 + rng.randint(0, len(col.enum_values) - 1)) % len(col.enum_values)
                    ]

            # 5. Datetimes
            dt_updates = _build_datetimes_for_row(tbl, world_now_dt=world_now_dt, row_idx=row_idx, rng=rng)
            row.update(dt_updates)

            # 6. Numeric & bool columns
            for col in tbl.columns:
                if col.name == pk_col or col.foreign_key or col.name in unique_set:
                    continue
                if col.col_type == "bool":
                    row[col.name] = (
                        bool((row_idx + rng.randint(0, 1)) % 2 == 0) if col.name not in ("is_deleted",) else False
                    )
                elif col.name in numeric_stats:
                    if row.get(col.name) is None and col.nullable:
                        continue
                    ctype, lo, hi, all_pos = numeric_stats[col.name]
                    if is_batch_col_tbl and col.name.lower() in ("qty", "quantity", "amount", "units"):
                        val_f = float(max(1.0, min(2.0, lo)))
                    else:
                        span_lo = max(0.0, lo * 0.65)
                        span_hi = max(lo + (2.0 if ctype == "int" else 1.5), hi * 1.65)
                        val_f = rng.uniform(span_lo, span_hi)
                    if all_pos and val_f <= 0:
                        val_f = 1.0
                    if col.name.lower() in _NON_NEGATIVE_LOWER and val_f < 0:
                        val_f = 0.0
                    row[col.name] = int(max(1 if all_pos else 0, round(val_f))) if ctype == "int" else round(val_f, 2)

            if "remaining" in col_map and "limit" in col_map:
                lim_v = row.get("limit")
                rem_v = row.get("remaining")
                if lim_v is not None and rem_v is not None and float(rem_v) > float(lim_v):
                    clipped = max(0.0, float(lim_v) * rng.uniform(0.2, 0.9))
                    row["remaining"] = (
                        int(round(clipped)) if col_map["remaining"].col_type == "int" else round(clipped, 2)
                    )
            for f_col, cmp_col in lte_pairs.get((app_name, tbl_name), ()):
                f_v, c_v = row.get(f_col), row.get(cmp_col)
                if isinstance(f_v, (int, float)) and isinstance(c_v, (int, float)) and float(f_v) > float(c_v):
                    row[f_col] = int(round(float(c_v))) if col_map[f_col].col_type == "int" else round(float(c_v), 2)

            # 7. String columns (blob paths, grouping attrs, person names, emails, distinct titles, unique cols)
            prose_cols = set(tbl.prose_columns)
            if tbl.prose_target_column:
                prose_cols.add(tbl.prose_target_column)
            chosen_person = _EXPANDED_PERSON_POOL[row_idx % len(_EXPANDED_PERSON_POOL)]
            for col in tbl.columns:
                if col.col_type != "str":
                    continue
                if col.name == pk_col or col.name == tbl.owner_column or col.foreign_key or col.name in prose_cols:
                    continue
                if row.get(col.name) is None and col.nullable:
                    continue
                cur_val = str(row.get(col.name) or "")
                if blob_pair is not None and col.name == blob_pair[0]:
                    existing_paths = str_existing.setdefault(col.name, set())
                    new_path = _next_unique_path(cur_val, existing_paths, row_idx)
                    existing_paths.add(new_path)
                    row[col.name] = new_path
                    continue
                if blob_pair is not None and col.name == blob_pair[1]:
                    row[col.name] = f"Archived operational entry {new_pk} logged for {app_name}."
                    continue
                if col.name in grouping_pools:
                    pool_vals = grouping_pools[col.name]
                    row[col.name] = pool_vals[(row_idx // 3) % len(pool_vals)]
                    continue
                low = col.name.lower()
                if is_person_label_col(col.name, tbl_name):
                    existing_vals = str_existing.setdefault(col.name, set())
                    cand_p = chosen_person
                    if cand_p.lower() in existing_vals:
                        for off in range(len(_EXPANDED_PERSON_POOL)):
                            alt = _EXPANDED_PERSON_POOL[(row_idx + off) % len(_EXPANDED_PERSON_POOL)]
                            if alt.lower() not in existing_vals:
                                cand_p = alt
                                break
                        else:
                            cand_p = f"{chosen_person} ({_EXPANDED_MODIFIERS[row_idx % len(_EXPANDED_MODIFIERS)]})"
                    existing_vals.add(cand_p.lower())
                    row[col.name] = cand_p
                    continue
                if "email" in low or "@" in cur_val:
                    slug = re.sub(r"[^a-z0-9]+", ".", chosen_person.lower()).strip(".")
                    email_cand = f"{slug}.{row_idx}@{email_domain}"
                    str_existing.setdefault(col.name, set()).add(email_cand.lower())
                    row[col.name] = email_cand
                    continue
                if col.name in unique_set:
                    u_seen = unique_seen.setdefault(col.name, set())
                    base_u = re.sub(r"-\d+$", "", cur_val or col.name).strip()
                    u_cand = f"{base_u}-{row_idx + 1}"
                    bump = 1
                    while u_cand in u_seen:
                        bump += 1
                        u_cand = f"{base_u}-{row_idx + bump}"
                    u_seen.add(u_cand)
                    row[col.name] = u_cand
                    continue
                existing_vals = str_existing.setdefault(col.name, set())
                new_label = _generate_distinct_label(cur_val, existing_vals, row_idx, rng)
                existing_vals.add(new_label.lower())
                row[col.name] = new_label

            # 8. Prose columns on expanded rows (never emit <FILL_PROSE> so Call 6B stays cheap)
            target_prose_col = tbl.prose_target_column or (tbl.prose_columns[0] if tbl.prose_columns else None)
            if target_prose_col is not None:
                row[target_prose_col] = _build_clean_prose(tbl, row, target_prose_col)
            for pcol in tbl.prose_columns:
                if pcol != target_prose_col:
                    cur_p = str(row.get(pcol) or "").replace("<FILL_PROSE>", "").strip()
                    row[pcol] = cur_p or f"Operational summary for {new_pk}."

            tbl.seed_rows.append(row)

    if validate:
        rep = validate_world_ir(expanded, enforce_app_count=False, run_runtime_smoke=True)
        if not rep.ok:
            summary = "; ".join(f"{i.code}@{i.path}: {i.message}" for i in rep.issues[:6])
            raise ValueError(f"expand_world_rows produced invalid world {expanded.world_id!r}: {summary}")
    return expanded
