"""Record-choice candidates: groups of live rows a request can describe only by what they share."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from projects.appworld_ul.compiler.schema import TableIR, WorldIR

_HUMAN_LABEL_EXACT_COLS = frozenset({"name", "title", "label", "display_name", "displayname"})
# A group larger than this reads as "all of them", not "one of them".
_MAX_GROUP_ROWS = 6


def is_human_label_column(col_name: str) -> bool:
    low = col_name.lower()
    if low in _HUMAN_LABEL_EXACT_COLS:
        return True
    if low.endswith(("_name", "_title", "_label")):
        return True
    return col_name.endswith(("Name", "Title", "Label"))


@dataclass(frozen=True)
class CandidateGroup:
    """Rows of one table that share ``column == value`` and differ in their primary key and label."""

    table: str
    column: str
    value: str
    primary_keys: tuple[str, ...]
    labels: tuple[str, ...]
    pages: tuple[int, ...]


def _label_column(tbl: TableIR) -> str | None:
    return next(
        (c.name for c in tbl.columns if c.col_type == "str" and c.name != tbl.primary_key and is_human_label_column(c.name)),
        None,
    )


def find_candidate_groups(world_ir: WorldIR, exclude_apps: Sequence[str] = ()) -> list[CandidateGroup]:
    """Return every group of 2-6 rows sharing a container, category or status value, each row with a distinct label."""
    excluded = set(exclude_apps)
    groups: list[CandidateGroup] = []
    for app in world_ir.apps:
        if app.name in excluded:
            continue
        page_size = app.page_size or world_ir.page_size or 5
        for tbl in app.tables:
            label_col = _label_column(tbl)
            if label_col is None or len(tbl.seed_rows) < 2:
                continue
            page_of = {id(r): i // page_size + 1 for i, r in enumerate(tbl.seed_rows)}
            prose = set(tbl.prose_columns) | ({tbl.prose_target_column} if tbl.prose_target_column else set())
            for col in tbl.columns:
                shareable = col.foreign_key or col.enum_values or col.col_type in ("str", "bool")
                if not shareable or col.name in {tbl.primary_key, label_col, tbl.owner_column or ""} | prose:
                    continue
                by_value: dict[str, list[dict]] = defaultdict(list)
                for row in tbl.seed_rows:
                    if row.get(col.name) not in (None, ""):
                        by_value[str(row[col.name])].append(row)
                for value, rows in sorted(by_value.items()):
                    labels = [str(r.get(label_col) or "").strip() for r in rows]
                    if 2 <= len(rows) <= _MAX_GROUP_ROWS and all(labels) and len(set(labels)) == len(labels):
                        groups.append(
                            CandidateGroup(
                                table=f"{app.name}.{tbl.name}",
                                column=col.name,
                                value=value,
                                primary_keys=tuple(str(r[tbl.primary_key]) for r in rows),
                                labels=tuple(labels),
                                pages=tuple(page_of[id(r)] for r in rows),
                            )
                        )
    return groups


def find_container_groups(world_ir: WorldIR, exclude_apps: Sequence[str] = ()) -> list[tuple[CandidateGroup, ...]]:
    """Return, per foreign-key column, the groups of 2-6 rows that share a container, when 2+ containers have one.

    These back a two-step choice: which container (the other containers are the alternatives), then which row in it.
    """
    by_column: dict[tuple[str, str], list[CandidateGroup]] = defaultdict(list)
    fk_columns = {
        (f"{a.name}.{t.name}", c.name) for a in world_ir.apps if a.name not in set(exclude_apps) for t in a.tables for c in t.columns if c.foreign_key
    }
    for group in find_candidate_groups(world_ir, exclude_apps):
        if (group.table, group.column) in fk_columns:
            by_column[(group.table, group.column)].append(group)
    return [tuple(groups) for _, groups in sorted(by_column.items()) if len(groups) >= 2]


def _row_list(group: CandidateGroup) -> str:
    return ", ".join(
        f"{pk} ({label!r}, page {page})" for pk, label, page in zip(group.primary_keys, group.labels, group.pages, strict=True)
    )


def describe_container_choice(groups: Sequence[CandidateGroup], seed: int) -> str:
    """Slot-card instruction for a two-step choice: the container first, then one row inside it."""
    chosen = random.Random(abs(seed) * 4099 + 5).choice(list(groups))
    others = [g.value for g in groups if g is not chosen]
    rows = _row_list(chosen)
    return (
        f"record_choice (two steps): in {chosen.table}, {chosen.column}={chosen.value!r} holds rows {rows}; other "
        f"{chosen.column} values with several rows: {others}. Turn 1 names neither the {chosen.column} nor the row. "
        f"user_facts[0] is which {chosen.column} (secret_value={chosen.value!r}, alternative_values = the other values "
        "listed); user_facts[1] (depends_on_previous=true) is which of its rows (secret_value = one row's id or label "
        "exactly as oracle_python uses it, alternative_values = the same field of the other rows in it)."
    )


def pick_candidate_group(groups: Sequence[CandidateGroup], seed: int) -> CandidateGroup | None:
    return random.Random(abs(seed) * 6007 + 11).choice(list(groups)) if groups else None


def names_a_record(world_ir: WorldIR, value: str) -> bool:
    """True when ``value`` is some live row's primary key or human label (a choice between records, not a new value)."""
    target = str(value or "").strip().lower()
    if not target:
        return False
    for app in world_ir.apps:
        for tbl in app.tables:
            label_col = _label_column(tbl)
            for row in tbl.seed_rows:
                if str(row.get(tbl.primary_key, "")).strip().lower() == target:
                    return True
                if label_col and str(row.get(label_col) or "").strip().lower() == target:
                    return True
    return False


def describe_candidate_group(group: CandidateGroup) -> str:
    """Slot-card instruction for withholding which row of ``group`` the user means."""
    rows = _row_list(group)
    return (
        f"record_choice: in {group.table}, rows {rows} all have {group.column}={group.value!r}. "
        "Withhold WHICH of them the user means: Turn 1 may describe only what they share, in natural words, and must "
        "never contain any of these ids or labels. One row is the user's choice (secret_value = its id or label, "
        "exactly as oracle_python uses it); the same field of the other rows goes in alternative_values."
    )
