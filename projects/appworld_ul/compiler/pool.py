"""Shared Compiled App Pool for borrowing real rich distractor and near-neighbor confuser apps."""

import json
import random
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.consistency import _matches_banlist
from projects.appworld_ul.compiler.fake_data import (
    append_qualifier_tag,
    extract_world_domain_terms,
    fake_modifier,
    fake_person_name,
    fake_record_title,
    is_safe_synthetic_text,
    strip_trailing_parenthetical,
)
from projects.appworld_ul.compiler.prose import OfflineTemplateLLM, hydrate_db_prose_6b
from projects.appworld_ul.compiler.schema import AppIR, TableIR, WorldIR
from projects.appworld_ul.compiler.schema_helpers import (
    contains_purpose_leak,
    generate_native_sibling_pk,
    is_person_label_col,
    parse_foreign_key_ref,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 3}


def _sync_table_prose_embedded(tbl: TableIR) -> None:
    if not tbl.prose_embedded_fields:
        return
    target_col = tbl.prose_target_column or (tbl.prose_columns[0] if tbl.prose_columns else None)
    if not target_col:
        return
    for row in tbl.seed_rows:
        raw_prose = str(row.get(target_col) or "")
        had_marker = "<FILL_PROSE>" in raw_prose or "<FILL_BG_PROSE>" in raw_prose
        prose_val = raw_prose.replace("<FILL_PROSE>", "").replace("<FILL_BG_PROSE>", "").strip()
        additions: list[str] = []
        for ef in tbl.prose_embedded_fields:
            val = row.get(ef)
            if val is None or str(val) == "":
                continue
            if str(val) not in prose_val:
                additions.append(f"{ef}: {val}.")
        if additions or had_marker:
            row[target_col] = f"{prose_val} {' '.join(additions)}".strip() or "Internal record note."


def _pick_neutral_label(
    tbl: TableIR,
    col_name: str,
    orig_val: str,
    existing_vals: set[str],
    seed: int,
    *,
    world_ir: WorldIR | None = None,
) -> str:
    if is_person_label_col(col_name, tbl.name):
        return fake_person_name(seed, existing=existing_vals)

    lexicon = world_ir.world_lexicon if world_ir is not None else None
    domain_terms = extract_world_domain_terms(world_ir) if world_ir is not None else (tbl.name,)

    stem = strip_trailing_parenthetical(re.sub(r"\[Archive\]\s*", "", orig_val, flags=re.IGNORECASE).strip())
    if stem and contains_purpose_leak(stem) is None:
        if lexicon and lexicon.row_modifiers:
            n_mod = len(lexicon.row_modifiers)
            for off in range(n_mod):
                cand = append_qualifier_tag(stem, lexicon.row_modifiers[(abs(seed) + off) % n_mod])
                if cand.lower() not in existing_vals and is_safe_synthetic_text(cand):
                    return cand
        for attempt in range(8):
            cand = append_qualifier_tag(stem, fake_modifier(seed + attempt * 11))
            if cand.lower() not in existing_vals and is_safe_synthetic_text(cand):
                return cand

    if lexicon and lexicon.record_titles:
        n_t = len(lexicon.record_titles)
        for off in range(n_t):
            cand = strip_trailing_parenthetical(lexicon.record_titles[(abs(seed) + off) % n_t])
            if cand and cand.lower() not in existing_vals and is_safe_synthetic_text(cand):
                return cand
    return fake_record_title(seed, domain_terms=domain_terms, existing=existing_vals)


def _next_sibling_blob_path(orig_path: str, existing_paths: set[str], seed: int) -> str:
    cleaned = orig_path.strip() or "/docs/entry.txt"
    if "." in cleaned.rsplit("/", 1)[-1]:
        stem, ext = cleaned.rsplit(".", 1)
        dot_ext = f".{ext}"
    else:
        stem, dot_ext = cleaned, ""
    idx = 2 + (abs(seed) % 4)
    cand = f"{stem}-{idx}{dot_ext}"
    while cand in existing_paths:
        idx += 1
        cand = f"{stem}-{idx}{dot_ext}"
    return cand


_LEGACY_CELL_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\s*\[Archive\]\s*", re.IGNORECASE), " "),
    (re.compile(r"\s*\(\s*(?:priority\s+batch|standard\s+archive)\s*\)", re.IGNORECASE), ""),
    (re.compile(r"\bbulk_auto_", re.IGNORECASE), "batch_"),
    (re.compile(r"\bauto[-_\s]generated\b", re.IGNORECASE), "standard entry"),
    (re.compile(r"(?<![A-Za-z])decoy(?![A-Za-z])", re.IGNORECASE), "secondary"),
    (re.compile(r"(?<![A-Za-z])dummy_", re.IGNORECASE), "sample_"),
    (re.compile(r"fake_target", re.IGNORECASE), "alt_target"),
    (re.compile(r"(?<![A-Za-z])pert_", re.IGNORECASE), "op_"),
    (re.compile(r"__twin_", re.IGNORECASE), "_v2_"),
    (re.compile(r"-alt\d+\b", re.IGNORECASE), ""),
    (re.compile(r"\bDCY-\d+\b", re.IGNORECASE), "ALT-901"),
)


def _sanitize_legacy_cell_text(
    tbl: TableIR,
    col_name: str,
    val_s: str,
    existing_vals: set[str],
    seed: int,
    *,
    world_ir: WorldIR | None = None,
) -> str:
    if re.search(r"\bsecondary\s+control\b", val_s, re.IGNORECASE):
        return _pick_neutral_label(tbl, col_name, "", existing_vals, seed, world_ir=world_ir)

    had_std_archive = bool(re.search(r"\(\s*standard\s+archive\s*\)", val_s, re.IGNORECASE))
    cleaned = val_s
    for pat, repl in _LEGACY_CELL_SUBS:
        cleaned = pat.sub(repl, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if had_std_archive and cleaned and cleaned.lower() in existing_vals:
        cleaned = _pick_neutral_label(tbl, col_name, cleaned, existing_vals, seed + 3, world_ir=world_ir)
    if not cleaned or contains_purpose_leak(cleaned) is not None:
        cleaned = _pick_neutral_label(tbl, col_name, "", existing_vals, seed + 5, world_ir=world_ir)
    return cleaned


def _sanitize_legacy_app_for_pool(app_ir: AppIR, world_ir: WorldIR, *, seed: int) -> AppIR | None:
    """Return a clean deep-copied AppIR stripped of legacy purpose-leak markers, or None if unfixable."""
    cloned = app_ir.model_copy(deep=True)
    pk_remap: dict[tuple[str, str], Any] = {}

    # Pass 1: repair leaked PKs and record remappings for intra-app FKs
    for tbl_idx, tbl in enumerate(cloned.tables):
        pk_col = tbl.primary_key
        clean_pks = {
            r.get(pk_col)
            for r in tbl.seed_rows
            if r.get(pk_col) is not None and contains_purpose_leak(r.get(pk_col)) is None
        }
        for r_idx, row in enumerate(tbl.seed_rows):
            old_pk = row.get(pk_col)
            if old_pk is not None and contains_purpose_leak(old_pk) is not None:
                new_pk = generate_native_sibling_pk(tbl, clean_pks, seed + tbl_idx * 31 + r_idx)
                clean_pks.add(new_pk)
                pk_remap[(tbl.name, str(old_pk))] = new_pk
                row[pk_col] = new_pk

    # Pass 2: propagate remapped PKs across intra-app FK columns and prose text
    for tbl in cloned.tables:
        for col in tbl.columns:
            if not col.foreign_key:
                continue
            t_app, t_tbl, _t_col = parse_foreign_key_ref(col.foreign_key, cloned.name)
            if t_app == cloned.name:
                for row in tbl.seed_rows:
                    fv = row.get(col.name)
                    if fv is not None and (t_tbl, str(fv)) in pk_remap:
                        row[col.name] = pk_remap[(t_tbl, str(fv))]

    # Pass 3: clean any remaining purpose-leaking text cells
    for tbl_idx, tbl in enumerate(cloned.tables):
        col_existing: dict[str, set[str]] = {}
        for col in tbl.columns:
            if col.col_type == "str":
                col_existing[col.name] = {
                    str(r.get(col.name, "")).strip().lower()
                    for r in tbl.seed_rows
                    if r.get(col.name) is not None and contains_purpose_leak(r.get(col.name)) is None
                }
        for r_idx, row in enumerate(tbl.seed_rows):
            for col_name, val in list(row.items()):
                if val is None or col_name == tbl.primary_key:
                    continue
                val_s = str(val)
                if contains_purpose_leak(val_s) is not None:
                    existing_vals = col_existing.setdefault(str(col_name), set())
                    cleaned = _sanitize_legacy_cell_text(
                        tbl,
                        str(col_name),
                        val_s,
                        existing_vals,
                        seed + tbl_idx * 41 + r_idx * 7,
                        world_ir=world_ir,
                    )
                    existing_vals.add(cleaned.lower())
                    row[col_name] = cleaned
        _sync_table_prose_embedded(tbl)

    # Pass 4: verify zero remaining purpose leaks and unique non-null PKs
    for tbl in cloned.tables:
        seen_pks: set[Any] = set()
        for row in tbl.seed_rows:
            pk_val = row.get(tbl.primary_key)
            if pk_val is None or pk_val == "" or pk_val in seen_pks:
                return None
            seen_pks.add(pk_val)
            for val in row.values():
                if contains_purpose_leak(val) is not None:
                    return None
    return cloned


@dataclass(frozen=True)
class PoolEntry:
    """Registered real compiled application stored inside ``CompiledAppPool``."""

    source_world_id: str
    domain: str
    domain_tags: tuple[str, ...]
    app_ir: AppIR
    source_world_now: str = ""


class CompiledAppPool:
    """Registry of real compiled applications mounted as zero-stub runtime distractors."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], PoolEntry] = {}
        self._lock = threading.RLock()

    def register_world(self, world_ir: WorldIR) -> None:
        """Register every application in ``world_ir`` into the shared pool."""
        with self._lock:
            for app in world_ir.apps:
                self.register_app(
                    app,
                    source_world_id=world_ir.world_id,
                    domain=world_ir.domain,
                    domain_tags=world_ir.domain_tags,
                    source_world_now=world_ir.world_now,
                )

    def register_app(
        self,
        app_ir: AppIR,
        *,
        source_world_id: str,
        domain: str = "",
        domain_tags: tuple[str, ...] = (),
        source_world_now: str = "",
    ) -> None:
        """Register a deep-copied application spec into the shared pool."""
        merged_tags = tuple(dict.fromkeys((*domain_tags, *app_ir.domain_tags)))
        copied = app_ir.model_copy(deep=True)
        with self._lock:
            self._entries[(source_world_id, app_ir.name)] = PoolEntry(
                source_world_id=source_world_id,
                domain=domain,
                domain_tags=merged_tags,
                app_ir=copied,
                source_world_now=source_world_now,
            )

    def list_entries(self) -> list[PoolEntry]:
        """Return all registered pool entries in deterministic insertion order."""
        with self._lock:
            return list(self._entries.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def seed_from_dir(
        self,
        seed_dir: Path | str,
        *,
        seed: int = 0,
        target_rows_range: tuple[int, int] | None = None,
    ) -> int:
        """Pre-seed pool from cached task/world JSON files, stripping borrowed distractors and legacy leaks."""
        root = Path(seed_dir)
        if not root.exists():
            return 0
        files = sorted(root.rglob("task_*.json"))
        if not files:
            files = sorted(root.rglob("*.json"))

        best_by_key: dict[tuple[str, str], tuple[tuple[int, int, str], AppIR, WorldIR]] = {}
        for fpath in files:
            try:
                raw = json.loads(fpath.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            if not isinstance(raw, dict):
                continue
            task_obj = raw.get("task", raw) if isinstance(raw.get("task"), dict) else raw
            raw_world = task_obj.get("world_ir") if isinstance(task_obj, dict) else None
            if raw_world is None and "apps" in raw:
                raw_world = raw
            if not isinstance(raw_world, dict):
                continue
            try:
                world_ir = WorldIR.model_validate(raw_world)
            except Exception:
                continue
            borrowed_set = set(task_obj.get("borrowed_distractors") or ()) if isinstance(task_obj, dict) else set()
            op_count = (
                len((task_obj.get("perturbation") or {}).get("ops") or ())
                if isinstance(task_obj, dict) and isinstance(task_obj.get("perturbation"), dict)
                else 0
            )
            for app_ir in world_ir.apps:
                if app_ir.name in borrowed_set or _matches_banlist(app_ir.name, frozenset()):
                    continue
                leak_count = sum(
                    1
                    for tbl in app_ir.tables
                    for row in tbl.seed_rows
                    for val in row.values()
                    if contains_purpose_leak(val) is not None
                )
                score = (leak_count, op_count, str(fpath))
                key = (world_ir.world_id, app_ir.name)
                prev = best_by_key.get(key)
                if prev is None or score < prev[0]:
                    best_by_key[key] = (score, app_ir, world_ir)

        expand_fn = None
        exp_range: tuple[int, int] | None = None
        if target_rows_range is not None:
            min_r, max_r = target_rows_range
            if max_r > 0:
                from projects.appworld_ul.compiler.row_expander import expand_world_rows  # noqa: PLC0415

                expand_fn = expand_world_rows
                exp_range = (min_r, max(min_r, max_r - 1))

        added = 0
        with self._lock:
            for idx, (key, (_score, app_ir, world_ir)) in enumerate(sorted(best_by_key.items())):
                if key in self._entries:
                    continue
                cleaned = _sanitize_legacy_app_for_pool(app_ir, world_ir, seed=seed + idx * 13)
                if cleaned is None:
                    continue
                if expand_fn is not None and exp_range is not None:
                    single_app_world = world_ir.model_copy(update={"apps": [cleaned]})
                    expanded_world = expand_fn(
                        single_app_world,
                        target_rows_range=exp_range,
                        seed=seed + idx * 19 + 53,
                        validate=False,
                    )
                    expanded_world = hydrate_db_prose_6b(expanded_world, OfflineTemplateLLM())
                    cleaned = expanded_world.apps[0]
                    for tbl in cleaned.tables:
                        _sync_table_prose_embedded(tbl)
                self.register_app(
                    cleaned,
                    source_world_id=world_ir.world_id,
                    domain=world_ir.domain,
                    domain_tags=world_ir.domain_tags,
                    source_world_now=world_ir.world_now,
                )
                added += 1
        return added

    @staticmethod
    def _similarity_score(entry: PoolEntry, target_world: WorldIR) -> tuple[int, int]:
        target_tags = {t.lower() for t in target_world.domain_tags}
        for app in target_world.apps:
            target_tags.update(t.lower() for t in app.domain_tags)
        entry_tags = {t.lower() for t in entry.domain_tags} | {t.lower() for t in entry.app_ir.domain_tags}
        tag_overlap = len(target_tags & entry_tags)

        target_words = _tokenize(target_world.domain)
        for app in target_world.apps:
            target_words |= _tokenize(app.name) | _tokenize(app.description)
        entry_words = _tokenize(entry.domain) | _tokenize(entry.app_ir.name) | _tokenize(entry.app_ir.description)
        word_overlap = len(target_words & entry_words)
        return tag_overlap, word_overlap

    @staticmethod
    def _sanitize_borrowed_app(
        app_ir: AppIR,
        mounted_apps: set[str],
        target_world: WorldIR,
        *,
        inject_decoy_record: bool,
        seed: int,
        source_world_now: str = "",
    ) -> AppIR:
        cloned = app_ir.model_copy(deep=True)
        target_now = datetime.fromisoformat(target_world.world_now)
        historical_cols = {"created_at", "updated_at", "sent_at", "posted_at", "added_at", "logged_at", "attached_at"}

        def _parse_dt_safe(raw: object, default_tz: object) -> datetime | None:
            if not isinstance(raw, str) or not raw.strip():
                return None
            try:
                dt = datetime.fromisoformat(raw)
            except ValueError:
                return None
            if dt.tzinfo is None and default_tz is not None:
                dt = dt.replace(tzinfo=default_tz)  # type: ignore[arg-type]
            return dt

        if source_world_now:
            source_now = datetime.fromisoformat(source_world_now)
            shift_delta = target_now - source_now
            source_tz = source_now.tzinfo
        else:
            source_tz = target_now.tzinfo
            max_hist: datetime | None = None
            for tbl in cloned.tables:
                dt_cols = [c.name for c in tbl.columns if c.col_type == "datetime" and c.name in historical_cols]
                for row in tbl.seed_rows:
                    for cname in dt_cols:
                        parsed = _parse_dt_safe(row.get(cname), target_now.tzinfo)
                        if parsed is not None and (max_hist is None or parsed > max_hist):
                            max_hist = parsed
            shift_delta = (
                (target_now - timedelta(days=1)) - max_hist
                if max_hist is not None and max_hist > target_now
                else timedelta(0)
            )

        def _keep_ref(ref: str | None) -> bool:
            return not (ref and "." in ref and ref.split(".", 1)[0] not in mounted_apps)

        for tbl in cloned.tables:
            for col in tbl.columns:
                if col.foreign_key and col.foreign_key.count(".") == 2:
                    fk_app = col.foreign_key.split(".", 1)[0]
                    if fk_app not in mounted_apps:
                        col.foreign_key = None
            dt_col_names = [c.name for c in tbl.columns if c.col_type == "datetime"]
            if shift_delta != timedelta(0) and dt_col_names:
                for row in tbl.seed_rows:
                    for cname in dt_col_names:
                        parsed = _parse_dt_safe(row.get(cname), source_tz)
                        if parsed is not None:
                            row[cname] = (parsed + shift_delta).astimezone(target_now.tzinfo).isoformat()
            if tbl.owner_column:
                for row in tbl.seed_rows:
                    row[tbl.owner_column] = target_world.owner_profile.email
            if inject_decoy_record and tbl.seed_rows:
                base_row = dict(tbl.seed_rows[0])
                pk_col = tbl.primary_key
                existing_pks = {r.get(pk_col) for r in tbl.seed_rows if r.get(pk_col) is not None}
                base_row[pk_col] = generate_native_sibling_pk(tbl, existing_pks, seed + 19)
                if tbl.owner_column:
                    base_row[tbl.owner_column] = target_world.owner_profile.email
                for text_col in (
                    "title",
                    "subject",
                    "summary",
                    "name",
                    "label",
                    "buyer_name",
                    "member_name",
                    "customer_name",
                    "contact_name",
                    "patient_name",
                ):
                    if text_col in base_row and isinstance(base_row[text_col], str):
                        existing_vals = {
                            str(r.get(text_col, "")).strip().lower()
                            for r in tbl.seed_rows
                            if r.get(text_col) is not None
                        }
                        base_row[text_col] = _pick_neutral_label(
                            tbl, text_col, base_row[text_col], existing_vals, seed + 19
                        )
                        break
                if "path" in base_row and isinstance(base_row["path"], str) and base_row["path"].startswith("/"):
                    existing_paths = {str(r.get("path", "")) for r in tbl.seed_rows if r.get("path") is not None}
                    base_row["path"] = _next_sibling_blob_path(base_row["path"], existing_paths, seed + 19)
                if base_row[pk_col] not in existing_pks:
                    tbl.seed_rows.append(base_row)
                    _sync_table_prose_embedded(tbl)

        cleaned_endpoints = []
        for ep in cloned.endpoints:
            if ep.aggregate_spec is not None and not _keep_ref(ep.aggregate_spec.table):
                continue
            if ep.batch_spec is not None and not (
                _keep_ref(ep.batch_spec.collection_table)
                and _keep_ref(ep.batch_spec.parent_table)
                and _keep_ref(ep.batch_spec.child_table)
            ):
                continue
            ep.validators = [v for v in ep.validators if _keep_ref(v.target_table)]
            ep.delta = [d for d in ep.delta if _keep_ref(d.target_table)]
            ep.also_update = [au for au in ep.also_update if _keep_ref(au.target_table)]
            ep.emit_row = [er for er in ep.emit_row if _keep_ref(er.target_table)]
            ep.nested_children = [nc for nc in ep.nested_children if _keep_ref(nc.table)]
            if ep.blob_spec is not None:
                ep.blob_spec.allowed_target_tables = tuple(
                    t for t in ep.blob_spec.allowed_target_tables if _keep_ref(t)
                )
                ep.blob_spec.target_fk_columns = {
                    k: v for k, v in ep.blob_spec.target_fk_columns.items() if _keep_ref(k)
                }
                if ep.blob_spec.attachment_table and not _keep_ref(ep.blob_spec.attachment_table):
                    ep.blob_spec.attachment_table = None
            if ep.batch_spec is not None:
                ep.batch_spec.per_item_validators = [
                    v for v in ep.batch_spec.per_item_validators if _keep_ref(v.target_table)
                ]
                ep.batch_spec.parent_validators = [
                    v for v in ep.batch_spec.parent_validators if _keep_ref(v.target_table)
                ]
                ep.batch_spec.per_item_delta = [d for d in ep.batch_spec.per_item_delta if _keep_ref(d.target_table)]
                ep.batch_spec.parent_delta = [d for d in ep.batch_spec.parent_delta if _keep_ref(d.target_table)]
            if ep.membership_spec is not None:
                if ep.membership_spec.container_target_table and not _keep_ref(
                    ep.membership_spec.container_target_table
                ):
                    ep.membership_spec.container_target_table = None
                if ep.membership_spec.member_target_table and not _keep_ref(ep.membership_spec.member_target_table):
                    ep.membership_spec.member_target_table = None
            cleaned_endpoints.append(ep)
        cloned.endpoints = cleaned_endpoints

        for sm in cloned.state_machines:
            for tr in sm.transitions:
                tr.guards = [g for g in tr.guards if _keep_ref(g.target_table)]
                tr.delta = [d for d in tr.delta if _keep_ref(d.target_table)]
                tr.also_update = [au for au in tr.also_update if _keep_ref(au.target_table)]
                tr.emit_row = [er for er in tr.emit_row if _keep_ref(er.target_table)]

        has_unhydrated_markers = any(
            isinstance(val, str) and ("<FILL_PROSE>" in val or "<FILL_BG_PROSE>" in val)
            for tbl in cloned.tables
            for row in tbl.seed_rows
            for val in row.values()
        )
        if has_unhydrated_markers:
            cloned = hydrate_db_prose_6b(
                target_world.model_copy(update={"apps": [cloned]}),
                OfflineTemplateLLM(),
            ).apps[0]
        for tbl in cloned.tables:
            _sync_table_prose_embedded(tbl)

        return cloned

    def select_distractors(
        self,
        target_world: WorldIR,
        *,
        count: int = 3,
        seed: int = 0,
        include_near_neighbor: bool = True,
        inject_decoy_record: bool = False,
    ) -> list[AppIR]:
        """Select ``count`` rich non-colliding apps from other worlds, prioritizing >=1 near-neighbor confuser."""
        if count <= 0:
            return []
        rng = random.Random(seed)
        existing_names = {app.name for app in target_world.apps}
        with self._lock:
            candidates = [
                entry
                for entry in self._entries.values()
                if entry.source_world_id != target_world.world_id and entry.app_ir.name not in existing_names
            ]
        if not candidates:
            return []

        selected_entries: list[PoolEntry] = []
        used_names = set(existing_names)

        if include_near_neighbor:
            scored = []
            for entry in candidates:
                tag_ov, word_ov = self._similarity_score(entry, target_world)
                scored.append((-(tag_ov * 3 + word_ov), rng.random(), entry))
            scored.sort(key=lambda item: (item[0], item[1]))
            best = scored[0][2]
            selected_entries.append(best)
            used_names.add(best.app_ir.name)

        remaining = [e for e in candidates if e.app_ir.name not in used_names]
        rng.shuffle(remaining)
        for entry in remaining:
            if len(selected_entries) >= count:
                break
            if entry.app_ir.name in used_names:
                continue
            selected_entries.append(entry)
            used_names.add(entry.app_ir.name)

        mounted_names = existing_names | {e.app_ir.name for e in selected_entries}
        return [
            self._sanitize_borrowed_app(
                entry.app_ir,
                mounted_names,
                target_world,
                inject_decoy_record=inject_decoy_record and idx == 0,
                seed=seed + idx,
                source_world_now=entry.source_world_now,
            )
            for idx, entry in enumerate(selected_entries)
        ]

    def mount_onto_world(
        self,
        target_world: WorldIR,
        *,
        count: int = 3,
        seed: int = 0,
        include_near_neighbor: bool = True,
        inject_decoy_record: bool = False,
    ) -> tuple[WorldIR, tuple[str, ...]]:
        """Return ``(new_world_ir, borrowed_app_names)`` with borrowed distractors mounted."""
        with self._lock:
            distractors = self.select_distractors(
                target_world,
                count=count,
                seed=seed,
                include_near_neighbor=include_near_neighbor,
                inject_decoy_record=inject_decoy_record,
            )
        mounted = target_world.model_copy(deep=True)
        mounted.apps.extend(distractors)
        return mounted, tuple(app.name for app in distractors)

    @staticmethod
    def shuffled_app_order(app_names: Sequence[str], seed: int) -> list[str]:
        """Deterministically permute app listing order by ``seed`` to eliminate positional shortcuts."""
        out = list(app_names)
        random.Random(seed).shuffle(out)
        return out

    @staticmethod
    def shuffled_endpoint_order(endpoint_names: Sequence[str], seed: int) -> list[str]:
        """Deterministically permute endpoint listing order by ``seed``."""
        out = list(endpoint_names)
        random.Random(seed).shuffle(out)
        return out
