"""Shared Compiled App Pool for borrowing real rich distractor and near-neighbor confuser apps."""

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from projects.appworld_ul.compiler.schema import AppIR, WorldIR

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 3}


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

    def register_world(self, world_ir: WorldIR) -> None:
        """Register every application in ``world_ir`` into the shared pool."""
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
        self._entries[(source_world_id, app_ir.name)] = PoolEntry(
            source_world_id=source_world_id,
            domain=domain,
            domain_tags=merged_tags,
            app_ir=app_ir.model_copy(deep=True),
            source_world_now=source_world_now,
        )

    def list_entries(self) -> list[PoolEntry]:
        """Return all registered pool entries in deterministic insertion order."""
        return list(self._entries.values())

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
                base_pk = base_row.get(pk_col)
                if isinstance(base_pk, int):
                    base_row[pk_col] = 90000 + (seed % 9000)
                else:
                    base_row[pk_col] = f"DCY-{abs(seed) % 9000 + 100}"
                if tbl.owner_column:
                    base_row[tbl.owner_column] = target_world.owner_profile.email
                for text_col in ("title", "subject", "summary", "name", "label"):
                    if text_col in base_row and isinstance(base_row[text_col], str):
                        base_row[text_col] = f"[Archive] {base_row[text_col]}"
                        break
                if base_row[pk_col] not in {r.get(pk_col) for r in tbl.seed_rows}:
                    tbl.seed_rows.append(base_row)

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
