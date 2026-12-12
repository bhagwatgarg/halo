"""Clean 1-pass WorldIR generation, Faker row hydration, Page-2+ shuffling, and distractor AppPool."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST, validate_world_ir
from projects.appworld_ul.compiler.schema import (
    ALL_API_MESSINESS,
    ALL_ERROR_DIALECTS,
    ALL_RESPONSE_DIALECTS,
    AppIR,
    BlobStoreSpec,
    ColumnIR,
    EndpointIR,
    OwnerProfileIR,
    StateMachineIR,
    TableIR,
    WorldIR,
)
from projects.appworld_ul.compiler.schema_helpers import (
    contains_purpose_leak,
    humanize_identifier,
    is_person_label_col,
    parse_foreign_key_ref,
    parse_iso_datetime,
)
from projects.appworld_ul.datagen.personas import (
    PERSONAL_DOMAIN_CATS,
    PersonaProfile,
    fake_email,
    fake_org_identity,
    fake_person_name,
    is_safe_synthetic_text,
    sample_app_dialect_overrides,
    sample_distractor_count,
    sample_native_app_count,
    sample_persona,
)
from projects.appworld_ul.llm.client import ChatClient

DEFAULT_DOMAINS_PATH = Path(__file__).resolve().parents[1] / "compiler" / "data" / "synthetic_domains.json"
_PROSE_COL_HINT = frozenset("body content note notes message comment description memo details remarks instructions agenda reason landmark directions overview feedback".split())
_METRIC_COL_HINT = frozenset("amount total subtotal price cost fee balance limit budget stock qty quantity hours points count score".split())
_GROUP_COL_HINT = frozenset("category tag tags department tier region bay zone queue location folder channel team".split())
_CODE_COL_HINT = frozenset("code sku serial plate shelf bin bay lot ref number num badge".split())
_ORG_COL_HINT = frozenset("vendor supplier org organization company clinic shelter home studio facility branch".split())
_NATURAL_QUALIFIERS = (
    "North", "South", "East", "West", "Harbor", "Hillside", "Lakeside", "Parkview",
    "Riverside", "Oakwood", "Cedar", "Maple", "Pine", "Summit", "Valley", "Meadow",
    "Spring", "Summer", "Autumn", "Winter", "Morning", "Evening", "Weekend", "Midday",
)
_HIST_DT_HINTS = ("created", "updated", "sent")
_FWD_DT_HINTS = ("scheduled", "due", "expires", "valid_until", "starts_at", "ends_at", "delivered")


_TITLE_COL_HINT = frozenset("title subject headline summary label name item product dish song track album event trip".split())


def _distinct_natural_label(
    base: str,
    col_name: str,
    idx: int,
    seed: int,
    locale: str,
    existing: set[str],
    record_titles: Sequence[str] = (),
) -> str:
    """Produce a realistic non-duplicated string value using ONLY variations of that column's own seed value."""
    del record_titles  # Never leak global world_lexicon titles into unrelated columns.
    low = col_name.lower()
    words = set(humanize_identifier(col_name).split())
    if words & _ORG_COL_HINT:
        for off in range(12):
            org, _ = fake_org_identity(seed + idx * 31 + off * 17, locale=locale)
            if org.lower() not in existing:
                return org
    if m := re.fullmatch(r"(.+?[-_])(\d+)", base.strip()):
        prefix, digits = m.groups()
        num = int(digits) + idx + 1
        while (cand := f"{prefix}{num:0{len(digits)}d}").lower() in existing:
            num += 1
        return cand
    if words & _CODE_COL_HINT:
        stem = re.sub(r"[\s#_-]+\d+$", "", base).strip() or col_name[:3].upper()
        n = idx + 101
        while (cand := f"{stem}-{n}").lower() in existing:
            n += 1
        return cand
    if any(k in low for k in ("name", "owner", "member", "contact", "patron", "foster", "author", "diver", "driver", "client", "patient", "staff", "lead", "assignee")) and not (words & _TITLE_COL_HINT - {"name"}):
        return fake_person_name(seed + idx * 29, locale=locale, existing=existing)
    clean_base = re.sub(r"\s+#\d+$", "", base).strip() or humanize_identifier(col_name).title()
    parts = clean_base.split()
    tail_noun = parts[-1] if len(parts) >= 2 and len(parts[-1]) >= 3 and not parts[-1].isdigit() else clean_base
    for q_off in range(len(_NATURAL_QUALIFIERS)):
        qual = _NATURAL_QUALIFIERS[(idx + q_off + abs(seed)) % len(_NATURAL_QUALIFIERS)]
        cand = f"{qual} {tail_noun}" if len(parts) >= 2 else f"{qual} {clean_base}"
        if cand.lower() not in existing:
            return cand
    return f"{_NATURAL_QUALIFIERS[idx % len(_NATURAL_QUALIFIERS)]} {tail_noun} {chr(65 + (idx % 26))}{chr(65 + ((idx // 26) % 26))}"


def _normalize_row_chronology(tbl: TableIR, row: dict[str, Any], world_now_dt: datetime) -> None:
    """Enforce created_at <= updated_at <= world_now and updated_at <= forward schedule/due/expiry timestamps."""
    parsed: dict[str, datetime] = {}
    for col in tbl.columns:
        if col.col_type == "datetime" and (dt := parse_iso_datetime(row.get(col.name), default_tz=world_now_dt.tzinfo)):
            parsed[col.name] = dt
    if not parsed:
        return

    changed: set[str] = set()
    hist_cap = world_now_dt - timedelta(minutes=15)
    for cname, dt in list(parsed.items()):
        low = cname.lower()
        if any(h in low for h in _HIST_DT_HINTS) and dt > world_now_dt:
            parsed[cname] = hist_cap - (timedelta(minutes=45) if "created" in low else timedelta(0))
            changed.add(cname)

    if "created_at" in parsed and "updated_at" in parsed and parsed["created_at"] > parsed["updated_at"]:
        parsed["created_at"] = parsed["updated_at"] - timedelta(hours=1)
        changed.add("created_at")

    if "scheduled_at" in parsed and "delivered_at" in parsed and parsed["scheduled_at"] > parsed["delivered_at"]:
        parsed["delivered_at"] = parsed["scheduled_at"] + timedelta(hours=2)
        changed.add("delivered_at")
    if "starts_at" in parsed and "ends_at" in parsed and parsed["starts_at"] > parsed["ends_at"]:
        parsed["ends_at"] = parsed["starts_at"] + timedelta(hours=2)
        changed.add("ends_at")

    for cname, dt in list(parsed.items()):
        low = cname.lower()
        if any(h in low for h in _HIST_DT_HINTS):
            continue
        if any(h in low for h in _FWD_DT_HINTS):
            if "updated_at" in parsed and dt < parsed["updated_at"]:
                parsed["updated_at"] = dt
                changed.add("updated_at")
            if "created_at" in parsed and dt < parsed["created_at"]:
                parsed["created_at"] = dt
                changed.add("created_at")

    if "created_at" in parsed and "updated_at" in parsed and parsed["created_at"] > parsed["updated_at"]:
        parsed["created_at"] = parsed["updated_at"]
        changed.add("created_at")

    for cname in changed:
        row[cname] = parsed[cname].isoformat()

_WORLD_SYSTEM_PROMPT = (
    "You are WorldGen for a synthetic multi-app tool-use benchmark. Output ONE valid JSON object matching WorldIR.\n"
    "Required top-level fields: schema_version ('v2'), world_id, domain, domain_tags, world_now, owner_profile, "
    "response_dialect, error_dialect, api_messiness, page_size, naming_style ('snake_case'|'camelCase'), "
    "id_style ('prefixed'|'numeric'|'slug'), apps (EXACTLY {target_num_apps} domain-authentic apps), "
    "world_lexicon ({record_titles: [6-10 varied realistic domain-native record titles], row_modifiers: [], qualifier_pairs: [], missing_capabilities: [1-2 AFFIRMATIVE concrete feature requests NOT supported by any API, e.g. 'automated PDF invoice export', 'SMS push reminders' — NEVER starting with 'no ', 'no built-in ', 'not ', 'cannot ', 'without ', or 'missing ']}), persona_card.\n"
    "AppIR: {name, description, domain_tags, requires_login (bool), tables (1-2 tables/app), state_machines, endpoints}. "
    "Omit per-app dialect fields; NEVER emit an 'optional' key.\n"
    "TableIR: {name, primary_key, columns (4-6 concise columns; MUST include owner_column if non-null, and every prose_embedded_field), "
    "owner_column ('owner_email' or null), prose_columns, prose_embedded_fields, prose_target_column, seed_rows (2-3 distinct, concise, natural rows)}.\n"
    "ColumnIR: {name, col_type ('str'|'int'|'float'|'bool'|'datetime'|'enum'), nullable (bool), "
    "enum_values ([] unless enum), foreign_key (null or 'table.col'|'app.table.col'), default}.\n"
    "StateMachineIR: {name, table, status_column, states, initial_states, terminal_states, "
    "transitions: [{from_state, to_state, action_name, allow_self_loop: false, guards: [], delta: [], also_update: [], emit_row: [], idempotent: false}]}.\n"
    "EndpointIR: {name, kind ('login'|'list_paginated'|'search'|'get_by_id'|'aggregate_compute'|'create'|'update'|'delete'|'state_transition'|'collection_membership'|'blob_store'), "
    "description, table ('' ONLY for login), requires_auth, date_column, filterable_columns, search_columns, "
    "required_fields, optional_fields, writable_fields, validators: [], state_machine, action_name, "
    "membership_spec (null or {table, action:'list'|'add'|'remove', container_fk, member_fk}; join table MUST have its own dedicated primary_key like 'link_id'/'membership_id' PLUS two distinct non-PK columns for container_fk and member_fk — neither may equal table.primary_key), "
    "blob_spec (null or {table, action:'list_path'|'read'|'write'|'delete', path_column, content_column})}.\n"
    "Strict invariants:\n"
    "1. Copy world_persona.owner_profile, world_persona.world_now, and world_persona.persona_card verbatim.\n"
    "2. Every table has >= 2 seed_rows; every StateMachine table has >= 2 rows in initial_states and EVERY terminal state with no outgoing edges listed in terminal_states.\n"
    "3. Emit ONE generic 'state_transition' endpoint (action_name=null, state_machine='<sm>') per StateMachineIR.\n"
    "4. NEVER expose status_column in update.writable_fields or create required/optional/writable_fields.\n"
    "5. Keep all historical dates (created_at, updated_at, sent_at) <= world_now, created_at <= updated_at <= scheduled_at. "
    "If require_temporal_columns is true, include a future datetime column (e.g. scheduled_at/due_at) with >= 1 future seed row (> world_now) and an update endpoint.\n"
    "6. If require_container_endpoint is true, include a dedicated blob_store table (list_path/read/write endpoints) OR a 2-FK collection_membership join table with a dedicated primary_key (e.g. link_id/membership_id) PLUS two distinct non-PK FK columns for container_fk and member_fk (neither equal to primary_key; list_paginated + add/remove endpoints).\n"
    "6b. If require_blob_store is true, include a dedicated blob_store table with path and content string columns plus list_path, read, and write blob_store endpoints (collection_membership alone does not satisfy require_blob_store).\n"
    "7. If require_prose_embedded is true, include 1 note/comment table with BOTH a read endpoint ('list_paginated', 'search', or 'get_by_id') AND an 'update' or 'state_transition' endpoint, prose_columns=['body'], prose_target_column='body', "
    "prose_embedded_fields=[1-2 hidden column names], and write COMPLETE natural domain prose directly in seed_rows['body'] that already contains those hidden field values (NEVER output '<FILL_PROSE>' or '<FILL_BG_PROSE>'); "
    "when target_num_apps >= 2, also naturally reference real primary-key identifiers from another app's seed rows inside several prose rows so cross-app prose-clue discovery is grounded in DB state.\n"
    "8. Every primary domain table (non-join/non-blob) MUST have a string label column AND a non-negative numeric metric column.\n"
    "8b. If require_delete_endpoint is true, give at least one primary domain table a 'delete' endpoint (the user can remove one of its records).\n"
    "9. NEVER use names in banned_names or synthetic markers like 'decoy', 'dummy', 'auto-generated', or '-alt1'.\n"
    "10. Include 1-2 plausible sibling/near-clashing domain endpoints on primary apps (e.g., 'search' alongside 'list_paginated', "
    "'update' alongside 'state_transition' or 'delete', 'get_by_id' alongside 'list_paginated') with distinct clear descriptions "
    "so an agent calling search_api_docs gets 2-3 plausible hits and must inspect show_api_doc to pick the right one."
)


def build_world_system_prompt(target_num_apps: int, *, strict_contract: bool = False) -> str:
    """Return the compact WorldGen system prompt tuned for ``target_num_apps`` (fast 2-3 seed rows)."""
    prompt = _WORLD_SYSTEM_PROMPT.replace("{target_num_apps}", str(target_num_apps))
    if strict_contract:
        prompt += (
            "\n11. STRICT CONTRACT: set requires_login=true and include a 'login' endpoint (kind='login', table='', requires_auth=false) "
            "on at least 80% of native apps, with requires_auth=true on their non-login endpoints; you may set AppIR.login_identifier "
            "to 'email' or 'phone_number'. On primary domain tables with quantitative/temporal columns, pair a 'get_by_id' endpoint "
            "with a normalized 'list_paginated' endpoint whose summary_fields keep core id/label/status/FK columns while detail metrics "
            "and timestamps are returned only by get_by_id."
        )
    return prompt


def get_domains(
    split: str = "train",
    path: Path | str = DEFAULT_DOMAINS_PATH,
    *,
    everyday_only: bool = True,
) -> list[dict[str, Any]]:
    """Load non-AppWorld domain seeds, by default only those in a personal (everyday-life) category."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = list(data.get("heldout_eval") or data.get("heldout") or []) if split == "heldout" else list(data.get("train") or [])
    if not everyday_only or split == "heldout":
        return raw
    filtered = [d for d in raw if str(d.get("category") or "") in PERSONAL_DOMAIN_CATS]
    return filtered or raw


def _clean_fill_markers(world: WorldIR) -> WorldIR:
    """Strip any stray template markers if an LLM emitted one despite instructions."""
    copied = world.model_copy(deep=True)
    for app in copied.apps:
        for tbl in app.tables:
            for idx, row in enumerate(tbl.seed_rows):
                for col_n, val in list(row.items()):
                    if isinstance(val, str) and ("<FILL_PROSE>" in val or "<FILL_BG_PROSE>" in val):
                        cleaned = val.replace("<FILL_PROSE>", "").replace("<FILL_BG_PROSE>", "").strip()
                        row[col_n] = cleaned or f"{humanize_identifier(tbl.name)} memo {idx + 1}."
    return copied


def _singularize_entity_noun(phrase: str) -> str:
    words = [w for w in phrase.strip().split() if w]
    if not words:
        return "record"
    last = words[-1].lower()
    if last.endswith("ies") and len(last) > 4:
        words[-1] = last[:-3] + "y"
    elif re.search(r"(?:ch|sh|x|s|z)es$", last) and len(last) > 4:
        words[-1] = last[:-2]
    elif last.endswith("s") and not last.endswith("ss") and len(last) > 2:
        words[-1] = last[:-1]
    return " ".join(words)


_ANCHOR_STOPWORDS = frozenset({
    "id", "ids", "key", "ref", "code", "num", "number", "no",
    "item", "items", "record", "records", "entry", "entries", "row", "rows",
    "for", "the", "and", "app", "note", "notes",
})


def _entity_anchor_stems(table_name: str, col_name: str, app_name: str = "") -> set[str]:
    """Extract lowercase entity anchor stems (>=3 chars, non-stopword) from table/column/app names."""
    stems: set[str] = set()
    sources = [
        humanize_identifier(table_name),
        _singularize_entity_noun(humanize_identifier(table_name)),
        humanize_identifier(col_name),
    ]
    if app_name:
        sources.append(humanize_identifier(app_name))
    for src in sources:
        for tok in re.findall(r"[a-z]{3,}", src.lower()):
            if tok not in _ANCHOR_STOPWORDS:
                stems.add(tok)
    return stems


def _word_matches_anchor(word: str, anchor_stems: set[str]) -> bool:
    """Return True if word (or its singular/prefix >=4 chars) matches an entity anchor stem."""
    w = word.lower().strip()
    if not w:
        return False
    sing = _singularize_entity_noun(w)
    if w in anchor_stems or sing in anchor_stems:
        return True
    for form in (w, sing):
        if len(form) >= 4 and any(len(st) >= 4 and (form.startswith(st) or st.startswith(form)) for st in anchor_stems):
            return True
    return False


def _prose_contains_token(text: str, token: str) -> bool:
    if not text or not token:
        return False
    return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", text))


def _prose_has_anchored_token(text: str, token: str, anchor_stems: set[str]) -> bool:
    """Match token in prose; bare digits must be preceded within 40 chars by a matching entity anchor."""
    if not text or not token:
        return False
    for m in re.finditer(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", text):
        if not token.isdigit():
            return True
        window = text[max(0, m.start() - 40) : m.start()].lower()
        if any(_word_matches_anchor(w, anchor_stems) for w in re.findall(r"[a-z]{3,}", window)):
            return True
    return False


def _hydrate_cross_app_prose_clues(world: WorldIR, rng: random.Random) -> None:
    """Ground cross-app prose clues in real target PKs when a multi-app world has a readable prose table."""
    if len(world.apps) < 2:
        return
    hub_candidates: list[tuple[int, AppIR, TableIR, str]] = []
    target_candidates: list[tuple[int, AppIR, TableIR]] = []
    for app in world.apps:
        read_tbls = {ep.table for ep in app.endpoints if ep.table and ep.kind in ("list_paginated", "search")}
        mut_tbls = {
            ep.table
            for ep in app.endpoints
            if ep.table and ep.kind in ("update", "state_transition", "delete", "create")
        }
        for tbl in app.tables:
            if tbl.name not in read_tbls or not tbl.seed_rows:
                continue
            col_names = {c.name for c in tbl.columns}
            p_col = tbl.prose_target_column if (tbl.prose_target_column in col_names) else (
                tbl.prose_columns[0] if (tbl.prose_columns and tbl.prose_columns[0] in col_names) else next(
                    (
                        c.name
                        for c in tbl.columns
                        if c.col_type == "str" and set(humanize_identifier(c.name).split()) & _PROSE_COL_HINT
                    ),
                    None,
                )
            )
            if p_col is not None:
                prio = 0 if (tbl.prose_columns or tbl.prose_target_column) else 1
                hub_candidates.append((prio, app, tbl, p_col))
            if len(tbl.seed_rows) >= 3:
                t_prio = 0 if tbl.name in mut_tbls else 1
                target_candidates.append((t_prio, app, tbl))

    if not hub_candidates or not target_candidates:
        return

    # Skip hydration if any cross-app prose hub already grounds >= 2 target PKs naturally.
    for _, h_app, h_tbl, p_col in hub_candidates:
        for _, t_app, t_tbl in target_candidates:
            if h_app.name == t_app.name:
                continue
            t_pks = [str(r.get(t_tbl.primary_key, "")).strip() for r in t_tbl.seed_rows]
            t_pks = [p for p in t_pks if len(p) >= 2 or p.isdigit()]
            stems = _entity_anchor_stems(t_tbl.name, t_tbl.primary_key, t_app.name)
            hits = sum(
                1
                for row in h_tbl.seed_rows
                if any(_prose_has_anchored_token(str(row.get(p_col) or ""), pk, stems) for pk in t_pks)
            )
            if hits >= 2:
                return

    hub_candidates.sort(key=lambda x: (x[0], x[1].name, x[2].name))
    target_candidates.sort(key=lambda x: (x[0], x[1].name, x[2].name))
    chosen: tuple[AppIR, TableIR, str, AppIR, TableIR] | None = None
    for _, h_app, h_tbl, p_col in hub_candidates:
        for _, t_app, t_tbl in target_candidates:
            if h_app.name != t_app.name:
                chosen = (h_app, h_tbl, p_col, t_app, t_tbl)
                break
        if chosen is not None:
            break
    if chosen is None:
        return

    _h_app, h_tbl, p_col, t_app, t_tbl = chosen
    cue_cols = [
        c.name
        for c in h_tbl.columns
        if c.col_type == "str"
        and c.name not in {h_tbl.primary_key, p_col, h_tbl.owner_column or ""}
        and not c.foreign_key
    ]
    def _has_unique_cue(row: dict[str, Any]) -> int:
        for cn in cue_cols:
            v = str(row.get(cn) or "").strip()
            if len(v) >= 3 and sum(1 for r in h_tbl.seed_rows if str(r.get(cn) or "").strip().lower() == v.lower()) == 1:
                return 0
        return 1

    hub_indices = sorted(range(len(h_tbl.seed_rows)), key=lambda i: (_has_unique_cue(h_tbl.seed_rows[i]), i))
    sm = next((s for s in t_app.state_machines if s.table == t_tbl.name), None)
    term_states = set(sm.terminal_states) if sm else set()
    init_states = set(sm.initial_states) if sm else set()
    tgt_rows_ordered = sorted(
        t_tbl.seed_rows,
        key=lambda r: (
            0 if (sm and r.get(sm.status_column) in init_states) else (1 if (not sm or r.get(sm.status_column) not in term_states) else 2),
            str(r.get(t_tbl.primary_key, "")),
        ),
    )
    entity_sing = _singularize_entity_noun(humanize_identifier(t_tbl.name))
    n_ground = min(4, len(hub_indices), len(tgt_rows_ordered))
    # Mix early and late rows so clues cover both page 1 and page 2+.
    if len(tgt_rows_ordered) > n_ground:
        step = max(1, len(tgt_rows_ordered) // n_ground)
        picked_targets = [tgt_rows_ordered[(i * step) % len(tgt_rows_ordered)] for i in range(n_ground)]
    else:
        picked_targets = tgt_rows_ordered[:n_ground]
    rng.shuffle(picked_targets)
    target_stems = _entity_anchor_stems(t_tbl.name, t_tbl.primary_key, t_app.name)
    for idx_pos, t_row in zip(hub_indices[:n_ground], picked_targets, strict=True):
        h_row = h_tbl.seed_rows[idx_pos]
        pk_val = t_row.get(t_tbl.primary_key)
        pk_str = str(pk_val).strip()
        if not pk_str:
            continue
        cur_txt = str(h_row.get(p_col) or "").strip()
        if _prose_has_anchored_token(cur_txt, pk_str, target_stems):
            continue
        is_int_pk = (isinstance(pk_val, int) and not isinstance(pk_val, bool)) or pk_str.isdigit()
        ref_clause = f"Follow-up regarding {entity_sing} {'#' if is_int_pk else ''}{pk_str}."
        h_row[p_col] = f"{cur_txt.rstrip('. ')}. {ref_clause}" if cur_txt else ref_clause


def _hydrate_prose_fields(tbl: TableIR, row: dict[str, Any], idx: int) -> None:
    if not tbl.prose_embedded_fields:
        return
    target_col = tbl.prose_target_column or (tbl.prose_columns[0] if tbl.prose_columns else None)
    if not target_col:
        return
    base = str(row.get(target_col) or "").replace("<FILL_PROSE>", "").replace("<FILL_BG_PROSE>", "").strip()
    extras = [
        f"{humanize_identifier(ef)}: {row[ef]}"
        for ef in tbl.prose_embedded_fields
        if row.get(ef) not in (None, "") and str(row[ef]) not in base
    ]
    if extras:
        prefix = base.rstrip(". ")
        joined = "; ".join(extras)
        row[target_col] = f"{prefix}. {joined}." if prefix else f"Record note: {joined}."
    elif not base:
        row[target_col] = f"Operational memo #{idx + 1} for {humanize_identifier(tbl.name)}."


def _next_pk(tbl: TableIR, existing: set[Any], idx: int, *, opaque_seed: str | None = None) -> Any:
    pk_col = next(c for c in tbl.columns if c.name == tbl.primary_key)
    if pk_col.col_type == "int":
        cand = max((int(v) for v in existing if isinstance(v, int) and not isinstance(v, bool)), default=100) + 1
        while cand in existing:
            cand += 1
        return cand
    if opaque_seed is not None:
        nonce = 0
        while True:
            cand = hashlib.sha256(f"{opaque_seed}:{idx}:{nonce}".encode()).hexdigest()[:16]
            if cand not in existing:
                return cand
            nonce += 1
    strs = [str(v) for v in existing if v not in (None, "")]
    sample = strs[0] if strs else f"{tbl.name[:3].upper()}-100"
    if m := re.fullmatch(r"(.+?[-_]|[A-Za-z]*)(\d+)", sample):
        prefix, digits = m.groups()
        width = len(digits)
        num = max((int(re.search(r"(\d+)$", s).group(1)) for s in strs if re.search(r"(\d+)$", s)), default=int(digits)) + 1
        while (cand := f"{prefix}{num:0{width}d}") in existing:
            num += 1
        return cand
    stem = re.sub(r"-\d+$", "", sample)
    n = len(existing) + idx + 1
    while (cand := f"{stem}-{n}") in existing:
        n += 1
    return cand


def _table_dependencies(world: WorldIR) -> list[tuple[str, str]]:
    """Topologically order ``(app, table)`` pairs so FK parents expand before children."""
    nodes = [(a.name, t.name) for a in world.apps for t in a.tables]
    deps: dict[tuple[str, str], set[tuple[str, str]]] = {n: set() for n in nodes}
    for app in world.apps:
        for tbl in app.tables:
            for col in tbl.columns:
                if col.foreign_key:
                    ta, tt, _ = parse_foreign_key_ref(col.foreign_key, app.name)
                    if (ta, tt) in deps and (ta, tt) != (app.name, tbl.name):
                        deps[(app.name, tbl.name)].add((ta, tt))
    ordered: list[tuple[str, str]] = []
    remaining = set(nodes)
    while remaining:
        ready = sorted(n for n in remaining if not (deps[n] & remaining))
        pick = ready[0] if ready else sorted(remaining)[0]
        ordered.append(pick)
        remaining.remove(pick)
    return ordered


def expand_world_rows(
    world_ir: WorldIR,
    *,
    seed: int = 0,
    min_rows: int | None = None,
    max_rows: int | None = None,
    locale: str = "en_US",
    dense_rows: bool = False,
) -> WorldIR:
    """Expand every table in 1 clean Faker pass to distinct rows and shuffle row order for Page-2+ diversity."""
    copied = _clean_fill_markers(world_ir)
    eff_min = (22 if dense_rows else (13 if copied.strict_contract else 8)) if min_rows is None else min_rows
    eff_max = (38 if dense_rows else (18 if copied.strict_contract else 10)) if max_rows is None else max_rows
    rng = random.Random(abs(seed) * 131 + 17)
    world_now_dt = datetime.fromisoformat(copied.world_now)
    table_map = {(a.name, t.name): (a, t) for a in copied.apps for t in a.tables}
    _, email_domain = fake_org_identity(seed + 19, locale=locale)

    unique_cols: dict[tuple[str, str], set[str]] = {}
    lte_pairs: dict[tuple[str, str], list[tuple[str, str]]] = {}
    blob_cols: dict[tuple[str, str], tuple[str, str]] = {}
    hier_blob_tables: set[tuple[str, str]] = set()
    sm_by_tbl: dict[tuple[str, str], StateMachineIR] = {}
    for app in copied.apps:
        for sm in app.state_machines:
            sm_by_tbl[(app.name, sm.table)] = sm
        for ep in app.endpoints:
            if ep.blob_spec:
                blob_cols[(app.name, ep.blob_spec.table)] = (ep.blob_spec.path_column, ep.blob_spec.content_column)
                unique_cols.setdefault((app.name, ep.blob_spec.table), set()).add(ep.blob_spec.path_column)
                if ep.blob_spec.hierarchical:
                    hier_blob_tables.add((app.name, ep.blob_spec.table))
            for v in ep.validators:
                if ep.table and v.kind == "unique_key" and v.field:
                    unique_cols.setdefault((app.name, ep.table), set()).add(v.field)
                elif ep.table and v.kind == "lte_field" and v.field and v.compare_field:
                    lte_pairs.setdefault((app.name, ep.table), []).append((v.field, v.compare_field))

    eff_max = max(eff_min, eff_max)
    pk_remap: dict[tuple[str, str, str], dict[Any, Any]] = {}
    for app_name, tbl_name in _table_dependencies(copied):
        app, tbl = table_map[(app_name, tbl_name)]
        if not tbl.seed_rows:
            continue
        if copied.strict_contract:
            # Remap FK values on seed rows to any already-opaque parent PKs (parents run first in topological order).
            for col in tbl.columns:
                if col.foreign_key:
                    ref_map = pk_remap.get(parse_foreign_key_ref(col.foreign_key, app_name))
                    if ref_map:
                        for row in tbl.seed_rows:
                            if row.get(col.name) in ref_map:
                                row[col.name] = ref_map[row[col.name]]
            pk_col = next(c for c in tbl.columns if c.name == tbl.primary_key)
            if pk_col.col_type == "str":
                remap: dict[Any, Any] = {}
                used_pks: set[Any] = set()
                for s_idx, row in enumerate(tbl.seed_rows):
                    old_pk = row.get(tbl.primary_key)
                    if isinstance(old_pk, str) and re.fullmatch(r"[0-9a-f]{16}", old_pk) and old_pk not in used_pks:
                        used_pks.add(old_pk)
                        continue
                    new_pk = _next_pk(
                        tbl, used_pks, s_idx, opaque_seed=f"{copied.world_id}:{app_name}:{tbl_name}:seed:{seed}"
                    )
                    used_pks.add(new_pk)
                    if old_pk is not None:
                        remap[old_pk] = new_pk
                    row[tbl.primary_key] = new_pk
                if remap:
                    pk_remap[(app_name, tbl_name, tbl.primary_key)] = remap
        is_hier_blob = (app_name, tbl_name) in hier_blob_tables
        if is_hier_blob and min_rows is None and max_rows is None:
            target_count = rng.randint(20, 40)
        else:
            target_count = rng.randint(eff_min, eff_max)
        owner_handle_clean = re.sub(r"[^a-z0-9_]+", "_", str(copied.owner_profile.handle or "user").strip().lower()).strip("_") or "user"
        owner_home = f"/home/{owner_handle_clean}"
        hier_dirs = (
            f"{owner_home}/archive/2025",
            f"{owner_home}/reports/q1",
            f"{owner_home}/inbox/incoming",
            f"{owner_home}/exports/daily",
            owner_home,
        )
        sm = sm_by_tbl.get((app_name, tbl_name))
        ucols = unique_cols.get((app_name, tbl_name), set())
        bpair = blob_cols.get((app_name, tbl_name))
        if is_hier_blob and bpair:
            pcol = bpair[0]
            for s_idx, row in enumerate(tbl.seed_rows):
                cur_p = str(row.get(pcol) or "").strip()
                if not cur_p.startswith(f"{owner_home}/"):
                    fname = cur_p.rsplit("/", 1)[-1] or f"seed_{s_idx + 1:02d}.txt"
                    row[pcol] = f"{hier_dirs[s_idx % len(hier_dirs)]}/{fname}"
        prose_col_set = set(tbl.prose_columns) | ({tbl.prose_target_column} if tbl.prose_target_column else set())
        embedded_col_set = set(tbl.prose_embedded_fields)
        fk_cols = [c.name for c in tbl.columns if c.foreign_key]
        label_col = next(
            (
                c.name
                for c in tbl.columns
                if c.col_type == "str"
                and c.name not in {tbl.primary_key, tbl.owner_column or ""}
                and not c.foreign_key
                and c.name not in prose_col_set
                and (set(humanize_identifier(c.name).split()) & _TITLE_COL_HINT)
            ),
            None,
        ) or next(
            (
                c.name
                for c in tbl.columns
                if c.col_type == "str"
                and c.name not in {tbl.primary_key, tbl.owner_column or ""}
                and not c.foreign_key
                and c.name not in prose_col_set
                and not (set(humanize_identifier(c.name).split()) & _PROSE_COL_HINT)
            ),
            None,
        )
        existing_pks = {r[tbl.primary_key] for r in tbl.seed_rows}
        existing_vals: dict[str, set[str]] = {
            c.name: {str(r.get(c.name, "")).lower() for r in tbl.seed_rows if r.get(c.name) not in (None, "")}
            for c in tbl.columns
        }
        seen_fk_labels: set[tuple[Any, ...]] = set()
        if fk_cols and label_col:
            for r in tbl.seed_rows:
                seen_fk_labels.add((*(r.get(fc) for fc in fk_cols), str(r.get(label_col) or "").strip().lower()))
        for row in tbl.seed_rows:
            _hydrate_prose_fields(tbl, row, 0)
            _normalize_row_chronology(tbl, row, world_now_dt)

        owned_fks: list[tuple[str, TableIR, str]] = []
        if tbl.owner_column:
            for col in tbl.columns:
                if col.foreign_key:
                    ta, tt, tc = parse_foreign_key_ref(col.foreign_key, app_name)
                    ref_pair = table_map.get((ta, tt))
                    if ref_pair and ref_pair[1].owner_column and ref_pair[1].seed_rows:
                        owned_fks.append((col.name, ref_pair[1], tc))

        # Sync existing seed rows so child owner_column always agrees with linked parent owner_column(s).
        if tbl.owner_column and owned_fks:
            owner_email = copied.owner_profile.email
            for row in tbl.seed_rows:
                parent_owners: list[str] = []
                for fk_col, ref_tbl, tc in owned_fks:
                    val = row.get(fk_col)
                    parent_row = next((pr for pr in ref_tbl.seed_rows if pr.get(tc) == val), None)
                    if parent_row is not None and parent_row.get(ref_tbl.owner_column):
                        parent_owners.append(str(parent_row[ref_tbl.owner_column]))
                if not parent_owners:
                    continue
                target_owner = owner_email if (
                    row.get(tbl.owner_column) == owner_email
                    and all(any(pr.get(rt.owner_column) == owner_email for pr in rt.seed_rows) for _, rt, _ in owned_fks)
                ) else parent_owners[0]
                row[tbl.owner_column] = target_owner
                for fk_col, ref_tbl, tc in owned_fks:
                    val = row.get(fk_col)
                    parent_row = next((pr for pr in ref_tbl.seed_rows if pr.get(tc) == val), None)
                    if parent_row is None or str(parent_row.get(ref_tbl.owner_column)) != target_owner:
                        matching_parents = [pr for pr in ref_tbl.seed_rows if str(pr.get(ref_tbl.owner_column)) == target_owner]
                        if matching_parents:
                            row[fk_col] = matching_parents[0][tc]

        base_rows = list(tbl.seed_rows)
        col_seed_pools: dict[str, list[str]] = {
            c.name: [str(r.get(c.name)).strip() for r in base_rows if r.get(c.name) not in (None, "")]
            for c in tbl.columns
            if c.col_type == "str"
        }
        while len(tbl.seed_rows) < target_count:
            idx = len(tbl.seed_rows)
            template = dict(base_rows[idx % len(base_rows)])
            template[tbl.primary_key] = _next_pk(
                tbl,
                existing_pks,
                idx,
                opaque_seed=f"{copied.world_id}:{app_name}:{tbl_name}:{seed}" if copied.strict_contract else None,
            )
            existing_pks.add(template[tbl.primary_key])

            if dense_rows:
                bucket = idx % 3
                if bucket == 0:
                    created_dt = world_now_dt - timedelta(hours=rng.randint(2, 40))
                elif bucket == 1:
                    created_dt = world_now_dt - timedelta(days=rng.randint(7, 28), hours=rng.randint(1, 12))
                else:
                    created_dt = world_now_dt - timedelta(days=rng.randint(365, 440), hours=rng.randint(1, 12))
            else:
                created_dt = world_now_dt - timedelta(days=rng.randint(5, 40), hours=rng.randint(1, 12))
            updated_dt = min(world_now_dt - timedelta(minutes=15), created_dt + timedelta(hours=rng.randint(1, 12)))
            sched_dt = (
                world_now_dt + timedelta(days=rng.randint(2, 25))
                if idx % 2 == 0
                else min(world_now_dt - timedelta(minutes=5), updated_dt + timedelta(hours=rng.randint(1, 36)))
            )

            # Pick a single consistent owner across all owned FK parents (preferring world owner_profile.email).
            row_owner = copied.owner_profile.email
            if tbl.owner_column and owned_fks and not all(
                any(pr.get(rt.owner_column) == row_owner for pr in rt.seed_rows) for _, rt, _ in owned_fks
            ):
                owner_sets = [
                    {str(pr.get(rt.owner_column)) for pr in rt.seed_rows if pr.get(rt.owner_column)}
                    for _, rt, _ in owned_fks
                ]
                common = set.intersection(*owner_sets) if owner_sets else set()
                if common:
                    row_owner = sorted(common)[idx % len(common)]
                elif owner_sets and owner_sets[0]:
                    row_owner = sorted(owner_sets[0])[idx % len(owner_sets[0])]

            for col in tbl.columns:
                if col.name == tbl.primary_key:
                    continue
                if col.name == tbl.owner_column:
                    template[col.name] = row_owner
                elif col.foreign_key:
                    ta, tt, tc = parse_foreign_key_ref(col.foreign_key, app_name)
                    ref_pair = table_map.get((ta, tt))
                    if ref_pair and ref_pair[1].seed_rows:
                        ref_tbl = ref_pair[1]
                        ref_rows = ref_tbl.seed_rows
                        if tbl.owner_column and ref_tbl.owner_column:
                            same_owner_rows = [r for r in ref_rows if str(r.get(ref_tbl.owner_column)) == str(row_owner)]
                            if same_owner_rows:
                                ref_rows = same_owner_rows
                            else:
                                picked_p = ref_rows[(idx + rng.randint(0, len(ref_rows) - 1)) % len(ref_rows)]
                                template[col.name] = picked_p[tc]
                                if picked_p.get(ref_tbl.owner_column):
                                    row_owner = str(picked_p[ref_tbl.owner_column])
                                    template[tbl.owner_column] = row_owner
                                continue
                        template[col.name] = ref_rows[(idx + rng.randint(0, len(ref_rows) - 1)) % len(ref_rows)][tc]
                elif sm is not None and col.name == sm.status_column:
                    init_set = set(sm.initial_states)
                    term_set = set(sm.terminal_states)
                    inter_states = [
                        tr.from_state
                        for tr in sm.transitions
                        if tr.from_state != tr.to_state and tr.from_state not in init_set and tr.from_state not in term_set
                    ]
                    inter_states = list(dict.fromkeys(inter_states))
                    if inter_states and idx % 4 == 1:
                        pool = inter_states
                    elif sm.terminal_states and idx % 4 == 3:
                        pool = sm.terminal_states
                    else:
                        pool = sm.initial_states or list(sm.states)
                    template[col.name] = pool[idx % len(pool)]
                elif col.col_type == "datetime":
                    low = col.name.lower()
                    if "created" in low or "sent" in low:
                        template[col.name] = created_dt.isoformat()
                    elif "updated" in low:
                        template[col.name] = updated_dt.isoformat()
                    elif "delivered" in low:
                        template[col.name] = (sched_dt + timedelta(hours=2)).isoformat()
                    elif dense_rows and not any(h in low for h in _FWD_DT_HINTS):
                        template[col.name] = created_dt.isoformat()
                    else:
                        template[col.name] = sched_dt.isoformat()
                elif col.col_type == "enum" and col.enum_values:
                    template[col.name] = col.enum_values[(idx + rng.randrange(len(col.enum_values))) % len(col.enum_values)]
                elif col.col_type in ("int", "float"):
                    cur = template.get(col.name)
                    base_num = float(cur) if isinstance(cur, (int, float)) and not isinstance(cur, bool) else 10.0
                    scaled = max(1.0, base_num * rng.uniform(0.65, 1.45))
                    template[col.name] = int(round(scaled)) if col.col_type == "int" else round(scaled, 2)
                elif col.col_type == "bool":
                    template[col.name] = bool((idx + rng.randint(0, 1)) % 2 == 0)
                elif col.col_type == "str":
                    low = col.name.lower()
                    col_words = set(humanize_identifier(col.name).split())
                    if bpair and col.name == bpair[0]:
                        if is_hier_blob:
                            dprefix = hier_dirs[idx % len(hier_dirs)]
                            cand_p = f"{dprefix}/entry_{idx + 1:03d}.txt"
                            while cand_p.lower() in existing_vals[col.name]:
                                cand_p = f"{dprefix}/entry_{idx + 100:03d}.txt"
                        else:
                            base_p = str(template.get(col.name) or "/docs/item.txt")
                            cand_p = re.sub(r"(\.[A-Za-z0-9]+)?$", f"-{idx + 1}\\1", base_p, count=1)
                            while cand_p.lower() in existing_vals[col.name]:
                                cand_p = f"/docs/item-{idx + 10}.txt"
                        template[col.name] = cand_p
                    elif "email" in low:
                        person = fake_person_name(seed + idx * 17, locale=locale)
                        template[col.name] = fake_email(person, email_domain)
                    elif is_person_label_col(col.name, tbl_name):
                        template[col.name] = fake_person_name(seed + idx * 23, locale=locale, existing=existing_vals[col.name])
                    elif col.name in prose_col_set or (col_words & _PROSE_COL_HINT):
                        template[col.name] = f"Routine {humanize_identifier(tbl.name)} entry {template[tbl.primary_key]}."
                    elif col.name in embedded_col_set:
                        base_s = str(template.get(col.name) or humanize_identifier(col.name).title()).strip()
                        template[col.name] = _distinct_natural_label(
                            base_s, col.name, idx, seed + 41, locale, existing_vals[col.name]
                        )
                    elif (col_words & _TITLE_COL_HINT) or col.name in ucols:
                        seed_pool = col_seed_pools.get(col.name, [])
                        base_s = str(template.get(col.name) or (seed_pool[idx % len(seed_pool)] if seed_pool else humanize_identifier(tbl.name))).strip()
                        template[col.name] = (
                            _distinct_natural_label(
                                base_s,
                                col.name,
                                idx,
                                seed,
                                locale,
                                existing_vals[col.name],
                            )
                            if base_s.lower() in existing_vals[col.name]
                            else base_s
                        )
                    elif col_words & _GROUP_COL_HINT:
                        seed_pool = [r.get(col.name) for r in base_rows if r.get(col.name)]
                        if seed_pool:
                            template[col.name] = seed_pool[idx % len(seed_pool)]
                    elif not (col_words & _METRIC_COL_HINT):
                        seed_pool = col_seed_pools.get(col.name, [])
                        if seed_pool:
                            template[col.name] = seed_pool[idx % len(seed_pool)]
                    existing_vals[col.name].add(str(template.get(col.name) or "").lower())

            if fk_cols and label_col:
                pair_key = (*(template.get(fc) for fc in fk_cols), str(template.get(label_col) or "").strip().lower())
                if pair_key in seen_fk_labels:
                    cur_lbl = str(template.get(label_col) or humanize_identifier(label_col).title()).strip()
                    new_lbl = _distinct_natural_label(cur_lbl, label_col, idx + 7, seed + 53, locale, existing_vals[label_col])
                    template[label_col] = new_lbl
                    existing_vals[label_col].add(new_lbl.lower())
                    pair_key = (*(template.get(fc) for fc in fk_cols), new_lbl.lower())
                seen_fk_labels.add(pair_key)

            for left_f, right_f in lte_pairs.get((app_name, tbl_name), ()):
                lv, rv = template.get(left_f), template.get(right_f)
                if isinstance(lv, (int, float)) and isinstance(rv, (int, float)) and lv > rv:
                    template[left_f] = int(rv) if isinstance(lv, int) else round(float(rv) * 0.8, 2)

            _hydrate_prose_fields(tbl, template, idx)
            _normalize_row_chronology(tbl, template, world_now_dt)
            tbl.seed_rows.append(template)

        if copied.strict_contract:
            # Match CompiledWorld._fetch_rows ORDER BY pk ASC so WORLD CONTEXT, verification, and runtime pages agree.
            tbl.seed_rows.sort(
                key=(lambda r, pk=tbl.primary_key: int(r[pk]))
                if pk_col.col_type == "int"
                else (lambda r, pk=tbl.primary_key: str(r[pk]))
            )
        else:
            # Deterministically shuffle row order so target records also appear on Page 2+.
            page_sz = app.page_size if app.page_size is not None else copied.page_size
            if len(tbl.seed_rows) > page_sz:
                rng.shuffle(tbl.seed_rows)
    if pk_remap:
        # Second pass catches self-referential FKs and mutual FK cycles whose targets remapped after the child ran.
        for app in copied.apps:
            for tbl in app.tables:
                for col in tbl.columns:
                    if col.foreign_key:
                        ref_map = pk_remap.get(parse_foreign_key_ref(col.foreign_key, app.name))
                        if ref_map:
                            for row in tbl.seed_rows:
                                if row.get(col.name) in ref_map:
                                    row[col.name] = ref_map[row[col.name]]
        flat_remap = {
            str(old): str(new)
            for m in pk_remap.values()
            for old, new in m.items()
            if len(str(old)) >= 3 and not str(old).isdigit()
        }
        if flat_remap:
            for app in copied.apps:
                for tbl in app.tables:
                    pcols = set(tbl.prose_columns) | ({tbl.prose_target_column} if tbl.prose_target_column else set())
                    for row in tbl.seed_rows:
                        for pc in pcols:
                            val = row.get(pc)
                            if isinstance(val, str) and val:
                                for old_s, new_s in flat_remap.items():
                                    if old_s in val:
                                        val = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old_s)}(?![A-Za-z0-9_])", new_s, val)
                                row[pc] = val
    _hydrate_cross_app_prose_clues(copied, rng)
    return copied


class AppPool:
    """Thread-safe pool of clean compiled apps attached as 1-3 distractors per generated world."""

    def __init__(self, pool_path: Path | str | None = None) -> None:
        self._lock = threading.Lock()
        self._apps: dict[str, AppIR] = {}
        self.pool_path = Path(pool_path) if pool_path is not None else None
        if self.pool_path and self.pool_path.is_file():
            raw = json.loads(self.pool_path.read_text(encoding="utf-8"))
            for item in raw if isinstance(raw, list) else []:
                app = AppIR.model_validate(item)
                self._apps[app.name] = app

    def register_world(self, world: WorldIR, *, primary_count: int = 3) -> None:
        """Store verified apps from ``world`` in the distractor pool (excluding already-borrowed distractors)."""
        with self._lock:
            for app in world.apps[:primary_count]:
                if app.name not in self._apps and not any(
                    "<FILL" in json.dumps(t.seed_rows) or contains_purpose_leak(json.dumps(t.seed_rows))
                    for t in app.tables
                ):
                    self._apps[app.name] = app.model_copy(deep=True)
            if self.pool_path is not None:
                self.pool_path.parent.mkdir(parents=True, exist_ok=True)
                self.pool_path.write_text(
                    json.dumps([a.model_dump() for a in list(self._apps.values())[:120]], ensure_ascii=False),
                    encoding="utf-8",
                )

    def sample_distractors(
        self,
        world: WorldIR,
        *,
        count: int = 2,
        seed: int = 0,
    ) -> list[AppIR]:
        """Return up to ``count`` collision-free distractor apps re-anchored to ``world.owner_profile.email``.

        Prefers 1-2 apps sharing overlapping domain_tags or table/endpoint vocabulary for realistic
        cross-app search near-hits, and fills remaining slots randomly.
        """
        if count <= 0:
            return []
        existing_names = {a.name for a in world.apps}
        with self._lock:
            cands = [a for name, a in sorted(self._apps.items()) if name not in existing_names]
        if not cands:
            return []

        def _vocab(tags: Any, tables: Any, endpoints: Any = ()) -> set[str]:
            toks: set[str] = set()
            for t in tags or ():
                toks.update(re.findall(r"[a-z0-9]{3,}", str(t).lower()))
            for tbl in tables or ():
                toks.update(re.findall(r"[a-z0-9]{3,}", str(tbl.name).lower()))
            for ep in endpoints or ():
                toks.update(re.findall(r"[a-z0-9]{3,}", str(ep.name).lower()))
            return toks - {"list", "get", "set", "add", "update", "delete", "create", "login", "items", "records"}

        world_vocab = _vocab(
            [*world.domain_tags, *(t for a in world.apps for t in a.domain_tags)],
            [tbl for a in world.apps for tbl in a.tables],
            [ep for a in world.apps for ep in a.endpoints],
        )
        near_cands: list[AppIR] = []
        other_cands: list[AppIR] = []
        for cand in cands:
            if world_vocab & _vocab(cand.domain_tags, cand.tables, cand.endpoints):
                near_cands.append(cand)
            else:
                other_cands.append(cand)

        rng = random.Random(abs(seed) * 43 + 7)
        rng.shuffle(near_cands)
        rng.shuffle(other_cands)
        near_take = min(len(near_cands), min(count, 2))
        picked = near_cands[:near_take]
        remainder = other_cands + near_cands[near_take:]
        picked.extend(remainder[: max(0, count - len(picked))])

        out: list[AppIR] = []
        for raw_app in picked[:count]:
            app = raw_app.model_copy(deep=True)
            for tbl in app.tables:
                if tbl.owner_column:
                    for row in tbl.seed_rows:
                        row[tbl.owner_column] = world.owner_profile.email
            out.append(app)
        return out


def save_cached_world(cache_dir: Path | str, world_ir: WorldIR, borrowed: tuple[str, ...] = ()) -> Path:
    """Atomically save a compiled ``WorldIR`` to ``<cache_dir>/<world_id>.json`` for instant reuse."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    target = cdir / f"{world_ir.world_id}.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"world_ir": world_ir.model_dump(), "borrowed": list(borrowed)}, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp.replace(target)
    return target


def load_cached_world(cache_dir: Path | str, world_id: str) -> tuple[WorldIR, tuple[str, ...]] | None:
    """Load a previously compiled ``WorldIR`` from ``<cache_dir>/<world_id>.json`` if present."""
    target = Path(cache_dir) / f"{world_id}.json"
    if not target.is_file():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return WorldIR.model_validate(raw["world_ir"]), tuple(str(x) for x in raw.get("borrowed", ()))
    except Exception:
        return None


def normalize_summary_detail_endpoints(world_ir: WorldIR, *, max_tables_per_app: int = 1) -> WorldIR:
    """Split primary domain tables' list/search endpoints into summary fields paired with full get_by_id detail endpoints."""
    copied = world_ir.model_copy(deep=True)
    for app in copied.apps:
        skip_tables = {
            ep.blob_spec.table for ep in app.endpoints if ep.blob_spec
        } | {
            ep.membership_spec.table for ep in app.endpoints if ep.membership_spec
        }
        sm_status_cols = {sm.table: sm.status_column for sm in app.state_machines}
        ep_names = {e.name for e in app.endpoints}
        normalized_count = 0

        for tbl in app.tables:
            if normalized_count >= max_tables_per_app:
                break
            if tbl.name in skip_tables or tbl.prose_columns or tbl.prose_embedded_fields:
                continue
            list_eps = [e for e in app.endpoints if e.table == tbl.name and e.kind in ("list_paginated", "search")]
            if not any(e.kind == "list_paginated" for e in list_eps):
                continue

            sm_col = sm_status_cols.get(tbl.name)
            summary_cols: list[str] = [tbl.primary_key]
            label_added = 0
            for col in tbl.columns:
                if col.name in (tbl.primary_key, tbl.owner_column):
                    continue
                words = set(humanize_identifier(col.name).split())
                is_label = (
                    col.col_type == "str"
                    and not col.foreign_key
                    and not (words & _PROSE_COL_HINT)
                    and not (words & _METRIC_COL_HINT)
                    and ((words & _TITLE_COL_HINT) or is_person_label_col(col.name, tbl.name))
                )
                if col.foreign_key or col.name == sm_col or col.col_type == "enum":
                    summary_cols.append(col.name)
                elif is_label and label_added < 2:
                    summary_cols.append(col.name)
                    label_added += 1

            summary_set = set(summary_cols)
            detail_cols = [c for c in tbl.columns if c.name not in summary_set and c.name != tbl.owner_column]
            has_detail_attr = any(c.col_type in ("int", "float", "datetime") for c in detail_cols)
            if len(summary_cols) < 2 or not has_detail_attr:
                continue

            if not any(e.kind == "get_by_id" and e.table == tbl.name for e in app.endpoints):
                sing = _singularize_entity_noun(tbl.name).replace(" ", "_")
                det_name = f"get_{sing}" if f"get_{sing}" not in ep_names else f"get_{tbl.name}_detail"
                ep_names.add(det_name)
                app.endpoints.append(
                    EndpointIR(
                        name=det_name,
                        kind="get_by_id",
                        description=f"Retrieve full details for one {humanize_identifier(sing)} record.",
                        table=tbl.name,
                        requires_auth=bool(app.requires_login),
                    )
                )

            summary_tuple = tuple(dict.fromkeys(summary_cols))
            for ep in list_eps:
                ep.summary_fields = summary_tuple
                ep.filterable_columns = tuple(c for c in ep.filterable_columns if c in summary_set)
                ep.search_columns = tuple(c for c in ep.search_columns if c in summary_set)
                if ep.date_column and ep.date_column not in summary_set:
                    ep.date_column = None
            normalized_count += 1
    return copied


def normalize_client_side_date_endpoints(world_ir: WorldIR, *, seed: int = 0) -> WorldIR:
    """Clear server-side date_column on >= 50% of dated list/search endpoints so agents practice client-side ISO filtering."""
    copied = world_ir.model_copy(deep=True)
    dated_eps: list[EndpointIR] = []
    for app in copied.apps:
        tbl_by_name = {t.name: t for t in app.tables}
        for ep in app.endpoints:
            if ep.kind in ("list_paginated", "search") and ep.date_column:
                tbl = tbl_by_name.get(ep.table)
                if tbl and any(c.col_type == "datetime" for c in tbl.columns):
                    dated_eps.append(ep)
    if not dated_eps:
        return copied
    rng = random.Random(abs(seed) * 97 + 13)
    indices = list(range(len(dated_eps)))
    rng.shuffle(indices)
    n_clear = (len(dated_eps) + 1) // 2
    for i in indices[:n_clear]:
        dated_eps[i].date_column = None
    return copied


def normalize_container_member_ids_and_auth_asymmetry(world_ir: WorldIR, *, seed: int = 0) -> WorldIR:
    """Attach inline_member_ids on container endpoints and mark ~40% of catalog get_by_id endpoints public (requires_auth=False)."""
    copied = world_ir.model_copy(deep=True)
    for app in copied.apps:
        tbl_by_name = {t.name: t for t in app.tables}
        for ep in app.endpoints:
            ms = ep.membership_spec
            if not ms:
                continue
            container_tbl = ms.container_target_table
            if not container_tbl and ms.table in tbl_by_name:
                fk_col = next((c for c in tbl_by_name[ms.table].columns if c.name == ms.container_fk), None)
                if fk_col and fk_col.foreign_key:
                    _, container_tbl, _ = parse_foreign_key_ref(fk_col.foreign_key, app.name)
            if not container_tbl:
                continue
            for cand in app.endpoints:
                if cand.table == container_tbl and cand.kind in ("list_paginated", "search", "get_by_id"):
                    cand.inline_member_ids = (ms.table, ms.container_fk, ms.member_fk)

    # Set requires_auth=False on ~40% of read-only get_by_id endpoints on login-protected apps.
    get_eps = [
        ep
        for app in copied.apps
        if app.requires_login
        for ep in app.endpoints
        if ep.kind == "get_by_id" and ep.requires_auth
    ]
    if get_eps:
        rng = random.Random(abs(seed) * 61 + 7)
        order = list(range(len(get_eps)))
        rng.shuffle(order)
        n_public = max(1, round(len(get_eps) * 0.4))
        for i in order[:n_public]:
            get_eps[i].requires_auth = False
    return copied


def normalize_hierarchical_blob_store(world_ir: WorldIR, *, seed: int = 0) -> WorldIR:
    """Enable hierarchical mixed dir+file listing and ~/ normalization on blob_store endpoints."""
    del seed
    copied = world_ir.model_copy(deep=True)
    for app in copied.apps:
        for ep in app.endpoints:
            if ep.blob_spec:
                ep.blob_spec.hierarchical = True
    return copied


def attach_companion_comms_directory_app(world_ir: WorldIR, *, seed: int = 0) -> WorldIR:
    """Attach a domain-agnostic companion messaging & contact directory app with relationship-tagged records."""
    copied = world_ir.model_copy(deep=True)
    if any(a.name == "comms_directory" for a in copied.apps):
        return copied
    rng = random.Random(abs(seed) * 149 + 31)
    world_now_dt = datetime.fromisoformat(copied.world_now)
    owner_email = copied.owner_profile.email
    _, email_domain = fake_org_identity(seed + 71, locale="en_US")
    rel_values = ("colleague", "household", "external_partner", "team_member")

    used_names: set[str] = set()
    contact_rows: list[dict[str, Any]] = []
    for i in range(10):
        name = fake_person_name(seed + 500 + i * 19, existing=used_names)
        used_names.add(name.lower())
        contact_rows.append(
            {
                "contact_id": f"CNT_{i + 1:03d}",
                "full_name": name,
                "email": fake_email(name, email_domain),
                "relationship": rel_values[i % len(rel_values)],
                "owner_email": owner_email,
            }
        )

    msg_rows: list[dict[str, Any]] = []
    for i in range(8):
        sender = contact_rows[i % len(contact_rows)]["full_name"]
        amt = round(18.0 + rng.uniform(5.0, 95.0), 2)
        sent_dt = world_now_dt - timedelta(days=i * 3 + 1, hours=rng.randint(1, 10))
        msg_rows.append(
            {
                "message_id": f"MSG_{i + 1:03d}",
                "sender_name": sender,
                "sent_at": sent_dt.isoformat(),
                "body": f"Update from {sender}: - {sender} => {amt:.2f} (ref: batch-{i + 1:02d}).",
                "owner_email": owner_email,
            }
        )

    companion = AppIR(
        name="comms_directory",
        description="Personal message inbox and relationship-tagged contact directory for cross-app lookups.",
        domain_tags=("directory", "communications"),
        requires_login=True,
        tables=[
            TableIR(
                name="inbox_messages",
                primary_key="message_id",
                owner_column="owner_email",
                prose_columns=("body",),
                columns=[
                    ColumnIR(name="message_id", col_type="str"),
                    ColumnIR(name="sender_name", col_type="str"),
                    ColumnIR(name="sent_at", col_type="datetime"),
                    ColumnIR(name="body", col_type="str"),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=msg_rows,
            ),
            TableIR(
                name="directory_contacts",
                primary_key="contact_id",
                owner_column="owner_email",
                columns=[
                    ColumnIR(name="contact_id", col_type="str"),
                    ColumnIR(name="full_name", col_type="str"),
                    ColumnIR(name="email", col_type="str"),
                    ColumnIR(name="relationship", col_type="enum", enum_values=rel_values),
                    ColumnIR(name="owner_email", col_type="str"),
                ],
                seed_rows=contact_rows,
            ),
        ],
        endpoints=[
            EndpointIR(name="login", kind="login", requires_auth=False),
            EndpointIR(
                name="list_messages",
                kind="list_paginated",
                description="List inbox messages (filter timestamps client-side).",
                table="inbox_messages",
                search_columns=("sender_name", "body"),
            ),
            EndpointIR(
                name="search_messages",
                kind="search",
                description="Search inbox messages by sender or message text.",
                table="inbox_messages",
                search_columns=("sender_name", "body"),
            ),
            EndpointIR(
                name="list_directory_contacts",
                kind="list_paginated",
                description="List directory contacts with relationship tags.",
                table="directory_contacts",
                filterable_columns=("relationship",),
                search_columns=("full_name", "email", "relationship"),
            ),
            EndpointIR(
                name="search_directory_contacts",
                kind="search",
                description="Search directory contacts by name, email, or relationship.",
                table="directory_contacts",
                filterable_columns=("relationship",),
                search_columns=("full_name", "email", "relationship"),
            ),
        ],
    )
    copied.apps.append(companion)
    return copied


def missing_feature_issues(world_ir: WorldIR, features: Mapping[str, bool]) -> list[str]:
    """Return a retry message for each requested world feature the built world lacks."""
    issues: list[str] = []
    if features.get("require_prose_embedded") and not any(t.prose_embedded_fields for a in world_ir.apps for t in a.tables):
        issues.append(
            "MISSING_PROSE_EMBEDDED: require_prose_embedded is true; include >= 1 table with non-empty "
            "prose_embedded_fields, prose_columns=['body'], prose_target_column='body', and natural prose in seed_rows['body']."
        )
    if features.get("require_container_endpoint") and not any(
        (e.kind == "collection_membership" and e.membership_spec and e.membership_spec.action in ("add", "remove"))
        or (e.kind == "blob_store" and e.blob_spec and e.blob_spec.action != "list_path")
        for a in world_ir.apps
        for e in a.endpoints
    ):
        issues.append(
            "MISSING_CONTAINER_ENDPOINT: require_container_endpoint is true; include >= 1 "
            "collection_membership (list + add/remove) or blob_store (list_path + write/read) endpoint."
        )
    if features.get("require_blob_store") and not any(
        e.kind == "blob_store" and e.blob_spec and e.blob_spec.action == "write"
        for a in world_ir.apps
        for e in a.endpoints
    ):
        issues.append(
            "MISSING_BLOB_STORE: require_blob_store is true; include >= 1 dedicated blob_store table "
            "with list_path, read, and write endpoints (blob_spec.action='write')."
        )
    if features.get("require_delete_endpoint") and not any(e.kind == "delete" for a in world_ir.apps for e in a.endpoints):
        issues.append("MISSING_DELETE_ENDPOINT: require_delete_endpoint is true; include >= 1 'delete' endpoint on a primary domain table.")
    if features.get("require_summary_detail_api") and not any(
        e.summary_fields for a in world_ir.apps for e in a.endpoints
    ):
        issues.append(
            "MISSING_SUMMARY_DETAIL_API: require_summary_detail_api is true; include >= 1 primary domain table with "
            "both a list_paginated endpoint, a get_by_id endpoint, and quantitative/temporal columns."
        )
    return issues


def generate_world(
    client: ChatClient,
    *,
    seed: int = 0,
    domain_entry: dict[str, Any] | None = None,
    persona: PersonaProfile | None = None,
    blueprint: dict[str, Any] | None = None,
    features: dict[str, bool] | None = None,
    app_pool: AppPool | None = None,
    target_num_apps: int | None = None,
    distractor_count: int | None = None,
    max_attempts: int = 5,
    cache_dir: Path | str | None = None,
    strict_contract: bool = False,
    dense_rows: bool = False,
    attach_companion_comms: bool = False,
) -> tuple[WorldIR, tuple[str, ...]]:
    """Generate, Faker-expand, validate, and distractor-equip a ``WorldIR`` with optional disk caching."""
    rng = random.Random(abs(seed) * 29 + 5)
    dom = domain_entry or {"domain_id": "operations_dispatch", "domain_hint": "operations dispatch and tracking"}
    world_id = f"{dom['domain_id']}_w{seed}"
    if cache_dir is not None:
        cached = load_cached_world(cache_dir, world_id)
        if (
            cached is not None
            and cached[0].strict_contract == strict_contract
            and not (
                (features or {}).get("require_blob_store")
                and missing_feature_issues(cached[0], {"require_blob_store": True})
            )
        ):
            return cached
    prof = persona or sample_persona(seed, str(dom.get("domain_hint", "")))
    feat = dict(features or {})
    n_native = max(1, min(5, int(target_num_apps if target_num_apps is not None else sample_native_app_count(seed))))
    n_distractors = max(0, min(6, int(distractor_count if distractor_count is not None else sample_distractor_count(seed))))
    sys_prompt = build_world_system_prompt(n_native, strict_contract=strict_contract)

    base_user_payload = {
        "world_id": world_id,
        "domain_hint": dom.get("domain_hint", dom["domain_id"]),
        "target_num_apps": n_native,
        "world_features": feat,
        "world_persona": {
            "owner_profile": prof.owner_profile_dict(),
            "world_now": prof.world_now,
            "persona_card": prof.persona_card_dict(),
        },
        "defaults": {
            "response_dialect": ALL_RESPONSE_DIALECTS[rng.randrange(len(ALL_RESPONSE_DIALECTS))],
            "error_dialect": ALL_ERROR_DIALECTS[rng.randrange(len(ALL_ERROR_DIALECTS))],
            "api_messiness": ALL_API_MESSINESS[rng.randrange(len(ALL_API_MESSINESS))],
            "page_size": (4, 5)[rng.randrange(2)],
            "naming_style": "snake_case" if seed % 3 != 0 else "camelCase",
            "id_style": ("prefixed", "numeric", "slug")[seed % 3],
        },
        "banned_names": sorted(APPWORLD_BANLIST),
        **({"blueprint_hint": {k: blueprint[k] for k in ("summary", "suggested_apps", "core_entities") if k in blueprint}} if blueprint else {}),
    }

    last_issues: list[str] = []
    retry_temps = (0.2, 0.4, 0.55)
    for attempt in range(max_attempts):
        user_payload = dict(base_user_payload)
        call_sys_prompt = sys_prompt
        if last_issues:
            user_payload["fix_validation_issues"] = last_issues[:10]
            issues_block = "\n".join(f"- {iss}" for iss in last_issues[:8])
            call_sys_prompt = (
                f"{sys_prompt}\n\n"
                "[RETRY CORRECTION]\n"
                "Your previous WorldIR failed validation with these exact errors:\n"
                f"{issues_block}\n"
                "Fix EVERY listed error directly (for membership join tables, use a dedicated primary_key plus two distinct non-PK FK columns; "
                "keep owner_column consistent across FK links) and output one valid WorldIR JSON object."
            )
        raw, _ = client.complete_json(
            [
                {"role": "system", "content": call_sys_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            temperature=retry_temps[min(attempt, len(retry_temps) - 1)],
            stage="WORLD_GEN",
            trace_meta={"seed": seed, "attempt": attempt + 1, "target_num_apps": n_native},
        )
        # Enforce exact owner_profile, world_now, persona_card, and normalize minor LLM schema slips.
        raw["schema_version"] = "v2"
        raw["world_now"] = prof.world_now
        if strict_contract:
            raw["strict_contract"] = True
            raw_apps = [a for a in (raw.get("apps") or ()) if isinstance(a, dict)]
            min_login = math.ceil(0.8 * len(raw_apps)) if raw_apps else 0
            login_count = sum(1 for a in raw_apps if a.get("requires_login"))
            for a_idx, app_obj in enumerate(raw_apps):
                if not app_obj.get("requires_login") and login_count < min_login:
                    app_obj["requires_login"] = True
                    login_count += 1
                if app_obj.get("requires_login"):
                    if app_obj.get("login_identifier") not in ("email", "phone_number"):
                        app_obj["login_identifier"] = "phone_number" if ((seed + a_idx) % 4 == 0) else "email"
                    eps = app_obj.get("endpoints") if isinstance(app_obj.get("endpoints"), list) else []
                    if not any(isinstance(e, dict) and e.get("kind") == "login" for e in eps):
                        aname = str(app_obj.get("name") or f"app_{a_idx}")
                        eps.insert(
                            0,
                            {
                                "name": "login",
                                "kind": "login",
                                "description": f"Authenticate to {aname} and obtain an access_token.",
                                "table": "",
                                "requires_auth": False,
                                "filterable_columns": [],
                                "search_columns": [],
                                "required_fields": [],
                                "optional_fields": [],
                                "writable_fields": [],
                                "validators": [],
                            },
                        )
                        app_obj["endpoints"] = eps
                    for ep_d in eps:
                        if isinstance(ep_d, dict) and ep_d.get("kind") != "login":
                            ep_d["requires_auth"] = True
        if raw.get("page_size") not in (4, 5):
            raw["page_size"] = (4, 5)[rng.randrange(2)]
        raw["owner_profile"] = OwnerProfileIR.model_validate(prof.owner_profile_dict()).model_dump()
        backstory = str((raw.get("persona_card") or {}).get("backstory") or "")
        if not is_safe_synthetic_text(backstory):
            backstory = f"{prof.name} works as a {prof.occupation} in {prof.city}."
        raw["persona_card"] = prof.persona_card_dict(backstory=backstory)
        if isinstance(raw.get("world_lexicon"), dict):
            lex = raw["world_lexicon"]
            raw["world_lexicon"] = {
                k: lex[k] for k in ("record_titles", "row_modifiers", "qualifier_pairs", "missing_capabilities") if k in lex
            }
        for app_obj in raw.get("apps") or ():
            if not isinstance(app_obj, dict):
                continue
            for tbl_obj in app_obj.get("tables") or ():
                if not isinstance(tbl_obj, dict):
                    continue
                cols = tbl_obj.get("columns") or []
                col_names = {c.get("name") for c in cols if isinstance(c, dict)}
                oc = tbl_obj.get("owner_column")
                if oc and oc not in col_names:
                    cols.append({"name": oc, "col_type": "str", "nullable": False, "enum_values": [], "foreign_key": None, "default": None})
                    col_names.add(oc)
                    for row in tbl_obj.get("seed_rows") or ():
                        if isinstance(row, dict) and oc not in row:
                            row[oc] = prof.email
                if isinstance(tbl_obj.get("prose_columns"), list):
                    tbl_obj["prose_columns"] = [pc for pc in tbl_obj["prose_columns"] if pc in col_names]
                ptc = tbl_obj.get("prose_target_column")
                if ptc == "" or (ptc is not None and ptc not in col_names):
                    tbl_obj["prose_target_column"] = (
                        tbl_obj["prose_columns"][0] if tbl_obj.get("prose_columns") else None
                    )
                if isinstance(tbl_obj.get("prose_embedded_fields"), list):
                    pcols_keep = set(tbl_obj.get("prose_columns") or ())
                    if tbl_obj.get("prose_target_column"):
                        pcols_keep.add(tbl_obj["prose_target_column"])
                    tbl_obj["prose_embedded_fields"] = [
                        ef for ef in tbl_obj["prose_embedded_fields"] if ef in col_names and ef not in pcols_keep
                    ]
            if isinstance(app_obj.get("endpoints"), list):
                app_obj["endpoints"] = [
                    ep
                    for ep in app_obj["endpoints"]
                    if not (isinstance(ep, dict) and ep.get("kind") == "aggregate_compute" and not ep.get("aggregate_spec"))
                ]
                # Ensure every table with prose/note columns is exposed by at least one read/get/list endpoint.
                readable_tbls: set[str] = set()
                existing_ep_names: set[str] = set()
                for ep in app_obj["endpoints"]:
                    if not isinstance(ep, dict):
                        continue
                    if ep.get("name"):
                        existing_ep_names.add(str(ep["name"]))
                    if ep.get("kind") in ("list_paginated", "search", "get_by_id") and ep.get("table"):
                        readable_tbls.add(str(ep["table"]))
                    elif (
                        ep.get("kind") == "blob_store"
                        and isinstance(ep.get("blob_spec"), dict)
                        and ep["blob_spec"].get("action") == "read"
                        and ep["blob_spec"].get("table")
                    ):
                        readable_tbls.add(str(ep["blob_spec"]["table"]))
                for tbl_obj in app_obj.get("tables") or ():
                    if not isinstance(tbl_obj, dict) or not tbl_obj.get("name"):
                        continue
                    tname = str(tbl_obj["name"])
                    if tname in readable_tbls:
                        continue
                    cols = tbl_obj.get("columns") or []
                    has_prose_col = bool(tbl_obj.get("prose_columns") or tbl_obj.get("prose_target_column")) or any(
                        isinstance(c, dict)
                        and c.get("col_type") == "str"
                        and str(c.get("name") or "").lower()
                        in {"body", "content", "note", "notes", "message", "comment", "comments", "description", "memo", "remarks"}
                        for c in cols
                    )
                    if has_prose_col:
                        ep_name = f"list_{tname}"
                        if ep_name in existing_ep_names:
                            ep_name = f"list_{tname}_records"
                        existing_ep_names.add(ep_name)
                        readable_tbls.add(tname)
                        app_obj["endpoints"].append(
                            {
                                "name": ep_name,
                                "kind": "list_paginated",
                                "description": f"List {humanize_identifier(tname)} records.",
                                "table": tname,
                                "requires_auth": bool(app_obj.get("requires_login", False)),
                                "filterable_columns": [],
                                "search_columns": [],
                                "required_fields": [],
                                "optional_fields": [],
                                "writable_fields": [],
                                "validators": [],
                            }
                        )
            for ep_obj in app_obj.get("endpoints") or ():
                if not isinstance(ep_obj, dict):
                    continue
                if isinstance(ep_obj.get("validators"), list):
                    ep_obj["validators"] = [
                        v for v in ep_obj["validators"] if isinstance(v, dict) and "kind" in v and not ({"type", "rule", "value", "op"} & set(v))
                    ]
                # Make auxiliary non-filled columns nullable on blob_store / collection_membership tables (especially camelCase timestamps).
                bs = ep_obj.get("blob_spec")
                if isinstance(bs, dict) and bs.get("table"):
                    # A null column name means the schema default, not a missing column.
                    for col_key in ("path_column", "content_column"):
                        if bs.get(col_key) is None:
                            bs[col_key] = BlobStoreSpec.model_fields[col_key].default
                    keep = {bs.get("path_column"), bs.get("content_column")}
                    for tbl_obj in app_obj.get("tables") or ():
                        if isinstance(tbl_obj, dict) and tbl_obj.get("name") == bs.get("table"):
                            pk = tbl_obj.get("primary_key")
                            for c in tbl_obj.get("columns") or ():
                                if isinstance(c, dict) and c.get("name") not in keep and c.get("name") != pk and c.get("default") is None:
                                    c["nullable"] = True
                ms = ep_obj.get("membership_spec")
                if isinstance(ms, dict) and ms.get("table"):
                    for tbl_obj in app_obj.get("tables") or ():
                        if isinstance(tbl_obj, dict) and tbl_obj.get("name") == ms.get("table"):
                            pk = tbl_obj.get("primary_key")
                            t_cols = [c for c in (tbl_obj.get("columns") or ()) if isinstance(c, dict) and c.get("name")]
                            for fk_key, other_key in (("member_fk", "container_fk"), ("container_fk", "member_fk")):
                                if ms.get(fk_key) == pk:
                                    other_fk = ms.get(other_key)
                                    alt = next(
                                        (
                                            c["name"]
                                            for c in t_cols
                                            if c["name"] not in (pk, other_fk) and c.get("foreign_key")
                                        ),
                                        None,
                                    ) or next(
                                        (
                                            c["name"]
                                            for c in t_cols
                                            if c["name"] not in (pk, other_fk)
                                            and (str(c["name"]).endswith("_id") or str(c["name"]).endswith("Id"))
                                        ),
                                        None,
                                    )
                                    if alt:
                                        ms[fk_key] = alt
                            keep = {ms.get("container_fk"), ms.get("member_fk"), *(ms.get("extra_fields") or ())}
                            for c in t_cols:
                                if c.get("name") not in keep and c.get("name") != pk and c.get("default") is None:
                                    c["nullable"] = True
            for sm_obj in app_obj.get("state_machines") or ():
                if not isinstance(sm_obj, dict):
                    continue
                for tr_obj in sm_obj.get("transitions") or ():
                    if isinstance(tr_obj, dict):
                        if isinstance(tr_obj.get("guards"), list):
                            tr_obj["guards"] = [g for g in tr_obj["guards"] if isinstance(g, dict) and "kind" in g and not ({"type", "rule", "value", "op"} & set(g))]
                        if isinstance(tr_obj.get("delta"), list):
                            tr_obj["delta"] = [d for d in tr_obj["delta"] if isinstance(d, dict) and {"target_table", "target_column", "lookup_key_column", "source_key_field", "amount_expr"}.issubset(d)]
                        if isinstance(tr_obj.get("also_update"), list):
                            tr_obj["also_update"] = [
                                u
                                for u in tr_obj["also_update"]
                                if isinstance(u, dict) and {"target_table", "lookup_key_column", "source_key_field", "set_fields"}.issubset(u)
                            ]

        try:
            world_ir = WorldIR.model_validate(raw)
        except ValidationError as exc:
            last_issues = [f"Schema error: {e['loc']}: {e['msg']}" for e in exc.errors()[:8]]
            continue

        overrides = sample_app_dialect_overrides(seed + attempt, len(world_ir.apps))
        patched_apps = []
        for a_idx, (app, ov) in enumerate(zip(world_ir.apps, overrides, strict=True)):
            if ov:
                ov_clean = dict(ov)
                if ov_clean.get("page_size") not in (4, 5):
                    ov_clean["page_size"] = (4, 5)[(seed + a_idx) % 2]
                patched_apps.append(app.model_copy(update=ov_clean))
            else:
                patched_apps.append(app)
        world_pre = world_ir.model_copy(update={"apps": patched_apps})
        if strict_contract and feat.get("require_blob_store"):
            world_pre = normalize_hierarchical_blob_store(world_pre, seed=seed + attempt)
        world_ir = expand_world_rows(
            world_pre,
            seed=seed + attempt,
            locale=prof.region.faker_locale,
            dense_rows=dense_rows,
        )
        if strict_contract and feat.get("require_summary_detail_api") and not any(
            e.summary_fields for a in world_ir.apps for e in a.endpoints
        ):
            world_ir = normalize_summary_detail_endpoints(world_ir)
        if dense_rows:
            world_ir = normalize_client_side_date_endpoints(world_ir, seed=seed + attempt)
        if strict_contract:
            world_ir = normalize_container_member_ids_and_auth_asymmetry(world_ir, seed=seed + attempt)
        if attach_companion_comms:
            world_ir = attach_companion_comms_directory_app(world_ir, seed=seed + attempt)

        report = validate_world_ir(world_ir, min_apps=1, max_apps=5, run_runtime_smoke=True)
        extra_issues = missing_feature_issues(world_ir, feat) if attempt < max_attempts - 1 else []
        if not report.ok or extra_issues:
            last_issues = [f"{iss.code} ({iss.path}): {iss.message}" for iss in report.issues[:8]] + extra_issues
            continue

        native_count = len(world_ir.apps)
        borrowed: tuple[str, ...] = ()
        if app_pool is not None:
            if n_distractors > 0:
                distractors = app_pool.sample_distractors(world_ir, count=n_distractors, seed=seed)
                if distractors:
                    augmented = world_ir.model_copy(update={"apps": [*world_ir.apps, *distractors]})
                    d_rep = validate_world_ir(augmented, min_apps=1, max_apps=11, run_runtime_smoke=False)
                    if d_rep.ok:
                        world_ir = augmented
                        borrowed = tuple(d.name for d in distractors)
            app_pool.register_world(world_ir, primary_count=native_count)
        if cache_dir is not None:
            save_cached_world(cache_dir, world_ir, borrowed)
        return world_ir, borrowed

    raise RuntimeError(f"generate_world failed after {max_attempts} attempts: {last_issues}")
