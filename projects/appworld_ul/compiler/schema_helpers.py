"""Shared schema, PK/FK, state-machine, and container table-resolution helpers for compiler modules."""

import re
from collections.abc import Mapping
from datetime import datetime, tzinfo
from typing import Any

from projects.appworld_ul.compiler.schema import (
    AppIR,
    BlobStoreSpec,
    CollectionMembershipSpec,
    ColumnIR,
    EndpointIR,
    StateMachineIR,
    TableIR,
    ValidatorRule,
    WorldIR,
)

MUTATING_ENDPOINT_KINDS: frozenset[str] = frozenset(
    {
        "create",
        "update",
        "delete",
        "state_transition",
        "batch_from_collection",
    }
)

MEMBERSHIP_AUTO_TIMESTAMP_COLS: frozenset[str] = frozenset({"created_at", "added_at", "updated_at"})
BLOB_AUTO_TIMESTAMP_COLS: frozenset[str] = frozenset({"created_at", "updated_at"})


def is_mutating_endpoint(ep: EndpointIR) -> bool:
    """Return True when ``ep`` performs a mutating write against SQLite state."""
    if ep.kind in MUTATING_ENDPOINT_KINDS:
        return True
    if ep.kind == "collection_membership" and ep.membership_spec is not None:
        return ep.membership_spec.action != "list"
    if ep.kind == "blob_store" and ep.blob_spec is not None:
        return ep.blob_spec.action not in ("list_path", "read")
    return False


def build_table_map(world_ir: WorldIR) -> dict[tuple[str, str], TableIR]:
    """Build ``(app_name, table_name) -> TableIR`` lookup across ``world_ir``."""
    return {(app.name, tbl.name): tbl for app in world_ir.apps for tbl in app.tables}


def resolve_table_ref(world_ir: WorldIR, ref: str, default_app: str) -> tuple[str, str]:
    """Resolve ``'table'`` or ``'app.table'`` into ``(app_name, table_name)``."""
    del world_ir
    if "." in ref:
        app_name, table_name = ref.split(".", 1)
        return app_name, table_name
    return default_app, ref


def find_table(
    world_ir: WorldIR,
    app_name: str,
    table_name: str,
    *,
    fallback_any_app: bool = False,
) -> TableIR | None:
    """Find ``TableIR`` for ``(app_name, table_name)`` with optional cross-app fallback."""
    app = next((a for a in world_ir.apps if a.name == app_name), None)
    if app is not None:
        tbl = next((t for t in app.tables if t.name == table_name), None)
        if tbl is not None:
            return tbl
    if fallback_any_app:
        for candidate_app in world_ir.apps:
            tbl = next((t for t in candidate_app.tables if t.name == table_name), None)
            if tbl is not None:
                return tbl
    return None


def get_pk_column(tbl: TableIR) -> ColumnIR:
    """Return the primary-key ``ColumnIR`` declared on ``tbl``."""
    return next(c for c in tbl.columns if c.name == tbl.primary_key)


def extract_pk_arg(args: Mapping[str, Any], primary_key: str) -> Any:
    """Return the primary key value without treating integer ``0`` as missing."""
    for key in (primary_key, "record_id", "id"):
        val = args.get(key)
        if val is not None and val != "":
            return val
    return None


def parse_iso_datetime(value: Any, *, default_tz: tzinfo | None = None) -> datetime | None:
    """Parse an ISO-8601 string safely, optionally normalizing naive datetimes to ``default_tz``."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None and default_tz is not None:
        dt = dt.replace(tzinfo=default_tz)
    return dt


def parse_foreign_key_ref(fk_ref: str, default_app: str) -> tuple[str, str, str]:
    """Parse ``'table.col'`` or ``'app.table.col'`` into ``(app_name, table_name, column_name)``."""
    parts = fk_ref.split(".")
    if len(parts) == 2:
        return default_app, parts[0], parts[1]
    return parts[0], parts[1], parts[2]


def validator_capacity_column(v: ValidatorRule) -> str:
    """Return the numeric capacity column name checked by budget/stock validators."""
    return v.compare_field or ("remaining" if v.kind == "budget_lte_limit" else "stock")


def validator_target_ref(world_ir: WorldIR, v: ValidatorRule, app_name: str, src_table: str) -> tuple[str, str]:
    """Resolve the target ``(app_name, table_name)`` referenced by ``ValidatorRule``."""
    return resolve_table_ref(world_ir, v.target_table or src_table, app_name)


def find_state_machine(app_ir: AppIR, ep: EndpointIR) -> StateMachineIR | None:
    """Resolve the ``StateMachineIR`` bound to ``ep``, or ``None`` if absent."""
    for sm in app_ir.state_machines:
        if ep.state_machine and sm.name == ep.state_machine:
            return sm
        if not ep.state_machine and sm.table == ep.table:
            return sm
    return None


def endpoints_for_state_machine(app_ir: AppIR, sm: StateMachineIR, *, strict: bool = True) -> list[EndpointIR]:
    """Return all ``state_transition`` endpoints bound to ``sm``."""
    return [
        ep
        for ep in app_ir.endpoints
        if ep.kind == "state_transition"
        and (
            ep.state_machine == sm.name
            or (ep.table == sm.table if not strict else (not ep.state_machine and ep.table == sm.table))
        )
    ]


def membership_auto_filled_columns(tbl: TableIR, spec: CollectionMembershipSpec) -> set[str]:
    """Return column names automatically populated on ``collection_membership`` add."""
    cols = {
        tbl.primary_key,
        spec.container_fk,
        spec.member_fk,
        *MEMBERSHIP_AUTO_TIMESTAMP_COLS,
        *spec.extra_fields,
    }
    if tbl.owner_column:
        cols.add(tbl.owner_column)
    return cols


def blob_write_auto_filled_columns(tbl: TableIR, spec: BlobStoreSpec) -> set[str]:
    """Return column names automatically populated on ``blob_store`` write."""
    cols = {
        tbl.primary_key,
        spec.path_column,
        spec.content_column,
        *BLOB_AUTO_TIMESTAMP_COLS,
    }
    if tbl.owner_column:
        cols.add(tbl.owner_column)
    return cols


def resolve_membership_target_ref(
    world_ir: WorldIR,
    app_name: str,
    ref: str,
    *,
    table_map: Mapping[tuple[str, str], TableIR] | None = None,
) -> tuple[str, str, str] | None:
    """Resolve a membership target reference (``table``, ``app.table``, ``table.col``, or ``app.table.col``)."""
    tmap = table_map if table_map is not None else build_table_map(world_ir)
    parts = [p.strip() for p in ref.split(".") if p.strip()]
    if len(parts) == 1:
        if (app_name, parts[0]) in tmap:
            t_ir = tmap[(app_name, parts[0])]
            return app_name, parts[0], t_ir.primary_key
        matches = [(a_n, t_n, t_ir) for (a_n, t_n), t_ir in tmap.items() if t_n == parts[0]]
        if len(matches) == 1:
            a_n, t_n, t_ir = matches[0]
            return a_n, t_n, t_ir.primary_key
        return None
    if len(parts) == 2:
        if (parts[0], parts[1]) in tmap:
            t_ir = tmap[(parts[0], parts[1])]
            return parts[0], parts[1], t_ir.primary_key
        if (app_name, parts[0]) in tmap:
            t_ir = tmap[(app_name, parts[0])]
            if any(c.name == parts[1] for c in t_ir.columns):
                return app_name, parts[0], parts[1]
        return None
    if len(parts) == 3 and (parts[0], parts[1]) in tmap:
        t_ir = tmap[(parts[0], parts[1])]
        if any(c.name == parts[2] for c in t_ir.columns):
            return parts[0], parts[1], parts[2]
    return None


def resolve_membership_fk_target(
    world_ir: WorldIR,
    app_name: str,
    col: ColumnIR,
    override_tbl: str | None,
    *,
    table_map: Mapping[tuple[str, str], TableIR] | None = None,
) -> tuple[str, str, str] | None:
    """Resolve the FK target ``(app, table, col)`` for a ``collection_membership`` endpoint parameter."""
    tmap = table_map if table_map is not None else build_table_map(world_ir)
    if override_tbl and "." not in override_tbl and (app_name, override_tbl) not in tmap and col.foreign_key:
        fk_ref = col.foreign_key
    elif override_tbl and "." not in override_tbl and (app_name, override_tbl) not in tmap:
        matches = [(a_n, t_n) for (a_n, t_n) in tmap if t_n == override_tbl]
        fk_ref = f"{matches[0][0]}.{matches[0][1]}" if len(matches) == 1 else override_tbl
    else:
        fk_ref = override_tbl or col.foreign_key
    if not fk_ref:
        return None
    return resolve_membership_target_ref(world_ir, app_name, fk_ref, table_map=tmap)


def resolve_blob_target_table(
    world_ir: WorldIR,
    app_name: str,
    spec: BlobStoreSpec,
    target_table: str | None = None,
    *,
    table_map: Mapping[tuple[str, str], TableIR] | None = None,
) -> tuple[str, str, TableIR | None, ColumnIR | None]:
    """Resolve target ``(app, table, TableIR, pk_col)`` for ``blob_store(attach_to_record)``."""
    raw_target = target_table or (spec.allowed_target_tables[0] if spec.allowed_target_tables else spec.table)
    t_app, t_tbl = resolve_table_ref(world_ir, raw_target, app_name)
    tmap = table_map if table_map is not None else build_table_map(world_ir)
    t_ir = tmap.get((t_app, t_tbl))
    pk_ir = get_pk_column(t_ir) if t_ir is not None else None
    return t_app, t_tbl, t_ir, pk_ir


SIBLING_SLUG_SUFFIXES: tuple[str, ...] = ("-east", "-north", "-west", "-south", "-2", "-b", "-v2", "-main", "-ext")

NEUTRAL_PERSON_NAMES: tuple[str, ...] = (
    "Jordan Patel",
    "Hannah Kim",
    "Devon Brooks",
    "Nadia Okafor",
    "Omar Haddad",
    "Klara Novak",
    "Rohan Kulkarni",
    "Tessa Lindqvist",
    "Mateo Alvarez",
    "Celine Morin",
    "Samir Bhatia",
    "Ingrid Solberg",
    "Kenzo Takahashi",
    "Paloma Delgado",
    "Darius Mensah",
    "Fiona Gallagher",
)

NEUTRAL_RECORD_TITLES: tuple[str, ...] = (
    "Regional Dispatch",
    "North Route",
    "East Sector",
    "Field Operations",
    "Harbor Desk",
    "Metro Corridor",
    "Central Hub",
    "West Allocation",
    "Backup Schedule",
    "Partner Ledger",
    "Supply Transfer",
    "Quarterly Review",
)

NEUTRAL_RECORD_QUALIFIERS: tuple[str, ...] = (
    "East Wing",
    "North Bay",
    "Annex",
    "Building B",
    "West Sector",
    "Main Hall",
    "South Desk",
    "Phase 2",
)

PERSON_LABEL_EXCLUDE_WORDS: frozenset[str] = frozenset(
    {
        "email",
        "id",
        "code",
        "handle",
        "phone",
        "title",
        "subject",
        "memo",
        "department",
        "route",
        "item",
        "product",
        "org",
        "company",
        "vendor",
        "account",
        "plan",
        "project",
        "policy",
        "service",
        "asset",
        "facility",
    }
)

PERSON_LABEL_INCLUDE_WORDS: frozenset[str] = frozenset(
    {
        "person",
        "member",
        "customer",
        "buyer",
        "owner",
        "patient",
        "client",
        "contact",
        "recipient",
        "sender",
        "employee",
        "staff",
        "agent",
        "author",
        "requester",
        "assignee",
        "manager",
        "doctor",
        "nurse",
        "driver",
        "guest",
        "attendee",
        "applicant",
        "student",
        "instructor",
        "holder",
        "subscriber",
        "tenant",
        "resident",
        "coordinator",
        "clerk",
        "analyst",
        "reviewer",
        "approver",
        "operator",
        "advisor",
        "user",
        "reporter",
        "beneficiary",
        "payee",
        "payer",
        "full",
    }
)

PERSON_TABLE_WORDS: frozenset[str] = frozenset(
    {
        "person",
        "people",
        "contact",
        "contacts",
        "member",
        "members",
        "customer",
        "customers",
        "client",
        "clients",
        "patient",
        "patients",
        "employee",
        "employees",
        "staff",
        "user",
        "users",
        "buyer",
        "buyers",
        "recipient",
        "recipients",
        "assignee",
        "assignees",
        "guest",
        "guests",
        "attendee",
        "attendees",
        "applicant",
        "applicants",
        "student",
        "students",
        "driver",
        "drivers",
        "doctor",
        "doctors",
        "resident",
        "residents",
        "tenant",
        "tenants",
        "subscriber",
        "subscribers",
        "holder",
        "holders",
        "owner",
        "owners",
        "agent",
        "agents",
        "advisor",
        "advisors",
    }
)

PURPOSE_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("-alt<N>", re.compile(r"-alt\d+\b", re.IGNORECASE)),
    ("DCY-<N>", re.compile(r"\bDCY-\d+\b", re.IGNORECASE)),
    ("[Archive]", re.compile(r"\[Archive\]", re.IGNORECASE)),
    ("Secondary Control", re.compile(r"\bsecondary\s+control\b", re.IGNORECASE)),
    ("Priority Batch", re.compile(r"\bpriority\s+batch\b", re.IGNORECASE)),
    ("Standard Archive", re.compile(r"\bstandard\s+archive\b", re.IGNORECASE)),
    ("bulk_auto_", re.compile(r"bulk_auto_", re.IGNORECASE)),
    ("auto-generated", re.compile(r"\bauto[-_\s]generated\b", re.IGNORECASE)),
    ("decoy", re.compile(r"(?<![A-Za-z])decoy(?![A-Za-z])", re.IGNORECASE)),
    ("dummy_", re.compile(r"(?<![A-Za-z])dummy_", re.IGNORECASE)),
    ("fake_target", re.compile(r"fake_target", re.IGNORECASE)),
    ("pert_", re.compile(r"(?<![A-Za-z])pert_", re.IGNORECASE)),
    ("__twin_", re.compile(r"__twin_", re.IGNORECASE)),
)


def humanize_identifier(name: str) -> str:
    """Convert ``camelCase`` or ``snake_case`` identifiers into plain English words."""
    text = str(name or "").strip().replace("-", "_")
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"_+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def is_person_label_col(col_name: str, table_name: str = "") -> bool:
    """Return True when ``col_name`` on ``table_name`` holds a human person name."""
    words = set(humanize_identifier(col_name).split())
    if words & PERSON_LABEL_EXCLUDE_WORDS:
        return False
    if words & PERSON_LABEL_INCLUDE_WORDS:
        return True
    if humanize_identifier(col_name) in {"name", "display name"}:
        return bool(set(humanize_identifier(table_name).split()) & PERSON_TABLE_WORDS)
    return False


def contains_purpose_leak(text: Any) -> str | None:
    """Return the matched purpose-leak pattern label if ``text`` leaks synthetic scaffolding, else None."""
    if text is None:
        return None
    val_s = str(text)
    for label, pat in PURPOSE_LEAK_PATTERNS:
        if pat.search(val_s):
            return label
    return None


def generate_native_sibling_pk(tbl: TableIR, existing_pks: set[Any], seed: int) -> Any:
    """Generate a unique native-style primary key matching ``tbl``'s ID format without synthetic markers."""
    pk_col = next(c for c in tbl.columns if c.name == tbl.primary_key)
    if pk_col.col_type == "int":
        cand = max([int(x) for x in existing_pks if isinstance(x, int) and not isinstance(x, bool)], default=100) + 1
        while cand in existing_pks:
            cand += 1
        return cand
    existing_strs = {str(x) for x in existing_pks if x is not None and str(x) != ""}
    clean_bases = [s for s in sorted(existing_strs) if contains_purpose_leak(s) is None]
    base = clean_bases[0] if clean_bases else (sorted(existing_strs)[0] if existing_strs else "REC-100")
    base = re.sub(r"-alt\d+$", "", base, flags=re.IGNORECASE)
    if re.fullmatch(r"DCY-\d+", base, re.IGNORECASE):
        base = "REC-100"
    sep_match = re.fullmatch(r"(.+?)([-_])(\d+)", base)
    if sep_match:
        prefix, sep, tail = sep_match.groups()
        width = len(tail)
        num = int(tail) + 7 + (abs(seed) % 5)
        cand_str = f"{prefix}{sep}{num:0{width}d}"
        while cand_str in existing_strs:
            num += 1
            cand_str = f"{prefix}{sep}{num:0{width}d}"
        return cand_str
    trail_match = re.fullmatch(r"([A-Za-z]*)(\d+)", base)
    if trail_match:
        prefix, tail = trail_match.groups()
        width = len(tail)
        num = int(tail) + 7 + (abs(seed) % 5)
        cand_str = f"{prefix}{num:0{width}d}"
        while cand_str in existing_strs:
            num += 1
            cand_str = f"{prefix}{num:0{width}d}"
        return cand_str
    start = abs(seed) % len(SIBLING_SLUG_SUFFIXES)
    for off in range(len(SIBLING_SLUG_SUFFIXES)):
        suf = SIBLING_SLUG_SUFFIXES[(start + off) % len(SIBLING_SLUG_SUFFIXES)]
        cand_str = f"{base}{suf}"
        if cand_str not in existing_strs:
            return cand_str
    idx = 3
    while f"{base}-{idx}" in existing_strs:
        idx += 1
    return f"{base}-{idx}"
