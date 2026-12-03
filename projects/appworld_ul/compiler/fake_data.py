"""Deterministic multi-locale Faker helpers with ASCII/SQLite normalization and leak/banlist guards."""

from __future__ import annotations

import functools
import re
import unicodedata
from collections.abc import Collection, Sequence
from typing import Any

from faker import Faker

from projects.appworld_ul.compiler.consistency import APPWORLD_BANLIST, _matches_banlist
from projects.appworld_ul.compiler.schema_helpers import contains_purpose_leak, humanize_identifier

FAKER_LOCALES: tuple[str, ...] = (
    "en_US",
    "en_GB",
    "en_IN",
    "en_CA",
    "en_AU",
    "en_IE",
    "de_DE",
    "fr_FR",
    "es_ES",
    "es_MX",
    "it_IT",
    "nl_NL",
    "pt_BR",
    "pl_PL",
    "sv_SE",
)

_ORG_TLDS: tuple[str, ...] = ("org", "io", "net", "co")
_CAPABILITY_VERBS: tuple[str, ...] = (
    "batch_sync",
    "auto_reconcile",
    "bulk_export",
    "schedule_rollup",
    "smart_archive",
    "batch_verify",
    "auto_route",
    "fast_audit",
    "bulk_assign",
    "auto_dispatch",
)
_DOMAIN_TERM_STOPWORDS: frozenset[str] = frozenset(
    "and the for with from ops app apps table tables data system service services "
    "manager management portal hub record records item items log logs list entry entries".split()
)
_ORG_NOISE_WORDS: frozenset[str] = frozenset(
    "inc llc ltd plc gmbh ag sa sarl srl bv nv spa co corp and et und y e "
    "figli fils sons group groep gruppe holding holdings".split()
)
_RESERVED_NAMES: frozenset[str] = APPWORLD_BANLIST | frozenset({"dana", "whitfield", "northgate"})
_SURNAME_PARTICLES: frozenset[str] = frozenset(
    "van von de da del della der den di du la le dos das st san mc mac ten ter te".split()
)
_TRAILING_PARENS_RE = re.compile(r"(?:\s*\([^()]*\))+\s*$")
_WORD_ALPHA_RE = re.compile(r"[A-Za-z]{2,}")


@functools.lru_cache(maxsize=32)
def _get_locale_faker(locale: str) -> Faker:
    return Faker(locale)


def _seeded_faker(seed: int, locale: str | None = None) -> Faker:
    chosen = str(locale).strip() if locale else ""
    if chosen:
        try:
            fk = _get_locale_faker(chosen)
        except Exception:
            fk = _get_locale_faker(FAKER_LOCALES[abs(seed) % len(FAKER_LOCALES)])
    else:
        fk = _get_locale_faker(FAKER_LOCALES[abs(seed) % len(FAKER_LOCALES)])
    mixed = ((abs(seed) + 1) * 2654435761) & 0xFFFFFFFF
    fk.seed_instance(mixed)
    return fk


def to_ascii_text(text: Any) -> str:
    """Normalize ``text`` to clean SQLite/JSON/prompt-safe printable ASCII."""
    raw = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    raw = re.sub(r"[\x00-\x1f\x7f\"'`]+", " ", raw)
    return re.sub(r"\s+", " ", raw).strip()


def to_ascii_slug(text: Any, *, sep: str = "") -> str:
    """Convert ``text`` into a lowercase ASCII alphanumeric slug."""
    tokens = re.findall(r"[a-z0-9]+", to_ascii_text(text).lower())
    return sep.join(tokens)


def strip_trailing_parenthetical(text: Any) -> str:
    """Strip one or more trailing ``(...)`` qualifier tags from ``text``."""
    return _TRAILING_PARENS_RE.sub("", str(text or "")).strip()


def append_qualifier_tag(base: Any, tag: Any) -> str:
    """Attach ``(tag)`` to ``base`` after stripping any existing trailing parentheticals."""
    clean_base = strip_trailing_parenthetical(to_ascii_text(base))
    clean_tag = to_ascii_text(tag).strip("()[] ")
    if not clean_tag:
        return clean_base
    if not clean_base:
        return clean_tag
    return f"{clean_base} ({clean_tag})"


def _contains_word_ci(text: str, token: str) -> bool:
    tok = token.strip()
    if not tok:
        return False
    return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])", text, re.IGNORECASE))


def is_safe_synthetic_text(text: Any) -> bool:
    """Return True when ``text`` is non-empty clean ASCII free of purpose leaks and AppWorld banlist hits."""
    clean = to_ascii_text(text)
    if not clean:
        return False
    if contains_purpose_leak(clean) is not None:
        return False
    if _matches_banlist(clean, _RESERVED_NAMES) is not None:
        return False
    low = clean.lower()
    return "dana whitfield" not in low and "northgate" not in low


def _clean_name_token(raw: str, *, skip_particles: bool = False) -> str:
    tokens = [t for t in _WORD_ALPHA_RE.findall(to_ascii_text(raw)) if len(t) >= 2]
    if not tokens:
        return ""
    if skip_particles:
        non_particles = [t for t in tokens if t.lower() not in _SURNAME_PARTICLES]
        if not non_particles:
            return ""
        tok = non_particles[-1]
    else:
        tok = tokens[0]
    return tok[0].upper() + tok[1:].lower()


def fake_person_name(seed: int, *, existing: Collection[str] = (), locale: str | None = None) -> str:
    """Generate a deterministic, multi-locale ASCII person name avoiding ``existing`` and leaks."""
    existing_lower = {str(x).strip().lower() for x in existing if str(x).strip()}
    for attempt in range(64):
        fk = _seeded_faker(seed * 997 + attempt * 37, locale=locale)
        first = _clean_name_token(fk.first_name())
        last = _clean_name_token(fk.last_name(), skip_particles=True)
        if not first or not last or first.lower() == last.lower():
            continue
        cand = f"{first} {last}"
        if cand.lower() not in existing_lower and is_safe_synthetic_text(cand):
            return cand
    fk_a = _seeded_faker(seed * 997 + 1009, locale=locale)
    fk_b = _seeded_faker(seed * 997 + 2017, locale=locale)
    first = _clean_name_token(fk_a.first_name()) or "Jordan"
    last = _clean_name_token(fk_b.last_name(), skip_particles=True) or "Patel"
    return f"{first} {last}"


def fake_surname_pair(seed: int, *, avoid_text: str = "") -> tuple[str, str]:
    """Generate two distinct deterministic multi-locale ASCII surnames not present in ``avoid_text``."""
    picked: list[str] = []
    seen_lower: set[str] = set()
    for attempt in range(64):
        fk = _seeded_faker(seed * 991 + attempt * 43 + len(picked) * 7)
        last = _clean_name_token(fk.last_name(), skip_particles=True)
        if not last or len(last) < 3 or last.lower() in seen_lower:
            continue
        if _contains_word_ci(avoid_text, last) or not is_safe_synthetic_text(last):
            continue
        picked.append(last)
        seen_lower.add(last.lower())
        if len(picked) == 2:
            return picked[0], picked[1]
    return ("Kowalski", "Sorensen")


def fake_org_identity(seed: int, *, locale: str | None = None) -> tuple[str, str, str]:
    """Generate deterministic ``(org_display, org_slug, email_domain)`` using multi-locale Faker."""
    tld = _ORG_TLDS[abs(seed) % len(_ORG_TLDS)]
    for attempt in range(48):
        fk = _seeded_faker(seed * 887 + attempt * 29, locale=locale)
        raw_company = to_ascii_text(fk.company())
        words = [w for w in _WORD_ALPHA_RE.findall(raw_company) if len(w) >= 3 and w.lower() not in _ORG_NOISE_WORDS]
        if not words:
            words = [w for w in _WORD_ALPHA_RE.findall(to_ascii_text(fk.city())) if len(w) >= 3]
        if not words:
            continue
        chosen = words[:2] if len(words) >= 2 and len("".join(words[:2])) <= 18 else words[:1]
        org_display = " ".join(w[0].upper() + w[1:].lower() for w in chosen)
        org_slug = to_ascii_slug("".join(chosen))
        if len(org_slug) < 4:
            suffix = to_ascii_slug(fk.word())[:5] or "ops"
            org_slug = f"{org_slug}{suffix}"
        email_domain = f"{org_slug}.{tld}"
        if is_safe_synthetic_text(org_display) and is_safe_synthetic_text(org_slug):
            return org_display, org_slug, email_domain
    return ("Meridian Works", "meridianworks", f"meridianworks.{tld}")


def fake_email(person_name: str, email_domain: str, *, suffix: str = "") -> str:
    """Build an ASCII-safe email address from ``person_name`` and ``email_domain``."""
    parts = [p for p in re.findall(r"[a-z0-9]+", to_ascii_text(person_name).lower()) if p]
    local = ".".join(parts[:2]) if parts else "member"
    clean_suf = to_ascii_slug(suffix)
    if clean_suf:
        local = f"{local}.{clean_suf}"
    clean_dom = to_ascii_text(email_domain).lower().strip("@ ") or "example.org"
    return f"{local}@{clean_dom}"


def extract_world_domain_terms(world_ir: Any) -> tuple[str, ...]:
    """Extract clean English domain vocabulary words from a ``WorldIR``."""
    raw_sources: list[str] = []
    if world_ir is None:
        return ()
    if getattr(world_ir, "domain", ""):
        raw_sources.append(str(world_ir.domain))
    for tag in getattr(world_ir, "domain_tags", ()) or ():
        raw_sources.append(str(tag))
    for app in getattr(world_ir, "apps", ()) or ():
        if getattr(app, "name", ""):
            raw_sources.append(str(app.name))
        for tbl in getattr(app, "tables", ()) or ():
            if getattr(tbl, "name", ""):
                raw_sources.append(str(tbl.name))
    terms: list[str] = []
    seen: set[str] = set()
    for src in raw_sources:
        for tok in humanize_identifier(src).split():
            if len(tok) < 3 or tok in _DOMAIN_TERM_STOPWORDS or tok in seen:
                continue
            if is_safe_synthetic_text(tok):
                seen.add(tok)
                terms.append(tok)
    return tuple(terms)


def fake_modifier(seed: int, *, existing: Collection[str] = ()) -> str:
    """Generate a short deterministic location/branch/unit modifier via multi-locale Faker."""
    existing_lower = {str(x).strip().lower() for x in existing if str(x).strip()}
    for attempt in range(48):
        fk = _seeded_faker(seed * 733 + attempt * 31)
        raw = fk.city() if attempt % 2 == 0 else fk.street_name()
        words = [w for w in _WORD_ALPHA_RE.findall(to_ascii_text(raw)) if len(w) >= 3]
        if not words:
            continue
        cand = " ".join(w[0].upper() + w[1:].lower() for w in words[:2])
        if cand.lower() not in existing_lower and is_safe_synthetic_text(cand):
            return cand
    return f"Unit {(abs(seed) % 89) + 11}"


def fake_record_title(
    seed: int,
    *,
    domain_terms: Sequence[str] = (),
    existing: Collection[str] = (),
) -> str:
    """Synthesize a deterministic domain-flavored record title avoiding ``existing`` and leaks."""
    existing_lower = {str(x).strip().lower() for x in existing if str(x).strip()}
    clean_terms = [t for t in domain_terms if len(t) >= 3 and is_safe_synthetic_text(t)]
    for attempt in range(48):
        fk = _seeded_faker(seed * 619 + attempt * 23)
        city_words = [w for w in _WORD_ALPHA_RE.findall(to_ascii_text(fk.city())) if len(w) >= 3]
        place = city_words[0].capitalize() if city_words else f"Sector{(abs(seed) + attempt) % 19 + 1}"
        if clean_terms:
            noun = clean_terms[(abs(seed) + attempt) % len(clean_terms)].capitalize()
        else:
            w_tokens = [w for w in _WORD_ALPHA_RE.findall(to_ascii_text(fk.word())) if len(w) >= 3]
            noun = w_tokens[0].capitalize() if w_tokens else "Schedule"
        cand = f"{place} {noun}"
        if cand.lower() not in existing_lower and is_safe_synthetic_text(cand):
            return cand
    return f"Field Record {(abs(seed) % 899) + 100}"


def fake_qualifier_pair(
    seed: int,
    *,
    is_person: bool = False,
    avoid_text: str = "",
) -> tuple[str, str]:
    """Generate a contrasting 2-tuple qualifier using multi-locale Faker without hardcoded narrow tables."""
    picked: list[str] = []
    seen_lower: set[str] = set()
    for attempt in range(64):
        fk = _seeded_faker(seed * 547 + attempt * 19 + len(picked) * 11)
        raw = fk.city() if not is_person else (fk.city() if attempt % 2 == 0 else fk.street_name())
        words = [w for w in _WORD_ALPHA_RE.findall(to_ascii_text(raw)) if len(w) >= 3]
        if not words:
            continue
        cand = words[0][0].upper() + words[0][1:].lower()
        if cand.lower() in seen_lower or _contains_word_ci(avoid_text, cand) or not is_safe_synthetic_text(cand):
            continue
        picked.append(cand)
        seen_lower.add(cand.lower())
        if len(picked) == 2:
            return picked[0], picked[1]
    return ("North", "South")


def fake_capability_prefix(
    seed: int,
    *,
    domain_terms: Sequence[str] = (),
    existing: Collection[str] = (),
) -> str:
    """Synthesize a plausible snake_case missing capability verb/prefix for ``F4``."""
    existing_lower = {str(x).strip().lower() for x in existing if str(x).strip()}
    clean_terms = [to_ascii_slug(t) for t in domain_terms if len(to_ascii_slug(t)) >= 3]
    for attempt in range(len(_CAPABILITY_VERBS) * 2):
        verb = _CAPABILITY_VERBS[(abs(seed) + attempt) % len(_CAPABILITY_VERBS)]
        if attempt >= len(_CAPABILITY_VERBS) and clean_terms:
            term = clean_terms[(abs(seed) + attempt) % len(clean_terms)]
            cand = f"{verb}_{term}"
        else:
            cand = verb
        if cand.lower() not in existing_lower and is_safe_synthetic_text(cand):
            return cand
    return f"batch_handle_{(abs(seed) % 89) + 11}"
