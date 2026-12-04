"""Orthogonal behavioral persona levers, 18 global locales, Faker hydration, and human date formatting."""

from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from faker import Faker

from projects.appworld_ul.compiler.schema_helpers import contains_purpose_leak

DEFAULT_PERSONA_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "persona_levers.yaml"

_ISO_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?$")
_SAFE_BLOCK_RE = re.compile(r"(?:\btest\d*\b|\bplaceholder\b|\blorem\b|\bipsum\b)", re.IGNORECASE)

_PERSONAL_OCCUPATIONS: tuple[str, ...] = (
    "independent illustrator",
    "elementary music teacher",
    "freelance photographer",
    "graduate student",
    "community baker",
    "physical therapist",
    "architectural drafter",
    "botanical gardener",
)
_WORK_OCCUPATIONS: tuple[str, ...] = (
    "operations coordinator",
    "finance analyst",
    "facilities manager",
    "dispatch lead",
    "procurement specialist",
    "clinical compliance officer",
    "inventory supervisor",
    "customer operations manager",
)


def to_ascii_text(text: str) -> str:
    """Fold Unicode characters into clean ASCII text."""
    return unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii").strip()


def to_ascii_slug(text: str) -> str:
    """Convert text into a lowercase ASCII alphanumeric slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "", to_ascii_text(text).lower())
    return cleaned


def is_safe_synthetic_text(text: str) -> bool:
    """Return True when synthetic text contains no purpose leaks or placeholder words."""
    val = str(text or "").strip()
    return bool(val) and contains_purpose_leak(val) is None and not _SAFE_BLOCK_RE.search(val)


def is_iso_datetime_literal(text: Any) -> bool:
    """Return True when ``text`` looks like a raw ISO-8601 timestamp string."""
    return isinstance(text, str) and bool(_ISO_DT_RE.match(text.strip()))


def format_human_datetime(iso_str: str, *, date_style: str = "MM/DD/YYYY") -> str:
    """Format an ISO timestamp into natural human phrasing without machine delimiters."""
    try:
        dt = datetime.fromisoformat(iso_str.strip())
    except ValueError:
        return iso_str
    hour12 = dt.strftime("%I").lstrip("0") or "12"
    time_part = f"{hour12}:{dt.strftime('%M')} {dt.strftime('%p')}"
    month_name = dt.strftime("%B")
    if date_style.startswith(("DD/", "DD.")):
        return f"{dt.day} {month_name} {dt.year} at {time_part}"
    return f"{month_name} {dt.day}, {dt.year} at {time_part}"


def format_relative_datetime(iso_str: str, world_now: str) -> str:
    """Express ``iso_str`` relative to ``world_now`` in casual human phrasing."""
    try:
        dt = datetime.fromisoformat(iso_str.strip())
        now_dt = datetime.fromisoformat(world_now.strip())
    except ValueError:
        return format_human_datetime(iso_str)
    delta_days = (dt.date() - now_dt.date()).days
    hour12 = dt.strftime("%I").lstrip("0") or "12"
    time_part = f"{hour12}:{dt.strftime('%M')} {dt.strftime('%p')}"
    if delta_days == 0:
        return f"today at {time_part}"
    if delta_days == 1:
        return f"tomorrow at {time_part}"
    if delta_days == -1:
        return f"yesterday at {time_part}"
    if 2 <= delta_days <= 6:
        return f"in {delta_days} days at {time_part}"
    if -6 <= delta_days <= -2:
        return f"{abs(delta_days)} days ago at {time_part}"
    return format_human_datetime(iso_str)


@lru_cache(maxsize=8)
def load_persona_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and cache ``configs/persona_levers.yaml``."""
    path = Path(config_path) if config_path is not None else DEFAULT_PERSONA_CONFIG_PATH
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict) or "regions" not in payload or "levers" not in payload:
        raise ValueError(f"Invalid persona_levers.yaml at {path}")
    return payload


def _weighted_pick(rng: random.Random, weights: dict[Any, float]) -> Any:
    items = list(weights.items())
    total = sum(max(0.0, float(w)) for _, w in items)
    if total <= 0.0:
        return items[0][0]
    target = rng.random() * total
    acc = 0.0
    for key, w in items:
        acc += max(0.0, float(w))
        if target <= acc:
            return key
    return items[-1][0]


@dataclass(frozen=True)
class RegionSpec:
    """Localized region settings sampled per world."""

    code: str
    faker_locale: str
    currency: str
    timezone: str
    tz_offset_hours: float
    date_style: str
    fallback_cities: tuple[str, ...] = ()


@dataclass(frozen=True)
class PersonaProfile:
    """Grounded owner identity plus orthogonal behavioral persona levers."""

    name: str
    email: str
    handle: str
    occupation: str
    setting_kind: str
    region: RegionSpec
    city: str
    world_now: str
    preset: str
    disclosure: str
    memory_reliability: str
    scrutiny: str
    patience_and_tone: str
    date_ref_style: str

    def owner_profile_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "email": self.email,
            "handle": self.handle,
            "role": self.occupation,
            "timezone": self.region.timezone,
        }

    def persona_card_dict(self, backstory: str = "") -> dict[str, Any]:
        length_map = {"terse_busy": "one_line_ping", "casual_mobile": "one_line_ping"}
        att_map = {"impatient_pushback": "rushed_impatient", "calm_clear": "warm_polite"}
        return {
            "backstory": backstory,
            "setting_kind": self.setting_kind,
            "occupation": self.occupation,
            "region": self.region.code,
            "city": self.city,
            "currency": self.region.currency,
            "unit_system": "imperial" if self.region.code == "us" else "metric",
            "date_style": self.region.date_style,
            "B_persona": 1 if self.disclosure == "drip_half_info" else 0,
            "length_style": length_map.get(
                self.patience_and_tone,
                "detailed_with_context" if self.disclosure == "over_explainer" else "short_note",
            ),
            "reference_style": "casual_shorthand" if self.patience_and_tone == "casual_mobile" else "exact_id",
            "date_ref_style": self.date_ref_style,
            "writing_polish": "lowercase_chat_shorthand" if self.patience_and_tone == "casual_mobile" else "clean_standard",
            "attitude": att_map.get(self.patience_and_tone, "matter_of_fact"),
            "turn2_style": (
                "helpful_with_context" if self.disclosure == "over_explainer" else "terse_one_liner"
            ),
        }

    def persona_context_dict(self, backstory: str = "") -> dict[str, Any]:
        return {
            "owner_name": self.name,
            "preset": self.preset,
            "disclosure": self.disclosure,
            "memory_reliability": self.memory_reliability,
            "scrutiny": self.scrutiny,
            "patience_and_tone": self.patience_and_tone,
            "date_ref_style": self.date_ref_style,
            "setting_kind": self.setting_kind,
            "occupation": self.occupation,
            "region": self.region.code,
            "city": self.city,
            "currency": self.region.currency,
            "date_style": self.region.date_style,
            "world_now": self.world_now,
            "backstory": backstory,
        }


def _faker_for(locale: str, seed: int) -> Faker:
    fk = Faker(locale)
    fk.seed_instance(abs(seed) + 1)
    return fk


def fake_person_name(seed: int, *, locale: str = "en_US", existing: set[str] | None = None) -> str:
    """Return a clean ASCII person name grounded in ``locale``."""
    taken = {s.lower() for s in (existing or set())}
    for offset in range(12):
        fk = _faker_for(locale, seed + offset * 37)
        name = f"{to_ascii_text(fk.first_name())} {to_ascii_text(fk.last_name())}".strip()
        if len(name.split()) >= 2 and name.lower() not in taken and is_safe_synthetic_text(name):
            return name
    return f"Jordan Mercer {abs(seed) % 90 + 10}"


def fake_org_identity(seed: int, *, locale: str = "en_US") -> tuple[str, str]:
    """Return ``(org_name, email_domain)`` grounded in ``locale``."""
    fk = _faker_for(locale, seed + 53)
    raw = to_ascii_text(fk.company()).replace(",", "").replace(".", "")
    words = [w for w in re.findall(r"[A-Za-z0-9]+", raw) if len(w) >= 2][:2]
    org = " ".join(words) or "Harbor Works"
    slug = to_ascii_slug(org) or "harborworks"
    return org, f"{slug}.org"


def fake_email(full_name: str, domain: str) -> str:
    """Build a deterministic lowercase ASCII email address from ``full_name`` and ``domain``."""
    parts = [to_ascii_slug(p) for p in full_name.split() if to_ascii_slug(p)]
    local = ".".join(parts[:2]) if parts else "user"
    return f"{local}@{domain}"


def sample_persona(
    seed: int,
    domain_hint: str = "",
    *,
    preset: str | None = None,
    config_path: str | Path | None = None,
) -> PersonaProfile:
    """Sample a localized owner identity and orthogonal behavioral persona levers."""
    cfg = load_persona_config(config_path)
    p_seed = abs(seed) * 7919 + sum(ord(c) for c in domain_hint)
    rng = random.Random(p_seed)

    regions_raw = cfg["regions"]
    region_code = sorted(regions_raw.keys())[rng.randrange(len(regions_raw))]
    rcfg = regions_raw[region_code]
    region = RegionSpec(
        code=region_code,
        faker_locale=str(rcfg["faker_locale"]),
        currency=str(rcfg["currency"]),
        timezone=str(rcfg["timezone"]),
        tz_offset_hours=float(rcfg["tz_offset_hours"]),
        date_style=str(rcfg["date_style"]),
        fallback_cities=tuple(str(c) for c in (rcfg.get("fallback_cities") or ())),
    )

    presets_cfg = cfg.get("presets") or {}
    levers_cfg = cfg["levers"]
    chosen_preset = preset
    if chosen_preset is None and presets_cfg and rng.random() < 0.65:
        chosen_preset = str(_weighted_pick(rng, {k: float(v.get("weight", 1.0)) for k, v in presets_cfg.items()}))

    if chosen_preset and chosen_preset in presets_cfg:
        pc = presets_cfg[chosen_preset]
        disclosure = str(pc["disclosure"])
        memory_rel = str(pc["memory_reliability"])
        scrutiny = str(pc["scrutiny"])
        patience = str(pc["patience_and_tone"])
        setting_kind = str(pc.get("setting_bias") or _weighted_pick(rng, cfg["setting_mix"]))
        preset_name = chosen_preset
    else:
        disclosure = str(_weighted_pick(rng, levers_cfg["disclosure"]))
        memory_rel = str(_weighted_pick(rng, levers_cfg["memory_reliability"]))
        scrutiny = str(_weighted_pick(rng, levers_cfg["scrutiny"]))
        patience = str(_weighted_pick(rng, levers_cfg["patience_and_tone"]))
        setting_kind = str(_weighted_pick(rng, cfg["setting_mix"]))
        preset_name = "custom_sampled"

    date_ref_style = str(_weighted_pick(rng, cfg.get("date_ref_style", {"exact_date": 0.5, "relative_human": 0.5})))
    occ_pool = _PERSONAL_OCCUPATIONS if setting_kind == "personal" else _WORK_OCCUPATIONS
    occupation = occ_pool[rng.randrange(len(occ_pool))]
    if region.fallback_cities:
        city = region.fallback_cities[rng.randrange(len(region.fallback_cities))]
    else:
        raw_city = to_ascii_text(_faker_for(region.faker_locale, p_seed + 31).city())
        city = raw_city if (len(raw_city) >= 2 and is_safe_synthetic_text(raw_city)) else region.timezone.split("/")[-1].replace("_", " ")

    full_name = fake_person_name(p_seed, locale=region.faker_locale)
    _, email_domain = fake_org_identity(p_seed + 17, locale=region.faker_locale)
    parts = full_name.split()
    handle = to_ascii_slug(f"{parts[0][0]}{parts[-1]}") or "operator"
    email = fake_email(full_name, "mail-example.org" if setting_kind == "personal" else email_domain)

    base_dt = datetime(2024, 3, 1, 8, 0, tzinfo=timezone(timedelta(hours=region.tz_offset_hours)))
    world_now = (base_dt + timedelta(days=rng.randint(1, 820), minutes=rng.randint(0, 350))).isoformat()

    return PersonaProfile(
        name=full_name,
        email=email,
        handle=handle,
        occupation=occupation,
        setting_kind=setting_kind,
        region=region,
        city=city,
        world_now=world_now,
        preset=preset_name,
        disclosure=disclosure,
        memory_reliability=memory_rel,
        scrutiny=scrutiny,
        patience_and_tone=patience,
        date_ref_style=date_ref_style,
    )


def sample_native_app_count(seed: int, *, config_path: str | Path | None = None) -> int:
    """Sample native app count (1..5) from ``datagen.native_app_count`` in ``persona_levers.yaml``."""
    cfg = load_persona_config(config_path).get("datagen", {}).get("native_app_count") or {1: 0.15, 2: 0.25, 3: 0.30, 4: 0.20, 5: 0.10}
    return int(_weighted_pick(random.Random(abs(seed) * 151 + 7), cfg))


def sample_distractor_count(seed: int, *, config_path: str | Path | None = None) -> int:
    """Sample distractor app count (0..6) from ``datagen.distractor_app_count`` in ``persona_levers.yaml``."""
    cfg = load_persona_config(config_path).get("datagen", {}).get("distractor_app_count") or {0: 0.15, 1: 0.20, 2: 0.25, 3: 0.15, 4: 0.10, 5: 0.10, 6: 0.05}
    return int(_weighted_pick(random.Random(abs(seed) * 163 + 19), cfg))


def sample_complexity_bucket(seed: int, *, config_path: str | Path | None = None) -> str:
    """Sample a task complexity bucket from ``datagen.complexity_mix`` in ``persona_levers.yaml``."""
    cfg = load_persona_config(config_path).get("datagen", {}).get("complexity_mix") or {
        "simple_single_app": 0.25,
        "readonly_qa": 0.15,
        "medium_multi_hop": 0.30,
        "hard_compositional": 0.30,
    }
    return str(_weighted_pick(random.Random(abs(seed) * 179 + 29), cfg))


def sample_app_dialect_overrides(
    seed: int,
    num_apps: int,
    *,
    config_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Sample diverse per-app dialect overrides using ``configs/persona_levers.yaml``."""
    cfg = load_persona_config(config_path)["per_app_dialects"]
    rng = random.Random(abs(seed) * 97 + 13)
    prob = float(cfg.get("override_probability", 0.65))
    out: list[dict[str, Any]] = []
    for _ in range(num_apps):
        if rng.random() < prob:
            out.append(
                {
                    "response_dialect": str(_weighted_pick(rng, cfg["response_dialect"])),
                    "error_dialect": str(_weighted_pick(rng, cfg["error_dialect"])),
                    "api_messiness": str(_weighted_pick(rng, cfg["api_messiness"])),
                    "page_size": int(_weighted_pick(rng, cfg["page_size"])),
                }
            )
        else:
            out.append({})
    return out
