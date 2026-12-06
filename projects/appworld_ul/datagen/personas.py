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
_PERSONAL_OCCS = (
    "software engineer", "registered nurse", "coffee shop barista", "high school teacher",
    "product designer", "stay-at-home parent", "freelance chef", "independent illustrator",
    "elementary music teacher", "freelance photographer", "graduate student", "community baker",
    "physical therapist", "architectural drafter", "botanical gardener",
)
_WORK_OCCS = ("operations coordinator", "finance analyst", "facilities manager", "dispatch lead", "procurement specialist", "clinical compliance officer", "inventory supervisor", "customer operations manager")
PERSONAL_DOMAIN_CATS = frozenset({"personal_apps", "consumer_everyday", "personal_finance_hobbies", "hospitality_travel", "creative_media"})
WORK_DOMAIN_CATS = frozenset({"ops_enterprise", "ops_logistics"})
_DEFAULT_WRITING_NOISE: dict[str, float] = {"clean": 0.70, "lowercase_casual": 0.30}


def to_ascii_text(text: str) -> str:
    return unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii").strip()


def to_ascii_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", to_ascii_text(text).lower())


def is_safe_synthetic_text(text: str) -> bool:
    val = str(text or "").strip()
    return bool(val) and contains_purpose_leak(val) is None and not _SAFE_BLOCK_RE.search(val)


def is_iso_datetime_literal(text: Any) -> bool:
    return isinstance(text, str) and bool(_ISO_DT_RE.match(text.strip()))


def format_human_datetime(iso_str: str, *, date_style: str = "MM/DD/YYYY") -> str:
    try:
        dt = datetime.fromisoformat(iso_str.strip())
    except ValueError:
        return iso_str
    t_part = f"{dt.strftime('%I').lstrip('0') or '12'}:{dt.strftime('%M')} {dt.strftime('%p')}"
    month = dt.strftime("%B")
    return f"{dt.day} {month} {dt.year} at {t_part}" if date_style.startswith(("DD/", "DD.")) else f"{month} {dt.day}, {dt.year} at {t_part}"


def format_relative_datetime(iso_str: str, world_now: str) -> str:
    try:
        dt, now_dt = datetime.fromisoformat(iso_str.strip()), datetime.fromisoformat(world_now.strip())
    except ValueError:
        return format_human_datetime(iso_str)
    delta = (dt.date() - now_dt.date()).days
    t_part = f"{dt.strftime('%I').lstrip('0') or '12'}:{dt.strftime('%M')} {dt.strftime('%p')}"
    if delta in (-1, 0, 1):
        return f"{ {-1: 'yesterday', 0: 'today', 1: 'tomorrow'}[delta] } at {t_part}"
    if 2 <= delta <= 6:
        return f"in {delta} days at {t_part}"
    if -6 <= delta <= -2:
        return f"{abs(delta)} days ago at {t_part}"
    return format_human_datetime(iso_str)


@lru_cache(maxsize=8)
def load_persona_config(config_path: str | Path | None = None) -> dict[str, Any]:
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
    target, acc = rng.random() * total, 0.0
    for key, w in items:
        acc += max(0.0, float(w))
        if target <= acc:
            return key
    return items[-1][0]


@dataclass(frozen=True)
class RegionSpec:
    code: str
    faker_locale: str
    currency: str
    timezone: str
    tz_offset_hours: float
    date_style: str
    fallback_cities: tuple[str, ...] = ()


@dataclass(frozen=True)
class PersonaProfile:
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
    writing_noise: str = "clean"
    domain_category: str = ""

    def owner_profile_dict(self) -> dict[str, str]:
        return {"name": self.name, "email": self.email, "handle": self.handle, "role": self.occupation, "timezone": self.region.timezone}

    def persona_card_dict(self, backstory: str = "") -> dict[str, Any]:
        return {
            "backstory": backstory, "setting_kind": self.setting_kind, "occupation": self.occupation,
            "region": self.region.code, "city": self.city, "currency": self.region.currency,
            "unit_system": "imperial" if self.region.code == "us" else "metric",
            "date_style": self.region.date_style, "B_persona": 1 if self.disclosure == "drip_half_info" else 0,
            "length_style": "one_line_ping" if self.patience_and_tone in ("terse_busy", "casual_mobile") else ("detailed_with_context" if self.disclosure == "over_explainer" else "short_note"),
            "reference_style": "casual_shorthand" if self.patience_and_tone == "casual_mobile" else "exact_id",
            "date_ref_style": self.date_ref_style,
            "writing_polish": "lowercase_chat_shorthand" if self.patience_and_tone == "casual_mobile" else "clean_standard",
            "attitude": {"impatient_pushback": "rushed_impatient", "calm_clear": "warm_polite"}.get(self.patience_and_tone, "matter_of_fact"),
            "turn2_style": "helpful_with_context" if self.disclosure == "over_explainer" else "terse_one_liner",
        }

    def persona_context_dict(self, backstory: str = "") -> dict[str, Any]:
        story = backstory.strip() or f"{self.name} works as a {self.occupation} in {self.city}."
        return {
            "owner_name": self.name, "preset": self.preset, "disclosure": self.disclosure,
            "memory_reliability": self.memory_reliability, "scrutiny": self.scrutiny,
            "patience_and_tone": self.patience_and_tone, "date_ref_style": self.date_ref_style,
            "writing_noise": self.writing_noise, "setting_kind": self.setting_kind,
            **({"domain_category": self.domain_category} if self.domain_category else {}),
            "occupation": self.occupation, "region": self.region.code,
            "city": self.city, "currency": self.region.currency, "date_style": self.region.date_style,
            "world_now": self.world_now, "backstory": story,
        }

    def with_task_levers(
        self,
        seed: int,
        *,
        task_category: str | None = None,
        has_non_confirm_k: bool = False,
        config_path: str | Path | None = None,
    ) -> PersonaProfile:
        """Return a copy keeping owner/region/city/occupation fixed while sampling fresh per-task behavioral levers."""
        cfg = load_persona_config(config_path)
        rng = random.Random(abs(seed) * 4099 + sum(ord(c) for c in self.name))
        presets, levers = cfg.get("presets") or {}, cfg["levers"]
        chosen = str(_weighted_pick(rng, {k: float(v.get("weight", 1.0)) for k, v in presets.items()})) if presets and rng.random() < 0.70 else None
        if chosen and chosen in presets:
            pc = presets[chosen]
            disc, mem, scrut, pat, pname = str(pc["disclosure"]), str(pc["memory_reliability"]), str(pc["scrutiny"]), str(pc["patience_and_tone"]), chosen
        else:
            disc, mem, scrut, pat = (str(_weighted_pick(rng, levers[k])) for k in ("disclosure", "memory_reliability", "scrutiny", "patience_and_tone"))
            pname = "custom_sampled"
        del has_non_confirm_k
        if disc == "drip_half_info":
            disc = str(_weighted_pick(rng, {"direct": 0.65, "over_explainer": 0.35}))
        noise = str(_weighted_pick(rng, levers.get("writing_noise") or _DEFAULT_WRITING_NOISE))
        if noise in ("typos_abbrev", "rambling_voice"):
            noise = "clean" if rng.random() < 0.6 else "lowercase_casual"
        date_ref = str(_weighted_pick(rng, cfg.get("date_ref_style", {"exact_date": 0.5, "relative_human": 0.5})))
        return PersonaProfile(
            name=self.name, email=self.email, handle=self.handle, occupation=self.occupation,
            setting_kind=self.setting_kind, region=self.region, city=self.city, world_now=self.world_now,
            preset=pname, disclosure=disc, memory_reliability=mem, scrutiny=scrut,
            patience_and_tone=pat, date_ref_style=date_ref, writing_noise=noise, domain_category=self.domain_category,
        )

    def world_persona_variants(
        self,
        count: int = 4,
        seed: int = 0,
        *,
        config_path: str | Path | None = None,
    ) -> list[PersonaProfile]:
        """Build ``count`` (typically 3-4) distinct persona styles per world while preserving owner_profile/auth."""
        n = max(1, int(count))
        cfg = load_persona_config(config_path)
        rng = random.Random(abs(seed) * 6151 + sum(ord(c) for c in self.name))
        presets = dict(cfg.get("presets") or {})
        levers = cfg["levers"]
        preset_names = list(presets.keys())
        rng.shuffle(preset_names)
        noise_keys = [k for k in (levers.get("writing_noise") or _DEFAULT_WRITING_NOISE) if k not in ("typos_abbrev", "rambling_voice")] or ["clean", "lowercase_casual"]
        rng.shuffle(noise_keys)
        tone_keys = list((levers.get("patience_and_tone") or {}).keys()) or ["terse_busy", "casual_mobile", "impatient_pushback", "calm_clear"]
        rng.shuffle(tone_keys)
        region_codes = sorted(cfg["regions"])
        rng.shuffle(region_codes)
        date_styles = list((cfg.get("date_ref_style") or {"exact_date": 0.5, "relative_human": 0.5}).keys())

        variants: list[PersonaProfile] = []
        used_sigs: set[tuple[str, str, str]] = set()
        for idx in range(n):
            if idx == 0:
                variants.append(self)
                used_sigs.add((self.patience_and_tone, self.writing_noise, self.region.code))
                continue
            pname = preset_names[idx % len(preset_names)] if preset_names else "custom_sampled"
            pc = presets.get(pname) or {}
            disc = str(pc.get("disclosure") or "direct")
            if disc == "drip_half_info":
                disc = "direct"
            mem = str(pc.get("memory_reliability") or "accurate")
            scrut = str(pc.get("scrutiny") or "trusting")
            pat = str(tone_keys[idx % len(tone_keys)])
            noise = str(noise_keys[idx % len(noise_keys)])
            rcode = region_codes[idx % len(region_codes)]
            if (pat, noise, rcode) in used_sigs:
                rcode = region_codes[(idx + 1) % len(region_codes)]
                noise = str(noise_keys[(idx + 1) % len(noise_keys)])
            rc = cfg["regions"][rcode]
            reg = RegionSpec(
                code=rcode,
                faker_locale=str(rc["faker_locale"]),
                currency=str(rc["currency"]),
                timezone=str(rc["timezone"]),
                tz_offset_hours=float(rc["tz_offset_hours"]),
                date_style=str(rc["date_style"]),
                fallback_cities=tuple(str(c) for c in (rc.get("fallback_cities") or ())),
            )
            date_ref = str(date_styles[idx % len(date_styles)])
            used_sigs.add((pat, noise, rcode))
            variants.append(
                PersonaProfile(
                    name=self.name,
                    email=self.email,
                    handle=self.handle,
                    occupation=self.occupation,
                    setting_kind=self.setting_kind,
                    region=reg,
                    city=self.city,
                    world_now=self.world_now,
                    preset=pname,
                    disclosure=disc,
                    memory_reliability=mem,
                    scrutiny=scrut,
                    patience_and_tone=pat,
                    date_ref_style=date_ref,
                    writing_noise=noise,
                    domain_category=self.domain_category,
                )
            )
        return variants


def _faker_for(locale: str, seed: int) -> Faker:
    fk = Faker(locale)
    fk.seed_instance(abs(seed) + 1)
    return fk


def fake_person_name(seed: int, *, locale: str = "en_US", existing: set[str] | None = None) -> str:
    taken = {s.lower() for s in (existing or set())}
    for off in range(18):
        fk = _faker_for(locale, seed + off * 37)
        name = f"{to_ascii_text(fk.first_name())} {to_ascii_text(fk.last_name())}".strip()
        if len(name.split()) >= 2 and name.lower() not in taken and is_safe_synthetic_text(name):
            return name
    fk = _faker_for("en_US", seed + 997)
    return f"{to_ascii_text(fk.first_name())} {to_ascii_text(fk.last_name())}".strip() or "Jordan Mercer"


def fake_org_identity(seed: int, *, locale: str = "en_US") -> tuple[str, str]:
    raw = to_ascii_text(_faker_for(locale, seed + 53).company()).replace(",", "").replace(".", "")
    org = " ".join([w for w in re.findall(r"[A-Za-z0-9]+", raw) if len(w) >= 2][:2]) or "Harbor Works"
    return org, f"{to_ascii_slug(org) or 'harborworks'}.org"


def fake_email(full_name: str, domain: str) -> str:
    parts = [s for p in full_name.split() if (s := to_ascii_slug(p))]
    return f"{'.'.join(parts[:2]) if parts else 'user'}@{domain}"


def sample_persona(
    seed: int,
    domain_hint: str = "",
    *,
    preset: str | None = None,
    domain_category: str | None = None,
    config_path: str | Path | None = None,
) -> PersonaProfile:
    cfg = load_persona_config(config_path)
    p_seed = abs(seed) * 7919 + sum(ord(c) for c in domain_hint)
    rng = random.Random(p_seed)
    rcode = sorted(cfg["regions"])[rng.randrange(len(cfg["regions"]))]
    rc = cfg["regions"][rcode]
    region = RegionSpec(code=rcode, faker_locale=str(rc["faker_locale"]), currency=str(rc["currency"]), timezone=str(rc["timezone"]), tz_offset_hours=float(rc["tz_offset_hours"]), date_style=str(rc["date_style"]), fallback_cities=tuple(str(c) for c in (rc.get("fallback_cities") or ())))
    presets, levers = cfg.get("presets") or {}, cfg["levers"]
    chosen = preset or (str(_weighted_pick(rng, {k: float(v.get("weight", 1.0)) for k, v in presets.items()})) if presets and rng.random() < 0.65 else None)
    if chosen and chosen in presets:
        pc = presets[chosen]
        disc, mem, scrut, pat, skind, pname = str(pc["disclosure"]), str(pc["memory_reliability"]), str(pc["scrutiny"]), str(pc["patience_and_tone"]), str(pc.get("setting_bias") or _weighted_pick(rng, cfg["setting_mix"])), chosen
    else:
        disc, mem, scrut, pat = (str(_weighted_pick(rng, levers[k])) for k in ("disclosure", "memory_reliability", "scrutiny", "patience_and_tone"))
        skind, pname = str(_weighted_pick(rng, cfg["setting_mix"])), "custom_sampled"

    if domain_category in PERSONAL_DOMAIN_CATS:
        skind = "personal"
    elif domain_category in WORK_DOMAIN_CATS:
        skind = "work"
    noise = str(_weighted_pick(rng, levers.get("writing_noise") or _DEFAULT_WRITING_NOISE))
    if noise in ("typos_abbrev", "rambling_voice"):
        noise = "clean" if rng.random() < 0.6 else "lowercase_casual"
    date_ref = str(_weighted_pick(rng, cfg.get("date_ref_style", {"exact_date": 0.5, "relative_human": 0.5})))
    occs = _PERSONAL_OCCS if skind == "personal" else _WORK_OCCS
    occ = occs[rng.randrange(len(occs))]
    if region.fallback_cities:
        city = region.fallback_cities[rng.randrange(len(region.fallback_cities))]
    else:
        raw_c = to_ascii_text(_faker_for(region.faker_locale, p_seed + 31).city())
        city = raw_c if (len(raw_c) >= 2 and is_safe_synthetic_text(raw_c)) else region.timezone.split("/")[-1].replace("_", " ")
    name = fake_person_name(p_seed, locale=region.faker_locale)
    _, edom = fake_org_identity(p_seed + 17, locale=region.faker_locale)
    parts = name.split()
    handle = to_ascii_slug(f"{parts[0][0]}{parts[-1]}") or "operator"
    email = fake_email(name, "mail-example.org" if skind == "personal" else edom)
    world_now = (datetime(2024, 3, 1, 8, 0, tzinfo=timezone(timedelta(hours=region.tz_offset_hours))) + timedelta(days=rng.randint(1, 820), minutes=rng.randint(0, 350))).isoformat()
    return PersonaProfile(name=name, email=email, handle=handle, occupation=occ, setting_kind=skind, region=region, city=city, world_now=world_now, preset=pname, disclosure=disc, memory_reliability=mem, scrutiny=scrut, patience_and_tone=pat, date_ref_style=date_ref, writing_noise=noise, domain_category=str(domain_category or ""))


def sample_domain_entry(domains: list[dict[str, Any]], seed: int, *, config_path: str | Path | None = None) -> dict[str, Any]:
    """Sample a domain entry weighted by ``datagen.domain_category_weights``."""
    weights = load_persona_config(config_path).get("datagen", {}).get("domain_category_weights") or {}
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for d in domains:
        by_cat.setdefault(str(d.get("category") or "other"), []).append(d)
    active = {c: float(w) for c, w in weights.items() if c in by_cat and float(w) > 0}
    rng = random.Random(abs(seed) * 211 + 37)
    if not active:
        return domains[rng.randrange(len(domains))]
    cat = str(_weighted_pick(rng, active))
    pool = by_cat[cat]
    return pool[rng.randrange(len(pool))]


def sample_target_category(seed: int, *, readonly: bool = False, config_path: str | Path | None = None) -> str:
    """Sample a target task category from ``datagen.category_quotas`` (restricting read-only W8 safely)."""
    quotas = dict(load_persona_config(config_path).get("datagen", {}).get("category_quotas") or {"underspecified": 0.25, "infeasible": 0.20, "confirmation": 0.15, "compositional": 0.25, "normal": 0.15})
    if readonly:
        quotas = {k: v for k, v in quotas.items() if k in ("normal", "underspecified", "infeasible")}
    return str(_weighted_pick(random.Random(abs(seed) * 223 + 41), quotas))


def sample_native_app_count(seed: int, *, config_path: str | Path | None = None) -> int:
    cfg = load_persona_config(config_path).get("datagen", {}).get("native_app_count") or {1: 0.15, 2: 0.25, 3: 0.30, 4: 0.20, 5: 0.10}
    return int(_weighted_pick(random.Random(abs(seed) * 151 + 7), cfg))


def sample_distractor_count(seed: int, *, config_path: str | Path | None = None) -> int:
    cfg = load_persona_config(config_path).get("datagen", {}).get("distractor_app_count") or {3: 0.10, 4: 0.30, 5: 0.35, 6: 0.25}
    return int(_weighted_pick(random.Random(abs(seed) * 163 + 19), cfg))


def sample_complexity_bucket(seed: int, *, config_path: str | Path | None = None) -> str:
    cfg = load_persona_config(config_path).get("datagen", {}).get("complexity_mix") or {"simple_single_app": 0.25, "readonly_qa": 0.15, "medium_multi_hop": 0.30, "hard_compositional": 0.30}
    return str(_weighted_pick(random.Random(abs(seed) * 179 + 29), cfg))


def sample_app_dialect_overrides(seed: int, num_apps: int, *, config_path: str | Path | None = None) -> list[dict[str, Any]]:
    cfg = load_persona_config(config_path)["per_app_dialects"]
    rng, prob = random.Random(abs(seed) * 97 + 13), float(cfg.get("override_probability", 0.65))
    return [
        {"response_dialect": str(_weighted_pick(rng, cfg["response_dialect"])), "error_dialect": str(_weighted_pick(rng, cfg["error_dialect"])), "api_messiness": str(_weighted_pick(rng, cfg["api_messiness"])), "page_size": int(_weighted_pick(rng, cfg["page_size"]))}
        if rng.random() < prob else {}
        for _ in range(num_apps)
    ]
