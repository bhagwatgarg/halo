"""Config-driven loader and deterministic samplers for ``configs/datagen_axes.yaml``."""

from __future__ import annotations

import functools
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from faker import Faker

from projects.appworld_ul.compiler.fake_data import is_safe_synthetic_text, to_ascii_text

DEFAULT_AXES_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "datagen_axes.yaml"


@dataclass(frozen=True)
class RegionSpec:
    """Regional localization coordinates loaded from ``datagen_axes.yaml``."""

    code: str
    faker_locale: str
    currency: str
    timezone: str
    tz_offset_hours: float
    unit_system: str
    date_style: str
    cities: tuple[str, ...] = ()
    use_region_cities: bool = False


@functools.lru_cache(maxsize=4)
def _load_yaml_cached(path_str: str) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path_str).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {path_str!r}, got {type(raw).__name__}.")
    return raw


def load_datagen_axes(path: Path | str | None = None) -> dict[str, Any]:
    """Load and cache the declarative data-generation axes YAML."""
    resolved = Path(path).resolve() if path is not None else DEFAULT_AXES_CONFIG_PATH.resolve()
    return _load_yaml_cached(str(resolved))


def get_region_specs(config: Mapping[str, Any] | None = None) -> dict[str, RegionSpec]:
    """Return ``{region_code: RegionSpec}`` parsed from the axes config."""
    cfg = config if config is not None else load_datagen_axes()
    raw_regions = cfg.get("regions") or {}
    out: dict[str, RegionSpec] = {}
    for code, entry in raw_regions.items():
        if not isinstance(entry, Mapping):
            continue
        out[str(code)] = RegionSpec(
            code=str(code),
            faker_locale=str(entry["faker_locale"]),
            currency=str(entry["currency"]),
            timezone=str(entry["timezone"]),
            tz_offset_hours=float(entry.get("tz_offset_hours", 0.0)),
            unit_system=str(entry["unit_system"]),
            date_style=str(entry["date_style"]),
            cities=tuple(str(c) for c in (entry.get("cities") or ())),
            use_region_cities=bool(entry.get("use_region_cities", False)),
        )
    if not out:
        raise ValueError("datagen_axes.yaml must declare at least one region.")
    return out


def _weighted_choice(
    rng: random.Random, weights_map: Mapping[Any, Any], *, allowed: Sequence[Any] | None = None
) -> Any:
    items = [(k, float(v)) for k, v in weights_map.items() if float(v) > 0 and (allowed is None or k in allowed)]
    if not items:
        if allowed:
            return allowed[rng.randrange(len(allowed))]
        raise ValueError("Empty weighted choice pool.")
    total = sum(w for _, w in items)
    r = rng.random() * total
    acc = 0.0
    for key, w in items:
        acc += w
        if r <= acc:
            return key
    return items[-1][0]


@functools.lru_cache(maxsize=32)
def _cached_faker(locale: str) -> Faker:
    return Faker(locale)


def _seeded_locale_faker(locale: str, seed: int) -> Faker:
    fk = _cached_faker(locale)
    fk.seed_instance(((abs(seed) + 1) * 2654435761) & 0xFFFFFFFF)
    return fk


def sample_region(seed: int, *, config: Mapping[str, Any] | None = None) -> RegionSpec:
    """Deterministically sample one global region from ``datagen_axes.yaml``."""
    specs = get_region_specs(config)
    codes = list(specs.keys())
    rng = random.Random(seed * 4099 + 17)
    return specs[codes[rng.randrange(len(codes))]]


def sample_setting_kind(seed: int, *, config: Mapping[str, Any] | None = None) -> Literal["personal", "work"]:
    """Deterministically sample ``personal`` vs ``work`` according to ``setting_mix``."""
    cfg = config if config is not None else load_datagen_axes()
    mix = cfg.get("setting_mix") or {"personal": 0.45, "work": 0.55}
    rng = random.Random(seed * 5231 + 29)
    chosen = str(_weighted_choice(rng, mix))
    return "personal" if chosen == "personal" else "work"


def sample_occupation_and_city(seed: int, region: RegionSpec) -> tuple[str, str]:
    """Sample a clean ASCII English Faker occupation (634+ built-in jobs) and region-grounded city."""
    rng = random.Random(seed * 6133 + 41)
    occupation = "Operations Coordinator"
    for attempt in range(16):
        fk_job = _seeded_locale_faker("en_US", seed * 997 + attempt * 37)
        cand = to_ascii_text(fk_job.job())
        if cand and is_safe_synthetic_text(cand):
            occupation = cand
            break

    city = ""
    if not region.use_region_cities:
        for attempt in range(12):
            fk_city = _seeded_locale_faker(region.faker_locale, seed * 881 + attempt * 31)
            cand_city = to_ascii_text(fk_city.city())
            if cand_city and len(cand_city) >= 3 and is_safe_synthetic_text(cand_city):
                city = cand_city
                break
    if not city and region.cities:
        city = region.cities[rng.randrange(len(region.cities))]
    if not city:
        city = "Austin"
    return occupation, city


def sample_writing_profile(
    seed: int,
    *,
    b_task: int | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sample the 5 concrete writing-behavior levers plus ``B_persona`` with soft-coupling to ``b_task``."""
    cfg = config if config is not None else load_datagen_axes()
    wb = cfg.get("writing_behavior") or {}
    bp_cfg = wb.get("b_persona") or {}
    rng = random.Random(seed * 7321 + 53)

    hi_polish = list(bp_cfg.get("high_friction_polish") or ("lowercase_chat_shorthand", "rushed_mobile_minor_typos"))
    hi_att = list(bp_cfg.get("high_friction_attitude") or ("rushed_impatient", "mildly_frustrated"))
    polish_weights = wb.get("writing_polish") or {"clean_standard": 1.0}
    att_weights = wb.get("attitude") or {"matter_of_fact": 1.0}
    lo_polish = [k for k in polish_weights if k not in hi_polish] or ["clean_standard"]
    lo_att = [k for k in att_weights if k not in hi_att] or ["matter_of_fact"]

    if b_task == 0:
        zero_p = float(bp_cfg.get("clean_b_task_zero_prob", 0.85))
        b_persona = 0 if rng.random() < zero_p else 1
    else:
        nz_weights = bp_cfg.get("nonzero_b_task_weights") or {0: 0.40, 1: 0.40, 2: 0.20}
        b_persona = int(_weighted_choice(rng, nz_weights))

    if b_persona == 0:
        writing_polish = str(_weighted_choice(rng, polish_weights, allowed=lo_polish))
        attitude = str(_weighted_choice(rng, att_weights, allowed=lo_att))
    elif b_persona == 1:
        if rng.random() < 0.5:
            writing_polish = str(_weighted_choice(rng, polish_weights, allowed=hi_polish))
            attitude = str(_weighted_choice(rng, att_weights, allowed=lo_att))
        else:
            writing_polish = str(_weighted_choice(rng, polish_weights, allowed=lo_polish))
            attitude = str(_weighted_choice(rng, att_weights, allowed=hi_att))
    else:
        writing_polish = str(_weighted_choice(rng, polish_weights, allowed=hi_polish))
        attitude = str(_weighted_choice(rng, att_weights, allowed=hi_att))

    return {
        "B_persona": b_persona,
        "length_style": str(_weighted_choice(rng, wb.get("length_style") or {"short_note": 1.0})),
        "reference_style": str(_weighted_choice(rng, wb.get("reference_style") or {"casual_shorthand": 1.0})),
        "date_ref_style": str(_weighted_choice(rng, wb.get("date_ref_style") or {"exact_date": 1.0})),
        "writing_polish": writing_polish,
        "attitude": attitude,
        "turn2_style": str(_weighted_choice(rng, wb.get("turn2_style") or {"brief_busy": 1.0})),
    }


def sample_app_dialect_overrides(
    seed: int,
    *,
    app_index: int,
    world_axes: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sample optional per-app vendor dialect overrides so apps in one world can have distinct API shapes."""
    cfg = config if config is not None else load_datagen_axes()
    pad = cfg.get("per_app_dialects") or {}
    rng = random.Random(seed * 8297 + app_index * 131 + 7)
    prob = float(pad.get("override_probability", 0.65))

    # App 0 inherits world defaults so world-level axis telemetry remains anchored; secondary apps diversify.
    if app_index == 0 or rng.random() >= prob:
        return {}

    overrides: dict[str, Any] = {}
    for key in ("response_dialect", "error_dialect", "api_messiness", "page_size"):
        wmap = pad.get(key)
        if not isinstance(wmap, Mapping) or not wmap:
            continue
        raw_val = _weighted_choice(rng, wmap)
        val: Any = int(raw_val) if key == "page_size" else str(raw_val)
        if val != world_axes.get(key):
            overrides[key] = val
    return overrides
