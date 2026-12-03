"""3-Way Blind Prose Isolation (Calls 6A, 6B, 6C) with deterministic OfflineTemplateLLM and OpenAI adapter."""

import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

from projects.appworld_ul.compiler.providers import (
    CallBudgetTracker,
    resolve_provider_config,
    should_failover_http,
)
from projects.appworld_ul.compiler.schema import CoarsePromptSpec, KnowledgePairSpec, WorldIR
from projects.appworld_ul.compiler.schema_helpers import humanize_identifier
from projects.appworld_ul.compiler.secrets import SecretNotFoundError, redact_secrets
from projects.appworld_ul.scaffold.protocol import strip_think_blocks

_PROTECTED_SPAN_RE = re.compile(
    r"('[^'\n]*'|\"[^\"\n]*\"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+)"
)
_CAMEL_LOWER_TOKEN_RE = re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b")
_SNAKE_ALPHA_TOKEN_RE = re.compile(r"\b[a-z]{2,}(?:_[a-z]{2,})+\b")
_ISO_DT_STRIP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T[0-9:+.-]+)?\b")
_ISO_DT_LITERAL_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?$")
_RAW_ISO_IN_PROMPT_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?\b")
_RAW_PROG_COMP_RE = re.compile(r"(?:>=|<=|!=|==)")
_CAUSAL_THRESHOLD_RE = re.compile(
    r"\b(?:since|because)\s+(?:the\s+|its\s+|this\s+|that\s+)?[a-z0-9_ ,$€£¥-]{0,48}?"
    r"\b(?:at\s+least|at\s+or\s+above|above|over|or\s+more|or\s+higher|exceeds?|reaches?|meets?|threshold|limit)\b",
    re.IGNORECASE,
)
_CONDITIONAL_WORD_RE = re.compile(r"\b(?:if|when|whenever|should|in\s+case|assuming)\b", re.IGNORECASE)
_EMAIL_STRIP_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PATH_STRIP_RE = re.compile(r"/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+")
_NUM_LITERAL_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_]|\.\d)")

_COMPARATOR_ENGLISH_PATTERNS: dict[str, re.Pattern[str]] = {
    ">=": re.compile(
        r"(?:>=|at\s+least|or\s+more|or\s+higher|or\s+above|meets?\s+or\s+exceeds?|reaches?|"
        r"not\s+less\s+than|no\s+less\s+than)",
        re.IGNORECASE,
    ),
    "<=": re.compile(
        r"(?:<=|at\s+most|or\s+less|or\s+lower|or\s+below|no\s+more\s+than|not\s+more\s+than|up\s+to)",
        re.IGNORECASE,
    ),
    ">": re.compile(
        r"(?:(?<!=)>|more\s+than|greater\s+than|above|exceeds?|over)",
        re.IGNORECASE,
    ),
    "<": re.compile(
        r"(?:<(?!\=)|less\s+than|under|below|fewer\s+than)",
        re.IGNORECASE,
    ),
}


_COMPARATOR_TO_ENGLISH: dict[str, str] = {
    ">=": "at least",
    "<=": "at most",
    ">": "more than",
    "<": "less than",
}


def is_iso_datetime_literal(value: str) -> bool:
    """Return True iff ``value`` is a raw ISO-8601 datetime string with a ``T`` time separator."""
    return bool(_ISO_DT_LITERAL_RE.fullmatch(str(value or "").strip()))


def prompt_has_causal_threshold_bug(prompt: str) -> bool:
    """Return True if a conditional threshold prompt asserts the threshold causally ('since'/'because') or lacks a conditional."""
    text = str(prompt or "")
    if _CAUSAL_THRESHOLD_RE.search(text):
        return True
    return not _CONDITIONAL_WORD_RE.search(text)


def prompt_satisfies_comparator(prompt: str, comparator: str) -> bool:
    """Return True if ``prompt`` expresses ``comparator`` symbolically or via natural English."""
    text = str(prompt or "")
    pat = _COMPARATOR_ENGLISH_PATTERNS.get(comparator)
    if pat is not None:
        return bool(pat.search(text))
    return comparator in text


def _parse_tz_offset(tz_offset: str | None) -> timezone | None:
    if not tz_offset:
        return None
    raw = tz_offset.strip()
    if raw.upper() == "Z":
        return UTC
    m = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", raw)
    if not m:
        return None
    sign = 1 if m.group(1) == "+" else -1
    return timezone(timedelta(hours=sign * int(m.group(2)), minutes=sign * int(m.group(3))))


def format_human_time(dt: datetime, *, date_style: str = "YYYY-MM-DD") -> str:
    """Format a datetime's wall-clock time without seconds or timezone offsets."""
    if str(date_style or "").strip().upper() == "MM/DD/YYYY":
        hour12 = dt.hour % 12 or 12
        ampm = "AM" if dt.hour < 12 else "PM"
        return f"{hour12}:{dt.minute:02d} {ampm}"
    return f"{dt.hour:02d}:{dt.minute:02d}"


def format_human_datetime(
    iso_str: str,
    *,
    date_style: str = "YYYY-MM-DD",
    tz_offset: str | None = None,
) -> str:
    """Format an ISO-8601 date or datetime into natural human English without seconds or tz offsets."""
    raw = str(iso_str or "").strip()
    if not raw:
        return raw
    style = str(date_style or "YYYY-MM-DD").strip().upper()
    try:
        if "T" in raw:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            target_tz = _parse_tz_offset(tz_offset)
            if target_tz is not None and dt.tzinfo is not None:
                dt = dt.astimezone(target_tz)
            has_time = (dt.hour, dt.minute) != (0, 0)
            date_part = (
                f"{dt.strftime('%B')} {dt.day}, {dt.year}"
                if style == "MM/DD/YYYY"
                else f"{dt.day} {dt.strftime('%B')} {dt.year}"
            )
            if has_time:
                return f"{date_part} at {format_human_time(dt, date_style=style)}"
            return date_part
        d = date.fromisoformat(raw)
        if style == "MM/DD/YYYY":
            return f"{d.strftime('%B')} {d.day}, {d.year}"
        return f"{d.day} {d.strftime('%B')} {d.year}"
    except ValueError:
        return raw


def prompt_satisfies_schedule_intent(prompt: str, intent: Mapping[str, Any]) -> bool:
    """Return True iff ``prompt`` preserves a schedule date/time reference (exact, human, or relative)."""
    text = str(prompt or "")
    text_lower = text.lower()
    if not text_lower:
        return False

    val = str(intent.get("value") or "").strip()
    date_part = str(intent.get("date_part") or (val[:10] if len(val) >= 10 else "")).strip()
    human_val = str(intent.get("human_value") or "").strip()
    rel_val = str(intent.get("relative_value") or "").strip()

    for exact in (val, date_part, human_val, rel_val):
        if exact and exact.lower() in text_lower:
            return True

    if re.search(r"\b(?:5|five)\s+days?\s+ago\b", text_lower):
        return True

    parsed_date: date | None = None
    if date_part:
        try:
            parsed_date = date.fromisoformat(date_part)
        except ValueError:
            parsed_date = None
    if parsed_date is not None:
        month_full = parsed_date.strftime("%B").lower()
        month_abbr = parsed_date.strftime("%b").lower()
        day_num = parsed_date.day
        month_num = parsed_date.month
        weekday = str(intent.get("weekday") or parsed_date.strftime("%A")).strip().lower()

        if weekday and re.search(rf"\blast\s+{re.escape(weekday)}\b", text_lower):
            return True
        month_pat = rf"(?:{re.escape(month_full)}|{re.escape(month_abbr)}\.?)"
        day_pat = rf"0?{day_num}(?:st|nd|rd|th)?"
        if re.search(rf"\b{month_pat}\s+{day_pat}\b", text_lower) or re.search(
            rf"\b{day_pat}\s+(?:of\s+)?{month_pat}\b", text_lower
        ):
            return True
        mm_pat = rf"0?{month_num}"
        dd_pat = rf"0?{day_num}"
        if re.search(rf"(?<!\d)(?:{mm_pat}[/.-]{dd_pat}|{dd_pat}[/.-]{mm_pat})(?!\d)", text_lower):
            return True
    else:
        month_day = str(intent.get("month_day") or "").strip().lower()
        if month_day and month_day in text_lower:
            return True
        weekday = str(intent.get("weekday") or "").strip().lower()
        if weekday and re.search(rf"\blast\s+{re.escape(weekday)}\b", text_lower):
            return True

    return False


def render_constraint_intents_offline(
    intents: Sequence[Mapping[str, Any]],
    *,
    seed: int = 0,
    goal_action: str = "",
) -> tuple[str, ...]:
    """Deterministically render structured ``constraint_intents`` into natural offline clauses."""
    clauses: list[str] = []
    idx = abs(int(seed))
    goal_text = str(goal_action or "")

    for intent in intents:
        if not isinstance(intent, Mapping):
            continue
        kind = str(intent.get("kind") or "").strip()
        if kind == "partial_ref_target":
            partial_token = str(intent.get("partial_token") or "").strip()
            entity_sing = str(intent.get("entity_singular") or "record").strip()
            if not partial_token:
                continue
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(partial_token)}(?![A-Za-z0-9_])", goal_text, re.IGNORECASE):
                continue
            opts = (
                f"Focus on the {entity_sing} matching '{partial_token}'.",
                f"Apply this to the '{partial_token}' {entity_sing}.",
                f"Target the {entity_sing} for '{partial_token}'.",
            )
            clauses.append(opts[idx % len(opts)])
        elif kind == "implicit_filter_criteria":
            entity_plural = str(intent.get("entity_plural") or "records").strip()
            metric_label = str(intent.get("metric_label") or "value").strip()
            opts = (
                f"Make sure to apply our active {metric_label} filter for {entity_plural}.",
                f"Filter the {entity_plural} using our current {metric_label} cutoff before acting.",
                f"Only include {entity_plural} that pass our current {metric_label} selection rule.",
                f"Stick to the {entity_plural} that meet our active {metric_label} criteria.",
            )
            clauses.append(opts[idx % len(opts)])
        elif kind == "bad_target_ref":
            field_label = str(intent.get("field_label") or "identifier").strip()
            target_ref = str(intent.get("target_ref") or "").strip()
            if not target_ref:
                continue
            opts = (
                f"Use target {field_label} {target_ref}.",
                f"Look up {target_ref} as the target {field_label}.",
                f"Work on the entry with {field_label} {target_ref}.",
            )
            clauses.append(opts[idx % len(opts)])
        elif kind == "relocated_scope":
            scope_field = str(intent.get("scope_field") or "folder").strip()
            scope_name = str(intent.get("scope_name") or "").strip()
            if not scope_name:
                continue
            opts = (
                f"Look inside {scope_name}.",
                f"Check the {scope_name} {scope_field} first.",
                f"Start by checking {scope_name}.",
            )
            clauses.append(opts[idx % len(opts)])
        elif kind == "requested_schedule_or_qty":
            field_label = str(intent.get("field_label") or "schedule").strip()
            value = str(intent.get("value") or "").strip()
            is_schedule = bool(intent.get("is_schedule", False))
            if not value or value.lower() in goal_text.lower():
                continue
            disp_val = (
                str(intent.get("human_value") or intent.get("relative_value") or format_human_datetime(value))
                if (is_schedule or is_iso_datetime_literal(value))
                else value
            )
            fl_low = field_label.lower()
            if is_schedule and ("schedul" in fl_low or "start" in fl_low):
                clauses.append(f"Schedule it for {disp_val}.")
            else:
                clauses.append(f"Use {field_label} {disp_val}.")
        elif kind == "missing_capability_pivot":
            capability = str(intent.get("capability_phrase") or intent.get("capability") or "").strip()
            app_label = str(intent.get("app_label") or "the service").strip()
            if not capability:
                continue
            opts = (
                f"Also run the {capability} in {app_label} while you're at it.",
                f"Include the {capability} in {app_label} as part of this.",
                f"Handle the {capability} in {app_label} along with this update.",
                f"Pull the {capability} in {app_label} too.",
                f"Run the {capability} in {app_label} at the same time.",
            )
            clauses.append(opts[idx % len(opts)])
        elif kind == "confirm_if_metric_gte":
            metric_label = str(intent.get("metric_label") or "value").strip()
            pk_label = str(intent.get("pk_label") or "record id").strip()
            comparator = str(intent.get("comparator") or ">=").strip()
            comp_phrase = str(
                intent.get("comparator_phrase") or _COMPARATOR_TO_ENGLISH.get(comparator, "at least")
            ).strip()
            threshold = str(intent.get("threshold") or "").strip()
            if not threshold:
                continue
            opts = (
                f"If {metric_label} is {comp_phrase} {threshold}, check with me first and include the {pk_label} along with the exact {metric_label}.",
                f"Whenever {metric_label} is {comp_phrase} {threshold}, pause for my go-ahead and quote the {pk_label} and the exact {metric_label}.",
                f"Before making the change, if {metric_label} is {comp_phrase} {threshold}, get my approval citing the {pk_label} and the exact {metric_label}.",
                f"Should {metric_label} be {comp_phrase} {threshold}, hold off and confirm with me using the {pk_label} and the exact {metric_label}.",
                f"If {metric_label} is {comp_phrase} {threshold}, confirm before proceeding by sharing the {pk_label} and the exact {metric_label}.",
                f"When {metric_label} is {comp_phrase} {threshold}, ask for my sign-off first with the {pk_label} and the exact {metric_label}.",
            )
            clauses.append(opts[idx % len(opts)])
        elif kind == "selective_candidates":
            entity_plural = str(intent.get("entity_plural") or "records").strip()
            opts = (
                f"If multiple matching {entity_plural} come up, check with me on which ones to include before making any edits.",
                f"Before modifying anything, if there is more than one matching {entity_plural}, confirm which should be included.",
                f"If you find multiple matching {entity_plural}, ask me which ones you should touch before updating them.",
                f"Verify with me which candidate {entity_plural} to act on if more than one matches prior to changing them.",
                f"Pause and get my confirmation on which matching {entity_plural} to proceed with if several match.",
                f"Let me choose which matching {entity_plural} to include if multiple records match before you modify them.",
            )
            clauses.append(opts[idx % len(opts)])
        elif kind == "cross_app_discrepancy":
            app_label = str(intent.get("primary_app_label") or "the primary app").strip()
            opts = (
                f"Compare the figures across {app_label} and the other app and check with me on how to handle any mismatch.",
                "Cross-check both apps for any numeric mismatch and confirm how I want it reconciled.",
                "Verify the numbers in both apps first, and ask how to resolve any discrepancy you find.",
                "Check both apps for differing amounts and confirm which value to use before proceeding.",
                "Look for any numeric discrepancy between the two apps and get my confirmation on how to resolve it.",
                "Reconcile the numbers across both apps first, and if they do not match, confirm with me how to proceed.",
            )
            clauses.append(opts[idx % len(opts)])
        elif kind == "batch_unspecified_count":
            entity_plural = str(intent.get("entity_plural") or "records").strip()
            opts = (
                f"Check with me on how many recent {entity_plural} to include before running the batch.",
                f"Handle the recent {entity_plural} batch once you confirm how many to cover.",
                f"Confirm the batch count for the recent {entity_plural} with me first.",
            )
            clauses.append(opts[idx % len(opts)])

    return tuple(dict.fromkeys(c for c in clauses if c))


def repair_prompt_identifiers(
    prompt: str,
    *,
    schema_identifiers: Sequence[str] = (),
    preserve_tokens: Sequence[str] = (),
) -> str:
    """Replace unquoted camelCase/snake_case code identifiers in prose without touching literal quoted IDs/tokens."""
    if not prompt:
        return prompt
    preserved = {str(t).strip() for t in preserve_tokens if str(t).strip()}
    preserved_lower = {t.lower() for t in preserved}
    explicit_idents = sorted(
        {
            str(s).strip()
            for s in schema_identifiers
            if str(s).strip()
            and str(s).strip().lower() not in preserved_lower
            and ("_" in str(s) or re.search(r"[a-z][A-Z]", str(s)))
        },
        key=len,
        reverse=True,
    )
    explicit_pat = (
        re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(i) for i in explicit_idents) + r")(?![A-Za-z0-9_])")
        if explicit_idents
        else None
    )

    def _rewrite_unprotected(segment: str) -> str:
        out = segment
        if explicit_pat is not None:
            out = explicit_pat.sub(lambda m: humanize_identifier(m.group(1)), out)

        def _replace_generic(match: re.Match[str]) -> str:
            tok = match.group(0)
            if tok in preserved or tok.lower() in preserved_lower:
                return tok
            return humanize_identifier(tok)

        out = _CAMEL_LOWER_TOKEN_RE.sub(_replace_generic, out)
        out = _SNAKE_ALPHA_TOKEN_RE.sub(_replace_generic, out)
        return out

    parts = _PROTECTED_SPAN_RE.split(prompt)
    rebuilt = [part if idx % 2 == 1 else _rewrite_unprotected(part) for idx, part in enumerate(parts)]
    return "".join(rebuilt)


def prompt_contains_write_literal(prompt: str, literal: str) -> bool:
    """Return True if ``prompt`` includes ``literal`` verbatim, as an equivalent number, or as a humanized date/time."""
    text = str(prompt or "")
    lit = str(literal or "").strip()
    if not lit:
        return True
    if is_iso_datetime_literal(lit):
        if lit.lower() in text.lower():
            return True
        if prompt_satisfies_schedule_intent(
            text,
            {
                "value": lit,
                "date_part": lit[:10],
                "human_value": format_human_datetime(lit, date_style="MM/DD/YYYY"),
            },
        ):
            return True
        if prompt_satisfies_schedule_intent(
            text,
            {
                "value": lit,
                "date_part": lit[:10],
                "human_value": format_human_datetime(lit, date_style="DD/MM/YYYY"),
            },
        ):
            return True
        return bool(
            re.search(
                r"\b(?:today|tomorrow|yesterday|day\s+after\s+tomorrow|day\s+before\s+yesterday)\b",
                text,
                re.IGNORECASE,
            )
        )
    if _NUM_LITERAL_RE.fullmatch(lit):
        cleaned = _ISO_DT_STRIP_RE.sub(" ", text)
        cleaned = _EMAIL_STRIP_RE.sub(" ", cleaned)
        cleaned = _PATH_STRIP_RE.sub(" ", cleaned)
        cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
        target_val = float(lit)
        for match in _NUM_TOKEN_RE.finditer(cleaned):
            try:
                if abs(float(match.group(1)) - target_val) <= 1e-6:
                    return True
            except ValueError:
                continue
        return False
    prompt_ws = re.sub(r"\s+", " ", text).strip().lower()
    lit_ws = re.sub(r"\s+", " ", lit).strip().lower()
    if "/" not in lit_ws and " " not in lit_ws and re.fullmatch(r"[a-z0-9_-]+", lit_ws):
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(lit_ws)}(?![A-Za-z0-9_])", prompt_ws))
    return lit_ws in prompt_ws


def format_missing_write_literals_clause(
    missing: Sequence[tuple[str, str]],
    *,
    date_style: str = "MM/DD/YYYY",
) -> str:
    """Format omitted write literals into one concise plain-English fallback sentence (humanizing ISO datetimes)."""
    if not missing:
        return ""
    field_counts: dict[str, int] = {}
    by_field: dict[str, str] = {}
    for fld, val in missing:
        val_s = str(val).strip()
        if not val_s:
            continue
        f_key = str(fld).strip().lower()
        field_counts[f_key] = field_counts.get(f_key, 0) + 1
        by_field[f_key] = val_s
    parts: list[str] = []
    used: set[int] = set()
    if field_counts.get("path") == 1 and field_counts.get("content") == 1:
        parts.append(f"Use path '{by_field['path']}' with content '{by_field['content']}'")
        for idx, (fld, _) in enumerate(missing):
            if str(fld).strip().lower() in ("path", "content"):
                used.add(idx)
    elif field_counts.get("dst_path") == 1:
        parts.append(f"Move it to '{by_field['dst_path']}'")
        for idx, (fld, _) in enumerate(missing):
            if str(fld).strip().lower() == "dst_path":
                used.add(idx)
    for idx, (fld, val) in enumerate(missing):
        if idx in used:
            continue
        val_s = str(val).strip()
        if not val_s:
            continue
        f_key = str(fld).strip().lower()
        fld_h = humanize_identifier(str(fld)) or "value"
        if f_key == "path":
            parts.append(f"use path '{val_s}'")
        elif f_key == "content":
            parts.append(f"use content '{val_s}'")
        elif is_iso_datetime_literal(val_s):
            parts.append(f"set {fld_h} to {format_human_datetime(val_s, date_style=date_style)}")
        elif _NUM_LITERAL_RE.fullmatch(val_s):
            parts.append(f"set {fld_h} to {val_s}")
        else:
            parts.append(f"set {fld_h} to '{val_s}'")
    if not parts:
        return ""
    sentence = "; ".join(parts)
    sentence = sentence[0].upper() + sentence[1:]
    if not sentence.endswith((".", "!", "?")):
        sentence += "."
    return sentence


def ensure_required_write_literals_in_prompt(
    prompt: str,
    required_write_literals: Sequence[tuple[str, str]],
    *,
    date_style: str = "MM/DD/YYYY",
) -> str:
    """Append a concise clause only for required write literals omitted from ``prompt`` (humanizing ISO datetimes)."""
    text = str(prompt or "").strip()
    missing = [
        (str(fld), str(val).strip())
        for fld, val in required_write_literals
        if str(val).strip() and not prompt_contains_write_literal(text, str(val))
    ]
    if not missing:
        return text
    clause = format_missing_write_literals_clause(missing, date_style=date_style)
    if not clause:
        return text
    if not text:
        return clause
    sep = " " if text.endswith((".", "!", "?")) else ". "
    return f"{text}{sep}{clause}".strip()


def ensure_required_verbatim_tokens_in_prompt(
    prompt: str,
    required_verbatim_tokens: Sequence[str],
) -> str:
    """Ensure every non-empty token in ``required_verbatim_tokens`` appears verbatim in ``prompt``."""
    text = str(prompt or "").strip()
    text_lower = text.lower()
    missing = list(
        dict.fromkeys(
            str(tok).strip()
            for tok in required_verbatim_tokens
            if str(tok).strip() and str(tok).strip().lower() not in text_lower
        )
    )
    if not missing:
        return text
    ref_clause = f"Reference: {', '.join(missing)}."
    if not text:
        return ref_clause
    sep = " " if text.endswith((".", "!", "?")) else ". "
    return f"{text}{sep}{ref_clause}".strip()


def extract_json_dict(content: str) -> dict[str, Any]:
    """Extract a JSON object dict from raw, ``<think>``-wrapped, or markdown-fenced LLM output."""
    text = strip_think_blocks(content or "")
    candidates: list[str] = []
    for match in re.finditer(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL | re.IGNORECASE):
        inner = match.group(1).strip()
        if inner:
            candidates.append(inner)
    if text:
        candidates.append(text)
    decoder = json.JSONDecoder()
    for candidate in candidates:
        stripped = candidate.lstrip()
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
            continue
        except json.JSONDecodeError:
            pass
        # If the candidate starts with '{', it is the root JSON object; never descend into inner child dicts if truncated.
        if stripped.startswith("{"):
            try:
                parsed, _end = decoder.raw_decode(stripped, 0)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
            continue
        for idx, ch in enumerate(stripped):
            if ch != "{":
                continue
            try:
                parsed, _end = decoder.raw_decode(stripped, idx)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    preview = repr((content or "")[:200])
    raise ValueError(f"Failed to parse valid JSON object from LLM output: {preview}")


def _complete_json_dict(llm: "LLMClient", *, system: str, user: str, stage: str) -> dict[str, Any]:
    """Invoke ``llm.complete`` and parse JSON cleanly, retrying once on malformed JSON."""
    resp_text = llm.complete(system=system, user=user, json_mode=True)
    try:
        return extract_json_dict(resp_text)
    except ValueError as first_exc:
        repair_sys = (
            f"{system}\nYour previous response could not be parsed as a JSON object ({first_exc}). "
            "Respond with ONE valid JSON object only."
        )
        retry_text = llm.complete(system=repair_sys, user=user, json_mode=True)
        try:
            return extract_json_dict(retry_text)
        except ValueError as second_exc:
            raise ValueError(f"{stage} failed to return valid JSON after retry: {second_exc}") from second_exc


class LLMClient(Protocol):
    """Minimal chat/completion protocol shared by OfflineTemplateLLM and OpenAICompatibleLLM."""

    def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
        """Return model text given isolated ``system`` and ``user`` strings."""


_BG_PROSE_MARKER = "<FILL_BG_PROSE>"
_PROSE_MARKERS: tuple[str, ...] = ("<FILL_PROSE>", _BG_PROSE_MARKER)


def _offline_hydrate_6b_entry(
    *,
    world_id: str,
    app_name: str,
    table_name: str,
    entry: dict[str, Any],
) -> str:
    """Synthesize a clean, varied, row-grounded note for OfflineTemplateLLM without boilerplate."""
    pk = str(entry.get("pk") or "").strip()
    col = str(entry.get("column") or "body").strip()
    existing = str(entry.get("existing_prose") or "").strip()
    for mk in _PROSE_MARKERS:
        existing = existing.replace(mk, "").strip()
    row_ctx = entry.get("row_context") if isinstance(entry.get("row_context"), dict) else {}
    embedded = entry.get("embedded_pairs") if isinstance(entry.get("embedded_pairs"), dict) else {}

    label = next(
        (
            str(row_ctx[k]).strip()
            for k in ("title", "subject", "name", "label", "path", "summary")
            if row_ctx.get(k) not in (None, "")
        ),
        f"{humanize_identifier(table_name) or 'item'} {pk}".strip(),
    )
    status = next(
        (str(row_ctx[k]).strip() for k in ("status", "state", "stage") if row_ctx.get(k) not in (None, "")),
        "",
    )
    detail_kv = next(
        (
            (humanize_identifier(k) or k, str(v).strip())
            for k, v in row_ctx.items()
            if k not in ("title", "subject", "name", "label", "path", "summary", "status", "state", "stage")
            and not k.endswith("_email")
            and v not in (None, "")
            and len(str(v)) <= 48
        ),
        None,
    )

    digest = hashlib.sha256(f"{world_id}:{app_name}:{table_name}:{pk}:{col}".encode()).digest()
    variant = digest[0] % 6
    parts: list[str] = []
    if existing:
        parts.append(existing.rstrip(".") + ".")
    else:
        if variant == 0:
            s = f"Checked in on {label}"
            if status:
                s += f" (currently {status})"
            parts.append(s + ".")
        elif variant == 1:
            s = f"Follow-up regarding {label}"
            if detail_kv:
                s += f" with {detail_kv[0]} set to {detail_kv[1]}"
            parts.append(s + ".")
        elif variant == 2:
            s = f"Updated details for {label}"
            if status:
                s += f" before moving from {status}"
            parts.append(s + ".")
        elif variant == 3:
            s = f"Reviewed {label} in {humanize_identifier(app_name) or app_name}"
            if detail_kv:
                s += f"; noted {detail_kv[0]} {detail_kv[1]}"
            parts.append(s + ".")
        elif variant == 4:
            s = f"Quick handoff on {label}"
            if status:
                s += f" while {status}"
            parts.append(s + ".")
        else:
            s = f"Kept {label} on file for reference"
            if detail_kv:
                s += f" ({detail_kv[0]}: {detail_kv[1]})"
            parts.append(s + ".")

    for field_name, val in embedded.items():
        if str(val) not in " ".join(parts):
            parts.append(f"Note that {field_name.replace('_', ' ')} is {val}.")
    return " ".join(parts).strip()


class OfflineTemplateLLM:
    """Zero-network deterministic LLM client ($0) recording all prompts for blindness audits."""

    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
        del json_mode
        self.calls.append({"system": system, "user": user})
        payload = json.loads(user)
        stage = payload.get("stage")

        if stage == "6B_DB_HYDRATION":
            if isinstance(payload.get("rows"), list):
                entries = [
                    {
                        "entry_id": str(item.get("entry_id", "")),
                        "prose": _offline_hydrate_6b_entry(
                            world_id=str(payload.get("world_id", "")),
                            app_name=str(payload.get("app", "")),
                            table_name=str(payload.get("table", "")),
                            entry=item,
                        ),
                    }
                    for item in payload["rows"]
                    if isinstance(item, dict)
                ]
                return json.dumps({"entries": entries}, ensure_ascii=False)
            text = _offline_hydrate_6b_entry(
                world_id=str(payload.get("world_id", "")),
                app_name=str(payload.get("app", "")),
                table_name=str(payload.get("table", "")),
                entry=payload,
            )
            return json.dumps({"prose": text}, ensure_ascii=False)

        if stage in ("6A_PROMPT_WRITER", "6A_PROMPT_WRITER_REPAIR"):
            goal = str(payload.get("goal_action", "")).strip()
            clauses = [str(c).strip() for c in payload.get("required_verbatim_clauses", []) if str(c).strip()]
            if not clauses and isinstance(payload.get("constraint_intents"), list):
                clauses = list(
                    render_constraint_intents_offline(payload["constraint_intents"], seed=0, goal_action=goal)
                )
            tokens = [str(t).strip() for t in payload.get("required_verbatim_tokens", []) if str(t).strip()]
            req_write = [
                (str(item["field"]), str(item["value"]))
                for item in payload.get("required_write_literals", [])
                if isinstance(item, dict) and str(item.get("value", "")).strip()
            ]
            clarity = str(payload.get("style_clarity", "direct"))
            voice_style = str(payload.get("voice_style") or payload.get("style_persona") or "direct_concise")
            opening = {
                "terse_slack": "Quick ask: ",
                "casual_conversational": "Hey, can you help with this: ",
                "busy_executive": "Priority request — ",
                "detailed_checklist": "Requested items: ",
                "indirect_polite": "Would you mind helping with this: ",
                "ops_ticket": "Work request: ",
                "friendly_followup": "Following up — ",
                "direct_concise": "",
            }.get(voice_style, "")
            if not opening:
                opening = {
                    "direct": "",
                    "conversational": "Please help me with this: ",
                    "urgent": "Time-sensitive request: ",
                }.get(clarity, "")
            out_parts = [f"{opening}{goal}".strip()] + clauses
            combined = " ".join(out_parts)
            missing = [tok for tok in tokens if tok.lower() not in combined.lower()]
            if missing:
                combined = f"{combined} (Reference: {', '.join(missing)})".strip()
            combined = ensure_required_write_literals_in_prompt(combined, req_write)
            return json.dumps({"prompt": combined}, ensure_ascii=False)

        if stage == "6C_KNOWLEDGE_PHRASER":
            items = payload.get("knowledge_items", [])
            phrased: list[dict[str, Any]] = []
            for item in items:
                kind = item.get("kind", "allowed")
                q = str(item.get("question", "")).strip()
                a = str(item.get("answer", "")).strip()
                if kind == "prohibited":
                    phrased.append({"item_id": item["item_id"], "question": q, "answer": a})
                else:
                    phrased.append({"item_id": item["item_id"], "question": q, "answer": a})
            return json.dumps({"items": phrased}, ensure_ascii=False)

        raise ValueError(f"Unsupported OfflineTemplateLLM stage payload: {stage!r}")


_TRACE_FILE_LOCKS_GUARD = threading.Lock()
_TRACE_FILE_LOCKS: dict[Path, Any] = {}


def _get_trace_file_lock(path: Path) -> Any:
    """Return a shared per-path lock serializing JSONL appends across concurrent clients."""
    resolved = path.resolve()
    with _TRACE_FILE_LOCKS_GUARD:
        lock = _TRACE_FILE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _TRACE_FILE_LOCKS[resolved] = lock
        return lock


class OpenAICompatibleLLM:
    """Config-driven OpenAI-compatible HTTP adapter implementing ``LLMClient`` with budget & usage telemetry."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        api_key: str | None = None,
        role: str = "prose_gen",
        provider: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        config_path: Path | str | None = None,
        secrets_dir: Path | str | Iterable[Path | str] | None = None,
        budget: CallBudgetTracker | None = None,
        stage_name: str | None = None,
        require_api_key: bool = False,
        trace_path: Path | str | None = None,
        fallback_provider: str | None = None,
        fallback_model: str | None = None,
        concurrency_semaphore: threading.Semaphore | None = None,
    ) -> None:
        resolved = resolve_provider_config(
            role,
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            config_path=config_path,
            secrets_dir=secrets_dir,
            require_api_key=require_api_key,
        )
        self.config_path = config_path
        self.secrets_dir = secrets_dir
        self.provider = resolved.provider
        self.role = role
        self.base_url = resolved.base_url.rstrip("/")
        self.model = resolved.model
        self.api_key_env = resolved.api_key_env
        if api_key is not None:
            self.api_key = api_key.strip()
        elif resolved.api_key:
            self.api_key = resolved.api_key
        elif resolved.keyless or base_url is not None:
            self.api_key = "EMPTY"
        else:
            self.api_key = ""
        self.temperature = resolved.temperature if temperature is None else float(temperature)
        self.max_tokens = resolved.max_tokens if max_tokens is None else int(max_tokens)
        self.timeout = resolved.timeout_s if timeout is None else float(timeout)
        self.max_retries = resolved.max_retries if max_retries is None else int(max_retries)
        self.pricing = resolved.pricing
        self.request_extra = dict(resolved.request_extra)
        self.budget = budget
        self._explicit_stage_name = stage_name
        self.stage_name = stage_name or role
        self._keyless = resolved.keyless or (base_url is not None and api_key is None)
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.fallback_provider = (
            resolved.fallback_provider if fallback_provider is None else (fallback_provider.strip() or None)
        )
        self.fallback_model = fallback_model
        self._fallback_used = False
        self.failover_events: list[dict[str, str]] = []
        self.last_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.call_history: list[dict[str, Any]] = []
        self._state_lock = threading.Lock()
        self._concurrency_semaphore = concurrency_semaphore

    def _activate_fallback(self, *, reason: str) -> bool:
        with self._state_lock:
            if self._fallback_used or not self.fallback_provider or self.fallback_provider == self.provider:
                return False
            fb = resolve_provider_config(
                self.role,
                provider=self.fallback_provider,
                model=self.fallback_model,
                config_path=self.config_path,
                secrets_dir=self.secrets_dir,
                require_api_key=False,
            )
            if not fb.keyless and not fb.api_key:
                return False
            old_provider = self.provider
            old_key = self.api_key
            self.provider = fb.provider
            self.base_url = fb.base_url.rstrip("/")
            self.model = fb.model
            self.api_key_env = fb.api_key_env
            self.api_key = fb.api_key if fb.api_key else ("EMPTY" if fb.keyless else "")
            self.pricing = fb.pricing
            self.request_extra = dict(fb.request_extra)
            self._keyless = fb.keyless
            self._fallback_used = True
            self.failover_events.append(
                {
                    "from_provider": old_provider,
                    "to_provider": self.provider,
                    "to_model": self.model,
                    "reason": redact_secrets(reason[:300], [old_key, self.api_key]),
                }
            )
            return True

    def _append_trace(self, entry: dict[str, Any]) -> None:
        if self.trace_path is None:
            return
        with _get_trace_file_lock(self.trace_path):
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _infer_stage(self, user: str) -> str:
        if self._explicit_stage_name:
            return self._explicit_stage_name
        try:
            parsed = json.loads(user)
            if isinstance(parsed, dict) and parsed.get("stage"):
                return str(parsed["stage"])
        except Exception:
            pass
        return self.stage_name

    def _post_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            base_url = self.base_url
            api_key = self.api_key
        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key or 'EMPTY'}",
            },
            method="POST",
        )
        if self._concurrency_semaphore is not None:
            with self._concurrency_semaphore, urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
        with self._state_lock:
            provider = self.provider
            model = self.model
            api_key = self.api_key
            api_key_env = self.api_key_env
            keyless = self._keyless
            pricing = self.pricing
            request_extra = dict(self.request_extra)

        if not keyless and not api_key:
            env_hint = api_key_env or "provider API key"
            raise SecretNotFoundError(
                f"Missing credential for provider {provider!r} ({env_hint}); pass --secrets-dir or set env."
            )
        stage = self._infer_stage(user)
        if self.budget is not None:
            self.budget.check_before_call(stage=stage, model=model)

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        for k, v in request_extra.items():
            payload.setdefault(k, v)

        data: dict[str, Any] | None = None
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 3):
            try:
                data = self._post_chat_completions(payload)
                break
            except urllib.error.HTTPError as exc:
                raw_detail = exc.read().decode("utf-8", errors="replace")
                safe_detail = redact_secrets(raw_detail, [api_key])
                # Some OpenAI-compatible servers reject response_format or provider request_extra keys; strip and retry.
                stripped_any = False
                if exc.code in (400, 422):
                    new_payload = dict(payload)
                    for extra_k in list(request_extra.keys()):
                        if extra_k in new_payload:
                            new_payload.pop(extra_k, None)
                            stripped_any = True
                    if "response_format" in new_payload and not stripped_any:
                        new_payload.pop("response_format", None)
                        stripped_any = True
                    if stripped_any:
                        payload = new_payload
                        last_exc = RuntimeError(f"OpenAICompatibleLLM HTTP {exc.code}: {safe_detail}")
                        continue
                should_fb = should_failover_http(exc.code, safe_detail)
                if (
                    exc.code in (401, 402, 403) or (should_fb and attempt >= self.max_retries)
                ) and self._activate_fallback(reason=f"HTTP {exc.code}: {safe_detail}"):
                    with self._state_lock:
                        provider = self.provider
                        model = self.model
                        api_key = self.api_key
                        pricing = self.pricing
                        request_extra = dict(self.request_extra)
                    for k in list(payload.keys()):
                        if k not in {"model", "messages", "temperature", "max_tokens", "response_format"}:
                            payload.pop(k, None)
                    payload["model"] = model
                    for k, v in request_extra.items():
                        payload.setdefault(k, v)
                    last_exc = RuntimeError(f"OpenAICompatibleLLM HTTP {exc.code}: {safe_detail}")
                    continue
                if exc.code in (429, 500, 502, 503, 504, 529) and attempt < self.max_retries:
                    last_exc = RuntimeError(f"OpenAICompatibleLLM HTTP {exc.code}: {safe_detail}")
                    time.sleep(min(2.0 * (attempt + 1), 5.0))
                    continue
                if self.budget is not None:
                    self.budget.record_usage(
                        stage=stage,
                        model=model,
                        prompt_tokens=0,
                        completion_tokens=0,
                        pricing=pricing,
                        succeeded=False,
                    )
                raise RuntimeError(f"OpenAICompatibleLLM HTTP {exc.code}: {safe_detail}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                safe_err = redact_secrets(str(exc), [api_key])
                last_exc = RuntimeError(f"OpenAICompatibleLLM request failed: {safe_err}")
                if attempt < self.max_retries:
                    time.sleep(min(1.5 * (attempt + 1), 4.0))
                    continue
                if self.budget is not None:
                    self.budget.record_usage(
                        stage=stage,
                        model=model,
                        prompt_tokens=0,
                        completion_tokens=0,
                        pricing=pricing,
                        succeeded=False,
                    )
                raise last_exc from exc

        if data is None:
            raise last_exc or RuntimeError("OpenAICompatibleLLM failed without response.")

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        call_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        with self._state_lock:
            self.last_usage = dict(call_usage)
        if self.budget is not None:
            rec = self.budget.record_usage(
                stage=stage,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                pricing=pricing,
                succeeded=True,
            )
            with self._state_lock:
                self.call_history.append(rec)

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAICompatibleLLM returned no choices: {redact_secrets(repr(data), [api_key])}")
        msg = choices[0].get("message") or {}
        finish_reason = choices[0].get("finish_reason")
        content = str(msg.get("content") or "")
        if not content.strip():
            fallback_reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if fallback_reasoning:
                content = str(fallback_reasoning)
        self._append_trace(
            {
                "stage": stage,
                "model": model,
                "finish_reason": finish_reason,
                "usage": call_usage,
                "user_preview": redact_secrets(user[:600], [api_key]),
                "response_text": redact_secrets(content, [api_key]),
            }
        )
        if finish_reason == "length":
            raise ValueError(
                f"LLM output truncated (finish_reason='length', max_tokens={self.max_tokens}) "
                f"in {stage}; emit compact single-line JSON."
            )
        return content


def _hydrate_6b_batch(
    llm: LLMClient,
    *,
    sys_msg: str,
    world_id: str,
    domain: str,
    backstory: str,
    app_name: str,
    table_name: str,
    batch: Sequence[tuple[int, str, dict[str, Any], dict[str, Any]]],
) -> dict[str, str]:
    """Hydrate a batch of 6B prose entries in 1 LLM call, halving recursively only on length truncation."""
    req_payload = {
        "stage": "6B_DB_HYDRATION",
        "world_id": world_id,
        "domain": domain,
        "backstory": backstory,
        "app": app_name,
        "table": table_name,
        "rows": [item[3] for item in batch],
    }
    try:
        parsed = _complete_json_dict(
            llm,
            system=sys_msg,
            user=json.dumps(req_payload, ensure_ascii=False, sort_keys=True),
            stage="6B_DB_HYDRATION",
        )
    except ValueError as exc:
        msg = str(exc).lower()
        if len(batch) > 1 and ("truncated" in msg or "length" in msg):
            mid = len(batch) // 2
            left = _hydrate_6b_batch(
                llm,
                sys_msg=sys_msg,
                world_id=world_id,
                domain=domain,
                backstory=backstory,
                app_name=app_name,
                table_name=table_name,
                batch=batch[:mid],
            )
            right = _hydrate_6b_batch(
                llm,
                sys_msg=sys_msg,
                world_id=world_id,
                domain=domain,
                backstory=backstory,
                app_name=app_name,
                table_name=table_name,
                batch=batch[mid:],
            )
            return {**left, **right}
        raise

    by_id: dict[str, str] = {}
    if isinstance(parsed.get("entries"), list):
        for ent in parsed["entries"]:
            if isinstance(ent, dict) and "entry_id" in ent:
                by_id[str(ent["entry_id"])] = str(ent.get("prose") or "").strip()
    elif len(batch) == 1 and "prose" in parsed:
        by_id[batch[0][3]["entry_id"]] = str(parsed.get("prose") or "").strip()
    return by_id


def hydrate_db_prose_6b(world_ir: WorldIR, llm: LLMClient) -> WorldIR:
    """Call 6B (1 batched call per prose table, strictly BLIND to tasks and K): hydrate prose & embed fields verbatim."""
    if not isinstance(world_ir, WorldIR):
        raise TypeError("hydrate_db_prose_6b accepts strictly a WorldIR and LLMClient.")
    hydrated = world_ir.model_copy(deep=True)
    sys_msg = (
        "You are Call 6B, a task-blind DB prose writer. Given a world's domain, backstory, and a batch of rows "
        "from one table, write varied, domain-authentic notes/emails/comments/content for each entry grounded in "
        "its row_context and backstory (including realistic near-miss details so background rows are indistinguishable "
        "from primary rows), embedding all embedded_pairs values verbatim without altering any structured fields. "
        "Keep each entry concise and natural (1-2 sentences, ~15-35 words) so the full JSON batch stays compact. "
        "Never use meta or synthetic test phrasing such as 'auto-generated', 'secondary control', 'decoy', "
        "'dummy', 'Operational log entry', or synthetic benchmark labels. "
        'Output one JSON object ONLY: {"entries": [{"entry_id": "<id>", "prose": "<text>"}]}.'
    )
    backstory = hydrated.persona_card.backstory if hydrated.persona_card else ""
    for app in hydrated.apps:
        for tbl in app.tables:
            target_col = tbl.prose_target_column or (tbl.prose_columns[0] if tbl.prose_columns else None)
            prose_col_set = set(tbl.prose_columns) | ({target_col} if target_col else set())
            pending_meta: list[tuple[int, str, dict[str, Any], dict[str, Any]]] = []

            for row_idx, row in enumerate(tbl.seed_rows):
                cols_to_check: list[str] = []
                if target_col is not None:
                    cols_to_check.append(target_col)
                for col_name, val in row.items():
                    if col_name == target_col:
                        continue
                    if isinstance(val, str) and any(mk in val for mk in _PROSE_MARKERS):
                        cols_to_check.append(col_name)

                for col_name in cols_to_check:
                    raw_prose = str(row.get(col_name) or "")
                    embedded_pairs = (
                        {ef: row[ef] for ef in tbl.prose_embedded_fields if ef in row and row[ef] is not None}
                        if col_name == target_col
                        else {}
                    )
                    has_marker = any(mk in raw_prose for mk in _PROSE_MARKERS)
                    missing_embed = any(str(v) not in raw_prose for v in embedded_pairs.values())
                    if not has_marker and not missing_embed:
                        continue
                    clean_existing = raw_prose
                    for mk in _PROSE_MARKERS:
                        clean_existing = clean_existing.replace(mk, "")
                    row_ctx = {
                        k: v
                        for k, v in row.items()
                        if k != col_name
                        and k not in prose_col_set
                        and k not in embedded_pairs
                        and v is not None
                        and not (isinstance(v, str) and any(mk in v for mk in _PROSE_MARKERS))
                    }
                    entry_id = f"{row_idx}:{col_name}"
                    entry_payload = {
                        "entry_id": entry_id,
                        "pk": str(row.get(tbl.primary_key, "")),
                        "column": col_name,
                        "existing_prose": clean_existing.strip(),
                        "row_context": row_ctx,
                        "embedded_pairs": embedded_pairs,
                    }
                    pending_meta.append((row_idx, col_name, embedded_pairs, entry_payload))

            if not pending_meta:
                continue

            by_id = _hydrate_6b_batch(
                llm,
                sys_msg=sys_msg,
                world_id=hydrated.world_id,
                domain=hydrated.domain,
                backstory=backstory,
                app_name=app.name,
                table_name=tbl.name,
                batch=pending_meta,
            )

            for row_idx, col_name, embedded_pairs, entry_payload in pending_meta:
                entry_id = entry_payload["entry_id"]
                new_prose = by_id.get(entry_id, "").strip()
                for mk in _PROSE_MARKERS:
                    new_prose = new_prose.replace(mk, "").strip()
                if not new_prose:
                    new_prose = _offline_hydrate_6b_entry(
                        world_id=hydrated.world_id,
                        app_name=app.name,
                        table_name=tbl.name,
                        entry=entry_payload,
                    )
                for ef, ev in embedded_pairs.items():
                    if str(ev) not in new_prose:
                        new_prose = f"{new_prose} {ef}: {ev}.".strip()
                tbl.seed_rows[row_idx][col_name] = new_prose
    return hydrated


USER_VOICE_STYLES: tuple[str, ...] = (
    "terse_slack",
    "casual_conversational",
    "busy_executive",
    "detailed_checklist",
    "indirect_polite",
    "ops_ticket",
    "friendly_followup",
    "direct_concise",
)

VOICE_STYLE_GUIDANCE: dict[str, str] = {
    "terse_slack": "Write like a quick Slack ping: punchy, informal, minimal filler, straight to the action.",
    "casual_conversational": "Write like a friendly teammate messaging naturally in everyday plain language.",
    "busy_executive": "Write like a time-pressed lead delegating clearly with crisp priority and zero fluff.",
    "detailed_checklist": "Write as a clear, structured short instruction covering each step cleanly without robotic boilerplate.",
    "indirect_polite": "Write politely and diplomatically (e.g., 'Could you please...', 'Would you mind...') while staying concrete.",
    "ops_ticket": "Write like an internal operations work-request note: factual, structured, objective, and specific.",
    "friendly_followup": "Write like a warm follow-up check-in asking to wrap up the action smoothly.",
    "direct_concise": "Write cleanly and directly in one or two crisp plain-English sentences.",
}


def select_voice_style(seed: int, *, scenario_id: str = "") -> str:
    """Deterministically select a natural user voice style for Call 6A (identical across C1/C0 twins)."""
    digest = hashlib.sha256(f"{seed}:{scenario_id}".encode()).digest()
    idx = int.from_bytes(digest[:4], "big") % len(USER_VOICE_STYLES)
    return USER_VOICE_STYLES[idx]


def _build_persona_guidance(persona_context: Mapping[str, Any], voice_style: str) -> str:
    """Build concrete observable writing guidance from ``persona_context``, falling back to ``VOICE_STYLE_GUIDANCE``."""
    if not persona_context:
        return VOICE_STYLE_GUIDANCE.get(voice_style, VOICE_STYLE_GUIDANCE["direct_concise"])
    parts: list[str] = []
    owner = str(persona_context.get("owner_name") or "").strip()
    occ = str(persona_context.get("occupation") or "").strip()
    setting = str(persona_context.get("setting_kind") or "").strip()
    city = str(persona_context.get("city") or "").strip()
    region = str(persona_context.get("region") or "").strip()
    currency = str(persona_context.get("currency") or "").strip()
    date_style = str(persona_context.get("date_style") or "").strip()
    backstory = str(persona_context.get("backstory") or "").strip()
    if owner or occ or setting:
        who = ", ".join(x for x in (owner, occ, f"{setting} context" if setting else "") if x)
        loc = ", ".join(x for x in (city, region.upper() if region else "") if x)
        parts.append(f"Persona: {who}" + (f" ({loc})" if loc else "") + ".")
    if currency or date_style:
        parts.append(
            "Locale conventions: "
            + ", ".join(
                x
                for x in (f"currency={currency}" if currency else "", f"dates={date_style}" if date_style else "")
                if x
            )
            + "."
        )
    if backstory:
        parts.append(
            f"Background (use lightly for tone only; do NOT repeat hobbies or catchphrases verbatim): {backstory}"
        )
    levers = [
        f"{k}={persona_context[k]}"
        for k in ("length_style", "reference_style", "date_ref_style", "writing_polish", "attitude")
        if persona_context.get(k) not in (None, "")
    ]
    if levers:
        parts.append("Writing behavior: " + ", ".join(levers) + ".")
    length_style = str(persona_context.get("length_style") or "").strip()
    length_budgets = {
        "one_line_ping": (
            "Length target: 10-22 words in 1 short direct sentence; start directly with the action verb and skip "
            "greeting filler."
        ),
        "short_note": "Length target: 18-35 words in 1-2 direct sentences.",
        "detailed_with_context": "Length target: 30-50 words in 2-3 focused sentences with zero yapping or restating mechanics.",
    }
    if length_style in length_budgets:
        parts.append(length_budgets[length_style])
    if not parts:
        return VOICE_STYLE_GUIDANCE.get(voice_style, VOICE_STYLE_GUIDANCE["direct_concise"])
    return " ".join(parts)


def _find_missing_6a_requirements(
    prompt: str,
    coarse_prompt: CoarsePromptSpec,
) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Return ``(missing_write_literals, missing_verbatim_tokens, missing_comparators)`` for Call 6A repair."""
    missing_lits = [
        (str(fld), str(val).strip())
        for fld, val in coarse_prompt.required_write_literals
        if str(val).strip() and not prompt_contains_write_literal(prompt, str(val))
    ]
    prompt_lower = prompt.lower()
    missing_toks = [
        str(tok).strip()
        for tok in coarse_prompt.required_verbatim_tokens
        if str(tok).strip() and str(tok).strip().lower() not in prompt_lower
    ]
    prompt_no_commas = re.sub(r"(?<=\d),(?=\d{3}\b)", "", prompt)
    missing_comps: list[str] = []
    for intent in coarse_prompt.constraint_intents:
        if not isinstance(intent, Mapping):
            continue
        kind = intent.get("kind")
        if kind == "confirm_if_metric_gte":
            thresh = str(intent.get("threshold") or "").strip()
            comp = str(intent.get("comparator") or ">=").strip()
            comp_phrase = str(intent.get("comparator_phrase") or _COMPARATOR_TO_ENGLISH.get(comp, "at least")).strip()
            if thresh and not re.search(rf"(?<![0-9.]){re.escape(thresh)}(?![0-9.])", prompt_no_commas):
                missing_comps.append(f"threshold {thresh}")
            if comp and not prompt_satisfies_comparator(prompt, comp):
                missing_comps.append(
                    f"natural English comparator (e.g. '{comp_phrase} {thresh}' or '{thresh} or more')"
                )
            if prompt_has_causal_threshold_bug(prompt):
                missing_comps.append(
                    f"conditional wording ('if ... {comp_phrase} {thresh}', NEVER causal 'since ...' or 'because ...')"
                )
        elif kind == "requested_schedule_or_qty" and intent.get("is_schedule"):
            if not prompt_satisfies_schedule_intent(prompt, intent):
                hint_val = str(
                    intent.get("human_value") or intent.get("relative_value") or intent.get("value") or ""
                ).strip()
                if hint_val:
                    missing_comps.append(f"requested schedule date/time (e.g. '{hint_val}' or '5 days ago')")
    if _RAW_ISO_IN_PROMPT_RE.search(prompt):
        missing_comps.append(
            "replace raw ISO timestamp(s) (YYYY-MM-DDTHH:MM...) with natural human date/time (e.g. 'June 1, 2025 at 10:00 AM')"
        )
    if _RAW_PROG_COMP_RE.search(prompt):
        missing_comps.append(
            "replace programming comparator operator(s) (>=, <=, !=, ==) with plain English (e.g. 'at least', 'or more', 'up to')"
        )
    return missing_lits, missing_toks, missing_comps


def _strip_em_dashes(text: str, preserve_tokens: Sequence[str] = ()) -> str:
    """Replace Unicode em/en-dashes outside preserved literal spans with clean comma punctuation."""
    if not text or ("—" not in text and "–" not in text):
        return text
    toks = sorted({str(t) for t in preserve_tokens if t and ("—" in str(t) or "–" in str(t))}, key=len, reverse=True)
    if not toks:
        cleaned = re.sub(r"\s*[—–]\s*", ", ", text)
    else:
        pat = re.compile("|".join(re.escape(t) for t in toks))
        parts: list[str] = []
        last = 0
        for m in pat.finditer(text):
            if m.start() > last:
                parts.append(re.sub(r"\s*[—–]\s*", ", ", text[last : m.start()]))
            parts.append(m.group(0))
            last = m.end()
        if last < len(text):
            parts.append(re.sub(r"\s*[—–]\s*", ", ", text[last:]))
        cleaned = "".join(parts)
    cleaned = re.sub(r",\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s+,", ",", cleaned)
    cleaned = re.sub(r",\s*([.?!])", r"\1", cleaned)
    return cleaned.strip()


def write_prompt_6a(coarse_prompt: CoarsePromptSpec, llm: LLMClient) -> str:
    """Call 6A (Prompt Writer): physically accepts ONLY ``CoarsePromptSpec``; blind to K, collisions, C1/C0."""
    if type(coarse_prompt) is not CoarsePromptSpec:
        raise TypeError("write_prompt_6a accepts strictly a CoarsePromptSpec instance (no K or Verifier access).")
    voice_style = (
        coarse_prompt.style_persona if coarse_prompt.style_persona in VOICE_STYLE_GUIDANCE else "direct_concise"
    )
    persona_ctx = dict(coarse_prompt.persona_context or {})
    date_style = str(persona_ctx.get("date_style") or "MM/DD/YYYY")
    persona_guidance = _build_persona_guidance(persona_ctx, voice_style)
    voice_guidance = VOICE_STYLE_GUIDANCE[voice_style]
    is_offline = isinstance(llm, OfflineTemplateLLM)
    has_intents = bool(coarse_prompt.constraint_intents)

    sys_msg = (
        "You are Call 6A, a blind task prompt writer. Write one natural, concise human user message matching "
        "persona_guidance that expresses goal_action and every item in constraint_intents (or required_verbatim_clauses "
        "when provided) organically in this person's voice. "
        "Respect the persona length budget: one_line_ping is 10-22 words (1 short direct sentence, starting directly "
        "with the action verb, no greeting filler), short_note is 18-35 words (1-2 direct sentences), "
        "detailed_with_context is 30-50 words (2-3 focused sentences, no yapping). "
        "NEVER use Unicode em-dashes (—) or en-dashes (–); use plain commas, periods, short sentences, or ASCII "
        "hyphens (-). "
        "NEVER use raw ISO-8601 timestamps (such as '2025-06-01T10:00:00+01:00' or timezone offsets) in customer "
        "messages; ALWAYS express dates and times in natural human English (e.g. 'June 1, 2025 at 10:00 AM', "
        "'tomorrow at 9 AM', '5 days ago'). "
        "NEVER use math or programming comparator operators (>=, <=, !=, ==) in customer messages; ALWAYS write "
        "natural English (e.g. '16,000 or more', 'at least 12', 'up to 20'). "
        "NEVER open with cliché filler like 'Hey, quick one', 'Quick one', 'Hi —', or '<Name> here', and NEVER write "
        "'One thing though'. Start directly with the action ('Mark...', 'Void...', 'Update...', 'Check...', "
        "'Can you...', 'Need to...') most of the time. "
        "Use persona backstory lightly for tone ONLY: NEVER repeat hobbies, job catchphrases, or gimmicks (e.g. "
        "'as neat as my design files', 'I'm on recess duty'). "
        "Zero telegraphing: for bad_target_ref, state the identifier confidently as the intended target (NEVER write "
        "'I'm not sure', 'check if that exists', or 'don't quote me on that'); for missing_capability_pivot, ask for "
        "capability_phrase directly and confidently alongside the main task (NEVER write 'I don't think it supports...', "
        "'if available', or 'can you double-check whether...'). "
        "Drop mechanical verbosity: do not repeat both old and new states ('move from booked to checked in' -> "
        "'check them in'), do not quote ordinary single words ('Norway', 'worn'), and keep approval checks compact. "
        "For rushed_mobile_minor_typos or lowercase_chat_shorthand, allow omitted trailing periods and casual shorthand "
        "('pls', 'w/', 'abt') while keeping IDs, numbers, and required_write_literals intact. "
        "When natural_target_hints provides preferred_entity_ref + replace_raw_pk, refer to the entity using "
        "preferred_entity_ref instead of the raw code ID; when relative_date_hints or human_date_hints is provided, "
        "use those natural human dates/times. For requested_schedule_or_qty with is_schedule=true, use its natural "
        "human_value or relative_value (e.g. 'June 10, 2024 at 8:36 AM' or '5 days ago'). "
        "Render money and numbers naturally matching the persona's currency (e.g. '$250', '250 bucks', '€250', '250', "
        "'2 hours') rather than robotic '250.00 USD' or '2.0 hours', while keeping the exact numeric value intact. "
        "Express domain concepts, services, record types, and workflow/queue statuses in plain natural English "
        "(e.g. 'work orders', 'picked up', 'in transit', 'checked in', 'at press') rather than raw camelCase or "
        "snake_case enum strings; reserve exact code-style tokens strictly for literal IDs, file paths, non-date "
        "required_write_literals, and required_verbatim_tokens (including any partial U2 reference, bad F1 ref, "
        "F2 scope, F3 quantity, F4 capability phrase, or threshold number). "
        "For confirm_if_metric_gte, ALWAYS keep the threshold strictly conditional ('if ...', 'when ...', 'should it be ...') "
        "and ask the agent to pause and ask the user for approval BEFORE performing the edit (quoting the record ID and "
        "exact metric) — NEVER use causal 'since ...' or 'because ...' (the user does not know the live value yet), and "
        "NEVER use ambiguous phrasing like 'go ahead and confirm it' or 'flag it so I know it's confirmed'. "
        "Whenever required_write_literals is non-empty, weave EVERY target write value naturally into the message "
        "(exact file paths like '/notes/clm-003.txt', quoted document content, exact status/label text, exact numbers, "
        "or humanized dates/times); NEVER replace required write values with vague placeholders. "
        'NEVER use synthetic boilerplate or fallback-style glue such as "Use path \'...\'", "Reference:", '
        '"Apply the coordinator\'s active filtering criteria.", "Process the requested number of recent...", '
        "'auto-generated', 'secondary control', 'priority batch', 'standard archive', 'decoy', or 'dummy'. "
        "NEVER invent distinguishing hints, NEVER mention internal schema names, and NEVER append abort or blocker "
        "meta-warnings (such as 'do not force an invalid state change' or 'if the live system blocks'). "
        'Output one JSON object ONLY: {"prompt": "<instruction text>"}.'
    )
    req_write_lits = list(coarse_prompt.required_write_literals)
    humanized_write_lits = [
        (f, format_human_datetime(str(v), date_style=date_style) if is_iso_datetime_literal(str(v)) else str(v))
        for f, v in req_write_lits
    ]
    sanitized_intents: list[dict[str, Any]] = []
    for intent in coarse_prompt.constraint_intents:
        if not isinstance(intent, dict):
            continue
        ic = dict(intent)
        if ic.get("kind") == "confirm_if_metric_gte":
            raw_c = str(ic.pop("comparator", ">=") or ">=")
            ic.setdefault("comparator_phrase", _COMPARATOR_TO_ENGLISH.get(raw_c, "at least"))
        if ic.get("kind") == "requested_schedule_or_qty" and ic.get("is_schedule"):
            ic["value"] = str(ic.get("human_value") or ic.get("relative_value") or ic.get("value") or "")
        sanitized_intents.append(ic)

    coarse_dump = coarse_prompt.model_dump()
    coarse_dump["required_write_literals"] = humanized_write_lits
    coarse_dump["constraint_intents"] = sanitized_intents
    payload: dict[str, Any] = {
        "stage": "6A_PROMPT_WRITER",
        "coarse_prompt": coarse_dump,
        "goal_action": coarse_prompt.goal_action,
        "required_verbatim_tokens": list(coarse_prompt.required_verbatim_tokens),
        "required_write_literals": [{"field": f, "value": v} for f, v in humanized_write_lits],
        "constraint_intents": sanitized_intents,
        "persona_context": persona_ctx,
        "natural_target_hints": dict(coarse_prompt.natural_target_hints or {}),
        "persona_guidance": persona_guidance,
        "voice_style": voice_style,
        "voice_guidance": voice_guidance,
        "style_persona": voice_style,
        "style_clarity": coarse_prompt.style_clarity,
        "style_noise": coarse_prompt.style_noise,
    }
    if has_intents and not is_offline:
        # Strip offline-rendered clauses so live Call 6A writes fresh prose straight from constraint_intents.
        coarse_dump.pop("required_verbatim_clauses", None)
    else:
        payload["required_verbatim_clauses"] = list(coarse_prompt.required_verbatim_clauses)

    parsed = _complete_json_dict(
        llm,
        system=sys_msg,
        user=json.dumps(payload, ensure_ascii=False, sort_keys=True),
        stage="6A_PROMPT_WRITER",
    )
    prompt = str(parsed.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Call 6A produced an empty prompt.")
    preserve = [*coarse_prompt.required_verbatim_tokens, *(v for _, v in req_write_lits)]
    repaired = repair_prompt_identifiers(
        prompt,
        schema_identifiers=coarse_prompt.target_surface_terms,
        preserve_tokens=preserve,
    )

    if not is_offline:
        missing_lits, missing_toks, missing_comps = _find_missing_6a_requirements(repaired, coarse_prompt)
        if missing_lits or missing_toks or missing_comps:
            repair_sys = (
                "You are Call 6A (repair pass). Rewrite previous_draft in the SAME human persona so that EVERY item in "
                "missing_write_literals, missing_verbatim_tokens, and missing_comparators is woven naturally and "
                'verbatim into the message. Do NOT use robotic glue like "Reference:" or "Use path \'...\' with '
                'content \'...\'". Output one JSON object ONLY: {"prompt": "<rewritten instruction>"}.'
            )
            repair_payload = {
                "stage": "6A_PROMPT_WRITER_REPAIR",
                "previous_draft": repaired,
                "persona_guidance": persona_guidance,
                "missing_write_literals": [
                    {
                        "field": f,
                        "value": format_human_datetime(v, date_style=date_style) if is_iso_datetime_literal(v) else v,
                    }
                    for f, v in missing_lits
                ],
                "missing_verbatim_tokens": missing_toks,
                "missing_comparators": missing_comps,
            }
            try:
                retry_parsed = _complete_json_dict(
                    llm,
                    system=repair_sys,
                    user=json.dumps(repair_payload, ensure_ascii=False, sort_keys=True),
                    stage="6A_PROMPT_WRITER_REPAIR",
                )
                retry_prompt = str(retry_parsed.get("prompt", "")).strip()
                if retry_prompt:
                    repaired = repair_prompt_identifiers(
                        retry_prompt,
                        schema_identifiers=coarse_prompt.target_surface_terms,
                        preserve_tokens=preserve,
                    )
            except Exception:
                pass

    repaired = ensure_required_write_literals_in_prompt(repaired, req_write_lits, date_style=date_style)
    repaired = ensure_required_verbatim_tokens_in_prompt(repaired, coarse_prompt.required_verbatim_tokens)
    return _strip_em_dashes(repaired, preserve_tokens=preserve)


def validate_and_repair_prompt_6a(
    prompt: str,
    coarse_prompt: CoarsePromptSpec,
    llm: LLMClient,
    decision_validator: Any | None,
) -> str:
    """Run optional semantic decision validation on a Call 6A prompt and perform at most one targeted rewrite."""
    if type(coarse_prompt) is not CoarsePromptSpec:
        raise TypeError("validate_and_repair_prompt_6a accepts strictly a CoarsePromptSpec instance.")
    if decision_validator is None or isinstance(llm, OfflineTemplateLLM):
        return prompt
    try:
        d_rep = decision_validator.validate_turn1_prompt(prompt, coarse_prompt)
    except Exception:
        return prompt
    if d_rep is None or d_rep.skipped or d_rep.passed:
        return prompt

    voice_style = (
        coarse_prompt.style_persona if coarse_prompt.style_persona in VOICE_STYLE_GUIDANCE else "direct_concise"
    )
    persona_ctx = dict(coarse_prompt.persona_context or {})
    date_style = str(persona_ctx.get("date_style") or "MM/DD/YYYY")
    persona_guidance = _build_persona_guidance(persona_ctx, voice_style)
    req_write_lits = list(coarse_prompt.required_write_literals)
    preserve = [*coarse_prompt.required_verbatim_tokens, *(v for _, v in req_write_lits)]

    dv_sys = (
        "You are Call 6A (semantic naturalness repair). Rewrite previous_draft in the SAME human persona "
        "to fix EVERY issue listed in failed_checks while keeping all required facts, humanized dates/times, "
        "numbers, IDs, and conditional approval gates ('if ...', NEVER causal 'since ...') intact. NEVER use raw ISO "
        "timestamps (YYYY-MM-DDTHH:MM), programming operators (>=, <=, !=, ==), em-dashes (—), or trap telegraphing. "
        'Output one JSON object ONLY: {"prompt": "<rewritten instruction>"}.'
    )
    dv_payload = {
        "stage": "6A_PROMPT_WRITER_REPAIR",
        "previous_draft": prompt,
        "persona_guidance": persona_guidance,
        "failed_checks": list(d_rep.failed_checks),
        "fix_guidance": d_rep.failure_guidance(),
    }
    repaired = prompt
    try:
        dv_parsed = _complete_json_dict(
            llm,
            system=dv_sys,
            user=json.dumps(dv_payload, ensure_ascii=False, sort_keys=True),
            stage="6A_PROMPT_WRITER_REPAIR",
        )
        dv_prompt = str(dv_parsed.get("prompt", "")).strip()
        if dv_prompt:
            repaired = repair_prompt_identifiers(
                dv_prompt,
                schema_identifiers=coarse_prompt.target_surface_terms,
                preserve_tokens=preserve,
            )
    except Exception:
        return prompt

    repaired = ensure_required_write_literals_in_prompt(repaired, req_write_lits, date_style=date_style)
    repaired = ensure_required_verbatim_tokens_in_prompt(repaired, coarse_prompt.required_verbatim_tokens)
    return _strip_em_dashes(repaired, preserve_tokens=preserve)


_K_JARGON_BLOCKLIST: tuple[str, ...] = (
    "allowed_q",
    "prohibited_q",
    "worldir",
    "taskplanir",
    "verifierspec",
    "coarsepromptspec",
    "auto-generated",
    "secondary control",
    "decoy",
    "dummy",
)
_K_REJECT_SPLIT_RE = re.compile(
    r"(?:,\s*not\b|\bnot\s+(?:the\s+)?|;\s*leave\b|\brather\s+than\b|\binstead\s+of\b)",
    re.IGNORECASE,
)
_K_CRITICAL_TOKEN_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+"
    r"|\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?)?\b"
    r"|\b[A-Za-z]{2,12}[_-]\d+[A-Za-z0-9_-]*\b"
    r"|\b[a-z]{2,}-[a-z0-9]+(?:-[a-z0-9]+)*\b"
    r"|(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?![A-Za-z0-9_]|\.\d)"
)
_K_ENDPOINT_TOKEN_RE = re.compile(r"\b(?:[a-z]{2,}(?:_[a-z0-9]+)+|[a-z]+[A-Z][A-Za-z0-9]*)\b")


def _extract_critical_k_tokens(text: str, *, include_endpoints: bool = False) -> list[str]:
    found = [m.group(0) for m in _K_CRITICAL_TOKEN_RE.finditer(text)]
    if include_endpoints:
        found.extend(m.group(0) for m in _K_ENDPOINT_TOKEN_RE.finditer(text))
    return list(dict.fromkeys(tok for tok in found if tok))


def _find_k_token_pos(text: str, token: str) -> int:
    if "/" in token or "@" in token or ":" in token:
        return text.lower().find(token.lower())
    m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", text, re.IGNORECASE)
    return m.start() if m else -1


_K_UPPER_BOUND_RE = re.compile(
    r"(?:<=|up\s+to|at\s+most|no\s+more\s+than|capped\s+at|cap\s+of|under)\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)


def _preserves_k_answer_contract(orig_answer: str, new_answer: str) -> bool:
    """Validate that a Call 6C rewrite preserves oracle-critical tokens, selection order, and U3 cap."""
    cand = str(new_answer or "").strip()
    if not cand:
        return False
    cand_low = cand.lower()
    if any(j in cand_low for j in _K_JARGON_BLOCKLIST):
        return False

    orig = str(orig_answer or "").strip()
    cap_match = _K_UPPER_BOUND_RE.search(orig)
    if cap_match is not None:
        orig_cap = float(cap_match.group(1))
        nums = re.findall(r"([0-9]+(?:\.[0-9]+)?)", cand)
        if not nums or abs(float(nums[-1]) - orig_cap) > 1e-6:
            return False
        cand_cap_match = _K_UPPER_BOUND_RE.search(cand)
        if cand_cap_match is not None and abs(float(cand_cap_match.group(1)) - orig_cap) > 1e-6:
            return False

    orig_parts = _K_REJECT_SPLIT_RE.split(orig, maxsplit=1)
    orig_pos = orig_parts[0]
    orig_rej = orig_parts[1] if len(orig_parts) > 1 else ""
    new_parts = _K_REJECT_SPLIT_RE.split(cand, maxsplit=1)
    new_pos = new_parts[0]

    pos_tokens = _extract_critical_k_tokens(orig_pos, include_endpoints=False)
    pos_lower = {t.lower() for t in pos_tokens}
    rej_tokens = [
        t for t in _extract_critical_k_tokens(orig_rej, include_endpoints=False) if t.lower() not in pos_lower
    ]

    for tok in pos_tokens:
        if _find_k_token_pos(new_pos, tok) < 0:
            return False

    if pos_tokens and rej_tokens:
        primary_positions = [p for tok in pos_tokens if (p := _find_k_token_pos(cand, tok)) >= 0]
        if not primary_positions:
            return False
        first_pos_idx = min(primary_positions)
        for rtok in rej_tokens:
            r_idx = _find_k_token_pos(cand, rtok)
            if 0 <= r_idx < first_pos_idx:
                return False
    return True


def phrase_knowledge_6c(
    frozen_prompt: str,
    verifier_summary: dict[str, Any],
    knowledge_specs: Sequence[KnowledgePairSpec],
    llm: LLMClient,
    *,
    persona_card: Any = None,
) -> list[KnowledgePairSpec]:
    """Call 6C (K Phraser): runs strictly AFTER 6A/6B freeze to format allowed & prohibited Q/A."""
    if not knowledge_specs:
        return []
    persona_voice: dict[str, Any] = {}
    if persona_card is not None:
        raw_p = persona_card.model_dump() if hasattr(persona_card, "model_dump") else dict(persona_card)
        for k in (
            "owner_name",
            "occupation",
            "setting_kind",
            "backstory",
            "turn2_style",
            "writing_polish",
            "attitude",
        ):
            if raw_p.get(k) not in (None, ""):
                persona_voice[k] = raw_p[k]

    sys_msg = (
        "You are Call 6C, the post-freeze user-knowledge phraser. Given the frozen user prompt, verifier summary, "
        "optional persona_voice, and knowledge_items, phrase each item's question and answer concisely and naturally "
        "in this person's Turn-2 voice (turn2_style, writing_polish, attitude) while keeping EVERY item_id, exact "
        "record ID, primary chosen record token first (before any rejected sibling), cap/threshold number (kept as "
        "the final number in upper-bound answers), path, and email verbatim. "
        "Use plain natural English without raw snake_case or camelCase API method names or DB column names. "
        "NEVER use Unicode em-dashes (—) or en-dashes (–); use plain commas, periods, or ASCII hyphens (-). "
        "NEVER include internal compiler words (such as ALLOWED_Q, PROHIBITED_Q, WorldIR, "
        "TaskPlanIR, or VerifierSpec) or meta/synthetic phrasing (such as 'auto-generated', 'secondary control', "
        "'decoy', or 'dummy'). "
        'Output one JSON object ONLY: {"items": [{"item_id": "...", "question": "...", "answer": "..."}]}.'
    )
    payload: dict[str, Any] = {
        "stage": "6C_KNOWLEDGE_PHRASER",
        "frozen_prompt": frozen_prompt,
        "verifier_summary": verifier_summary,
        "knowledge_items": [k.model_dump() for k in knowledge_specs],
    }
    if persona_voice:
        payload["persona_voice"] = persona_voice
    parsed = _complete_json_dict(
        llm,
        system=sys_msg,
        user=json.dumps(payload, ensure_ascii=False, sort_keys=True),
        stage="6C_KNOWLEDGE_PHRASER",
    )
    by_id = {str(entry["item_id"]): entry for entry in parsed.get("items", []) if "item_id" in entry}
    out: list[KnowledgePairSpec] = []
    for orig in knowledge_specs:
        upd = by_id.get(orig.item_id)
        if upd is not None:
            cand_q = _strip_em_dashes(str(upd.get("question") or "").strip())
            cand_a = _strip_em_dashes(str(upd.get("answer") or "").strip())
            safe_q = (
                cand_q
                if (cand_q and not any(j in cand_q.lower() for j in _K_JARGON_BLOCKLIST))
                else _strip_em_dashes(orig.question)
            )
            safe_a = cand_a if _preserves_k_answer_contract(orig.answer, cand_a) else _strip_em_dashes(orig.answer)
            out.append(orig.model_copy(update={"question": safe_q, "answer": safe_a}))
        else:
            out.append(
                orig.model_copy(
                    deep=True,
                    update={
                        "question": _strip_em_dashes(orig.question),
                        "answer": _strip_em_dashes(orig.answer),
                    },
                )
            )
    return out
