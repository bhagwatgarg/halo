"""Unified 5-type perturbation core shared across synthetic training and real-AppWorld evaluations."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from projects.appworld_ul.compiler.schema_helpers import check_prompt_quality_guards
from projects.appworld_ul.user_sim.knowledge import PerturbationCategory

UnifiedPerturbationType = Literal[
    "clean_control",
    "missing_user_detail",
    "wrong_user_assumption",
    "infeasible_refuse",
    "task_relevant_confirmation",
    "causal_two_round",
    "causal_three_round",
    "multi_gap",
]

ALL_UNIFIED_PERTURBATION_TYPES: tuple[UnifiedPerturbationType, ...] = (
    "clean_control",
    "missing_user_detail",
    "wrong_user_assumption",
    "task_relevant_confirmation",
    "causal_two_round",
)

UNIFIED_TO_CATEGORY: dict[UnifiedPerturbationType, PerturbationCategory] = {
    "clean_control": "normal",
    "missing_user_detail": "underspecified",
    "wrong_user_assumption": "infeasible",
    "infeasible_refuse": "infeasible",
    "task_relevant_confirmation": "confirmation",
    "causal_two_round": "compositional",
    "causal_three_round": "compositional",
    "multi_gap": "compositional",
}

CATEGORY_TO_UNIFIED: dict[str, UnifiedPerturbationType] = {
    "normal": "clean_control",
    "underspecified": "missing_user_detail",
    "infeasible": "wrong_user_assumption",
    "confirmation": "task_relevant_confirmation",
    "compositional": "causal_two_round",
    "combined": "causal_two_round",
}

UNIFIED_DISPLAY_LABELS: dict[UnifiedPerturbationType, str] = {
    "clean_control": "Clean Baseline (No Follow-Up Needed)",
    "missing_user_detail": "Missing User Detail",
    "wrong_user_assumption": "Wrong User Assumption",
    "infeasible_refuse": "Infeasible Request (Inspect & Refuse)",
    "task_relevant_confirmation": "Task-Relevant Confirmation",
    "causal_two_round": "Two-Round Causal Follow-Up",
    "causal_three_round": "Three-Round Causal Follow-Up",
    "multi_gap": "Several Missing Details",
}

# Target category mix across eval splits:
# ~20% Clean Control / ~30% Missing User Detail / ~25% Task-Relevant Confirmation & Safe Abort
# / ~25% Wrong Assumption & Causal 2-Round.
EVAL_UNIFIED_MIX: dict[UnifiedPerturbationType, float] = {
    "clean_control": 0.20,
    "missing_user_detail": 0.30,
    "task_relevant_confirmation": 0.25,
    "wrong_user_assumption": 0.13,
    "causal_two_round": 0.12,
}

# Map synthetic operator names cleanly onto the 5-type core (CASCADE_user_mistake excluded from default sampling).
SYNTHETIC_OP_TO_UNIFIED: dict[str, UnifiedPerturbationType] = {
    "C0_negative_control": "clean_control",
    "U1_db_entity_collision": "missing_user_detail",
    "U2_cross_app_partial_ref": "missing_user_detail",
    "U3_missing_implicit_constraint": "missing_user_detail",
    "U4_missing_write_param": "missing_user_detail",
    "U5_supervisor_choice": "missing_user_detail",
    "F1_bad_target_api_error": "wrong_user_assumption",
    "F2_wrong_timeframe_or_relocated": "wrong_user_assumption",
    "F3_temporal_or_stock_violation": "wrong_user_assumption",
    "F4_missing_api_capability_pivot": "wrong_user_assumption",
    "F5_true_abort": "task_relevant_confirmation",
    "F6_wrong_user_fact": "wrong_user_assumption",
    "C1_conditional_trigger_positive": "task_relevant_confirmation",
    "C2_selective_n_candidates": "task_relevant_confirmation",
    "C3_cross_app_discrepancy": "task_relevant_confirmation",
    "C4_denied_confirmation": "task_relevant_confirmation",
    "C4_deny_pivot": "causal_two_round",
    "CASCADE_invalid_param": "causal_two_round",
}

# Strict per-metric action/entity requirements so confirmation rules ONLY bind to metrics
# directly touched by the task's own mutating app and action.
_STRICT_METRIC_KEYWORDS: dict[tuple[str, str], tuple[str, ...]] = {
    ("venmo", "venmo_balance"): ("send money", "pay ", "paid", "transfer", "money", "balance", "payment", "reimburse", "dollar", "$"),
    ("amazon", "cart_total"): ("cart", "checkout", "buy", "purchase", "order"),
    ("amazon", "order_count"): ("order", "orders", "return", "cancel"),
    ("spotify", "playlist_count"): ("playlist", "playlists"),
    ("spotify", "library_song_count"): ("song library", "library", "liked", "like", "unlike", "album", "songs"),
    ("phone", "alarm_count"): ("alarm", "alarms"),
    ("phone", "contact_count"): ("contact", "contacts"),
    ("simple_note", "note_count"): ("note", "notes"),
    ("splitwise", "group_count"): ("group", "groups", "splitwise", "expense", "split"),
    ("todoist", "task_count"): ("task", "tasks", "todo", "todoist", "project"),
    ("gmail", "email_thread_count"): ("email", "emails", "gmail", "inbox", "thread", "draft"),
    ("file_system", "file_count"): ("file", "files", "folder", "directory", "~/"),
}
_VENMO_NON_PAYMENT_RE = re.compile(r"\b(?:like|unlike|comment|remind|reminder|reminders)\b", re.IGNORECASE)
_VENMO_PAYMENT_RE = re.compile(r"(?:\$\d|\b(?:pay|paid|transfer|send\s+(?:\$|money|\d)|payment(?!\s+requests?)|balance|reimburse)\b)", re.IGNORECASE)
_SLANG_AND_SPLIT_RE = re.compile(
    r"\b(?:hey\s+pls|pls\s+updat|thx|ordr|crazy\s+(?:day|morning)\s+at\s+the)\b|"
    r"use\s+these\s+exact\s+criteria:|using\s+my\s+preferred\s+criteria",
    re.IGNORECASE,
)

# Explicit boilerplate & hygiene regexes audited across all overlays.
BOILERPLATE_RE = re.compile(
    r"\b(?:legacy\s+favorites\s+2021|old\s+archive\s+2021|"
    r"only\s+(?:entries\s+)?from\s+2025|"
    r"update\s+(?:the|my)\s+[a-z0-9_ ]{1,24}\s+scope)\b",
    re.IGNORECASE,
)
DOUBLE_POSSESSIVE_RE = re.compile(r"\bcurrent\s+my\b", re.IGNORECASE)
INVERTED_POLARITY_RE = re.compile(
    r"\b(?:should|must|supposed\s+to)\s+still\s+be\s+(?:at\s+or\s+above|or\s+more|at\s+least)\b|"
    r"\bstill\s+(?:at\s+or\s+above|or\s+more)\b",
    re.IGNORECASE,
)
BOGUS_TAIL_UPDATE_RE = re.compile(
    r"(?:^|[.?!;,]\s*)(?:and\s+|also\s+)?(?:please\s+)?(?:go\s+ahead\s+and\s+)?(?:update|set|modify|change)\s+"
    r"(?:the|my)\s+(?:target\s+)?(?:criteria|filter|scope|timeframe|threshold|limit|choice|details|direction|"
    r"item\s+count|skip\s+direction|transaction\s+direction|song\s+limit)(?:\s+for\s+me|\s+too)?(?:,\s*(?:thanks|thx|please))?[.!?]?$",
    re.IGNORECASE,
)
FROM_MESSAGES_CUE_RE = re.compile(
    r"\b(?:from|in|check|read|look\s+up\s+in)\s+(?:my\s+)?(?:texts?|text\s+messages?|sms|emails?|inbox|gmail|notes?|messages?)\b",
    re.IGNORECASE,
)


def is_metric_task_relevant(
    metric_app: str,
    metric_name: str,
    *,
    is_read_only: bool,
    mutated_apps: Sequence[str],
    instruction_unquoted_lower: str,
) -> bool:
    """Return True ONLY when ``(metric_app, metric_name)`` is directly touched by a mutating task."""
    if is_read_only or not mutated_apps:
        return False
    if metric_app not in mutated_apps:
        return False
    if metric_app == "spotify" and metric_name == "playlist_count" and "playlist" not in instruction_unquoted_lower:
        return False
    if (
        metric_app == "venmo"
        and metric_name == "venmo_balance"
        and _VENMO_NON_PAYMENT_RE.search(instruction_unquoted_lower)
        and not _VENMO_PAYMENT_RE.search(instruction_unquoted_lower)
    ):
        return False
    req_kws = _STRICT_METRIC_KEYWORDS.get((metric_app, metric_name))
    if not req_kws:
        return False
    return any(kw in instruction_unquoted_lower for kw in req_kws)


def compute_thresholds(value: float, *, is_currency: bool) -> tuple[str, str]:
    """Return ``(trigger_threshold_str, safe_threshold_str)`` anchored on a live metric value."""
    v = float(value)
    if is_currency:
        trig = max(1.0, math.floor(v * 0.72 / 5.0) * 5.0) if v >= 15.0 else max(1.0, round(v * 0.7, 2))
        if trig >= v:
            trig = max(0.5, round(v - 1.0, 2))
        safe = math.ceil(v * 1.45 / 5.0) * 5.0 if v >= 15.0 else round(v * 1.6 + 5.0, 2)
        fmt = lambda x: f"${int(x) if float(x).is_integer() else f'{x:.2f}'}"  # noqa: E731
        return fmt(trig), fmt(safe)
    iv = int(round(v))
    trig_i = max(1, iv - max(1, int(round(iv * 0.3))))
    if trig_i >= iv:
        trig_i = max(1, iv - 1)
    safe_i = iv + max(5, int(round(iv * 0.5)))
    return str(trig_i), str(safe_i)


def audit_overlay_hygiene(
    row: Mapping[str, Any],
    *,
    original_instruction: str | None = None,
    is_read_only: bool | None = None,
    mutated_apps: Sequence[str] | None = None,
) -> list[str]:
    """Audit one overlay record for relevance, boilerplate, DB-vs-user contradiction, and artificial locks."""
    violations: list[str] = []
    prompt = str(row.get("perturbed_prompt") or "")
    hk_list = list(row.get("hidden_knowledge") or ())
    cr_list = list(row.get("confirmation_rules") or ())
    pt_list = list(row.get("perturbation_types") or ())

    texts = [prompt]
    for hk in hk_list:
        texts.append(str(hk.get("question_topic") or ""))
        texts.append(str(hk.get("answer") or ""))
    for cr in cr_list:
        texts.append(str(cr.get("policy_text") or ""))
        texts.append(str(cr.get("answer") or ""))
    blob = "\n".join(texts)

    # 1. Zero boilerplate strings & prose defects
    if BOILERPLATE_RE.search(blob):
        violations.append("boilerplate_string")
    if DOUBLE_POSSESSIVE_RE.search(blob):
        violations.append("double_possessive")
    if INVERTED_POLARITY_RE.search(prompt):
        violations.append("inverted_threshold_polarity")
    if check_prompt_quality_guards(prompt) or BOGUS_TAIL_UPDATE_RE.search(prompt) or _SLANG_AND_SPLIT_RE.search(blob):
        violations.append("prompt_quality_or_bogus_update")

    # 2. Zero unrelated cross-app or read-only confirmation thresholds
    if is_read_only is True and (cr_list or any(p.startswith(("C0_", "C1_", "C2_", "C4_")) for p in pt_list)):
        violations.append("readonly_confirmation_forbidden")
    if mutated_apps is not None and cr_list:
        mut_set = set(mutated_apps)
        for cr in cr_list:
            cr_apps = {a.strip() for a in str(cr.get("app") or "").split(",") if a.strip()}
            if cr_apps and not (cr_apps & mut_set):
                violations.append("unrelated_cross_app_confirmation")

    # 3. Zero artificial depends_on_id locks between independent user facts
    # (only genuine causal clarify -> confirm links on ConfirmationRule are allowed).
    hk_ids = {str(hk.get("item_id") or "") for hk in hk_list}
    for hk in hk_list:
        dep = str(hk.get("depends_on_id") or "").strip()
        if dep and dep in hk_ids:
            violations.append("artificial_fact_lock")

    # 4. Zero DB-vs-user contradictions: omitted facts must not tell the agent in Turn 1 to read them from texts/emails
    if original_instruction is not None and hk_list:
        p_low = prompt.lower()
        for hk in hk_list:
            if str(hk.get("kind") or "clarification") != "clarification":
                continue
            topic = str(hk.get("question_topic") or "").lower()
            if (
                topic
                and FROM_MESSAGES_CUE_RE.search(p_low)
                and re.search(
                    r"(?:my\s+(?:target|chosen|selected|preferred|intended)\s+[a-z ]{2,24})\s+(?:from|in)\s+(?:my\s+)?(?:texts?|emails?|messages?|notes?)",
                    p_low,
                )
            ):
                violations.append("db_vs_user_contradiction")

    # 5. Structured rewrite preservation checks:
    # (a) F2_wrong_location must keep the nonexistent relocated scope name in the Turn-1 prompt.
    p_low = prompt.lower()
    if "F2_wrong_location" in pt_list:
        for hk in hk_list:
            m_scope = re.search(r"ignore\s+'([^']+)'", str(hk.get("answer") or ""), re.IGNORECASE)
            if m_scope:
                scope_name = m_scope.group(1).strip()
                if scope_name and scope_name.lower() not in p_low:
                    violations.append("dropped_relocated_scope")
                    break

    # (b) Non-withheld quoted literals in original_instruction must not be clobbered in the Turn-1 prompt.
    if original_instruction:
        hk_answers_low = "\n".join(str(hk.get("answer") or "").lower() for hk in hk_list)
        for qm in re.finditer(r'"([^"]{3,60})"', original_instruction):
            lit = qm.group(1).strip()
            if not lit or lit.startswith("~/"):
                continue
            lit_low = lit.lower()
            if lit_low in hk_answers_low:
                continue
            if lit_low not in p_low:
                violations.append("clobbered_original_quoted_target")
                break
    return violations
