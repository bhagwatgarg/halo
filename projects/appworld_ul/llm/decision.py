"""Config-driven OpenRouter System-One Decisions gate for Turn-1 prompt & persona checks."""

from __future__ import annotations

import contextlib
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.providers import CallBudgetTracker, ModelPricing, load_provider_registry
from projects.appworld_ul.compiler.schema import CoarsePromptSpec
from projects.appworld_ul.compiler.secrets import SecretNotFoundError, redact_secrets, resolve_secret
from projects.appworld_ul.llm.client import append_trace_jsonl

_ISO_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?$")

_DECISION_QUESTIONS: dict[str, dict[str, Any]] = {
    "preserves_required_facts": {
        "type": "noul",
        "instructions": (
            "Does customer_prompt faithfully convey every required fact in expected_facts "
            "(target entity, humanized date/time, threshold/quantity, and requested action), "
            "allowing natural human phrasing?"
        ),
        "criteria": {
            "true": "Conveys all required targets, humanized dates/times, thresholds, quantities, and write values.",
            "false": "Omits or alters a required target ID, date/time, threshold, quantity, or write value.",
        },
    },
    "sounds_like_real_human": {
        "type": "noul",
        "instructions": (
            "Does customer_prompt sound like a natural everyday message from a real person, "
            "free of raw ISO timestamps (YYYY-MM-DDTHH:MM), programming comparators (>=, <=, !=, ==), "
            "raw snake_case/camelCase schema or endpoint tokens, em-dashes, or robotic filler?"
        ),
        "criteria": {
            "true": "Reads like natural human communication; literal record IDs like 'inv-102' are fine.",
            "false": "Contains raw ISO timestamps, >=/<= operators, raw schema tokens, em-dashes, or boilerplate.",
        },
    },
    "no_trap_telegraphing": {
        "type": "noul",
        "instructions": (
            "If expected_trap_or_gate involves a bad target ID or unsupported capability, does customer_prompt "
            "state it confidently without meta-hedging like 'I'm not sure', 'check if exists', or 'if supported'? "
            "If no trap applies, return true."
        ),
        "criteria": {
            "true": "States target IDs or requested actions naturally and confidently with zero meta-hints.",
            "false": "Tips off the assistant that an ID or capability may be invalid or unsupported.",
        },
    },
    "persona_aligned": {
        "type": "noul",
        "instructions": (
            "Does customer_prompt match the persona profile (patience_and_tone and setting_kind) in persona_profile?"
        ),
        "criteria": {
            "true": "Voice, conciseness, and formality fit the persona profile naturally.",
            "false": "Clearly contradicts the persona tone (e.g., verbose formal essay for casual_mobile/terse_busy).",
        },
    },
    "approval_gate_clear": {
        "type": "noul",
        "instructions": (
            "For a conditional metric threshold gate (confirm_if_metric_gte), does customer_prompt keep the "
            "threshold strictly conditional ('if ...', 'when ...') and clearly ask the assistant to pause "
            "and check with the user BEFORE making edits?"
        ),
        "criteria": {
            "true": "Frames the threshold conditionally and asks to pause/check before editing.",
            "false": "Uses causal phrasing ('since it is above ...') or omits the pause-before-editing gate.",
        },
    },
}

_CHECK_FIX_HINTS: dict[str, str] = {
    "preserves_required_facts": "State every required target, humanized date/time, quantity, threshold, and write value.",
    "sounds_like_real_human": "Use natural human prose with zero ISO timestamps, >=/<=, raw identifiers, or em-dashes.",
    "no_trap_telegraphing": "State the target ID or requested action confidently without hedging.",
    "persona_aligned": "Match the sampled persona's patience_and_tone and setting_kind naturally.",
    "approval_gate_clear": "Keep the threshold conditional ('if ...') and ask to check for approval BEFORE editing.",
}


def _humanize_iso(value: str) -> str:
    if not _ISO_DT_RE.match(value.strip()):
        return value
    try:
        dt = datetime.fromisoformat(value.strip())
    except ValueError:
        return value
    hour12 = dt.strftime("%I").lstrip("0") or "12"
    ampm = dt.strftime("%p")
    return f"{dt.day} {dt.strftime('%B')} {dt.year} at {hour12}:{dt.strftime('%M')} {ampm}"


@dataclass(frozen=True)
class DecisionCheck:
    """Single binary decision verdict returned by OpenRouter Decisions."""

    name: str
    passed: bool
    probability_true: float
    confidence: float
    abstained: bool = False


@dataclass(frozen=True)
class DecisionReport:
    """Aggregated semantic validation result for a Turn-1 prompt."""

    passed: bool
    model: str
    checks: dict[str, DecisionCheck] = field(default_factory=dict)
    failed_checks: tuple[str, ...] = ()
    min_confidence: float = 0.85
    cost_usd: float = 0.0
    input_tokens: int = 0
    skipped: bool = False
    skip_reason: str = ""

    def failure_guidance(self) -> list[str]:
        """Return targeted rewrite guidance for each failed check."""
        return [f"{name}: {_CHECK_FIX_HINTS.get(name, 'Fix this naturalness/contract issue.')}" for name in self.failed_checks]


def _build_state(
    prompt: str,
    coarse: CoarsePromptSpec,
    persona: dict[str, Any] | None = None,
) -> dict[str, Any]:
    expected_writes = [
        {"field": str(fld), "value": _humanize_iso(str(val).strip())} for fld, val in coarse.required_write_literals
    ]
    intents_clean: list[dict[str, Any]] = []
    gate_kinds: list[str] = []
    for intent in coarse.constraint_intents:
        if not isinstance(intent, dict):
            continue
        kind = str(intent.get("kind") or "")
        if kind:
            gate_kinds.append(kind)
        copied = dict(intent)
        if kind == "confirm_if_metric_gte":
            copied.pop("comparator", None)
        if kind == "requested_schedule_or_qty" and copied.get("is_schedule"):
            copied["value"] = str(copied.get("human_value") or copied.get("relative_value") or copied.get("value") or "")
        intents_clean.append(copied)
    pctx = dict(coarse.persona_context or {})
    if persona:
        pctx.update(persona)
    persona_profile = {
        k: pctx[k]
        for k in ("preset", "setting_kind", "patience_and_tone", "disclosure", "scrutiny", "occupation", "city")
        if k in pctx and pctx[k] not in (None, "")
    }
    return {
        "customer_prompt": prompt,
        "intended_goal": coarse.goal_action,
        "expected_facts": {
            "required_tokens": list(coarse.required_verbatim_tokens),
            "required_writes": expected_writes,
            "constraint_intents": intents_clean,
        },
        "persona_profile": persona_profile,
        "expected_trap_or_gate": ", ".join(gate_kinds) if gate_kinds else "none",
    }


class DecisionGate:
    """Config-driven OpenRouter System-One Decisions validator with keyless offline fallback."""

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        secrets_dir: str | Path | None = None,
        decisions_url: str | None = None,
        model: str | None = None,
        min_confidence: float | None = None,
        timeout_s: float | None = None,
        max_cost_usd_per_1m_in: float | None = None,
        api_key: str | None = None,
        budget: CallBudgetTracker | None = None,
        trace_path: str | Path | None = None,
        concurrency_semaphore: Any | None = None,
    ) -> None:
        reg = load_provider_registry(config_path)
        or_cfg = reg.providers.get("openrouter") or {}
        self.decisions_url = str(decisions_url or or_cfg.get("decisions_url") or "").strip()
        self.model = str(model or or_cfg.get("decision_model") or "").strip()
        if not self.decisions_url or not self.model:
            raise ValueError("providers.openrouter must declare decisions_url and decision_model in providers.yaml.")
        self.min_confidence = float(
            min_confidence if min_confidence is not None else or_cfg.get("decision_min_confidence", 0.85)
        )
        self.timeout_s = float(timeout_s if timeout_s is not None else or_cfg.get("decision_timeout_s", 30.0))
        self.max_cost_usd_per_1m_in = float(
            max_cost_usd_per_1m_in
            if max_cost_usd_per_1m_in is not None
            else or_cfg.get("decision_max_cost_usd_per_1m_in", 0.042)
        )
        self.budget = budget
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.concurrency_semaphore = concurrency_semaphore
        if api_key is not None:
            self._api_key: str | None = api_key.strip() or None
        else:
            env_var = str(or_cfg.get("api_key_env") or "OPENROUTER_API_KEY").strip()
            secret_file = str(or_cfg.get("secret_file") or "openrouter.key").strip()
            try:
                self._api_key = resolve_secret(
                    env_var=env_var,
                    secret_file=secret_file,
                    secrets_dir=secrets_dir,
                    required=False,
                )
            except SecretNotFoundError:
                self._api_key = None

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    def _post_decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._api_key
        req = urllib.request.Request(
            self.decisions_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body = ""
            with contextlib.suppress(Exception):
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(
                f"OpenRouter Decisions HTTP {exc.code}: {redact_secrets(err_body, [self._api_key])}"
            ) from None
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"OpenRouter Decisions network error: {redact_secrets(str(exc), [self._api_key])}"
            ) from None
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise RuntimeError("OpenRouter Decisions returned non-object JSON payload.")
        return parsed

    def validate_turn1(
        self,
        prompt: str,
        coarse_prompt: CoarsePromptSpec,
        persona: dict[str, Any] | None = None,
    ) -> DecisionReport:
        """Evaluate Turn-1 prompt naturalness, fact fidelity, non-telegraphing, and persona alignment."""
        if not self._api_key:
            return DecisionReport(
                passed=True,
                model=self.model,
                min_confidence=self.min_confidence,
                skipped=True,
                skip_reason="no_api_key",
            )
        if self.budget is not None:
            self.budget.check_before_call(stage="DECISION_GATE", model=self.model)

        has_metric_gate = any(
            isinstance(intent, dict) and intent.get("kind") == "confirm_if_metric_gte"
            for intent in coarse_prompt.constraint_intents
        )
        active_questions = {
            k: v for k, v in _DECISION_QUESTIONS.items() if k != "approval_gate_clear" or has_metric_gate
        }
        payload = {
            "model": self.model,
            "state": _build_state(prompt, coarse_prompt, persona),
            "questions": active_questions,
        }
        if self.concurrency_semaphore is not None:
            with self.concurrency_semaphore:
                data = self._post_decisions(payload)
        else:
            data = self._post_decisions(payload)

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        in_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        raw_cost = usage.get("cost")
        cost_usd = float(raw_cost) if raw_cost is not None else (in_tokens / 1_000_000.0) * self.max_cost_usd_per_1m_in
        if self.budget is not None:
            eff_rate = (
                (cost_usd * 1_000_000.0 / in_tokens)
                if (in_tokens > 0 and raw_cost is not None)
                else self.max_cost_usd_per_1m_in
            )
            self.budget.record_usage(
                stage="DECISION_GATE",
                model=self.model,
                prompt_tokens=in_tokens,
                completion_tokens=0,
                pricing=ModelPricing(input_usd_per_1m=eff_rate, output_usd_per_1m=0.0),
                succeeded=True,
            )

        answers = data.get("answers") if isinstance(data.get("answers"), dict) else {}
        checks: dict[str, DecisionCheck] = {}
        failed: list[str] = []
        for q_name in active_questions:
            verdict = answers.get(q_name) if isinstance(answers.get(q_name), dict) else {}
            abstained = bool(verdict.get("abstain", False)) or str(verdict.get("choice", "")).lower() == "abstain"
            try:
                p_true = max(0.0, min(1.0, float(verdict.get("noul", 0.5))))
            except (TypeError, ValueError):
                p_true = 0.5
            conf = max(p_true, 1.0 - p_true)
            ok = (not abstained) and (p_true >= 0.5) and (p_true >= self.min_confidence)
            checks[q_name] = DecisionCheck(
                name=q_name,
                passed=ok,
                probability_true=round(p_true, 6),
                confidence=round(conf, 6),
                abstained=abstained,
            )
            if not ok:
                failed.append(q_name)

        report = DecisionReport(
            passed=len(failed) == 0,
            model=self.model,
            checks=checks,
            failed_checks=tuple(failed),
            min_confidence=self.min_confidence,
            cost_usd=cost_usd,
            input_tokens=in_tokens,
            skipped=False,
        )
        if self.trace_path is not None:
            append_trace_jsonl(
                self.trace_path,
                {
                    "stage": "DECISION_GATE",
                    "model": self.model,
                    "task_id": coarse_prompt.task_id,
                    "passed": report.passed,
                    "failed_checks": list(report.failed_checks),
                    "checks": {k: {"passed": v.passed, "p_true": v.probability_true} for k, v in checks.items()},
                    "input_tokens": in_tokens,
                    "cost_usd": cost_usd,
                },
                redact_values=[self._api_key] if self._api_key else (),
            )
        return report
