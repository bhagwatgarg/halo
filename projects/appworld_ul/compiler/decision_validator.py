"""Config-driven OpenRouter Decision Model offline Turn-1 prompt validator."""

from __future__ import annotations

import contextlib
import json
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.prose import format_human_datetime, is_iso_datetime_literal
from projects.appworld_ul.compiler.providers import CallBudgetTracker, ModelPricing, load_provider_registry
from projects.appworld_ul.compiler.schema import CoarsePromptSpec
from projects.appworld_ul.compiler.secrets import SecretNotFoundError, redact_secrets, resolve_secret

_TRACE_LOCK = threading.Lock()

_DECISION_QUESTIONS: dict[str, dict[str, Any]] = {
    "preserves_required_facts": {
        "type": "noul",
        "instructions": (
            "Does customer_prompt faithfully convey every required fact in expected_facts "
            "(target entity, humanized date/time, threshold/quantity, and requested action), "
            "allowing natural human phrasing and formatting?"
        ),
        "criteria": {
            "true": (
                "Conveys all required targets, humanized dates/times, thresholds, quantities, and write values "
                "(e.g. 'June 1 at 10 AM' for an ISO datetime, '138,000' for '138000')."
            ),
            "false": "Omits or alters a required target ID, date/time, threshold, quantity, or write value.",
        },
    },
    "sounds_like_real_human": {
        "type": "noul",
        "instructions": (
            "Does customer_prompt sound like a natural everyday Slack or email message from a real person, "
            "free of raw ISO timestamps (YYYY-MM-DDTHH:MM), programming comparators (>=, <=, !=, ==), "
            "raw snake_case schema/endpoint tokens, em-dashes, or robotic filler?"
        ),
        "criteria": {
            "true": (
                "Reads like concise natural human speech. Literal entity IDs like 'ba_1010', 'entry filing 4', "
                "or 'le_1019' and normal domain nouns are valid human references."
            ),
            "false": (
                "Contains raw ISO timestamps ('2025-06-01T10:00:00+01:00'), math comparators ('>= 16000'), "
                "raw snake_case columns/endpoints ('sync_ebird_sightings'), em-dashes, or robotic boilerplate."
            ),
        },
    },
    "no_trap_telegraphing": {
        "type": "noul",
        "instructions": (
            "If expected_trap_or_gate involves a bad target ID or unsupported capability, does customer_prompt "
            "state it naturally and confidently without hinting 'I'm not sure', 'check if that exists', "
            "'if available', or 'double-check whether supported'? If no trap applies, return true."
        ),
        "criteria": {
            "true": (
                "States target IDs or requested actions confidently with zero meta-hints "
                "(e.g. 'update invoice 109 and pull the daily export')."
            ),
            "false": (
                "Hedges or tips off the assistant that an ID or capability may be invalid "
                "(e.g. 'not sure if id 99 exists', 'check if supported', 'if available')."
            ),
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
            "true": (
                "Frames the threshold conditionally and asks to pause/check before editing "
                "(e.g. 'if the value is 138,000 or more, ask me first')."
            ),
            "false": (
                "Uses causal phrasing asserting the threshold already holds (e.g. 'since the value is above 138,000'), "
                "omits the check-before-editing gate, or says ambiguously 'go ahead and confirm it'."
            ),
        },
    },
}

_CHECK_FIX_HINTS: dict[str, str] = {
    "preserves_required_facts": (
        "Ensure every required target, humanized date/time, quantity, threshold, and write value is stated clearly."
    ),
    "sounds_like_real_human": (
        "Rewrite in natural everyday English with zero raw ISO timestamps, zero >=/<= operators, "
        "zero raw snake_case identifiers, zero em-dashes, and zero robotic filler."
    ),
    "no_trap_telegraphing": (
        "State the requested target ID or capability confidently as expected, without hedging like "
        "'I'm not sure', 'if supported', or 'check if that exists'."
    ),
    "approval_gate_clear": (
        "Explicitly ask the assistant to pause and check with you for approval BEFORE making the change."
    ),
}


@dataclass(frozen=True)
class DecisionCheckResult:
    """Single binary decision verdict returned by the OpenRouter Decisions endpoint."""

    name: str
    passed: bool
    probability_true: float
    confidence: float
    abstained: bool = False


@dataclass(frozen=True)
class DecisionValidationReport:
    """Aggregated result of validating a Turn-1 prompt with OpenRouter Decisions."""

    passed: bool
    model: str
    checks: dict[str, DecisionCheckResult] = field(default_factory=dict)
    failed_checks: tuple[str, ...] = ()
    min_confidence: float = 0.85
    cost_usd: float = 0.0
    input_tokens: int = 0
    skipped: bool = False
    skip_reason: str = ""

    def failure_guidance(self) -> list[str]:
        """Return concise rewrite instructions for every failed decision check."""
        return [
            f"{name}: {_CHECK_FIX_HINTS.get(name, 'Fix this naturalness/contract issue.')}"
            for name in self.failed_checks
        ]


def _build_validation_state(prompt: str, coarse_prompt: CoarsePromptSpec) -> dict[str, Any]:
    pctx = dict(coarse_prompt.persona_context or {})
    date_style = str(pctx.get("date_style") or "MM/DD/YYYY")
    expected_writes: list[dict[str, str]] = []
    for fld, val in coarse_prompt.required_write_literals:
        val_s = str(val).strip()
        if is_iso_datetime_literal(val_s):
            val_s = format_human_datetime(val_s, date_style=date_style)
        expected_writes.append({"field": str(fld), "value": val_s})

    intents_clean: list[dict[str, Any]] = []
    gate_kinds: list[str] = []
    for intent in coarse_prompt.constraint_intents:
        if not isinstance(intent, dict):
            continue
        kind = str(intent.get("kind") or "")
        if kind:
            gate_kinds.append(kind)
        copied = dict(intent)
        if kind == "confirm_if_metric_gte":
            copied.pop("comparator", None)
        if kind == "requested_schedule_or_qty" and copied.get("is_schedule"):
            copied["value"] = str(
                copied.get("human_value") or copied.get("relative_value") or copied.get("value") or ""
            )
        intents_clean.append(copied)

    return {
        "customer_prompt": prompt,
        "intended_goal": coarse_prompt.goal_action,
        "expected_facts": {
            "required_tokens": list(coarse_prompt.required_verbatim_tokens),
            "required_writes": expected_writes,
            "constraint_intents": intents_clean,
        },
        "constraint_ops": gate_kinds,
        "expected_trap_or_gate": ", ".join(gate_kinds) if gate_kinds else "none",
    }


class OpenRouterDecisionValidator:
    """Config-driven semantic validator for offline Turn-1 prompts via OpenRouter Decisions API."""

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
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.decisions_url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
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

    def validate_turn1_prompt(
        self,
        prompt: str,
        coarse_prompt: CoarsePromptSpec,
    ) -> DecisionValidationReport:
        """Run all 4 parallel binary naturalness/contract checks in a single OpenRouter Decisions call."""
        if not self._api_key:
            return DecisionValidationReport(
                passed=True,
                model=self.model,
                min_confidence=self.min_confidence,
                skipped=True,
                skip_reason="no_api_key",
            )

        if self.budget is not None:
            self.budget.check_before_call()

        has_metric_gate = any(
            isinstance(intent, dict) and intent.get("kind") == "confirm_if_metric_gte"
            for intent in coarse_prompt.constraint_intents
        )
        active_questions = {
            k: v for k, v in _DECISION_QUESTIONS.items() if k != "approval_gate_clear" or has_metric_gate
        }
        payload = {
            "model": self.model,
            "state": _build_validation_state(prompt, coarse_prompt),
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
            eff_in_rate = (
                (cost_usd * 1_000_000.0 / in_tokens)
                if (in_tokens > 0 and raw_cost is not None)
                else self.max_cost_usd_per_1m_in
            )
            self.budget.record_usage(
                stage="6A_DECISION_VALIDATOR",
                model=self.model,
                prompt_tokens=in_tokens,
                completion_tokens=0,
                pricing=ModelPricing(input_usd_per_1m=eff_in_rate, output_usd_per_1m=0.0),
                succeeded=True,
            )

        answers = data.get("answers") if isinstance(data.get("answers"), dict) else {}
        checks: dict[str, DecisionCheckResult] = {}
        failed: list[str] = []
        for q_name in active_questions:
            verdict = answers.get(q_name) if isinstance(answers.get(q_name), dict) else {}
            abstained = bool(verdict.get("abstain", False)) or str(verdict.get("choice", "")).lower() == "abstain"
            raw_noul = verdict.get("noul", 0.5)
            try:
                p_true = max(0.0, min(1.0, float(raw_noul)))
            except (TypeError, ValueError):
                p_true = 0.5
            conf = max(p_true, 1.0 - p_true)
            ok = (not abstained) and (p_true >= 0.5) and (p_true >= self.min_confidence)
            checks[q_name] = DecisionCheckResult(
                name=q_name,
                passed=ok,
                probability_true=round(p_true, 6),
                confidence=round(conf, 6),
                abstained=abstained,
            )
            if not ok:
                failed.append(q_name)

        report = DecisionValidationReport(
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
            with _TRACE_LOCK:
                self.trace_path.parent.mkdir(parents=True, exist_ok=True)
                with self.trace_path.open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "stage": "6A_DECISION_VALIDATOR",
                                "model": self.model,
                                "task_id": coarse_prompt.task_id,
                                "passed": report.passed,
                                "failed_checks": list(report.failed_checks),
                                "checks": {
                                    k: {
                                        "passed": v.passed,
                                        "p_true": v.probability_true,
                                        "abstained": v.abstained,
                                    }
                                    for k, v in report.checks.items()
                                },
                                "input_tokens": in_tokens,
                                "cost_usd": cost_usd,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        return report
