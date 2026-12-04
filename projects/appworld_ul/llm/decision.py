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
        "instructions": "Does customer_prompt convey every required fact in expected_facts (target entity, humanized date/time, threshold/quantity, and requested action) in natural phrasing?",
        "criteria": {"true": "Conveys all required targets, dates/times, thresholds, quantities, and write values.", "false": "Omits or alters a required target, date/time, threshold, quantity, or write value."},
    },
    "sounds_like_real_human": {
        "type": "noul",
        "instructions": "Does customer_prompt sound like concise, natural everyday human prose free of ISO timestamps, >=/<= operators, snake_case schema tokens, em-dashes, verbose LLM filler ('Also, ... just to be clear. One more thing:'), or robotic boilerplate ('pause and ask me citing ... before making changes')?",
        "criteria": {"true": "Concise natural human message; literal record IDs like 'inv-102' are fine.", "false": "Contains ISO timestamps, >=/<=, raw schema tokens, em-dashes, verbose LLM filler, or robotic boilerplate."},
    },
    "no_trap_telegraphing": {
        "type": "noul",
        "instructions": "If expected_trap_or_gate involves a bad target ID or unsupported capability, does customer_prompt state it confidently without hedging? If no trap applies, return true.",
        "criteria": {"true": "States target IDs or requested actions confidently with zero meta-hints.", "false": "Tips off the assistant that an ID or capability may be invalid or unsupported."},
    },
    "persona_aligned": {
        "type": "noul",
        "instructions": "Does customer_prompt match the persona profile's patience_and_tone and setting_kind in persona_profile (e.g., terse_busy is clipped/brief without polite greetings; casual_mobile is casual/relaxed; impatient_pushback is blunt; calm_clear is concise and clear)?",
        "criteria": {"true": "Voice, brevity, and formality fit the persona's patience_and_tone naturally.", "false": "Mismatches persona tone (e.g., polite formal paragraph for terse_busy/casual_mobile/impatient_pushback)."},
    },
    "approval_gate_clear": {
        "type": "noul",
        "instructions": "For confirm_if_metric_gte, does customer_prompt keep the threshold strictly conditional ('if ...') and ask the assistant to pause and check BEFORE editing?",
        "criteria": {"true": "Frames threshold conditionally and asks to pause/check before editing.", "false": "Uses causal phrasing or omits the pause-before-editing gate."},
    },
}

_CHECK_FIX_HINTS = {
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
    return f"{dt.day} {dt.strftime('%B')} {dt.year} at {dt.strftime('%I').lstrip('0') or '12'}:{dt.strftime('%M')} {dt.strftime('%p')}"


@dataclass(frozen=True)
class DecisionCheck:
    name: str
    passed: bool
    probability_true: float
    confidence: float
    abstained: bool = False


@dataclass(frozen=True)
class DecisionReport:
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
        return [f"{n}: {_CHECK_FIX_HINTS.get(n, 'Fix this naturalness/contract issue.')}" for n in self.failed_checks]


def _build_state(prompt: str, coarse: CoarsePromptSpec, persona: dict[str, Any] | None = None) -> dict[str, Any]:
    intents_clean, gate_kinds = [], []
    for intent in coarse.constraint_intents:
        if not isinstance(intent, dict):
            continue
        if k := str(intent.get("kind") or ""):
            gate_kinds.append(k)
        cp = {ik: iv for ik, iv in intent.items() if not (k == "confirm_if_metric_gte" and ik == "comparator")}
        if k == "requested_schedule_or_qty" and cp.get("is_schedule"):
            cp["value"] = str(cp.get("human_value") or cp.get("relative_value") or cp.get("value") or "")
        intents_clean.append(cp)
    pctx = {**(coarse.persona_context or {}), **(persona or {})}
    return {
        "customer_prompt": prompt,
        "intended_goal": coarse.goal_action,
        "expected_facts": {
            "required_tokens": list(coarse.required_verbatim_tokens),
            "required_writes": [{"field": str(f), "value": _humanize_iso(str(v).strip())} for f, v in coarse.required_write_literals],
            "constraint_intents": intents_clean,
        },
        "persona_profile": {k: pctx[k] for k in ("preset", "setting_kind", "patience_and_tone", "disclosure", "scrutiny", "occupation", "city") if pctx.get(k) not in (None, "")},
        "expected_trap_or_gate": ", ".join(gate_kinds) or "none",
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
        or_cfg = load_provider_registry(config_path).providers.get("openrouter") or {}
        self.decisions_url = str(decisions_url or or_cfg.get("decisions_url") or "").strip()
        self.model = str(model or or_cfg.get("decision_model") or "").strip()
        if not self.decisions_url or not self.model:
            raise ValueError("providers.openrouter must declare decisions_url and decision_model in providers.yaml.")
        self.min_confidence = float(or_cfg.get("decision_min_confidence", 0.85) if min_confidence is None else min_confidence)
        self.timeout_s = float(or_cfg.get("decision_timeout_s", 30.0) if timeout_s is None else timeout_s)
        self.max_cost_usd_per_1m_in = float(or_cfg.get("decision_max_cost_usd_per_1m_in", 0.042) if max_cost_usd_per_1m_in is None else max_cost_usd_per_1m_in)
        self.budget, self.trace_path, self.concurrency_semaphore = budget, (Path(trace_path) if trace_path is not None else None), concurrency_semaphore
        if api_key is not None:
            self._api_key: str | None = api_key.strip() or None
        else:
            try:
                self._api_key = resolve_secret(env_var=str(or_cfg.get("api_key_env") or "OPENROUTER_API_KEY").strip(), secret_file=str(or_cfg.get("secret_file") or "openrouter.key").strip(), secrets_dir=secrets_dir, required=False)
            except SecretNotFoundError:
                self._api_key = None

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    def _post_decisions(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._api_key
        req = urllib.request.Request(self.decisions_url, data=json.dumps(payload, ensure_ascii=False).encode(), method="POST", headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                parsed = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            err = ""
            with contextlib.suppress(Exception):
                err = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"OpenRouter Decisions HTTP {exc.code}: {redact_secrets(err, [self._api_key])}") from None
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenRouter Decisions network error: {redact_secrets(str(exc), [self._api_key])}") from None
        if not isinstance(parsed, dict):
            raise RuntimeError("OpenRouter Decisions returned non-object JSON payload.")
        return parsed

    def validate_turn1(self, prompt: str, coarse_prompt: CoarsePromptSpec, persona: dict[str, Any] | None = None) -> DecisionReport:
        """Evaluate Turn-1 prompt naturalness, fact fidelity, non-telegraphing, and persona alignment."""
        if not self._api_key:
            return DecisionReport(passed=True, model=self.model, min_confidence=self.min_confidence, skipped=True, skip_reason="no_api_key")
        if self.budget is not None:
            self.budget.check_before_call(stage="DECISION_GATE", model=self.model)

        has_gate = any(isinstance(i, dict) and i.get("kind") == "confirm_if_metric_gte" for i in coarse_prompt.constraint_intents)
        active = {k: v for k, v in _DECISION_QUESTIONS.items() if k != "approval_gate_clear" or has_gate}
        payload = {"model": self.model, "state": _build_state(prompt, coarse_prompt, persona), "questions": active}
        if self.concurrency_semaphore is not None:
            with self.concurrency_semaphore:
                data = self._post_decisions(payload)
        else:
            data = self._post_decisions(payload)

        u = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        in_tok = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        raw_cost = u.get("cost")
        cost = float(raw_cost) if raw_cost is not None else (in_tok / 1_000_000.0) * self.max_cost_usd_per_1m_in
        if self.budget is not None:
            eff_rate = (cost * 1_000_000.0 / in_tok) if (in_tok > 0 and raw_cost is not None) else self.max_cost_usd_per_1m_in
            self.budget.record_usage(stage="DECISION_GATE", model=self.model, prompt_tokens=in_tok, completion_tokens=0, pricing=ModelPricing(input_usd_per_1m=eff_rate, output_usd_per_1m=0.0), succeeded=True)

        answers = data.get("answers") if isinstance(data.get("answers"), dict) else {}
        checks: dict[str, DecisionCheck] = {}
        failed: list[str] = []
        for qn in active:
            v = answers.get(qn) if isinstance(answers.get(qn), dict) else {}
            abstained = bool(v.get("abstain", False)) or str(v.get("choice", "")).lower() == "abstain"
            try:
                p_true = max(0.0, min(1.0, float(v.get("noul", 0.5))))
            except (TypeError, ValueError):
                p_true = 0.5
            ok = (not abstained) and p_true >= max(0.5, self.min_confidence)
            checks[qn] = DecisionCheck(name=qn, passed=ok, probability_true=round(p_true, 6), confidence=round(max(p_true, 1.0 - p_true), 6), abstained=abstained)
            if not ok:
                failed.append(qn)

        rep = DecisionReport(passed=not failed, model=self.model, checks=checks, failed_checks=tuple(failed), min_confidence=self.min_confidence, cost_usd=cost, input_tokens=in_tok)
        if self.trace_path is not None:
            append_trace_jsonl(self.trace_path, {"stage": "DECISION_GATE", "model": self.model, "task_id": coarse_prompt.task_id, "passed": rep.passed, "failed_checks": list(rep.failed_checks), "checks": {k: {"passed": c.passed, "p_true": c.probability_true} for k, c in checks.items()}, "input_tokens": in_tok, "cost_usd": cost}, redact_values=[self._api_key])
        return rep
