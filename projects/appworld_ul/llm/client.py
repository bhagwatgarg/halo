"""Thread-safe OpenAI-compatible HTTP client with retries, provider failover, and budget tracking."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.providers import (
    CallBudgetTracker,
    resolve_provider_config,
    should_failover_http,
)
from projects.appworld_ul.compiler.secrets import SecretNotFoundError, redact_secrets
from projects.appworld_ul.scaffold.protocol import strip_think_blocks

_TRACE_LOCKS_GUARD = threading.Lock()
_TRACE_LOCKS: dict[Path, threading.Lock] = {}
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def _trace_lock(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _TRACE_LOCKS_GUARD:
        lock = _TRACE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _TRACE_LOCKS[resolved] = lock
        return lock


def append_trace_jsonl(
    path: Path,
    record: dict[str, Any],
    *,
    redact_values: Sequence[str] = (),
) -> None:
    """Thread-safely append one redacted JSON record to ``path``."""
    line = json.dumps(record, ensure_ascii=False)
    if redact_values:
        line = redact_secrets(line, redact_values)
    with _trace_lock(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def extract_json_dict(content: str) -> dict[str, Any] | None:
    """Extract the root JSON object from ``content`` without descending into truncated child objects."""
    text = strip_think_blocks(content)
    if not text:
        return None
    fenced = _FENCED_JSON_RE.search(text)
    candidates = [fenced.group(1).strip(), text] if fenced else [text]
    decoder = json.JSONDecoder()
    for cand in candidates:
        if not cand:
            continue
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
            continue
        except json.JSONDecodeError:
            pass
        first_brace = cand.find("{")
        if first_brace < 0:
            continue
        try:
            parsed, _ = decoder.raw_decode(cand, first_brace)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


@dataclass(frozen=True)
class ChatResult:
    """Single chat completion response with token telemetry and finish reason."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    model: str = ""
    provider: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ChatClient:
    """Thread-safe OpenAI-compatible client resolving provider settings from ``configs/providers.yaml``."""

    def __init__(
        self,
        *,
        role: str = "policy",
        provider: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
        max_retries: int | None = None,
        config_path: Path | str | None = None,
        secrets_dir: Path | str | Iterable[Path | str] | None = None,
        budget: CallBudgetTracker | None = None,
        stage_name: str | None = None,
        require_api_key: bool = False,
        fallback_provider: str | None = None,
        fallback_model: str | None = None,
        trace_path: Path | str | None = None,
        concurrency_semaphore: threading.Semaphore | None = None,
    ) -> None:
        explicit_local_url = base_url is not None and provider is None
        effective_provider = "local_vllm" if explicit_local_url else provider
        resolved = resolve_provider_config(
            role,
            provider=effective_provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            config_path=config_path,
            secrets_dir=secrets_dir,
            require_api_key=False if explicit_local_url else require_api_key,
        )
        self.config_path = config_path
        self.secrets_dir = secrets_dir
        self.role = role
        self.provider = resolved.provider
        self.base_url = resolved.base_url.rstrip("/")
        self.model = resolved.model
        self.api_key_env = resolved.api_key_env
        if api_key is not None:
            self.api_key = api_key.strip() or ("EMPTY" if resolved.keyless or base_url is not None else "")
        elif resolved.api_key:
            self.api_key = resolved.api_key
        elif resolved.keyless or base_url is not None:
            self.api_key = "EMPTY"
        else:
            self.api_key = ""
        self.temperature = resolved.temperature if temperature is None else float(temperature)
        self.max_tokens = resolved.max_tokens if max_tokens is None else int(max_tokens)
        self.timeout_s = resolved.timeout_s if timeout_s is None else float(timeout_s)
        self.max_retries = resolved.max_retries if max_retries is None else int(max_retries)
        self.pricing = resolved.pricing
        self.request_extra = {} if explicit_local_url else dict(resolved.request_extra)
        self.budget = budget
        self.stage_name = stage_name or role
        self._keyless = resolved.keyless or (base_url is not None and api_key is None)
        if explicit_local_url and fallback_provider is None:
            self.fallback_provider: str | None = None
        elif fallback_provider is None:
            self.fallback_provider = resolved.fallback_provider
        else:
            self.fallback_provider = fallback_provider.strip() or None
        self.fallback_model = fallback_model
        self._fallback_used = False
        self.failover_events: list[dict[str, str]] = []
        self.last_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self._state_lock = threading.Lock()
        self._semaphore = concurrency_semaphore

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
            old_provider, old_key = self.provider, self.api_key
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

    def _snapshot(self) -> tuple[str, str, str, str, str, bool, Any, dict[str, Any]]:
        with self._state_lock:
            return (
                self.provider,
                self.base_url,
                self.model,
                self.api_key_env,
                self.api_key,
                self._keyless,
                self.pricing,
                dict(self.request_extra),
            )

    def _post(self, endpoint: str, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key or 'EMPTY'}",
            },
            method="POST",
        )
        if self._semaphore is not None:
            with self._semaphore, urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stage: str | None = None,
        raise_on_truncation: bool = False,
        trace_meta: dict[str, Any] | None = None,
    ) -> ChatResult:
        """Send chat messages to the configured endpoint and return a ``ChatResult``."""
        provider, base_url, model, api_key_env, api_key, keyless, pricing, request_extra = self._snapshot()
        eff_stage = stage or self.stage_name
        if not keyless and not api_key:
            env_hint = api_key_env or "provider API key"
            raise SecretNotFoundError(
                f"Missing credential for {self.role} provider {provider!r} ({env_hint}); "
                "pass --secrets-dir or set environment variable."
            )
        if self.budget is not None:
            self.budget.check_before_call(stage=eff_stage, model=model)

        eff_temp = self.temperature if temperature is None else float(temperature)
        eff_max_toks = self.max_tokens if max_tokens is None else int(max_tokens)
        extra = dict(request_extra)
        use_completion_tokens = bool(extra.pop("_use_max_completion_tokens", False))
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            ("max_completion_tokens" if use_completion_tokens else "max_tokens"): eff_max_toks,
        }
        if not use_completion_tokens:
            payload["temperature"] = eff_temp
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        for k, v in extra.items():
            payload.setdefault(k, v)

        data: dict[str, Any] | None = None
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 3):
            endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
            try:
                data = self._post(endpoint, payload, api_key)
                break
            except urllib.error.HTTPError as exc:
                raw_detail = exc.read().decode("utf-8", errors="replace")
                safe_detail = redact_secrets(raw_detail, [api_key])
                if exc.code in (400, 422):
                    new_payload = dict(payload)
                    stripped = False
                    for ek in list(request_extra.keys()):
                        if ek in new_payload:
                            new_payload.pop(ek, None)
                            stripped = True
                    if "max_tokens" in new_payload and "max_completion_tokens" in safe_detail.lower():
                        new_payload["max_completion_tokens"] = new_payload.pop("max_tokens")
                        stripped = True
                    if "temperature" in new_payload and "temperature" in safe_detail.lower():
                        new_payload.pop("temperature", None)
                        stripped = True
                    if "response_format" in new_payload and not stripped:
                        new_payload.pop("response_format", None)
                        stripped = True
                    if stripped:
                        payload = new_payload
                        last_exc = RuntimeError(f"{eff_stage} endpoint HTTP {exc.code}: {safe_detail}")
                        continue
                should_fb = should_failover_http(exc.code, safe_detail)
                if (
                    exc.code in (401, 402, 403) or (should_fb and attempt >= self.max_retries)
                ) and self._activate_fallback(reason=f"HTTP {exc.code}: {safe_detail}"):
                    provider, base_url, model, api_key_env, api_key, keyless, pricing, request_extra = self._snapshot()
                    keep = {"model", "messages", "temperature", "max_tokens", "max_completion_tokens", "response_format"}
                    for k in [key for key in payload if key not in keep]:
                        payload.pop(k, None)
                    payload["model"] = model
                    fb_extra = dict(request_extra)
                    fb_use_comp = bool(fb_extra.pop("_use_max_completion_tokens", False))
                    if fb_use_comp and "max_tokens" in payload:
                        payload["max_completion_tokens"] = payload.pop("max_tokens")
                        payload.pop("temperature", None)
                    for k, v in fb_extra.items():
                        payload.setdefault(k, v)
                    last_exc = RuntimeError(f"{eff_stage} endpoint HTTP {exc.code}: {safe_detail}")
                    continue
                if exc.code in (429, 500, 502, 503, 504, 529) and attempt < self.max_retries:
                    last_exc = RuntimeError(f"{eff_stage} endpoint HTTP {exc.code}: {safe_detail}")
                    time.sleep(min(2.0 * (attempt + 1), 5.0))
                    continue
                if self.budget is not None:
                    self.budget.record_usage(stage=eff_stage, model=model, pricing=pricing, succeeded=False)
                raise RuntimeError(f"{eff_stage} endpoint HTTP {exc.code}: {safe_detail}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                safe_err = redact_secrets(str(exc), [api_key])
                last_exc = RuntimeError(f"{eff_stage} request failed: {safe_err}")
                if attempt < self.max_retries:
                    time.sleep(min(1.5 * (attempt + 1), 4.0))
                    continue
                if self.budget is not None:
                    self.budget.record_usage(stage=eff_stage, model=model, pricing=pricing, succeeded=False)
                raise last_exc from exc

        if data is None:
            raise last_exc or RuntimeError(f"{eff_stage} endpoint failed without response.")

        usage = data.get("usage") or {}
        p_toks = int(usage.get("prompt_tokens") or 0)
        c_toks = int(usage.get("completion_tokens") or 0)
        usage_dict = {"prompt_tokens": p_toks, "completion_tokens": c_toks, "total_tokens": p_toks + c_toks}
        with self._state_lock:
            self.last_usage = usage_dict
        if self.budget is not None:
            self.budget.record_usage(
                stage=eff_stage,
                model=model,
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
                pricing=pricing,
                succeeded=True,
            )

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"{eff_stage} returned no choices: {redact_secrets(repr(data), [api_key])}")
        choice = choices[0]
        finish_reason = str(choice.get("finish_reason") or "")
        msg = choice.get("message") or {}
        content = str(msg.get("content") or "")
        if not content.strip():
            fallback_reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if fallback_reasoning:
                content = str(fallback_reasoning)

        if self.trace_path is not None:
            append_trace_jsonl(
                self.trace_path,
                {
                    "stage": eff_stage,
                    "provider": provider,
                    "model": model,
                    "finish_reason": finish_reason,
                    "usage": usage_dict,
                    **(trace_meta or {}),
                    "content": content,
                },
                redact_values=[api_key],
            )

        if raise_on_truncation and finish_reason == "length":
            raise RuntimeError(f"{eff_stage} response truncated (finish_reason='length') for model {model!r}.")

        return ChatResult(
            content=content,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            finish_reason=finish_reason,
            model=model,
            provider=provider,
        )

    def complete_json(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stage: str | None = None,
        trace_meta: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], ChatResult]:
        """Request a JSON object response and parse the root dictionary."""
        res = self.complete(
            messages,
            json_mode=True,
            temperature=temperature,
            max_tokens=max_tokens,
            stage=stage,
            raise_on_truncation=True,
            trace_meta=trace_meta,
        )
        parsed = extract_json_dict(res.content)
        if parsed is None:
            raise ValueError(f"Expected JSON object in {stage or self.stage_name} output; got: {res.content[:240]!r}")
        return parsed, res
