"""Thread-safe OpenAI-compatible HTTP client with retries, provider failover, and budget tracking."""

from __future__ import annotations

import json
import math
import random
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
    ResolvedEndpointConfig,
    estimate_cost_usd,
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
        return _TRACE_LOCKS.setdefault(resolved, threading.Lock())


def append_trace_jsonl(path: Path, record: dict[str, Any], *, redact_values: Sequence[str] = ()) -> None:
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
    decoder = json.JSONDecoder()
    for cand in ([fenced.group(1).strip(), text] if fenced else [text]):
        if not cand:
            continue
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
            continue
        except json.JSONDecodeError:
            pass
        if (idx := cand.find("{")) >= 0:
            try:
                parsed, _ = decoder.raw_decode(cand, idx)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


@dataclass(frozen=True)
class ChatResult:
    """Single chat completion response with token telemetry and finish reason."""

    content: str
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    reasoning_content: str = ""
    finish_reason: str = ""
    model: str = ""
    provider: str = ""

    @property
    def uncached_prompt_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _retry_backoff_seconds(attempt: int, exc: Exception | None = None) -> float:
    """Compute exponential backoff with jitter, honoring numeric HTTP Retry-After when present."""
    if isinstance(exc, urllib.error.HTTPError):
        headers = getattr(exc, "headers", None)
        ra_raw: Any = None
        if headers is not None:
            if hasattr(headers, "get"):
                ra_raw = headers.get("Retry-After")
            if ra_raw is None and isinstance(headers, dict):
                for hk, hv in headers.items():
                    if str(hk).lower() == "retry-after":
                        ra_raw = hv
                        break
        if ra_raw is not None:
            try:
                ra_val = float(str(ra_raw).strip())
            except (TypeError, ValueError):
                ra_val = math.nan
            if math.isfinite(ra_val):
                return max(0.5, min(ra_val, 30.0)) + random.uniform(0.0, 0.5)
    return min(1.5 * (2**attempt) + random.uniform(0.0, 1.0), 20.0)


def _apply_thinking_extra(
    req_extra: dict[str, Any],
    *,
    explicit_thinking: bool | None,
    role_thinking: bool | None,
    explicit_local: bool,
) -> dict[str, Any]:
    out = dict(req_extra)
    if explicit_thinking is not None:
        ctk = dict(out.get("chat_template_kwargs") or {}) if isinstance(out.get("chat_template_kwargs"), dict) else {}
        ctk["enable_thinking"] = bool(explicit_thinking)
        out["chat_template_kwargs"] = ctk
        if explicit_thinking is True and isinstance(out.get("reasoning"), dict) and out["reasoning"].get("effort") == "none":
            out.pop("reasoning", None)
    elif role_thinking is not None and not explicit_local:
        if isinstance(out.get("chat_template_kwargs"), dict):
            ctk = dict(out["chat_template_kwargs"])
            ctk["enable_thinking"] = bool(role_thinking)
            out["chat_template_kwargs"] = ctk
        if role_thinking is True and isinstance(out.get("reasoning"), dict) and out["reasoning"].get("effort") == "none":
            out.pop("reasoning", None)
    return out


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
        top_p: float | None = None,
        seed: int | None = None,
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
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        session_affinity: str | None = None,
        thinking_token_budget: int | None = None,
    ) -> None:
        explicit_local = base_url is not None and provider is None
        r = resolve_provider_config(
            role, provider="local_vllm" if explicit_local else provider, model=model, base_url=base_url,
            api_key=api_key, config_path=config_path, secrets_dir=secrets_dir, require_api_key=False if explicit_local else require_api_key,
        )
        self.config_path, self.secrets_dir, self.role = config_path, secrets_dir, role
        self.provider, self.base_url, self.model, self.api_key_env = r.provider, r.base_url.rstrip("/"), r.model, r.api_key_env
        default_k = "EMPTY" if (r.keyless or base_url is not None) else ""
        self.api_key = (api_key.strip() or default_k) if api_key is not None else (r.api_key or default_k)
        self.temperature = r.temperature if temperature is None else float(temperature)
        self.top_p = None if top_p is None else float(top_p)
        self.seed = None if seed is None else int(seed)
        self.max_tokens = r.max_tokens if max_tokens is None else int(max_tokens)
        self.last_finish_reason = ""
        self.timeout_s = r.timeout_s if timeout_s is None else float(timeout_s)
        self.max_retries = r.max_retries if max_retries is None else int(max_retries)
        self.thinking_budget_tokens = r.thinking_budget_tokens
        self._explicit_enable_thinking = enable_thinking
        self.enable_thinking = enable_thinking if enable_thinking is not None else r.enable_thinking
        eff_reasoning = reasoning_effort.strip().lower() or None if isinstance(reasoning_effort, str) else None
        self._reasoning_effort = eff_reasoning
        self._thinking_token_budget = int(thinking_token_budget) if thinking_token_budget else None
        self.reasoning_effort = eff_reasoning
        req_extra = _apply_thinking_extra(
            {} if explicit_local else r.request_extra,
            explicit_thinking=enable_thinking,
            role_thinking=r.enable_thinking,
            explicit_local=explicit_local,
        )
        if self._reasoning_effort:
            req_extra["reasoning_effort"] = self._reasoning_effort
        if self._thinking_token_budget:
            req_extra["thinking_token_budget"] = self._thinking_token_budget
        self.pricing, self.request_extra = r.pricing, req_extra
        self.budget, self.stage_name = budget, stage_name or role
        self._keyless = r.keyless or (base_url is not None and api_key is None)
        self.fallback_provider = None if (explicit_local and fallback_provider is None) else (r.fallback_provider if fallback_provider is None else (fallback_provider.strip() or None))
        self.fallback_model, self._fallback_used = fallback_model, False
        # Pre-resolve fallback config/secret at init time so failover inside AppWorld's sandbox never calls Path.expanduser().
        self._fallback_config: ResolvedEndpointConfig | None = (
            resolve_provider_config(
                self.role,
                provider=self.fallback_provider,
                model=self.fallback_model,
                config_path=self.config_path,
                secrets_dir=self.secrets_dir,
                require_api_key=False,
            )
            if self.fallback_provider and self.fallback_provider != self.provider
            else None
        )
        self.failover_events: list[dict[str, str]] = []
        self.last_usage = {
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "uncached_prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
        }
        self.session_affinity = session_affinity.strip() or None if isinstance(session_affinity, str) else None
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self._state_lock, self._semaphore = threading.Lock(), concurrency_semaphore

    def _activate_fallback(self, *, reason: str) -> bool:
        with self._state_lock:
            if self._fallback_used or not self.fallback_provider or self.fallback_provider == self.provider:
                return False
            fb = self._fallback_config
            if fb is None or (not fb.keyless and not fb.api_key):
                return False
            old_p, old_k = self.provider, self.api_key
            self.provider, self.base_url, self.model, self.api_key_env = fb.provider, fb.base_url.rstrip("/"), fb.model, fb.api_key_env
            self.api_key = fb.api_key or ("EMPTY" if fb.keyless else "")
            fb_req_extra = _apply_thinking_extra(
                fb.request_extra,
                explicit_thinking=self._explicit_enable_thinking,
                role_thinking=fb.enable_thinking,
                explicit_local=False,
            )
            if self._reasoning_effort:
                fb_req_extra["reasoning_effort"] = self._reasoning_effort
            if self._thinking_token_budget:
                fb_req_extra["thinking_token_budget"] = self._thinking_token_budget
            self.pricing, self.request_extra, self._keyless, self._fallback_used = fb.pricing, fb_req_extra, fb.keyless, True
            self.failover_events.append({"from_provider": old_p, "to_provider": self.provider, "to_model": self.model, "reason": redact_secrets(reason[:300], [old_k, self.api_key])})
            return True

    def _snapshot(self) -> tuple[str, str, str, str, str, bool, Any, dict[str, Any]]:
        with self._state_lock:
            return (self.provider, self.base_url, self.model, self.api_key_env, self.api_key, self._keyless, self.pricing, dict(self.request_extra))

    def _post(
        self,
        endpoint: str,
        payload: dict[str, Any],
        api_key: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key or 'EMPTY'}"}
        if extra_headers:
            headers.update({k: v for k, v in extra_headers.items() if v})
        req = urllib.request.Request(endpoint, data=json.dumps(payload).encode(), headers=headers, method="POST")
        if self._semaphore is not None:
            with self._semaphore, urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode())
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode())

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        max_tokens: int | None = None,
        stage: str | None = None,
        raise_on_truncation: bool = False,
        trace_meta: dict[str, Any] | None = None,
        session_affinity: str | None = None,
    ) -> ChatResult:
        """Send chat messages to the configured endpoint and return a ``ChatResult``.

        With a budget, the call holds its worst-case cost (every prompt character a token, the full output limit)
        until it returns, so parallel calls stay under the USD cap.
        """
        kwargs: dict[str, Any] = {
            "json_mode": json_mode, "temperature": temperature, "top_p": top_p, "seed": seed, "max_tokens": max_tokens,
            "stage": stage, "raise_on_truncation": raise_on_truncation, "trace_meta": trace_meta,
            "session_affinity": session_affinity,
        }
        if self.budget is None:
            return self._complete(messages, **kwargs)
        _, _, model, _, _, _, pricing, _ = self._snapshot()
        prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
        out_limit = self.max_tokens if max_tokens is None else int(max_tokens)
        worst = estimate_cost_usd(prompt_chars, out_limit, pricing) if pricing is not None else 0.0
        with self.budget.reserve_call(stage=stage or self.stage_name, model=model, worst_case_usd=worst):
            return self._complete(messages, **kwargs)

    def _complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool,
        temperature: float | None,
        top_p: float | None,
        seed: int | None,
        max_tokens: int | None,
        stage: str | None,
        raise_on_truncation: bool,
        trace_meta: dict[str, Any] | None,
        session_affinity: str | None,
    ) -> ChatResult:
        provider, base_url, model, api_key_env, api_key, keyless, pricing, req_extra = self._snapshot()
        eff_stage = stage or self.stage_name
        if not keyless and not api_key:
            raise SecretNotFoundError(f"Missing credential for {self.role} provider {provider!r} ({api_key_env or 'API key'}).")

        extra = dict(req_extra)
        use_comp = bool(extra.pop("_use_max_completion_tokens", False))
        has_reasoning_effort = bool(self._reasoning_effort or extra.get("reasoning_effort"))
        omit_temperature = use_comp or has_reasoning_effort
        eff_top_p = self.top_p if top_p is None else float(top_p)
        eff_seed = self.seed if seed is None else int(seed)
        payload: dict[str, Any] = {
            "model": model, "messages": list(messages),
            ("max_completion_tokens" if use_comp else "max_tokens"): self.max_tokens if max_tokens is None else int(max_tokens),
            **({} if omit_temperature else {"temperature": self.temperature if temperature is None else float(temperature)}),
            **({} if (omit_temperature or eff_top_p is None) else {"top_p": eff_top_p}),
            **({} if eff_seed is None else {"seed": eff_seed}),
            **({"response_format": {"type": "json_object"}} if json_mode else {}),
        }
        for k, v in extra.items():
            payload.setdefault(k, v)
        if has_reasoning_effort:
            payload.pop("temperature", None)

        eff_affinity = (session_affinity.strip() or None) if isinstance(session_affinity, str) else self.session_affinity
        req_headers = {"x-session-affinity": eff_affinity} if eff_affinity else None
        data: dict[str, Any] | None = None
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 3):
            endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
            try:
                data = (
                    self._post(endpoint, payload, api_key, extra_headers=req_headers)
                    if req_headers
                    else self._post(endpoint, payload, api_key)
                )
                break
            except urllib.error.HTTPError as exc:
                safe_detail = redact_secrets(exc.read().decode("utf-8", errors="replace"), [api_key])
                if exc.code in (400, 422):
                    stripped = False
                    for ek in list(req_extra):
                        if ek in payload:
                            payload.pop(ek, None)
                            stripped = True
                    if "max_tokens" in payload and "max_completion_tokens" in safe_detail.lower():
                        payload["max_completion_tokens"], stripped = payload.pop("max_tokens"), True
                    if "temperature" in payload and "temperature" in safe_detail.lower():
                        payload.pop("temperature", None)
                        stripped = True
                    if "top_p" in payload and "top_p" in safe_detail.lower():
                        payload.pop("top_p", None)
                        stripped = True
                    if "seed" in payload and "seed" in safe_detail.lower():
                        payload.pop("seed", None)
                        stripped = True
                    if "response_format" in payload and not stripped:
                        payload.pop("response_format", None)
                        stripped = True
                    if stripped:
                        last_exc = RuntimeError(f"{eff_stage} HTTP {exc.code}: {safe_detail}")
                        continue
                if (exc.code in (401, 402, 403) or (should_failover_http(exc.code, safe_detail) and attempt >= self.max_retries)) and self._activate_fallback(reason=f"HTTP {exc.code}: {safe_detail}"):
                    provider, base_url, model, api_key_env, api_key, keyless, pricing, req_extra = self._snapshot()
                    payload = {k: v for k, v in payload.items() if k in {"model", "messages", "temperature", "top_p", "seed", "max_tokens", "max_completion_tokens", "response_format"}}
                    payload["model"] = model
                    fb_extra = dict(req_extra)
                    if fb_extra.pop("_use_max_completion_tokens", False) and "max_tokens" in payload:
                        payload["max_completion_tokens"] = payload.pop("max_tokens")
                        payload.pop("temperature", None)
                    for k, v in fb_extra.items():
                        payload.setdefault(k, v)
                    if self._reasoning_effort or fb_extra.get("reasoning_effort"):
                        payload.pop("temperature", None)
                    last_exc = RuntimeError(f"{eff_stage} HTTP {exc.code}: {safe_detail}")
                    continue
                if exc.code in (429, 500, 502, 503, 504, 520, 522, 524, 529) and attempt < self.max_retries:
                    last_exc = RuntimeError(f"{eff_stage} HTTP {exc.code}: {safe_detail}")
                    time.sleep(_retry_backoff_seconds(attempt, exc))
                    continue
                if self.budget is not None:
                    self.budget.record_usage(stage=eff_stage, model=model, pricing=pricing, succeeded=False)
                raise RuntimeError(f"{eff_stage} endpoint HTTP {exc.code}: {safe_detail}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_exc = RuntimeError(f"{eff_stage} request failed: {redact_secrets(str(exc), [api_key])}")
                if attempt < self.max_retries:
                    time.sleep(_retry_backoff_seconds(attempt, exc))
                    continue
                if self.budget is not None:
                    self.budget.record_usage(stage=eff_stage, model=model, pricing=pricing, succeeded=False)
                raise last_exc from exc

        if data is None:
            raise last_exc or RuntimeError(f"{eff_stage} failed without response.")
        u = data.get("usage") or {}
        pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        p_det = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
        cached_t = min(pt, max(0, int(p_det.get("cached_tokens") or u.get("cached_tokens") or 0)))
        uncached_pt = max(0, pt - cached_t)
        c_det = u.get("completion_tokens_details") if isinstance(u.get("completion_tokens_details"), dict) else {}
        rt = int(c_det.get("reasoning_tokens") or u.get("reasoning_tokens") or 0)
        usage_d = {
            "prompt_tokens": pt,
            "cached_tokens": cached_t,
            "uncached_prompt_tokens": uncached_pt,
            "completion_tokens": ct,
            "reasoning_tokens": rt,
            "total_tokens": pt + ct,
        }
        with self._state_lock:
            self.last_usage = usage_d
        if self.budget is not None:
            self.budget.record_usage(
                stage=eff_stage,
                model=model,
                prompt_tokens=pt,
                cached_tokens=cached_t,
                completion_tokens=ct,
                reasoning_tokens=rt,
                pricing=pricing,
                succeeded=True,
            )
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"{eff_stage} returned no choices.")
        ch = choices[0]
        fr, msg = str(ch.get("finish_reason") or ""), ch.get("message") or {}
        with self._state_lock:
            self.last_finish_reason = fr
        reasoning_content = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        raw_content = str(msg.get("content") or "")
        if payload.get("skip_special_tokens") is False and fr != "length":
            for stop_tok in ("</s>", "<|im_end|>"):
                if raw_content.endswith(stop_tok):
                    raw_content = raw_content.removesuffix(stop_tok)
                    break
        content = raw_content if raw_content else reasoning_content
        if self.trace_path is not None:
            trace_rec: dict[str, Any] = {
                "stage": eff_stage, "provider": provider, "model": model, "finish_reason": fr,
                "usage": usage_d, **(trace_meta or {}), "content": content,
            }
            if reasoning_content:
                trace_rec["reasoning_content"] = reasoning_content
            append_trace_jsonl(self.trace_path, trace_rec, redact_values=[api_key])
        if raise_on_truncation and fr == "length":
            raise RuntimeError(f"{eff_stage} response truncated (finish_reason='length') for model {model!r}.")
        return ChatResult(
            content=content,
            prompt_tokens=pt,
            cached_tokens=cached_t,
            completion_tokens=ct,
            reasoning_tokens=rt,
            reasoning_content=reasoning_content,
            finish_reason=fr,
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
        session_affinity: str | None = None,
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
            session_affinity=session_affinity,
        )
        parsed = extract_json_dict(res.content)
        if parsed is None:
            raise ValueError(f"Expected JSON object in {stage or self.stage_name} output; got: {res.content[:240]!r}")
        return parsed, res
