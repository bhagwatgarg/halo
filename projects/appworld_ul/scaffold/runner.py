"""Policy backends and multi-turn rollout runner for the shared Code Agent scaffold."""

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from projects.appworld_ul.compiler.providers import (
    CallBudgetTracker,
    resolve_provider_config,
    should_failover_http,
)
from projects.appworld_ul.compiler.secrets import SecretNotFoundError, redact_secrets
from projects.appworld_ul.scaffold.protocol import (
    DEFAULT_MAX_OBSERVATION_CHARS,
    build_system_prompt,
    extract_code_block,
    format_execution_observation,
)
from projects.appworld_ul.scaffold.repl import (
    CodeWorldBackend,
    CompletionRecord,
    EnvironmentEvalResult,
    EpisodeTrace,
)


class PolicyBackend(Protocol):
    """Minimal chat-completion interface implemented by local vLLM/OpenAI and scripted policies."""

    def generate(self, messages: list[dict[str, str]]) -> str:
        """Return the assistant turn text given OpenAI-style chat messages."""


@dataclass(frozen=True)
class EpisodeTranscript:
    """Complete multi-turn rollout transcript and evaluation outcome."""

    task_id: str
    scenario_id: str
    messages: tuple[dict[str, str], ...]
    turns_used: int
    completed: bool
    truncated: bool
    completion: CompletionRecord | None
    trace: EpisodeTrace
    env_eval: EnvironmentEvalResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "scenario_id": self.scenario_id,
            "messages": list(self.messages),
            "turns_used": self.turns_used,
            "completed": self.completed,
            "truncated": self.truncated,
            "completion": self.completion.to_dict() if self.completion else None,
            "trace": self.trace.to_dict(),
            "env_eval": self.env_eval.to_dict(),
        }


class OpenAICompatiblePolicyBackend:
    """Config-driven OpenAI-compatible/vLLM policy client with budget tracking and provider failover."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        api_key: str | None = None,
        role: str = "policy",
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
        fallback_provider: str | None = None,
        fallback_model: str | None = None,
    ) -> None:
        effective_provider = provider
        explicit_local_url = base_url is not None and provider is None
        if explicit_local_url:
            effective_provider = "local_vllm"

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
        self.timeout = resolved.timeout_s if timeout is None else float(timeout)
        self.max_retries = resolved.max_retries if max_retries is None else int(max_retries)
        self.pricing = resolved.pricing
        self.request_extra = {} if explicit_local_url else dict(resolved.request_extra)
        self.budget = budget
        self.stage_name = stage_name or role
        self._keyless = resolved.keyless or (base_url is not None and api_key is None)
        if explicit_local_url and fallback_provider is None:
            self.fallback_provider: str | None = None
        else:
            self.fallback_provider = (
                resolved.fallback_provider if fallback_provider is None else (fallback_provider.strip() or None)
            )
        self.fallback_model = fallback_model
        self._fallback_used = False
        self.failover_events: list[dict[str, str]] = []
        self.last_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def _activate_fallback(self, *, reason: str) -> bool:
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

    def generate(self, messages: list[dict[str, str]]) -> str:
        if not self._keyless and not self.api_key:
            env_hint = self.api_key_env or "provider API key"
            raise SecretNotFoundError(
                f"Missing credential for policy provider {self.provider!r} ({env_hint}); "
                "pass --secrets-dir or set environment variable."
            )
        if self.budget is not None:
            self.budget.check_before_call(stage=self.stage_name, model=self.model)

        extra = dict(self.request_extra)
        use_completion_tokens = bool(extra.pop("_use_max_completion_tokens", False))
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            ("max_completion_tokens" if use_completion_tokens else "max_tokens"): self.max_tokens,
        }
        if not use_completion_tokens:
            payload["temperature"] = self.temperature
        for k, v in extra.items():
            payload.setdefault(k, v)

        data: dict[str, Any] | None = None
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 3):
            endpoint = (
                self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
            )
            body = json.dumps(payload).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key or 'EMPTY'}",
            }
            request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                raw_detail = exc.read().decode("utf-8", errors="replace")
                safe_detail = redact_secrets(raw_detail, [self.api_key])
                if exc.code in (400, 422):
                    new_payload = dict(payload)
                    stripped_any = False
                    for extra_k in list(self.request_extra.keys()):
                        if extra_k in new_payload:
                            new_payload.pop(extra_k, None)
                            stripped_any = True
                    if "max_tokens" in new_payload and "max_completion_tokens" in safe_detail.lower():
                        new_payload["max_completion_tokens"] = new_payload.pop("max_tokens")
                        stripped_any = True
                    if "temperature" in new_payload and "temperature" in safe_detail.lower():
                        new_payload.pop("temperature", None)
                        stripped_any = True
                    if stripped_any:
                        payload = new_payload
                        last_exc = RuntimeError(f"Policy endpoint HTTP {exc.code}: {safe_detail}")
                        continue
                should_fb = should_failover_http(exc.code, safe_detail)
                if (
                    exc.code in (401, 402, 403) or (should_fb and attempt >= self.max_retries)
                ) and self._activate_fallback(reason=f"HTTP {exc.code}: {safe_detail}"):
                    for k in list(payload.keys()):
                        if k not in {"model", "messages", "temperature", "max_tokens"}:
                            payload.pop(k, None)
                    payload["model"] = self.model
                    for k, v in self.request_extra.items():
                        payload.setdefault(k, v)
                    last_exc = RuntimeError(f"Policy endpoint HTTP {exc.code}: {safe_detail}")
                    continue
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    last_exc = RuntimeError(f"Policy endpoint HTTP {exc.code}: {safe_detail}")
                    time.sleep(min(2.0 * (attempt + 1), 5.0))
                    continue
                if self.budget is not None:
                    self.budget.record_usage(
                        stage=self.stage_name,
                        model=self.model,
                        pricing=self.pricing,
                        succeeded=False,
                    )
                raise RuntimeError(f"Policy endpoint HTTP {exc.code}: {safe_detail}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                safe_err = redact_secrets(str(exc), [self.api_key])
                last_exc = RuntimeError(f"Policy endpoint request failed: {safe_err}")
                if attempt < self.max_retries:
                    time.sleep(min(1.5 * (attempt + 1), 4.0))
                    continue
                if self.budget is not None:
                    self.budget.record_usage(
                        stage=self.stage_name,
                        model=self.model,
                        pricing=self.pricing,
                        succeeded=False,
                    )
                raise last_exc from exc

        if data is None:
            raise last_exc or RuntimeError("Policy endpoint failed without response.")

        usage = data.get("usage") or {}
        p_toks = int(usage.get("prompt_tokens") or 0)
        c_toks = int(usage.get("completion_tokens") or 0)
        self.last_usage = {
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "total_tokens": p_toks + c_toks,
        }
        if self.budget is not None:
            self.budget.record_usage(
                stage=self.stage_name,
                model=self.model,
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
                pricing=self.pricing,
                succeeded=True,
            )

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Policy endpoint returned no choices: {redact_secrets(repr(data), [self.api_key])}")
        message = choices[0].get("message") or {}
        content = str(message.get("content") or "")
        if not content.strip():
            fallback_reasoning = message.get("reasoning_content") or message.get("reasoning")
            if fallback_reasoning:
                content = str(fallback_reasoning)
        return content


class ScriptedPolicyBackend:
    """Deterministic scripted policy backend for offline tests and oracle verification."""

    def __init__(self, turns: Sequence[str] | Callable[[list[dict[str, str]], int], str]) -> None:
        self._turns = turns
        self._turn_index = 0

    def generate(self, messages: list[dict[str, str]]) -> str:
        idx = self._turn_index
        self._turn_index += 1
        if callable(self._turns):
            return self._turns(messages, idx)
        if idx >= len(self._turns):
            return '```python\napis.supervisor.complete_task(status="fail", explanation="Scripted policy exhausted.")\n```'
        return self._turns[idx]


def run_episode(
    world: CodeWorldBackend,
    policy: PolicyBackend,
    *,
    max_turns: int = 20,
    max_observation_chars: int = DEFAULT_MAX_OBSERVATION_CHARS,
) -> EpisodeTranscript:
    """Run a complete multi-turn Code Agent episode on any ``CodeWorldBackend``."""
    if max_turns < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns}")
    system_prompt = build_system_prompt(world.app_descriptions, world.supervisor_profile)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": world.instruction},
    ]
    completed = False
    truncated = False
    turns_used = 0

    for turn_idx in range(1, max_turns + 1):
        turns_used = turn_idx
        world.trace.current_turn = turn_idx
        assistant_text = policy.generate(list(messages))
        messages.append({"role": "assistant", "content": assistant_text})

        code = extract_code_block(assistant_text)
        if code is None:
            observation = (
                "No valid ```python ... ``` code block found in your response. "
                "Respond with a Python code block using `apis` or call `apis.supervisor.complete_task(...)`."
            )
            messages.append({"role": "user", "content": f"Observation:\n{observation}"})
            continue

        result = world.execute(code)
        observation = format_execution_observation(result, max_chars=max_observation_chars)
        messages.append({"role": "user", "content": f"Observation:\n{observation}"})
        if result.completed:
            completed = True
            break
    else:
        truncated = not completed

    env_eval = world.evaluate_environment()
    return EpisodeTranscript(
        task_id=world.task_id,
        scenario_id=world.scenario_id,
        messages=tuple(messages),
        turns_used=turns_used,
        completed=completed,
        truncated=truncated,
        completion=world.trace.completion,
        trace=world.trace,
        env_eval=env_eval,
    )
