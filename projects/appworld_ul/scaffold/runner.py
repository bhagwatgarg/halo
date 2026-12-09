"""Policy backends and multi-turn rollout runner for the shared Code Agent scaffold."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from projects.appworld_ul.compiler.providers import CallBudgetTracker
from projects.appworld_ul.llm.client import ChatClient
from projects.appworld_ul.scaffold.protocol import (
    DEFAULT_MAX_OBSERVATION_CHARS,
    build_system_prompt,
    count_code_blocks,
    extract_code_block,
    format_execution_observation,
    has_think_tags,
    strip_think_blocks,
)
from projects.appworld_ul.scaffold.repl import (
    CodeWorldBackend,
    CompletionRecord,
    EnvironmentEvalResult,
    EpisodeTrace,
)

# Mistral's chat template rejects an assistant turn with empty content and no tool_calls.
_EMPTY_STRIPPED_ASSISTANT_PLACEHOLDER = "[no visible output]"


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
    turn_rewinds_used: int = 0
    truncated_loop_abort: bool = False
    episode_timeout: bool = False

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
            "turn_rewinds_used": self.turn_rewinds_used,
            "truncated_loop_abort": self.truncated_loop_abort,
            "episode_timeout": self.episode_timeout,
        }


class OpenAICompatiblePolicyBackend:
    """Config-driven OpenAI-compatible/vLLM policy client delegating HTTP/failover to ``ChatClient``."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        api_key: str | None = None,
        role: str = "policy",
        provider: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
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
        trace_path: Path | str | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        session_affinity: str | None = None,
        keep_think_history: bool = False,
        thinking_token_budget: int | None = None,
    ) -> None:
        self.keep_think_history = bool(keep_think_history)
        eff_max_tokens = max(int(max_tokens or 0), 4096) if enable_thinking is True else max_tokens
        self._client = ChatClient(
            role=role,
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            max_tokens=eff_max_tokens,
            timeout_s=timeout,
            max_retries=max_retries,
            config_path=config_path,
            secrets_dir=secrets_dir,
            budget=budget,
            stage_name=stage_name or role,
            require_api_key=require_api_key,
            fallback_provider=fallback_provider,
            fallback_model=fallback_model,
            trace_path=trace_path,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            session_affinity=session_affinity,
            thinking_token_budget=thinking_token_budget,
        )
        self._affinity_local = threading.local()
        self._temp_local = threading.local()
        self._finish_reason_local = threading.local()

    @property
    def last_finish_reason(self) -> str:
        return str(getattr(self._finish_reason_local, "value", "") or "")

    @contextlib.contextmanager
    def session_affinity_scope(self, affinity: str | None) -> Iterator[None]:
        """Thread-safely scope ``x-session-affinity`` for the duration of one episode/attempt."""
        prev = getattr(self._affinity_local, "value", None)
        self._affinity_local.value = affinity.strip() or None if isinstance(affinity, str) else None
        try:
            yield
        finally:
            self._affinity_local.value = prev

    @contextlib.contextmanager
    def temperature_scope(self, temperature: float | None) -> Iterator[None]:
        """Thread-safely scope sampling ``temperature`` for one blind Pass@k attempt."""
        prev = getattr(self._temp_local, "value", None)
        self._temp_local.value = float(temperature) if temperature is not None else None
        try:
            yield
        finally:
            self._temp_local.value = prev

    def __getattr__(self, name: str) -> Any:
        if name in {"provider", "base_url", "model", "api_key", "temperature", "top_p", "seed", "max_tokens", "request_extra", "failover_events", "last_usage", "enable_thinking", "reasoning_effort", "session_affinity"}:
            return getattr(self._client, name)
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

    def generate(self, messages: list[dict[str, str]]) -> str:
        """Generate one assistant turn given OpenAI chat messages."""
        if self.keep_think_history:
            outgoing = [dict(m) for m in messages]
        else:
            outgoing = []
            for m in messages:
                content = str(m.get("content", ""))
                if m.get("role") == "assistant" and has_think_tags(content):
                    stripped = strip_think_blocks(content)
                    outgoing.append({"role": m["role"], "content": stripped or _EMPTY_STRIPPED_ASSISTANT_PLACEHOLDER})
                else:
                    outgoing.append(dict(m))
        eff_affinity = getattr(self._affinity_local, "value", None)
        eff_temp = getattr(self._temp_local, "value", None)
        res = self._client.complete(outgoing, json_mode=False, temperature=eff_temp, session_affinity=eff_affinity)
        self._finish_reason_local.value = str(getattr(res, "finish_reason", "") or "")
        if self._client.enable_thinking is not False and res.reasoning_content and not has_think_tags(res.content):
            if res.content and res.content.strip() and res.content != res.reasoning_content:
                return f"<think>\n{res.reasoning_content}\n</think>\n{res.content}"
            if self._finish_reason_local.value == "length":
                return f"<think>\n{res.reasoning_content}"
            return f"<think>\n{res.reasoning_content}\n</think>"
        return res.content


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
    max_turns: int = 28,
    max_observation_chars: int = DEFAULT_MAX_OBSERVATION_CHARS,
    system_prompt_suffix: str = "",
    strip_system_prompt_suffix: bool = False,
    max_turn_rewinds: int = 0,
    turn_check_fn: Callable[[Sequence[dict[str, str]], str, str], str | None] | None = None,
    session_affinity: str | None = None,
    temperature: float | None = None,
    max_consecutive_truncated_no_code: int = 3,
    episode_timeout_s: float = 600.0,
) -> EpisodeTranscript:
    """Run a complete multi-turn Code Agent episode on any ``CodeWorldBackend``."""
    if max_turns < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns}")
    clean_system_prompt = build_system_prompt(world.app_descriptions, world.supervisor_profile)
    live_system_prompt = (
        f"{clean_system_prompt}\n\n{system_prompt_suffix.strip()}"
        if system_prompt_suffix and system_prompt_suffix.strip()
        else clean_system_prompt
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": live_system_prompt},
        {"role": "user", "content": world.instruction},
    ]
    completed = False
    truncated = False
    truncated_loop_abort = False
    episode_timeout = False
    turns_used = 0
    turn_rewinds_used = 0
    consec_trunc_no_code = 0
    t_start = time.monotonic()

    scope_cm = (
        policy.session_affinity_scope(session_affinity)
        if session_affinity and hasattr(policy, "session_affinity_scope")
        else contextlib.nullcontext()
    )
    temp_cm = (
        policy.temperature_scope(temperature)
        if temperature is not None and hasattr(policy, "temperature_scope")
        else contextlib.nullcontext()
    )
    with scope_cm, temp_cm:
        for turn_idx in range(1, max_turns + 1):
            if episode_timeout_s > 0 and turn_idx > 1 and (time.monotonic() - t_start) >= episode_timeout_s:
                episode_timeout = True
                truncated = True
                break
            turns_used = turn_idx
            world.trace.current_turn = turn_idx
            assistant_text = policy.generate(list(messages))

            if max_turn_rewinds > 0 and turn_rewinds_used < max_turn_rewinds:
                reminder: str | None = None
                if count_code_blocks(assistant_text) != 1:
                    reminder = (
                        "Respond with 1-2 concise sentences followed by a single ```python ... ``` "
                        "code block (never zero and never multiple blocks)."
                    )
                elif turn_check_fn is not None:
                    proposed_code = extract_code_block(assistant_text) or ""
                    custom_rem = turn_check_fn(messages, assistant_text, proposed_code)
                    if custom_rem and custom_rem.strip():
                        reminder = custom_rem.strip()
                if reminder is not None:
                    turn_rewinds_used += 1
                    tmp_messages = [dict(m) for m in messages]
                    tmp_messages.append({"role": "user", "content": f"Reminder: {reminder}"})
                    assistant_text = policy.generate(tmp_messages)

            messages.append({"role": "assistant", "content": assistant_text})

            code = extract_code_block(assistant_text)
            if code is None:
                last_fr = str(getattr(policy, "last_finish_reason", "") or "")
                if last_fr == "length":
                    consec_trunc_no_code += 1
                else:
                    consec_trunc_no_code = 0
                if max_consecutive_truncated_no_code > 0 and consec_trunc_no_code >= max_consecutive_truncated_no_code:
                    truncated_loop_abort = True
                    truncated = True
                    break
                observation = (
                    "No valid ```python ... ``` code block found in your response. "
                    "Respond with 1-2 sentences and a single ```python ... ``` block using `apis`, "
                    "or call `apis.supervisor.complete_task(...)`."
                )
                messages.append({"role": "user", "content": f"Observation:\n{observation}"})
                continue

            consec_trunc_no_code = 0
            result = world.execute(code)
            observation = format_execution_observation(result, max_chars=max_observation_chars)
            messages.append({"role": "user", "content": f"Observation:\n{observation}"})
            if result.completed:
                completed = True
                break
        else:
            truncated = not completed

    if strip_system_prompt_suffix and system_prompt_suffix:
        messages[0] = {"role": "system", "content": clean_system_prompt}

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
        turn_rewinds_used=turn_rewinds_used,
        truncated_loop_abort=truncated_loop_abort,
        episode_timeout=episode_timeout,
    )
