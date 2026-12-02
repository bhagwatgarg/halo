"""Policy backends and multi-turn rollout runner for the shared Code Agent scaffold."""

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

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
    """Local OpenAI-compatible/vLLM policy client requiring zero external API keys."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or "EMPTY"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def generate(self, messages: list[dict[str, str]]) -> str:
        endpoint = (
            self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        )
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Policy endpoint HTTP {exc.code}: {detail}") from exc
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Policy endpoint returned no choices: {data!r}")
        message = choices[0].get("message") or {}
        return str(message.get("content") or "")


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
