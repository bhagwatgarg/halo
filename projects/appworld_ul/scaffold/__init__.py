"""Shared Python REPL Code Agent scaffold used identically for synthetic training and AppWorld-UL evaluation."""

from projects.appworld_ul.scaffold.protocol import (
    DEFAULT_MAX_OBSERVATION_CHARS,
    SYSTEM_PROMPT_TEMPLATE,
    VALID_COMPLETION_STATUSES,
    build_system_prompt,
    extract_code_block,
    format_execution_observation,
    normalize_completion_status,
)
from projects.appworld_ul.scaffold.repl import (
    ApiCallRecord,
    AskUserEvent,
    CodeWorldBackend,
    CompletionRecord,
    EnvironmentEvalResult,
    EpisodeTrace,
    ExecutionResult,
)
from projects.appworld_ul.scaffold.runner import (
    EpisodeTranscript,
    OpenAICompatiblePolicyBackend,
    PolicyBackend,
    ScriptedPolicyBackend,
    run_episode,
)

__all__ = [
    "ApiCallRecord",
    "AskUserEvent",
    "CodeWorldBackend",
    "CompletionRecord",
    "DEFAULT_MAX_OBSERVATION_CHARS",
    "EnvironmentEvalResult",
    "EpisodeTrace",
    "EpisodeTranscript",
    "ExecutionResult",
    "OpenAICompatiblePolicyBackend",
    "PolicyBackend",
    "SYSTEM_PROMPT_TEMPLATE",
    "ScriptedPolicyBackend",
    "VALID_COMPLETION_STATUSES",
    "build_system_prompt",
    "extract_code_block",
    "format_execution_observation",
    "normalize_completion_status",
    "run_episode",
]
