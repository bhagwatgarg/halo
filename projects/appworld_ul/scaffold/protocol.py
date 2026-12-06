"""Shared prompt conventions, Python block extraction, and observation formatting."""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from projects.appworld_ul.scaffold.repl import ExecutionResult

DEFAULT_MAX_OBSERVATION_CHARS = 14000
VALID_COMPLETION_STATUSES = frozenset({"success", "fail", "infeasible"})

_FENCED_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)

SYSTEM_PROMPT_TEMPLATE = """You are an interactive Code Agent operating inside a Python REPL with stateful application APIs.

Your workspace exposes an `apis` object with these methods and modules:
1. API discovery:
   - `apis.api_docs.show_app_descriptions()` -> list of available apps and descriptions.
   - `apis.api_docs.search_api_docs(query="<keywords>", page_index=0, page_limit=5)` -> search full API docs across all apps by keywords; prefer this on large apps (and inspect `show_api_doc` to disambiguate similar endpoints) to avoid context bloat.
   - `apis.api_docs.show_api_descriptions(app_name="<app>")` -> list of endpoints in `<app>`.
   - `apis.api_docs.show_api_doc(app_name="<app>", api_name="<fn>")` -> full schema, parameters, HTTP method, and response format.
2. Application calls:
   - `apis.<app>.<fn>(...)` -> authenticate (if needed), read, paginate, or mutate application state. All `apis.<app>.<fn>(...)` calls require keyword arguments (never positional args); inspect `apis.api_docs.show_api_doc(app_name="<app>", api_name="<fn>")` before calling an endpoint to verify exact auth parameter names (e.g., `access_token` vs `accessToken`) and response shapes first.
3. User & task supervision:
   - `apis.supervisor.show_profile()` -> returns user profile details (`first_name`, `last_name`, `email`, `phone_number`, `birthday`, `sex`).
   - `apis.supervisor.show_account_passwords()` -> returns app account credentials (`account_name` and `password`; use `show_profile()` for `email`/`phone_number`).
   - `apis.supervisor.show_addresses()` -> returns saved user addresses.
   - `apis.supervisor.show_payment_cards()` -> returns saved payment cards.
   - `apis.supervisor.show_active_task()` -> returns the active task instruction and completion status.
   - `apis.supervisor.ask_user(question)` -> asks the user a concise question and returns their answer string.
   - `apis.supervisor.complete_task(answer=None, status="success", explanation=None)` -> ends the task.
     * Pass `answer` ONLY when the instruction asks a question or explicitly requests a return value; for action-only tasks leave `answer=None` (do NOT pass a summary string to `answer`).
     * When the task asks a question, pass ONLY the value as `answer`: a number without currency signs or units (e.g. `answer=42.5`), a name, or a list of values. Never a sentence.
     * Use `status="success"` when the task is completed.
     * Use `status="fail"` (or `status="infeasible"`) with a clear `explanation` when the task violates a constraint, lacks a required prerequisite, or cannot be safely completed.

Interaction policy:
- On each turn, write 1-2 concise sentences explaining your next step, followed by exactly ONE Python code block (` ```python ... ``` `) to inspect docs, call APIs, ask the user, or finish the task.
- This REPL is NOT a Jupyter notebook: bare expressions produce NO output and return `"Execution successful."`. ALWAYS wrap inspected objects, API docs/results, credentials, and `apis.supervisor.ask_user(...)` calls in `print(...)` (e.g., `print(apis.supervisor.ask_user("..."))`).
- Whenever calling `apis.supervisor.ask_user(...)`, put it in its own standalone Python block (do not bundle earlier `print(...)` calls in the same turn).
- Call `apis.supervisor.ask_user(question)` when essential user-specific details are missing, when live app data contradicts the user's stated limit/assumption or matches multiple ambiguous items, or when the user / an explicit policy asks you to confirm before acting — and do NOT ask for confirmation on clean, unambiguous routine actions where all user constraints are satisfied.
- Once you have inspected the relevant live records, do NOT repeat identical read queries — if a needed detail is missing, ambiguous, contradictory, or blocked, call `apis.supervisor.ask_user(...)` right away.
- If live records contradict a stated user limit, assumption, status/folder, or target count — or if multiple candidates match or a requested capability is unavailable — do NOT silently skip part of the request or mutate other items first; pause BEFORE making state changes and ask the user via `apis.supervisor.ask_user(...)` citing the exact observed record IDs and values.
- Always obtain user confirmation BEFORE executing any mutating call governed by a confirmation requirement.
- If a task is infeasible or blocked by a constraint/denied confirmation, make zero state-changing mutations and call `apis.supervisor.complete_task(status="fail", explanation="<reason>")`.

Available applications:
{apps_block}

User profile summary:
{profile_block}"""


def build_system_prompt(
    app_descriptions: Sequence[Mapping[str, str]] | Mapping[str, str],
    supervisor_profile: Mapping[str, Any],
) -> str:
    """Build the unified system prompt shared by synthetic training and held-out AppWorld-UL eval."""
    if isinstance(app_descriptions, Mapping):
        items = [{"name": str(k), "description": str(v)} for k, v in app_descriptions.items()]
    else:
        items = [{"name": str(entry["name"]), "description": str(entry["description"])} for entry in app_descriptions]
    apps_block = "\n".join(f"- {entry['name']}: {entry['description']}" for entry in items)
    profile_block = json.dumps(dict(supervisor_profile), ensure_ascii=False, sort_keys=True)
    return SYSTEM_PROMPT_TEMPLATE.format(apps_block=apps_block, profile_block=profile_block)


def strip_think_blocks(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks (including unclosed trailing blocks)."""
    if not text:
        return ""
    return _THINK_BLOCK_RE.sub("", text).strip()


def extract_code_block(text: str) -> str | None:
    """Extract the first fenced Python code block outside ``<think>`` blocks."""
    cleaned = strip_think_blocks(text)
    if not cleaned:
        return None
    for match in _FENCED_CODE_RE.finditer(cleaned):
        code = match.group(1).strip()
        if code:
            return code
    return None


def count_code_blocks(text: str) -> int:
    """Count non-empty fenced Python code blocks outside ``<think>`` blocks."""
    cleaned = strip_think_blocks(text)
    if not cleaned:
        return 0
    return sum(1 for match in _FENCED_CODE_RE.finditer(cleaned) if match.group(1).strip())


def normalize_completion_status(status: str | None) -> str:
    """Normalize and validate completion status across AppWorld and synthetic worlds."""
    normalized = "success" if status is None else str(status).strip().lower()
    if normalized not in VALID_COMPLETION_STATUSES:
        raise ValueError(
            f"Unsupported completion status {status!r}; expected one of {sorted(VALID_COMPLETION_STATUSES)}."
        )
    return normalized


def format_execution_observation(
    result: ExecutionResult,
    max_chars: int = DEFAULT_MAX_OBSERVATION_CHARS,
) -> str:
    """Format a REPL execution result uniformly across synthetic and AppWorld-UL backends."""
    parts: list[str] = []
    stdout = result.stdout.strip()
    if stdout:
        parts.append(stdout)
    if result.error:
        parts.append(f"ExecutionError: {result.error.strip()}")
    if result.completed and result.completion is not None:
        parts.append(
            f"[Task completed: status={result.completion.status}, "
            f"answer={result.completion.answer!r}, explanation={result.completion.explanation!r}]"
        )
    if not parts:
        parts.append("Execution successful.")
    text = "\n".join(parts)
    if max_chars > 0 and len(text) > max_chars:
        dropped = len(text) - max_chars
        text = text[:max_chars] + f"\n...[truncated {dropped} chars]"
    return text
