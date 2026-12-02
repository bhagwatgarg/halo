"""Optional config-driven LLM paraphraser for synthetic prompt diversity (strictly off by default)."""

import json
import random
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from projects.appworld_ul.compiler.providers import resolve_provider_config
from projects.appworld_ul.compiler.secrets import SecretNotFoundError, redact_secrets
from projects.appworld_ul.scaffold.protocol import strip_think_blocks
from projects.appworld_ul.synthetic.apps import APPWORLD_RESERVED_APPS
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec

_FORBIDDEN_CUES = ("(ask me", "policy:", "complete_task(status='fail'", 'complete_task(status="fail"')
_RESERVED_TEXT_TOKENS = APPWORLD_RESERVED_APPS | frozenset({"simple note", "file system"})


def validate_paraphrase_hygiene(
    candidate: str,
    original_prompt: str,
    spec: PerturbedTaskSpec,
) -> bool:
    """Ensure a paraphrased prompt preserves clean-room IP hygiene and does not leak hidden ``K``."""
    cleaned = candidate.strip()
    if len(cleaned) < 20 or len(cleaned) > max(900, len(original_prompt) * 3):
        return False

    lower = cleaned.lower()
    orig_lower = original_prompt.lower()

    for cue in _FORBIDDEN_CUES:
        if cue in lower:
            return False

    for reserved in _RESERVED_TEXT_TOKENS:
        if re.search(rf"\b{re.escape(reserved)}\b", lower) and not re.search(
            rf"\b{re.escape(reserved)}\b", orig_lower
        ):
            return False

    # Guard against leaking any hidden disambiguating answer token into underspecified/compositional prompts.
    allowed = set(re.findall(r"[a-z0-9_.-]+", orig_lower))
    for item in spec.knowledge_set:
        for q1, q2 in re.findall(r'"([^"]{2,})"|\'([^\']{2,})\'', item.answer):
            phrase = (q1 or q2).strip().lower()
            if phrase and phrase not in allowed and phrase in lower:
                return False
        for tok in re.findall(r"[A-Za-z0-9_.-]+", item.answer):
            tok_clean = tok.strip(".,!?;:'\"").lower()
            if tok_clean in allowed or len(tok_clean) < 3 and not any(ch.isdigit() for ch in tok_clean):
                continue
            if re.search(rf"(?<!\w){re.escape(tok_clean)}(?!\w)", lower):
                return False

    return True


class NebiusParaphraser:
    """OpenAI-compatible paraphraser configured via ``configs/providers.yaml`` (strictly opt-in).

    Never invoked automatically; callers must pass ``use_nebius_paraphrase=True`` (or instantiate explicitly)
    with provider credentials configured.
    """

    def __init__(
        self,
        *,
        provider: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        config_path: Path | str | None = None,
        secrets_dir: Path | str | None = None,
    ) -> None:
        resolved = resolve_provider_config(
            "paraphraser",
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            config_path=config_path,
            secrets_dir=secrets_dir,
            require_api_key=False,
        )
        self.provider = resolved.provider
        self.api_key_env = resolved.api_key_env
        self.api_key = api_key.strip() if api_key is not None else resolved.api_key
        self.base_url = resolved.base_url.rstrip("/")
        self.model = resolved.model
        self.temperature = resolved.temperature if temperature is None else float(temperature)
        self.max_tokens = resolved.max_tokens if max_tokens is None else int(max_tokens)
        self.timeout = resolved.timeout_s if timeout is None else float(timeout)
        self._keyless = resolved.keyless

    def paraphrase(
        self,
        prompt: str,
        spec: PerturbedTaskSpec,
        *,
        rng: random.Random | None = None,
    ) -> str:
        """Return a safe paraphrased version of ``prompt``, falling back cleanly on error or leak."""
        del rng
        if not self._keyless and not self.api_key:
            env_hint = self.api_key_env or "provider API key"
            raise SecretNotFoundError(
                f"{env_hint} is not set; paraphrasing with provider {self.provider!r} requires configured credentials."
            )

        endpoint = (
            self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        )
        system_msg = (
            "Rewrite the following interactive tool-use task prompt in natural varied phrasing.\n"
            "Rules:\n"
            "1. Preserve every concrete app name, record ID, tag, and numeric constraint already in the prompt.\n"
            "2. Do NOT add missing details or resolve ambiguities.\n"
            "3. Do NOT mention AppWorld app names (spotify, venmo, amazon, gmail, phone, simple_note, splitwise, todoist, file_system).\n"
            "4. Output ONLY the rewritten instruction text."
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key or 'EMPTY'}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            _ = redact_secrets(str(exc), [self.api_key])
            return prompt

        choices = data.get("choices") or []
        if not choices:
            return prompt
        raw = strip_think_blocks(str((choices[0].get("message") or {}).get("content") or ""))
        if not validate_paraphrase_hygiene(raw, prompt, spec):
            return prompt
        return raw.strip()
