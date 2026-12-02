"""Optional Nebius Token Factory LLM paraphraser for synthetic prompt diversity (strictly off by default)."""

import json
import os
import random
import re
import urllib.error
import urllib.request
from typing import Any

from projects.appworld_ul.scaffold.protocol import strip_think_blocks
from projects.appworld_ul.synthetic.apps import APPWORLD_RESERVED_APPS
from projects.appworld_ul.user_sim.knowledge import PerturbedTaskSpec

NEBIUS_DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
NEBIUS_DEFAULT_MODEL = "Qwen/Qwen2.5-72B-Instruct"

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
    """OpenAI-compatible client targeting Nebius Token Factory for optional prompt paraphrasing.

    Never invoked automatically; callers must pass ``use_nebius_paraphrase=True`` (or instantiate explicitly)
    with ``NEBIUS_API_KEY`` configured.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = NEBIUS_DEFAULT_BASE_URL,
        model: str = NEBIUS_DEFAULT_MODEL,
        temperature: float = 0.4,
        max_tokens: int = 384,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.environ.get("NEBIUS_API_KEY", "")).strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def paraphrase(
        self,
        prompt: str,
        spec: PerturbedTaskSpec,
        *,
        rng: random.Random | None = None,
    ) -> str:
        """Return a safe paraphrased version of ``prompt``, falling back cleanly on error or leak."""
        del rng
        if not self.api_key:
            raise RuntimeError("NEBIUS_API_KEY is not set; Nebius Token Factory paraphrasing requires NEBIUS_API_KEY.")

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
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
            return prompt

        choices = data.get("choices") or []
        if not choices:
            return prompt
        raw = strip_think_blocks(str((choices[0].get("message") or {}).get("content") or ""))
        if not validate_paraphrase_hygiene(raw, prompt, spec):
            return prompt
        return raw.strip()
