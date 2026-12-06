"""The held-out chat-loss eval scores assistant tokens only."""

from __future__ import annotations

import math

import pytest

from projects.appworld_ul.scripts import chat_loss_eval


class _RoleTokenizer:
    """Renders each message as 'r' + its content, one token per character, prefix-stable like a chat template."""

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = True) -> list[int]:
        return [ord(c) for m in messages for c in m["role"][0] + m["content"]]


def test_the_mask_covers_exactly_the_assistant_turns() -> None:
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
        {"role": "user", "content": "x"},
    ]
    ids, mask = chat_loss_eval.assistant_mask(_RoleTokenizer(), msgs)
    assert "".join(chr(i) for i, m in zip(ids, mask, strict=True) if m) == "ayo"


def test_loss_averages_over_masked_tokens_only(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [([1, 2, 3, 4], [False, False, True, True])]
    monkeypatch.setattr(chat_loss_eval, "_prompt_logprobs", lambda url, model, ids: [None, -9.0, -1.0, -3.0])
    scored = chat_loss_eval.score_model("http://x/v1", "m", rows, workers=1)
    assert scored == {"assistant_tokens": 2, "mean_nll": 2.0, "perplexity": round(math.exp(2.0), 3)}
