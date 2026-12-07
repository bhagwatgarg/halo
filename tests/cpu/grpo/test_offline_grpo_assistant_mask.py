#!/usr/bin/env python
"""Offline GRPO's assistant-only loss: under ``assistant_message_template`` a multi-turn completion trains its
assistant turns alone, its tool outputs and user turns staying in context, and every normalizer counts trained
tokens; unset, every completion token trains as before."""

import pytest
import torch

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.collators.offline_grpo import (
    TOOL_MASK_COLUMN,
    OfflineGRPODataCollatorWithPadding,
    completion_loss_mask,
)
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.turn_markers import resolve_eos_token_ids
from halo.trainers.grpo.objective.offline_loss import offline_loss
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from halo.trainers.grpo.offline.offline_rules import reject_assistant_mask_parallelism
from tests.common.models import MINISTRAL_3_3B
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

MINISTRAL_TEMPLATE = REPO_ROOT / "tests" / "common" / "hub_templates" / "ministral-3.jinja"
MARKER = "[/INST]"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
PROMPT = [
    {"role": "system", "content": "You are an agent that writes code."},
    {"role": "user", "content": "Archive my old grocery note, then tell me the weather."},
]
FIRST = "Listing the notes.\n```python\nprint(apis.notes.list_notes())\n```"
OBSERVATION = "Observation:\n[{'id': 7, 'title': 'old grocery note'}]"
CALL = {"id": "call0", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'}}
TOOL_RESULT = '{"celsius": 4}'
FINAL = "Archived note 7. It is 4 degrees in Oslo."
COMPLETION = [
    {"role": "assistant", "content": FIRST},
    {"role": "user", "content": OBSERVATION},
    {"role": "assistant", "content": "", "tool_calls": [CALL]},
    {"role": "tool", "tool_call_id": "call0", "content": TOOL_RESULT},
    {"role": "assistant", "content": FINAL},
]


@pytest.fixture(scope="module")
def tokenizer():
    tok = load_cached_tokenizer(MINISTRAL_3_3B)
    tok.chat_template = MINISTRAL_TEMPLATE.read_text()
    return tok


def _rows(tokenizer, template: str | None) -> dict[str, list]:
    def render(messages):
        return tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=False)

    prompt, completions = render_prompt_completions(render, PROMPT, [("completions", COMPLETION)] * 2)
    batch = {"prompt": [prompt], "completions": [completions], "rewards": [[1.0, 0.0]]}
    return tokenize_offline_grpo_rows(
        batch,
        [0],
        processing_class=tokenizer,
        max_prompt_length=None,
        max_completion_length=None,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=resolve_eos_token_ids(tokenizer),
        assistant_message_template=template,
    )


def test_the_mask_covers_exactly_the_assistant_turns_of_a_tool_conversation(tokenizer):
    rows = _rows(tokenizer, MARKER)
    completion, mask = rows["completion_input_ids"][0], rows[TOOL_MASK_COLUMN][0]
    assert len(mask) == len(completion)
    trained = tokenizer.decode([t for t, keep in zip(completion, mask, strict=True) if keep])
    context = tokenizer.decode([t for t, keep in zip(completion, mask, strict=True) if not keep])
    eos = tokenizer.eos_token
    # Each assistant turn and its terminator, the call as the template writes it; nothing else.
    assert trained == f"{FIRST}{eos}[TOOL_CALLS]get_weather[ARGS]{CALL['function']['arguments']}{eos}{FINAL}{eos}"
    assert OBSERVATION in context and TOOL_RESULT in context
    assert 0 < sum(mask) < len(mask)


def test_unset_the_rows_are_the_stock_rows(tokenizer):
    stock, masked = _rows(tokenizer, None), _rows(tokenizer, MARKER)
    assert TOOL_MASK_COLUMN not in stock
    assert {k: v for k, v in masked.items() if k != TOOL_MASK_COLUMN} == stock
    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id or 0)
    batch = collator([{k: v[i] for k, v in stock.items()} for i in range(2)])
    assert TOOL_MASK_COLUMN not in batch
    assert torch.equal(completion_loss_mask(batch), batch["completion_attention_mask"])


def test_the_loss_and_its_normalizer_ignore_masked_tokens():
    batch = {
        "prompt_input_ids": [[1, 2], [1, 2]],
        "completion_input_ids": [[5, 6, 7, 8], [5, 6]],
        TOOL_MASK_COLUMN: [[1, 0, 0, 1], [1, 1]],
        "group_id": [0, 0],
        "group_size": [2, 2],
        "advantage": [1.0, -1.0],
    }
    collated = OfflineGRPODataCollatorWithPadding(pad_token_id=0)(
        [{k: v[i] for k, v in batch.items()} for i in range(2)]
    )
    mask = completion_loss_mask(collated)
    assert mask.tolist() == [[1, 0, 0, 1], [1, 1, 0, 0]]
    per_token = torch.tensor([[1.0, 50.0, 70.0, 3.0], [2.0, 4.0, 90.0, 90.0]])
    for loss_type, expected in (("dapo", (1 + 3 + 2 + 4) / 4), ("grpo", (2.0 + 3.0) / 2)):
        loss = offline_loss(per_token, mask, collated["group_size"], loss_type=loss_type, max_completion_length=4)
        assert loss.item() == pytest.approx(expected)
    tampered = per_token.clone()
    tampered[mask == 0] = -1e4
    loss = offline_loss(tampered, mask, collated["group_size"], loss_type="dapo", max_completion_length=4)
    assert loss.item() == pytest.approx((1 + 3 + 2 + 4) / 4)


def test_a_blank_template_and_cp_or_pp_are_refused():
    with pytest.raises(ValueError, match="blank"):
        OfflineGRPOConfig(output_dir="/tmp/unused", assistant_message_template="  ")

    class _Parallelism:
        def __init__(self, cp: bool, pp: bool):
            self.is_cp_mode, self.is_pp_mode = cp, pp

    class _Args:
        assistant_message_template = MARKER

    for cp, pp, mode in ((True, False, "context"), (False, True, "pipeline")):
        with pytest.raises(ValueError, match=f"under {mode} parallelism"):
            reject_assistant_mask_parallelism(_Args(), _Parallelism(cp, pp))
    reject_assistant_mask_parallelism(_Args(), _Parallelism(False, False))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
