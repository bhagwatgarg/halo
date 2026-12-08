#!/usr/bin/env python
"""The SDPG self-distillation collators. OPD pairs the k-th supervised token of student and teacher branches, so a
row breaking that raises at prep, world-uniform. The text path encodes each row once at prep, and confidence
weights divide by one dataset normalizer. Tests skip when a real tokenizer is not cached."""

import logging
import types
from functools import partial

import numpy as np
import pytest
import torch
from datasets import Dataset, DatasetDict
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

import halo.data.collators.self_distill as self_distill_collator
from halo.data.chat_render import render_conversation, tokenize_rendered
from halo.data.collators.self_distill import (
    SelfDistillTextCollator,
    SelfDistillVLMDataCollator,
    confidence_normalizer,
    inject_privileged_hint,
    privileged_hint,
    teacher_history,
)
from halo.data.completion_spans import (
    PADDED_SPAN_POLICY,
    build_training_labels,
    reject_untrainable_text_completions,
)
from halo.data.pipeline.vlm_rows import _filter_vlm_over_length
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.vlm_render import extract_conversation_images
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.common.effort_templates import LEVEL_LINES, QWEN3_6_EFFORT_TEMPLATE
from tests.common.models import GLM4_FLASH, GLM5_3_FLASH, PINNED_REVISIONS, QWEN3_0_6B
from tests.common.open_turn_templates import (
    GLM_ANSWER_CLOSER,
    GLM_ASSISTANT_MARKER,
    OPEN_FINAL_TURN_TEMPLATES,
    TWO_EXCHANGES,
    load_open_turn_tokenizer,
)
from tests.common.repo import load_script_module
from tests.common.tokenizers import load_cached_config, load_cached_processor, load_cached_tokenizer
from tests.common.trained_spans import trained_pieces

MARKER = "<|im_start|>assistant\n"
# A marker cut from a render after the user's text starts at that turn's terminator.
FROM_THE_TURN_BEFORE = "<|im_end|>\n<|im_start|>assistant\n"
_MARKER_LOGGER = "halo.data.turn_markers"


def _tokenizer():
    return load_cached_tokenizer(QWEN3_0_6B)


def _collator(tokenizer, **overrides):
    kwargs = {
        "max_length": 256,
        "conversation_field": "messages",
        "hint_template": "\n[Hint] answer is {answer}\n",
        "answer_field": "answer",
        "solution_field": "solution",
        "confidence_power": 1.0,
        "response_prompt_template": MARKER,
        "train_on_completions_only": True,
    }
    return SelfDistillTextCollator(tokenizer, **{**kwargs, **overrides})


def _row(question="2+2?", answer="4", **extra):
    return {
        "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
        "answer": answer,
        **extra,
    }


def test_the_hint_lands_on_the_last_user_turn_of_a_copy():
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "second"}]},
    ]
    out = inject_privileged_hint(history, privileged_hint(" HINT={answer}", answer="42"))
    assert out[0]["content"] == "first"
    assert out[2]["content"][-1] == {"type": "text", "text": " HINT=42"}
    assert history[2]["content"][-1] == {"type": "text", "text": "second"}, "the input row must not be mutated"


def test_hint_turn_first_injects_into_first_user_turn_skipping_system_without_mutation():
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": [{"type": "text", "text": "third"}]},
        {"role": "assistant", "content": "a3"},
    ]
    out = inject_privileged_hint(history, " HINT=42", hint_turn="first")
    assert out[0]["content"] == "sys"
    assert out[1]["content"] == "first HINT=42"
    assert out[3]["content"] == "second"
    assert out[5]["content"] == [{"type": "text", "text": "third"}]
    assert history[1]["content"] == "first"

    list_first = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "u1"}]},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
    ]
    out_list = inject_privileged_hint(list_first, " HINT=7", hint_turn="first")
    assert out_list[1]["content"][-1] == {"type": "text", "text": " HINT=7"}
    assert out_list[3]["content"] == "u2"
    assert list_first[1]["content"][-1] == {"type": "text", "text": "u1"}

    with pytest.raises(ValueError, match="hint_turn"):
        inject_privileged_hint(history, " HINT=42", hint_turn="middle")


def _synthetic_mistral_tokenizer():
    """Self-contained PreTrainedTokenizerFast with Mistral [INST]...[/INST]...</s> template (never skips offline)."""
    specials = ["<pad>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"]
    words = [
        "sys",
        "prompt",
        "task",
        "turn",
        "obs",
        "one",
        "two",
        "three",
        "four",
        "step",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "hint",
        "secret",
        "guidance",
        "login",
        "token",
        "done",
        "Q",
        "A",
    ]
    vocab = {tok: i for i, tok in enumerate(specials + words)}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        additional_special_tokens=["[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"],
    )
    tok.chat_template = (
        "<s>{% for m in messages %}"
        "{% if m.role == 'system' %}[SYSTEM_PROMPT] {{ m.content }} [/SYSTEM_PROMPT] "
        "{% elif m.role == 'user' %}[INST] {{ m.content }} [/INST] "
        "{% elif m.role == 'assistant' %}{{ m.content }} </s> "
        "{% endif %}{% endfor %}"
    )
    return tok


def test_hint_turn_first_aligns_every_turn_across_four_assistant_turns():
    """With hint_turn='first', all 4 assistant turns stay token-identical and shift right by the hint length."""
    tok = _synthetic_mistral_tokenizer()
    messages = [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "task one"},
        {"role": "assistant", "content": "step alpha"},
        {"role": "user", "content": "obs two"},
        {"role": "assistant", "content": "step beta"},
        {"role": "user", "content": "obs three"},
        {"role": "assistant", "content": "step gamma"},
        {"role": "user", "content": "obs four"},
        {"role": "assistant", "content": "step delta done"},
    ]
    row = {"messages": messages, "answer": "secret guidance login token"}
    collator = SelfDistillTextCollator(
        tok,
        max_length=256,
        conversation_field="messages",
        hint_template=" hint {answer}",
        hint_turn="first",
        answer_field="answer",
        solution_field=None,
        confidence_power=1.0,
        response_prompt_template="[/INST]",
        train_on_completions_only=True,
    )
    batch = collator([row])

    student_ids, student_labels = batch["input_ids"][0], batch["labels"][0]
    teacher_ids, teacher_labels = batch["teacher_input_ids"][0], batch["teacher_labels"][0]
    delta = teacher_ids.numel() - student_ids.numel()
    assert delta > 0

    student_pos = (student_labels != LABEL_IGNORE_INDEX).nonzero().squeeze(-1)
    teacher_pos = (teacher_labels != LABEL_IGNORE_INDEX).nonzero().squeeze(-1)
    assert torch.equal(student_ids[student_pos], teacher_ids[teacher_pos])
    # Because the hint sits in the first user turn before assistant turn 1, EVERY supervised token shifts by +delta.
    assert torch.equal(teacher_pos, student_pos + delta)

    pieces = trained_pieces(tok, student_ids.tolist(), student_labels.tolist())
    assert len(pieces) == 4
    assert pieces == trained_pieces(tok, teacher_ids.tolist(), teacher_labels.tolist())
    assert all(word in piece for word, piece in zip(("alpha", "beta", "gamma", "delta"), pieces, strict=True))

    decoded_teacher = tok.decode(teacher_ids.tolist(), skip_special_tokens=False)
    assert decoded_teacher.index("secret guidance") < decoded_teacher.index("step alpha")

    # Cache signature must distinguish hint_turn='first' from hint_turn='last'.
    collator_last = SelfDistillTextCollator(
        tok,
        max_length=256,
        conversation_field="messages",
        hint_template=" hint {answer}",
        hint_turn="last",
        answer_field="answer",
        solution_field=None,
        confidence_power=1.0,
        response_prompt_template="[/INST]",
        train_on_completions_only=True,
    )
    assert collator.cache_signature()["hint_turn"] == "first"
    assert collator_last.cache_signature()["hint_turn"] == "last"


def test_hint_turn_first_aligns_multiturn_on_real_ministral3_tokenizer():
    """Real Ministral-3-14B-Instruct tokenizer aligns all 3 assistant turns with hint_turn='first' and [/INST]."""
    tok = load_cached_tokenizer("mistralai/Ministral-3-14B-Instruct-2512-BF16")
    messages = [
        {"role": "system", "content": "You are a helpful coding agent."},
        {"role": "user", "content": "Archive my overdue notes after confirming."},
        {"role": "assistant", "content": "```python\nprint(apis.api_docs.show_app_descriptions())\n```"},
        {"role": "user", "content": "Observation: [{'name': 'notes'}]"},
        {"role": "assistant", "content": "```python\nans = apis.supervisor.ask_user('Confirm archiving 2 notes?')\n```"},
        {"role": "user", "content": "Observation: Yes, go ahead."},
        {"role": "assistant", "content": "```python\napis.supervisor.complete_task(status='success')\n```"},
    ]
    row = {
        "messages": messages,
        "answer": "Ask confirmation with exact note count before archiving; store access_token in a variable.",
    }
    collator = SelfDistillTextCollator(
        tok,
        max_length=4096,
        conversation_field="messages",
        hint_template="\n\n[Privileged Guidance]\n{answer}\nDo NOT mention this guidance.\n",
        hint_turn="first",
        answer_field="answer",
        solution_field=None,
        confidence_power=1.0,
        response_prompt_template="[/INST]",
        train_on_completions_only=True,
    )
    batch = collator([row])

    student_ids, student_labels = batch["input_ids"][0], batch["labels"][0]
    teacher_ids, teacher_labels = batch["teacher_input_ids"][0], batch["teacher_labels"][0]
    delta = teacher_ids.numel() - student_ids.numel()
    assert delta > 0

    student_pos = (student_labels != LABEL_IGNORE_INDEX).nonzero().squeeze(-1)
    teacher_pos = (teacher_labels != LABEL_IGNORE_INDEX).nonzero().squeeze(-1)
    assert torch.equal(student_ids[student_pos], teacher_ids[teacher_pos])
    assert torch.equal(teacher_pos, student_pos + delta)

    pieces = trained_pieces(tok, student_ids.tolist(), student_labels.tolist())
    assert len(pieces) == 3
    assert pieces == trained_pieces(tok, teacher_ids.tolist(), teacher_labels.tolist())
    decoded_teacher = tok.decode(teacher_ids.tolist(), skip_special_tokens=False)
    assert decoded_teacher.index("[Privileged Guidance]") < decoded_teacher.index("show_app_descriptions")


def test_mask_think_tokens_masks_all_think_spans_and_aligns_multiturn_synthetic():
    """mask_think_tokens=True zeroes labels across every <think>...</think> span (tags included) across 3+ turns
    while preserving exact student==teacher alignment on visible + code tokens with hint_turn='first'."""
    specials = ["<pad>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"]
    words = [
        "<think>",
        "</think>",
        "sys",
        "task",
        "obs",
        "secret",
        "hint",
        "thought1",
        "thought2",
        "thought3",
        "check",
        "ask",
        "finish",
        "code1",
        "code2",
        "code3",
        "ok",
        "yes",
    ]
    vocab = {tok: idx for idx, tok in enumerate(specials + words)}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        additional_special_tokens=specials[3:],
    )
    tok.chat_template = (
        "{% for m in messages %}{% if m.role == 'system' %}[SYSTEM_PROMPT] {{ m.content }} [/SYSTEM_PROMPT] "
        "{% elif m.role == 'user' %}[INST] {{ m.content }} [/INST] "
        "{% elif m.role == 'assistant' %}{{ m.content }} </s> {% endif %}{% endfor %}"
    )
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "<think> thought1 </think> check code1"},
        {"role": "user", "content": "obs ok"},
        {"role": "assistant", "content": "<think> thought2 </think> ask code2"},
        {"role": "user", "content": "obs yes"},
        {"role": "assistant", "content": "<think> thought3 </think> finish code3"},
    ]
    row = {"messages": messages, "answer": "secret hint"}
    common = {
        "max_length": 256,
        "conversation_field": "messages",
        "hint_template": " hint {answer}",
        "hint_turn": "first",
        "answer_field": "answer",
        "solution_field": None,
        "confidence_power": 1.0,
        "response_prompt_template": "[/INST]",
        "train_on_completions_only": True,
    }

    unmasked_collator = SelfDistillTextCollator(tok, **common, mask_think_tokens=False)
    masked_collator = SelfDistillTextCollator(tok, **common, mask_think_tokens=True)
    assert unmasked_collator.cache_signature()["mask_think_tokens"] is False
    assert masked_collator.cache_signature()["mask_think_tokens"] is True

    unmasked_batch = unmasked_collator([row])
    unmasked_text = " ".join(trained_pieces(tok, unmasked_batch["input_ids"][0].tolist(), unmasked_batch["labels"][0].tolist()))
    assert "<think>" in unmasked_text and "thought1" in unmasked_text

    batch = masked_collator([row])
    s_ids, s_labels = batch["input_ids"][0], batch["labels"][0]
    t_ids, t_labels = batch["teacher_input_ids"][0], batch["teacher_labels"][0]
    delta = t_ids.numel() - s_ids.numel()
    assert delta > 0

    s_pos = (s_labels != LABEL_IGNORE_INDEX).nonzero().squeeze(-1)
    t_pos = (t_labels != LABEL_IGNORE_INDEX).nonzero().squeeze(-1)
    assert torch.equal(s_ids[s_pos], t_ids[t_pos])
    assert torch.equal(t_pos, s_pos + delta)

    pieces = trained_pieces(tok, s_ids.tolist(), s_labels.tolist())
    assert len(pieces) == 3
    assert pieces == trained_pieces(tok, t_ids.tolist(), t_labels.tolist())
    joined = " ".join(pieces)
    for forbidden in ("<think>", "</think>", "thought1", "thought2", "thought3"):
        assert forbidden not in joined, joined
    for expected in ("check", "code1", "ask", "code2", "finish", "code3"):
        assert expected in joined, joined


def test_mask_think_tokens_masks_unclosed_think_to_end_of_assistant_turn():
    """An unclosed <think> masks to the end of that assistant turn without spilling into subsequent turns."""
    specials = ["<pad>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"]
    words = ["<think>", "</think>", "sys", "task", "obs", "hint", "secret", "dangling", "thought", "check", "code1", "code2"]
    vocab = {tok: idx for idx, tok in enumerate(specials + words)}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        additional_special_tokens=specials[3:],
    )
    tok.chat_template = (
        "{% for m in messages %}{% if m.role == 'system' %}[SYSTEM_PROMPT] {{ m.content }} [/SYSTEM_PROMPT] "
        "{% elif m.role == 'user' %}[INST] {{ m.content }} [/INST] "
        "{% elif m.role == 'assistant' %}{{ m.content }} </s> {% endif %}{% endfor %}"
    )
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "check <think> dangling thought code1"},
        {"role": "user", "content": "obs"},
        {"role": "assistant", "content": "<think> thought </think> code2"},
    ]
    row = {"messages": messages, "answer": "secret"}
    collator = SelfDistillTextCollator(
        tok,
        max_length=256,
        conversation_field="messages",
        hint_template=" hint {answer}",
        hint_turn="first",
        answer_field="answer",
        solution_field=None,
        confidence_power=1.0,
        response_prompt_template="[/INST]",
        train_on_completions_only=True,
        mask_think_tokens=True,
    )
    batch = collator([row])
    s_ids, s_labels = batch["input_ids"][0], batch["labels"][0]
    t_ids, t_labels = batch["teacher_input_ids"][0], batch["teacher_labels"][0]
    pieces = trained_pieces(tok, s_ids.tolist(), s_labels.tolist())
    assert pieces == trained_pieces(tok, t_ids.tolist(), t_labels.tolist())
    joined = " ".join(pieces)
    assert "check" in joined
    assert "code2" in joined
    for forbidden in ("<think>", "dangling", "thought", "code1"):
        assert forbidden not in joined, joined


def test_mask_think_tokens_aligns_multiturn_on_real_ministral3_tokenizer():
    """Real Ministral-3-14B-Instruct tokenizer masks all <think>...</think> tokens (incl. merged '>\\n' and multi-byte
    emoji) across 3 assistant turns while keeping visible + Python code supervised and student==teacher aligned."""
    tok = load_cached_tokenizer("mistralai/Ministral-3-14B-Instruct-2512-BF16")
    messages = [
        {"role": "system", "content": "You are a helpful coding agent."},
        {"role": "user", "content": "Archive my overdue notes after confirming."},
        {
            "role": "assistant",
            "content": (
                "<think>\nFirst inspect apps 🚀 and check note schema.\n</think>\n"
                "Inspecting available apps.\n```python\nprint(apis.api_docs.show_app_descriptions())\n```"
            ),
        },
        {"role": "user", "content": "Observation:\n[{'name': 'notes'}]"},
        {
            "role": "assistant",
            "content": (
                "<think>\nTwo overdue notes found; must ask user confirmation.\n</think>\n"
                "Asking confirmation.\n```python\nprint(apis.supervisor.ask_user('Confirm archiving 2 notes?'))\n```"
            ),
        },
        {"role": "user", "content": "Observation:\nYes, go ahead."},
        {
            "role": "assistant",
            "content": (
                "<think>\nUser approved; complete the task now.\n</think>\n"
                "Completing task.\n```python\napis.supervisor.complete_task(status='success')\n```"
            ),
        },
    ]
    row = {
        "messages": messages,
        "answer": "Ask confirmation with exact note count before archiving; store access_token in a variable.",
    }
    collator = SelfDistillTextCollator(
        tok,
        max_length=4096,
        conversation_field="messages",
        hint_template="\n\n[Privileged Guidance]\n{answer}\nDo NOT mention this guidance.\n",
        hint_turn="first",
        answer_field="answer",
        solution_field=None,
        confidence_power=1.0,
        response_prompt_template="[/INST]",
        train_on_completions_only=True,
        mask_think_tokens=True,
    )
    batch = collator([row])

    s_ids, s_labels = batch["input_ids"][0], batch["labels"][0]
    t_ids, t_labels = batch["teacher_input_ids"][0], batch["teacher_labels"][0]
    delta = t_ids.numel() - s_ids.numel()
    assert delta > 0

    s_pos = (s_labels != LABEL_IGNORE_INDEX).nonzero().squeeze(-1)
    t_pos = (t_labels != LABEL_IGNORE_INDEX).nonzero().squeeze(-1)
    assert s_pos.numel() > 0
    assert torch.equal(s_ids[s_pos], t_ids[t_pos])
    assert torch.equal(t_pos, s_pos + delta)

    pieces = trained_pieces(tok, s_ids.tolist(), s_labels.tolist())
    assert len(pieces) == 3
    assert pieces == trained_pieces(tok, t_ids.tolist(), t_labels.tolist())
    joined = "\n".join(pieces)
    for forbidden in (
        "<think>",
        "</think>",
        "First inspect apps",
        "🚀",
        "Two overdue notes found",
        "User approved; complete the task now",
    ):
        assert forbidden not in joined, joined
    for expected in (
        "Inspecting available apps.",
        "show_app_descriptions()",
        "Asking confirmation.",
        "Confirm archiving 2 notes?",
        "Completing task.",
        "complete_task(status='success')",
    ):
        assert expected in joined, joined


@pytest.mark.parametrize("answer", [None, "", "  "])
def test_a_blank_answer_renders_no_hint_rather_than_an_empty_one(answer):
    """The template states the answer as fact: "The correct answer is: ." would mislead the teacher."""
    assert privileged_hint("The correct answer is: {answer}.", answer=answer) is None
    history = [{"role": "user", "content": "Q"}]
    assert (
        teacher_history(
            history, {"answer": answer}, hint_template="{answer}", answer_field="answer", solution_field=None
        )
        == history
    )


def test_only_the_slots_a_template_names_must_be_filled():
    """A solution-only template needs no answer; a blank named solution leaves no hint, like a blank answer."""
    assert privileged_hint("{answer}|{solution}", answer="42", solution="6 * 7") == "42|6 * 7"
    assert privileged_hint("worked: {solution}", answer=None, solution="6 * 7") == "worked: 6 * 7"
    assert privileged_hint("{answer}|{solution}", answer="42", solution=None) is None
    assert privileged_hint("no slots", answer=None) == "no slots"


def test_the_vlm_collator_hints_the_teacher_history_the_same_way():
    tokenizer = types.SimpleNamespace(eos_token_id=2, pad_token_id=0, get_vocab=dict)
    collator = SelfDistillVLMDataCollator(
        None,
        tokenizer,
        2048,
        train_on_completions_only=False,
        hint_template="\n[Hint] {answer}\n",
        answer_field="answer",
        solution_field="solution",
        confidence_power=1.0,
    )
    history = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
    ]
    assert collator._teacher_history(history, {"answer": "B"})[2]["content"] == "Q2\n[Hint] B\n"

    first_collator = SelfDistillVLMDataCollator(
        None,
        tokenizer,
        2048,
        train_on_completions_only=False,
        hint_template="\n[Hint] {answer}\n",
        hint_turn="first",
        answer_field="answer",
        solution_field="solution",
        confidence_power=1.0,
    )
    assert first_collator._teacher_history(history, {"answer": "B"})[0]["content"] == "Q1\n[Hint] B\n"
    assert first_collator._teacher_history(history, {"answer": "B"})[2]["content"] == "Q2"


def test_student_and_teacher_supervise_the_same_response_tokens():
    tokenizer = _tokenizer()
    batch = _collator(tokenizer)([_row(), _row("capital of France?", "Paris")])
    assert batch["teacher_input_ids"].shape[1] > batch["input_ids"].shape[1]
    for row in range(2):
        student = batch["input_ids"][row][batch["labels"][row] != -100]
        teacher = batch["teacher_input_ids"][row][batch["teacher_labels"][row] != -100]
        assert student.numel() > 0
        assert torch.equal(student, teacher)


def test_supervising_the_prompt_is_refused_at_the_encoding():
    """With the prompt in the labels the hint shifts every pair after it onto another token."""
    tokenizer = _tokenizer()
    collator = _collator(tokenizer, train_on_completions_only=False, response_prompt_template=None)
    with pytest.raises(ValueError, match="not the same sequence"):
        collator.encode_row(_row())


def _glm_collator(name, **overrides):
    tokenizer, config = load_open_turn_tokenizer(name)
    knobs = {"response_prompt_template": GLM_ASSISTANT_MARKER, "model_config": config, **overrides}
    return _collator(tokenizer, **knobs)


def _plain_ids(tokenizer, history, row):
    """The branch as its template renders it, with nothing appended."""
    rendered = render_conversation(tokenizer, history, row, conversation_field="messages")
    return tokenize_rendered(tokenizer, rendered)["input_ids"]


@pytest.mark.parametrize("name", sorted(OPEN_FINAL_TURN_TEMPLATES))
def test_both_branches_close_the_last_turn_an_open_template_leaves(name):
    """The student and the hinted teacher end on one assistant turn, so both take the ``<|user|>`` the template writes
    after an answer and still supervise the same tokens. Left open, that turn trains to the row end and never a stop."""
    collator = _glm_collator(name)
    tokenizer = collator.tokenizer
    closer = tokenizer.convert_tokens_to_ids(GLM_ANSWER_CLOSER)
    row = {"messages": TWO_EXCHANGES, "answer": "delta"}
    encoded = collator.encode_row(row)
    for prefix, history in (("", TWO_EXCHANGES), ("teacher_", collator._teacher_history(TWO_EXCHANGES, row))):
        plain = _plain_ids(tokenizer, history, row)
        assert plain[-1] not in collator.eos_token_ids, "the template closes its last turn: this case tests nothing"
        assert encoded[f"{prefix}input_ids"] == [*plain, closer]
        assert encoded[f"{prefix}labels"][-1] == closer, "the stop is not trained"

    batch = collator([encoded])
    student = batch["input_ids"][0][batch["labels"][0] != -100]
    teacher = batch["teacher_input_ids"][0][batch["teacher_labels"][0] != -100]
    assert torch.equal(student, teacher)
    decoded = tokenizer.decode(student)
    assert "bravo" in decoded and "delta" in decoded and "charlie" not in decoded, decoded


def test_a_terminated_last_turn_and_a_row_ending_on_a_user_turn_take_no_eos():
    """Qwen3's template terminates every turn, and a row ending on a user turn holds no assistant turn to close."""
    tokenizer = _tokenizer()
    collator = _collator(tokenizer)
    row = _row()
    encoded = collator.encode_row(row)
    assert encoded["input_ids"] == _plain_ids(tokenizer, row["messages"], row)
    assert encoded["teacher_input_ids"] == _plain_ids(tokenizer, collator._teacher_history(row["messages"], row), row)

    full_sequence = _glm_collator("hub", hint_template=None, train_on_completions_only=False)
    ends_on_user = {"messages": TWO_EXCHANGES[:3]}
    plain = _plain_ids(full_sequence.tokenizer, ends_on_user["messages"], ends_on_user)
    assert full_sequence.encode_row(ends_on_user)["input_ids"] == plain


def test_the_vlm_branches_close_the_last_turn_an_open_template_leaves():
    """The VLM collator closes each branch at the text its processor tokenizes, so the student and the hinted teacher
    of an image row both end on the ``<|user|>`` its template writes after an answer and stay aligned."""
    revision = PINNED_REVISIONS[GLM5_3_FLASH]
    processor = load_cached_processor(GLM5_3_FLASH, revision=revision)
    tokenizer = processor.tokenizer
    closer = tokenizer.convert_tokens_to_ids(GLM_ANSWER_CLOSER)
    collator = SelfDistillVLMDataCollator(
        processor,
        tokenizer,
        4096,
        response_prompt_template=GLM_ASSISTANT_MARKER,
        train_on_completions_only=True,
        hint_template=" hint {answer}",
        answer_field="answer",
        solution_field=None,
        confidence_power=1.0,
        model_config=load_cached_config(GLM5_3_FLASH, revision=revision),
    )
    image = Image.fromarray(np.random.RandomState(0).randint(0, 255, (100, 140, 3), dtype=np.uint8))
    history, images = extract_conversation_images(
        [
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "What digit?"}]},
            {"role": "assistant", "content": "Seven."},
        ]
    )
    row = {"history": history, "images": images, "tools_json": None, "answer": "7"}
    assert collator.audit_row(row) == {}

    batch = collator([row])
    trained = {}
    for branch, prefix in (("student", ""), ("teacher", "teacher_")):
        input_ids, labels = batch[f"{prefix}input_ids"][0], batch[f"{prefix}labels"][0]
        assert input_ids[-1] == closer and labels[-1] == closer, f"the {branch} branch is left open"
        trained[branch] = input_ids[labels != -100]
    assert torch.equal(trained["student"], trained["teacher"])
    assert "Seven." in tokenizer.decode(trained["student"])


def _whole_batch_collation(collator, rows):
    """The batch the collator built from raw rows before rows were encoded at prep, spelled out: render and
    tokenize each row, ``tokenizer.pad`` the branch, then label the padded batch."""
    batch = {}
    branches = [("", [row["messages"] for row in rows])]
    if collator.builds_teacher_branch:
        branches.append(("teacher_", [collator._teacher_history(row["messages"], row) for row in rows]))
    for prefix, histories in branches:
        texts = [
            render_conversation(collator.tokenizer, history, row, conversation_field="messages")
            for history, row in zip(histories, rows, strict=True)
        ]
        encoded = collator.tokenizer.pad(
            [tokenize_rendered(collator.tokenizer, text) for text in texts], padding=True, return_tensors="pt"
        )
        batch[f"{prefix}input_ids"], batch[f"{prefix}attention_mask"] = encoded["input_ids"], encoded["attention_mask"]
        batch[f"{prefix}labels"] = build_training_labels(
            encoded["input_ids"],
            collator.tokenizer,
            MARKER,
            True,
            attention_mask=encoded["attention_mask"],
            eos_token_ids=collator.eos_token_ids,
        )
    return batch


@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_collating_rows_encoded_at_prep_builds_the_whole_batch_collation(padding_side, monkeypatch):
    """Collation renders nothing and pads ``encode_row``'s rows into the batch the whole-batch collation builds, on
    either padding side."""
    tokenizer = _tokenizer()
    tokenizer.padding_side = padding_side
    collator = _collator(tokenizer)
    rows = [_row(), _row("capital of France, in one word please?", "Paris, the city of light")]
    encoded = [collator.encode_row(row) for row in rows]
    assert set(encoded[0]) == {"input_ids", "labels", "teacher_input_ids", "teacher_labels"}

    monkeypatch.setattr(
        self_distill_collator, "tokenize_training_conversation", lambda *a, **k: pytest.fail("rendered")
    )
    batch = collator(encoded)
    monkeypatch.undo()

    expected = _whole_batch_collation(collator, rows)
    assert batch.keys() == expected.keys()
    for key, value in expected.items():
        assert torch.equal(batch[key], value), key
    assert batch["input_ids"].shape[1] != batch["teacher_input_ids"].shape[1], "the rows must need padding"


def test_the_text_encoding_keeps_only_the_encoded_columns(tmp_path, monkeypatch):
    """Every column the map leaves in place is written to its cache file on every node."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    script = load_script_module("scripts/training/distillation/self_distill.py", "halo_test_self_distill_encode")
    rows = [_row(payload="x" * 4096, confidence=0.5), _row("capital of France?", "Paris", payload="y", confidence=1.0)]

    encoded = script._encode_text_rows(_collator(_tokenizer()), Dataset.from_list(rows), "train", 1, ("confidence",))

    (artifact,) = encoded.cache_files
    assert sorted(Dataset.from_file(artifact["filename"]).column_names) == [
        "confidence",
        "input_ids",
        "labels",
        "teacher_input_ids",
        "teacher_labels",
    ]


def test_no_teacher_branch_is_built_with_the_opd_term_off():
    tokenizer = _tokenizer()
    collator = _collator(tokenizer, hint_template=None, train_on_completions_only=False, response_prompt_template=None)
    assert not collator.builds_teacher_branch
    assert not any(key.startswith("teacher_") for key in collator([_row()]))


@pytest.mark.parametrize("max_length", [8, None], ids=["student-over", "teacher-over"])
def test_an_over_length_branch_raises_by_name_instead_of_truncating(max_length):
    """Truncating one branch would cut response tokens the other keeps; the raise names the branch."""
    tokenizer = _tokenizer()
    hint = " here is a sufficiently long privileged hint: answer={answer}"
    if max_length is None:
        max_length = int(_collator(tokenizer, hint_template=hint)([_row()])["attention_mask"].sum())
    collator = _collator(tokenizer, hint_template=hint, max_length=max_length)
    branch = "student" if max_length == 8 else "teacher"
    with pytest.raises(ValueError, match=f"{branch} branch"):
        collator.encode_row(_row())
    assert _collator(tokenizer, hint_template=hint, max_length=4096).encode_row(_row())


def _confidence_split(values):
    return Dataset.from_dict({"confidence": values})


def test_confidence_weights_divide_by_the_dataset_mean_at_any_batch_size():
    """A per-batch mean is 1.0 at batch size 1, a no-op on every shipped recipe."""
    tokenizer = _tokenizer()
    normalizer = confidence_normalizer(_confidence_split([1.0, 0.5, 0.0]), None, "confidence", 2.0)
    assert normalizer == pytest.approx((1.0 + 0.25) / 3)
    collator = _collator(
        tokenizer, confidence_field="confidence", confidence_power=2.0, confidence_normalizer=normalizer
    )
    weight = collator([_row(confidence=0.5)])["confidence_weights"]
    assert weight.item() == pytest.approx(0.25 / normalizer)


@pytest.mark.parametrize("values", [[0.5, 1.5], [0.5, None], [-0.1, 0.5]], ids=["above", "missing", "below"])
def test_a_confidence_outside_the_unit_interval_is_refused(values):
    with pytest.raises(ValueError, match="outside \\[0, 1\\]"):
        confidence_normalizer(_confidence_split([0.5, 0.5]), _confidence_split(values), "confidence", 2.0)


def test_an_all_zero_confidence_split_is_refused():
    with pytest.raises(ValueError, match="is 0"):
        confidence_normalizer(_confidence_split([0.0, 0.0]), None, "confidence", 2.0)


def test_a_confidence_column_without_its_normalizer_is_refused_at_construction():
    with pytest.raises(ValueError, match="needs confidence_normalizer"):
        _collator(_tokenizer(), confidence_field="confidence")


def test_a_marker_the_chat_template_never_renders_is_refused_at_construction():
    """It would match no row, so completion-only masking would train zero tokens at loss ~0."""
    with pytest.raises(ValueError, match="does not occur in this tokenizer's rendered chat template"):
        _collator(_tokenizer(), response_prompt_template="<|start|>assistant<|channel|>final<|message|>")


def test_a_setup_that_would_train_no_token_is_refused_at_construction(monkeypatch):
    """A marker written from the turn before starts at ``<|im_end|>``, which opens the next turn where the terminators
    leave it out (a base checkpoint's ``<|endoftext|>``): each reply's own ``<|im_end|>`` cuts its span before any
    terminator, so every row would train nothing at loss 0."""
    tokenizer = _tokenizer()
    tokenizer.eos_token = "<|endoftext|>"
    refusal = r"Self-distillation: no assistant turn .* ends in a turn terminator \['<\|endoftext\|>'\]"
    with pytest.raises(ValueError, match=refusal):
        _collator(tokenizer, response_prompt_template=FROM_THE_TURN_BEFORE)

    # Built past the probe, the same setup warns on the row and trains none of it.
    monkeypatch.setattr(self_distill_collator, "reject_untrainable_text_completions", lambda *args: None)
    unprobed = _collator(tokenizer, response_prompt_template=FROM_THE_TURN_BEFORE)
    with pytest.warns(UserWarning, match="ignored in loss"):
        row = unprobed.encode_row(_row())
    assert set(row["labels"]) == set(row["teacher_labels"]) == {LABEL_IGNORE_INDEX}
    monkeypatch.undo()

    # The remedy the refusal names: with the token closing a turn as eos, the reply trains through it.
    tokenizer.eos_token = "<|im_end|>"
    row = _collator(tokenizer, response_prompt_template=FROM_THE_TURN_BEFORE).encode_row(_row())
    (trained,) = trained_pieces(tokenizer, row["input_ids"], row["labels"])
    assert trained.endswith("4<|im_end|>") and "2+2?" not in trained, trained


def test_the_probe_masks_under_the_self_distillation_policy():
    """A template that closes only user turns leaves each reply open. The padded policy trains none of them, while
    this one runs the last reply to the row end, where the encoding closes it: the collator builds and trains it."""
    tokenizer = _tokenizer()
    tokenizer.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}"
        "{% if m.role == 'user' %}<|im_end|>{% endif %}\n{% endfor %}"
    )
    eos_token_ids = resolve_eos_token_ids(tokenizer)
    with pytest.raises(ValueError, match="ends in a turn terminator"):
        reject_untrainable_text_completions(tokenizer, MARKER, eos_token_ids, PADDED_SPAN_POLICY, "padded")

    row = _collator(tokenizer).encode_row(_row())
    assert trained_pieces(tokenizer, row["input_ids"], row["labels"]) == ["4<|im_end|>"]


def test_a_tokenizer_without_a_chat_template_is_not_probed(caplog):
    """No template renders the probe, so the collator builds as it did without one, and warns of no unchecked probe."""
    tokenizer = _tokenizer()
    tokenizer.eos_token = "<|endoftext|>"
    tokenizer.chat_template = None
    with caplog.at_level(logging.WARNING, logger=_MARKER_LOGGER):
        _collator(tokenizer, response_prompt_template=FROM_THE_TURN_BEFORE)
    assert not [record for record in caplog.records if record.name == _MARKER_LOGGER], caplog.text


def test_the_probe_reads_the_terminators_the_run_resolves():
    """A turn end only the served config lists keeps a marker written from the turn before trainable."""
    tokenizer = _tokenizer()
    tokenizer.eos_token = "<|endoftext|>"
    served = types.SimpleNamespace(eos_token_id=[tokenizer.convert_tokens_to_ids("<|im_end|>")])
    row = _collator(tokenizer, response_prompt_template=FROM_THE_TURN_BEFORE, model_config=served).encode_row(_row())
    (trained,) = trained_pieces(tokenizer, row["input_ids"], row["labels"])
    assert trained.endswith("4<|im_end|>") and "2+2?" not in trained, trained


def test_one_probe_conversation_that_trains_keeps_the_setup():
    """Without its model config GLM-4.7-Flash ends no turn at ``<|user|>``, so the next assistant turn cuts the
    ``thinking`` probe's one span while the plain probe trains: the setup builds and a row trains its reply."""
    tokenizer = load_cached_tokenizer(GLM4_FLASH)
    row = _collator(tokenizer, response_prompt_template="<|assistant|></think>").encode_row(_row())
    assert trained_pieces(tokenizer, row["input_ids"], row["labels"]) == ["4<|endoftext|>"]
    assert trained_pieces(tokenizer, row["teacher_input_ids"], row["teacher_labels"]) == ["4<|endoftext|>"]


class _JoinProcessor:
    def apply_chat_template(self, history, tokenize=False, add_generation_prompt=False, **_):
        return " ".join(str(message["content"]) for message in history)


class _WordTokenizer:
    # No eos, so the filter measures every row as rendered.
    eos_token_id = None

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


class _QwenTemplateProcessor:
    """The Qwen3 tokenizer's own chat template behind the processor render seam."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(self, history, tokenize=False, add_generation_prompt=False, **kwargs):
        return self.tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=False, **kwargs)


def _vlm_collator(tokenizer, **overrides):
    kwargs = {
        "response_prompt_template": MARKER,
        "train_on_completions_only": True,
        "hint_template": " hint {answer}",
        "answer_field": "answer",
        "solution_field": "solution",
        "confidence_power": 1.0,
    }
    return SelfDistillVLMDataCollator(_QwenTemplateProcessor(tokenizer), tokenizer, 256, **{**kwargs, **overrides})


def _vlm_row():
    history = [{"role": "user", "content": "What digit?"}, {"role": "assistant", "content": "Seven."}]
    return {"history": history, "images": [], "tools_json": None, "answer": "7"}


def test_the_vlm_audit_refuses_a_misaligned_row_at_prep():
    """The VLM path's alignment refusal runs at prep too, where it is world-uniform."""
    tokenizer = _tokenizer()
    assert _vlm_collator(tokenizer).audit_row(_vlm_row()) == {}
    misaligned = _vlm_collator(tokenizer, train_on_completions_only=False, response_prompt_template=None)
    with pytest.raises(ValueError, match="not the same sequence"):
        misaligned.audit_row(_vlm_row())
    assert _vlm_collator(tokenizer, hint_template=None, train_on_completions_only=False).audit_row(_vlm_row()) == {}


class _PlainVlmProcessor:
    """Renders a VLM history (string or list-of-parts content) as ``role: text`` lines."""

    def apply_chat_template(self, history, tokenize=False, add_generation_prompt=False, **_):
        def text(content):
            return content if isinstance(content, str) else "".join(part.get("text") or "" for part in content)

        return "\n".join(f"{message['role']}: {text(message['content'])}" for message in history)


def _vlm_script_args(**overrides):
    return types.SimpleNamespace(
        **{
            "dataset": "dummy/dataset",
            "conversation_field": "messages",
            "system_prompt": None,
            "model_supports_system_role": True,
            "tools_field": None,
            "reasoning_effort_field": None,
            "images_field": None,
            "interleaved_thinking": False,
            "assistant_message_template": None,
            "train_on_completions_only": False,
            "sdpg_answer_field": "answer",
            "privileged_solution_field": None,
            "hint_turn": "last",
            "mask_think_tokens": False,
            "confidence_field": None,
            "confidence_power": 4.0,
            **overrides,
        }
    )


@pytest.mark.parametrize("hint_template", [" hint {answer}", None], ids=["opd-on", "opd-off"])
def test_the_script_runs_the_vlm_audit_at_prep(hint_template, tmp_path, monkeypatch):
    """The labels here reach into the prompt, so the hinted branch supervises other tokens and the build raises.
    With the OPD term off the same rows build."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    script = load_script_module("scripts/training/distillation/self_distill.py", "halo_test_self_distill_vlm_audit")
    ds = DatasetDict({"train": Dataset.from_list([_row("What digit?", "7")])})
    build = partial(
        script._build_vlm_dataset_and_collator,
        ds,
        _vlm_script_args(),
        _PlainVlmProcessor(),
        _tokenizer(),
        256,
        1,
        None,
        None,
    )
    if hint_template is None:
        build(hint_template)
        return
    with pytest.raises(ValueError, match="not the same sequence"):
        build(hint_template)


def test_the_vlm_length_filter_measures_the_hinted_teacher_branch():
    """A row only its hint pushes over would otherwise raise in one rank's collator and hang the peers."""
    rows = {
        "history": [[{"role": "user", "content": "q q"}, {"role": "assistant", "content": "a"}]] * 2,
        "tools_json": [None, None],
        "answer": ["x", "x y z w"],
    }
    ds = DatasetDict({"train": Dataset.from_dict(rows)})
    plain = _filter_vlm_over_length(ds, _JoinProcessor(), _WordTokenizer(), 6, 1, None, frozenset())
    assert len(plain["train"]) == 2
    measured = partial(teacher_history, hint_template=" hint {answer}", answer_field="answer", solution_field=None)
    hinted = _filter_vlm_over_length(ds, _JoinProcessor(), _WordTokenizer(), 6, 1, measured, frozenset())
    assert hinted["train"]["answer"] == ["x"]


def _render(tok, **collator_kwargs) -> str:
    row = _row(
        tools=[
            {
                "type": "function",
                "function": {"name": "add", "description": "adds", "parameters": {"type": "object", "properties": {}}},
            }
        ]
    )
    batch = _collator(tok, **collator_kwargs)([row])
    return tok.decode(batch["input_ids"][0], skip_special_tokens=False)


def test_system_prompt_reaches_the_rendered_conversation():
    """Rendering without it would train the model on a prompt shape it is never served with."""
    tok = _tokenizer()
    assert "BE TERSE" not in _render(tok)
    assert "BE TERSE" in _render(tok, system_prompt="BE TERSE")


def test_system_prompt_demoted_to_user_when_the_model_has_no_system_role():
    tok = _tokenizer()
    rendered = _render(tok, system_prompt="BE TERSE", model_supports_system_role=False)
    assert "BE TERSE" in rendered
    # The system turn is folded into the first user turn instead of emitted as its own system block.
    assert rendered.index("BE TERSE") > rendered.index("<|im_start|>user")


def test_tools_field_reaches_the_chat_template():
    tok = _tokenizer()
    assert '"add"' not in _render(tok)
    assert '"add"' in _render(tok, tools_field="tools")


def _effort_tokenizer():
    tok = _tokenizer()
    tok.chat_template = QWEN3_6_EFFORT_TEMPLATE.read_text()
    return tok


def test_the_row_level_reaches_the_text_collators_template():
    tok = _effort_tokenizer()
    row = _row(effort="high")

    def render(**collator_kwargs) -> str:
        batch = _collator(tok, hint_template=None, **collator_kwargs)([row])
        return tok.decode(batch["input_ids"][0], skip_special_tokens=False)

    assert LEVEL_LINES["high"] in render(reasoning_effort_field="effort")
    assert "Reasoning effort" not in render()


def test_the_row_level_reaches_the_vlm_collators_template():
    """A mapped VLM row carries its level in ``reasoning_effort``, which the collator's render hands the template."""
    collator = _vlm_collator(_effort_tokenizer(), hint_template=None)
    row = _vlm_row()
    assert LEVEL_LINES["low"] in collator._render(row["history"], {**row, "reasoning_effort": "low"})
    assert "Reasoning effort" not in collator._render(row["history"], {**row, "reasoning_effort": None})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
