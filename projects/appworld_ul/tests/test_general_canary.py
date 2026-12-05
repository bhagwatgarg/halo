"""Offline tests for the general-abilities canary scorers and its frozen sample."""

from __future__ import annotations

import json
from pathlib import Path

from projects.appworld_ul.eval.general_canary import (
    IFEVAL_CHECKERS,
    build_bfcl_tools,
    score_bfcl,
    score_gsm8k,
    score_ifeval,
    score_mmlu,
)

_SAMPLE = Path(__file__).resolve().parents[1] / "eval" / "data" / "general_canary_v1.json"


def test_ifeval_strict_scoring_needs_every_instruction() -> None:
    item = {
        "prompt": "Write about cats.",
        "instruction_id_list": ["punctuation:no_comma", "change_case:english_lowercase", "startend:end_checker"],
        "kwargs": [{}, {}, {"end_phrase": "Is there anything else I can help with?"}],
    }
    good = "cats are calm. is there anything else i can help with?"
    assert score_ifeval(item, good)["correct"] is True
    bad = "Cats, mostly, are calm. is there anything else i can help with?"
    res = score_ifeval(item, bad)
    assert res["correct"] is False and res["instructions_followed"] == 1


def test_ifeval_count_checkers() -> None:
    words = IFEVAL_CHECKERS["length_constraints:number_words"]
    assert words("one two three", {"relation": "less than", "num_words": 4}, "")
    assert not words("one two three four", {"relation": "less than", "num_words": 4}, "")
    bullets = IFEVAL_CHECKERS["detectable_format:number_bullet_lists"]
    assert bullets("* a\n* b\n- c", {"num_bullets": 3}, "")
    assert not bullets("* a\n* b", {"num_bullets": 3}, "")
    assert IFEVAL_CHECKERS["detectable_format:json_format"]('```json\n{"a": 1}\n```', {}, "")
    assert not IFEVAL_CHECKERS["detectable_format:json_format"]("{a: 1}", {}, "")
    assert IFEVAL_CHECKERS["length_constraints:number_paragraphs"]("a\n***\nb", {"num_paragraphs": 2}, "")
    assert not IFEVAL_CHECKERS["length_constraints:number_paragraphs"]("a\n***\n***\nb", {"num_paragraphs": 2}, "")


def test_mmlu_and_gsm8k_answer_extraction() -> None:
    assert score_mmlu({"answer": "C"}, "A is wrong because...\nAnswer: C")["correct"]
    assert not score_mmlu({"answer": "C"}, "I think B.\nAnswer: B")["correct"]
    assert score_gsm8k({"answer": "1,200"}, "So 600 * 2 = 1200.\n**Answer: 1,200**")["correct"]
    assert not score_gsm8k({"answer": "18"}, "Total is 17.\nAnswer: 17")["correct"]


_BFCL_ITEM = {
    "functions": [
        {
            "name": "math.hypot",
            "description": "Hypotenuse.",
            "parameters": {
                "type": "dict",
                "properties": {"x": {"type": "integer"}, "y": {"type": "float"}, "z": {"type": "integer"}},
                "required": ["x", "y"],
            },
        }
    ],
    "ground_truth": [{"math.hypot": {"x": [4], "y": [5], "z": ["", 0]}}],
}


def test_bfcl_tools_and_ast_match() -> None:
    tool = build_bfcl_tools(_BFCL_ITEM["functions"])[0]["function"]
    assert tool["name"] == "math_hypot"
    assert tool["parameters"]["type"] == "object" and tool["parameters"]["properties"]["y"]["type"] == "number"

    def call(args: dict[str, object], name: str = "math_hypot") -> list[dict[str, str]]:
        return [{"name": name, "arguments": json.dumps(args)}]

    assert score_bfcl(_BFCL_ITEM, call({"x": 4, "y": 5.0}))["correct"]
    assert score_bfcl(_BFCL_ITEM, call({"x": 4, "y": 5, "z": 0}))["correct"]
    assert not score_bfcl(_BFCL_ITEM, call({"x": 4, "y": 6}))["correct"]
    assert not score_bfcl(_BFCL_ITEM, call({"x": 4}))["correct"]
    assert not score_bfcl(_BFCL_ITEM, call({"x": 4, "y": 5, "w": 1}))["correct"]
    assert not score_bfcl(_BFCL_ITEM, call({"x": 4, "y": 5}, name="hypot"))["correct"]
    assert not score_bfcl(_BFCL_ITEM, [])["correct"]


def test_frozen_sample_is_fixed_and_fully_scorable() -> None:
    sample = json.loads(_SAMPLE.read_text(encoding="utf-8"))
    assert {a: len(v) for a, v in sample["items"].items()} == {"ifeval": 50, "mmlu": 50, "gsm8k": 50, "bfcl": 50}
    for area in sample["items"].values():
        assert len({i["id"] for i in area}) == len(area)
    assert all(i in IFEVAL_CHECKERS for it in sample["items"]["ifeval"] for i in it["instruction_id_list"])
    assert all(it["answer"] in "ABCD" for it in sample["items"]["mmlu"])
