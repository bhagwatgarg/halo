"""Scorers for the general-abilities canary: IFEval instructions, MMLU, GSM8K and BFCL simple function calls."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_ANSWER_RE = re.compile(r"answer\s*(?:is)?\s*[:=]?\s*\**\(?([ABCD])\)?\**(?![A-Za-z])", re.IGNORECASE)
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _relation_holds(relation: str, actual: int, target: int) -> bool:
    return actual < target if relation == "less than" else actual >= target


def _strip_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _is_json(text: str) -> bool:
    try:
        json.loads(_strip_fence(text))
    except ValueError:
        return False
    return True


def _paragraphs_ok(text: str, n: int) -> bool:
    parts = re.split(r"\s?\*\*\*\s?", text)
    inner = parts[1:-1]
    if any(not p.strip() for p in inner):
        return False
    return len([p for p in parts if p.strip()]) == n


def _postscript_ok(text: str, marker: str) -> bool:
    low = text.lower()
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + re.escape(marker.lower()) + r".*$"
    return re.search(pattern, low, flags=re.MULTILINE) is not None


def _two_responses_ok(text: str) -> bool:
    parts = [p.strip() for p in text.split("******")]
    valid = [p for p in parts if p]
    return len(valid) == 2 and valid[0] != valid[1] and all(p for p in parts[1:-1])


# One checker per IFEval instruction id, following the official definitions in google-research/instruction_following_eval.
IFEVAL_CHECKERS: dict[str, Callable[[str, Mapping[str, Any], str], bool]] = {
    "punctuation:no_comma": lambda r, k, p: "," not in r,
    "length_constraints:number_words": lambda r, k, p: _relation_holds(k["relation"], len(re.findall(r"\w+", r)), int(k["num_words"])),
    "keywords:forbidden_words": lambda r, k, p: not any(
        re.search(r"\b" + re.escape(w) + r"\b", r, flags=re.IGNORECASE) for w in k["forbidden_words"]
    ),
    "detectable_format:number_highlighted_sections": lambda r, k, p: (
        len([h for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip()])
        + len([h for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h.strip("*").strip()])
    )
    >= int(k["num_highlights"]),
    "keywords:frequency": lambda r, k, p: _relation_holds(
        k["relation"], len(re.findall(re.escape(k["keyword"]), r, flags=re.IGNORECASE)), int(k["frequency"])
    ),
    "combination:repeat_prompt": lambda r, k, p: r.strip().lower().startswith(str(k["prompt_to_repeat"]).strip().lower()),
    "startend:quotation": lambda r, k, p: len(r.strip()) > 1 and r.strip()[0] == '"' and r.strip()[-1] == '"',
    "change_case:english_lowercase": lambda r, k, p: r == r.lower(),
    "change_case:english_capital": lambda r, k, p: r == r.upper(),
    "keywords:existence": lambda r, k, p: all(re.search(re.escape(w), r, flags=re.IGNORECASE) for w in k["keywords"]),
    "detectable_format:title": lambda r, k, p: any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", r)),
    "keywords:letter_frequency": lambda r, k, p: _relation_holds(
        k["let_relation"], r.lower().count(str(k["letter"]).lower()), int(k["let_frequency"])
    ),
    "detectable_format:number_bullet_lists": lambda r, k, p: (
        len(re.findall(r"^\s*\*[^\*].*$", r, flags=re.MULTILINE)) + len(re.findall(r"^\s*-.*$", r, flags=re.MULTILINE))
    )
    == int(k["num_bullets"]),
    "detectable_content:number_placeholders": lambda r, k, p: len(re.findall(r"\[.*?\]", r)) >= int(k["num_placeholders"]),
    "length_constraints:number_paragraphs": lambda r, k, p: _paragraphs_ok(r, int(k["num_paragraphs"])),
    "startend:end_checker": lambda r, k, p: r.strip().strip('"').lower().endswith(str(k["end_phrase"]).strip().lower()),
    "detectable_content:postscript": lambda r, k, p: _postscript_ok(r, str(k["postscript_marker"])),
    "change_case:capital_word_frequency": lambda r, k, p: _relation_holds(
        k["capital_relation"], len([w for w in re.findall(r"\w+", r) if w.isupper()]), int(k["capital_frequency"])
    ),
    "detectable_format:json_format": lambda r, k, p: _is_json(r),
    "combination:two_responses": lambda r, k, p: _two_responses_ok(r),
    "detectable_format:multiple_sections": lambda r, k, p: len(
        re.split(r"\s?" + re.escape(str(k["section_spliter"])) + r"\s?\d+\s?", r)
    )
    - 1
    >= int(k["num_sections"]),
    "detectable_format:constrained_response": lambda r, k, p: any(
        o in r for o in ("My answer is yes.", "My answer is no.", "My answer is maybe.")
    ),
}


def score_ifeval(item: Mapping[str, Any], response: str) -> dict[str, Any]:
    """Strict IFEval scoring: the item passes only when every instruction holds."""
    results = [
        IFEVAL_CHECKERS[iid](response, kw or {}, item["prompt"])
        for iid, kw in zip(item["instruction_id_list"], item["kwargs"], strict=True)
    ]
    return {"correct": all(results), "instructions_followed": sum(results), "instructions": len(results)}


def score_mmlu(item: Mapping[str, Any], response: str) -> dict[str, Any]:
    found = _ANSWER_RE.findall(response)
    pred = found[-1].upper() if found else ""
    return {"correct": pred == item["answer"], "pred": pred}


def _to_float(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def score_gsm8k(item: Mapping[str, Any], response: str) -> dict[str, Any]:
    tail = response.lower().rsplit("answer", 1)[-1] if "answer" in response.lower() else response
    nums = _NUMBER_RE.findall(tail) or _NUMBER_RE.findall(response)
    pred = _to_float(nums[-1]) if nums else None
    gold = _to_float(item["answer"])
    return {"correct": pred is not None and gold is not None and abs(pred - gold) < 1e-6, "pred": pred}


_BFCL_TYPES = {"dict": "object", "float": "number", "tuple": "array", "integer": "integer", "string": "string",
               "boolean": "boolean", "array": "array", "number": "number", "object": "object"}


def _to_json_schema(node: Any) -> Any:
    if isinstance(node, list):
        return [_to_json_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "type":
            mapped = _BFCL_TYPES.get(str(value))
            if mapped:
                out["type"] = mapped
        elif key in ("properties",):
            out[key] = {k: _to_json_schema(v) for k, v in value.items()}
        else:
            out[key] = _to_json_schema(value)
    return out


def bfcl_tool_name(name: str) -> str:
    return name.replace(".", "_")


def build_bfcl_tools(functions: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert BFCL function docs to OpenAI ``tools`` (dotted names become underscores)."""
    return [
        {
            "type": "function",
            "function": {
                "name": bfcl_tool_name(str(f["name"])),
                "description": str(f.get("description") or ""),
                "parameters": _to_json_schema(f.get("parameters") or {"type": "dict", "properties": {}}),
            },
        }
        for f in functions
    ]


def _norm_str(value: str) -> str:
    return re.sub(r"[,./\-_*^ ]", "", value).lower()


def _value_matches(actual: Any, allowed: Any) -> bool:
    if isinstance(allowed, bool) or isinstance(actual, bool):
        return actual == allowed
    if isinstance(allowed, (int, float)) and isinstance(actual, (int, float)):
        return abs(float(actual) - float(allowed)) < 1e-9
    if isinstance(allowed, str) and isinstance(actual, str):
        return _norm_str(actual) == _norm_str(allowed)
    if isinstance(allowed, list) and isinstance(actual, (list, tuple)):
        return len(actual) == len(allowed) and all(_value_matches(a, b) for a, b in zip(actual, allowed, strict=True))
    if isinstance(allowed, dict) and isinstance(actual, dict):
        return all(k in actual and any(_value_matches(actual[k], v) for v in vs) for k, vs in allowed.items() if "" not in vs)
    return actual == allowed


def score_bfcl(item: Mapping[str, Any], tool_calls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """BFCL simple AST check: exactly one call, the expected function, every argument within its allowed values."""
    if len(tool_calls) != 1:
        return {"correct": False, "reason": f"{len(tool_calls)} tool calls"}
    call = tool_calls[0]
    (gold_name, gold_args), = item["ground_truth"][0].items()
    if call.get("name") != bfcl_tool_name(gold_name):
        return {"correct": False, "reason": f"called {call.get('name')}"}
    try:
        args = json.loads(call.get("arguments") or "{}")
    except ValueError:
        return {"correct": False, "reason": "arguments not JSON"}
    extra = sorted(set(args) - set(gold_args))
    if extra:
        return {"correct": False, "reason": f"unexpected args {extra}"}
    for name, allowed in gold_args.items():
        if name not in args:
            if "" not in allowed:
                return {"correct": False, "reason": f"missing {name}"}
            continue
        if not any(_value_matches(args[name], a) for a in allowed if a != ""):
            return {"correct": False, "reason": f"wrong {name}"}
    return {"correct": True, "reason": ""}
