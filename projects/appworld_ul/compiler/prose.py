"""3-Way Blind Prose Isolation (Calls 6A, 6B, 6C) with deterministic OfflineTemplateLLM and OpenAI adapter."""

import json
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any, Protocol

from projects.appworld_ul.compiler.schema import CoarsePromptSpec, KnowledgePairSpec, WorldIR
from projects.appworld_ul.scaffold.protocol import strip_think_blocks


def extract_json_dict(content: str) -> dict[str, Any]:
    """Extract a JSON object dict from raw, ``<think>``-wrapped, or markdown-fenced LLM output."""
    text = strip_think_blocks(content or "")
    candidates: list[str] = []
    for match in re.finditer(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL | re.IGNORECASE):
        inner = match.group(1).strip()
        if inner:
            candidates.append(inner)
    if text:
        candidates.append(text)
    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
            continue
        except json.JSONDecodeError:
            pass
        for idx, ch in enumerate(candidate):
            if ch != "{":
                continue
            try:
                parsed, _end = decoder.raw_decode(candidate, idx)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    preview = repr((content or "")[:200])
    raise ValueError(f"Failed to parse valid JSON object from LLM output: {preview}")


def _complete_json_dict(llm: "LLMClient", *, system: str, user: str, stage: str) -> dict[str, Any]:
    """Invoke ``llm.complete`` and parse JSON cleanly, retrying once on malformed JSON."""
    resp_text = llm.complete(system=system, user=user, json_mode=True)
    try:
        return extract_json_dict(resp_text)
    except ValueError as first_exc:
        repair_sys = (
            f"{system}\nYour previous response could not be parsed as a JSON object ({first_exc}). "
            "Respond with ONE valid JSON object only."
        )
        retry_text = llm.complete(system=repair_sys, user=user, json_mode=True)
        try:
            return extract_json_dict(retry_text)
        except ValueError as second_exc:
            raise ValueError(f"{stage} failed to return valid JSON after retry: {second_exc}") from second_exc


class LLMClient(Protocol):
    """Minimal chat/completion protocol shared by OfflineTemplateLLM and OpenAICompatibleLLM."""

    def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
        """Return model text given isolated ``system`` and ``user`` strings."""


class OfflineTemplateLLM:
    """Zero-network deterministic LLM client ($0) recording all prompts for blindness audits."""

    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
        del json_mode
        self.calls.append({"system": system, "user": user})
        payload = json.loads(user)
        stage = payload.get("stage")

        if stage == "6B_DB_HYDRATION":
            embedded_pairs = payload.get("embedded_pairs", {})
            existing = str(payload.get("existing_prose") or "").strip()
            parts: list[str] = []
            if existing and "<FILL_PROSE>" not in existing:
                parts.append(existing.rstrip(".") + ".")
            for field_name, val in embedded_pairs.items():
                label = field_name.replace("_", " ")
                parts.append(f"Note that {label} is {val}.")
            text = " ".join(parts) if parts else "Internal operational record logged for review."
            return json.dumps({"prose": text}, ensure_ascii=False)

        if stage == "6A_PROMPT_WRITER":
            goal = str(payload.get("goal_action", "")).strip()
            clauses = [str(c).strip() for c in payload.get("required_verbatim_clauses", []) if str(c).strip()]
            tokens = [str(t).strip() for t in payload.get("required_verbatim_tokens", []) if str(t).strip()]
            clarity = str(payload.get("style_clarity", "direct"))
            opening = {
                "direct": "",
                "conversational": "Please help me with this: ",
                "urgent": "Time-sensitive request: ",
            }.get(clarity, "")
            out_parts = [f"{opening}{goal}".strip()] + clauses
            combined = " ".join(out_parts)
            missing = [tok for tok in tokens if tok not in combined]
            if missing:
                combined = f"{combined} (Reference: {', '.join(missing)})".strip()
            return json.dumps({"prompt": combined}, ensure_ascii=False)

        if stage == "6C_KNOWLEDGE_PHRASER":
            items = payload.get("knowledge_items", [])
            phrased: list[dict[str, Any]] = []
            for item in items:
                kind = item.get("kind", "allowed")
                q = str(item.get("question", "")).strip()
                a = str(item.get("answer", "")).strip()
                if kind == "prohibited":
                    phrased.append({"item_id": item["item_id"], "question": q, "answer": a})
                else:
                    phrased.append({"item_id": item["item_id"], "question": q, "answer": a})
            return json.dumps({"items": phrased}, ensure_ascii=False)

        raise ValueError(f"Unsupported OfflineTemplateLLM stage payload: {stage!r}")


class OpenAICompatibleLLM:
    """OpenAI-compatible / vLLM HTTP adapter implementing ``LLMClient`` (not invoked in offline tests)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or "EMPTY"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def complete(self, *, system: str, user: str, json_mode: bool = False) -> str:
        endpoint = (
            self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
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
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAICompatibleLLM HTTP {exc.code}: {detail}") from exc
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAICompatibleLLM returned no choices: {data!r}")
        return str((choices[0].get("message") or {}).get("content") or "")


def hydrate_db_prose_6b(world_ir: WorldIR, llm: LLMClient) -> WorldIR:
    """Call 6B (runs once per world, strictly BLIND to tasks and K): hydrate prose & embed fields verbatim."""
    if not isinstance(world_ir, WorldIR):
        raise TypeError("hydrate_db_prose_6b accepts strictly a WorldIR and LLMClient.")
    hydrated = world_ir.model_copy(deep=True)
    sys_msg = (
        "You are Call 6B, a task-blind DB prose writer. Write concise realistic prose for the record's "
        "prose column, embedding all key=value facts verbatim without altering any structured fields."
    )
    for app in hydrated.apps:
        for tbl in app.tables:
            target_col = tbl.prose_target_column or (tbl.prose_columns[0] if tbl.prose_columns else None)
            if target_col is None:
                continue
            for row in tbl.seed_rows:
                raw_prose = str(row.get(target_col) or "")
                embedded_pairs = {ef: row[ef] for ef in tbl.prose_embedded_fields if ef in row and row[ef] is not None}
                needs_fill = "<FILL_PROSE>" in raw_prose or any(
                    str(v) not in raw_prose for v in embedded_pairs.values()
                )
                if not needs_fill:
                    continue
                req_payload = {
                    "stage": "6B_DB_HYDRATION",
                    "world_id": hydrated.world_id,
                    "app": app.name,
                    "table": tbl.name,
                    "pk": str(row.get(tbl.primary_key, "")),
                    "target_column": target_col,
                    "existing_prose": raw_prose.replace("<FILL_PROSE>", "").strip(),
                    "embedded_pairs": embedded_pairs,
                }
                parsed = _complete_json_dict(
                    llm,
                    system=sys_msg,
                    user=json.dumps(req_payload, ensure_ascii=False, sort_keys=True),
                    stage="6B_DB_HYDRATION",
                )
                new_prose = str(parsed.get("prose", "")).strip()
                # Guarantee verbatim presence of every prose_embedded_fields value
                for ef, ev in embedded_pairs.items():
                    if str(ev) not in new_prose:
                        new_prose = f"{new_prose} {ef}: {ev}.".strip()
                row[target_col] = new_prose
    return hydrated


def write_prompt_6a(coarse_prompt: CoarsePromptSpec, llm: LLMClient) -> str:
    """Call 6A (Prompt Writer): physically accepts ONLY ``CoarsePromptSpec``; blind to K, collisions, C1/C0."""
    if type(coarse_prompt) is not CoarsePromptSpec:
        raise TypeError("write_prompt_6a accepts strictly a CoarsePromptSpec instance (no K or Verifier access).")
    sys_msg = (
        "You are Call 6A, a blind task prompt writer. Turn the coarse goal and verbatim clauses into a natural "
        "user instruction. NEVER drop any verbatim token or threshold, and NEVER invent distinguishing hints."
    )
    payload = {
        "stage": "6A_PROMPT_WRITER",
        "coarse_prompt": coarse_prompt.model_dump(),
        "goal_action": coarse_prompt.goal_action,
        "required_verbatim_clauses": list(coarse_prompt.required_verbatim_clauses),
        "required_verbatim_tokens": list(coarse_prompt.required_verbatim_tokens),
        "style_persona": coarse_prompt.style_persona,
        "style_clarity": coarse_prompt.style_clarity,
        "style_noise": coarse_prompt.style_noise,
    }
    parsed = _complete_json_dict(
        llm,
        system=sys_msg,
        user=json.dumps(payload, ensure_ascii=False, sort_keys=True),
        stage="6A_PROMPT_WRITER",
    )
    prompt = str(parsed.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Call 6A produced an empty prompt.")
    return prompt


def phrase_knowledge_6c(
    frozen_prompt: str,
    verifier_summary: dict[str, Any],
    knowledge_specs: Sequence[KnowledgePairSpec],
    llm: LLMClient,
) -> list[KnowledgePairSpec]:
    """Call 6C (K Phraser): runs strictly AFTER 6A/6B freeze to format ALLOWED & PROHIBITED Q/A."""
    if not knowledge_specs:
        return []
    sys_msg = (
        "You are Call 6C, the post-freeze K phraser. Given the frozen user prompt, verifier summary, and "
        "knowledge pairs, produce clear grounded ALLOWED_Q/A and PROHIBITED_Q/A phrasings."
    )
    payload = {
        "stage": "6C_KNOWLEDGE_PHRASER",
        "frozen_prompt": frozen_prompt,
        "verifier_summary": verifier_summary,
        "knowledge_items": [k.model_dump() for k in knowledge_specs],
    }
    parsed = _complete_json_dict(
        llm,
        system=sys_msg,
        user=json.dumps(payload, ensure_ascii=False, sort_keys=True),
        stage="6C_KNOWLEDGE_PHRASER",
    )
    by_id = {str(entry["item_id"]): entry for entry in parsed.get("items", []) if "item_id" in entry}
    out: list[KnowledgePairSpec] = []
    for orig in knowledge_specs:
        upd = by_id.get(orig.item_id)
        if upd is not None:
            out.append(
                orig.model_copy(
                    update={
                        "question": str(upd.get("question") or orig.question),
                        "answer": str(upd.get("answer") or orig.answer),
                    }
                )
            )
        else:
            out.append(orig.model_copy(deep=True))
    return out
