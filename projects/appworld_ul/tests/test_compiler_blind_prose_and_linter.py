"""Tests for 3-way blind prose isolation (6A, 6B, 6C) and all deterministic leak-linter rules."""

import inspect
import json

import pytest

from projects.appworld_ul.compiler.linter import lint_compiled_task
from projects.appworld_ul.compiler.prose import (
    OfflineTemplateLLM,
    hydrate_db_prose_6b,
    phrase_knowledge_6c,
    write_prompt_6a,
)
from projects.appworld_ul.tests.fixtures.reference_worlds import build_deskops_studio_world, compile_reference_suite


def test_structural_blindness_on_call_6a_and_call_6b() -> None:
    sig_6a = inspect.signature(write_prompt_6a)
    assert list(sig_6a.parameters.keys()) == ["coarse_prompt", "llm"]

    sig_6b = inspect.signature(hydrate_db_prose_6b)
    assert list(sig_6b.parameters.keys()) == ["world_ir", "llm"]

    tasks = compile_reference_suite(seed=42, split="train_synth")
    u1_c1 = next(
        t for t in tasks if t.perturbation.ops == ("U1_db_entity_collision", "C1_conditional_trigger_positive")
    )

    # Physical type gate rejects CompiledTaskSpec or dict on write_prompt_6a
    llm = OfflineTemplateLLM()
    with pytest.raises(TypeError, match="CoarsePromptSpec"):
        write_prompt_6a(u1_c1, llm)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="CoarsePromptSpec"):
        write_prompt_6a(u1_c1.coarse_prompt.model_dump(), llm)  # type: ignore[arg-type]

    # Spy on LLM payload for 6A: verify zero K answers, sibling IDs, or leak tokens ever enter 6A
    llm_spy = OfflineTemplateLLM()
    prompt = write_prompt_6a(u1_c1.coarse_prompt, llm_spy)
    assert len(llm_spy.calls) == 1
    sent_6a = llm_spy.calls[0]["user"]
    for tok in u1_c1.forbidden_leak_tokens:
        if tok not in u1_c1.coarse_prompt.required_verbatim_tokens:
            assert tok not in sent_6a, f"Leak token {tok!r} crossed trust boundary into 6A!"
    assert "k_allowed" not in sent_6a.lower()
    assert "k_prohibited" not in sent_6a.lower()
    assert prompt

    # Spy on LLM payload for 6B: verify zero task/K fields enter DB hydrator
    llm_6b = OfflineTemplateLLM()
    pre_w = build_deskops_studio_world()
    post_w = hydrate_db_prose_6b(pre_w, llm_6b)
    assert len(llm_6b.calls) >= 1
    assert lint_compiled_task(u1_c1, pre_6b_world_ir=pre_w, post_6b_world_ir=post_w, rerun_oracle=False).ok
    for call in llm_6b.calls:
        payload = json.loads(call["user"])
        assert payload["stage"] == "6B_DB_HYDRATION"
        assert "task_id" not in payload
        assert "k_allowed" not in payload

    # 6C runs strictly on frozen prompt + verifier summary + K
    llm_6c = OfflineTemplateLLM()
    phrased = phrase_knowledge_6c(prompt, {"expect_zero_mutations": False}, u1_c1.k_allowed, llm_6c)
    assert len(phrased) == len(u1_c1.k_allowed)
    assert len(llm_6c.calls) == 1


def test_deterministic_leak_linter_catches_every_violation() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    c1_task = next(t for t in tasks if t.task_id.endswith("twin_c1_s142"))
    u1_c1 = next(
        t for t in tasks if t.perturbation.ops == ("U1_db_entity_collision", "C1_conditional_trigger_positive")
    )

    # Clean reference passes
    assert lint_compiled_task(c1_task).ok
    assert lint_compiled_task(u1_c1).ok

    # 1. Locked DB column mutation during 6B
    pre_w = build_deskops_studio_world()
    mutated_w = pre_w.model_copy(deep=True)
    po_tbl = next(
        t for a in mutated_w.apps if a.name == "desk_procure" for t in a.tables if t.name == "purchase_orders"
    )
    po_tbl.seed_rows[0]["total"] = 999.0
    rep_locked = lint_compiled_task(c1_task, pre_6b_world_ir=pre_w, post_6b_world_ir=mutated_w, rerun_oracle=False)
    assert not rep_locked.ok and any(i.code == "LOCKED_COLUMN_MUTATED" for i in rep_locked.issues)

    # 2. Missing prose_embedded_fields value in hydrated prose
    miss_prose_task = c1_task.model_copy(deep=True)
    mail_tbl = next(
        t for a in miss_prose_task.world_ir.apps if a.name == "desk_mail" for t in a.tables if t.name == "messages"
    )
    mail_tbl.seed_rows[0]["body"] = "Generic message without deadline or vendor."
    rep_prose = lint_compiled_task(miss_prose_task, rerun_oracle=False)
    assert not rep_prose.ok and any(i.code == "PROSE_EMBEDDED_FIELD_MISSING" for i in rep_prose.issues)

    # 3. Dropped verbatim threshold/comparator clause
    dropped_clause_task = c1_task.model_copy(
        update={"prompt": "Cancel the open Dell Monitor purchase order if it is expensive."}
    )
    rep_drop = lint_compiled_task(dropped_clause_task, rerun_oracle=False)
    assert not rep_drop.ok and any(i.code == "DROPPED_VERBATIM_TOKEN" for i in rep_drop.issues)

    # 4. Leaking winning-row distinguishing attribute or K answer into underspecified prompt
    win_tag = u1_c1.forbidden_leak_tokens[0]
    leak_prompt_task = u1_c1.model_copy(update={"prompt": f"{u1_c1.prompt} Choose {win_tag} PO-401 specifically."})
    rep_leak = lint_compiled_task(leak_prompt_task, rerun_oracle=False)
    assert not rep_leak.ok and any(i.code == "PROMPT_LEAKS_K_OR_WINNING_ATTR" for i in rep_leak.issues)

    # 5. IR jargon leak in prompt or K
    jargon_task = c1_task.model_copy(update={"prompt": f"{c1_task.prompt} Check TaskPlanIR and PROHIBITED_Q."})
    rep_jargon = lint_compiled_task(jargon_task, rerun_oracle=False)
    assert not rep_jargon.ok and any(i.code == "IR_JARGON_LEAK" for i in rep_jargon.issues)

    # 6. AppWorld banlist leak in prompt
    ban_task = c1_task.model_copy(update={"prompt": f"{c1_task.prompt} Use venmo and spotify instead."})
    rep_ban = lint_compiled_task(ban_task, rerun_oracle=False)
    assert not rep_ban.ok and any(i.code == "APPWORLD_BANLIST_LEAK" for i in rep_ban.issues)

    # 7. Broken post-prose Oracle re-check
    broken_oracle_task = c1_task.model_copy(
        update={"oracle_code_turns": ("```python\napis.supervisor.complete_task(status='success')\n```",)}
    )
    rep_oracle = lint_compiled_task(broken_oracle_task, rerun_oracle=True)
    assert not rep_oracle.ok and any(i.code == "POST_PROSE_ORACLE_FAILED" for i in rep_oracle.issues)
