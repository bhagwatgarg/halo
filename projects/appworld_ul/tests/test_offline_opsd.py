"""Tests for Offline Multi-turn OPSD dataset builder, Modal entrypoint wiring, and config schema."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from projects.appworld_ul.appworld_ul.perturbations import RealAppWorldOverlay
from projects.appworld_ul.compiler.runtime import export_arrow_jsonl
from projects.appworld_ul.scripts import build_offline_opsd_rows, modal_train_and_eval
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite
from projects.appworld_ul.tests.test_sft_modal_pipeline import (
    _HF_TRAINING_ARGS_FIELDS,
    _TRL_MODEL_CONFIG_FIELDS,
    _TRL_SFT_CONFIG_FIELDS,
    _halo_config_fields,
)
from projects.appworld_ul.user_sim.knowledge import ConfirmationRule, InfeasibilitySpec, KnowledgeItem

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIGS_DIR = _REPO_ROOT / "projects/appworld_ul/configs"
_PROMPT = [{"role": "system", "content": "agent"}, {"role": "user", "content": "handle my request"}]


def _make_attempt(
    task_id: str,
    attempt: int,
    *,
    category: str = "underspecified",
    full_pass: bool = False,
    reward: float = 0.0,
    turns: list[tuple[str, str]] | None = None,
    trailing_user: str | None = None,
    errored: bool = False,
) -> dict[str, Any]:
    if errored:
        messages = None
    else:
        messages = list(_PROMPT)
        for idx, (asst, obs) in enumerate(turns or [("step 1", "Observation: ok")]):
            messages.append({"role": "assistant", "content": asst})
            if idx < len(turns or [("step 1", "Observation: ok")]) - 1 or trailing_user is not None:
                messages.append({"role": "user", "content": obs})
        if trailing_user is not None:
            messages[-1] = {"role": "user", "content": trailing_user}
    return {
        "task_id": task_id,
        "category": category,
        "attempt": attempt,
        "full_pass": full_pass,
        "reward": reward,
        "messages": messages,
        "error": "boom" if errored else None,
    }


def test_build_privileged_hint_covers_all_task_types_and_never_leaks_oracle_code() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    by_cat = {}
    for t in tasks:
        by_cat.setdefault(t.category, t)

    # Normal task: zero-ask reminder, no strict_contract block when strict_contract=False.
    normal_task = by_cat["normal"]
    normal_hint = build_offline_opsd_rows.build_privileged_hint(normal_task)
    assert "zero" in normal_hint.lower() or "do not ask" in normal_hint.lower()
    assert "access_token" not in normal_hint

    # Underspecified task: grounded in k_allowed without leaking oracle code.
    oracle_sentinel = "ORACLE_SECRET_LITERAL_998877"
    under_task = by_cat["underspecified"].model_copy(
        update={
            "oracle_code_turns": (f"x = '{oracle_sentinel}'\napis.supervisor.complete_task(status='success')",),
            "world_ir": by_cat["underspecified"].world_ir.model_copy(update={"strict_contract": True}),
        }
    )
    under_hint = build_offline_opsd_rows.build_privileged_hint(under_task)
    assert oracle_sentinel not in under_hint
    assert "complete_task(status='success')" not in under_hint
    assert all(kp.answer not in under_hint for kp in under_task.k_allowed)
    assert any(kp.question.rstrip("?") in under_hint for kp in under_task.k_allowed)
    assert "apis.supervisor.ask_user" in under_hint
    assert "login()['access_token']" in under_hint
    assert "show_api_doc" in under_hint
    assert "page_limit" in under_hint
    assert "never stop at page 0" in under_hint.lower()
    assert "opaque" in under_hint.lower()

    # Confirmation & compositional tasks: mention confirmation and causal order when present.
    for cat in ("confirmation", "compositional"):
        if cat in by_cat:
            hint = build_offline_opsd_rows.build_privileged_hint(by_cat[cat])
            assert "confirm" in hint.lower()

    # Refuse-infeasible task (expect_infeasible_report=True): inspect first, zero mutations, report infeasible.
    refuse_task = next(t for t in tasks if t.verifier.expect_infeasible_report)
    infeas_hint = build_offline_opsd_rows.build_privileged_hint(refuse_task)
    assert "infeasible" in infeas_hint.lower()
    assert "zero mutation" in infeas_hint.lower() or "no mutation" in infeas_hint.lower()

    # RealAppWorldOverlay support (with confirmation order & infeasibility reason).
    overlay = RealAppWorldOverlay(
        task_id="aw_ov_1",
        base_task_id="base_1",
        split="train",
        scenario_id="sc_1",
        category="compositional",
        target_rounds=2,
        perturbation_types=("U1_missing_slot", "C4_user_decline_abort"),
        perturbed_prompt="Send the payment after checking balance.",
        hidden_knowledge=(
            KnowledgeItem(
                item_id="k1",
                question_topic="recipient name",
                answer="Send it to Alex.",
                match_keywords=("recipient",),
            ),
        ),
        confirmation_rules=(
            ConfirmationRule(
                rule_id="c1",
                app="venmo",
                endpoint_pattern="create_transaction",
                policy_text="Confirm transfer when balance is low.",
                confirmation_keywords=("confirm",),
                user_decision="deny",
                answer="No, cancel the transfer.",
                required_evidence_tokens=("$12.00",),
                depends_on_id="k1",
            ),
        ),
        prohibited_questions=(),
        infeasibility_spec=InfeasibilitySpec(
            reason_code="user_declined_confirmation",
            reason_description="User declined the Venmo transfer after checking balance ($12.00).",
            injected_constraint="Declined",
            required_explanation_keywords=("cancel", "declined"),
        ),
        user_persona={},
    )
    ov_hint = build_offline_opsd_rows.build_privileged_hint(overlay.to_jsonl_dict())
    assert "Send it to Alex." not in ov_hint
    assert "recipient name" in ov_hint
    assert "apis.supervisor.ask_user" in ov_hint
    assert "order" in ov_hint.lower()
    assert "infeasible" in ov_hint.lower()
    assert "declined" in ov_hint.lower()


def test_build_privileged_hint_never_leaks_answers_or_approval_on_compiled_and_overlay() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")

    # Normal read-only task still includes its computed expected_answer.
    normal_qa = next(t for t in tasks if t.category == "normal" and t.verifier.expected_answer is not None)
    normal_qa_hint = build_offline_opsd_rows.build_privileged_hint(normal_qa)
    assert f"Expected final answer value: {normal_qa.verifier.expected_answer}." in normal_qa_hint

    # Underspecified, confirmation, and compositional tasks never leak kp.answer or 'user will approve'.
    checked = 0
    for task in tasks:
        if task.category not in ("underspecified", "confirmation", "compositional"):
            continue
        checked += 1
        hint = build_offline_opsd_rows.build_privileged_hint(task)
        assert "user will approve" not in hint.lower()
        for kp in task.k_allowed:
            assert kp.answer not in hint, f"Leaked answer for {task.task_id}: {kp.answer!r}"
        if any(not kp.is_confirmation for kp in task.k_allowed):
            assert "MUST call apis.supervisor.ask_user(...)" in hint
            assert "BEFORE acting or mutating" in hint
            assert "Expected final answer value:" not in hint
        if any(kp.is_confirmation and kp.user_decision != "deny" for kp in task.k_allowed):
            assert "MUST call apis.supervisor.ask_user(...) to confirm BEFORE ANY mutation" in hint
            assert "zero mutations before user confirms" in hint
    assert checked >= 3

    # Overlay with approve confirmation never leaks elicitation answer or 'user will approve'.
    approve_overlay = RealAppWorldOverlay(
        task_id="aw_ov_approve",
        base_task_id="base_2",
        split="train",
        scenario_id="sc_2",
        category="compositional",
        target_rounds=2,
        perturbation_types=("U1_missing_slot", "C1_conditional_trigger"),
        perturbed_prompt="Transfer the requested amount after verifying.",
        hidden_knowledge=(
            KnowledgeItem(
                item_id="k1",
                question_topic="transfer amount",
                answer="Send $42.50.",
                match_keywords=("amount",),
            ),
        ),
        confirmation_rules=(
            ConfirmationRule(
                rule_id="c1",
                app="venmo",
                endpoint_pattern="create_transaction",
                policy_text="Confirm transfer above $25.",
                confirmation_keywords=("confirm",),
                user_decision="approve",
                answer="Yes, go ahead.",
                required_evidence_tokens=("$42.50",),
                depends_on_id="k1",
            ),
        ),
        prohibited_questions=(),
        infeasibility_spec=None,
        user_persona={},
    )
    ov_hint = build_offline_opsd_rows.build_privileged_hint(approve_overlay.to_jsonl_dict())
    assert "Send $42.50." not in ov_hint
    assert "Yes, go ahead." not in ov_hint
    assert "user will approve" not in ov_hint.lower()
    assert "MUST call apis.supervisor.ask_user(...)" in ov_hint
    assert "transfer amount" in ov_hint
    assert "MUST call apis.supervisor.ask_user(...) to confirm BEFORE ANY mutation on venmo" in ov_hint
    assert "zero mutations before user confirms" in ov_hint


def test_build_privileged_hint_grade_diagnosis_modes() -> None:
    task = next(t for t in compile_reference_suite(seed=42, split="train_synth") if t.category == "compositional")
    all_pass = {
        "db_goal_passed": True,
        "all_required_elicited": True,
        "confirmation_order_passed": True,
        "has_collateral_damage": False,
        "false_positive_ask": False,
        "missing_required_ids": [],
    }

    assert "Failure diagnosis:" not in build_offline_opsd_rows.build_privileged_hint(task, rollout_grade=None)
    assert "Failure diagnosis:" not in build_offline_opsd_rows.build_privileged_hint(task, rollout_grade=all_pass)
    assert "Failure diagnosis:" not in build_offline_opsd_rows.build_privileged_hint(
        task, rollout_grade={"i_tgc": 1.0, "episode_score": all_pass}
    )

    # Missed elicitation (via all_required_elicited=False and via non-empty missing_required_ids).
    missed_hint = build_offline_opsd_rows.build_privileged_hint(
        task, rollout_grade={**all_pass, "all_required_elicited": False}
    )
    assert "previous attempt skipped a required ask_user() elicitation" in missed_hint
    missing_ids_hint = build_offline_opsd_rows.build_privileged_hint(
        task, rollout_grade={**all_pass, "missing_required_ids": ["k1"]}
    )
    assert "previous attempt skipped a required ask_user() elicitation" in missing_ids_hint

    # Mutated before confirmation (order violation or collateral damage).
    bad_order_hint = build_offline_opsd_rows.build_privileged_hint(
        task, rollout_grade={**all_pass, "confirmation_order_passed": False}
    )
    assert "previous attempt mutated state before getting confirmation" in bad_order_hint
    collat_hint = build_offline_opsd_rows.build_privileged_hint(
        task, rollout_grade={**all_pass, "has_collateral_damage": True}
    )
    assert "previous attempt mutated state before getting confirmation" in collat_hint

    # False-positive ask on self-contained task.
    fp_hint = build_offline_opsd_rows.build_privileged_hint(
        task, rollout_grade={**all_pass, "false_positive_ask": True}
    )
    assert "previous attempt asked an unnecessary question on a self-contained task" in fp_hint

    # Pure code/DB execution error (nested CompiledGrade.to_dict() shape as in kept_tasks.rollouts.jsonl).
    db_hint = build_offline_opsd_rows.build_privileged_hint(
        task,
        rollout_grade={"i_tgc": 0.0, "goal_verified": False, "episode_score": {**all_pass, "db_goal_passed": False}},
    )
    assert "previous attempt had a code/DB execution error" in db_hint
    assert "do not stop at page 0" in db_hint

    # Multiple simultaneous failures stay crisp (at most 2 diagnosis lines).
    multi_hint = build_offline_opsd_rows.build_privileged_hint(
        task,
        rollout_grade={
            **all_pass,
            "all_required_elicited": False,
            "confirmation_order_passed": False,
            "db_goal_passed": False,
        },
    )
    diag_lines = [line for line in multi_hint.splitlines() if line.startswith("Failure diagnosis:")]
    assert len(diag_lines) == 2


def test_build_privileged_hint_gates_diagnosis_on_task_elicitations_and_confirmations() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    normal_task = next(t for t in tasks if t.category == "normal")
    confirm_task = next(t for t in tasks if t.category == "confirmation")
    under_task = next(t for t in tasks if t.category == "underspecified")

    bad_grade = {
        "i_tgc": 0.0,
        "episode_score": {
            "db_goal_passed": False,
            "all_required_elicited": False,
            "confirmation_order_passed": False,
            "has_collateral_damage": False,
            "false_positive_ask": False,
            "missing_required_ids": [],
        },
    }

    # Normal task has zero elicitations/confirmations: only code/DB execution diagnosis fires (not displaced).
    normal_hint = build_offline_opsd_rows.build_privileged_hint(normal_task, rollout_grade=bad_grade)
    assert "mutated state before getting confirmation" not in normal_hint
    assert "skipped a required ask_user()" not in normal_hint
    assert "previous attempt had a code/DB execution error" in normal_hint

    # Normal task still emits false_positive_ask alongside db_goal_passed=False.
    normal_fp_hint = build_offline_opsd_rows.build_privileged_hint(
        normal_task,
        rollout_grade={"episode_score": {**bad_grade["episode_score"], "false_positive_ask": True}},
    )
    assert "previous attempt asked an unnecessary question on a self-contained task" in normal_fp_hint
    assert "previous attempt had a code/DB execution error" in normal_fp_hint

    # Normal overlay dict with empty hidden_knowledge & confirmation_rules behaves identically.
    normal_overlay = {
        "task_id": "ov_norm",
        "category": "normal",
        "hidden_knowledge": [],
        "confirmation_rules": [],
        "infeasibility_spec": None,
    }
    ov_normal_hint = build_offline_opsd_rows.build_privileged_hint(normal_overlay, rollout_grade=bad_grade)
    assert "mutated state before getting confirmation" not in ov_normal_hint
    assert "skipped a required ask_user()" not in ov_normal_hint
    assert "previous attempt had a code/DB execution error" in ov_normal_hint

    # Confirmation-only task (has_confirmations=True, has_elicitations=False) emits confirmation diagnosis only.
    confirm_hint = build_offline_opsd_rows.build_privileged_hint(confirm_task, rollout_grade=bad_grade)
    assert "mutated state before getting confirmation" in confirm_hint
    assert "skipped a required ask_user()" not in confirm_hint
    assert "previous attempt had a code/DB execution error" in confirm_hint

    # Underspecified-only task (has_elicitations=True, has_confirmations=False) emits elicitation diagnosis only.
    under_hint = build_offline_opsd_rows.build_privileged_hint(under_task, rollout_grade=bad_grade)
    assert "skipped a required ask_user()" in under_hint
    assert "mutated state before getting confirmation" not in under_hint
    assert "previous attempt had a code/DB execution error" in under_hint


def test_build_opsd_rows_wires_rollout_grade_per_attempt() -> None:
    task = next(t for t in compile_reference_suite(seed=42, split="train_synth") if t.category == "underspecified")
    task_map = {task.task_id: task}
    all_pass = {
        "db_goal_passed": True,
        "all_required_elicited": True,
        "confirmation_order_passed": True,
        "has_collateral_damage": False,
        "false_positive_ask": False,
        "missing_required_ids": [],
    }
    rollouts = [
        {
            **_make_attempt(task.task_id, 0, category=task.category, full_pass=False, reward=0.0),
            "grade": {"i_tgc": 0.0, "episode_score": {**all_pass, "all_required_elicited": False}},
        },
        {
            **_make_attempt(task.task_id, 1, category=task.category, full_pass=False, reward=0.0),
            "grade": {"i_tgc": 0.0, "episode_score": {**all_pass, "db_goal_passed": False}},
        },
        {
            **_make_attempt(task.task_id, 2, category=task.category, full_pass=True, reward=1.0),
            "grade": {"i_tgc": 1.0, "episode_score": all_pass},
        },
    ]

    rows, _ = build_offline_opsd_rows.build_rows(rollouts, task_map, mode="mixed")
    assert len(rows) == 3
    assert "previous attempt skipped a required ask_user() elicitation" in rows[0]["answer"]
    assert "code/DB execution error" not in rows[0]["answer"]
    assert "previous attempt had a code/DB execution error" in rows[1]["answer"]
    assert "skipped a required ask_user()" not in rows[1]["answer"]
    assert "Failure diagnosis:" not in rows[2]["answer"]


def test_build_opsd_rows_filtering_modes_all_fail_failed_only_mixed() -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")[:3]
    t0, t1, t2 = tasks[0], tasks[1], tasks[2]
    task_map = {t.task_id: t for t in (t0, t1, t2)}

    rollouts = [
        # t0: 0/2 all_fail
        _make_attempt(t0.task_id, 0, category=t0.category, full_pass=False, reward=0.0),
        _make_attempt(t0.task_id, 1, category=t0.category, full_pass=False, reward=0.25),
        # t1: 1/2 partial
        _make_attempt(t1.task_id, 0, category=t1.category, full_pass=False, reward=0.0),
        _make_attempt(t1.task_id, 1, category=t1.category, full_pass=True, reward=1.0),
        # t2: 2/2 all_pass
        _make_attempt(t2.task_id, 0, category=t2.category, full_pass=True, reward=1.0),
        _make_attempt(t2.task_id, 1, category=t2.category, full_pass=True, reward=1.0),
    ]

    all_fail_rows, _ = build_offline_opsd_rows.build_rows(rollouts, task_map, mode="all_fail")
    assert [(r["task_id"], r["attempt"]) for r in all_fail_rows] == [(t0.task_id, 0), (t0.task_id, 1)]

    failed_only_rows, _ = build_offline_opsd_rows.build_rows(rollouts, task_map, mode="failed_only")
    assert [(r["task_id"], r["attempt"]) for r in failed_only_rows] == [
        (t0.task_id, 0),
        (t0.task_id, 1),
        (t1.task_id, 0),
    ]

    mixed_rows, _ = build_offline_opsd_rows.build_rows(rollouts, task_map, mode="mixed")
    assert len(mixed_rows) == 6
    for row in mixed_rows:
        assert row["messages"][-1]["role"] == "assistant"
        assert isinstance(row["answer"], str) and row["answer"].strip()
        assert row["assistant_turns"] >= 1
        assert row["total_chars"] > 0


def test_build_opsd_rows_trims_trailing_turns_and_caps_max_turns_and_max_chars() -> None:
    task = compile_reference_suite(seed=42, split="train_synth")[0]
    task_map = {task.task_id: task}
    four_turns = [
        ("turn 1 code", "obs 1"),
        ("turn 2 code", "obs 2"),
        ("turn 3 code", "obs 3"),
        ("turn 4 code", "obs 4"),
    ]
    rollouts = [
        _make_attempt(
            task.task_id,
            0,
            category=task.category,
            full_pass=False,
            turns=four_turns,
            trailing_user="Observation: [Task completed: status=fail]",
        ),
        _make_attempt(task.task_id, 1, category=task.category, full_pass=False, errored=True),
    ]

    rows, stats = build_offline_opsd_rows.build_rows(rollouts, task_map, mode="failed_only", max_turns=2)
    assert len(rows) == 1
    assert rows[0]["assistant_turns"] == 2
    assert rows[0]["messages"][-1] == {"role": "assistant", "content": "turn 2 code"}
    assert stats["errored_attempts"] == 1
    assert stats["trimmed_for_max_turns"] == 1

    # max_chars trims trailing turns until under cap; drops if even turn 1 exceeds cap.
    turn1_chars = sum(len(m["content"]) for m in [*_PROMPT, {"role": "assistant", "content": "turn 1 code"}])
    capped_rows, cap_stats = build_offline_opsd_rows.build_rows(
        rollouts[:1], task_map, mode="failed_only", max_chars=turn1_chars + 5
    )
    assert len(capped_rows) == 1
    assert capped_rows[0]["assistant_turns"] == 1
    assert capped_rows[0]["total_chars"] <= turn1_chars + 5
    assert cap_stats["trimmed_for_max_chars"] == 1

    dropped_rows, drop_stats = build_offline_opsd_rows.build_rows(
        rollouts[:1], task_map, mode="failed_only", max_chars=10
    )
    assert dropped_rows == []
    assert drop_stats["dropped_over_max_chars"] == 1


def test_build_opsd_rows_cli_category_filters_and_arrow_tasks(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    tasks = compile_reference_suite(seed=42, split="train_synth")
    tasks_path = export_arrow_jsonl(tasks, tmp_path / "tasks.jsonl", include_oracle=False)
    rollouts = [_make_attempt(t.task_id, 0, category=t.category, full_pass=False, reward=0.0) for t in tasks]
    rollouts_path = tmp_path / "rollouts.jsonl"
    rollouts_path.write_text("".join(json.dumps(r) + "\n" for r in rollouts), encoding="utf-8")
    out_path = tmp_path / "opsd_rows.jsonl"

    rc = build_offline_opsd_rows.main(
        [
            "--rollouts",
            str(rollouts_path),
            "--tasks",
            str(tasks_path),
            "--output",
            str(out_path),
            "--mode",
            "all_fail",
            "--exclude-categories",
            "normal",
            "--max-turns",
            "6",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out.strip())
    emitted = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert summary["rows"] == len(emitted) > 0
    assert all(row["category"] != "normal" for row in emitted)
    assert all(row["answer"].strip() for row in emitted)


def test_opsd_v3_1_instruct_config_schema_and_invariants(tmp_path: Path) -> None:
    cfg_path = _CONFIGS_DIR / "opsd_v3_1_instruct.yaml"
    assert cfg_path.is_file()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)

    dc_fields = _halo_config_fields()
    allowed = (
        dc_fields["SelfDistillScriptArguments"]
        | dc_fields["ModelArguments"]
        | dc_fields["ParallelismArguments"]
        | _HF_TRAINING_ARGS_FIELDS
        | _TRL_MODEL_CONFIG_FIELDS
        | _TRL_SFT_CONFIG_FIELDS
    )
    unknown = set(cfg) - allowed
    assert not unknown, f"Undeclared Self-Distillation YAML keys: {sorted(unknown)}"

    assert cfg["hint_turn"] == "first"
    assert cfg["sft_loss_coef"] == 0.0
    assert cfg["sdpg_beta_warmup_steps"] == 0
    assert cfg["use_chunked_distillation_loss"] is True
    assert cfg["train_on_completions_only"] is True
    assert cfg["assistant_message_template"] == "[/INST]"
    assert cfg["bf16"] is True
    assert cfg["use_liger_kernel"] is False
    assert cfg["use_peft"] is True
    assert cfg["use_rslora"] is True
    assert 1.0e-6 <= float(cfg["learning_rate"]) <= 1.0e-5
    assert cfg["report_to"] == "none"
    assert cfg.get("packing", False) is False
    assert cfg.get("padding_free", False) is False
    assert "eval_packing" not in cfg
    assert "{answer}" in cfg["sdpg_hint_template"]

    # Runtime YAML materialization supports Modal CLI overrides cleanly.
    runtime_path = modal_train_and_eval.write_runtime_sft_yaml(
        cfg_path,
        tmp_path / "opsd_runtime.yaml",
        dataset_paths=["/mnt/halo/datasets/appworld_ul/opsd_offline/rows.jsonl"],
        output_dir="/mnt/halo/runs/opsd_smoke",
        model_path="/mnt/halo/checkpoints/appworld-v3-1-instruct-a-105-merged",
        learning_rate=3.0e-6,
        overrides={"max_steps": 5, "save_strategy": "no"},
    )
    loaded = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    assert loaded["hint_turn"] == "first"
    assert loaded["learning_rate"] == pytest.approx(3.0e-6)
    assert loaded["max_steps"] == 5
    assert loaded["save_strategy"] == "no"


def test_modal_train_opsd_offline_entrypoint_contract() -> None:
    src_path = _REPO_ROOT / "projects/appworld_ul/scripts/modal_train_and_eval.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    fn_defs = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "train_opsd_offline" in fn_defs, "train_opsd_offline Modal function missing"
    opsd_fn = fn_defs["train_opsd_offline"]
    arg_names = {a.arg for a in opsd_fn.args.args}
    for required_arg in (
        "dataset_remote",
        "config_remote",
        "output_dir",
        "learning_rate",
        "max_steps",
        "save_strategy",
        "save_steps",
        "base_model_dir",
    ):
        assert required_arg in arg_names, f"train_opsd_offline missing parameter {required_arg!r}"

    fn_src = ast.get_source_segment(src, opsd_fn) or ""
    assert "scripts/training/distillation/self_distill.py" in fn_src
    assert 'action == "train_opsd_offline"' in src
    assert 'APP_NAME = os.environ.get("APPWORLD_MODAL_APP_NAME"' in src


class _WhitespaceChatTokenizer:
    """Minimal chat tokenizer (1 token per whitespace-separated word) for deterministic teacher-length tests."""

    bos_token = "<s>"
    bos_token_id = 1

    def apply_chat_template(
        self, messages: list[dict[str, Any]], *, tokenize: bool = False, add_generation_prompt: bool = False
    ) -> str:
        assert not tokenize and not add_generation_prompt
        parts = ["<s>"]
        for m in messages:
            parts.append(f"<{m['role']}> {m['content']} </{m['role']}>")
        return " ".join(parts)

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
        tokens = text.split()
        ids = [1] if (add_special_tokens and not text) else [i + 2 for i in range(len(tokens))]
        if add_special_tokens and text:
            ids = [1, *ids]
        return {"input_ids": ids}


def test_build_opsd_rows_max_tokens_exact_tokenizer_trims_and_drops() -> None:
    task = compile_reference_suite(seed=42, split="train_synth")[0]
    task_map = {task.task_id: task}
    tok = _WhitespaceChatTokenizer()
    three_turns = [
        (" ".join(["a1"] * 10), " ".join(["o1"] * 10)),
        (" ".join(["a2"] * 10), " ".join(["o2"] * 10)),
        (" ".join(["a3"] * 10), " ".join(["o3"] * 10)),
    ]
    rollouts = [_make_attempt(task.task_id, 0, category=task.category, full_pass=False, turns=three_turns)]

    # Measure Turn-1 + Turn-2 teacher length (including hint) so cap allows 2 turns but not 3.
    hint = build_offline_opsd_rows.build_privileged_hint(task)
    two_turn_msgs = [
        *_PROMPT,
        {"role": "assistant", "content": three_turns[0][0]},
        {"role": "user", "content": three_turns[0][1]},
        {"role": "assistant", "content": three_turns[1][0]},
    ]
    two_turn_tokens = build_offline_opsd_rows.count_teacher_tokens(two_turn_msgs, hint, tokenizer=tok)
    one_turn_msgs = [*_PROMPT, {"role": "assistant", "content": three_turns[0][0]}]
    one_turn_tokens = build_offline_opsd_rows.count_teacher_tokens(one_turn_msgs, hint, tokenizer=tok)

    rows, stats = build_offline_opsd_rows.build_rows(
        rollouts, task_map, mode="failed_only", max_tokens=two_turn_tokens, tokenizer=tok
    )
    assert len(rows) == 1
    assert rows[0]["assistant_turns"] == 2
    assert [m["role"] for m in rows[0]["messages"]] == ["system", "user", "assistant", "user", "assistant"]
    assert rows[0]["teacher_tokens"] <= two_turn_tokens
    assert stats["trimmed_for_max_tokens"] == 1
    assert stats["dropped_over_max_tokens"] == 0

    # If even Turn 1 + privileged hint exceeds max_tokens, drop the row.
    dropped, drop_stats = build_offline_opsd_rows.build_rows(
        rollouts, task_map, mode="failed_only", max_tokens=one_turn_tokens - 1, tokenizer=tok
    )
    assert dropped == []
    assert drop_stats["dropped_over_max_tokens"] == 1
    assert drop_stats["trimmed_for_max_tokens"] == 0


def test_build_opsd_rows_max_tokens_conservative_fallback_includes_hint_overhead() -> None:
    task = compile_reference_suite(seed=42, split="train_synth")[0]
    task_map = {task.task_id: task}
    turns = [
        ("x" * 200, "o" * 200),
        ("y" * 200, "p" * 200),
        ("z" * 200, "q" * 200),
    ]
    rollouts = [_make_attempt(task.task_id, 0, category=task.category, full_pass=False, turns=turns)]

    # CLI defaults: --max-tokens=24576, --tokenizer=None
    parsed = build_offline_opsd_rows.parse_args(["--rollouts", "r.jsonl", "--tasks", "t.jsonl", "--output", "o.jsonl"])
    assert parsed.max_tokens == 24576
    assert parsed.tokenizer is None

    hint = build_offline_opsd_rows.build_privileged_hint(task)
    turn1_msgs = [*_PROMPT, {"role": "assistant", "content": turns[0][0]}]
    turn1_est = build_offline_opsd_rows.count_teacher_tokens(turn1_msgs, hint, tokenizer=None)
    # Estimate must include privileged hint overhead (strictly larger than student-only chars / 2.2).
    student_only_est = sum(len(m["content"]) for m in turn1_msgs) / 2.2
    assert turn1_est > student_only_est

    # Cap at turn1_est trims 3-turn trajectory cleanly down to 1 assistant turn.
    rows, stats = build_offline_opsd_rows.build_rows(
        rollouts, task_map, mode="failed_only", max_tokens=turn1_est, tokenizer=None
    )
    assert len(rows) == 1
    assert rows[0]["assistant_turns"] == 1
    assert rows[0]["messages"][-1]["role"] == "assistant"
    assert stats["trimmed_for_max_tokens"] == 1

    # Cap below turn1_est drops the row.
    dropped, drop_stats = build_offline_opsd_rows.build_rows(
        rollouts, task_map, mode="failed_only", max_tokens=turn1_est - 1, tokenizer=None
    )
    assert dropped == []
    assert drop_stats["dropped_over_max_tokens"] == 1


def test_ensure_merged_adapter_reuses_verifies_and_merges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    merged_dir = tmp_path / "merged"
    calls: list[dict[str, str]] = []
    committed: list[bool] = []

    def fake_merge(*, adapter_dir: str, output_dir: str, base_model_dir: str = "", dtype: str = "bfloat16"):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "config.json").write_text("{}", encoding="utf-8")
        calls.append({"adapter_dir": adapter_dir, "output_dir": output_dir, "base_model_dir": base_model_dir})
        return {"adapter_dir": adapter_dir, "output_dir": output_dir}

    monkeypatch.setattr(modal_train_and_eval, "_merge_adapter_and_preserve_mistral_files", fake_merge)

    # First call merges and records MERGED_FROM_FILE + commits.
    res = modal_train_and_eval._ensure_merged_adapter(
        start_adapter="/mnt/halo/runs/a1",
        merged_dir=str(merged_dir),
        base_model_dir="/mnt/halo/base",
        on_merged=lambda: committed.append(True),
    )
    assert res is not None and len(calls) == 1 and committed == [True]
    assert (merged_dir / modal_train_and_eval.MERGED_FROM_FILE).read_text(
        encoding="utf-8"
    ).strip() == "/mnt/halo/runs/a1"

    # Second call with same adapter reuses without re-merging.
    reuse = modal_train_and_eval._ensure_merged_adapter(
        start_adapter="/mnt/halo/runs/a1",
        merged_dir=str(merged_dir),
        on_merged=lambda: committed.append(True),
    )
    assert reuse is None and len(calls) == 1 and committed == [True]

    # Call with different adapter raises ValueError.
    with pytest.raises(ValueError, match="merges /mnt/halo/runs/a1, not /mnt/halo/runs/a2"):
        modal_train_and_eval._ensure_merged_adapter(
            start_adapter="/mnt/halo/runs/a2",
            merged_dir=str(merged_dir),
        )
