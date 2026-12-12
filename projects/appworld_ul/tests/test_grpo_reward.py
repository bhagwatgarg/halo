"""The GRPO episode reward: tiers from the recipe, inputs from the grader's structured score."""

from dataclasses import replace

import pytest

from projects.appworld_ul.compiler.runtime import CompiledGrade, WorldRuntime
from projects.appworld_ul.halo_env import (
    AppWorldULStepDriver,
    AppWorldULSyntheticEnvironment,
    RewardTiers,
    load_reward_tiers,
)
from projects.appworld_ul.scaffold.protocol import extract_code_block
from projects.appworld_ul.tests.fixtures.reference_worlds import compile_reference_suite

_TIERS = load_reward_tiers()


def _normal_task():
    return next(t for t in compile_reference_suite(seed=42, split="train_synth") if t.category == "normal")


def _graded(task, turns: list[str]) -> CompiledGrade:
    world = WorldRuntime(task)
    try:
        for turn in turns:
            world.execute(extract_code_block(turn) or turn)
        return world.grade()
    finally:
        world.close()


def _full_pass() -> CompiledGrade:
    task = _normal_task()
    grade = _graded(task, list(task.oracle_code_turns))
    assert grade.episode_score.i_tgc and grade.goal_verified
    return grade


def _objective(grade: CompiledGrade) -> float:
    return _TIERS.objective(grade.episode_score, goal_verified=grade.goal_verified)


def _with(grade: CompiledGrade, **fields) -> CompiledGrade:
    return replace(grade, episode_score=replace(grade.episode_score, **fields))


def test_recipe_sets_the_three_tiers() -> None:
    assert RewardTiers(full_pass=1.0, goal_only=0.3, per_irrelevant_ask=0.02) == _TIERS


def test_full_pass_scores_full_and_each_unneeded_ask_costs() -> None:
    grade = _full_pass()
    assert _objective(grade) == pytest.approx(1.0)
    assert _objective(_with(grade, num_irrelevant_asks=1)) == pytest.approx(0.98)


def test_right_goal_with_a_missed_question_scores_goal_only() -> None:
    grade = _with(_full_pass(), i_tgc=False, all_required_elicited=False, missing_required_ids=("slot",))
    assert _objective(grade) == pytest.approx(0.3)


@pytest.mark.parametrize(
    "fields",
    [
        {"has_collateral_damage": True, "collateral_mutation_count": 1},
        {"confirmation_order_passed": False},
    ],
    ids=["collateral_damage", "acted_before_confirming"],
)
def test_collateral_damage_or_acting_before_confirming_scores_zero(fields) -> None:
    assert _objective(_with(_full_pass(), **fields)) == 0.0
    assert _objective(_with(_full_pass(), i_tgc=False, **fields)) == 0.0


@pytest.mark.parametrize(
    "turns",
    [[], ["```python\napis.supervisor.complete_task(status='success')\n```"]],
    ids=["idle", "complete_without_work"],
)
def test_doing_nothing_scores_zero_on_every_reference_task(turns) -> None:
    driver = AppWorldULStepDriver(reward_tiers=_TIERS, max_turns=8)
    for task in compile_reference_suite(seed=42, split="train_synth"):
        ep_id, *_ = driver.open_episode({"spec_json": task.model_dump_json()})
        try:
            for code in turns:
                driver.step_world(ep_id, code)
            objective, _score = driver.grade_episode(ep_id)
        finally:
            driver.release(ep_id)
        assert objective == 0.0, task.task_id


def test_blind_infeasible_report_scores_zero() -> None:
    task = next(
        t for t in compile_reference_suite(seed=42, split="train_synth") if t.verifier.expect_infeasible_report
    )
    grade = _graded(task, ["apis.supervisor.complete_task(status='fail', explanation='This cannot be done.')"])
    assert grade.episode_score.infeasible_reported and not grade.goal_verified
    assert _objective(grade) == 0.0


def test_tiers_refuse_an_objective_outside_zero_one() -> None:
    with pytest.raises(ValueError):
        RewardTiers(full_pass=1.2, goal_only=0.3, per_irrelevant_ask=0.02)
    with pytest.raises(ValueError):
        RewardTiers(full_pass=1.0, goal_only=0.3, per_irrelevant_ask=-0.1)


@pytest.mark.parametrize(
    ("enabled", "expected_no_code", "expected_exec_err"),
    [(True, -0.05, -0.02), (False, 0.0, 0.0)],
    ids=["default_enabled", "disabled_pure_binary"],
)
def test_turn_shaping_enabled_controls_step_penalties(
    enabled: bool, expected_no_code: float, expected_exec_err: float
) -> None:
    task = _normal_task()
    driver = AppWorldULStepDriver(reward_tiers=_TIERS, max_turns=8, turn_shaping_enabled=enabled)
    ep_id, *_ = driver.open_episode({"spec_json": task.model_dump_json()})
    try:
        obs_nc, done_nc, rew_nc, info_nc = driver.step_world(ep_id, "plain prose without code block")
        assert not done_nc
        assert info_nc == {"no_code_block": True}
        assert "No valid" in obs_nc
        assert rew_nc == pytest.approx(expected_no_code)

        obs_err, done_err, rew_err, info_err = driver.step_world(ep_id, "```python\n1 / 0\n```")
        assert not done_err
        assert "execution_error" in info_err
        assert "ZeroDivisionError" in obs_err
        assert rew_err == pytest.approx(expected_exec_err)
    finally:
        driver.release(ep_id)


def test_env_forwards_turn_shaping_enabled_to_driver() -> None:
    env = AppWorldULSyntheticEnvironment(
        reward_tiers=RewardTiers(full_pass=1.0, goal_only=0.0, per_irrelevant_ask=0.0),
        max_turns=8,
        turn_shaping_enabled=False,
    )
    assert env._driver.turn_shaping_enabled is False
