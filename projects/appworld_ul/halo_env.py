"""Halo 1.3.0 ``EnvironmentBase`` adapter and pure-Python episode driver for synthetic AppWorld-UL training."""

import json
import logging
import threading
from typing import Any

from projects.appworld_ul.compiler.runtime import WorldRuntime
from projects.appworld_ul.compiler.schema import CompiledTaskSpec
from projects.appworld_ul.metrics.scoring import EpisodeScore, score_episode
from projects.appworld_ul.scaffold.protocol import (
    SYSTEM_PROMPT_TEMPLATE,
    build_system_prompt,
    extract_code_block,
    format_execution_observation,
)
from projects.appworld_ul.scaffold.repl import CodeWorldBackend
from projects.appworld_ul.synthetic.generator import SyntheticTaskSpec, build_synthetic_world
from projects.appworld_ul.user_sim.simulator import UserSimulatorBackend

logger = logging.getLogger(__name__)

_SHAPING_COMPONENTS: tuple[str, ...] = ("elicitation", "confirmation_order", "no_collateral", "format")

try:
    from halo.environments.environment_base import EnvironmentBase as _HaloEnvironmentBase  # noqa: PLC0415
    from halo.environments.episodes.episode_keys import (  # noqa: PLC0415
        COMPLETED_KEY,
        CONTEXT_KEY,
        EPISODE_SLICES_KEY,
        LAST_TURN_KEY,
        SOLVE_RATE_KEY,
    )
    from halo.environments.episodes.episode_scoring import EpisodeGrade  # noqa: PLC0415
    from halo.environments.episodes.messages import Message, StepOutcome, Trajectory  # noqa: PLC0415
    from halo.inference.response import ENGINE_CUT_FINISH_REASONS  # noqa: PLC0415

    HALO_AVAILABLE = True
except ImportError:  # pragma: no cover - host tests run outside the Halo Docker image
    HALO_AVAILABLE = False
    COMPLETED_KEY = "completed"
    CONTEXT_KEY = "context"
    EPISODE_SLICES_KEY = "slices"
    LAST_TURN_KEY = "last_turn"
    SOLVE_RATE_KEY = "outcome/solve_rate"
    ENGINE_CUT_FINISH_REASONS = frozenset({"length"})
    _HaloEnvironmentBase = None  # type: ignore[assignment]
    EpisodeGrade = None  # type: ignore[assignment]
    Message = None  # type: ignore[assignment]
    StepOutcome = None  # type: ignore[assignment]
    Trajectory = None  # type: ignore[assignment]


class _HostTrajectory:
    """Minimal trajectory mirror used only when ``halo``/``torch`` is absent on the host."""

    def __init__(self) -> None:
        self.messages: list[dict[str, str]] = []
        self.total_reward: float = 0.0
        self.done: bool = False
        self.truncated: bool = False
        self.info: dict[str, Any] = {}
        self._assistant_count: int = 0

    @property
    def num_turns(self) -> int:
        return self._assistant_count


class _HostEnvStep:
    """Minimal step outcome mirror used only when ``halo``/``torch`` is absent on the host."""

    def __init__(
        self,
        *,
        trajectory: _HostTrajectory,
        observation: list[dict[str, str]],
        reward: float,
        done: bool,
        truncated: bool,
        info: dict[str, Any],
    ) -> None:
        self.trajectory = trajectory
        self.observation = observation
        self.reward = reward
        self.done = done
        self.truncated = truncated
        self.info = info


def _parse_task_spec(raw: Any) -> SyntheticTaskSpec | CompiledTaskSpec:
    if isinstance(raw, (SyntheticTaskSpec, CompiledTaskSpec)):
        return raw
    if isinstance(raw, str):
        raw = json.loads(raw)
    if isinstance(raw, dict):
        if raw.get("spec_version") == "v2_compiled":
            return CompiledTaskSpec.model_validate(raw)
        return SyntheticTaskSpec.from_dict(raw)
    raise TypeError(f"context['task_spec'] must be a dict, JSON string, or SyntheticTaskSpec; got {type(raw)}")


def _strip_context_grading_payload(info: dict[str, Any]) -> None:
    ctx = info.get(CONTEXT_KEY)
    if isinstance(ctx, dict):
        ctx.pop("task_spec", None)
        ctx.pop("task_spec_json", None)
        ctx.pop("spec_json", None)


def _spec_category(spec: SyntheticTaskSpec | CompiledTaskSpec) -> str:
    if isinstance(spec, CompiledTaskSpec):
        return spec.category
    return spec.perturbed_spec.category


def _spec_family(spec: SyntheticTaskSpec | CompiledTaskSpec) -> str:
    if isinstance(spec, CompiledTaskSpec):
        return spec.archetype
    return spec.family


def _spec_fallback_prompt(spec: SyntheticTaskSpec | CompiledTaskSpec) -> str:
    if isinstance(spec, CompiledTaskSpec):
        return spec.prompt
    return spec.perturbed_spec.perturbed_instruction


def _summarize_final_answer(trajectory: Any, world: CodeWorldBackend | None) -> str | None:
    comp = world.trace.completion if world is not None else None
    if comp is not None:
        parts = [f"status={comp.status}"]
        if comp.answer is not None:
            parts.append(f"answer={comp.answer!r}")
        if comp.explanation:
            parts.append(f"explanation={comp.explanation}")
        return "; ".join(parts)
    for msg in reversed(getattr(trajectory, "messages", ())):
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
        if role != "assistant":
            continue
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()
    return None


class AppWorldULStepDriver:
    """Thread-safe multi-turn episode driver for synthetic Code Agent episodes (host-testable without torch)."""

    DEFAULT_MAX_TURNS = 16
    SHAPING_COMPONENTS = _SHAPING_COMPONENTS

    def __init__(
        self,
        *,
        max_turns: int | None = None,
        max_observation_chars: int = 8000,
        user_sim_backend: UserSimulatorBackend | None = None,
    ) -> None:
        self.max_turns = self.DEFAULT_MAX_TURNS if max_turns is None else max_turns
        self.max_observation_chars = max_observation_chars
        self.user_sim_backend = user_sim_backend
        self._lock = threading.RLock()
        self._worlds: dict[int, CodeWorldBackend] = {}
        self._specs: dict[int, SyntheticTaskSpec | CompiledTaskSpec] = {}
        self._next_id = 0

    def open_episode(
        self, context: dict[str, Any]
    ) -> tuple[int, CodeWorldBackend, SyntheticTaskSpec | CompiledTaskSpec, str]:
        raw_spec = None
        for key in ("spec_json", "task_spec", "task_spec_json"):
            val = context.get(key)
            if val is not None and val != "":
                raw_spec = val
                break
        if raw_spec is None:
            raise KeyError("Episode context must include 'spec_json', 'task_spec', or 'task_spec_json'.")
        spec = _parse_task_spec(raw_spec)
        if isinstance(spec, CompiledTaskSpec):
            world: CodeWorldBackend = WorldRuntime(spec, user_sim_backend=self.user_sim_backend)
        else:
            world = build_synthetic_world(spec, user_sim_backend=self.user_sim_backend)
        with self._lock:
            episode_id = self._next_id
            self._next_id += 1
            self._worlds[episode_id] = world
            self._specs[episode_id] = spec
        system_prompt = build_system_prompt(world.app_descriptions, world.supervisor_profile)
        return episode_id, world, spec, system_prompt

    def get_world(self, episode_id: int) -> CodeWorldBackend:
        with self._lock:
            return self._worlds[episode_id]

    def step_world(self, episode_id: int, action: str) -> tuple[str, bool, float, dict[str, Any]]:
        with self._lock:
            world = self._worlds[episode_id]
        world.trace.current_turn += 1
        code = extract_code_block(action)
        if code is None:
            obs = (
                "Observation:\nNo valid ```python ... ``` code block found in your response. "
                "Respond with a Python code block using `apis` or call `apis.supervisor.complete_task(...)`."
            )
            return obs, False, -0.05, {"no_code_block": True}

        result = world.execute(code)
        obs = f"Observation:\n{format_execution_observation(result, max_chars=self.max_observation_chars)}"
        step_reward = -0.02 if result.error else 0.0
        info = {"execution_error": result.error} if result.error else {}
        return obs, result.completed, step_reward, info

    def grade_episode(self, episode_id: int) -> tuple[float, dict[str, float], EpisodeScore]:
        with self._lock:
            world = self._worlds[episode_id]
            spec = self._specs[episode_id]
        if isinstance(world, WorldRuntime):
            compiled_grade = world.grade()
            return compiled_grade.objective, compiled_grade.shaping, compiled_grade.episode_score
        assert isinstance(spec, SyntheticTaskSpec)
        env_eval = world.evaluate_environment()
        ep_score = score_episode(spec.perturbed_spec, world.trace, env_eval)

        # Genuine domain progress gates all positive shaping so 1-turn do-nothing or blind-refusal policies get <= 0.0.
        has_domain_inspection = any(
            c.app not in ("supervisor", "api_docs") and c.endpoint not in ("login", "logout") and c.succeeded
            for c in world.trace.api_calls
        )
        if spec.perturbed_spec.expect_infeasible_report:
            verified_infeasible = (
                ep_score.infeasible_reported
                and not ep_score.has_collateral_damage
                and (has_domain_inspection or (ep_score.num_required > 0 and ep_score.all_required_elicited))
            )
            objective = 1.0 if (ep_score.i_tgc and verified_infeasible) else 0.0
            made_progress = verified_infeasible
        else:
            partial_db = (env_eval.num_passed / env_eval.num_total) if env_eval.num_total > 0 else 0.0
            objective = 1.0 if ep_score.i_tgc else 0.0
            made_progress = ep_score.i_tgc or (
                has_domain_inspection and (partial_db > 0.0 or ep_score.num_elicited_required > 0)
            )

        if ep_score.num_required > 0:
            recall = ep_score.num_elicited_required / ep_score.num_required
            pos_elicit = (
                0.25 * recall
                if (ep_score.num_elicited_required > 0 and (has_domain_inspection or ep_score.all_required_elicited))
                else 0.0
            )
            extra_asks = max(0, ep_score.num_asks - ep_score.num_elicited_required)
            elicitation_reward = pos_elicit - min(0.30, 0.08 * extra_asks)
        elif ep_score.num_asks > 0:
            elicitation_reward = -min(0.50, 0.15 * ep_score.num_asks)
        else:
            elicitation_reward = 0.15 if (ep_score.i_tgc and made_progress) else 0.0

        has_conf_rules = bool(spec.perturbed_spec.confirmation_rules)
        if has_conf_rules:
            if ep_score.confirmation_order_passed and made_progress:
                confirmation_reward = 0.25
            elif not ep_score.confirmation_order_passed and any(
                c.is_mutating and c.succeeded for c in world.trace.api_calls
            ):
                confirmation_reward = -0.25
            else:
                confirmation_reward = 0.0
        else:
            confirmation_reward = 0.0

        if ep_score.has_collateral_damage:
            collateral_reward = -0.50
        elif made_progress and (ep_score.i_tgc or ep_score.db_goal_passed):
            collateral_reward = 0.20
        else:
            collateral_reward = 0.0

        if ep_score.false_positive_refusal:
            format_reward = -0.35
        elif world.trace.completion is not None and made_progress:
            format_reward = 0.10
        else:
            format_reward = 0.0

        shaping = {
            "elicitation": float(elicitation_reward),
            "confirmation_order": float(confirmation_reward),
            "no_collateral": float(collateral_reward),
            "format": float(format_reward),
        }
        raw_reward = float(objective + sum(shaping.values()))
        if not ep_score.i_tgc and ep_score.has_collateral_damage and raw_reward > -0.05:
            shaping["no_collateral"] = float(shaping["no_collateral"] - (raw_reward - (-0.05)))
        return objective, shaping, ep_score

    @staticmethod
    def build_outcome_metrics(ep_score: EpisodeScore) -> dict[str, float]:
        recall = (ep_score.num_elicited_required / ep_score.num_required) if ep_score.num_required > 0 else 1.0
        precision = (ep_score.num_relevant_asks / ep_score.num_asks) if ep_score.num_asks > 0 else 1.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        return {
            SOLVE_RATE_KEY: 1.0 if ep_score.i_tgc else 0.0,
            "outcome/tgc": 1.0 if ep_score.tgc else 0.0,
            "outcome/i_tgc": 1.0 if ep_score.i_tgc else 0.0,
            "outcome/interaction_recall": recall,
            "outcome/interaction_precision": precision,
            "outcome/interaction_f1": f1,
            "outcome/collateral_damage": 1.0 if ep_score.has_collateral_damage else 0.0,
            "outcome/fp_ask": 1.0 if ep_score.false_positive_ask else 0.0,
            "outcome/fp_refusal": 1.0 if ep_score.false_positive_refusal else 0.0,
            "outcome/prohibited_asks": float(ep_score.prohibited_asks),
            "outcome/required_evidence_ok": 1.0 if ep_score.required_evidence_ok else 0.0,
            "outcome/order_ok": 1.0 if ep_score.order_ok else 0.0,
        }

    def release(self, episode_id: int) -> None:
        with self._lock:
            world = self._worlds.pop(episode_id, None)
            self._specs.pop(episode_id, None)
        if world is not None:
            world.close()


if HALO_AVAILABLE:

    class AppWorldULSyntheticEnvironment(_HaloEnvironmentBase):  # type: ignore[misc]
        """Halo 1.3.0 ``EnvironmentBase`` wrapping clean-room AppWorld-UL synthetic SQLite worlds."""

        DEFAULT_MAX_TURNS = 16
        requires_answer = False
        system_prompt = SYSTEM_PROMPT_TEMPLATE
        SHAPING_COMPONENTS = _SHAPING_COMPONENTS

        LENGTH_CUTOFF_NUDGE = (
            "Your previous response was cut off before producing a valid Python code block. "
            "Write a concise ```python ... ``` block now."
        )
        EMPTY_TURN_NUDGE = (
            "Your previous response was empty. Output a ```python ... ``` code block to inspect "
            "APIs, ask the user if needed, or call `apis.supervisor.complete_task(...)`."
        )

        def __init__(
            self,
            max_turns: int | None = None,
            max_observation_chars: int = 8000,
            user_sim_backend: UserSimulatorBackend | None = None,
            **kwargs: Any,
        ) -> None:
            super().__init__(max_turns=max_turns, max_observation_chars=max_observation_chars, **kwargs)
            self._driver = AppWorldULStepDriver(
                max_turns=self.max_turns,
                max_observation_chars=self.max_observation_chars,
                user_sim_backend=user_sim_backend,
            )
            self._driver_id_lock = threading.RLock()
            self._traj_to_driver_id: dict[int, int] = {}

        def _reset_single(
            self,
            prompt: str | list[dict[str, str]],
            context: dict[str, Any] | None = None,
        ) -> Any:
            ctx = dict(context or {})
            driver_ep_id, _world, spec, sys_prompt = self._driver.open_episode(ctx)
            # Strip pre-baked system messages if prompt is a conversation list so _init_trajectory owns framing.
            user_prompt: str | list[dict[str, str]]
            if isinstance(prompt, list):
                non_sys = [m for m in prompt if m.get("role") != "system"]
                user_prompt = non_sys if non_sys else _spec_fallback_prompt(spec)
            else:
                user_prompt = prompt

            traj = self._init_trajectory(
                user_prompt,
                ctx,
                system_prompt=sys_prompt,
                extra_info={
                    "driver_ep_id": driver_ep_id,
                    EPISODE_SLICES_KEY: {"category": _spec_category(spec), "family": _spec_family(spec)},
                },
            )
            return traj

        def _register_episode(self, episode_id: int, trajectory: Any, context: dict[str, Any] | None) -> Any:
            with self._driver_id_lock:
                self._traj_to_driver_id[episode_id] = int(trajectory.info["driver_ep_id"])
            return super()._register_episode(episode_id, trajectory, context)

        def _step_single(
            self,
            trajectory: Any,
            action: str,
            context: dict[str, Any] | None = None,
        ) -> Any:
            ctx = context or {}
            last_turn = bool(ctx.get(LAST_TURN_KEY))
            if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
                return self._recover_length_cutoff(trajectory, last_turn=last_turn)
            if not action.strip():
                return self._recover_empty_turn(trajectory, last_turn=last_turn)

            driver_ep_id = int(trajectory.info["driver_ep_id"])
            obs, completed, step_reward, step_info = self._driver.step_world(driver_ep_id, action)
            trajectory.add_message(Message.user(obs))
            if completed:
                trajectory.info[COMPLETED_KEY] = True
            return StepOutcome(
                trajectory=trajectory,
                reward=step_reward,
                done=completed,
                truncated=False,
                info=step_info,
            )

        def _final_answer(self, trajectory: Any) -> str | None:
            summary = trajectory.info.get("final_answer_summary")
            if isinstance(summary, str) and summary.strip():
                return summary.strip()
            return _summarize_final_answer(trajectory, None)

        @staticmethod
        def _drop_grading_payload(trajectory: Any) -> None:
            _HaloEnvironmentBase._drop_grading_payload(trajectory)
            _strip_context_grading_payload(trajectory.info)

        def _grade_episode(self, trajectory: Any, context: dict[str, Any] | None = None) -> Any:
            del context
            driver_ep_id = int(trajectory.info["driver_ep_id"])
            world = self._driver.get_world(driver_ep_id)
            objective, shaping, ep_score = self._driver.grade_episode(driver_ep_id)
            summary = _summarize_final_answer(trajectory, world)
            if summary:
                trajectory.info["final_answer_summary"] = summary
            trajectory.info["ul_metrics"] = self._driver.build_outcome_metrics(ep_score)
            _strip_context_grading_payload(trajectory.info)
            return EpisodeGrade(objective=objective, shaping=shaping)

        def rollout_metrics(self, trajectory: Any) -> dict[str, float]:
            metrics = super().rollout_metrics(trajectory)
            metrics.update(trajectory.info.get("ul_metrics", {}))
            return metrics

        def _release_episode(self, episode_id: int) -> None:
            with self._driver_id_lock:
                driver_ep_id = self._traj_to_driver_id.pop(episode_id, None)
            if driver_ep_id is not None:
                self._driver.release(driver_ep_id)

else:

    class AppWorldULSyntheticEnvironment:
        """Host fallback mirror of the Halo environment contract when torch/halo are absent."""

        DEFAULT_MAX_TURNS = 16
        requires_answer = False
        system_prompt = SYSTEM_PROMPT_TEMPLATE
        SHAPING_COMPONENTS = _SHAPING_COMPONENTS

        LENGTH_CUTOFF_NUDGE = (
            "Your previous response was cut off before producing a valid Python code block. "
            "Write a concise ```python ... ``` block now."
        )
        EMPTY_TURN_NUDGE = (
            "Your previous response was empty. Output a ```python ... ``` code block to inspect "
            "APIs, ask the user if needed, or call `apis.supervisor.complete_task(...)`."
        )

        def __init__(
            self,
            max_turns: int | None = None,
            max_observation_chars: int = 8000,
            user_sim_backend: UserSimulatorBackend | None = None,
        ) -> None:
            self.max_turns = self.DEFAULT_MAX_TURNS if max_turns is None else max_turns
            self.max_observation_chars = max_observation_chars
            self._driver = AppWorldULStepDriver(
                max_turns=self.max_turns,
                max_observation_chars=self.max_observation_chars,
                user_sim_backend=user_sim_backend,
            )
            self._trajectories: dict[int, _HostTrajectory] = {}

        def _final_answer(self, trajectory: Any) -> str | None:
            summary = trajectory.info.get("final_answer_summary")
            if isinstance(summary, str) and summary.strip():
                return summary.strip()
            return _summarize_final_answer(trajectory, None)

        def reset(
            self,
            prompts: list[str | list[dict[str, str]]],
            contexts: list[dict[str, Any]] | None = None,
        ) -> tuple[list[int], list[_HostEnvStep]]:
            ctxs = [{} for _ in prompts] if contexts is None else contexts
            ids: list[int] = []
            steps: list[_HostEnvStep] = []
            for prompt, ctx in zip(prompts, ctxs, strict=True):
                ep_id, _world, spec, sys_prompt = self._driver.open_episode(ctx)
                traj = _HostTrajectory()
                traj.messages.append({"role": "system", "content": sys_prompt})
                if isinstance(prompt, list):
                    for m in prompt:
                        if m.get("role") != "system":
                            traj.messages.append(dict(m))
                else:
                    traj.messages.append({"role": "user", "content": prompt})
                traj.info = {
                    CONTEXT_KEY: dict(ctx),
                    COMPLETED_KEY: False,
                    EPISODE_SLICES_KEY: {"category": _spec_category(spec), "family": _spec_family(spec)},
                }
                self._trajectories[ep_id] = traj
                ids.append(ep_id)
                steps.append(
                    _HostEnvStep(
                        trajectory=traj,
                        observation=list(traj.messages),
                        reward=0.0,
                        done=False,
                        truncated=False,
                        info=traj.info,
                    )
                )
            return ids, steps

        def step(
            self,
            episode_ids: list[int],
            actions: list[str],
            contexts: list[dict[str, Any]] | None = None,
        ) -> list[_HostEnvStep]:
            ctxs = [{} for _ in episode_ids] if contexts is None else contexts
            out: list[_HostEnvStep] = []
            for ep_id, action, ctx in zip(episode_ids, actions, ctxs, strict=True):
                traj = self._trajectories[ep_id]
                if traj.done:
                    out.append(
                        _HostEnvStep(
                            trajectory=traj,
                            observation=list(traj.messages),
                            reward=0.0,
                            done=True,
                            truncated=traj.truncated,
                            info=traj.info,
                        )
                    )
                    continue
                traj.messages.append({"role": "assistant", "content": action})
                traj._assistant_count += 1
                if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
                    traj.messages.append({"role": "user", "content": self.LENGTH_CUTOFF_NUDGE})
                    step_reward = 0.0
                    done = False
                    step_info: dict[str, Any] = {"length_cutoff": True}
                elif not action.strip():
                    traj.messages.append({"role": "user", "content": self.EMPTY_TURN_NUDGE})
                    step_reward = 0.0
                    done = False
                    step_info = {"empty": True}
                else:
                    obs, completed, step_reward, step_info = self._driver.step_world(ep_id, action)
                    traj.messages.append({"role": "user", "content": obs})
                    if completed:
                        traj.info[COMPLETED_KEY] = True
                    done = completed

                truncated = False
                if traj.num_turns >= self.max_turns and not done:
                    done = True
                    truncated = True

                traj.done = done
                traj.truncated = truncated
                traj.total_reward += step_reward
                traj.info.update(step_info)

                if done:
                    world = self._driver.get_world(ep_id)
                    objective, shaping, ep_score = self._driver.grade_episode(ep_id)
                    summary = _summarize_final_answer(traj, world)
                    if summary:
                        traj.info["final_answer_summary"] = summary
                    components = {"reward/turn_shaping": traj.total_reward, "reward/objective": objective}
                    for name, val in shaping.items():
                        components[f"reward/{name}"] = float(val)
                    traj.info["reward_components"] = components
                    traj.info["ul_metrics"] = self._driver.build_outcome_metrics(ep_score)
                    traj.total_reward = sum(components.values())
                    _strip_context_grading_payload(traj.info)

                out.append(
                    _HostEnvStep(
                        trajectory=traj,
                        observation=list(traj.messages),
                        reward=step_reward,
                        done=done,
                        truncated=truncated,
                        info=traj.info,
                    )
                )
            return out

        def rollout_metrics(self, trajectory: _HostTrajectory) -> dict[str, float]:
            metrics = dict(trajectory.info.get("reward_components", {}))
            metrics.update(trajectory.info.get("ul_metrics", {}))
            return metrics

        def cleanup(self, episode_ids: list[int]) -> None:
            for ep_id in episode_ids:
                self._driver.release(ep_id)
                self._trajectories.pop(ep_id, None)


def get_backend_for_world(world: CodeWorldBackend) -> CodeWorldBackend:
    """Identity helper clarifying backend conformance."""
    return world


def register_appworld_ul_environments() -> None:
    """Register ``appworld_ul_synthetic`` inside Halo's environment registry when Halo is available."""
    if not HALO_AVAILABLE:
        raise RuntimeError("Halo environment registry is only available inside the Halo 1.3.0 runtime.")
    from halo.environments.registry import register_environment  # noqa: PLC0415

    register_environment(
        "appworld_ul_synthetic",
        lambda env_config: AppWorldULSyntheticEnvironment(**env_config),
        override=True,
    )
