"""Halo 1.3.0 ``EnvironmentBase`` adapter and pure-Python episode driver for synthetic AppWorld-UL training."""

import logging
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from projects.appworld_ul.compiler.runtime import WorldRuntime
from projects.appworld_ul.compiler.schema import CompiledTaskSpec
from projects.appworld_ul.metrics.scoring import EpisodeScore
from projects.appworld_ul.scaffold.protocol import (
    SYSTEM_PROMPT_TEMPLATE,
    build_system_prompt,
    extract_code_block,
    format_execution_observation,
)
from projects.appworld_ul.scaffold.repl import CodeWorldBackend
from projects.appworld_ul.user_sim.simulator import UserSimulatorBackend, create_user_simulator_backend

logger = logging.getLogger(__name__)

GRPO_RECIPE = Path(__file__).resolve().parent / "configs/grpo_ministral3_14b_env.yaml"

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


@dataclass(frozen=True)
class RewardTiers:
    """The episode reward's numbers; the GRPO recipe sets them under ``environment_kwargs.reward_tiers``."""

    full_pass: float
    goal_only: float
    per_irrelevant_ask: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.goal_only <= self.full_pass <= 1.0 or self.per_irrelevant_ask < 0.0:
            raise ValueError(f"reward_tiers need 0 <= goal_only <= full_pass <= 1 and per_irrelevant_ask >= 0: {self}")

    def objective(self, score: EpisodeScore, *, goal_verified: bool) -> float:
        """``full_pass`` for I-TGC, ``goal_only`` for a verified database goal (``CompiledGrade.goal_verified``) with
        an imperfect interaction, else 0; collateral damage or acting before confirming is 0 at every tier. Each
        unneeded question then costs ``per_irrelevant_ask``, floored at 0."""
        if not goal_verified or score.has_collateral_damage or not score.confirmation_order_passed:
            tier = 0.0
        else:
            tier = self.full_pass if score.i_tgc else self.goal_only
        return max(0.0, tier - self.per_irrelevant_ask * score.num_irrelevant_asks)


def load_reward_tiers(recipe: Path = GRPO_RECIPE) -> RewardTiers:
    """The reward tiers a GRPO recipe sets."""
    cfg = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    return RewardTiers(**cfg["environment_kwargs"]["reward_tiers"])


def _as_reward_tiers(value: RewardTiers | Mapping[str, float]) -> RewardTiers:
    return value if isinstance(value, RewardTiers) else RewardTiers(**value)


def _parse_task_spec(raw: Any) -> CompiledTaskSpec:
    if isinstance(raw, CompiledTaskSpec):
        return raw
    if isinstance(raw, str):
        return CompiledTaskSpec.model_validate_json(raw)
    if isinstance(raw, dict):
        return CompiledTaskSpec.model_validate(raw)
    raise TypeError(f"context['spec_json'] must be a dict, JSON string, or CompiledTaskSpec; got {type(raw)}")


def _strip_context_grading_payload(info: dict[str, Any]) -> None:
    ctx = info.get(CONTEXT_KEY)
    if isinstance(ctx, dict):
        ctx.pop("task_spec", None)
        ctx.pop("task_spec_json", None)
        ctx.pop("spec_json", None)


def _spec_category(spec: CompiledTaskSpec) -> str:
    return spec.category


def _spec_family(spec: CompiledTaskSpec) -> str:
    return spec.archetype


def _spec_fallback_prompt(spec: CompiledTaskSpec) -> str:
    return spec.prompt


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


def _clean_opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_opt_float(explicit: float | None, env_var: str) -> float | None:
    if explicit is not None:
        return float(explicit)
    raw = os.environ.get(env_var, "").strip()
    return float(raw) if raw else None


def _parse_opt_int(explicit: int | None, env_var: str) -> int | None:
    if explicit is not None:
        return int(explicit)
    raw = os.environ.get(env_var, "").strip()
    return int(raw) if raw else None


def resolve_user_sim_backend(
    *,
    user_sim_backend: UserSimulatorBackend | None = None,
    user_sim_mode: str | None = None,
    user_sim_base_url: str | None = None,
    user_sim_model: str | None = None,
    user_sim_provider: str | None = None,
    user_sim_api_key: str | None = None,
    user_sim_temperature: float | None = None,
    user_sim_max_tokens: int | None = None,
    user_sim_timeout: float | None = None,
    user_sim_config_path: str | None = None,
    user_sim_secrets_dir: str | None = None,
) -> UserSimulatorBackend | None:
    """Resolve optional LLM ``UserSimulatorBackend`` from explicit object, kwargs, or env vars."""
    if user_sim_backend is not None:
        return user_sim_backend

    mode = _clean_opt_str(user_sim_mode) or _clean_opt_str(os.environ.get("APPWORLD_UL_USER_SIM_MODE"))
    base_url = _clean_opt_str(user_sim_base_url) or _clean_opt_str(os.environ.get("APPWORLD_UL_USER_SIM_URL"))
    provider = _clean_opt_str(user_sim_provider) or _clean_opt_str(os.environ.get("APPWORLD_UL_USER_SIM_PROVIDER"))
    if mode is None and base_url is None and provider is None:
        return None

    if mode is None:
        mode = "openai_compatible" if provider is not None and provider != "local_vllm" else "local_vllm"

    if mode == "stub":
        return create_user_simulator_backend("stub")

    model = _clean_opt_str(user_sim_model) or _clean_opt_str(os.environ.get("APPWORLD_UL_USER_SIM_MODEL"))
    api_key = _clean_opt_str(user_sim_api_key) or _clean_opt_str(os.environ.get("APPWORLD_UL_USER_SIM_API_KEY"))
    temperature = _parse_opt_float(user_sim_temperature, "APPWORLD_UL_USER_SIM_TEMPERATURE")
    max_tokens = _parse_opt_int(user_sim_max_tokens, "APPWORLD_UL_USER_SIM_MAX_TOKENS")
    timeout = _parse_opt_float(user_sim_timeout, "APPWORLD_UL_USER_SIM_TIMEOUT")
    config_path = _clean_opt_str(user_sim_config_path) or _clean_opt_str(os.environ.get("APPWORLD_UL_USER_SIM_CONFIG"))
    secrets_dir = _clean_opt_str(user_sim_secrets_dir) or _clean_opt_str(
        os.environ.get("APPWORLD_UL_USER_SIM_SECRETS_DIR")
    )

    kwargs: dict[str, Any] = {}
    if base_url is not None:
        kwargs["base_url"] = base_url
    if model is not None:
        kwargs["model"] = model
    if api_key is not None:
        kwargs["api_key"] = api_key
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if timeout is not None:
        kwargs["timeout"] = timeout
    if config_path is not None:
        kwargs["config_path"] = config_path
    if secrets_dir is not None:
        kwargs["secrets_dir"] = secrets_dir
    if mode == "openai_compatible" and provider is not None:
        kwargs["provider"] = provider

    return create_user_simulator_backend(cast(Literal["stub", "local_vllm", "openai_compatible"], mode), **kwargs)


class AppWorldULStepDriver:
    """Thread-safe multi-turn episode driver for synthetic Code Agent episodes (host-testable without torch)."""

    DEFAULT_MAX_TURNS = 16

    def __init__(
        self,
        *,
        reward_tiers: RewardTiers | Mapping[str, float],
        max_turns: int | None = None,
        max_observation_chars: int = 14000,
        user_sim_backend: UserSimulatorBackend | None = None,
        user_sim_mode: str | None = None,
        user_sim_base_url: str | None = None,
        user_sim_model: str | None = None,
        user_sim_provider: str | None = None,
        user_sim_api_key: str | None = None,
        user_sim_temperature: float | None = None,
        user_sim_max_tokens: int | None = None,
        user_sim_timeout: float | None = None,
        user_sim_config_path: str | None = None,
        user_sim_secrets_dir: str | None = None,
        turn_shaping_enabled: bool = True,
    ) -> None:
        self.reward_tiers = _as_reward_tiers(reward_tiers)
        self.max_turns = self.DEFAULT_MAX_TURNS if max_turns is None else max_turns
        self.max_observation_chars = max_observation_chars
        self.turn_shaping_enabled = bool(turn_shaping_enabled)
        self.user_sim_backend = resolve_user_sim_backend(
            user_sim_backend=user_sim_backend,
            user_sim_mode=user_sim_mode,
            user_sim_base_url=user_sim_base_url,
            user_sim_model=user_sim_model,
            user_sim_provider=user_sim_provider,
            user_sim_api_key=user_sim_api_key,
            user_sim_temperature=user_sim_temperature,
            user_sim_max_tokens=user_sim_max_tokens,
            user_sim_timeout=user_sim_timeout,
            user_sim_config_path=user_sim_config_path,
            user_sim_secrets_dir=user_sim_secrets_dir,
        )
        self._lock = threading.RLock()
        self._worlds: dict[int, WorldRuntime] = {}
        self._specs: dict[int, CompiledTaskSpec] = {}
        self._next_id = 0

    def open_episode(self, context: dict[str, Any]) -> tuple[int, WorldRuntime, CompiledTaskSpec, str]:
        raw_spec = None
        for key in ("spec_json", "task_spec", "task_spec_json"):
            val = context.get(key)
            if val is not None and val != "":
                raw_spec = val
                break
        if raw_spec is None:
            raise KeyError("Episode context must include 'spec_json', 'task_spec', or 'task_spec_json'.")
        spec = _parse_task_spec(raw_spec)
        world = WorldRuntime(spec, user_sim_backend=self.user_sim_backend)
        with self._lock:
            episode_id = self._next_id
            self._next_id += 1
            self._worlds[episode_id] = world
            self._specs[episode_id] = spec
        system_prompt = build_system_prompt(world.app_descriptions, world.supervisor_profile)
        return episode_id, world, spec, system_prompt

    def get_world(self, episode_id: int) -> WorldRuntime:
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
            return obs, False, (-0.05 if self.turn_shaping_enabled else 0.0), {"no_code_block": True}

        result = world.execute(code)
        obs = f"Observation:\n{format_execution_observation(result, max_chars=self.max_observation_chars)}"
        step_reward = (-0.02 if self.turn_shaping_enabled else 0.0) if result.error else 0.0
        info = {"execution_error": result.error} if result.error else {}
        return obs, result.completed, step_reward, info

    def grade_episode(self, episode_id: int) -> tuple[float, EpisodeScore]:
        """The episode's tiered objective and its score; per-step penalties accrue separately as turn shaping."""
        with self._lock:
            world = self._worlds[episode_id]
        grade = world.grade()
        return self.reward_tiers.objective(grade.episode_score, goal_verified=grade.goal_verified), grade.episode_score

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
            reward_tiers: RewardTiers | Mapping[str, float],
            max_turns: int | None = None,
            max_observation_chars: int = 14000,
            user_sim_backend: UserSimulatorBackend | None = None,
            user_sim_mode: str | None = None,
            user_sim_base_url: str | None = None,
            user_sim_model: str | None = None,
            user_sim_provider: str | None = None,
            user_sim_api_key: str | None = None,
            user_sim_temperature: float | None = None,
            user_sim_max_tokens: int | None = None,
            user_sim_timeout: float | None = None,
            user_sim_config_path: str | None = None,
            user_sim_secrets_dir: str | None = None,
            turn_shaping_enabled: bool = True,
            **kwargs: Any,
        ) -> None:
            super().__init__(max_turns=max_turns, max_observation_chars=max_observation_chars, **kwargs)
            self._driver = AppWorldULStepDriver(
                reward_tiers=reward_tiers,
                max_turns=self.max_turns,
                max_observation_chars=self.max_observation_chars,
                user_sim_backend=user_sim_backend,
                user_sim_mode=user_sim_mode,
                user_sim_base_url=user_sim_base_url,
                user_sim_model=user_sim_model,
                user_sim_provider=user_sim_provider,
                user_sim_api_key=user_sim_api_key,
                user_sim_temperature=user_sim_temperature,
                user_sim_max_tokens=user_sim_max_tokens,
                user_sim_timeout=user_sim_timeout,
                user_sim_config_path=user_sim_config_path,
                user_sim_secrets_dir=user_sim_secrets_dir,
                turn_shaping_enabled=turn_shaping_enabled,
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
            objective, ep_score = self._driver.grade_episode(driver_ep_id)
            summary = _summarize_final_answer(trajectory, world)
            if summary:
                trajectory.info["final_answer_summary"] = summary
            trajectory.info["ul_metrics"] = self._driver.build_outcome_metrics(ep_score)
            _strip_context_grading_payload(trajectory.info)
            return EpisodeGrade(objective=objective)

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
            reward_tiers: RewardTiers | Mapping[str, float],
            max_turns: int | None = None,
            max_observation_chars: int = 14000,
            user_sim_backend: UserSimulatorBackend | None = None,
            user_sim_mode: str | None = None,
            user_sim_base_url: str | None = None,
            user_sim_model: str | None = None,
            user_sim_provider: str | None = None,
            user_sim_api_key: str | None = None,
            user_sim_temperature: float | None = None,
            user_sim_max_tokens: int | None = None,
            user_sim_timeout: float | None = None,
            user_sim_config_path: str | None = None,
            user_sim_secrets_dir: str | None = None,
            turn_shaping_enabled: bool = True,
        ) -> None:
            self.max_turns = self.DEFAULT_MAX_TURNS if max_turns is None else max_turns
            self.max_observation_chars = max_observation_chars
            self._driver = AppWorldULStepDriver(
                reward_tiers=reward_tiers,
                max_turns=self.max_turns,
                max_observation_chars=self.max_observation_chars,
                user_sim_backend=user_sim_backend,
                user_sim_mode=user_sim_mode,
                user_sim_base_url=user_sim_base_url,
                user_sim_model=user_sim_model,
                user_sim_provider=user_sim_provider,
                user_sim_api_key=user_sim_api_key,
                user_sim_temperature=user_sim_temperature,
                user_sim_max_tokens=user_sim_max_tokens,
                user_sim_timeout=user_sim_timeout,
                user_sim_config_path=user_sim_config_path,
                user_sim_secrets_dir=user_sim_secrets_dir,
                turn_shaping_enabled=turn_shaping_enabled,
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
                    objective, ep_score = self._driver.grade_episode(ep_id)
                    summary = _summarize_final_answer(traj, world)
                    if summary:
                        traj.info["final_answer_summary"] = summary
                    components = {"reward/turn_shaping": traj.total_reward, "reward/objective": objective}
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
