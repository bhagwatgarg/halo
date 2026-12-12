"""Config-driven provider registry, role model resolution, and hard budget/telemetry tracker."""

import contextlib
import os
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from projects.appworld_ul.compiler.secrets import resolve_secret

DEFAULT_PROVIDERS_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "providers.yaml"

_NON_LLM_ROLES = frozenset({"firecrawl", "whitecircle"})


class BudgetExceededError(RuntimeError):
    """Raised before making an API call when a configured call/token/USD cap would be exceeded."""


@dataclass(frozen=True)
class ModelPricing:
    """Reference USD rates per 1M prompt, cached-prompt, and completion tokens."""

    input_usd_per_1m: float = 0.0
    output_usd_per_1m: float = 0.0
    cached_input_usd_per_1m: float | None = None


@dataclass(frozen=True)
class ResolvedEndpointConfig:
    """Resolved runtime provider, endpoint URL, model, decoding defaults, and credential."""

    provider: str
    role: str
    kind: str
    base_url: str
    model: str
    api_key_env: str
    secret_file: str
    keyless: bool
    temperature: float
    max_tokens: int
    timeout_s: float
    max_retries: int
    pricing: ModelPricing
    endpoints: dict[str, str] = field(default_factory=dict)
    request_extra: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    fallback_provider: str | None = None
    api_key: str = field(default="", repr=False)
    enable_thinking: bool | None = None
    thinking_budget_tokens: int | None = None


_FAILOVER_DETAIL_MARKERS: tuple[str, ...] = (
    "insufficient_quota",
    "billing",
    "credit",
    "quota",
    "rate limit",
    "rate_limit",
    "unauthorized",
    "invalid_api_key",
    "payment required",
    "exceeded",
    "overloaded",
)


def should_failover_http(status_code: int, detail: str = "") -> bool:
    """Return True when an HTTP auth/billing/quota/rate-limit/overload failure warrants provider failover."""
    if int(status_code) in (401, 402, 403, 429, 529):
        return True
    low = (detail or "").lower()
    return any(marker in low for marker in _FAILOVER_DETAIL_MARKERS)


@dataclass(frozen=True)
class ProviderRegistry:
    """Parsed view of ``configs/providers.yaml``."""

    schema_version: int
    default_provider: str
    defaults: dict[str, Any]
    role_defaults: dict[str, dict[str, Any]]
    providers: dict[str, dict[str, Any]]
    config_path: Path


def load_provider_registry(config_path: Path | str | None = None) -> ProviderRegistry:
    """Load provider configuration from ``config_path``, ``$HALO_PROVIDER_CONFIG``, or default YAML."""
    raw_path = config_path if config_path is not None else os.environ.get("HALO_PROVIDER_CONFIG")
    path = Path(raw_path).expanduser().resolve() if raw_path else DEFAULT_PROVIDERS_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Provider config file not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict) or "providers" not in payload:
        raise ValueError(f"Invalid providers.yaml structure at {path}")
    return ProviderRegistry(
        schema_version=int(payload.get("schema_version", 1)),
        default_provider=str(payload.get("default_provider", "nebius")),
        defaults=dict(payload.get("defaults") or {}),
        role_defaults={str(k): dict(v or {}) for k, v in (payload.get("role_defaults") or {}).items()},
        providers={str(k): dict(v or {}) for k, v in (payload.get("providers") or {}).items()},
        config_path=path,
    )


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    pricing: ModelPricing,
    *,
    cached_tokens: int = 0,
) -> float:
    """Compute estimated USD cost from prompt, cached prompt, and completion token counts."""
    p_toks = max(0, int(prompt_tokens))
    c_cached = min(p_toks, max(0, int(cached_tokens)))
    uncached_p = max(0, p_toks - c_cached)
    cached_rate = (
        pricing.input_usd_per_1m if pricing.cached_input_usd_per_1m is None else pricing.cached_input_usd_per_1m
    )
    in_cost = (uncached_p / 1_000_000.0) * max(0.0, float(pricing.input_usd_per_1m)) + (c_cached / 1_000_000.0) * max(
        0.0, float(cached_rate)
    )
    out_cost = (max(0, int(completion_tokens)) / 1_000_000.0) * max(0.0, float(pricing.output_usd_per_1m))
    return float(in_cost + out_cost)


def resolve_provider_config(
    role: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    config_path: Path | str | None = None,
    secrets_dir: Path | str | Iterable[Path | str] | None = None,
    dotenv_path: Path | str | None = None,
    require_api_key: bool = False,
) -> ResolvedEndpointConfig:
    """Resolve provider settings for ``role`` using YAML defaults plus env/explicit overrides.

    Precedence:
      - ``provider``: explicit arg -> ``$HALO_LLM_PROVIDER`` (for LLM roles) -> the role's ``provider`` in
        ``role_defaults`` -> ``default_provider`` in YAML.
      - ``model``: explicit arg -> ``$HALO_LLM_MODEL`` (when provider matches env or is default) -> role mapping.
      - ``api_key``: explicit arg -> env var -> ``.env`` -> ``secrets_dir``/``$HALO_SECRETS_DIR``.
    """
    registry = load_provider_registry(config_path)
    env_provider = os.environ.get("HALO_LLM_PROVIDER", "").strip()
    env_model = os.environ.get("HALO_LLM_MODEL", "").strip()

    role_provider = str(registry.role_defaults.get(role, {}).get("provider") or "").strip()
    if provider is not None and provider.strip():
        chosen_provider = provider.strip()
    elif role in _NON_LLM_ROLES and role in registry.providers:
        chosen_provider = role
    elif env_provider:
        chosen_provider = env_provider
    elif role_provider:
        chosen_provider = role_provider
    else:
        chosen_provider = registry.default_provider

    if chosen_provider not in registry.providers:
        raise KeyError(
            f"Unknown provider {chosen_provider!r} in {registry.config_path}; available: {sorted(registry.providers)}"
        )

    pcfg = registry.providers[chosen_provider]
    role_base_urls = dict(pcfg.get("role_base_urls") or {})
    raw_base_url = base_url if base_url is not None else role_base_urls.get(role, pcfg.get("base_url", ""))
    resolved_base_url = str(raw_base_url).rstrip("/")

    models_map = dict(pcfg.get("models") or {})
    if model is not None and model.strip():
        resolved_model = model.strip()
    elif env_model and role not in _NON_LLM_ROLES and (provider is None or chosen_provider == env_provider):
        resolved_model = env_model
    else:
        resolved_model = str(models_map.get(role) or models_map.get("default") or "")

    provider_role_defaults = (pcfg.get("role_defaults") or {}).get(role) or {}
    merged_defaults: dict[str, Any] = {}
    merged_defaults.update(registry.defaults)
    merged_defaults.update(dict(pcfg.get("defaults") or {}))
    merged_defaults.update(registry.role_defaults.get(role, {}))
    if isinstance(provider_role_defaults, dict):
        merged_defaults.update(provider_role_defaults)

    pricing_map = dict(pcfg.get("pricing_usd_per_1m") or {})
    raw_rate = pricing_map.get(resolved_model) or pricing_map.get("default") or {}
    raw_cached = raw_rate.get("cached_input")
    pricing = ModelPricing(
        input_usd_per_1m=float(raw_rate.get("input", 0.0)),
        output_usd_per_1m=float(raw_rate.get("output", 0.0)),
        cached_input_usd_per_1m=float(raw_cached) if raw_cached is not None else None,
    )

    api_key_env = str(pcfg.get("api_key_env") or "")
    secret_file = str(pcfg.get("secret_file") or "")
    keyless = bool(pcfg.get("keyless", False))

    if keyless:
        resolved_key = (api_key or "EMPTY").strip() or "EMPTY"
    else:
        resolved_key = resolve_secret(
            explicit_value=api_key,
            env_var=api_key_env,
            secret_file=secret_file,
            secrets_dir=secrets_dir,
            dotenv_path=dotenv_path,
            required=require_api_key,
        )

    known_keys = {
        "kind",
        "base_url",
        "role_base_urls",
        "api_key_env",
        "secret_file",
        "keyless",
        "models",
        "available_models",
        "pricing_usd_per_1m",
        "defaults",
        "role_defaults",
        "endpoints",
        "request_extra",
        "model_request_extra",
        "role_request_extra",
        "fallback_provider",
    }
    extra = {k: v for k, v in pcfg.items() if k not in known_keys}
    raw_fb = pcfg.get("fallback_provider")
    fallback_provider = str(raw_fb).strip() or None if raw_fb else None
    request_extra = dict(pcfg.get("request_extra") or {})
    model_req_extra = (pcfg.get("model_request_extra") or {}).get(resolved_model) or {}
    if isinstance(model_req_extra, dict):
        request_extra.update(model_req_extra)
    role_req_extra = (pcfg.get("role_request_extra") or {}).get(role) or {}
    if isinstance(role_req_extra, dict):
        request_extra.update(role_req_extra)

    raw_enable_thinking = merged_defaults.get("enable_thinking")
    enable_thinking = bool(raw_enable_thinking) if raw_enable_thinking is not None else None
    raw_thinking_budget = merged_defaults.get("thinking_budget_tokens")
    thinking_budget_tokens = int(raw_thinking_budget) if raw_thinking_budget is not None else None

    return ResolvedEndpointConfig(
        provider=chosen_provider,
        role=role,
        kind=str(pcfg.get("kind", "openai_compatible")),
        base_url=resolved_base_url,
        model=resolved_model,
        api_key_env=api_key_env,
        secret_file=secret_file,
        keyless=keyless,
        temperature=float(merged_defaults.get("temperature", 0.0)),
        max_tokens=int(merged_defaults.get("max_tokens", 4096)),
        timeout_s=float(merged_defaults.get("timeout_s", 90.0)),
        max_retries=int(merged_defaults.get("max_retries", 2)),
        pricing=pricing,
        endpoints={str(k): str(v) for k, v in (pcfg.get("endpoints") or {}).items()},
        request_extra=request_extra,
        extra=extra,
        fallback_provider=fallback_provider,
        api_key=resolved_key,
        enable_thinking=enable_thinking,
        thinking_budget_tokens=thinking_budget_tokens,
    )


class CallBudgetTracker:
    """Thread-safe hard budget guard and token/cost telemetry recorder for live LLM calls."""

    def __init__(
        self,
        *,
        max_calls: int | None = None,
        max_total_tokens: int | None = None,
        max_cost_usd: float | None = None,
        initial_calls: int = 0,
        initial_prompt_tokens: int = 0,
        initial_cached_tokens: int = 0,
        initial_completion_tokens: int = 0,
        initial_reasoning_tokens: int = 0,
        initial_cost_usd: float = 0.0,
        shared_spend: tuple[Any, Any] | None = None,
    ) -> None:
        # (lock, value) proxies of a multiprocessing Manager: worker processes charge one USD ledger so the cap
        # covers the whole run instead of each episode.
        self._shared_spend = shared_spend
        self.max_calls = max_calls
        self.max_total_tokens = max_total_tokens
        self.max_cost_usd = max_cost_usd
        self._lock = threading.RLock()
        self._slot_freed = threading.Condition(self._lock)
        self._reserved_usd, self._in_flight = 0.0, 0
        self.calls = int(initial_calls)
        self.prompt_tokens = int(initial_prompt_tokens)
        self.cached_tokens = min(self.prompt_tokens, max(0, int(initial_cached_tokens)))
        self.completion_tokens = int(initial_completion_tokens)
        self.reasoning_tokens = int(initial_reasoning_tokens)
        self.estimated_cost_usd = float(initial_cost_usd)
        self.by_stage: dict[str, dict[str, Any]] = {}
        self.by_model: dict[str, dict[str, Any]] = {}
        self.call_log: list[dict[str, Any]] = []

    @property
    def spent_usd(self) -> float:
        """Run-wide USD spend: the shared ledger when workers share one, else this tracker's own."""
        return self._shared_spend[1].value if self._shared_spend is not None else self.estimated_cost_usd

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return self.prompt_tokens + self.completion_tokens

    def check_before_call(self, *, stage: str = "", model: str = "") -> None:
        """Raise ``BudgetExceededError`` if another call would violate any configured cap."""
        with self._lock:
            self._raise_if_exhausted(stage=stage, model=model)

    @contextlib.contextmanager
    def reserve_call(self, *, stage: str = "", model: str = "", worst_case_usd: float = 0.0) -> Iterator[None]:
        """Hold one call's worst-case cost while it runs; raise ``BudgetExceededError`` once the budget is spent.

        A call starts only when its worst case fits under the USD cap beside the calls still running, and waits for
        them otherwise, so parallel calls cannot together overshoot the cap; a call with nothing else running starts
        whenever any budget is left.
        """
        with self._slot_freed:
            while True:
                self._raise_if_exhausted(stage=stage, model=model)
                committed = self.spent_usd + self._reserved_usd + worst_case_usd
                if self.max_cost_usd is None or self._in_flight == 0 or committed <= self.max_cost_usd:
                    break
                self._slot_freed.wait()
            self._reserved_usd += worst_case_usd
            self._in_flight += 1
        try:
            yield
        finally:
            with self._slot_freed:
                self._reserved_usd -= worst_case_usd
                self._in_flight -= 1
                self._slot_freed.notify_all()

    def _raise_if_exhausted(self, *, stage: str, model: str) -> None:
        with self._lock:
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise BudgetExceededError(
                    f"Call budget exhausted ({self.calls}/{self.max_calls} calls) before {stage or 'call'} ({model})."
                )
            if self.max_total_tokens is not None and self.total_tokens >= self.max_total_tokens:
                raise BudgetExceededError(
                    f"Token budget exhausted ({self.total_tokens}/{self.max_total_tokens} tokens) before {stage or 'call'}."
                )
            if self.max_cost_usd is not None and self.spent_usd >= self.max_cost_usd:
                raise BudgetExceededError(
                    f"USD cost budget exhausted (${self.spent_usd:.4f}/${self.max_cost_usd:.4f}) "
                    f"before {stage or 'call'}."
                )

    def record_usage(
        self,
        *,
        stage: str,
        model: str,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        pricing: ModelPricing | None = None,
        succeeded: bool = True,
    ) -> dict[str, Any]:
        """Record one completed/attempted LLM request with exact token, cache, & USD telemetry.

        Note: ``completion_tokens`` already includes ``reasoning_tokens`` on OpenAI/Nebius APIs,
        so USD cost and ``total_tokens`` use ``prompt_tokens + completion_tokens`` without double-counting.
        """
        p_toks = max(0, int(prompt_tokens))
        cached_toks = min(p_toks, max(0, int(cached_tokens)))
        uncached_p = max(0, p_toks - cached_toks)
        c_toks = max(0, int(completion_tokens))
        r_toks = max(0, int(reasoning_tokens))
        cost = estimate_cost_usd(p_toks, c_toks, pricing, cached_tokens=cached_toks) if pricing is not None else 0.0
        with self._lock:
            self.calls += 1
            self.prompt_tokens += p_toks
            self.cached_tokens += cached_toks
            self.completion_tokens += c_toks
            self.reasoning_tokens += r_toks
            self.estimated_cost_usd += cost
            if self._shared_spend is not None:
                lock, value = self._shared_spend
                with lock:
                    value.value += cost

            st_bucket = self.by_stage.setdefault(
                stage or "unknown",
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "uncached_prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            st_bucket["calls"] += 1
            st_bucket["prompt_tokens"] += p_toks
            st_bucket["cached_tokens"] += cached_toks
            st_bucket["uncached_prompt_tokens"] += uncached_p
            st_bucket["completion_tokens"] += c_toks
            st_bucket["reasoning_tokens"] += r_toks
            st_bucket["total_tokens"] += p_toks + c_toks
            st_bucket["estimated_cost_usd"] += cost

            m_bucket = self.by_model.setdefault(
                model or "unknown",
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "uncached_prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            m_bucket["calls"] += 1
            m_bucket["prompt_tokens"] += p_toks
            m_bucket["cached_tokens"] += cached_toks
            m_bucket["uncached_prompt_tokens"] += uncached_p
            m_bucket["completion_tokens"] += c_toks
            m_bucket["reasoning_tokens"] += r_toks
            m_bucket["total_tokens"] += p_toks + c_toks
            m_bucket["estimated_cost_usd"] += cost

            entry = {
                "seq": self.calls,
                "stage": stage or "unknown",
                "model": model or "unknown",
                "prompt_tokens": p_toks,
                "cached_tokens": cached_toks,
                "uncached_prompt_tokens": uncached_p,
                "completion_tokens": c_toks,
                "reasoning_tokens": r_toks,
                "total_tokens": p_toks + c_toks,
                "estimated_cost_usd": round(cost, 6),
                "succeeded": bool(succeeded),
            }
            self.call_log.append(entry)
            return entry

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of cumulative usage and caps."""
        with self._lock:
            uncached_total = max(0, self.prompt_tokens - self.cached_tokens)
            hit_rate = round(self.cached_tokens / self.prompt_tokens, 4) if self.prompt_tokens > 0 else 0.0
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "cached_tokens": self.cached_tokens,
                "uncached_prompt_tokens": uncached_total,
                "cache_hit_rate": hit_rate,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_tokens": self.total_tokens,
                "estimated_cost_usd": round(self.estimated_cost_usd, 6),
                "caps": {
                    "max_calls": self.max_calls,
                    "max_total_tokens": self.max_total_tokens,
                    "max_cost_usd": self.max_cost_usd,
                },
                "by_stage": {k: dict(v) for k, v in self.by_stage.items()},
                "by_model": {k: dict(v) for k, v in self.by_model.items()},
            }
