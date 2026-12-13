"""Offline tests for config-driven providers, portable secret loader, zero hardcoded URLs/models, and APPWORLD_ROOT fix."""

import io
import json
import multiprocessing
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import yaml

import projects.appworld_ul.appworld_ul.runtime as aw_runtime
from projects.appworld_ul.appworld_ul.runtime import resolve_appworld_data_root
from projects.appworld_ul.compiler.providers import (
    DEFAULT_PROVIDERS_CONFIG_PATH,
    BudgetExceededError,
    CallBudgetTracker,
    ModelPricing,
    load_provider_registry,
    resolve_provider_config,
)
from projects.appworld_ul.compiler.secrets import (
    SecretNotFoundError,
    parse_secrets_dirs,
    parse_toml_or_ini_secrets,
    redact_secrets,
    resolve_secret,
)
from projects.appworld_ul.llm.client import ChatClient
from projects.appworld_ul.scripts.run_eval import _resolve_local_endpoints
from projects.appworld_ul.user_sim.knowledge import KnowledgeItem, PerturbedTaskSpec
from projects.appworld_ul.user_sim.simulator import LocalVLLMUserBackend, OpenAICompatibleUserBackend

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_PROD_URL_RE = re.compile(r"https?://", re.IGNORECASE)
_FORBIDDEN_PROD_MODEL_OR_HOST_RE = re.compile(
    r"(?:Qwen/|Qwen-|DeepSeek-|GLM-|gemma-|gpt-4|gpt-5|claude-|Llama-|mistral-|local-user-sim|local-policy|"
    r"tokenfactory\.nebius\.com|models\.jarvislabs\.net|inference\.baseten\.co|openrouter\.ai|api\.firecrawl\.dev|"
    r"api\.openai\.com|api\.mistral\.ai|api\.meta\.ai|us\.whitecircle\.com|127\.0\.0\.1)",
    re.IGNORECASE,
)
_PERSONAL_PATH_RE = re.compile(r"(?:/home/|/Users/)[A-Za-z0-9._-]+/")
# A launcher's own loopback and the public sources it installs from are not provider endpoints: they are removed
# before the checks, and every provider host and model id stays forbidden.
_ALLOWED_PROD_URL_RE = re.compile(
    r"https?://(?:127\.0\.0\.1|localhost|huggingface\.co|github\.com/StonyBrookNLP/appworld/"
    r"|media\.githubusercontent\.com/media/StonyBrookNLP/appworld/|nvidia\.github\.io/libnvidia-container/)",
    re.IGNORECASE,
)
_LOOPBACK_RE = re.compile(r"127\.0\.0\.1")


def _hardcoded_hits(line: str) -> tuple[bool, bool]:
    """(has a forbidden URL, names a forbidden model or provider host) for one source line."""
    line = _LOOPBACK_RE.sub("", _ALLOWED_PROD_URL_RE.sub("", line))
    return bool(_FORBIDDEN_PROD_URL_RE.search(line)), bool(_FORBIDDEN_PROD_MODEL_OR_HOST_RE.search(line))


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ('BASE = "https://api.tokenfactory.nebius.com/v1"', (True, True)),
        ('URL = "https://example.com/v1"', (True, False)),
        ('MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"', (False, True)),
        ('wait("http://127.0.0.1:8000/v1")', (False, False)),
        ('pip("appworld @ https://github.com/StonyBrookNLP/appworld/archive/abc.tar.gz")', (False, False)),
        ('get("https://github.com/someone/else.tar.gz")', (True, False)),
    ],
)
def test_hardcoded_scan_allows_loopback_and_pinned_sources_only(line: str, expected: tuple[bool, bool]) -> None:
    assert _hardcoded_hits(line) == expected


def test_zero_hardcoded_urls_models_and_personal_paths_in_project() -> None:
    prod_dirs = ("compiler", "datagen", "llm", "user_sim", "appworld_ul", "scripts", "eval", "metrics", "scaffold")
    prod_files: list[Path] = [PROJECT_ROOT / "halo_env.py"]
    for d in prod_dirs:
        prod_files.extend(sorted((PROJECT_ROOT / d).rglob("*.py")))

    url_hits: list[str] = []
    model_hits: list[str] = []
    for path in prod_files:
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), 1):
            has_url, has_model_or_host = _hardcoded_hits(line)
            if has_url:
                url_hits.append(f"{path.relative_to(PROJECT_ROOT)}:{idx}: {line.strip()}")
            if has_model_or_host:
                model_hits.append(f"{path.relative_to(PROJECT_ROOT)}:{idx}: {line.strip()}")

    assert not url_hits, f"Hardcoded URLs found in production Python files: {url_hits}"
    assert not model_hits, f"Hardcoded models/hosts found in production Python files: {model_hits}"

    personal_hits: list[str] = []
    for path in PROJECT_ROOT.rglob("*"):
        if (
            not path.is_file()
            or ".venv" in path.parts
            or ".appworld_data" in path.parts
            or ".cache" in path.parts
            or "__pycache__" in path.parts
        ):
            continue
        if path.suffix in {".py", ".yaml", ".yml", ".md", ".sh", ".json", ".toml", ".txt", ".example"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if _PERSONAL_PATH_RE.search(text):
                personal_hits.append(str(path.relative_to(PROJECT_ROOT)))
    assert not personal_hits, f"Personal home paths found in git-visible project files: {personal_hits}"


def test_providers_yaml_catalog_roles_overrides_and_keyless_eval() -> None:
    reg = load_provider_registry()
    expected_providers = {
        "nebius",
        "jarvislabs",
        "baseten",
        "openai",
        "openrouter",
        "mistral",
        "meta",
        "firecrawl",
        "whitecircle",
        "local_vllm",
    }
    assert expected_providers.issubset(set(reg.providers.keys()))

    nebius = reg.providers["nebius"]
    for model_name in (
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "deepseek-ai/DeepSeek-V4-Pro-0813",
        "zai-org/GLM-5.3-Flash",
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
    ):
        assert model_name in nebius["available_models"]
        assert model_name in nebius["pricing_usd_per_1m"]

    jarvislabs = reg.providers["jarvislabs"]
    assert jarvislabs["base_url"] == "https://models.jarvislabs.net/v1"
    for model_name in (
        "deepseek-v4.1-flash-1017",
        "glm-5.3-flash",
        "qwen-3.8-27b-fp8",
        "gemma-4-31b-it",
    ):
        assert model_name in jarvislabs["available_models"]
        assert model_name in jarvislabs["pricing_usd_per_1m"]

    for role in ("world_codegen", "task_codegen", "prose_gen", "user_sim", "paraphraser", "judge"):
        cfg = resolve_provider_config(role, provider="nebius")
        assert cfg.base_url.endswith("/v1")
        assert cfg.model
        assert cfg.timeout_s > 0
        assert cfg.max_tokens > 0
        assert cfg.api_key_env == "NEBIUS_API_KEY"
        assert cfg.secret_file == "nebius.key"
        assert cfg.fallback_provider == "jarvislabs"

        jl_cfg = resolve_provider_config(role, provider="jarvislabs")
        assert jl_cfg.base_url == "https://models.jarvislabs.net/v1"
        assert jl_cfg.api_key_env == "JARVISLABS_API_KEY"
        assert jl_cfg.secret_file == "jarvislabs.key"

    assert resolve_provider_config("world_codegen", provider="nebius").max_tokens == 16384
    user_sim_cfg = resolve_provider_config("user_sim", provider="nebius")
    assert user_sim_cfg.max_tokens == 1024
    assert user_sim_cfg.enable_thinking is True
    assert user_sim_cfg.thinking_budget_tokens == 384

    # Keyless local_vllm evaluation profile requires zero API keys.
    policy_url, policy_model, sim_url, sim_model = _resolve_local_endpoints(
        type(
            "Args",
            (),
            {"policy_base_url": None, "policy_model": None, "user_sim_base_url": None, "user_sim_model": None},
        )()
    )
    assert policy_url.endswith(":8000/v1")
    assert policy_model == "local-policy"
    assert sim_url.endswith(":8001/v1")
    assert sim_model == "local-user-sim"

    # Instantiating wrappers without args pulls defaults from providers.yaml.
    llm = ChatClient(role="world_codegen")
    assert llm.base_url == resolve_provider_config("world_codegen").base_url
    assert llm.model == resolve_provider_config("world_codegen").model
    assert LocalVLLMUserBackend().base_url.endswith(":8001/v1")
    assert OpenAICompatibleUserBackend().model == resolve_provider_config("user_sim").model


def test_provider_env_overrides_and_secret_repr_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_cfg = tmp_path / "custom_providers.yaml"
    custom_cfg.write_text(
        "schema_version: 1\n"
        "default_provider: openai\n"
        "providers:\n"
        "  openai:\n"
        "    kind: openai_compatible\n"
        "    base_url: https://custom.example/v1\n"
        "    api_key_env: CUSTOM_API_KEY\n"
        "    secret_file: custom.key\n"
        "    models:\n"
        "      world_codegen: custom-world-model\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HALO_PROVIDER_CONFIG", str(custom_cfg))
    monkeypatch.setenv("HALO_LLM_PROVIDER", "openai")
    monkeypatch.setenv("HALO_LLM_MODEL", "override-model-v2")
    monkeypatch.setenv("CUSTOM_API_KEY", "secret-val-do-not-print")

    cfg = resolve_provider_config("world_codegen", require_api_key=True)
    assert cfg.provider == "openai"
    assert cfg.base_url == "https://custom.example/v1"
    assert cfg.model == "override-model-v2"
    assert cfg.api_key == "secret-val-do-not-print"
    assert "secret-val-do-not-print" not in repr(cfg)


def test_secret_resolution_order_and_formats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_SVC_KEY", raising=False)
    monkeypatch.delenv("HALO_SECRETS_DIR", raising=False)

    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("TEST_SVC_KEY=from-dotenv\n", encoding="utf-8")

    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "svc.key").write_text("from-key-file\n", encoding="utf-8")
    (secrets_dir / "hf.env").write_text('HF_TOKEN="from-hf-env"\n', encoding="utf-8")
    # Also support unquoted INI-style modal.toml alongside valid TOML.
    (secrets_dir / "modal.toml").write_text("[default]\ntoken_id = ak-123\ntoken_secret = as-456\n", encoding="utf-8")
    (secrets_dir / "valid.toml").write_text('[default]\napi_key = "from-toml"\n', encoding="utf-8")

    # 4. secrets_dir fallback
    assert (
        resolve_secret(
            env_var="MISSING_ENV",
            secret_file="svc.key",
            secrets_dir=secrets_dir,
            dotenv_path=tmp_path / "missing.env",
        )
        == "from-key-file"
    )
    assert (
        resolve_secret(
            env_var="HF_TOKEN",
            secret_file="hf.env",
            secrets_dir=secrets_dir,
            dotenv_path=tmp_path / "missing.env",
        )
        == "from-hf-env"
    )
    assert parse_toml_or_ini_secrets(secrets_dir / "modal.toml")["token_secret"] == "as-456"
    assert (
        resolve_secret(
            env_var="MISSING_ENV",
            secret_file="valid.toml",
            secrets_dir=secrets_dir,
            dotenv_path=tmp_path / "missing.env",
        )
        == "from-toml"
    )

    # 3. .env overrides secrets_dir
    assert (
        resolve_secret(
            env_var="TEST_SVC_KEY",
            secret_file="svc.key",
            secrets_dir=secrets_dir,
            dotenv_path=dotenv_file,
        )
        == "from-dotenv"
    )

    # 2. env var overrides .env
    monkeypatch.setenv("TEST_SVC_KEY", "from-env")
    assert (
        resolve_secret(
            env_var="TEST_SVC_KEY",
            secret_file="svc.key",
            secrets_dir=secrets_dir,
            dotenv_path=dotenv_file,
        )
        == "from-env"
    )

    # 1. explicit arg overrides env var
    assert (
        resolve_secret(
            explicit_value="from-explicit",
            env_var="TEST_SVC_KEY",
            secret_file="svc.key",
            secrets_dir=secrets_dir,
            dotenv_path=dotenv_file,
        )
        == "from-explicit"
    )

    # Missing required secret raises SecretNotFoundError cleanly without secret leakage.
    with pytest.raises(SecretNotFoundError):
        resolve_secret(env_var="NO_SUCH_ENV", secret_file="missing.key", secrets_dir=secrets_dir, required=True)

    assert redact_secrets("failed auth bearer super-secret-token-xyz", ["super-secret-token-xyz"]) == (
        "failed auth bearer [REDACTED]"
    )


def test_call_budget_tracker_hard_caps() -> None:
    tracker = CallBudgetTracker(max_calls=2, max_total_tokens=150, max_cost_usd=0.05)
    tracker.check_before_call(stage="1_WORLD_IR_GEN", model="m1")
    tracker.record_usage(stage="1_WORLD_IR_GEN", model="m1", prompt_tokens=60, completion_tokens=40)
    assert tracker.calls == 1
    assert tracker.total_tokens == 100

    tracker.record_usage(stage="2_TASK_PLAN_IR_GEN", model="m1", prompt_tokens=30, completion_tokens=20)
    with pytest.raises(BudgetExceededError):
        tracker.check_before_call(stage="6A_PROMPT_WRITER", model="m1")


def test_resolve_appworld_data_root_ignores_cwd_appworld_root_after_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_default = tmp_path / "proj" / ".appworld_data"
    (fake_default / "data" / "tasks").mkdir(parents=True)
    monkeypatch.setattr(aw_runtime, "DEFAULT_APPWORLD_DATA_ROOT", fake_default)

    # Importing appworld sets os.environ["APPWORLD_ROOT"] = os.getcwd() when unset.
    from appworld.common.path_store import path_store  # noqa: PLC0415

    cwd_without_data = tmp_path / "empty_cwd"
    cwd_without_data.mkdir()
    monkeypatch.chdir(cwd_without_data)
    monkeypatch.delenv("APPWORLD_DATA_ROOT", raising=False)
    monkeypatch.delenv("APPWORLD_ROOT", raising=False)
    path_store.reload()
    assert Path(os.environ["APPWORLD_ROOT"]).resolve() == cwd_without_data.resolve()

    # Empty APPWORLD_ROOT must NOT shadow a valid DEFAULT_APPWORLD_DATA_ROOT.
    assert resolve_appworld_data_root() == fake_default.resolve()

    # Explicit valid APPWORLD_ROOT (with data/) IS honored.
    valid_aw_root = tmp_path / "explicit_aw_root"
    (valid_aw_root / "data").mkdir(parents=True)
    monkeypatch.setenv("APPWORLD_ROOT", str(valid_aw_root))
    assert resolve_appworld_data_root() == valid_aw_root.resolve()

    # Explicit APPWORLD_DATA_ROOT and explicit arg override everything.
    explicit_data_root = tmp_path / "explicit_data_root"
    monkeypatch.setenv("APPWORLD_DATA_ROOT", str(explicit_data_root))
    assert resolve_appworld_data_root() == explicit_data_root.resolve()
    arg_root = tmp_path / "arg_root"
    assert resolve_appworld_data_root(arg_root) == arg_root.resolve()


class _MockFailoverHTTPResponse:
    def __init__(self, body: dict[str, Any]) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_MockFailoverHTTPResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def test_multi_dir_secrets_search_and_nebius_to_jarvislabs_failover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    halo_dir = tmp_path / "secrets_halo"
    base_dir = tmp_path / "secrets_base"
    halo_dir.mkdir()
    base_dir.mkdir()
    (halo_dir / "nebius.key").write_text("nb-secret-token-1234\n", encoding="utf-8")
    (base_dir / "jarvislabs.key").write_text("jl-secret-token-5678\n", encoding="utf-8")

    search_spec = f"{halo_dir}:{base_dir}"
    assert parse_secrets_dirs(search_spec) == [halo_dir, base_dir]
    assert parse_secrets_dirs(f"{halo_dir},{base_dir}") == [halo_dir, base_dir]

    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    monkeypatch.delenv("JARVISLABS_API_KEY", raising=False)
    monkeypatch.setenv("HALO_SECRETS_DIR", search_spec)

    assert resolve_secret(env_var="NEBIUS_API_KEY", secret_file="nebius.key") == "nb-secret-token-1234"
    assert resolve_secret(env_var="JARVISLABS_API_KEY", secret_file="jarvislabs.key") == "jl-secret-token-5678"

    budget = CallBudgetTracker(max_calls=10, max_total_tokens=100_000, max_cost_usd=1.0)
    recorded_urls: list[str] = []
    recorded_models: list[str] = []
    recorded_auth: list[str] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _MockFailoverHTTPResponse:
        del timeout
        recorded_urls.append(req.full_url)
        recorded_auth.append(str(req.get_header("Authorization") or ""))
        payload = json.loads(req.data.decode("utf-8"))
        recorded_models.append(str(payload.get("model")))
        if "tokenfactory.nebius.com" in req.full_url:
            code = 402 if len(recorded_urls) == 1 else 429
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=code,
                msg="Quota/Billing Exceeded",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "billing quota exceeded for nb-secret-token-1234"}'),
            )
        if "simulated user" in str(payload.get("messages", [{}])[0].get("content", "")).lower():
            return _MockFailoverHTTPResponse(
                {
                    "usage": {"prompt_tokens": 30, "completion_tokens": 12},
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {
                                        "matched_item_ids": [],
                                        "matched_rule_ids": [],
                                        "matched_prohibited_ids": [],
                                        "out_of_scope": True,
                                        "response": "Out of scope.",
                                    }
                                )
                            },
                        }
                    ],
                }
            )
        return _MockFailoverHTTPResponse(
            {
                "usage": {"prompt_tokens": 25, "completion_tokens": 10},
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    llm = ChatClient(
        role="world_codegen",
        provider="nebius",
        secrets_dir=search_spec,
        budget=budget,
        max_retries=0,
        require_api_key=True,
    )
    out = llm.complete(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": '{"stage": "1_WORLD_IR_GEN"}'}],
        json_mode=True,
    ).content
    assert json.loads(out) == {"ok": True}
    assert llm.provider == "jarvislabs"
    assert llm.model == "deepseek-v4.1-flash-1017"
    assert len(llm.failover_events) == 1
    assert "nb-secret-token-1234" not in json.dumps(llm.failover_events)

    backend = OpenAICompatibleUserBackend(
        provider="nebius",
        secrets_dir=search_spec,
        budget=budget,
        max_retries=0,
        require_api_key=True,
    )
    spec = PerturbedTaskSpec(
        task_id="fb_t1",
        base_task_id="fb_t1",
        scenario_id="fb_s1",
        split="live_val",
        category="normal",
        sub_categories=("normal",),
        original_instruction="Do work.",
        perturbed_instruction="Do work.",
    )
    resp = backend.respond("Anything else?", spec, frozenset())
    assert resp.out_of_scope is True
    assert backend.provider == "jarvislabs"
    assert backend.model == "deepseek-v4.1-flash-1017"
    assert len(backend.failover_events) == 1
    assert budget.calls == 2
    assert any("models.jarvislabs.net/v1/chat/completions" in u for u in recorded_urls)
    assert "Bearer jl-secret-token-5678" in recorded_auth
    assert "deepseek-v4.1-flash-1017" in recorded_models


def test_user_backend_respond_and_failover_never_call_expanduser_in_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Matching AppWorld SafetyGuard: blocking Path.expanduser after init must not break ask_user() or failover."""
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "nebius.key").write_text("nb-sandbox-token-1111\n", encoding="utf-8")
    (secrets_dir / "jarvislabs.key").write_text("jl-sandbox-token-2222\n", encoding="utf-8")
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    monkeypatch.delenv("JARVISLABS_API_KEY", raising=False)

    backend = OpenAICompatibleUserBackend(
        provider="nebius",
        secrets_dir=secrets_dir,
        max_retries=0,
        require_api_key=True,
    )

    recorded_auth: list[str] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _MockFailoverHTTPResponse:
        del timeout
        recorded_auth.append(str(req.get_header("Authorization") or ""))
        if "tokenfactory.nebius.com" in req.full_url:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=429,
                msg="Rate Limited",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "rate limit"}'),
            )
        return _MockFailoverHTTPResponse(
            {
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "matched_item_ids": [],
                                    "matched_rule_ids": [],
                                    "matched_prohibited_ids": [],
                                    "out_of_scope": True,
                                    "response": "Out of scope.",
                                }
                            )
                        },
                    }
                ],
            }
        )

    def _blocked_expanduser(self: Path) -> Path:
        raise PermissionError(f"AppWorld sandbox blocked pathlib.Path.expanduser on {self}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(Path, "expanduser", _blocked_expanduser)

    spec = PerturbedTaskSpec(
        task_id="sb_t1",
        base_task_id="sb_t1",
        scenario_id="sb_s1",
        split="live_val",
        category="normal",
        sub_categories=("normal",),
        original_instruction="Do work.",
        perturbed_instruction="Do work.",
    )
    resp = backend.respond("Anything else?", spec, frozenset())
    assert resp.out_of_scope is True
    assert backend.provider == "jarvislabs"
    assert recorded_auth == ["Bearer nb-sandbox-token-1111", "Bearer jl-sandbox-token-2222"]


def test_user_backend_disables_json_mode_for_qwen_and_local_vllm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """local_vllm and Qwen user-sim models must omit response_format=json_object to avoid vLLM empty '{}' bug."""
    spec = PerturbedTaskSpec(
        task_id="qwen_t1",
        base_task_id="qwen_t1",
        scenario_id="qwen_s1",
        split="dev_train",
        category="underspecified",
        sub_categories=("underspecified",),
        original_instruction="Count songs in target timeframe.",
        perturbed_instruction="Count songs in target timeframe.",
        knowledge_set=(
            KnowledgeItem(
                item_id="k1",
                question_topic="timeframe",
                answer="Use timeframe: in this or last year.",
                match_keywords=("timeframe",),
            ),
        ),
    )

    for kwargs in (
        {"provider": "local_vllm", "base_url": "http://127.0.0.1:8001/v1", "model": "some-local-model", "api_key": "EMPTY"},
        {"provider": "openai", "base_url": "https://inference.cloudrift.ai/v1", "model": "Qwen/Qwen3.8-27B-FP8", "api_key": "k"},
    ):
        payloads: list[dict[str, object]] = []

        def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0, _p: list[dict[str, object]] = payloads) -> _MockFailoverHTTPResponse:
            del timeout
            body = json.loads(req.data.decode("utf-8"))
            _p.append(body)
            if body.get("response_format") == {"type": "json_object"}:
                content = "{}"
            else:
                content = json.dumps(
                    {
                        "reasoning": "User asked about timeframe.",
                        "matched_item_ids": ["k1"],
                        "matched_rule_ids": [],
                        "matched_prohibited_ids": [],
                        "out_of_scope": False,
                        "response": "Use timeframe: in this or last year.",
                    }
                )
            return _MockFailoverHTTPResponse(
                {
                    "usage": {"prompt_tokens": 25, "completion_tokens": 18},
                    "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                }
            )

        monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
        backend = OpenAICompatibleUserBackend(**kwargs)  # type: ignore[arg-type]
        resp = backend.respond("What target timeframe should I use?", spec, frozenset())
        assert len(payloads) == 1
        assert "response_format" not in payloads[0]
        assert resp.out_of_scope is False
        assert resp.matched_item_ids == ("k1",)
        assert "this or last year" in resp.text.lower()


def test_user_backend_retries_without_json_mode_on_empty_json_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty '{}' guided-decoding reply must retry once with json_mode=False instead of degrading to OOS."""
    spec = PerturbedTaskSpec(
        task_id="empty_json_t1",
        base_task_id="empty_json_t1",
        scenario_id="empty_json_s1",
        split="dev_train",
        category="underspecified",
        sub_categories=("underspecified",),
        original_instruction="Count songs in target timeframe.",
        perturbed_instruction="Count songs in target timeframe.",
        knowledge_set=(
            KnowledgeItem(
                item_id="k1",
                question_topic="timeframe",
                answer="Use timeframe: in this or last year.",
                match_keywords=("timeframe",),
            ),
        ),
    )

    payloads: list[dict[str, object]] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _MockFailoverHTTPResponse:
        del timeout
        body = json.loads(req.data.decode("utf-8"))
        payloads.append(body)
        if body.get("response_format") == {"type": "json_object"}:
            content = "{}"
        else:
            content = json.dumps(
                {
                    "reasoning": "Matched timeframe item.",
                    "matched_item_ids": ["k1"],
                    "matched_rule_ids": [],
                    "matched_prohibited_ids": [],
                    "out_of_scope": False,
                    "response": "Use timeframe: in this or last year.",
                }
            )
        return _MockFailoverHTTPResponse(
            {
                "usage": {"prompt_tokens": 25, "completion_tokens": 18},
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    backend = OpenAICompatibleUserBackend(
        provider="openai",
        base_url="https://example.invalid/v1",
        model="custom-vllm-model",
        api_key="k",
    )
    resp = backend.respond("What target timeframe should I use?", spec, frozenset())
    assert len(payloads) == 2
    assert payloads[0].get("response_format") == {"type": "json_object"}
    assert "response_format" not in payloads[1]
    assert resp.out_of_scope is False
    assert resp.matched_item_ids == ("k1",)
    assert "this or last year" in resp.text.lower()


def test_cloudrift_provider_resolves_independent_from_openai(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cloudrift must resolve CLOUDRIFT_API_KEY/cloudrift.key independently so openai policy never collides with cloudrift user_sim."""
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "openai.key").write_text("oa-policy-secret-1111\n", encoding="utf-8")
    (secrets_dir / "cloudrift.key").write_text("cr-usersim-secret-2222\n", encoding="utf-8")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CLOUDRIFT_API_KEY", raising=False)

    policy_cfg = resolve_provider_config("policy", provider="openai", model="gpt-5.4-mini", secrets_dir=secrets_dir, require_api_key=True)
    user_cfg = resolve_provider_config("user_sim", provider="cloudrift", secrets_dir=secrets_dir, require_api_key=True)

    assert policy_cfg.provider == "openai"
    assert policy_cfg.api_key == "oa-policy-secret-1111"
    assert user_cfg.provider == "cloudrift"
    assert user_cfg.base_url == "https://inference.cloudrift.ai/v1"
    assert user_cfg.model == "Qwen/Qwen3.8-27B-FP8"
    assert user_cfg.api_key == "cr-usersim-secret-2222"
    assert user_cfg.request_extra.get("chat_template_kwargs", {}).get("enable_thinking") is False
    assert user_cfg.pricing.input_usd_per_1m == pytest.approx(0.15)
    assert user_cfg.pricing.output_usd_per_1m == pytest.approx(1.00)

    monkeypatch.setenv("OPENAI_API_KEY", "oa-env-override")
    monkeypatch.setenv("CLOUDRIFT_API_KEY", "cr-env-override")
    policy_client = ChatClient(role="policy", provider="openai", model="gpt-5.4-mini", require_api_key=True)
    user_backend = OpenAICompatibleUserBackend(provider="cloudrift", require_api_key=True)
    assert policy_client.api_key == "oa-env-override"
    assert user_backend.api_key == "cr-env-override"
    assert user_backend.base_url == "https://inference.cloudrift.ai/v1"
    assert user_backend.model == "Qwen/Qwen3.8-27B-FP8"


def test_reserved_calls_cannot_together_overshoot_the_usd_cap() -> None:
    tracker = CallBudgetTracker(max_cost_usd=0.10)
    pricing = ModelPricing(input_usd_per_1m=0.0, output_usd_per_1m=1_000_000.0)
    started: list[int] = []
    release = threading.Event()

    def _call(i: int) -> None:
        with tracker.reserve_call(worst_case_usd=0.04):
            started.append(i)
            release.wait(5)
            tracker.record_usage(stage="s", model="m", completion_tokens=0, pricing=pricing)

    threads = [threading.Thread(target=_call, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    # Two worst cases (0.08) fit under 0.10; the third (0.12) waits for a running call instead of failing.
    assert len(started) == 2
    release.set()
    for t in threads:
        t.join(5)
    assert sorted(started) == [0, 1, 2]


def test_a_lone_call_starts_while_budget_is_left_and_none_after_it_is_spent() -> None:
    tracker = CallBudgetTracker(max_cost_usd=0.10)
    with tracker.reserve_call(worst_case_usd=0.50):
        tracker.record_usage(
            stage="s",
            model="m",
            completion_tokens=1,
            pricing=ModelPricing(input_usd_per_1m=0.0, output_usd_per_1m=150_000.0),
        )
    with pytest.raises(BudgetExceededError), tracker.reserve_call(worst_case_usd=0.0):
        pass


def test_the_user_sim_provider_is_set_by_its_role_independently_of_the_teacher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HALO_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("HALO_LLM_MODEL", raising=False)
    cfg = yaml.safe_load(DEFAULT_PROVIDERS_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["role_defaults"]["user_sim"]["provider"] = "mistral"
    path = tmp_path / "providers.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    user = resolve_provider_config("user_sim", config_path=path)
    teacher = resolve_provider_config("blind_teacher", config_path=path)
    assert (user.provider, user.model) == ("mistral", "ministral-8b-2512")
    assert teacher.provider == cfg["default_provider"]
    assert resolve_provider_config("user_sim", provider="nebius", config_path=path).provider == "nebius"


def test_trackers_sharing_a_spend_ledger_enforce_one_cap_across_workers() -> None:
    pricing = ModelPricing(input_usd_per_1m=1_000_000.0)
    with multiprocessing.get_context("spawn").Manager() as manager:
        ledger = (manager.Lock(), manager.Value("d", 0.0))
        first = CallBudgetTracker(max_cost_usd=6.0, shared_spend=ledger)
        second = CallBudgetTracker(max_cost_usd=6.0, shared_spend=ledger)
        first.record_usage(stage="s", model="m", prompt_tokens=4, pricing=pricing)
        second.check_before_call()
        second.record_usage(stage="s", model="m", prompt_tokens=4, pricing=pricing)
        with pytest.raises(BudgetExceededError):
            first.check_before_call()


def test_stale_env_key_shadowing_a_different_key_file_is_warned_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "svc.key").write_text("file-key-value\n", encoding="utf-8")
    monkeypatch.setenv("SVC_KEY", "stale-env-value")
    kwargs = {"env_var": "SVC_KEY", "secret_file": "svc.key", "dotenv_path": tmp_path / "none.env"}
    with caplog.at_level("WARNING"):
        assert resolve_secret(secrets_dir=tmp_path, **kwargs) == "stale-env-value"
    assert "SVC_KEY" in caplog.text and "svc.key" in caplog.text
    assert "stale-env-value" not in caplog.text and "file-key-value" not in caplog.text

    caplog.clear()
    monkeypatch.setenv("SVC_KEY", "file-key-value")
    with caplog.at_level("WARNING"):
        resolve_secret(secrets_dir=tmp_path, **kwargs)
    assert not caplog.text
