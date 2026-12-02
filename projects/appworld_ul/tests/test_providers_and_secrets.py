"""Offline tests for config-driven providers, portable secret loader, zero hardcoded URLs/models, and APPWORLD_ROOT fix."""

import os
import re
from pathlib import Path

import pytest

import projects.appworld_ul.appworld_ul.runtime as aw_runtime
from projects.appworld_ul.appworld_ul.runtime import resolve_appworld_data_root
from projects.appworld_ul.compiler.prose import OpenAICompatibleLLM
from projects.appworld_ul.compiler.providers import (
    BudgetExceededError,
    CallBudgetTracker,
    load_provider_registry,
    resolve_provider_config,
)
from projects.appworld_ul.compiler.secrets import (
    SecretNotFoundError,
    parse_toml_or_ini_secrets,
    redact_secrets,
    resolve_secret,
)
from projects.appworld_ul.scripts.run_eval import _resolve_local_endpoints
from projects.appworld_ul.synthetic.paraphraser import NebiusParaphraser
from projects.appworld_ul.user_sim.simulator import LocalVLLMUserBackend, OpenAICompatibleUserBackend

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_PROD_URL_RE = re.compile(r"https?://", re.IGNORECASE)
_FORBIDDEN_PROD_MODEL_OR_HOST_RE = re.compile(
    r"(?:Qwen/|DeepSeek-|GLM-|gpt-4|gpt-5|claude-|Llama-|mistral-|local-user-sim|local-policy|"
    r"tokenfactory\.nebius\.com|inference\.baseten\.co|openrouter\.ai|api\.firecrawl\.dev|"
    r"api\.openai\.com|api\.mistral\.ai|api\.meta\.ai|us\.whitecircle\.com|127\.0\.0\.1)",
    re.IGNORECASE,
)
_PERSONAL_PATH_RE = re.compile(r"(?:/" + r"home/bhagwat|/" + r"Users/bhagwat)")


def test_zero_hardcoded_urls_models_and_personal_paths_in_project() -> None:
    prod_dirs = ("compiler", "synthetic", "user_sim", "appworld_ul", "scripts", "eval", "metrics", "scaffold")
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
            if _FORBIDDEN_PROD_URL_RE.search(line):
                url_hits.append(f"{path.relative_to(PROJECT_ROOT)}:{idx}: {line.strip()}")
            if _FORBIDDEN_PROD_MODEL_OR_HOST_RE.search(line):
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
        if path.name == "AUDIT_REPORT.md":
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

    for role in ("world_codegen", "task_codegen", "prose_gen", "user_sim", "paraphraser", "judge"):
        cfg = resolve_provider_config(role, provider="nebius")
        assert cfg.base_url.endswith("/v1")
        assert cfg.model
        assert cfg.timeout_s > 0
        assert cfg.max_tokens > 0
        assert cfg.api_key_env == "NEBIUS_API_KEY"
        assert cfg.secret_file == "nebius.key"

    assert resolve_provider_config("world_codegen", provider="nebius").max_tokens == 12288
    assert resolve_provider_config("user_sim", provider="nebius").max_tokens == 512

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
    llm = OpenAICompatibleLLM(role="world_codegen")
    assert llm.base_url == resolve_provider_config("world_codegen").base_url
    assert llm.model == resolve_provider_config("world_codegen").model
    assert LocalVLLMUserBackend().base_url.endswith(":8001/v1")
    assert OpenAICompatibleUserBackend().model == resolve_provider_config("user_sim").model
    assert NebiusParaphraser().model == resolve_provider_config("paraphraser", provider="nebius").model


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
