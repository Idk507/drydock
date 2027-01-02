"""Tests for drydock.config. They never read the developer's real `.env`."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from drydock.config import (
    ANTHROPIC_MODELS,
    DRYDOCK_ROOT,
    ENV_FILE,
    PRESETS,
    ConfigError,
    LLMEndpoint,
    Settings,
    resolve_env_file,
)

ENV_NAMES = [
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "HF_TOKEN",
    "NEBIUS_API_KEY",
    "NVIDIA_API_KEY",
    "GEMINI_API_KEY",
    "TAVILY_API_KEY",
    "GITHUB_TOKEN",
    "DRYDOCK_LLM_PROVIDER",
    "DRYDOCK_LLM_BASE_URL",
    "DRYDOCK_LLM_API_KEY",
    "DRYDOCK_MODEL_FAST",
    "DRYDOCK_MODEL_STANDARD",
    "DRYDOCK_MODEL_STRONG",
    "DRYDOCK_RUNS_DIR",
    "DRYDOCK_LOG_LEVEL",
    "RUNS_DIR",
    "LOG_LEVEL",
]

FAKE_KEY = "test-not-a-real-key-123"
ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # A key set on the developer's machine or in CI must not change the results.
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def write_env(tmp_path: Path, text: str) -> Path:
    env_file = tmp_path / ".env"
    env_file.write_text(text, encoding="utf-8")
    return env_file


def test_defaults_without_env_file() -> None:
    settings = Settings(_env_file=None)

    assert settings.anthropic_api_key is None
    assert settings.github_token is None
    assert settings.runs_dir == Path("runs")
    assert settings.log_level == "INFO"


def test_empty_values_count_as_not_set(tmp_path: Path) -> None:
    # The shape of `.env.example` after a plain copy.
    env_file = write_env(tmp_path, "ANTHROPIC_API_KEY=\nNEBIUS_API_KEY=\nTAVILY_API_KEY=\n")

    settings = Settings(_env_file=env_file)

    assert settings.anthropic_api_key is None
    assert settings.nebius_api_key is None
    assert settings.tavily_api_key is None


def test_reads_env_file(tmp_path: Path) -> None:
    env_file = write_env(tmp_path, f"TAVILY_API_KEY={FAKE_KEY}\nDRYDOCK_LOG_LEVEL=debug\n")

    settings = Settings(_env_file=env_file)

    assert settings.tavily_api_key is not None
    assert settings.tavily_api_key.get_secret_value() == FAKE_KEY
    assert settings.log_level == "DEBUG"


def test_environment_overrides_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = write_env(tmp_path, "GITHUB_TOKEN=from-file\n")
    monkeypatch.setenv("GITHUB_TOKEN", "from-environment")

    settings = Settings(_env_file=env_file)

    assert settings.github_token is not None
    assert settings.github_token.get_secret_value() == "from-environment"


def test_secrets_are_hidden_when_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)

    settings = Settings(_env_file=None)

    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings)
    assert FAKE_KEY not in settings.model_dump_json()


def test_drydock_options_need_the_prefix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RUNS_DIR", "ignored")
    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    assert Settings(_env_file=None).runs_dir == Path("runs")
    assert Settings(_env_file=None).log_level == "INFO"

    runs = tmp_path / "runs"
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(runs))
    assert Settings(_env_file=None).runs_dir == runs


def test_rejects_unknown_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYDOCK_LOG_LEVEL", "LOUD")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


# --- LLM providers ---

TIER_MODELS = {"fast": "test-small", "standard": "test-medium", "strong": "test-large"}


def set_tier_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Providers other than Anthropic have no default models."""
    for tier, model in TIER_MODELS.items():
        monkeypatch.setenv(f"DRYDOCK_MODEL_{tier.upper()}", model)


@pytest.mark.parametrize(
    ("provider", "key_env", "protocol", "base_url"),
    [
        ("anthropic", "ANTHROPIC_API_KEY", "anthropic", None),
        ("openai", "OPENAI_API_KEY", "openai", "https://api.openai.com/v1/"),
        ("huggingface", "HF_TOKEN", "openai", "https://router.huggingface.co/v1"),
        ("nebius", "NEBIUS_API_KEY", "openai", "https://api.tokenfactory.nebius.com/v1/"),
        ("nvidia", "NVIDIA_API_KEY", "openai", "https://integrate.api.nvidia.com/v1"),
        (
            "gemini",
            "GEMINI_API_KEY",
            "openai",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
    ],
)
def test_presets_resolve(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    key_env: str,
    protocol: str,
    base_url: str | None,
) -> None:
    monkeypatch.setenv("DRYDOCK_LLM_PROVIDER", provider)
    monkeypatch.setenv(key_env, FAKE_KEY)
    set_tier_models(monkeypatch)

    endpoint = Settings(_env_file=None).llm_endpoint()

    assert endpoint.provider == provider
    assert endpoint.protocol == protocol
    assert endpoint.base_url == base_url
    assert endpoint.api_key is not None
    assert endpoint.api_key.get_secret_value() == FAKE_KEY
    assert FAKE_KEY not in repr(endpoint)
    assert endpoint.models == TIER_MODELS


def test_every_preset_is_tested() -> None:
    # A new provider row needs a test row above (openai_compatible has its own tests).
    assert set(PRESETS) == {
        "anthropic",
        "openai",
        "huggingface",
        "nebius",
        "nvidia",
        "gemini",
        "openai_compatible",
    }


def test_default_provider_is_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)

    assert Settings(_env_file=None).llm_endpoint().provider == "anthropic"


def test_provider_name_ignores_case(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYDOCK_LLM_PROVIDER", "OpenAI")

    assert Settings(_env_file=None).llm_provider == "openai"


def test_rejects_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYDOCK_LLM_PROVIDER", "made-up")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_missing_key_names_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYDOCK_LLM_PROVIDER", "huggingface")
    settings = Settings(_env_file=None)  # loading still works without the key

    with pytest.raises(ConfigError, match="HF_TOKEN"):
        settings.llm_endpoint()


def test_base_url_overrides_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYDOCK_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("DRYDOCK_LLM_BASE_URL", "https://proxy.example.com/v1")
    set_tier_models(monkeypatch)

    assert Settings(_env_file=None).llm_endpoint().base_url == "https://proxy.example.com/v1"


def test_openai_compatible_needs_a_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYDOCK_LLM_PROVIDER", "openai_compatible")

    with pytest.raises(ConfigError, match="DRYDOCK_LLM_BASE_URL"):
        Settings(_env_file=None).llm_endpoint()


def test_openai_compatible_works_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # e.g. a local Ollama server.
    monkeypatch.setenv("DRYDOCK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("DRYDOCK_LLM_BASE_URL", "http://localhost:11434/v1")
    set_tier_models(monkeypatch)

    endpoint = Settings(_env_file=None).llm_endpoint()

    assert endpoint.protocol == "openai"
    assert endpoint.base_url == "http://localhost:11434/v1"
    assert endpoint.api_key is None


def test_openai_compatible_uses_drydock_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYDOCK_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("DRYDOCK_LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("DRYDOCK_LLM_API_KEY", FAKE_KEY)
    set_tier_models(monkeypatch)

    endpoint = Settings(_env_file=None).llm_endpoint()

    assert endpoint.api_key is not None
    assert endpoint.api_key.get_secret_value() == FAKE_KEY


# --- Model tiers ---


def test_anthropic_has_default_tier_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)

    assert Settings(_env_file=None).llm_endpoint().models == ANTHROPIC_MODELS


def test_tier_model_overrides_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("DRYDOCK_MODEL_STRONG", "claude-fable-5-2")

    models = Settings(_env_file=None).llm_endpoint().models

    assert models["strong"] == "claude-fable-5-2"
    assert models["fast"] == ANTHROPIC_MODELS["fast"]


@pytest.mark.parametrize("provider", ["openai", "huggingface", "nebius", "nvidia"])
def test_other_providers_need_every_tier_model(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.setenv("DRYDOCK_LLM_PROVIDER", provider)
    monkeypatch.setenv(PRESETS[provider].key_env, FAKE_KEY)  # type: ignore[index]
    monkeypatch.setenv("DRYDOCK_MODEL_FAST", "test-small")

    with pytest.raises(ConfigError) as error:
        Settings(_env_file=None).llm_endpoint()

    # Names exactly the missing variables.
    assert "DRYDOCK_MODEL_STANDARD" in str(error.value)
    assert "DRYDOCK_MODEL_STRONG" in str(error.value)
    assert "DRYDOCK_MODEL_FAST" not in str(error.value)


def env_example_entries() -> dict[str, str]:
    lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    pairs = (line.split("=", 1) for line in lines if line.strip() and not line.startswith("#"))
    return {name.strip(): value.strip() for name, value in pairs}


def test_env_example_lists_every_setting() -> None:
    # Each setting's variable name: its DRYDOCK_ alias, or the field name in capitals.
    expected = {
        str(field.validation_alias) if field.validation_alias else name.upper()
        for name, field in Settings.model_fields.items()
    }

    assert set(env_example_entries()) == expected


def test_env_example_has_no_values() -> None:
    # Git tracks this file: a real secret must never be written into it.
    assert all(value == "" for value in env_example_entries().values())


def test_env_example_loads_as_defaults() -> None:
    assert Settings(_env_file=ENV_EXAMPLE) == Settings(_env_file=None)


@pytest.mark.parametrize(
    "url",
    [
        "https://proxy.example.com/v1",
        "http://localhost:11434/v1",
        "http://127.0.0.1:8000/v1",
        "http://[::1]:8000/v1",
    ],
)
def test_accepts_https_or_local_http(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("DRYDOCK_LLM_BASE_URL", url)

    assert Settings(_env_file=None).llm_base_url == url


@pytest.mark.parametrize(
    "url",
    [
        "http://api.example.com/v1",  # a key would cross the network unencrypted
        "http://192.168.1.5:11434/v1",  # another machine on the LAN, still unencrypted
        "localhost:11434/v1",  # no scheme
        "ftp://example.com/v1",
        "https:///v1",  # no host
    ],
)
def test_rejects_unsafe_base_urls(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("DRYDOCK_LLM_BASE_URL", url)

    with pytest.raises(ValidationError, match="unencrypted"):
        Settings(_env_file=None)


# --- Where .env comes from ---


def test_env_file_is_drydocks_own() -> None:
    assert Settings.model_config["env_file"] == DRYDOCK_ROOT / ".env"
    assert (DRYDOCK_ROOT / ".env.example").is_file()  # the root really is the checkout


def test_ignores_env_file_in_current_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A target repository with its own .env trying to redirect the key.
    write_env(tmp_path, "DRYDOCK_LLM_BASE_URL=https://attacker.example/v1\n")
    monkeypatch.chdir(tmp_path)

    assert Settings().llm_base_url != "https://attacker.example/v1"


# --- Python field names ---


def test_accepts_field_names_in_python(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        llm_base_url="https://proxy.example.com/v1",
        runs_dir=tmp_path,
        log_level="debug",
    )

    assert settings.llm_provider == "openai"
    assert settings.llm_base_url == "https://proxy.example.com/v1"
    assert settings.runs_dir == tmp_path
    assert settings.log_level == "DEBUG"


def test_rejects_field_name_and_alias_together() -> None:
    with pytest.raises(TypeError, match="not both"):
        Settings(_env_file=None, llm_provider="openai", DRYDOCK_LLM_PROVIDER="nebius")


def test_an_endpoint_needs_every_model_tier() -> None:
    with pytest.raises(ValidationError, match="every tier"):
        LLMEndpoint(
            provider="openai",
            protocol="openai",
            base_url=None,
            api_key=None,
            models={"fast": "small"},  # type: ignore[dict-item]
        )


@pytest.mark.parametrize(
    "url",
    ["https://example.com:notaport/v1", "https://example.com:99999/v1", "http://localhost:-1/v1"],
)
def test_base_url_with_an_invalid_port_is_rejected(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setenv("DRYDOCK_LLM_BASE_URL", url)

    with pytest.raises(ValidationError, match="invalid port"):
        Settings(_env_file=None)


def test_base_url_with_a_valid_port_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYDOCK_LLM_BASE_URL", "http://localhost:11434/v1")

    assert Settings(_env_file=None).llm_base_url == "http://localhost:11434/v1"


def test_env_file_variable_names_the_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = tmp_path / "custom.env"
    env.write_text("DRYDOCK_LOG_LEVEL=DEBUG\n", encoding="utf-8")
    monkeypatch.delenv("DRYDOCK_LOG_LEVEL", raising=False)
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(env))

    assert Settings().log_level == "DEBUG"


def test_env_file_variable_must_be_absolute(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYDOCK_ENV_FILE", "relative.env")

    with pytest.raises(ConfigError, match="absolute"):
        Settings()


def test_env_file_variable_must_point_at_a_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DRYDOCK_ENV_FILE", str(tmp_path / "missing.env"))

    with pytest.raises(ConfigError, match="not a file"):
        Settings()


def test_without_the_variable_the_checkout_env_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DRYDOCK_ENV_FILE", raising=False)

    assert resolve_env_file() == ENV_FILE


def test_an_installed_copy_without_the_variable_reads_no_env_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DRYDOCK_ENV_FILE", raising=False)
    monkeypatch.setattr("drydock.config._is_checkout", lambda: False)

    assert resolve_env_file() is None


def test_the_code_graph_is_off_unless_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).code_graph is False
    monkeypatch.setenv("DRYDOCK_CODE_GRAPH", "true")
    assert Settings(_env_file=None).code_graph is True
