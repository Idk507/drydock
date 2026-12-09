"""Tests for drydock.llm.factory."""

import subprocess
import sys

import pytest

from drydock.config import ConfigError, Settings
from drydock.llm.anthropic_client import AnthropicClient
from drydock.llm.factory import create_client
from drydock.llm.openai_compat import OpenAICompatClient

TIERS = {"model_fast": "small", "model_standard": "medium", "model_strong": "large"}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Keys on the developer's machine or in CI must not change the results.
    for name in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "HF_TOKEN",
        "NEBIUS_API_KEY",
        "NVIDIA_API_KEY",
        "DRYDOCK_LLM_PROVIDER",
        "DRYDOCK_LLM_BASE_URL",
        "DRYDOCK_LLM_API_KEY",
        "DRYDOCK_MODEL_FAST",
        "DRYDOCK_MODEL_STANDARD",
        "DRYDOCK_MODEL_STRONG",
        "DRYDOCK_ANTHROPIC_FALLBACKS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_anthropic_provider_gets_the_anthropic_client() -> None:
    settings = Settings(_env_file=None, llm_provider="anthropic", anthropic_api_key="k")

    assert isinstance(create_client(settings), AnthropicClient)


@pytest.mark.parametrize(
    "extra",
    [
        {"llm_provider": "openai", "openai_api_key": "k"},
        {"llm_provider": "huggingface", "hf_token": "k"},
        {"llm_provider": "nvidia", "nvidia_api_key": "k"},
        {"llm_provider": "openai_compatible", "llm_base_url": "http://localhost:11434/v1"},
    ],
)
def test_every_other_provider_gets_the_openai_compatible_client(extra: dict[str, str]) -> None:
    settings = Settings(_env_file=None, **TIERS, **extra)

    assert isinstance(create_client(settings), OpenAICompatClient)


def test_a_missing_key_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        create_client(Settings(_env_file=None, llm_provider="anthropic"))


def test_importing_the_factory_loads_no_vendor_sdk() -> None:
    # In a fresh interpreter: sys.modules here already holds whatever other tests imported.
    code = (
        "import sys; import drydock.llm.factory; "
        "print(sorted(m for m in ('anthropic', 'openai') if m in sys.modules))"
    )

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.stdout.strip() == "[]", result.stderr
