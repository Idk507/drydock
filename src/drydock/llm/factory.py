"""Picks the LLM client for the configured provider.

This is the one place that knows which client class goes with which protocol. Everything else
asks for `create_client()` and gets an `LLMClient`.
"""

from drydock.config import Settings, get_settings
from drydock.llm.client import LLMClient


def create_client(settings: Settings | None = None) -> LLMClient:
    """The client for `settings.llm_provider` (the cached app settings by default).

    Raises `ConfigError` if the provider isn't fully configured (missing key or model ids).
    """
    settings = settings or get_settings()
    endpoint = settings.llm_endpoint()
    # Imported here so only the SDK that is actually used gets loaded.
    if endpoint.protocol == "anthropic":
        from drydock.llm.anthropic_client import AnthropicClient

        return AnthropicClient(endpoint, fallbacks=settings.anthropic_fallbacks)
    from drydock.llm.openai_compat import OpenAICompatClient

    return OpenAICompatClient(endpoint)
