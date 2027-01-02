"""Settings and secrets, read from the environment and `.env`.

This is the only module that reads environment variables. Secrets are `SecretStr`, so printing or
logging a `Settings` shows `**********`; code that really needs a value calls `.get_secret_value()`.

LLM providers: Drydock speaks two wire protocols, Anthropic's Messages API and OpenAI's Chat
Completions. Every provider other than Anthropic is reached through the OpenAI-compatible protocol
at its own base URL, so adding one is a new row in `PRESETS`, not a new client.

`.env` is read only from Drydock's own folder, never from the current directory: Drydock runs
against other people's repositories, and a `.env` in one of them must not be able to point a key
at a server of its choosing. An installed copy, which has no checkout, sets `DRYDOCK_ENV_FILE`
(an absolute path, in the real environment) to name its `.env`.
"""

import os
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    SecretStr,
    field_validator,
)
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from drydock.core.caps import AgentCaps, Caps, check_agent_names
from drydock.core.messages import FrozenModel, ModelPrice

# src/drydock/config.py -> the checkout root, where `.env.example` lives.
DRYDOCK_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = DRYDOCK_ROOT / ".env"
# For an installed (non-editable) copy, where DRYDOCK_ROOT is inside site-packages: point at the
# `.env` to use. Read from the process environment only, never from a `.env` file itself.
ENV_FILE_VARIABLE = "DRYDOCK_ENV_FILE"


def _is_checkout() -> bool:
    """True when Drydock runs from its source tree. An installed copy lives in site-packages,
    where `DRYDOCK_ROOT` is some unrelated shared folder whose `.env` must not be read."""
    return (DRYDOCK_ROOT / "pyproject.toml").is_file()


def resolve_env_file() -> Path | None:
    """The `.env` to read: `DRYDOCK_ENV_FILE` if set (absolute, must exist), else the checkout's
    own, else none (an installed copy then uses real environment variables only)."""
    chosen = os.environ.get(ENV_FILE_VARIABLE)
    if not chosen:
        return ENV_FILE if _is_checkout() else None
    path = Path(chosen)
    if not path.is_absolute():
        raise ConfigError(f"{ENV_FILE_VARIABLE} must be an absolute path, got {chosen!r}")
    if not path.is_file():
        raise ConfigError(f"{ENV_FILE_VARIABLE} points at {path}, which is not a file")
    return path


# Limits only, never keys or sandbox rules. Like `.env`, never read from the current directory.
CONFIG_FILE = DRYDOCK_ROOT / "drydock.toml"
CONFIG_FILE_VARIABLE = "DRYDOCK_CONFIG_FILE"
# What `[limits]` in that file may set.
FILE_LIMITS = (
    "patch_max_files",
    "patch_max_lines",
    "review_max_checks",
    "review_max_nits",
    "exec_timeout_s",
    "exec_max_timeout_s",
    "steward_max_attempts",
    "run_max_usd",
    "run_max_minutes",
    "run_max_tokens",
    "context_window",
)


def resolve_config_file() -> Path | None:
    """`DRYDOCK_CONFIG_FILE` if set (absolute, must exist), else the checkout's own, if any."""
    chosen = os.environ.get(CONFIG_FILE_VARIABLE)
    if not chosen:
        return CONFIG_FILE if _is_checkout() and CONFIG_FILE.is_file() else None
    path = Path(chosen)
    if not path.is_absolute() or not path.is_file():
        raise ConfigError(f"{CONFIG_FILE_VARIABLE} must be an absolute path to a file: {chosen!r}")
    return path


class _LimitsFile(PydanticBaseSettingsSource):
    """`drydock.toml`: the lowest of the sources, so environment variables and flags win."""

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False  # unused: `__call__` reads the whole file

    def __call__(self) -> dict[str, Any]:
        path = resolve_config_file()
        if path is None:
            return {}
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
            raise ConfigError(f"can't read {path}: {error}") from None
        limits = data.pop("limits", {})
        agents = data.pop("agents", {})
        unknown = [*data, *(k for k in limits if k not in FILE_LIMITS)]
        if unknown:
            raise ConfigError(f"{path} can't set {', '.join(sorted(unknown))}; see the README")
        found = {f"DRYDOCK_{key.upper()}": value for key, value in limits.items()}
        if agents:
            found["DRYDOCK_AGENT_LIMITS"] = agents
        return found


# Plain http:// is allowed only to this machine, so a key never crosses a network unencrypted.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
LLMProvider = Literal[
    "anthropic", "openai", "huggingface", "nebius", "nvidia", "gemini", "openai_compatible"
]
LLMProtocol = Literal["anthropic", "openai"]
SandboxBackend = Literal["docker", "openshell"]
# Agents ask for a tier, not a model id (docs/AGENTS.md); settings map tiers to ids.
ModelTier = Literal["fast", "standard", "strong"]
MODEL_TIERS: tuple[ModelTier, ...] = ("fast", "standard", "strong")


class ConfigError(ValueError):
    """A setting needed for the requested action is missing or wrong."""


# From Anthropic's current model list, checked 2026-12-05. Other providers have no defaults:
# their catalogues are large and change often, so DRYDOCK_MODEL_* must be set for them.
ANTHROPIC_MODELS: dict[ModelTier, str] = {
    "fast": "claude-haiku-5-5",
    "standard": "claude-sonnet-5-5",
    "strong": "claude-opus-5-5",
}


class _Preset(NamedTuple):
    protocol: LLMProtocol
    # None: use the SDK's default (Anthropic) or require DRYDOCK_LLM_BASE_URL (openai_compatible).
    base_url: str | None
    key_field: str
    key_env: str
    key_required: bool
    default_models: dict[ModelTier, str] | None = None


# Base URLs are from each provider's docs, checked 2026-12-05.
PRESETS: dict[LLMProvider, _Preset] = {
    "anthropic": _Preset(
        protocol="anthropic",
        base_url=None,
        key_field="anthropic_api_key",
        key_env="ANTHROPIC_API_KEY",
        key_required=True,
        default_models=ANTHROPIC_MODELS,
    ),
    "openai": _Preset(
        protocol="openai",
        base_url="https://api.openai.com/v1/",
        key_field="openai_api_key",
        key_env="OPENAI_API_KEY",
        key_required=True,
    ),
    "huggingface": _Preset(
        protocol="openai",
        base_url="https://router.huggingface.co/v1",
        key_field="hf_token",
        key_env="HF_TOKEN",
        key_required=True,
    ),
    "nebius": _Preset(
        protocol="openai",
        base_url="https://api.tokenfactory.nebius.com/v1/",
        key_field="nebius_api_key",
        key_env="NEBIUS_API_KEY",
        key_required=True,
    ),
    # NVIDIA's hosted API (build.nvidia.com). The base URL is the root: the SDK adds
    # /chat/completions itself.
    "nvidia": _Preset(
        protocol="openai",
        base_url="https://integrate.api.nvidia.com/v1",
        key_field="nvidia_api_key",
        key_env="NVIDIA_API_KEY",
        key_required=True,
    ),
    # Google's OpenAI-compatible endpoint (ai.google.dev/gemini-api/docs/openai, 2026-12-26).
    "gemini": _Preset(
        protocol="openai",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        key_field="gemini_api_key",
        key_env="GEMINI_API_KEY",
        key_required=True,
    ),
    # Groq, Together, Ollama, vLLM, LM Studio...: any server that speaks Chat Completions.
    # Local servers often need no key.
    "openai_compatible": _Preset(
        protocol="openai",
        base_url=None,
        key_field="llm_api_key",
        key_env="DRYDOCK_LLM_API_KEY",
        key_required=False,
    ),
}


Price = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class CustomPrice(FrozenModel):
    """A price the user gives for one model: USD per million tokens."""

    input: Price
    output: Price
    cache_read: Price
    cache_write: Price | None = None  # not given: a cache write costs as input

    def model_price(self) -> ModelPrice:
        write = self.input if self.cache_write is None else self.cache_write
        return ModelPrice(
            input=self.input, output=self.output, cache_read=self.cache_read, cache_write=write
        )


class LLMEndpoint(BaseModel):
    """Everything an LLM client needs to connect. Built by `Settings.llm_endpoint()`."""

    model_config = ConfigDict(frozen=True)

    provider: LLMProvider
    protocol: LLMProtocol
    base_url: str | None
    api_key: SecretStr | None
    models: dict[ModelTier, str]  # every tier is present (checked below); clients copy it
    context_windows: dict[ModelTier, PositiveInt] = Field(default_factory=dict)  # tokens
    prices: dict[str, ModelPrice] = Field(default_factory=dict)  # the user's, by model id

    @field_validator("models")
    @classmethod
    def _every_tier(cls, value: dict[ModelTier, str]) -> dict[ModelTier, str]:
        missing = [tier for tier in MODEL_TIERS if not value.get(tier)]
        if missing:
            raise ValueError(f"models needs an id for every tier; missing {missing}")
        return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # An absolute path: Drydock's own `.env`, wherever the process happens to run.
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        # `.env.example` has lines like `ANTHROPIC_API_KEY=`: treat them as "not set", not "".
        env_ignore_empty=True,
        # Other tools' variables in `.env` are not our business.
        extra="ignore",
        frozen=True,
    )

    # Secrets keep their standard names, matching `.env.example`. A missing key is not an
    # error here: it is reported when something needs it (`llm_endpoint()`, Tavily, GitHub).
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    hf_token: SecretStr | None = None
    nebius_api_key: SecretStr | None = None
    nvidia_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    github_token: SecretStr | None = None
    github_webhook_secret: SecretStr | None = None

    # Drydock's own options use a DRYDOCK_ prefix, so a generic LOG_LEVEL can't leak in.
    llm_provider: LLMProvider = Field(default="anthropic", validation_alias="DRYDOCK_LLM_PROVIDER")
    llm_base_url: str | None = Field(default=None, validation_alias="DRYDOCK_LLM_BASE_URL")
    llm_api_key: SecretStr | None = Field(default=None, validation_alias="DRYDOCK_LLM_API_KEY")
    # Model id per tier. Override the provider's default, or required where it has none.
    model_fast: str | None = Field(default=None, validation_alias="DRYDOCK_MODEL_FAST")
    model_standard: str | None = Field(default=None, validation_alias="DRYDOCK_MODEL_STANDARD")
    model_strong: str | None = Field(default=None, validation_alias="DRYDOCK_MODEL_STRONG")
    # Tokens a model can hold; a long run is compacted at about 80% of it. Per model id in
    # `context_windows` (JSON), with `context_window` for the rest.
    context_window: PositiveInt = Field(default=128_000, validation_alias="DRYDOCK_CONTEXT_WINDOW")
    context_windows: dict[str, PositiveInt] = Field(
        default_factory=dict, validation_alias="DRYDOCK_CONTEXT_WINDOWS"
    )
    # USD prices by model id (JSON), for models without a built-in one, or to replace one.
    model_prices: dict[str, CustomPrice] = Field(
        default_factory=dict, validation_alias="DRYDOCK_MODEL_PRICES"
    )
    # Claude's safety classifiers can decline a request; with this on, the API re-runs a declined
    # request on another model server-side (only for models that support it).
    anthropic_fallbacks: bool = Field(default=True, validation_alias="DRYDOCK_ANTHROPIC_FALLBACKS")
    # What runs a target repository's code. `openshell` is opt-in: it can't cap disk use.
    sandbox: SandboxBackend = Field(default="docker", validation_alias="DRYDOCK_SANDBOX")
    runs_dir: Path = Field(default=Path("runs"), validation_alias="DRYDOCK_RUNS_DIR")
    log_level: LogLevel = Field(default="INFO", validation_alias="DRYDOCK_LOG_LEVEL")
    # Remember fixes and failures between runs, in memory.db beside the runs.
    memory: bool = Field(default=True, validation_alias="DRYDOCK_MEMORY")
    # Give the localizer, fixers and solver a read-only lookup of callers, definitions and
    # imports. Off by default: it has not been shown to help.
    code_graph: bool = Field(default=False, validation_alias="DRYDOCK_CODE_GRAPH")
    # A ceiling for one whole run, on top of each agent's own budget.
    run_max_usd: PositiveFloat = Field(default=10.0, validation_alias="DRYDOCK_RUN_MAX_USD")
    run_max_minutes: PositiveFloat = Field(default=90.0, validation_alias="DRYDOCK_RUN_MAX_MINUTES")
    # Bounds a run whose model has no listed price, where the dollar limit counts nothing.
    run_max_tokens: PositiveInt = Field(
        default=5_000_000, validation_alias="DRYDOCK_RUN_MAX_TOKENS"
    )
    # Caps with the built-in values as defaults; also settable in drydock.toml.
    patch_max_files: PositiveInt = Field(default=5, validation_alias="DRYDOCK_PATCH_MAX_FILES")
    patch_max_lines: PositiveInt = Field(default=200, validation_alias="DRYDOCK_PATCH_MAX_LINES")
    review_max_checks: PositiveInt = Field(default=20, validation_alias="DRYDOCK_REVIEW_MAX_CHECKS")
    review_max_nits: NonNegativeInt = Field(default=5, validation_alias="DRYDOCK_REVIEW_MAX_NITS")
    # One command in the sandbox; the ceiling is the sandbox policy's own.
    exec_timeout_s: float = Field(
        default=600, gt=0, le=3600, validation_alias="DRYDOCK_EXEC_TIMEOUT_S"
    )
    # Caps every sandbox command. Unset: agents may ask for 1800, or `exec_timeout_s` if longer.
    exec_max_timeout_s: float | None = Field(
        default=None, gt=0, le=3600, validation_alias="DRYDOCK_EXEC_MAX_TIMEOUT_S"
    )
    steward_max_attempts: PositiveInt = Field(
        default=3, validation_alias="DRYDOCK_STEWARD_MAX_ATTEMPTS"
    )
    agent_limits: dict[str, AgentCaps] = Field(
        default_factory=dict, validation_alias="DRYDOCK_AGENT_LIMITS"
    )

    @field_validator("agent_limits")
    @classmethod
    def _known_agents(cls, value: dict[str, AgentCaps]) -> dict[str, AgentCaps]:
        check_agent_names(value)
        return value

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return init_settings, env_settings, dotenv_settings, _LimitsFile(settings_cls)

    def caps(self) -> Caps:
        return Caps(
            patch_max_files=self.patch_max_files,
            patch_max_lines=self.patch_max_lines,
            review_max_checks=self.review_max_checks,
            review_max_nits=self.review_max_nits,
            agents=self.agent_limits,
        )

    def __init__(self, **values: Any) -> None:
        # Let Python callers write `Settings(llm_provider="openai")`. This is done here, not with
        # `validate_by_name`, because that would also let a bare LLM_PROVIDER environment
        # variable through and undo the DRYDOCK_ prefix rule.
        for name, field in type(self).model_fields.items():
            alias = field.validation_alias
            if name in values and isinstance(alias, str):
                if alias in values:
                    raise TypeError(f"give {name} or {alias}, not both")
                values[alias] = values.pop(name)
        # Tests pass `_env_file=None` to skip `.env`; otherwise honour DRYDOCK_ENV_FILE.
        values.setdefault("_env_file", resolve_env_file())
        super().__init__(**values)

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: object) -> object:
        # Accept `debug` as well as `DEBUG`.
        return value.upper() if isinstance(value, str) else value

    @field_validator("llm_provider", "sandbox", mode="before")
    @classmethod
    def _lower_name(cls, value: object) -> object:
        # Accept `OpenAI` as well as `openai`.
        return value.lower() if isinstance(value, str) else value

    @field_validator("llm_base_url")
    @classmethod
    def _check_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return value
        url = urlsplit(value)
        try:
            url.port  # noqa: B018  # raises ValueError for a non-numeric or out-of-range port
        except ValueError:
            raise ValueError("DRYDOCK_LLM_BASE_URL has an invalid port") from None
        if url.scheme == "https" and url.hostname:
            return value
        if url.scheme == "http" and url.hostname in LOCAL_HOSTS:
            return value
        raise ValueError(
            "DRYDOCK_LLM_BASE_URL must be an https:// URL, or http:// to localhost, "
            "127.0.0.1 or [::1], so keys never travel unencrypted"
        )

    def llm_endpoint(self) -> LLMEndpoint:
        """Resolve the chosen provider to a URL and key, or say exactly what is missing."""
        preset = PRESETS[self.llm_provider]
        base_url = self.llm_base_url or preset.base_url
        if base_url is None and self.llm_provider == "openai_compatible":
            raise ConfigError(
                "DRYDOCK_LLM_PROVIDER=openai_compatible needs DRYDOCK_LLM_BASE_URL, "
                "e.g. http://localhost:11434/v1 for Ollama."
            )

        api_key: SecretStr | None = getattr(self, preset.key_field)
        if api_key is None and preset.key_required:
            raise ConfigError(
                f"DRYDOCK_LLM_PROVIDER={self.llm_provider} needs {preset.key_env} "
                "in the environment or in .env."
            )

        defaults = preset.default_models or {}
        models: dict[ModelTier, str] = {}
        missing: list[str] = []
        for tier in MODEL_TIERS:
            model = getattr(self, f"model_{tier}") or defaults.get(tier)
            if model is None:
                missing.append(f"DRYDOCK_MODEL_{tier.upper()}")
            else:
                models[tier] = model
        if missing:
            raise ConfigError(
                f"DRYDOCK_LLM_PROVIDER={self.llm_provider} has no default models: "
                f"set {', '.join(missing)} to model ids from the provider's catalogue."
            )

        return LLMEndpoint(
            provider=self.llm_provider,
            protocol=preset.protocol,
            base_url=base_url,
            models=models,
            api_key=api_key,
            context_windows={
                tier: self.context_windows.get(model, self.context_window)
                for tier, model in models.items()
            },
            prices={model: price.model_price() for model, price in self.model_prices.items()},
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The process-wide settings, read once. Tests build `Settings(...)` directly instead."""
    return Settings()
