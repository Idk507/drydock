"""The Chat Completions client: OpenAI and every server that speaks its API.

OpenAI, Hugging Face, Nebius, Groq, Together, Ollama, vLLM... differ only in base URL, key and
model ids, all of which `Settings.llm_endpoint()` supplies. These servers don't all support the
same extras, so this client sends the smallest common request and reads the reply forgivingly.
"""

import asyncio
import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

import openai
from openai import DEFAULT_MAX_RETRIES, AsyncOpenAI

from drydock.config import LLMEndpoint, ModelTier
from drydock.core.messages import Message, ToolCall, Usage, thaw_json
from drydock.llm.client import (
    DEFAULT_CONTEXT_WINDOW,
    LLMError,
    LLMResponse,
    LLMStopReason,
    ToolDefinition,
    redact_key,
    wire_name,
    wire_name_map,
)

PROTOCOL = "openai"

_STOP_REASONS: dict[str, LLMStopReason] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


# --- Drydock messages -> Chat Completions request ---


def build_request(
    messages: Sequence[Message],
    tools: Sequence[ToolDefinition],
    *,
    provider: str,
    model: str,
    max_tokens: int,
    require_tool: str | None = None,
) -> dict[str, Any]:
    """Keyword arguments for `client.chat.completions.create(...)`."""
    request: dict[str, Any] = {
        "model": model,
        "messages": [_convert_message(message, provider) for message in messages],
    }
    # OpenAI's newer models only take `max_completion_tokens`; many other servers only know
    # the older `max_tokens`.
    request["max_completion_tokens" if provider == "openai" else "max_tokens"] = max_tokens
    if tools:
        wire_name_map(tools)  # raises if two tools would share a provider-side name
        request["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": wire_name(tool.name),
                    "description": tool.description,
                    "parameters": thaw_json(tool.input_schema),
                },
            }
            for tool in tools
        ]
        if require_tool is not None:
            forced = {"name": wire_name(require_tool)}
            request["tool_choice"] = {"type": "function", "function": forced}
    return request


def _convert_message(message: Message, provider: str) -> dict[str, Any]:
    if message.role == "tool":
        assert message.tool_result is not None  # guaranteed by Message
        content = message.tool_result.content
        if message.tool_result.is_error:
            content = f"Error: {content}"  # the API has no error flag
        return {"role": "tool", "tool_call_id": message.tool_result.call_id, "content": content}

    converted: dict[str, Any] = {"role": message.role, "content": message.text}
    if message.tool_calls:
        converted["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": wire_name(call.name),
                    "arguments": json.dumps(thaw_json(call.arguments)),
                },
            }
            for call in message.tool_calls
        ]
        if provider == "gemini":  # other servers may refuse a field they don't know
            for sent, call in zip(converted["tool_calls"], message.tool_calls, strict=True):
                if call.signature:
                    sent["extra_content"] = {"google": {"thought_signature": call.signature}}
    elif message.text is None:
        converted["content"] = ""  # another provider's reply that held only its own blocks
    return converted


# --- Chat Completions reply -> LLMResponse ---


def parse_response(
    reply: Mapping[str, Any],
    *,
    provider: str,
    model: str,
    tools: Sequence[ToolDefinition] = (),
) -> LLMResponse:
    """Build an `LLMResponse` from a reply (as a plain dict). `model` is the one requested."""
    choices = reply.get("choices")
    if not choices:
        raise LLMError(f"{provider} returned no choices", provider=provider, retryable=True)
    message = choices[0].get("message") or {}
    finish = str(choices[0].get("finish_reason"))
    stop = _STOP_REASONS.get(finish, "other")

    tool_calls = _parse_tool_calls(
        message.get("tool_calls") or [],
        provider=provider,
        names=wire_name_map(tools),
        cut_off=stop == "max_tokens",
    )
    # Some servers say "stop" even when they ask for tools.
    if tool_calls and stop == "end_turn":
        stop = "tool_use"
    elif not tool_calls and stop == "tool_use":
        stop = "other"

    text = message.get("content") or None
    if message.get("refusal"):
        stop = "refusal"
        text = text or message["refusal"]
    empty = text is None and not tool_calls
    if empty:
        text = f"[no content returned; finish_reason={finish}]"

    usage = reply.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    cache_read = details.get("cached_tokens") or 0
    cache_write = details.get("cache_write_tokens") or 0
    # `prompt_tokens` includes the cached ones; Usage counts them separately.
    uncached = max((usage.get("prompt_tokens") or 0) - cache_read - cache_write, 0)

    return LLMResponse(
        message=Message(role="assistant", text=text, tool_calls=tool_calls),
        stop_reason=stop,
        empty=empty,
        usage=Usage(
            input_tokens=uncached,
            output_tokens=usage.get("completion_tokens") or 0,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
        ),
        model=str(reply.get("model") or model),
    )


def _parse_tool_calls(
    raw_calls: Sequence[Mapping[str, Any]],
    *,
    provider: str,
    names: Mapping[str, str],
    cut_off: bool,
) -> tuple[ToolCall, ...]:
    calls: list[ToolCall] = []
    seen: set[str] = set()
    for raw in raw_calls:
        function = raw.get("function") or {}
        name = str(function.get("name") or "")
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError:
            arguments = None
        if not name or not isinstance(arguments, dict):
            if cut_off:
                continue  # half-written when the token limit hit; stop_reason says so
            raise LLMError(
                f"{provider} returned a malformed tool call for {name or '(no name)'}",
                provider=provider,
                retryable=True,  # the model may get it right on another try
            )
        call_id = str(raw.get("id") or "")
        if not call_id or call_id in seen:  # some local servers omit or repeat ids
            call_id = f"call_{uuid.uuid4().hex}"
        seen.add(call_id)
        google = (raw.get("extra_content") or {}).get("google") or {}
        calls.append(
            ToolCall(
                id=call_id,
                name=names.get(name, name),
                arguments=arguments,
                signature=google.get("thought_signature"),
            )
        )
    return tuple(calls)


# --- Errors ---


def _detail(error: openai.APIStatusError) -> tuple[str, bool]:
    """The server's own message (Gemini sends its error inside a list), and whether it is a
    per-day quota."""
    body = error.body[0] if isinstance(error.body, list) and error.body else error.body
    inner = body.get("error") if isinstance(body, dict) else None
    text = inner.get("message") if isinstance(inner, dict) else None
    if not isinstance(text, str) or not text:
        return error.message, False
    return text[:400], "PerDay" in json.dumps(inner) or "per day" in text.lower()


def map_error(error: openai.OpenAIError, *, provider: str) -> LLMError:
    """Wrap an SDK error. The SDK has already retried; `retryable` says if later may work."""
    if isinstance(error, openai.APIStatusError):
        status = error.status_code
        message, per_day = _detail(error)
        return LLMError(
            f"{provider} API error {status}: {message}",
            provider=provider,
            status_code=status,
            # A per-day quota stays used up for hours, so waiting and retrying is wasted effort.
            retryable=(status in (408, 409, 429) or status >= 500) and not per_day,
        )
    if isinstance(error, openai.APIConnectionError):  # includes timeouts
        return LLMError(
            f"Could not reach {provider}: {error.message}", provider=provider, retryable=True
        )
    return LLMError(f"{provider} client error: {error}", provider=provider)


GEMINI_CONCURRENCY = 2  # requests in flight at once; a free key allows a few per minute


# --- The client ---


class OpenAICompatClient:
    """`LLMClient` for any Chat Completions server."""

    def __init__(self, endpoint: LLMEndpoint, *, sdk: AsyncOpenAI | None = None) -> None:
        if endpoint.protocol != PROTOCOL:
            raise ValueError(
                f"OpenAICompatClient needs an openai endpoint, got {endpoint.protocol}"
            )
        self._provider = endpoint.provider
        self._windows = dict(endpoint.context_windows)
        self.prices = dict(endpoint.prices)
        self._models = dict(endpoint.models)  # our own copy: later changes can't reroute calls
        self._key = endpoint.api_key.get_secret_value() if endpoint.api_key else None
        if sdk is None:
            # Local servers need no key but the SDK insists on one. The placeholder also stops
            # the SDK picking up OPENAI_API_KEY and sending it to someone else's server.
            sdk = AsyncOpenAI(
                api_key=self._key or "not-needed",
                base_url=endpoint.base_url,
                # Gemini's free tier allows few requests a minute and names no wait, so the
                # SDK's two quick retries give up too soon. Ten span about a minute.
                max_retries=10 if endpoint.provider == "gemini" else DEFAULT_MAX_RETRIES,
            )
        self._sdk = sdk
        # Parallel agents (four explorers at triage) burst past a free Gemini key's per-minute
        # limit and every retry lands together, so a few at a time go out instead.
        self._gate = asyncio.Semaphore(GEMINI_CONCURRENCY) if self._provider == "gemini" else None

    def context_window(self, model_tier: ModelTier) -> int:
        return self._windows.get(model_tier, DEFAULT_CONTEXT_WINDOW)

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition] = (),
        model_tier: ModelTier,
        max_tokens: int,
        require_tool: str | None = None,
    ) -> LLMResponse:
        model = self._models[model_tier]
        request = build_request(
            messages,
            tools,
            provider=self._provider,
            model=model,
            max_tokens=max_tokens,
            require_tool=require_tool,
        )
        try:
            # Not streamed: support for streamed tool calls and usage varies between servers.
            if self._gate is None:
                completion = await self._sdk.chat.completions.create(**request)
            else:
                async with self._gate:
                    completion = await self._sdk.chat.completions.create(**request)
        except openai.OpenAIError as error:
            wrapped = map_error(error, provider=self._provider)
            # A server that echoes the key back must not leak it, here or via the chained error.
            leaked = redact_key(wrapped, self._key)
            raise wrapped from (None if leaked else error)
        if not isinstance(completion, openai.BaseModel):
            raise LLMError(
                f"{self._provider} did not return JSON; check the base URL", provider=self._provider
            )
        return parse_response(
            completion.to_dict(), provider=self._provider, model=model, tools=tools
        )
