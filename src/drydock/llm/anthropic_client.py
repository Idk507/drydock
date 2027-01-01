"""The Claude client, built on the official `anthropic` SDK.

This is one of two files that import a vendor SDK (the other is `openai_compat.py`). It turns
Drydock's neutral messages into a Messages API request and the reply back into an `LLMResponse`.
The translation is in plain functions over plain dicts, so it is tested without the network.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import anthropic
from anthropic import AsyncAnthropic

from drydock.config import LLMEndpoint, ModelTier
from drydock.core.messages import Message, ProviderBlocks, ToolCall, Usage, thaw_json
from drydock.llm.client import (
    DEFAULT_CONTEXT_WINDOW,
    AttemptUsage,
    LLMError,
    LLMResponse,
    LLMStopReason,
    ToolDefinition,
    redact_key,
    wire_name,
    wire_name_map,
)

PROTOCOL = "anthropic"

# Models that accept the server-side `fallbacks` parameter. Claude Haiku 5.5 has no server-side
# fallback and unknown (user-chosen) models are left alone.
FALLBACK_MODELS = frozenset(
    {
        "claude-fable-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-opus-5",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
    }
)
FALLBACK_BETA = "server-side-fallback-2026-07-01"

_STOP_REASONS: dict[str, LLMStopReason] = {
    "end_turn": "end_turn",
    "stop_sequence": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "context_window",
    "refusal": "refusal",
}


# --- Drydock messages -> Messages API request ---


def build_request(
    messages: Sequence[Message],
    tools: Sequence[ToolDefinition],
    *,
    model: str,
    max_tokens: int,
    fallbacks: bool,
) -> dict[str, Any]:
    """Keyword arguments for `client.beta.messages.stream(...)`."""
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": _convert_messages(messages, model),
        # Caches the growing conversation prefix, which an agent loop re-sends every turn.
        "cache_control": {"type": "ephemeral"},
    }
    system = "\n\n".join(m.text for m in messages if m.role == "system" and m.text)
    if system:
        request["system"] = system
    if tools:
        wire_name_map(tools)  # raises if two tools would share a provider-side name
        request["tools"] = [
            {
                "name": wire_name(tool.name),
                "description": tool.description,
                "input_schema": thaw_json(tool.input_schema),
            }
            for tool in tools
        ]
    if fallbacks and model in FALLBACK_MODELS:
        request["betas"] = [FALLBACK_BETA]
        request["fallbacks"] = "default"
    return request


def _convert_messages(messages: Sequence[Message], model: str) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    previous_was_tool_result = False
    for message in messages:
        if message.role == "system":
            continue  # goes to the top-level `system` field
        is_tool_result = message.role == "tool"
        if message.role == "user":
            converted.append({"role": "user", "content": message.text})
        elif message.role == "assistant":
            converted.append({"role": "assistant", "content": _assistant_content(message, model)})
        else:  # tool: parallel results must share one user message
            assert message.tool_result is not None  # guaranteed by Message
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": message.tool_result.call_id,
                "content": message.tool_result.content,
            }
            if message.tool_result.is_error:
                block["is_error"] = True
            if previous_was_tool_result:
                converted[-1]["content"].append(block)
            else:
                converted.append({"role": "user", "content": [block]})
        previous_was_tool_result = is_tool_result
    return converted


def _assistant_content(message: Message, model: str) -> list[dict[str, Any]]:
    blocks = message.provider_blocks
    if blocks is not None and blocks.protocol == PROTOCOL and blocks.model == model:
        # The model's own content (thinking blocks included), exactly as it was returned.
        return [thaw_json(block) for block in blocks.blocks]
    # Another model, or another provider, wrote it: send what agents can see.
    content: list[dict[str, Any]] = []
    if message.text:
        content.append({"type": "text", "text": message.text})
    for call in message.tool_calls:
        content.append(
            {
                "type": "tool_use",
                "id": call.id,
                "name": wire_name(call.name),
                "input": thaw_json(call.arguments),
            }
        )
    if not content:
        # A reply that held only thinking blocks, now going to a model that can't read them.
        # The API rejects an empty assistant turn.
        content.append({"type": "text", "text": "[no visible content]"})
    return content


def _echoable(before: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What may be sent back from before the last `fallback` block: text, earlier switch points
    and server tools that have their result. Thinking and tool calls of a declined attempt may
    not."""
    answered = {b.get("tool_use_id") for b in before}
    return [
        block
        for block in before
        if block.get("type") in ("text", "fallback")
        or (block.get("type") == "server_tool_use" and block.get("id") in answered)
        or (str(block.get("type")).endswith("_tool_result") and block.get("type") != "tool_result")
    ]


# --- Messages API reply -> LLMResponse ---


def parse_response(reply: Mapping[str, Any], tools: Sequence[ToolDefinition] = ()) -> LLMResponse:
    """Build an `LLMResponse` from a Messages API reply (as a plain dict)."""
    names = wire_name_map(tools)  # "fs__read" -> "fs.read"
    blocks: list[dict[str, Any]] = list(reply.get("content") or [])
    stop = _STOP_REASONS.get(str(reply.get("stop_reason")), "other")

    # After a fallback, only what follows the last `fallback` block is the answer that counts.
    fallback_at = max((i for i, b in enumerate(blocks) if b.get("type") == "fallback"), default=-1)
    answer = blocks[fallback_at + 1 :]

    text = "".join(b.get("text", "") for b in answer if b.get("type") == "text") or None
    tool_calls = tuple(
        ToolCall(id=b["id"], name=names.get(b["name"], b["name"]), arguments=b.get("input") or {})
        for b in answer
        if b.get("type") == "tool_use"
    )

    # Keep the raw content only when something in it would otherwise be lost.
    provider_blocks: ProviderBlocks | None = None
    has_extras = any(b.get("type") not in ("text", "tool_use") for b in blocks)
    if has_extras and fallback_at < 0:
        provider_blocks = ProviderBlocks(
            protocol=PROTOCOL, model=str(reply["model"]), blocks=tuple(blocks)
        )
    elif fallback_at >= 0 and (text or tool_calls):
        # Replayed to the model that was asked (the first to decline), which is why the
        # `fallback` block has to go back where it was.
        first = next(b for b in blocks if b.get("type") == "fallback")
        provider_blocks = ProviderBlocks(
            protocol=PROTOCOL,
            model=str((first.get("from") or {}).get("model") or reply["model"]),
            blocks=tuple(_echoable(blocks[:fallback_at]) + blocks[fallback_at:]),
        )

    empty = text is None and not tool_calls
    if empty and provider_blocks is None:
        # e.g. a refusal before any output. An assistant message can't be empty.
        text = f"[no content returned; stop_reason={reply.get('stop_reason')}]"

    usage = reply.get("usage") or {}
    # Top-level usage covers only the model that answered. After a fallback, `usage.iterations`
    # lists every attempt, and each can be billed at its own model's rates. The answering one
    # is the "fallback_message" entry (already counted above); the rest are other attempts.
    # A declined attempt with no output may be unbilled for some refusal categories, but the
    # reply doesn't say which, so it is counted: a budget errs high, not low.
    other_attempts = tuple(
        AttemptUsage(model=str(entry["model"]), usage=_usage_of(entry))
        for entry in usage.get("iterations") or []
        if entry.get("type") != "fallback_message" and entry.get("model")
    )
    return LLMResponse(
        message=Message(
            role="assistant", text=text, tool_calls=tool_calls, provider_blocks=provider_blocks
        ),
        stop_reason=stop,
        usage=_usage_of(usage),
        model=_serving_model(reply, blocks, usage),
        other_attempts=other_attempts,
        empty=empty,
    )


def _serving_model(
    reply: Mapping[str, Any], blocks: Sequence[Mapping[str, Any]], usage: Mapping[str, Any]
) -> str:
    """The model that produced the returned message, which pricing needs.

    On a streamed request that fell back mid-output, `message_start` (and so `reply["model"]`)
    can still name the requested model. The `fallback_message` usage entry, or failing that the
    last `fallback` block's `to.model`, names the one that answered.
    """
    for entry in usage.get("iterations") or []:
        if entry.get("type") == "fallback_message" and entry.get("model"):
            return str(entry["model"])
    for block in reversed(blocks):
        target = (block.get("to") or {}).get("model") if block.get("type") == "fallback" else None
        if target:
            return str(target)
    return str(reply["model"])


def _usage_of(raw: Mapping[str, Any]) -> Usage:
    return Usage(
        input_tokens=raw.get("input_tokens") or 0,
        output_tokens=raw.get("output_tokens") or 0,
        cache_read_tokens=raw.get("cache_read_input_tokens") or 0,
        cache_write_tokens=raw.get("cache_creation_input_tokens") or 0,
    )


# --- Errors ---


def map_error(error: anthropic.AnthropicError) -> LLMError:
    """Wrap an SDK error. The SDK has already retried; `retryable` says if later may work."""
    if isinstance(error, anthropic.APIStatusError):
        status = error.status_code
        return LLMError(
            f"Anthropic API error {status}: {error.message}",
            provider=PROTOCOL,
            status_code=status,
            retryable=status in (408, 409, 429) or status >= 500,  # 529 is "overloaded"
        )
    if isinstance(error, anthropic.APIConnectionError):  # includes timeouts
        return LLMError(
            f"Could not reach Anthropic: {error.message}", provider=PROTOCOL, retryable=True
        )
    return LLMError(f"Anthropic client error: {error}", provider=PROTOCOL)


# --- The client ---


class AnthropicClient:
    """`LLMClient` for the Anthropic Messages API."""

    def __init__(
        self,
        endpoint: LLMEndpoint,
        *,
        fallbacks: bool = True,
        sdk: AsyncAnthropic | None = None,
    ) -> None:
        if endpoint.protocol != PROTOCOL:
            raise ValueError(
                f"AnthropicClient needs an anthropic endpoint, got {endpoint.protocol}"
            )
        self._models = dict(endpoint.models)  # our own copy: later changes can't reroute calls
        self._fallbacks = fallbacks
        self._windows = dict(endpoint.context_windows)
        self.prices = dict(endpoint.prices)
        self._key = endpoint.api_key.get_secret_value() if endpoint.api_key else None
        if sdk is None:
            sdk = AsyncAnthropic(api_key=self._key, base_url=endpoint.base_url)
        self._sdk = sdk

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
        # `require_tool` is not sent: the API refuses a forced tool choice with thinking on.
        request = build_request(
            messages,
            tools,
            model=self._models[model_tier],
            max_tokens=max_tokens,
            fallbacks=self._fallbacks,
        )
        try:
            # Streaming avoids HTTP timeouts on long outputs; we only need the finished message.
            async with self._sdk.beta.messages.stream(**request) as stream:
                final = await stream.get_final_message()
        except anthropic.AnthropicError as error:
            wrapped = map_error(error)
            # A server that echoes the key back must not leak it, here or via the chained error.
            leaked = redact_key(wrapped, self._key)
            raise wrapped from (None if leaked else error)
        return parse_response(final.to_dict(), tools)
