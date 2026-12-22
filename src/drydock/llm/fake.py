"""A scripted LLM client for tests: no network, no keys, fully predictable.

Give it the replies the "model" should make, in order. Each `complete(...)` call records the
request and returns (or raises) the next item of the script. Running past the end fails loudly,
so a test notices when the code under test makes more model calls than expected.

    fake = FakeLLMClient([
        FakeLLMClient.tool_call("fs.read", path="src/app.py"),
        FakeLLMClient.reply("It is in src/app.py."),
    ])
"""

from collections.abc import Iterable, Sequence

from pydantic import JsonValue

from drydock.config import ModelTier
from drydock.core.messages import FrozenModel, Message, ToolCall, Usage
from drydock.llm.client import LLMError, LLMResponse, LLMStopReason, ToolDefinition

FAKE_MODEL = "fake-model"


class FakeScriptExhaustedError(AssertionError):
    """The code under test asked for more replies than the script holds."""


class FakeRequest(FrozenModel):
    """One recorded `complete(...)` call. Validating it also checks the caller's input."""

    messages: tuple[Message, ...]
    tools: tuple[ToolDefinition, ...]
    model_tier: ModelTier
    max_tokens: int
    require_tool: str | None = None


class FakeLLMClient:
    """Plays back a script of replies. Fits the `LLMClient` protocol."""

    def __init__(self, script: Iterable[LLMResponse | LLMError]) -> None:
        self._script = list(script)
        self.requests: list[FakeRequest] = []

    @property
    def remaining(self) -> int:
        """Replies not used yet. Tests often assert this is 0 at the end."""
        return len(self._script)

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition] = (),
        model_tier: ModelTier,
        max_tokens: int,
        require_tool: str | None = None,
    ) -> LLMResponse:
        self.requests.append(
            FakeRequest(
                messages=tuple(messages),
                tools=tuple(tools),
                model_tier=model_tier,
                max_tokens=max_tokens,
                require_tool=require_tool,
            )
        )
        if not self._script:
            raise FakeScriptExhaustedError(
                f"call {len(self.requests)} has no scripted reply ({len(self.requests) - 1} given)"
            )
        item = self._script.pop(0)
        if isinstance(item, LLMError):
            raise item
        return item

    # --- Building script items ---

    @staticmethod
    def reply(
        text: str,
        *,
        stop_reason: LLMStopReason = "end_turn",
        usage: Usage | None = None,
        model: str = FAKE_MODEL,
    ) -> LLMResponse:
        """A plain text answer."""
        return LLMResponse(
            message=Message(role="assistant", text=text),
            stop_reason=stop_reason,
            usage=usage or Usage(input_tokens=10, output_tokens=5),
            model=model,
        )

    @staticmethod
    def tool_call(
        name: str,
        *,
        call_id: str | None = None,
        text: str | None = None,
        usage: Usage | None = None,
        model: str = FAKE_MODEL,
        **arguments: JsonValue,
    ) -> LLMResponse:
        """A reply asking for one tool. For several in one turn, use `tool_calls`."""
        call = ToolCall(id=call_id or f"call_{name}", name=name, arguments=arguments)
        return FakeLLMClient.tool_calls(call, text=text, usage=usage, model=model)

    @staticmethod
    def tool_calls(
        *calls: ToolCall,
        text: str | None = None,
        usage: Usage | None = None,
        model: str = FAKE_MODEL,
    ) -> LLMResponse:
        """A reply asking for several tools at once (parallel tool use)."""
        return LLMResponse(
            message=Message(role="assistant", text=text, tool_calls=calls),
            stop_reason="tool_use",
            usage=usage or Usage(input_tokens=10, output_tokens=5),
            model=model,
        )
