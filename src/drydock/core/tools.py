"""Tools an agent can call: the `@tool` decorator and the `ToolRegistry` that runs them.

A tool is an async function taking one input model (a `FrozenModel`) and returning text. The
model is the tool's contract twice over: its JSON Schema is what the LLM is shown, and pydantic
validates the model's arguments against it before the function runs, so a tool body never sees
malformed input.

Nothing a tool does can crash the agent loop: unknown tools, bad arguments, exceptions and
timeouts all come back as a `ToolResult` with `is_error=True`, which the model can read and
correct. Long output is cut at `max_output_chars`, so one `fs.read` can't fill the context.
"""

import inspect
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any, get_type_hints

from pydantic import ValidationError

from drydock.core.deadline import deadline
from drydock.core.messages import FrozenModel, ToolCall, ToolResult, thaw_json
from drydock.core.trace import redact
from drydock.llm.client import ToolDefinition, wire_name_map

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_OUTPUT_CHARS = 20_000

ToolFunction = Callable[[Any], Awaitable[str]]


@dataclass(frozen=True)
class Tool:
    """A registered tool. Build one with `@tool`, not directly."""

    name: str
    description: str
    args_model: type[FrozenModel]
    function: ToolFunction
    timeout_s: float = DEFAULT_TIMEOUT_S

    def definition(self) -> ToolDefinition:
        """What the LLM client is given: name, description and the input JSON Schema."""
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)  # the model's class name tells the LLM nothing
        return ToolDefinition(name=self.name, description=self.description, input_schema=schema)


def tool(
    name: str, description: str, *, timeout_s: float = DEFAULT_TIMEOUT_S
) -> Callable[[ToolFunction], Tool]:
    """Turn `async def fn(args: SomeModel) -> str` into a `Tool`.

    The input model is read from the function's single parameter annotation, so the signature
    is the only place the contract is written down.
    """

    def decorate(function: ToolFunction) -> Tool:
        if not inspect.iscoroutinefunction(function):
            raise TypeError(f"tool {name!r} must be an async function")
        parameters = list(inspect.signature(function).parameters)
        if len(parameters) != 1:
            raise TypeError(f"tool {name!r} must take exactly one parameter: its input model")
        annotation = get_type_hints(function).get(parameters[0])
        if not (isinstance(annotation, type) and issubclass(annotation, FrozenModel)):
            raise TypeError(f"tool {name!r}: the parameter must be annotated with a FrozenModel")
        return Tool(
            name=name,
            description=description,
            args_model=annotation,
            function=function,
            timeout_s=timeout_s,
        )

    return decorate


class ToolRegistry:
    """The tools one agent may use. Runs a `ToolCall` and always returns a `ToolResult`."""

    def __init__(
        self,
        tools: Iterable[Tool] = (),
        *,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self._max_output_chars = max_output_chars
        for item in tools:
            self.register(item)

    def register(self, item: Tool) -> None:
        if item.name in self._tools:
            raise ValueError(f"tool {item.name!r} is already registered")
        # Raises if two names would be the same once sent to the provider ("a.b" vs "a__b").
        wire_name_map([*self.definitions(), item.definition()])
        self._tools[item.name] = item

    def names(self) -> list[str]:
        return list(self._tools)

    def definitions(self) -> list[ToolDefinition]:
        """The tools in registration order, ready to hand to `LLMClient.complete`."""
        return [item.definition() for item in self._tools.values()]

    async def run(self, call: ToolCall) -> ToolResult:
        """Run one call. Never raises: every failure is an error `ToolResult`."""
        item = self._tools.get(call.name)
        if item is None:
            known = ", ".join(self._tools) or "none"
            return self._error(call, f"unknown tool {call.name!r}. Available tools: {known}")
        try:
            args = item.args_model.model_validate(thaw_json(call.arguments))
        except ValidationError as error:
            return self._error(call, f"invalid arguments for {call.name}: {_summarise(error)}")
        try:
            async with deadline(item.timeout_s):
                output = await item.function(args)
        except TimeoutError:
            return self._error(call, f"{call.name} timed out after {item.timeout_s:g}s")
        except Exception as error:  # a tool bug must not end the run
            return self._error(call, f"{call.name} failed: {type(error).__name__}: {error}")
        # A key sitting in a source file must not reach the LLM provider through a tool result.
        return ToolResult(call_id=call.id, content=self._clip(redact(output)))

    def _error(self, call: ToolCall, message: str) -> ToolResult:
        return ToolResult(call_id=call.id, content=self._clip(message), is_error=True)

    def _clip(self, text: str) -> str:
        if len(text) <= self._max_output_chars:
            return text
        cut = len(text) - self._max_output_chars
        return f"{text[: self._max_output_chars]}\n[output cut: {cut} more characters]"


def _summarise(error: ValidationError) -> str:
    """One line per problem, field first, without pydantic's docs links."""
    parts = []
    for problem in error.errors(include_url=False, include_input=False):
        field = ".".join(str(part) for part in problem["loc"]) or "arguments"
        parts.append(f"{field}: {problem['msg']}")
    return "; ".join(parts)


__all__ = ["Tool", "ToolRegistry", "tool"]
