"""Tools an agent can call: the `@tool` decorator and the `ToolRegistry` that runs them.

A tool is an async function taking one input model (a `FrozenModel`) and returning text. The
model is the tool's contract twice over: its JSON Schema is what the LLM is shown, and pydantic
validates the model's arguments against it before the function runs, so a tool body never sees
malformed input.

Nothing a tool does can crash the agent loop: unknown tools, bad arguments, exceptions and
timeouts all come back as a `ToolResult` with `is_error=True`, which the model can read and
correct. Every call passes through the hooks (`core/hooks.py`): a hook can refuse it before it
runs, and every result goes through them before anyone sees it. Long output has its middle cut
out down to `max_output_chars`, so one `fs.read` can't fill the context. The end is kept, because
that is where test failures are.
"""

import copy
import inspect
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol, get_type_hints

from pydantic import ValidationError

from drydock.core.deadline import deadline
from drydock.core.hooks import Hooks, PostToolUse, PreToolUse, default_hooks
from drydock.core.messages import FrozenModel, ToolCall, ToolResult, thaw_json
from drydock.core.trace import redact
from drydock.core.untrusted import clipped
from drydock.llm.client import ToolDefinition, wire_name_map

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_OUTPUT_CHARS = 30_000

ToolFunction = Callable[[Any], Awaitable[str]]


class Store(Protocol):
    """Where the whole of a cut result is kept (core/scratch.py). Returns the id to read it by."""

    def put(self, text: str) -> str: ...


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
        hooks: Hooks | None = None,
    ) -> None:
        # Without `hooks`, the built-in guards still apply: a registry is never unguarded.
        self._own_hooks = hooks
        self._hooks = hooks or default_hooks()
        self._tools: dict[str, Tool] = {}
        self._max_output_chars = max_output_chars
        for item in tools:
            self.register(item)

    def with_hooks(self, hooks: Hooks) -> "ToolRegistry":
        """The same tools under a run's hooks, after any this registry was given itself."""
        other = copy.copy(self)
        other._hooks = hooks if self._own_hooks is None else self._own_hooks.plus(hooks)
        return other

    def with_tools(self, *items: Tool) -> "ToolRegistry":
        """A copy with more tools; this registry is left as it is."""
        other = copy.copy(self)
        other._tools = dict(self._tools)
        for item in items:
            other.register(item)
        return other

    def register(self, item: Tool) -> None:
        if item.name in self._tools:
            raise ValueError(f"tool {item.name!r} is already registered")
        # Raises if two names would be the same once sent to the provider ("a.b" vs "a__b").
        wire_name_map([*self.definitions(), item.definition()])
        self._tools[item.name] = item

    @property
    def max_output_chars(self) -> int:
        return self._max_output_chars

    def names(self) -> list[str]:
        return list(self._tools)

    def definitions(self) -> list[ToolDefinition]:
        """The tools in registration order, ready to hand to `LLMClient.complete`."""
        return [item.definition() for item in self._tools.values()]

    async def run(self, call: ToolCall, *, store: Store | None = None) -> ToolResult:
        """Run one call. Never raises: every failure is an error `ToolResult`.

        A result too long to show is cut, and kept whole in `store` if one is given."""
        result = await self._hooks.post_tool_use(
            PostToolUse(call=call, result=await self._execute(call))
        )
        # Cut after the hooks, so a secret across the cut is still seen whole.
        content = clipped(result.content, self._max_output_chars)
        if store is not None and content != result.content:
            key = store.put(result.content)
            content += f"\n[full output saved: read more with output.read id={key}]"
        return result.model_copy(update={"content": content})

    async def _execute(self, call: ToolCall) -> ToolResult:
        item = self._tools.get(call.name)
        if item is None:
            known = ", ".join(self._tools) or "none"
            return self._error(call, f"unknown tool {call.name!r}. Available tools: {known}")
        try:
            args = item.args_model.model_validate(thaw_json(call.arguments))
        except ValidationError as error:
            return self._error(call, f"invalid arguments for {call.name}: {_summarise(error)}")
        checked = ToolCall(id=call.id, name=call.name, arguments=args.model_dump(mode="json"))
        denied = await self._hooks.pre_tool_use(PreToolUse(call=checked))
        if denied is not None:
            return self._error(call, f"{call.name} blocked: {denied.reason}")
        try:
            async with deadline(item.timeout_s):
                output = await item.function(args)
        except TimeoutError:
            return self._error(call, f"{call.name} timed out after {item.timeout_s:g}s")
        except Exception as error:  # a tool bug must not end the run
            return self._error(call, f"{call.name} failed: {type(error).__name__}: {error}")
        # A key sitting in a source file must not reach the LLM provider through a tool result.
        return ToolResult(call_id=call.id, content=redact(output))

    def _error(self, call: ToolCall, message: str) -> ToolResult:
        return ToolResult(call_id=call.id, content=message, is_error=True)


def _summarise(error: ValidationError) -> str:
    """One line per problem, field first, without pydantic's docs links."""
    parts = []
    for problem in error.errors(include_url=False, include_input=False):
        field = ".".join(str(part) for part in problem["loc"]) or "arguments"
        parts.append(f"{field}: {problem['msg']}")
    return "; ".join(parts)


__all__ = ["Tool", "ToolRegistry", "tool"]
