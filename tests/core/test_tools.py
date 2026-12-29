"""Tests for drydock.core.tools."""

import asyncio

import pytest
from pydantic import Field

from drydock.core.messages import FrozenModel, ToolCall
from drydock.core.tools import ToolRegistry, tool
from drydock.core.untrusted import clipped, fenced


class EchoArgs(FrozenModel):
    text: str = Field(description="What to repeat")
    times: int = Field(default=1, ge=1, le=5)


@tool("util.echo", "Repeat some text.")
async def echo(args: EchoArgs) -> str:
    return " ".join([args.text] * args.times)


@tool("util.boom", "Always fails.")
async def boom(args: EchoArgs) -> str:
    raise RuntimeError("disk on fire")


@tool("util.slow", "Never finishes in time.", timeout_s=0.05)
async def slow(args: EchoArgs) -> str:
    await asyncio.sleep(5)
    return "late"


def call(name: str, **arguments: object) -> ToolCall:
    return ToolCall(id="c1", name=name, arguments=arguments)  # type: ignore[arg-type]


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry([echo, boom, slow])


def test_definition_carries_the_schema_without_a_title() -> None:
    definition = echo.definition()

    assert definition.name == "util.echo"
    schema = definition.input_schema
    assert "title" not in schema
    assert schema["required"] == ("text",)
    assert schema["additionalProperties"] is False


async def test_a_valid_call_runs(registry: ToolRegistry) -> None:
    result = await registry.run(call("util.echo", text="hi", times=2))

    assert (result.call_id, result.content, result.is_error) == ("c1", "hi hi", False)


async def test_unknown_tool_lists_the_available_ones(registry: ToolRegistry) -> None:
    result = await registry.run(call("nope"))

    assert result.is_error
    assert "unknown tool 'nope'" in result.content
    assert "util.echo" in result.content


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ({}, "text: Field required"),
        ({"text": "x", "times": 9}, "times:"),
        ({"text": "x", "extra": 1}, "extra:"),
    ],
)
async def test_bad_arguments_are_an_error_result(
    registry: ToolRegistry, arguments: dict[str, object], fragment: str
) -> None:
    result = await registry.run(call("util.echo", **arguments))

    assert result.is_error
    assert fragment in result.content
    assert "pydantic.dev" not in result.content


async def test_a_raising_tool_does_not_raise(registry: ToolRegistry) -> None:
    result = await registry.run(call("util.boom", text="x"))

    assert result.is_error
    assert "RuntimeError: disk on fire" in result.content


async def test_a_slow_tool_times_out(registry: ToolRegistry) -> None:
    result = await registry.run(call("util.slow", text="x"))

    assert result.is_error
    assert "timed out" in result.content


async def test_long_output_is_cut() -> None:
    registry = ToolRegistry([echo], max_output_chars=10)

    result = await registry.run(call("util.echo", text="x" * 50))

    assert result.content.startswith("x" * 5) and result.content.endswith("x" * 5)
    assert "40 characters cut" in result.content


async def test_the_end_of_long_output_is_kept() -> None:
    registry = ToolRegistry([echo], max_output_chars=100)

    result = await registry.run(call("util.echo", text="START" + "x" * 500 + "FAILED test_a"))

    assert result.content.startswith("START")
    assert result.content.endswith("FAILED test_a")


async def test_a_cut_never_leaves_fenced_text_outside_its_fence() -> None:
    first = fenced("result", "a" * 30)
    second = fenced("result", "b" * 500)
    registry = ToolRegistry([echo], max_output_chars=200)

    result = await registry.run(call("util.echo", text=f"{first}\n{second}"))

    opened = second.splitlines()[0]
    before, after = result.content.split("characters cut]")
    assert opened in before + after[: after.index("b")]  # said again before the kept tail


def test_definitions_keep_registration_order(registry: ToolRegistry) -> None:
    assert [d.name for d in registry.definitions()] == ["util.echo", "util.boom", "util.slow"]


def test_duplicate_names_are_rejected(registry: ToolRegistry) -> None:
    with pytest.raises(ValueError, match="already registered"):
        registry.register(echo)


def test_names_that_collide_on_the_wire_are_rejected() -> None:
    @tool("util__echo", "Same wire name as util.echo.")
    async def clash(args: EchoArgs) -> str:
        return ""

    with pytest.raises(ValueError, match="provider"):
        ToolRegistry([echo, clash])


def test_the_decorator_checks_the_function_shape() -> None:
    with pytest.raises(TypeError, match="async"):

        @tool("a", "d")
        def not_async(args: EchoArgs) -> str:  # type: ignore[type-var]
            return ""

    with pytest.raises(TypeError, match="exactly one parameter"):

        @tool("a", "d")
        async def two(args: EchoArgs, more: int) -> str:  # type: ignore[type-var]
            return ""

    with pytest.raises(TypeError, match="FrozenModel"):

        @tool("a", "d")
        async def untyped(args: dict[str, str]) -> str:  # type: ignore[type-var]
            return ""


def test_a_cut_through_an_opening_fence_keeps_the_whole_tag() -> None:
    tag = "<result-0123abcd>"
    text = "p" * 200 + tag + "B" * 40  # the kept tail would start in the middle of the tag

    cut = clipped(text, 100)

    assert cut.split("characters cut]")[1].strip() == tag + "B" * 40
