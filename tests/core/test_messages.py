"""Tests for drydock.core.messages."""

import pickle
from collections import UserDict
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import pytest
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_serializer,
    field_validator,
)

from drydock.core.messages import (
    AgentResult,
    FrozenDict,
    FrozenModel,
    Message,
    ProviderBlocks,
    ToolCall,
    ToolResult,
    Usage,
)


class Report(FrozenModel):
    """Stands in for a real output schema such as TriageReport."""

    verdict: str
    # validate_default: a default is not validated otherwise, so it would stay a plain dict.
    notes: Mapping[str, str] = Field(default_factory=dict, validate_default=True)
    files: tuple[str, ...] = ()

    @field_validator("notes", mode="after")
    @classmethod
    def _freeze_notes(cls, value: Mapping[str, str]) -> Mapping[str, str]:
        return FrozenDict(value)  # a read-only copy

    @field_serializer("notes")
    def _thaw_notes(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)  # back to plain JSON


CALL = ToolCall(id="call_1", name="fs.read", arguments={"path": "src/app.py", "lines": [1, 20]})
RESULT = ToolResult(call_id="call_1", content="def main(): ...")


# --- JSON round trips ---


@pytest.mark.parametrize(
    "message",
    [
        Message(role="system", text="You are the triage agent."),
        Message(role="user", text="Where is X implemented?"),
        Message(role="assistant", text="Looking.", tool_calls=(CALL,)),
        Message(role="assistant", tool_calls=(CALL,)),
        Message(role="assistant", text="It is in src/app.py."),
        Message(role="tool", tool_result=RESULT),
        Message(role="tool", tool_result=ToolResult(call_id="c", content="boom", is_error=True)),
    ],
)
def test_message_round_trips(message: Message) -> None:
    assert Message.model_validate_json(message.model_dump_json()) == message


def test_agent_result_round_trips() -> None:
    result = AgentResult[Report](
        agent="triage",
        stop_reason="final",
        output=Report(verdict="bug"),
        summary="Actionable bug in the parser.",
        usage=Usage(input_tokens=1200, output_tokens=300),
        cost_usd=0.004,
        turns=3,
    )

    assert AgentResult[Report].model_validate_json(result.model_dump_json()) == result


# --- Message shape rules ---


@pytest.mark.parametrize(
    "fields",
    [
        {"role": "user", "text": "hi", "tool_calls": [CALL]},  # tool_calls off an assistant
        {"role": "tool"},  # tool message without a result
        {"role": "tool", "tool_result": RESULT, "text": "extra"},  # text belongs in the result
        {"role": "user", "text": "hi", "tool_result": RESULT},  # result off a tool message
        {"role": "user"},  # user message without text
        {"role": "system", "text": ""},  # empty system prompt
        {"role": "assistant"},  # assistant with neither text nor tool calls
        {"role": "moderator", "text": "hi"},  # unknown role
    ],
)
def test_message_rejects_bad_shapes(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Message.model_validate(fields)


# --- Usage ---


def test_usage_adds_up() -> None:
    total = Usage(input_tokens=10, output_tokens=2, cache_read_tokens=5) + Usage(
        input_tokens=1, output_tokens=3, cache_write_tokens=7
    )

    assert total == Usage(
        input_tokens=11, output_tokens=5, cache_read_tokens=5, cache_write_tokens=7
    )


def test_usage_rejects_negative_counts() -> None:
    with pytest.raises(ValidationError):
        Usage(input_tokens=-1)


# --- AgentResult ---


def test_final_result_needs_output() -> None:
    with pytest.raises(ValidationError, match="needs output"):
        AgentResult[Report](agent="triage", stop_reason="final", summary="done")


@pytest.mark.parametrize("stop_reason", ["max_turns", "budget", "error"])
def test_stopped_result_cannot_carry_output(stop_reason: str) -> None:
    with pytest.raises(ValidationError, match="can't carry output"):
        AgentResult[Report].model_validate(
            {
                "agent": "fixer",
                "stop_reason": stop_reason,
                "output": {"verdict": "bug"},
                "summary": "stopped early",
            }
        )

    # Without output it is a valid "stopped early" report.
    stopped = AgentResult[Report].model_validate(
        {"agent": "fixer", "stop_reason": stop_reason, "summary": "stopped early"}
    )
    assert stopped.output is None


def test_result_checks_the_output_type() -> None:
    with pytest.raises(ValidationError):
        AgentResult[Report].model_validate(
            {"agent": "triage", "stop_reason": "final", "output": {"wrong": 1}, "summary": "s"}
        )


def test_result_rejects_a_mutable_output_model() -> None:
    class LooseReport(BaseModel):
        verdict: str

    with pytest.raises(ValidationError, match="not a frozen model"):
        AgentResult[LooseReport](  # type: ignore[type-var]  # T is bound to FrozenModel
            agent="triage", stop_reason="final", output=LooseReport(verdict="bug"), summary="s"
        )


def test_a_valid_output_cannot_be_changed_afterwards() -> None:
    notes = {"file": "src/app.py"}
    result = AgentResult[Report](
        agent="triage",
        stop_reason="final",
        output=Report(verdict="bug", notes=notes),
        summary="s",
    )

    notes["file"] = "changed by the caller"  # the model took its own read-only copy

    assert result.output is not None
    assert result.output.notes == {"file": "src/app.py"}
    with pytest.raises(TypeError):
        result.output.notes["file"] = "changed"  # type: ignore[index]


def test_result_rejects_mutable_containers_in_the_output() -> None:
    class ListReport(FrozenModel):
        files: list[str]

    class DictReport(FrozenModel):
        notes: dict[str, str]

    class Inner(FrozenModel):
        tags: set[str]

    class Nested(FrozenModel):
        inner: tuple[Inner, ...]

    outputs: list[BaseModel] = [
        ListReport(files=["a.py"]),
        DictReport(notes={"k": "v"}),
        Nested(inner=(Inner(tags={"x"}),)),
    ]
    for output in outputs:
        with pytest.raises(ValidationError, match="deeply immutable"):
            AgentResult(agent="triage", stop_reason="final", output=output, summary="s")


def test_result_rejects_a_mutable_model_nested_in_the_output() -> None:
    class Loose(BaseModel):
        verdict: str

    class Holder(FrozenModel):
        loose: Loose

    with pytest.raises(ValidationError, match="not a frozen model"):
        AgentResult(
            agent="triage",
            stop_reason="final",
            output=Holder(loose=Loose(verdict="x")),
            summary="s",
        )


# --- Duplicate tool-call ids ---


def test_assistant_rejects_repeated_tool_call_ids() -> None:
    with pytest.raises(ValidationError, match="repeat an id"):
        Message(role="assistant", tool_calls=(CALL, CALL))


# --- Frozen all the way down ---


def test_tool_arguments_are_read_only() -> None:
    call = ToolCall(id="c", name="fs.read", arguments={"path": "a.py", "opts": {"lines": [1, 2]}})

    with pytest.raises(TypeError):
        call.arguments["path"] = "b.py"  # type: ignore[index]
    nested = call.arguments["opts"]
    assert isinstance(nested, Mapping)
    with pytest.raises(TypeError):
        nested["lines"] = []  # type: ignore[index]
    assert nested["lines"] == (1, 2)  # lists become tuples


def test_tool_arguments_ignore_later_changes_to_the_input() -> None:
    arguments: dict[str, JsonValue] = {"path": "a.py", "lines": [1, 2]}
    call = ToolCall(id="c", name="fs.read", arguments=arguments)

    arguments["path"] = "b.py"
    lines = arguments["lines"]
    assert isinstance(lines, list)
    lines.append(3)

    assert call.arguments["path"] == "a.py"
    assert call.arguments["lines"] == (1, 2)


def test_tool_arguments_serialise_as_plain_json() -> None:
    call = ToolCall(id="c", name="fs.read", arguments={"opts": {"lines": [1, 2]}})

    assert call.model_dump()["arguments"] == {"opts": {"lines": [1, 2]}}
    assert call.model_dump_json() == (
        '{"id":"c","name":"fs.read","arguments":{"opts":{"lines":[1,2]}}}'
    )


# --- Frozen and strict ---


def test_models_are_frozen() -> None:
    message = Message(role="user", text="hi")

    with pytest.raises(ValidationError):
        message.text = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (ToolCall, {"id": "c", "name": "fs.read", "args": {}}),
        (ToolResult, {"call_id": "c", "content": "x", "error": True}),
        (Message, {"role": "assistant", "text": "x", "tool_call": []}),
        (Usage, {"tokens": 1}),
    ],
)
def test_unknown_fields_are_rejected(model: type[BaseModel], fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(fields)


# --- Provider blocks (opaque vendor content, e.g. thinking blocks) ---

BLOCKS = ProviderBlocks(
    protocol="anthropic",
    model="claude-opus-5-5",
    blocks=({"type": "thinking", "thinking": "", "signature": "abc"},),
)


def test_provider_blocks_round_trip() -> None:
    message = Message(role="assistant", text="Done.", tool_calls=(CALL,), provider_blocks=BLOCKS)

    assert Message.model_validate_json(message.model_dump_json()) == message


def test_assistant_may_carry_only_provider_blocks() -> None:
    # e.g. a reply cut off at max_tokens while the model was still thinking.
    assert Message(role="assistant", provider_blocks=BLOCKS).text is None


@pytest.mark.parametrize("role", ["user", "system", "tool"])
def test_only_assistant_carries_provider_blocks(role: str) -> None:
    fields: dict[str, object] = {"role": role, "provider_blocks": BLOCKS}
    if role == "tool":
        fields["tool_result"] = RESULT
    else:
        fields["text"] = "hi"

    with pytest.raises(ValidationError, match="provider_blocks"):
        Message.model_validate(fields)


def test_provider_blocks_are_read_only() -> None:
    block = BLOCKS.blocks[0]

    with pytest.raises(TypeError):
        block["signature"] = "forged"  # type: ignore[index]


# --- Review fixes: copies, defaults, bounds ---


def test_a_tool_call_can_be_deep_copied_and_stays_read_only() -> None:
    call = ToolCall(id="c", name="fs.read", arguments={"path": "a.py", "lines": [1, 2]})

    copied = call.model_copy(deep=True)

    assert copied == call
    assert copied.arguments is not call.arguments
    with pytest.raises(TypeError):
        copied.arguments["path"] = "b.py"  # type: ignore[index]


def test_a_tool_call_survives_pickling() -> None:
    call = ToolCall(id="c", name="fs.read", arguments={"path": "a.py"})

    assert pickle.loads(pickle.dumps(call)) == call


def test_default_tool_arguments_are_read_only_too() -> None:
    call = ToolCall(id="c", name="git.status")

    with pytest.raises(TypeError):
        call.arguments["x"] = 1  # type: ignore[index]


def test_a_final_result_can_hold_a_deep_copied_output() -> None:
    report = Report(verdict="bug", notes={"file": "a.py"})

    assert report.model_copy(deep=True) == report


def test_result_rejects_mappings_that_are_not_frozen_dicts() -> None:
    class Wrapped(FrozenModel):
        notes: Any

    for notes in (UserDict({"k": "v"}), MappingProxyType({"k": "v"})):
        with pytest.raises(ValidationError, match="may be mutable"):
            AgentResult(
                agent="triage",
                stop_reason="final",
                output=Wrapped(notes=notes),
                summary="s",
            )

    ok = AgentResult(
        agent="triage",
        stop_reason="final",
        output=Wrapped(notes=FrozenDict({"k": ("v",)})),
        summary="s",
    )
    assert ok.output is not None


def test_result_rejects_unknown_mutable_objects_but_allows_plain_values() -> None:
    class Box:
        def __init__(self) -> None:
            self.items: list[int] = []

    class Wrapped(FrozenModel):
        model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)
        value: Any

    for bad in (Box(), (1, Box()), frozenset({("a", Box())})):
        with pytest.raises(ValidationError, match="immutable"):
            AgentResult(agent="a", stop_reason="final", output=Wrapped(value=bad), summary="s")

    from datetime import datetime
    from decimal import Decimal

    for good in (None, "x", 1, 2.5, True, b"b", Decimal("1.5"), datetime(2026, 1, 1), (1, "a")):
        AgentResult(agent="a", stop_reason="final", output=Wrapped(value=good), summary="s")


def test_result_checks_what_backs_an_enum() -> None:
    from enum import Enum

    class Plain(Enum):
        A = "a"

    class Backed(Enum):
        A = [1, 2]  # noqa: RUF012

    class Wrapped(FrozenModel):
        model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)
        choice: Any

    AgentResult(agent="a", stop_reason="final", output=Wrapped(choice=Plain.A), summary="s")
    with pytest.raises(ValidationError, match="mutable list"):
        AgentResult(agent="a", stop_reason="final", output=Wrapped(choice=Backed.A), summary="s")
