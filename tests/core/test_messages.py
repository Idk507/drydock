"""Tests for drydock.core.messages."""

import pytest
from pydantic import BaseModel, ValidationError

from drydock.core.messages import AgentResult, Message, ToolCall, ToolResult, Usage


class Report(BaseModel):
    """Stands in for a real output schema such as TriageReport."""

    verdict: str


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
