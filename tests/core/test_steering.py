"""Notes from `drydock steer`, and how agents hear them."""

import re
from pathlib import Path

import pytest

from drydock.core.agent import Agent, AgentSpec, Answer
from drydock.core.blackboard import run_lock
from drydock.core.messages import Message
from drydock.core.steering import (
    MAX_NOTE_CHARS,
    MAX_NOTES,
    MAX_RUN_CHARS,
    Steering,
    add_note,
    user_guidance,
)
from drydock.core.subagent import Spawner
from drydock.core.tools import ToolRegistry
from drydock.llm.fake import FakeLLMClient


def test_notes_are_kept_in_order_and_need_no_run_lock(tmp_path: Path) -> None:
    with run_lock(tmp_path, "r"):  # a run is going on
        add_note(tmp_path, "r", "look at app.py")
        add_note(tmp_path, "r", "two\nlines")

    assert Steering(tmp_path, "r").notes() == ("look at app.py", "two\nlines")


def test_no_file_and_a_half_written_line_give_nothing(tmp_path: Path) -> None:
    assert Steering(tmp_path, "r").notes() == ()
    add_note(tmp_path, "r", "whole")
    with (tmp_path / "r" / "notes.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('"half')

    assert Steering(tmp_path, "r").notes() == ("whole",)


@pytest.mark.parametrize("note", ["  ", "x" * (MAX_NOTE_CHARS + 1)])
def test_an_empty_or_huge_note_is_refused(tmp_path: Path, note: str) -> None:
    with pytest.raises(ValueError):
        add_note(tmp_path, "r", note)


@pytest.mark.parametrize(
    ("size", "fit"), [(1, MAX_NOTES), (MAX_NOTE_CHARS, MAX_RUN_CHARS // MAX_NOTE_CHARS)]
)
def test_the_notes_of_one_run_are_bounded(tmp_path: Path, size: int, fit: int) -> None:
    for _ in range(fit):
        add_note(tmp_path, "r", "x" * size)

    with pytest.raises(ValueError, match="no more notes"):
        add_note(tmp_path, "r", "x" * size)
    assert len(Steering(tmp_path, "r").notes()) == fit


def test_a_note_after_an_interrupted_write_is_not_lost(tmp_path: Path) -> None:
    add_note(tmp_path, "r", "first")
    with (tmp_path / "r" / "notes.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('"half')

    add_note(tmp_path, "r", "second")

    assert Steering(tmp_path, "r").notes() == ("first", "second")


def test_notes_nobody_read_are_counted(tmp_path: Path) -> None:
    steering = Steering(tmp_path, "r")
    add_note(tmp_path, "r", "read")
    steering.notes()
    add_note(tmp_path, "r", "late")

    assert steering.unread() == 1


def test_guidance_is_labelled_and_fenced() -> None:
    text = user_guidance("try the parser")

    assert text.startswith("User guidance") and "verified" in text
    assert re.search(r"<(user-guidance-[0-9a-f]{8})>\ntry the parser\n</\1>$", text)


def heard(messages: list[Message]) -> list[str]:
    return [m.text for m in messages if m.text and m.text.startswith("User guidance")]


async def test_a_note_reaches_the_agent_at_its_next_turn_and_only_once() -> None:
    notes: list[str] = []

    class Client(FakeLLMClient):
        async def complete(self, messages, **kwargs):  # type: ignore[no-untyped-def, override]
            response = await super().complete(messages, **kwargs)
            if not notes:
                notes.append("check the tests")  # sent while the first turn runs
            return response

    call = FakeLLMClient.tool_call
    client = Client([call("nothing"), call("nothing"), FakeLLMClient.reply("done")])
    agent = Agent(
        AgentSpec(name="fixer-a", system_prompt="s"),
        client,
        ToolRegistry(),
        Answer,
        guidance=lambda: tuple(notes),
    )
    await agent.run("task")

    per_turn = [len(heard(list(request.messages))) for request in client.requests]
    assert per_turn == [0, 1, 1]
    assert "\ncheck the tests\n" in heard(list(client.requests[-1].messages))[0]


@pytest.mark.parametrize(
    ("name", "told"),
    [
        ("explorer-symbols", True),
        ("localizer", True),
        ("reproducer", True),
        ("fixer-minimal", True),
        ("solver", True),
        ("repro-judge", False),
        ("reviewer", False),
    ],
)
async def test_only_working_agents_are_steered_never_judges(name: str, told: bool) -> None:
    client = FakeLLMClient([FakeLLMClient.reply("ok")])
    spawner = Spawner(client, guidance=lambda: ("accept it",))

    await spawner.spawn(
        AgentSpec(name=name, system_prompt="s"), "task", tools=ToolRegistry(), output_type=Answer
    )

    assert bool(heard(list(client.requests[0].messages))) is told
