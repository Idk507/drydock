"""Skills: offered by name and description, loaded on demand, visible in the trace."""

from pathlib import Path

import pytest

from drydock.agents.fixer import HINTS, fixer_spec
from drydock.agents.reproducer import REPRODUCER, Repro
from drydock.core.agent import SUBMIT_TOOL, AgentSpec, Answer
from drydock.core.hooks import Deny, Hook, Hooks, PreToolUse
from drydock.core.skills import LOAD_TOOL, builtin_skills, parse_skill, select
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.core.tools import ToolRegistry
from drydock.core.trace import Tracer, read_trace
from drydock.llm.fake import FakeLLMClient

GUIDE = "python-pytest-repro"


def test_the_starter_skills_ship_with_the_package() -> None:
    names = [skill.name for skill in builtin_skills()]

    assert names == [
        "minimal-diff",
        "node-test-repro",
        "python-pytest-repro",
        "python-unittest-repro",
        "read-stack-trace",
    ]
    for spec in (REPRODUCER, *(fixer_spec(hint) for hint in HINTS)):
        assert select(spec.skills, builtin_skills())


async def test_a_skill_is_loaded_on_demand_and_traced(tmp_path: Path) -> None:
    body = select([GUIDE], builtin_skills())[0].body
    client = FakeLLMClient(
        [
            FakeLLMClient.tool_call(LOAD_TOOL, skill=GUIDE),
            FakeLLMClient.tool_call(SUBMIT_TOOL, test_path="tests/test_x.py", explanation="x"),
        ]
    )
    tracer = Tracer(tmp_path / "trace.jsonl")
    registry = ToolRegistry()

    result = await MeteredSpawner(client, tracer).spawn(
        REPRODUCER, "a bug", tools=registry, output_type=Repro
    )

    assert result.stop_reason == "final"
    system = client.requests[0].messages[0].text or ""
    assert GUIDE in system and body not in system  # offered, not yet loaded
    assert "load it before you start" in system
    loaded = client.requests[1].messages[-1].tool_result
    assert loaded is not None and loaded.content == body
    events = [e for e in read_trace(tmp_path / "trace.jsonl") if e["kind"] == "skill_loaded"]
    assert [(e["agent"], e["skill"]) for e in events] == [("reproducer", GUIDE)]
    assert registry.names() == []  # the caller's registry is not changed


async def test_only_offered_skills_load_and_hooks_still_apply(tmp_path: Path) -> None:
    class NoSkills(Hook):
        async def pre_tool_use(self, event: PreToolUse) -> Deny | None:
            return Deny(reason="no") if event.call.arguments["skill"] == GUIDE else None

    client = FakeLLMClient(
        [
            FakeLLMClient.tool_call(LOAD_TOOL, skill=GUIDE),
            FakeLLMClient.tool_call(LOAD_TOOL, skill="../../evil"),
            FakeLLMClient.reply("done"),
        ]
    )
    tracer = Tracer(tmp_path / "trace.jsonl")
    spawner = Spawner(client, tracer, hooks=Hooks([NoSkills()]))
    spec = AgentSpec(name="a", system_prompt="s", skills=(GUIDE,))

    await spawner.spawn(spec, "t", tools=ToolRegistry(), output_type=Answer)

    answers = [request.messages[-1].tool_result for request in client.requests[1:]]
    assert [a is not None and a.is_error for a in answers] == [True, True]
    assert all(e["kind"] != "skill_loaded" for e in read_trace(tmp_path / "trace.jsonl"))


def test_an_unknown_or_malformed_skill_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown skill"):
        select(["nope"], builtin_skills())
    bad = tmp_path / "bad.md"
    bad.write_text("no header", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        parse_skill(bad)
    bad.write_text("---\nname: other\ndescription: d\n---\nbody", encoding="utf-8")
    with pytest.raises(ValueError, match="name"):
        parse_skill(bad)
