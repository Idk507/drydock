"""Tests for drydock.core.hooks. Nothing here runs a command: the tools only record calls."""

import asyncio
import base64

import pytest

from drydock.core.agent import Agent, AgentSpec, Answer
from drydock.core.hooks import (
    AgentStop,
    CostRecorder,
    DangerousCommandBlocker,
    Deny,
    Hook,
    Hooks,
    PostToolUse,
    PreToolUse,
    SecretRedactor,
    dangerous_command,
    default_hooks,
)
from drydock.core.messages import FrozenModel, ToolCall, ToolResult
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.core.tools import ToolRegistry, tool
from drydock.core.trace import Tracer, read_trace
from drydock.llm.client import LLMError
from drydock.llm.fake import FakeLLMClient
from drydock.sandbox.base import ExecResult
from drydock.tools.shell import IMPORTABLE, shell_tools

ran: list[tuple[str, ...]] = []


class RecordingSandbox:
    async def exec(self, argv: tuple[str, ...]) -> ExecResult:
        ran.append(tuple(argv[len(IMPORTABLE) :]))
        return ExecResult(exit_code=0, stdout="done", stderr="")


@pytest.fixture(autouse=True)
def _clear() -> None:
    ran.clear()


def registry(**kwargs: object) -> ToolRegistry:
    return ToolRegistry(shell_tools(RecordingSandbox()), **kwargs)  # type: ignore[arg-type]


def shell(*argv: str) -> ToolCall:
    return ToolCall(id="c1", name="shell.run", arguments={"argv": list(argv)})


def encoded(script: str) -> str:
    return base64.b64encode(script.encode("utf-16-le")).decode()


BLOCKED = [
    ("rm", "-rf", "/"),
    ("rm", "-fr", "/*"),
    ("rm", "-r", "-f", "//"),
    ("rm", "--recursive", "--force", "/"),
    ("rm", "-rf", "--", "/"),
    ("rm", "-rf", "/tmp/.."),
    ("rm", "-rf", "~"),
    ("rm", "-rf", "$HOME/"),
    ("rm", "-rf", ".."),
    ("rm", "-rf", "../.."),
    ("rm", "-rf", "/etc/*"),
    ("rm", "--no-preserve-root", "x"),
    ("/bin/rm", "-Rf", "/"),
    ("sudo", "rm", "-rf", "/"),
    ("sudo", "-u", "root", "rm", "-rf", "/"),
    ("env", "A=1", "rm", "-rf", "/"),
    ("timeout", "5", "rm", "-rf", "/"),
    ("nice", "-n", "5", "nohup", "rm", "-rf", "/"),
    ("busybox", "rm", "-rf", "/"),
    ("bash", "-c", "rm -rf /"),
    ("sh", "-lc", "cd /tmp && rm -rf /"),
    ("bash", "-c", "echo hi; rm -rf /*"),
    ("bash", "-c", "echo hi\nrm -rf /"),
    ("bash", "-c", "echo $(rm -rf /)"),
    ("bash", "-c", "echo `rm -rf /`"),
    ("bash", "-c", "bash -c 'rm -rf /'"),
    ("eval", "rm -rf /"),
    ("find", "/", "-delete"),
    ("find", "/", "-name", "*", "-exec", "rm", "{}", ";"),
    ("mkfs.ext4", "/dev/sda1"),
    ("dd", "if=/dev/zero", "of=/dev/sda"),
    ("bash", "-c", "cat x > /dev/sda"),
    ("bash", "-c", ":(){ :|:& };:"),
    ("shutdown", "-h", "now"),
    ("chmod", "-R", "777", "/"),
    ("python", "-c", "import shutil; shutil.rmtree('/')"),
    ("python", "-c", "import os; os.system('rm -rf /')"),
    ("cmd", "/c", "rmdir /s /q C:\\"),
    ("cmd.exe", "/C", "del", "/s", "/q", "C:\\*"),
    ("powershell", "-Command", "Remove-Item -Recurse -Force C:\\"),
    ("pwsh", "-c", "rm -r -fo /"),
    ("powershell", "-EncodedCommand", encoded("Remove-Item -Recurse C:\\")),
    ("powershell", "-enc", "not base64!"),
    ("format", "C:"),
    ("rm", "-rf", "/workspace"),
    ("rm", "-rf", "/workspace/*"),
    ("find", "//workspace/.", "-delete"),
]

ALLOWED = [
    ("rm", "-rf", "build"),
    ("rm", "-rf", "./dist"),
    ("rm", "-rf", "/workspace/build"),
    ("rm", "-rf", "/tmp/drydock-x"),
    ("rm", "/"),  # not recursive: rm refuses a directory
    ("rm", "-f", "notes.txt"),
    ("python", "-m", "pytest", "-q"),
    ("python", "-m", "pytest", "-k", "rm -rf /"),
    ("grep", "-rn", "rm -rf /", "."),
    ("git", "commit", "-m", "stop running rm -rf /"),
    ("bash", "-c", "echo 'rm -rf /'"),
    ("bash", "-c", "rm -rf build && pytest -q"),
    ("find", ".", "-name", "*.pyc", "-delete"),
    ("dd", "if=a", "of=b"),
    ("bash", "-c", "pytest -q > /dev/null 2>&1"),
    ("python", "-c", "print('hello')"),
    ("ls", "/"),
]


@pytest.mark.parametrize("argv", BLOCKED, ids=" ".join)
def test_dangerous_commands_are_recognised(argv: tuple[str, ...]) -> None:
    assert dangerous_command(argv) is not None


@pytest.mark.parametrize("argv", ALLOWED, ids=" ".join)
def test_ordinary_commands_are_left_alone(argv: tuple[str, ...]) -> None:
    assert dangerous_command(argv) is None


def test_deeply_nested_commands_are_refused() -> None:
    argv: tuple[str, ...] = ("true",)
    for _ in range(12):
        argv = ("eval", *argv)

    assert dangerous_command(argv) is not None


@pytest.mark.parametrize("key", ["command", "cmd", "script"])
async def test_command_strings_of_other_tools_are_checked(key: str) -> None:
    event = PreToolUse(call=ToolCall(id="c", name="mcp.run", arguments={key: "rm -rf /"}))

    assert await DangerousCommandBlocker().pre_tool_use(event) is not None


async def test_the_real_tool_path_blocks_rm_rf_root_by_default() -> None:
    result = await registry().run(shell("rm", "-rf", "/"))

    assert result.is_error and "blocked" in result.content
    assert result.call_id == "c1"
    assert ran == []


async def test_an_agent_cannot_run_rm_rf_root(tmp_path: object) -> None:
    client = FakeLLMClient(
        [
            FakeLLMClient.tool_call("shell.run", argv=["rm", "-rf", "/"]),
            FakeLLMClient.reply("gave up"),
        ]
    )
    agent = Agent(AgentSpec(name="a", system_prompt="p"), client, registry(), Answer)

    result = await agent.run("clean up")

    assert result.output is not None
    seen = client.requests[1].messages[-1].tool_result
    assert seen is not None and seen.is_error and "blocked" in seen.content
    assert ran == []


async def test_a_safe_command_still_runs() -> None:
    result = await registry().run(shell("python", "-V"))

    assert not result.is_error and "done" in result.content
    assert ran == [("python", "-V")]


class Broken(Hook):
    def __init__(self, *, blocking: bool) -> None:
        self.name = "broken"
        self.blocking = blocking

    async def pre_tool_use(self, event: PreToolUse) -> Deny | None:
        raise RuntimeError("secret detail")


async def test_a_blocking_hook_that_raises_fails_closed() -> None:
    result = await registry(hooks=Hooks([Broken(blocking=True)])).run(shell("ls"))

    assert result.is_error and "broken" in result.content
    assert "secret detail" not in result.content
    assert ran == []


async def test_an_observing_hook_that_raises_is_ignored() -> None:
    result = await registry(hooks=Hooks([Broken(blocking=False)])).run(shell("ls"))

    assert not result.is_error
    assert ran == [("ls",)]


async def test_a_blocking_hook_that_hangs_fails_closed() -> None:
    class Hangs(Hook):
        name = "hangs"

        async def pre_tool_use(self, event: PreToolUse) -> Deny | None:
            await asyncio.sleep(5)
            return None

    result = await registry(hooks=Hooks([Hangs()], timeout_s=0.05)).run(shell("ls"))

    assert result.is_error and ran == []


async def test_a_wrong_return_value_fails_closed() -> None:
    class Sloppy(Hook):
        name = "sloppy"

        async def pre_tool_use(self, event: PreToolUse) -> Deny | None:
            return True  # type: ignore[return-value]

    result = await registry(hooks=Hooks([Sloppy()])).run(shell("ls"))

    assert result.is_error and ran == []


class BrokenPost(Hook):
    def __init__(self, *, blocking: bool) -> None:
        self.name = "broken-post"
        self.blocking = blocking

    async def post_tool_use(self, event: PostToolUse) -> ToolResult | None:
        raise RuntimeError("boom")


async def test_a_blocking_post_hook_that_raises_withholds_the_output() -> None:
    result = await registry(hooks=Hooks([BrokenPost(blocking=True)])).run(shell("ls"))

    assert result.is_error and "withheld" in result.content and "done" not in result.content


async def test_an_observing_post_hook_that_raises_keeps_the_output() -> None:
    result = await registry(hooks=Hooks([BrokenPost(blocking=False)])).run(shell("ls"))

    assert not result.is_error and "done" in result.content


async def test_a_post_hook_cannot_change_which_call_it_answers() -> None:
    class Swaps(Hook):
        name = "swaps"

        async def post_tool_use(self, event: PostToolUse) -> ToolResult | None:
            return ToolResult(call_id="other", content="x")

    result = await registry(hooks=Hooks([Swaps()])).run(shell("ls"))

    assert result.call_id == "c1" and result.is_error


async def test_cancellation_is_not_swallowed() -> None:
    class Cancels(Hook):
        name = "cancels"

        async def pre_tool_use(self, event: PreToolUse) -> Deny | None:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await registry(hooks=Hooks([Cancels()])).run(shell("ls"))


class Args(FrozenModel):
    pass


@tool("t.fail", "Fails with a secret in the message.")
async def fail(args: Args) -> str:
    raise RuntimeError("password hunter2-hunter2 rejected")


@tool("t.long", "Puts a secret across the clip point.")
async def long(args: Args) -> str:
    return "x" * 95 + "hunter2-hunter2"


async def test_the_redactor_covers_error_results() -> None:
    hooks = default_hooks(Tracer(secrets=["hunter2-hunter2"]))

    result = await ToolRegistry([fail], hooks=hooks).run(ToolCall(id="c", name="t.fail"))

    assert "hunter2" not in result.content and "[redacted]" in result.content


async def test_secrets_are_redacted_before_the_output_is_cut() -> None:
    hooks = Hooks([SecretRedactor(Tracer(secrets=["hunter2-hunter2"]).redact)])
    tools = ToolRegistry([long], max_output_chars=100, hooks=hooks)

    result = await tools.run(ToolCall(id="c", name="t.long"))

    assert "hunte" not in result.content


async def test_a_registry_keeps_its_own_hooks_when_the_run_adds_more() -> None:
    own = registry(hooks=Hooks([Broken(blocking=True)]))

    result = await own.with_hooks(default_hooks()).run(shell("ls"))

    assert result.is_error and ran == []


async def test_blocks_and_hook_errors_are_traced(tmp_path) -> None:  # type: ignore[no-untyped-def]
    tracer = Tracer(tmp_path / "trace.jsonl")
    hooks = Hooks([DangerousCommandBlocker(), Broken(blocking=False)], tracer=tracer)

    await registry(hooks=hooks).run(shell("rm", "-rf", "/"))
    await registry(hooks=hooks).run(shell("ls"))

    kinds = [e["kind"] for e in read_trace(tmp_path / "trace.jsonl")]
    assert kinds == ["hook_blocked", "hook_error"]


def stop_events(path) -> list[dict[str, object]]:  # type: ignore[no-untyped-def]
    return [e for e in read_trace(path) if e["kind"] == "cost"]


async def test_the_spawner_records_cost_of_every_agent(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeLLMClient([FakeLLMClient.reply("a"), FakeLLMClient.reply("b")])
    tracer = Tracer(tmp_path / "trace.jsonl")
    recorder = CostRecorder(tracer)
    spawner = MeteredSpawner(client, tracer, hooks=Hooks([recorder]))
    spec = AgentSpec(name="one", system_prompt="p")

    await spawner.spawn(spec, "t", tools=ToolRegistry(), output_type=Answer)
    await spawner.fresh().spawn(spec, "t", tools=ToolRegistry(), output_type=Answer)

    assert [e["agent"] for e in stop_events(tmp_path / "trace.jsonl")] == ["one", "one"]
    assert recorder.calls["one"] == 2
    assert recorder.tokens > 0


async def test_a_plain_spawner_records_cost_and_blocks_by_default(tmp_path) -> None:  # type: ignore[no-untyped-def]
    client = FakeLLMClient(
        [FakeLLMClient.tool_call("shell.run", argv=["rm", "-rf", "/"]), FakeLLMClient.reply("no")]
    )
    spawner = Spawner(client, Tracer(tmp_path / "trace.jsonl"))
    spec = AgentSpec(name="one", system_prompt="p")

    await spawner.spawn(spec, "t", tools=registry(), output_type=Answer)

    assert ran == []
    assert len(stop_events(tmp_path / "trace.jsonl")) == 1
    assert "hook_blocked" in [e["kind"] for e in read_trace(tmp_path / "trace.jsonl")]


async def test_cost_is_recorded_when_the_run_raises() -> None:
    class Explodes(Spawner):
        pass

    recorder = CostRecorder()
    client = FakeLLMClient([LLMError("bad key", provider="fake")])
    spawner = Explodes(client, hooks=Hooks([recorder]))

    await spawner.spawn(
        AgentSpec(name="one", system_prompt="p"), "t", tools=ToolRegistry(), output_type=Answer
    )

    assert recorder.calls == {"one": 1}


async def test_an_agent_stop_hook_failure_does_not_lose_the_result() -> None:
    class Bad(Hook):
        name = "bad"

        async def agent_stop(self, event: AgentStop) -> None:
            raise RuntimeError("x")

    spawner = Spawner(FakeLLMClient([FakeLLMClient.reply("a")]), hooks=Hooks([Bad()]))

    result = await spawner.spawn(
        AgentSpec(name="one", system_prompt="p"), "t", tools=ToolRegistry(), output_type=Answer
    )

    assert result.output is not None
