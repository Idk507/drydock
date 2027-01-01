"""Tests for drydock.tools.shell with a fake sandbox: nothing is executed."""

from collections.abc import Sequence

import pytest

from drydock.core.messages import ToolCall
from drydock.core.tools import ToolRegistry
from drydock.sandbox.base import ExecResult, JobStatus
from drydock.sandbox.policy import SandboxPolicy
from drydock.tools.shell import IMPORTABLE, shell_tools


class FakeSandbox:
    def __init__(self, result: ExecResult) -> None:
        self.result = result
        self.ran: list[list[str]] = []

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        self.ran.append(list(argv))
        return self.result


def registry(box: FakeSandbox) -> ToolRegistry:
    return ToolRegistry(shell_tools(box))  # type: ignore[arg-type]


def call(name: str, **arguments: object) -> ToolCall:
    return ToolCall(id="c", name=name, arguments=arguments)  # type: ignore[arg-type]


async def test_run_reports_exit_code_and_streams() -> None:
    box = FakeSandbox(ExecResult(exit_code=2, stdout="out\n", stderr="boom\n"))

    result = await registry(box).run(call("shell.run", argv=["ls", "a; rm b"]))

    assert box.ran == [[*IMPORTABLE, "ls", "a; rm b"]]
    assert result.content == "exit code 2\n--- stdout ---\nout\n--- stderr ---\nboom"
    assert not result.is_error  # a failing command is information, not a tool failure


async def test_timeout_and_truncation_are_said() -> None:
    box = FakeSandbox(
        ExecResult(exit_code=137, stdout="", stderr="", timed_out=True, truncated=True)
    )

    result = await registry(box).run(call("shell.run", argv=["sleep"]))

    assert "timed out" in result.content and "cut" in result.content


async def test_an_empty_argv_is_rejected() -> None:
    box = FakeSandbox(ExecResult(exit_code=0, stdout="", stderr=""))

    result = await registry(box).run(call("shell.run", argv=[]))

    assert result.is_error
    assert box.ran == []


async def test_tests_run_builds_a_pytest_command() -> None:
    box = FakeSandbox(ExecResult(exit_code=0, stdout="1 passed", stderr=""))

    await registry(box).run(call("tests.run", paths=["tests/test_a.py::test_x"], keyword="x"))

    assert box.ran[0][len(IMPORTABLE) :][:4] == ["python", "-m", "pytest", "-q"]
    assert box.ran[0][-3:] == ["-k", "x", "tests/test_a.py::test_x"]


async def test_tests_run_refuses_option_injection() -> None:
    box = FakeSandbox(ExecResult(exit_code=0, stdout="", stderr=""))

    result = await registry(box).run(call("tests.run", paths=["--rootdir=/"]))

    assert result.is_error
    assert box.ran == []


async def test_commands_can_import_a_src_layout_project() -> None:
    box = FakeSandbox(ExecResult(exit_code=0, stdout="", stderr=""))

    await registry(box).run(call("tests.run"))

    assert "/workspace:/workspace/src" in box.ran[0][2]


@pytest.mark.parametrize("paths", ["tests/test_a.py", '["tests/test_a.py"]'])
async def test_one_test_path_may_be_given_as_a_string(paths: str) -> None:
    box = FakeSandbox(ExecResult(exit_code=0, stdout="", stderr=""))

    result = await registry(box).run(call("tests.run", paths=paths))

    assert not result.is_error
    assert box.ran[0][-1] == "tests/test_a.py"


class TimedSandbox(FakeSandbox):
    supports_background = True
    policy = SandboxPolicy(exec_timeout_s=60)

    def __init__(self, result: ExecResult) -> None:
        super().__init__(result)
        self.asked: list[float | None] = []
        self.jobs: list[tuple[str, str]] = []

    async def exec(self, argv: Sequence[str], *, timeout_s: float | None = None) -> ExecResult:
        self.asked.append(timeout_s)
        return await super().exec(argv)

    async def start(self, argv: Sequence[str]) -> str:
        self.ran.append(list(argv))
        return "bg1"

    async def poll(self, job_id: str) -> JobStatus:
        self.jobs.append(("poll", job_id))
        return JobStatus(id=job_id, running=True, output="ready\n")

    async def stop(self, job_id: str) -> JobStatus:
        self.jobs.append(("stop", job_id))
        return JobStatus(id=job_id, running=False, output="bye")


@pytest.mark.parametrize("name", ["shell.run", "tests.run"])
async def test_the_model_sets_the_timeout(name: str) -> None:
    box = TimedSandbox(ExecResult(exit_code=0, stdout="", stderr=""))
    arguments: dict[str, object] = {"argv": ["x"]} if name == "shell.run" else {}

    await registry(box).run(call(name, timeout_s=900, **arguments))

    assert box.asked == [900]


async def test_a_timeout_suggests_longer_or_background() -> None:
    box = TimedSandbox(ExecResult(exit_code=137, stdout="", stderr="", timed_out=True))

    result = await registry(box).run(call("shell.run", argv=["x"]))

    assert "after 60s" in result.content and "timeout_s (at most 1800)" in result.content
    assert "shell.start" in result.content


async def test_background_tools_start_poll_and_stop() -> None:
    box = TimedSandbox(ExecResult(exit_code=0, stdout="", stderr=""))
    tools = registry(box)

    started = await tools.run(call("shell.start", argv=["serve"]))
    polled = await tools.run(call("shell.poll", id="bg7"))
    stopped = await tools.run(call("shell.stop", id="bg3"))

    assert box.ran == [[*IMPORTABLE, "serve"]]
    assert "bg1" in started.content
    assert box.jobs == [("poll", "bg7"), ("stop", "bg3")]
    assert polled.content == "job bg7: running\n--- output ---\nready"
    assert stopped.content == "job bg3: stopped\n--- output ---\nbye"


async def test_a_destructive_background_command_is_blocked() -> None:
    box = TimedSandbox(ExecResult(exit_code=0, stdout="", stderr=""))

    result = await registry(box).run(call("shell.start", argv=["rm", "-rf", "/"]))

    assert result.is_error and box.ran == []
