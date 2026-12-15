"""Tests for drydock.tools.shell with a fake sandbox: nothing is executed."""

from collections.abc import Sequence

from drydock.core.messages import ToolCall
from drydock.core.tools import ToolRegistry
from drydock.sandbox.base import ExecResult
from drydock.tools.shell import shell_tools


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

    assert box.ran == [["ls", "a; rm b"]]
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

    assert box.ran[0][:4] == ["python", "-m", "pytest", "-q"]
    assert box.ran[0][-3:] == ["-k", "x", "tests/test_a.py::test_x"]


async def test_tests_run_refuses_option_injection() -> None:
    box = FakeSandbox(ExecResult(exit_code=0, stdout="", stderr=""))

    result = await registry(box).run(call("tests.run", paths=["--rootdir=/"]))

    assert result.is_error
    assert box.ran == []
