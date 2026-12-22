"""`mcp-serve` with a scripted model and an in-memory sandbox. No network, nothing executed."""

import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer
from typer.testing import CliRunner

from drydock.cli import app
from drydock.config import Settings
from drydock.core.agent import SUBMIT_TOOL
from drydock.integrations import mcp_server
from drydock.llm.fake import FakeLLMClient
from drydock.sandbox.base import ExecResult, ExecSandbox, SandboxError
from drydock.sandbox.policy import SandboxPolicy


class MemorySandbox:
    def __init__(self) -> None:
        self.files = {"app.py": "def add(a, b):\n    return a - b\n"}
        self.closed = False
        self.was_closed = asyncio.Event()

    async def read_text(self, path: str) -> str:
        if path not in self.files:
            raise SandboxError(f"no such file: {path!r}")
        return self.files[path]

    async def read_bytes(self, path: str) -> bytes:
        return (await self.read_text(path)).encode()

    async def list_files(self) -> Sequence[str]:
        return sorted(self.files)

    async def write_text(self, path: str, text: str) -> None:
        self.files[path] = text

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        return ExecResult(exit_code=1, stdout="", stderr="")

    async def snapshot(self) -> "MemorySandbox":
        return MemorySandbox()

    async def close(self) -> None:
        await asyncio.sleep(0)  # a real close awaits, so cancellation could interrupt it
        self.closed = True
        self.was_closed.set()


def make(
    tmp_path: Path,
    replies: list[object] | None = None,
    sandbox: ExecSandbox | None = None,
    **settings: object,
) -> tuple[MCPServer, list[SandboxPolicy], Path]:
    repo = tmp_path / "root" / "repo"
    repo.mkdir(parents=True)
    used: list[SandboxPolicy] = []
    box = sandbox or MemorySandbox()
    script = replies or [
        FakeLLMClient.tool_call(
            SUBMIT_TOOL, type="question", severity="low", summary="how?", is_actionable=True
        )
    ]

    async def factory(path: Path, policy: SandboxPolicy, exclude: Sequence[Path]) -> ExecSandbox:
        used.append(policy)
        return box

    server = mcp_server.build_server(
        [tmp_path / "root"],
        settings_factory=lambda: Settings(_env_file=None, runs_dir=tmp_path / "runs", **settings),
        client_factory=lambda _: FakeLLMClient(script),  # type: ignore[arg-type]
        sandbox_factory=factory,
        progress_every_s=0.05,
    )
    return server, used, repo


def _has_trace(run_dir: str) -> bool:
    return Path(run_dir, "trace.jsonl").is_file()


async def test_only_fix_issue_is_offered_and_it_cannot_choose_the_sandbox(tmp_path: Path) -> None:
    server, _, _ = make(tmp_path)

    async with Client(server) as client:
        [tool] = (await client.list_tools()).tools

    assert tool.name == "fix_issue"
    assert set(tool.input_schema["properties"]) == {"repo", "issue"}


async def test_fix_issue_returns_the_report_and_closes_the_sandbox(tmp_path: Path) -> None:
    box = MemorySandbox()
    server, used, repo = make(tmp_path, sandbox=box, run_max_minutes=1)

    async with Client(server) as client:
        result = await client.call_tool("fix_issue", {"repo": str(repo), "issue": "how?"})

    assert not result.is_error, result.content
    assert result.structured_content is not None
    assert result.structured_content["stage"] == "NEEDS_INFO"
    assert _has_trace(result.structured_content["run_dir"])
    assert box.closed
    assert used[0].network == "none" and used[0].lifetime_s == 60 + 420


@pytest.mark.parametrize("repo", ["relative", "\\\\host\\share", "//host/share", "outside"])
async def test_repos_outside_the_roots_are_refused(tmp_path: Path, repo: str) -> None:
    server, used, _ = make(tmp_path)
    if repo == "outside":
        repo = str(tmp_path)

    async with Client(server) as client:
        result = await client.call_tool("fix_issue", {"repo": repo, "issue": "bug"})

    assert result.is_error and not used


async def test_errors_do_not_carry_secrets(tmp_path: Path) -> None:
    key = "sk-" + "b" * 30

    async def factory(path: Path, policy: SandboxPolicy, exclude: Sequence[Path]) -> ExecSandbox:
        raise SandboxError(f"docker said {key}")

    repo = tmp_path / "repo"
    repo.mkdir()
    server = mcp_server.build_server(
        [tmp_path],
        settings_factory=lambda: Settings(_env_file=None, runs_dir=tmp_path / "runs"),
        client_factory=lambda _: FakeLLMClient([]),
        sandbox_factory=factory,
    )

    async with Client(server) as client:
        result = await client.call_tool("fix_issue", {"repo": str(repo), "issue": "bug"})

    assert result.is_error
    assert key not in str(result.content) and "docker said" in str(result.content)


class Hanging(MemorySandbox):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()

    async def list_files(self) -> Sequence[str]:
        self.started.set()
        await asyncio.sleep(30)
        return []


async def test_one_run_at_a_time_and_cancelling_still_closes_the_sandbox(tmp_path: Path) -> None:
    box = Hanging()
    server, _, repo = make(tmp_path, sandbox=box)
    arguments = {"repo": str(repo), "issue": "bug"}
    progress: list[str] = []
    reported = asyncio.Event()

    async def note(done: float, total: float | None, message: str | None) -> None:
        progress.append(message or "")
        reported.set()

    async with Client(server) as client:
        first = asyncio.create_task(
            client.call_tool("fix_issue", arguments, progress_callback=note)
        )
        async with asyncio.timeout(10):
            await box.started.wait()
            await reported.wait()
        second = await client.call_tool("fix_issue", arguments)
        first.cancel()
        async with asyncio.timeout(10):
            await box.was_closed.wait()

    assert second.is_error and "already running" in str(second.content)
    assert progress[0] == "stage: INTAKE"


async def test_stdio_carries_only_the_protocol(tmp_path: Path) -> None:
    """A real child process: lists tools, which reads no settings and calls nothing."""
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-c", "from drydock.cli import app; app()", "mcp-serve", "--root", str(tmp_path)],
        cwd=tmp_path,
    )

    async with asyncio.timeout(60), Client(parameters, raise_exceptions=True) as client:
        names = [t.name for t in (await client.list_tools()).tools]

    assert names == ["fix_issue"]


def test_the_cli_refuses_a_missing_root(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["mcp-serve", "--root", str(tmp_path / "nope")])

    assert result.exit_code == 2


async def test_a_run_is_refused_if_it_would_write_into_the_repo(tmp_path: Path) -> None:
    server = mcp_server.build_server(
        [tmp_path],
        settings_factory=lambda: Settings(_env_file=None, runs_dir=tmp_path / "runs"),
        client_factory=lambda _: FakeLLMClient([]),
    )

    async with Client(server) as client:
        result = await client.call_tool("fix_issue", {"repo": str(tmp_path), "issue": "bug"})

    assert result.is_error and "inside this repo" in str(result.content)
    assert not (tmp_path / "runs").exists()
