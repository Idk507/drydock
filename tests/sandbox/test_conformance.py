"""The behaviour every exec-capable sandbox must have, run against real providers.

Docker tests are skipped unless the daemon is running and the image is already present (tests
never pull). To run them: start Docker Desktop, then
`docker build -t drydock-sandbox -f docker/sandbox.Dockerfile docker`.
"""

import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from drydock.sandbox.base import ExecSandbox
from drydock.sandbox.docker_provider import DockerSandbox
from drydock.sandbox.policy import SandboxPolicy


def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return (
            subprocess.run(
                ["docker", "image", "inspect", SandboxPolicy().image],
                capture_output=True,
                timeout=20,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


pytestmark = pytest.mark.skipif(not _docker_ready(), reason="Docker or the image is not available")


@pytest.fixture
async def sandbox(tmp_path: Path) -> AsyncIterator[ExecSandbox]:
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / ".env").write_text("KEY=not-real\n", encoding="utf-8")
    box = await DockerSandbox.create(tmp_path, SandboxPolicy(exec_timeout_s=20))
    try:
        yield box
    finally:
        await box.close()


async def test_runs_code_in_the_repo(sandbox: ExecSandbox) -> None:
    result = await sandbox.exec(["python", "app.py"])

    assert (result.exit_code, result.stdout.strip()) == (0, "hi")


async def test_secrets_are_not_copied(sandbox: ExecSandbox) -> None:
    assert (await sandbox.exec(["test", "-e", ".env"])).exit_code != 0


async def test_there_is_no_network(sandbox: ExecSandbox) -> None:
    code = "import socket; socket.create_connection(('1.1.1.1', 53), 3)"

    assert (await sandbox.exec(["python", "-c", code])).exit_code != 0


async def test_the_root_filesystem_is_read_only(sandbox: ExecSandbox) -> None:
    assert (await sandbox.exec(["touch", "/usr/x"])).exit_code != 0


async def test_it_does_not_run_as_root(sandbox: ExecSandbox) -> None:
    assert (await sandbox.exec(["id", "-u"])).stdout.strip() == "1000"


async def test_write_and_read(sandbox: ExecSandbox) -> None:
    await sandbox.write_text("new/file.txt", "content")

    assert await sandbox.read_text("new/file.txt") == "content"
    assert "new/file.txt" in await sandbox.list_files()


async def test_snapshots_are_independent(sandbox: ExecSandbox) -> None:
    await sandbox.write_text("mark.txt", "base")
    copy = await sandbox.snapshot()
    try:
        await copy.write_text("mark.txt", "changed")
        assert await sandbox.read_text("mark.txt") == "base"
    finally:
        await copy.close()
