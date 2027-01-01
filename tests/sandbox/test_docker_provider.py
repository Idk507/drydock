"""Tests for the Docker provider with a fake `docker`, so they run without a daemon."""

import asyncio
import io
import sys
import tarfile
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from drydock.core.messages import FrozenModel, ToolCall
from drydock.core.tools import ToolRegistry, tool
from drydock.sandbox import docker_provider
from drydock.sandbox.base import SandboxError
from drydock.sandbox.docker_provider import (
    _RUN_AND_CLEAN,
    MAX_READ_BYTES,
    DockerSandbox,
    RawResult,
    pack_repo,
    run_arguments,
)
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox
from drydock.sandbox.policy import SandboxPolicy
from drydock.tools.search import search_tools


class FakeDocker:
    def __init__(self, *results: RawResult) -> None:
        self.calls: list[tuple[list[str], bytes | None]] = []
        self.results = list(results)

    async def __call__(
        self, args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
    ) -> RawResult:
        self.calls.append((list(args), stdin))
        return self.results.pop(0) if self.results else RawResult(0, b"", b"")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "run.sh").write_bytes(b"#!/bin/sh\n")
    (tmp_path / ".env").write_text("KEY=not-real\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    return tmp_path


def test_the_container_is_locked_down() -> None:
    args = run_arguments("c1", SandboxPolicy(memory_mb=256, max_processes=32))

    for flag in (
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=1000:1000",
        "--memory=256m",
        "--memory-swap=256m",
        "--pids-limit=32",
        "--pull=never",
    ):
        assert flag in args
    assert not any(a.startswith(("--volume", "--mount", "--privileged", "-v")) for a in args)


def test_an_allowlist_is_refused_not_ignored() -> None:
    with pytest.raises(SandboxError, match="allowlist"):
        run_arguments("c1", SandboxPolicy(network="allowlist", allow_hosts=("pypi.org",)))


@pytest.mark.parametrize(
    "fields",
    [
        {"network": "allowlist"},
        {"allow_hosts": ("x",)},
        {"image": "--privileged"},
        {"image": "a b"},
        {"memory_mb": 1},
    ],
)
def test_bad_policies(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SandboxPolicy.model_validate(fields)


async def test_create_copies_the_repo_without_secrets(repo: Path) -> None:
    docker = FakeDocker()

    await DockerSandbox.create(repo, runner=docker)

    (start, _), (unpack, archive) = docker.calls
    assert start[0] == "run" and unpack[-4:] == ["-xf", "-", "-C", "/workspace"]
    assert archive is not None
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        modes = {member.name: member.mode for member in tar.getmembers()}
    assert modes == {"app.py": 0o644, "run.sh": 0o755}


async def test_a_failed_copy_removes_the_container(repo: Path) -> None:
    docker = FakeDocker(RawResult(0, b"", b""), RawResult(2, b"", b"disk full"))

    with pytest.raises(SandboxError, match="disk full"):
        await DockerSandbox.create(repo, runner=docker)

    assert docker.calls[-1][0][:2] == ["rm", "--force"]


async def test_exec_passes_arguments_without_a_shell() -> None:
    docker = FakeDocker(RawResult(1, b"out", b"err"))
    sandbox = DockerSandbox("c1", SandboxPolicy(exec_timeout_s=5), docker)

    result = await sandbox.exec(["pytest", "-q", "; rm -rf /"])

    assert docker.calls[0][0] == [
        "exec",
        "c1",
        "sh",
        "-c",
        _RUN_AND_CLEAN,
        "sh",
        "timeout",
        "--signal=KILL",
        "5",
        "pytest",
        "-q",
        "; rm -rf /",
    ]
    assert (result.exit_code, result.stdout, result.stderr, result.timed_out) == (
        1,
        "out",
        "err",
        False,
    )


@pytest.mark.parametrize(
    ("raw", "lasted_s", "timed_out"),
    [
        (RawResult(137, b"", b""), 0.1, True),  # `timeout` killed it at the limit
        (RawResult(137, b"", b""), 0.0, False),  # out of memory, or killed by itself
        (RawResult(-1, b"", b"", True), 0.0, True),  # the daemon stopped answering
    ],
)
async def test_exec_timeouts(raw: RawResult, lasted_s: float, timed_out: bool) -> None:
    async def docker(
        args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
    ) -> RawResult:
        await asyncio.sleep(lasted_s)
        return raw

    sandbox = DockerSandbox("c1", SandboxPolicy(exec_timeout_s=0.05), docker)

    assert (await sandbox.exec(["x"])).timed_out is timed_out


@pytest.mark.parametrize("path", ["../x", "/etc/passwd", ".env", "a/../../b", "C:x", ""])
async def test_paths_are_checked_before_docker_runs(path: str) -> None:
    docker = FakeDocker()
    sandbox = DockerSandbox("c1", SandboxPolicy(), docker)

    with pytest.raises(SandboxError):
        await sandbox.read_text(path)
    with pytest.raises(SandboxError):
        await sandbox.write_text(path, "x")
    assert docker.calls == []


async def test_write_keeps_the_path_out_of_the_script() -> None:
    docker = FakeDocker()

    await DockerSandbox("c1", SandboxPolicy(), docker).write_text("a/$(id).py", "text")

    args, stdin = docker.calls[0]
    assert args[-1] == "/workspace/a/$(id).py" and "$(id)" not in args[-3]
    assert stdin == b"text"


async def test_list_files_hides_secrets() -> None:
    listing = b"/workspace/a.py\0/workspace/.env\0/workspace/node_modules/x.js\0"
    docker = FakeDocker(RawResult(0, listing, b""))

    assert await DockerSandbox("c1", SandboxPolicy(), docker).list_files() == ["a.py"]


async def test_close_is_idempotent() -> None:
    docker = FakeDocker()
    sandbox = DockerSandbox("c1", SandboxPolicy(), docker)

    await sandbox.close()
    await sandbox.close()

    assert len(docker.calls) == 1


async def test_an_oversized_repo_is_refused_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "big.bin").write_bytes(b"x" * 101)
    monkeypatch.setattr(docker_provider, "MAX_COPY_BYTES", 100)
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("read an oversized file"))

    with pytest.raises(SandboxError, match="larger than"):
        await pack_repo(tmp_path)


@pytest.mark.parametrize("raw", [RawResult(125, b"", b"cannot start"), None])
async def test_a_failed_or_cancelled_start_removes_the_container(raw: RawResult | None) -> None:
    calls: list[str] = []

    async def docker(
        args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
    ) -> RawResult:
        calls.append(args[0])
        if args[0] == "run":
            if raw is None:
                raise asyncio.CancelledError
            return raw
        return RawResult(0, b"", b"")

    with pytest.raises((SandboxError, asyncio.CancelledError)):
        await DockerSandbox._start(SandboxPolicy(), docker)

    assert calls == ["run", "rm"]


async def test_a_failed_removal_can_be_retried() -> None:
    docker = FakeDocker(RawResult(1, b"", b"busy"))
    sandbox = DockerSandbox("c1", SandboxPolicy(), docker)

    await sandbox.close()
    await sandbox.close()
    await sandbox.close()

    assert len(docker.calls) == 2


async def test_reads_come_from_the_copy_until_something_runs(repo: Path) -> None:
    docker = FakeDocker()
    sandbox = await DockerSandbox.create(repo, runner=docker)

    assert await sandbox.list_files() == ["app.py", "run.sh"]
    assert (await sandbox.read_text("app.py")).splitlines() == ["print('hi')"]
    assert len(docker.calls) == 2  # start and unpack only

    await sandbox.exec(["true"])
    await sandbox.read_text("app.py")

    assert docker.calls[-1][0][2] == "head"


async def test_excluded_folders_are_not_copied(repo: Path) -> None:
    (repo / "runs").mkdir()
    (repo / "runs" / "trace.jsonl").write_text("{}", encoding="utf-8")

    archive = await pack_repo(repo, [repo / "runs"])

    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        assert sorted(tar.getnames()) == ["app.py", "run.sh"]
        assert all(member.mtime > 315_532_800 for member in tar.getmembers())  # after 1980


async def test_a_partial_listing_is_not_copied(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        docker_provider, "LocalUnsafeSandbox", partial(LocalUnsafeSandbox, max_files=1)
    )

    with pytest.raises(SandboxError, match="too many files"):
        await pack_repo(repo)


async def test_leftover_processes_are_killed_and_commands_take_turns() -> None:
    log: list[str] = []

    async def docker(
        args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
    ) -> RawResult:
        log.append("kill" if "kill -9 -1" in args[-1] else args[-1])
        await asyncio.sleep(0.01)
        return RawResult(0, b"", b"")

    sandbox = DockerSandbox("c1", SandboxPolicy(), docker)

    await asyncio.gather(sandbox.exec(["one"]), sandbox.exec(["two"]))

    assert log == ["one", "kill", "two", "kill"]


async def test_reads_wait_for_a_running_command() -> None:
    log: list[str] = []

    async def docker(
        args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
    ) -> RawResult:
        kind = "timeout" if "timeout" in args else args[2]
        log.append("kill" if args[-1].startswith("kill") else kind)
        await asyncio.sleep(0.01)
        return RawResult(0, b"", b"")

    sandbox = DockerSandbox("c1", SandboxPolicy(), docker)

    await asyncio.gather(sandbox.exec(["x"]), sandbox.read_text("a.py"))

    assert log == ["timeout", "kill", "head"]


def test_the_first_process_reaps_and_expires_without_forking() -> None:
    command = run_arguments("c1", SandboxPolicy(lifetime_s=90))[-4:]

    assert command == ["env", "--ignore-signal=CHLD", "sleep", "90"]


async def test_binaries_and_executable_files_stay_executable(tmp_path: Path) -> None:
    (tmp_path / "tool").write_bytes(b"\x7fELF\x02\x01\x01")
    (tmp_path / "marked").write_bytes(b"data")
    (tmp_path / "marked").chmod(0o755)

    with tarfile.open(fileobj=io.BytesIO(await pack_repo(tmp_path))) as archive:
        modes = {member.name: member.mode for member in archive.getmembers()}

    assert modes["tool"] == 0o755
    # Windows has no executable bit to read back.
    assert modes["marked"] == (0o644 if sys.platform == "win32" else 0o755)


async def test_waiting_for_a_turn_does_not_use_up_a_tools_time() -> None:
    async def docker(
        args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
    ) -> RawResult:
        await asyncio.sleep(0.3)
        return RawResult(0, b"", b"")

    sandbox = DockerSandbox("c1", SandboxPolicy(), docker)

    class NoArgs(FrozenModel):
        pass

    # Each call needs 0.6s (command and cleanup); the second also waits 0.6s for the first.
    @tool("go", "Run something.", timeout_s=0.9)
    async def go(args: NoArgs) -> str:
        return str((await sandbox.exec(["x"])).exit_code)

    registry = ToolRegistry([go])
    calls = [ToolCall(id=i, name="go", arguments={}) for i in ("a", "b")]

    results = await asyncio.gather(*(registry.run(call) for call in calls))

    assert [r.content for r in results] == ["0", "0"]


async def test_a_cancelled_close_still_removes_the_container() -> None:
    # The run's time limit can expire while sandboxes are being closed.
    removed = asyncio.Event()

    async def slow(args: Sequence[str], stdin: bytes | None, t: float, limit: int) -> RawResult:
        await asyncio.sleep(0.05)
        removed.set()
        return RawResult(0, b"", b"")

    sandbox = DockerSandbox("c1", SandboxPolicy(), slow)
    closing = asyncio.create_task(sandbox.close())
    await asyncio.sleep(0.01)
    closing.cancel()

    with pytest.raises(asyncio.CancelledError):
        await closing
    assert removed.is_set()


async def test_a_failure_after_copying_leaves_no_container(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(archive: bytes) -> dict[str, bytes]:
        raise MemoryError

    monkeypatch.setattr(docker_provider, "_contents", broken)
    fake = FakeDocker()

    with pytest.raises(MemoryError):
        await DockerSandbox.create(repo, runner=fake)

    started = [args for args, _ in fake.calls if args[0] == "run"]
    removed = [args for args, _ in fake.calls if args[0] == "rm"]
    assert len(removed) == len(started)


def tar_of(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    return buffer.getvalue()


async def test_search_after_a_command_reads_the_workspace_once() -> None:
    listing = b"/workspace/a.py\0/workspace/b.py\0/workspace/.env\0"
    files = {"a.py": b"needle = 1\n", "b.py": b"needle = 2\n"}
    docker = FakeDocker(RawResult(0, listing, b""), RawResult(0, tar_of(files), b""))
    registry = ToolRegistry(search_tools(DockerSandbox("c1", SandboxPolicy(), docker)))

    result = await registry.run(
        ToolCall(id="c", name="search.grep", arguments={"pattern": "needle"})
    )

    assert result.content == "a.py:1: needle = 1\nb.py:1: needle = 2"
    assert len(docker.calls) == 2  # one listing, one archive, no exec per file
    assert docker.calls[1][1] == b"a.py\0b.py\0"  # the secret's contents never leave


@pytest.mark.parametrize("change", ["exec", "write"])
async def test_a_change_drops_what_was_read(change: str) -> None:
    listing = RawResult(0, b"/workspace/a.py\0", b"")
    docker = FakeDocker(listing, RawResult(0, tar_of({"a.py": b"old"}), b""))
    sandbox = DockerSandbox("c1", SandboxPolicy(), docker)
    await sandbox.list_files()
    assert await sandbox.read_text("a.py") == "old"

    if change == "exec":
        await sandbox.exec(["true"])
    else:
        await sandbox.write_text("a.py", "new")
    docker.results = [listing, RawResult(0, tar_of({"a.py": b"new"}), b"")]
    await sandbox.list_files()

    assert await sandbox.read_text("a.py") == "new"


async def test_nothing_is_kept_after_an_interrupted_command() -> None:
    async def docker(
        args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
    ) -> RawResult:
        if "timeout" in args:
            raise asyncio.CancelledError  # the command may still be running inside
        assert "tar" not in args
        return RawResult(0, b"/workspace/a.py\0", b"")

    sandbox = DockerSandbox("c1", SandboxPolicy(), docker)
    with pytest.raises(asyncio.CancelledError):
        await sandbox.exec(["x"])

    assert await sandbox.list_files() == ["a.py"]


async def test_a_file_too_large_to_read_is_left_out_of_the_archive() -> None:
    listing = b"/workspace/a.py\0+/workspace/big.bin\0"  # find marks the large one
    docker = FakeDocker(
        RawResult(0, listing, b""),
        RawResult(0, tar_of({"a.py": b"x"}), b""),
        RawResult(0, b"y" * (MAX_READ_BYTES + 1), b""),
    )
    sandbox = DockerSandbox("c1", SandboxPolicy(), docker)

    assert await sandbox.list_files() == ["a.py", "big.bin"]
    assert docker.calls[1][1] == b"a.py\0"
    assert await sandbox.list_files() == ["a.py", "big.bin"]  # still listed from what is kept
    with pytest.raises(SandboxError, match="larger than"):
        await sandbox.read_bytes("big.bin")


async def test_a_file_holding_a_credential_is_not_packed(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    key = "ghp_" + "Ab3dE6gH9jK2mN5pQ8sT1vW4"  # built here, so no key is committed
    (tmp_path / "hosts.yml").write_text(f"oauth: {key}\n", encoding="utf-8")

    with tarfile.open(fileobj=io.BytesIO(await pack_repo(tmp_path))) as archive:
        assert archive.getnames() == ["app.py"]


async def test_the_sandbox_and_its_copies_name_the_files_left_out(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    key = "ghp_" + "Ab3dE6gH9jK2mN5pQ8sT1vW4"  # built here, so no key is committed
    (tmp_path / "hosts.yml").write_text(f"oauth: {key}\n", encoding="utf-8")

    sandbox = await DockerSandbox.create(tmp_path, runner=FakeDocker())

    assert sandbox.withheld == {"hosts.yml"}
    assert (await sandbox.snapshot()).withheld == {"hosts.yml"}


_LEAK = "ghp_" + "Ab3dE6gH9jK2mN5pQ8sT1vW4"  # built here, so no key is committed


async def test_the_whole_of_a_packed_file_is_checked(tmp_path: Path) -> None:
    (tmp_path / "big.log").write_text("." * 1_000_000 + f" {_LEAK}\n", encoding="utf-8")
    withheld: set[str] = set()

    with tarfile.open(fileobj=io.BytesIO(await pack_repo(tmp_path, withheld=withheld))) as tar:
        assert tar.getnames() == []

    assert withheld == {"big.log"}


async def test_a_credential_written_after_the_listing_is_not_packed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "hosts.yml").write_text("oauth:\n", encoding="utf-8")
    listing = LocalUnsafeSandbox.list_files

    async def then_changed(self: LocalUnsafeSandbox) -> Sequence[str]:
        names = await listing(self)
        (tmp_path / "hosts.yml").write_text(f"oauth: {_LEAK}\n", encoding="utf-8")
        return names

    monkeypatch.setattr(LocalUnsafeSandbox, "list_files", then_changed)

    with tarfile.open(fileobj=io.BytesIO(await pack_repo(tmp_path))) as tar:
        assert tar.getnames() == []


async def test_a_file_that_cannot_be_read_stops_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "locked.txt").write_text("x\n", encoding="utf-8")
    opened, read = Path.open, Path.read_bytes

    def open_(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "locked.txt":
            raise PermissionError(self.name)
        return opened(self, *args, **kwargs)

    def read_(self: Path) -> bytes:
        if self.name == "locked.txt":
            raise PermissionError(self.name)
        return read(self)

    monkeypatch.setattr(Path, "open", open_)
    monkeypatch.setattr(Path, "read_bytes", read_)

    with pytest.raises(SandboxError, match=r"locked\.txt"):
        await pack_repo(tmp_path)
