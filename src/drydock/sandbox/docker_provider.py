"""A sandbox in a locked-down Docker container.

The repo is copied in, never mounted, so nothing inside can change the host. Secret files are not
copied (the same rule the read tools use), nor is `.git`. The container has no network, a
read-only root filesystem, a tmpfs workspace, no capabilities, an unprivileged user and limits on
memory, CPU and processes. Commands are passed as argument lists, never through a host shell.

`network="allowlist"` is refused: plain Docker can't enforce it, and a policy is never weakened
silently.
"""

import asyncio
import io
import tarfile
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

from drydock.core.deadline import in_turn
from drydock.core.programs import find_program
from drydock.sandbox.base import (
    SKIPPED_DIRS,
    ExecResult,
    SandboxError,
    is_secret_path,
    relative_parts,
)
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox
from drydock.sandbox.policy import SandboxPolicy

WORKSPACE = "/workspace"
USER = "1000:1000"
MAX_READ_BYTES = 1_000_000
MAX_COPY_BYTES = 200_000_000
_CONTROL_TIMEOUT_S = 120.0  # docker's own operations: run, copy, remove
_MAX_NAMES_BYTES = 3_000_000  # the file names sent to `tar`; `openshell exec` takes 4 MiB


class RawResult(NamedTuple):
    exit_code: int
    stdout: bytes
    stderr: bytes
    timed_out: bool = False
    truncated: bool = False


# (docker arguments, stdin, timeout in seconds, bytes to keep per stream)
Runner = Callable[[Sequence[str], bytes | None, float, int], Awaitable[RawResult]]


async def run_docker(
    args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
) -> RawResult:
    """Run the `docker` CLI."""
    return await run_program(["docker", *args], stdin, timeout_s, limit)


async def run_program(
    argv: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
) -> RawResult:
    """Run a program, no shell. Output beyond `limit` bytes per stream is read and thrown away."""
    missing = f"the {argv[0]} command was not found; is it installed?"
    program = find_program(argv[0])
    if program is None:
        raise SandboxError(missing)
    try:
        process = await asyncio.create_subprocess_exec(
            program,
            *argv[1:],
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        raise SandboxError(missing) from None
    truncated = False

    async def drain(stream: asyncio.StreamReader | None) -> bytes:
        nonlocal truncated
        kept = bytearray()
        while stream is not None and (chunk := await stream.read(65_536)):
            room = limit - len(kept)
            kept += chunk[:room]
            truncated = truncated or len(chunk) > room
        return bytes(kept)

    async def feed() -> None:
        if stdin is None or process.stdin is None:
            return
        try:
            process.stdin.write(stdin)
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the program exited early; its exit code and stderr say why
        finally:
            process.stdin.close()

    try:
        async with asyncio.timeout(timeout_s):
            _, stdout, stderr = await asyncio.gather(
                feed(), drain(process.stdout), drain(process.stderr)
            )
            await process.wait()
    except TimeoutError:
        process.kill()
        await process.wait()
        return RawResult(-1, b"", b"", timed_out=True)
    except asyncio.CancelledError:
        process.kill()
        raise
    return RawResult(process.returncode or 0, stdout, stderr, truncated=truncated)


def run_arguments(name: str, policy: SandboxPolicy) -> list[str]:
    """`docker run` arguments that enforce `policy`."""
    if policy.network != "none":
        raise SandboxError("the Docker provider can't enforce a network allowlist; use 'none'")
    tmpfs = f"rw,nosuid,nodev,size={policy.workspace_mb}m,uid=1000,gid=1000"
    return [
        "run",
        "--detach",
        "--name",
        name,
        "--pull=never",
        "--rm",  # with the finite sleep below, a container can't outlive a crashed run for long
        "--label=drydock",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--user={USER}",
        f"--memory={policy.memory_mb}m",
        f"--memory-swap={policy.memory_mb}m",
        f"--cpus={policy.cpus}",
        f"--pids-limit={policy.max_processes}",
        f"--tmpfs={WORKSPACE}:{tmpfs},exec",
        "--tmpfs=/tmp:rw,nosuid,nodev,size=256m",
        "--env=HOME=/tmp",
        "--env=PYTHONDONTWRITEBYTECODE=1",
        f"--workdir={WORKSPACE}",
        policy.image,
        # The first process must reap what `_kill_leftovers` kills, or zombies count against
        # --pids-limit, and must never fork: with every process slot taken, a shell that did
        # would exit and take the sandbox with it. With SIGCHLD ignored the kernel reaps for it.
        # It ends itself after the lifetime.
        "env",
        "--ignore-signal=CHLD",
        "sleep",
        str(policy.lifetime_s),
    ]


# Runs a command, then ends what it left running. `kill` is built into the shell, so this works
# with every process slot taken, where a second `docker exec` may not start. The shell's own
# "Killed" notice is dropped: the command keeps the real stderr.
_RUN_AND_CLEAN = 'exec 3>&2 2>/dev/null; "$@" 2>&3 3>&-; s=$?; kill -9 -1; exit $s'


async def pack_repo(repo: Path, exclude: Sequence[Path] = ()) -> bytes:
    """The repo as a tar, with the same files the read tools can see."""
    source = LocalUnsafeSandbox(repo, exclude=exclude)
    names = await source.list_files()
    if source.truncated:
        # A partial copy would make tests fail for reasons that have nothing to do with the bug.
        raise SandboxError("the repo has too many files to copy into the sandbox")

    def build() -> bytes:
        buffer = io.BytesIO()
        total = 0
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for name in names:
                # Checked before reading, so a huge file is never pulled into memory.
                if total + (repo / name).stat().st_size > MAX_COPY_BYTES:
                    raise SandboxError(f"the repo is larger than {MAX_COPY_BYTES} bytes")
                data = (repo / name).read_bytes()
                total += len(data)
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                entry.uid = entry.gid = 1000
                # Zero would break tools that refuse dates before 1980, such as zip.
                info = (repo / name).stat()
                entry.mtime = int(info.st_mtime)
                # A Windows checkout has no executable bit for Linux programs, so their
                # first bytes (a script line or the ELF header) count too.
                runs = info.st_mode & 0o111 or data.startswith((b"#!", b"\x7fELF"))
                entry.mode = 0o755 if runs else 0o644
                archive.addfile(entry, io.BytesIO(data))
        return buffer.getvalue()

    return await asyncio.to_thread(build)


class DockerSandbox:
    """One running container. Create with `DockerSandbox.create`, always `close()` it."""

    def __init__(self, name: str, policy: SandboxPolicy, runner: Runner = run_docker) -> None:
        self.name = name
        self.policy = policy
        self._run = runner
        self._closed = False
        self._exec_lock = asyncio.Lock()  # one command at a time: see `exec`
        # The workspace's files, so searching doesn't start a `docker exec` per file: as copied
        # in, then read again in one archive by the first listing after a change. Dropped as soon
        # as anything could have changed the workspace.
        self._cache: dict[str, bytes | None] | None = None  # None: listed, but read live
        self._refilled = False  # a refilled copy lacks links, so what it lacks is read live
        self._unsettled = False  # an interrupted change may still be running: keep nothing

    @classmethod
    async def create(
        cls,
        repo: Path,
        policy: SandboxPolicy | None = None,
        *,
        runner: Runner = run_docker,
        exclude: Sequence[Path] = (),
    ) -> "DockerSandbox":
        archive = await pack_repo(repo, exclude)
        # Read before a container exists, so nothing can fail or be cancelled after the copy.
        contents = await asyncio.to_thread(_contents, archive)
        sandbox = await cls._start(policy or SandboxPolicy(), runner)
        await sandbox._unpack(archive)
        sandbox._cache = dict(contents)
        return sandbox

    @classmethod
    async def _start(cls, policy: SandboxPolicy, runner: Runner) -> "DockerSandbox":
        sandbox = cls(f"drydock-{uuid4().hex[:12]}", policy, runner)
        try:
            await sandbox._control(run_arguments(sandbox.name, policy), "start the container")
        except BaseException:
            # `docker run` may have created it before failing, timing out or being cancelled.
            with suppress(SandboxError, OSError):
                await asyncio.shield(sandbox.close())
            raise
        return sandbox

    async def _control(
        self,
        args: Sequence[str],
        what: str,
        stdin: bytes | None = None,
        limit: int = 65_536,
        *,
        locked: bool = False,  # the caller already holds the exec lock
    ) -> RawResult:
        run = self._in_turn if args[0] == "exec" and not locked else self._run
        result = await run(args, stdin, _CONTROL_TIMEOUT_S, limit)
        if result.timed_out or result.exit_code != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()[:500]
            raise SandboxError(f"docker could not {what}: {detail or 'timed out'}")
        return result

    async def _in_turn(
        self, args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
    ) -> RawResult:
        # `exec` ends every process of the sandbox user afterwards, so nothing may run beside it.
        async with in_turn(self._exec_lock):
            return await self._run(args, stdin, timeout_s, limit)

    def _command(self, argv: Sequence[str], *, stdin: bool = False) -> list[str]:
        """The runner arguments that run `argv` inside the sandbox."""
        return ["exec", *(["--interactive"] if stdin else []), self.name, *argv]

    def _removal(self) -> list[str]:
        return ["rm", "--force", self.name]

    async def _unpack(self, archive: bytes) -> None:
        args = ["exec", "--interactive", self.name, "tar", "-xf", "-", "-C", WORKSPACE]
        try:
            await self._control(args, "copy the repo in", stdin=archive)
        except BaseException:
            await self.close()
            raise

    def _inside(self, path: str) -> str:
        parts = relative_parts(path)
        if is_secret_path("/".join(parts)):
            raise SandboxError(f"refused: {path!r} may hold secrets")
        return "/".join((WORKSPACE, *parts))

    async def read_text(self, path: str) -> str:
        return (await self.read_bytes(path)).decode("utf-8-sig", errors="replace")

    async def read_bytes(self, path: str) -> bytes:
        target = self._inside(path)
        data = None
        if self._cache is not None:
            data = self._cache.get(target.removeprefix(f"{WORKSPACE}/"))
            if data is None and not self._refilled:
                raise SandboxError(f"can't read {path!r}")
        if data is None:
            args = self._command(["head", "-c", str(MAX_READ_BYTES + 1), "--", target])
            result = await self._in_turn(args, None, _CONTROL_TIMEOUT_S, MAX_READ_BYTES + 1)
            if result.exit_code != 0 or result.timed_out:
                raise SandboxError(f"can't read {path!r}")
            data = result.stdout
        if len(data) > MAX_READ_BYTES:
            raise SandboxError(f"{path!r} is larger than {MAX_READ_BYTES} bytes")
        if b"\0" in data:
            raise SandboxError(f"{path!r} looks binary")
        return data

    async def list_files(self) -> Sequence[str]:
        if self._cache is not None:
            return sorted(self._cache)
        async with in_turn(self._exec_lock):  # no command between the listing and the copy
            names, large = await self._find()
            if not self._unsettled:
                await self._refill(names, large)
        return names

    async def _find(self) -> tuple[list[str], set[str]]:
        """The listed files, and which of them are too large to read."""
        # A large one is printed with a "+" before its path.
        large_first = [
            "(",
            "-size",
            f"+{MAX_READ_BYTES}c",
            "-printf",
            "+%p\\0",
            "-o",
            "-print0",
            ")",
        ]
        args = self._command(["find", WORKSPACE, "-type", "f", *large_first])
        result = await self._control(args, "list files", limit=5_000_000, locked=True)
        if result.truncated:
            raise SandboxError("too many files to list")
        names: list[str] = []
        large: set[str] = set()
        for raw in filter(None, result.stdout.split(b"\0")):
            found = raw.decode("utf-8", errors="replace")
            name = found.removeprefix("+").removeprefix(f"{WORKSPACE}/")
            if is_secret_path(name) or not SKIPPED_DIRS.isdisjoint(name.split("/")[:-1]):
                continue
            names.append(name)
            if found.startswith("+"):
                large.add(name)
        return sorted(names), large

    async def _refill(self, names: Sequence[str], large: set[str]) -> None:
        """Read the listed files in one archive. Only names that passed the listing's filter are
        asked for, so a secret's contents never leave the sandbox. Files too large to read are
        not asked for: a sparse one can be any size. If it can't be done, nothing is kept and
        files are read one at a time."""
        small = [name for name in names if name not in large]
        wanted = "".join(f"{name}\0" for name in small).encode("utf-8")
        if not small or len(wanted) > _MAX_NAMES_BYTES:
            return
        tar = ["tar", "-cf", "-", "--hard-dereference", "-C", WORKSPACE]
        args = self._command([*tar, "--null", "--verbatim-files-from", "-T", "-"], stdin=True)
        result = await self._run(args, wanted, _CONTROL_TIMEOUT_S, MAX_COPY_BYTES)
        if result.timed_out or result.truncated or result.exit_code != 0:
            return
        try:
            contents = await asyncio.to_thread(_contents, result.stdout)
        except tarfile.TarError:
            return
        self._cache = {
            name: contents.get(name) for name in names if name in contents or name in large
        }
        self._refilled = True

    async def write_text(self, path: str, text: str) -> None:
        # The path is a positional argument ($1), never part of the script.
        script = 'mkdir -p -- "$(dirname -- "$1")" && cat > "$1"'
        args = self._command(["sh", "-c", script, "sh", self._inside(path)], stdin=True)
        self._cache = None
        try:
            await self._control(args, f"write {path!r}", stdin=text.encode("utf-8"))
        except asyncio.CancelledError:
            self._unsettled = True
            raise
        finally:
            self._cache = None  # a listing queued ahead of the write may have filled it

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        if not argv:
            raise SandboxError("nothing to run")
        seconds = self.policy.exec_timeout_s
        limited = ["timeout", "--signal=KILL", f"{seconds:g}", *argv]
        args = ["exec", self.name, "sh", "-c", _RUN_AND_CLEAN, "sh", *limited]
        async with in_turn(self._exec_lock):
            self._cache = None  # under the lock, so no listing can fill it before the command
            started = time.monotonic()
            try:
                result = await self._run(args, None, seconds + 15, self.policy.max_output_bytes)
            except BaseException:
                self._unsettled = True
                raise
            elapsed = time.monotonic() - started
            if result.timed_out:
                # The container stopped answering; it can't be trusted for further commands.
                await self.close()
            else:
                await self._kill_leftovers()
        return ExecResult(
            exit_code=result.exit_code,
            stdout=result.stdout.decode("utf-8", errors="replace"),
            stderr=result.stderr.decode("utf-8", errors="replace"),
            # `timeout -s KILL` ends the command with 137, but so does running out of memory,
            # so only a 137 that took the whole limit counts.
            timed_out=result.timed_out or (result.exit_code == 137 and elapsed >= seconds),
            truncated=result.truncated,
        )

    async def _kill_leftovers(self) -> None:
        """A second sweep, for a command that killed the shell meant to clean up after it.
        `kill -1` reaches every other process of the sandbox user; the kernel shields the
        container's first process."""
        args = ["exec", self.name, "sh", "-c", "kill -9 -1 2>/dev/null; true"]
        await self._run(args, None, _CONTROL_TIMEOUT_S, 4_096)

    async def snapshot(self) -> "DockerSandbox":
        args = ["exec", self.name, "tar", "-cf", "-", "-C", WORKSPACE, "."]
        saved = await self._control(args, "snapshot the workspace", limit=MAX_COPY_BYTES)
        if saved.truncated:
            raise SandboxError("the workspace is too large to snapshot")
        copy = await self._start(self.policy, self._run)
        await copy._unpack(saved.stdout)
        return copy

    async def close(self) -> None:
        if self._closed:
            return
        removal = asyncio.ensure_future(self._run(self._removal(), None, _CONTROL_TIMEOUT_S, 4_096))
        try:
            result = await asyncio.shield(removal)
        except asyncio.CancelledError:
            # The run's time limit can expire here; `docker rm` must still finish.
            await asyncio.wait([removal])
            raise
        # A failed removal can be tried again; `--rm` and the lifetime are the backstop.
        self._closed = result.exit_code == 0 and not result.timed_out


def _contents(archive: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        return {
            member.name: handle.read()
            for member in tar.getmembers()
            if (handle := tar.extractfile(member)) is not None
        }
