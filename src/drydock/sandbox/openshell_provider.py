"""A sandbox run by NVIDIA OpenShell, driven through its CLI (inside WSL on Windows).

Written against `openshell` 0.1.7 with the Docker compute driver. The repo is copied in through
`exec`, using the same file filter as the Docker provider, so secret files never leave the host.
Landlock (required, not best effort) leaves only the workspace and `/tmp` writable, and a policy
without network rules denies all egress.

OpenShell has no setting for some limits, so this provider enforces them itself and reads the
result back from the running sandbox:

- memory: OpenShell allows as much swap as memory, so half of `memory_mb` is requested.
- processes: its own cap is 2048, so commands also run under `RLIMIT_NPROC`. The kernel counts
  that per user id across the host, so each command's limit is `max_processes` on top of what
  uid 1000 already runs when it starts.
- lifetime: the sandbox's main process is a `sleep`; `--no-keep` deletes the sandbox when it ends.

The disk size of the workspace and `/tmp` can't be capped. It is only checked after each command,
so `create` refuses unless the caller passes `accept_disk_gap=True`.
"""

import asyncio
import json
import math
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from drydock.core.deadline import in_turn
from drydock.sandbox.base import ExecResult, SandboxError
from drydock.sandbox.docker_provider import (
    MAX_COPY_BYTES,
    WORKSPACE,
    DockerSandbox,
    RawResult,
    Runner,
    _contents,
    pack_repo,
    run_program,
)
from drydock.sandbox.policy import SandboxPolicy

DISTRO = "Ubuntu"
_ON_WINDOWS = sys.platform == "win32"
_CONTROL_TIMEOUT_S = 120.0
_CHUNK = 3_000_000  # `exec` refuses more than 4 MiB of stdin
_TMP_MB = 256  # what the Docker provider gives /tmp
_DELETE_AGAIN_S = (1.0, 4.0)  # after a failed create, in case the gateway finishes it late
_EXEC = ["openshell", "sandbox", "exec"]

# Runs "$@" able to start "$1" processes. RLIMIT_NPROC counts every process and thread of uid
# 1000 on the host, the other sandboxes' too, so a search first finds how many already run: the
# lowest limit under which a fork still works.
_LIMIT = """
most=$1
shift
top=$(prlimit --nproc --noheadings --output=HARD)
[ "$top" = unlimited ] && top=4194304
low=0
high=$top
while [ $((high - low)) -gt 1 ]; do
  middle=$(((low + high) / 2))
  if prlimit --nproc="$middle:$middle" -- sh -c 'true & wait $!' 2>/dev/null; then
    high=$middle
  else
    low=$middle
  fi
done
limit=$((high + most - 1))
[ "$limit" -gt "$top" ] && limit=$top
exec prlimit --nproc="$limit:$limit" -- "$@"
"""

# Prints the cgroup limits and the pid of the main `sleep`. It runs before any untrusted code.
_PROBE = """
cd /sys/fs/cgroup || exit 1
for f in memory.max memory.swap.max cpu.max; do read -r line < "$f" || exit 1; echo "$line"; done
for p in /proc/[0-9]*; do
  [ "$(tr '\\0' ' ' 2>/dev/null < "$p/cmdline")" = "sleep $1 " ] && echo "${p#/proc/}"
done
exit 0
"""

# Kills every process except the supervisor (1), the main `sleep` ($1) and this shell.
# OpenShell refuses `kill -1`, so this goes through /proc, and a fork chain can stay ahead of
# that: a pass can find nothing while a process is alive. A pass therefore only counts if the
# last field of /proc/loadavg, the newest pid handed out, didn't change while it ran, which
# means nothing forked. The loop itself uses builtins only. It takes several such passes in a
# row, and giving up (exit 1) gets the sandbox deleted.
# The state comes from `status`, where a process can't forge it through its name. A zombie with
# more than one thread is still running, and every process is signalled, zombie or not.
# The main process is woken at the end: stopped, it would never expire.
_KILL = """
empty=0
round=0
while [ "$empty" -lt 3 ]; do
  [ "$round" -lt 40 ] || exit 1
  round=$((round + 1))
  read -r a b c d before < /proc/loadavg || exit 1
  found=
  for p in /proc/[0-9]*; do
    p=${p#/proc/}
    case $p in 1|$$|"$1") continue ;; esac
    state=
    threads=
    { while read -r key value rest; do
        case $key in State:) state=$value ;; Threads:) threads=$value ;; esac
      done < "/proc/$p/status"; } 2>/dev/null
    kill -9 "$p" 2>/dev/null
    case $state:$threads in Z:1|X:*) ;; *) found=1 ;; esac
  done
  read -r a b c d after < /proc/loadavg || exit 1
  if [ -z "$found" ] && [ "$before" = "$after" ]; then empty=$((empty + 1)); else empty=0; fi
done
kill -CONT "$1"
"""


async def _finish[T](task: asyncio.Future[T]) -> None:
    """Wait for `task` to end, however often the caller is cancelled. Its error is not raised."""
    while not task.done():
        with suppress(asyncio.CancelledError):
            await asyncio.wait([task])
    if not task.cancelled():
        task.exception()


async def run_openshell(
    args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
) -> RawResult:
    """Run a Linux program: in WSL on Windows, directly elsewhere.

    `--exec` matters: `wsl --` hands the command line to a shell, which would expand it."""
    prefix = ["wsl", "-d", DISTRO, "--exec"] if _ON_WINDOWS else []
    return await run_program([*prefix, *args], stdin, timeout_s, limit)


def policy_document(policy: SandboxPolicy) -> dict[str, object]:
    """The OpenShell policy. No `network_policies` at all means no egress."""
    if policy.network != "none":
        raise SandboxError(
            "the OpenShell provider doesn't build network allowlists yet; use 'none'"
        )
    return {
        "version": 1,
        "filesystem_policy": {
            "include_workdir": False,
            "read_only": [
                "/usr",
                "/lib",
                "/lib64",
                "/bin",
                "/sbin",
                "/etc",
                "/proc",
                "/sys/fs/cgroup",
                "/dev/urandom",
            ],
            "read_write": [WORKSPACE, "/tmp", "/dev/null"],
        },
        "landlock": {"compatibility": "hard_requirement"},
        "process": {"run_as_user": "1000", "run_as_group": "1000"},
    }


def create_arguments(name: str, policy: SandboxPolicy, policy_file: str) -> list[str]:
    """`openshell sandbox create` arguments for `policy`. JSON is valid YAML for the file."""
    millicores = math.floor(policy.cpus * 1000)
    if millicores < 1:
        raise SandboxError("OpenShell can't limit the sandbox to less than 0.001 CPU")
    return [
        "openshell",
        "sandbox",
        "create",
        "--name",
        name,
        "--from",
        policy.image,
        "--policy",
        policy_file,
        "--cpu",
        f"{millicores}m",
        "--memory",
        f"{policy.memory_mb // 2}Mi",  # the other half can be used as swap
        "--label",
        "drydock=true",
        "--env",
        "HOME=/tmp",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--no-auto-providers",  # never hand the host's credentials to a sandbox
        "--no-keep",
        "--detach",
        "--no-tty",
        "--",
        "sleep",
        str(policy.lifetime_s),
    ]


def check_limits(probe: str, policy: SandboxPolicy) -> int:
    """Refuse a sandbox whose cgroup is looser than the policy. Returns the main process's pid."""
    try:
        memory, swap, cpu, pid = probe.split("\n")[:4]
        quota, period = cpu.split()
        memory_bytes = int(memory) + int(swap)  # "max" (no limit) fails here
        cpus = int(quota) / int(period)
        main_pid = int(pid)
    except ValueError:
        raise SandboxError(f"can't confirm the sandbox's limits: {probe[:200]!r}") from None
    if memory_bytes > policy.memory_mb * 1024 * 1024:
        raise SandboxError(f"the sandbox may use {memory_bytes} bytes, more than the policy")
    if cpus > policy.cpus:
        raise SandboxError(f"the sandbox may use {cpus} CPUs, more than the policy")
    return main_pid


class OpenShellSandbox(DockerSandbox):
    """One running sandbox. Create with `OpenShellSandbox.create`, always `close()` it.

    Reading, listing and writing files are the Docker provider's, sent through `exec`."""

    supports_background = False

    def __init__(
        self, name: str, policy: SandboxPolicy, runner: Runner = run_openshell, main_pid: int = 0
    ) -> None:
        super().__init__(name, policy, runner)
        self._main_pid = main_pid

    @classmethod
    async def create(
        cls,
        repo: Path,
        policy: SandboxPolicy | None = None,
        *,
        runner: Runner = run_openshell,
        exclude: Sequence[Path] = (),
        accept_disk_gap: bool = False,
    ) -> "OpenShellSandbox":
        policy = policy or SandboxPolicy()
        if not accept_disk_gap:
            raise SandboxError(
                "OpenShell can't cap the disk space of a sandbox (workspace_mb). Use the Docker "
                "provider, or pass accept_disk_gap=True to check the size after each command only"
            )
        withheld: set[str] = set()
        archive = await pack_repo(repo, exclude, withheld)
        contents = await asyncio.to_thread(_contents, archive)
        sandbox = await cls._start(policy, runner)
        await sandbox._unpack(archive)
        sandbox._cache = dict(contents)
        sandbox.withheld = frozenset(withheld)
        return sandbox

    @classmethod
    async def _start(cls, policy: SandboxPolicy, runner: Runner) -> "OpenShellSandbox":
        name = f"drydock-{uuid4().hex[:10]}"  # OpenShell allows 19 characters
        sandbox = cls(name, policy, runner)
        document = policy_document(policy)  # refuses before anything runs
        # OpenShell would try to pull a missing image, and a registry's namesake is not ours.
        await sandbox._control(
            ["docker", "image", "inspect", "--format", "{{.Id}}", policy.image],
            f"find the image {policy.image!r}",
        )
        with TemporaryDirectory(prefix="drydock-openshell-") as folder:
            file = Path(folder) / "policy.yaml"
            file.write_text(json.dumps(document), encoding="utf-8")
            path = str(file)
            if _ON_WINDOWS:
                converted = await sandbox._control(["wslpath", "-u", path], "find the policy file")
                path = converted.stdout.decode("utf-8", errors="replace").strip()
            arguments = create_arguments(sandbox.name, policy, path)
            await sandbox._request(arguments)
        try:
            await sandbox._verify(document)
        except BaseException:
            with suppress(SandboxError, OSError):
                await asyncio.shield(sandbox.close())
            raise
        return sandbox

    async def _request(self, arguments: list[str]) -> None:
        """Run `create`. Stopping the CLI doesn't stop the gateway, so a cancelled caller waits
        for the answer before deleting, and a failed request is deleted more than once."""
        creating = asyncio.ensure_future(self._control(arguments, "start the sandbox"))
        try:
            await asyncio.shield(creating)
        except asyncio.CancelledError:
            await _finish(creating)
            await _finish(asyncio.ensure_future(self._discard(created=not creating.exception())))
            raise
        except BaseException:
            await _finish(asyncio.ensure_future(self._discard(created=False)))
            raise

    async def _discard(self, *, created: bool) -> None:
        for delay in (0.0,) if created else (0.0, *_DELETE_AGAIN_S):
            await asyncio.sleep(delay)
            self._closed = False
            with suppress(SandboxError, OSError):
                await self.close()

    async def _verify(self, document: dict[str, object]) -> None:
        """Read back what is in force. A gateway-wide policy can override the one we sent."""
        got = await self._control(
            ["openshell", "sandbox", "get", self.name, "--output", "json"],
            "read the sandbox back",
            limit=1_000_000,
        )
        try:
            state = json.loads(got.stdout)
            applied = dict(state["policy"])
            source = state["policy_source"]
        except (ValueError, KeyError, TypeError):
            raise SandboxError("can't confirm the sandbox's policy") from None
        if not applied.get("network_policies"):
            applied.pop("network_policies", None)
        if source != "sandbox" or applied != document:
            raise SandboxError("OpenShell applied a different policy from the one requested")

        script = ["sh", "-c", _PROBE, "sh", str(self.policy.lifetime_s)]
        probe = await self._control(self._command(script), "read the sandbox's limits")
        self._main_pid = check_limits(probe.stdout.decode("utf-8", errors="replace"), self.policy)

        forks = self._command([*self._process_limit(), "sh", "-c", "true & wait $!"])
        if (await self._in_turn(forks, None, _CONTROL_TIMEOUT_S, 4_096)).exit_code != 0:
            raise SandboxError(
                f"max_processes={self.policy.max_processes} leaves no room to start a process: "
                "uid 1000 can't start any more on this host"
            )

    def _process_limit(self) -> list[str]:
        return ["sh", "-c", _LIMIT, "sh", str(self.policy.max_processes)]

    def _command(
        self,
        argv: Sequence[str],
        *,
        stdin: bool = False,
        timeout_s: float = _CONTROL_TIMEOUT_S,
    ) -> list[str]:
        return [
            *_EXEC,
            "--name",
            self.name,
            "--no-tty",
            "--no-login-shell",
            "--workdir",
            WORKSPACE,
            "--timeout",
            str(math.ceil(timeout_s)),
            "--",
            *argv,
        ]

    def _removal(self) -> list[str]:
        return ["openshell", "sandbox", "delete", self.name]

    async def _control(
        self,
        args: Sequence[str],
        what: str,
        stdin: bytes | None = None,
        limit: int = 65_536,
        *,
        locked: bool = False,  # the caller already holds the exec lock
    ) -> RawResult:
        run = self._in_turn if list(args[:3]) == _EXEC and not locked else self._run
        result = await run(args, stdin, _CONTROL_TIMEOUT_S, limit)
        if result.timed_out or result.exit_code != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()[:500]
            raise SandboxError(f"openshell could not {what}: {detail or 'timed out'}")
        return result

    async def _feed(
        self, argv: Sequence[str], data: bytes, what: str, *, locked: bool = False
    ) -> None:
        """Append `data` to the file `argv` writes, in pieces `exec` accepts."""
        for start in range(0, len(data), _CHUNK):
            piece = data[start : start + _CHUNK]
            command = self._command(argv, stdin=True)
            await self._control(command, what, stdin=piece, locked=locked)

    async def _unpack(self, archive: bytes) -> None:
        copied = "/tmp/.drydock-copy.tar"
        try:
            await self._feed(["sh", "-c", 'cat >> "$1"', "sh", copied], archive, "copy the repo in")
            script = 'tar -xf "$1" -C "$2" && rm -f "$1"'
            await self._control(
                self._command(["sh", "-c", script, "sh", copied, WORKSPACE]), "unpack the repo"
            )
        except BaseException:
            await self.close()
            raise

    async def write_text(self, path: str, text: str) -> None:
        """Into a temporary file, then renamed over the target, so no half-written file is left."""
        target = self._inside(path)
        data = text.encode("utf-8")
        what = f"write {path!r}"
        temporary = f"{target.rsplit('/', 1)[0]}/.drydock-write-{uuid4().hex}"
        # Paths are positional arguments, never part of a script.
        create = 'mkdir -p -- "$(dirname -- "$1")" && : > "$1"'
        append = 'cat >> "$1"'
        # Keeps the mode of the file it replaces, and writes through a link as `>` would.
        replace = (
            't=$(readlink -f -- "$2") && { [ ! -e "$t" ] || chmod --reference="$t" "$1"; } '
            '&& mv -fT -- "$1" "$t"'
        )
        async with in_turn(self._exec_lock):
            self._cache = None
            try:
                command = self._command(["sh", "-c", create, "sh", temporary])
                await self._control(command, what, locked=True)
                await self._feed(["sh", "-c", append, "sh", temporary], data, what, locked=True)
                command = self._command(["sh", "-c", replace, "sh", temporary, target])
                await self._control(command, what, locked=True)
            except BaseException as error:
                self._unsettled = self._unsettled or isinstance(error, asyncio.CancelledError)
                remove = self._command(["rm", "-f", "--", temporary])
                await _finish(
                    asyncio.ensure_future(self._run(remove, None, _CONTROL_TIMEOUT_S, 4_096))
                )
                raise

    async def start(self, argv: Sequence[str]) -> str:
        # Every command here ends by killing all other processes (`_KILL`).
        raise SandboxError("background commands need the Docker provider, not OpenShell")

    async def exec(self, argv: Sequence[str], *, timeout_s: float | None = None) -> ExecResult:
        if not argv:
            raise SandboxError("nothing to run")
        seconds = self.policy.command_timeout(timeout_s)
        # The CLI's own --timeout leaves the remote process running, so `timeout` enforces it.
        inner = ["timeout", "--signal=KILL", f"{seconds:g}", *self._process_limit(), *argv]
        args = self._command(inner, timeout_s=seconds + 10)
        async with in_turn(self._exec_lock):
            self._cache = None  # under the lock, so no listing can fill it before the command
            started = time.monotonic()
            try:
                result = await self._run(args, None, seconds + 15, self.policy.max_output_bytes)
            except BaseException:
                self._unsettled = True
                raise
            elapsed = time.monotonic() - started
            stderr = result.stderr.decode("utf-8", errors="replace")
            if result.timed_out:
                await self.close()
            else:
                # Also when the CLI itself failed: a command can print the same thing, and the
                # remote process may outlive a lost connection.
                await self._kill_leftovers()
                await self._check_disk()
                if result.exit_code == 1 and stderr.startswith("Error:") and "\u00d7" in stderr:
                    detail = stderr.strip()[:500]
                    raise SandboxError(f"openshell could not run the command: {detail}")
        return ExecResult(
            exit_code=result.exit_code,
            stdout=result.stdout.decode("utf-8", errors="replace"),
            stderr=stderr,
            timed_out=result.timed_out or (result.exit_code == 137 and elapsed >= seconds),
            truncated=result.truncated,
        )

    async def _kill_leftovers(self) -> None:
        args = self._command(["sh", "-c", _KILL, "sh", str(self._main_pid)])
        result = await self._run(args, None, _CONTROL_TIMEOUT_S, 4_096)
        if result.exit_code != 0 or result.timed_out:
            await self.close()
            raise SandboxError(
                "couldn't confirm that no process survived the command, so the sandbox was deleted"
            )

    async def _check_disk(self) -> None:
        """Delete a sandbox that has grown past its size. Only between commands: not a hard cap."""
        for folder, megabytes in ((WORKSPACE, self.policy.workspace_mb), ("/tmp", _TMP_MB)):
            args = self._command(["du", "-s", "-k", "--", folder])
            result = await self._run(args, None, _CONTROL_TIMEOUT_S, 4_096)
            size = result.stdout.split()
            # A folder `du` can't enter could hide any amount, so that counts as too big.
            if result.exit_code == 0 and size and int(size[0]) <= megabytes * 1024:
                continue
            await self.close()
            raise SandboxError(
                f"{folder} is over {megabytes} MB or can't be measured; the sandbox was deleted"
            )

    async def snapshot(self) -> "OpenShellSandbox":
        args = self._command(["tar", "-cf", "-", "-C", WORKSPACE, "."])
        saved = await self._control(args, "snapshot the workspace", limit=MAX_COPY_BYTES)
        if saved.truncated:
            raise SandboxError("the workspace is too large to snapshot")
        copy = await self._start(self.policy, self._run)
        await copy._unpack(saved.stdout)
        copy.withheld = self.withheld
        return copy
