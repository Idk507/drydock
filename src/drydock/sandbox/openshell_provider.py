"""A sandbox run by NVIDIA OpenShell, driven through its CLI (inside WSL on Windows).

Written against `openshell` 0.1.7 with the Docker compute driver. The repo is copied in through
`exec`, using the same file filter as the Docker provider, so secret files never leave the host.
Landlock (required, not best effort) leaves only the workspace and `/tmp` writable, and a policy
without network rules denies all egress.

OpenShell has no setting for some limits, so this provider enforces them itself and reads the
result back from the running sandbox:

- memory: OpenShell allows as much swap as memory, so half of `memory_mb` is requested.
- processes: its own cap is 2048, so commands also run under `RLIMIT_NPROC`. The kernel counts
  that per user id across the host, so other uid 1000 processes use up part of the budget.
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
_EXEC = ["openshell", "sandbox", "exec"]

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
# `kill -9 -1` would take the main process too, and with it the sandbox.
_KILL = """
round=0
while [ "$round" -lt 20 ]; do
  found=
  for p in /proc/[0-9]*; do
    p=${p#/proc/}
    case $p in 1|$$|"$1") continue ;; esac
    stat=
    { read -r stat < "/proc/$p/stat"; } 2>/dev/null
    case $stat in ''|*') Z '*) continue ;; esac
    kill -9 "$p" 2>/dev/null
    found=1
  done
  [ -z "$found" ] && exit 0
  round=$((round + 1))
done
exit 1
"""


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
        archive = await pack_repo(repo, exclude)
        contents = await asyncio.to_thread(_contents, archive)
        sandbox = await cls._start(policy, runner)
        await sandbox._unpack(archive)
        sandbox._cache = contents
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
            try:
                await sandbox._control(arguments, "start the sandbox")
                await sandbox._verify(document)
            except BaseException:
                with suppress(SandboxError, OSError):
                    await asyncio.shield(sandbox.close())
                raise
        return sandbox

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
                "the host already runs that many as uid 1000"
            )

    def _process_limit(self) -> list[str]:
        limit = self.policy.max_processes
        return ["prlimit", f"--nproc={limit}:{limit}", "--"]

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
        self, args: Sequence[str], what: str, stdin: bytes | None = None, limit: int = 65_536
    ) -> RawResult:
        run = self._in_turn if list(args[:3]) == _EXEC else self._run
        result = await run(args, stdin, _CONTROL_TIMEOUT_S, limit)
        if result.timed_out or result.exit_code != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()[:500]
            raise SandboxError(f"openshell could not {what}: {detail or 'timed out'}")
        return result

    async def _feed(self, argv: Sequence[str], data: bytes, what: str) -> None:
        """Append `data` to the file `argv` writes, in pieces `exec` accepts."""
        for start in range(0, len(data), _CHUNK):
            piece = data[start : start + _CHUNK]
            await self._control(self._command(argv, stdin=True), what, stdin=piece)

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
        target = self._inside(path)
        data = text.encode("utf-8")
        self._cache = None
        # The path is a positional argument, never part of the script.
        script = 'mkdir -p -- "$(dirname -- "$1")" && : > "$1"'
        create = self._command(["sh", "-c", script, "sh", target])
        await self._control(create, f"write {path!r}")
        await self._feed(["sh", "-c", 'cat >> "$1"', "sh", target], data, f"write {path!r}")

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        if not argv:
            raise SandboxError("nothing to run")
        self._cache = None
        seconds = self.policy.exec_timeout_s
        # The CLI's own --timeout leaves the remote process running, so `timeout` enforces it.
        inner = ["timeout", "--signal=KILL", f"{seconds:g}", *self._process_limit(), *argv]
        args = self._command(inner, timeout_s=seconds + 10)
        async with in_turn(self._exec_lock):
            started = time.monotonic()
            result = await self._run(args, None, seconds + 15, self.policy.max_output_bytes)
            elapsed = time.monotonic() - started
            stderr = result.stderr.decode("utf-8", errors="replace")
            if result.timed_out:
                await self.close()
            elif result.exit_code == 1 and stderr.startswith("Error:") and "\u00d7" in stderr:
                # The CLI failed, not the command. (A command imitating this only fails itself.)
                raise SandboxError(f"openshell could not run the command: {stderr.strip()[:500]}")
            else:
                await self._kill_leftovers()
                await self._check_disk()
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
            raise SandboxError("processes survived the command, so the sandbox was deleted")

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
        return copy
