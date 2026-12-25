"""The behaviour every exec-capable sandbox must have, run against real providers.

A provider is skipped unless it is running and the image is already present (tests never pull).
To run them: start Docker Desktop, then
`docker build -t drydock-sandbox -f docker/sandbox.Dockerfile docker`.
The OpenShell provider also needs the `openshell` CLI (in WSL on Windows) and its gateway.
"""

import json
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from drydock.sandbox.base import ExecSandbox, SandboxError
from drydock.sandbox.docker_provider import DockerSandbox
from drydock.sandbox.openshell_provider import DISTRO, OpenShellSandbox
from drydock.sandbox.policy import SandboxPolicy


def _succeeds(*argv: str) -> bool:
    if shutil.which(argv[0]) is None:
        return False
    try:
        return subprocess.run(argv, capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _ready(provider: str) -> bool:
    inspect = ("docker", "image", "inspect", SandboxPolicy().image)
    if provider == "docker":
        return _succeeds(*inspect)
    wsl = ("wsl", "-d", DISTRO, "--exec") if sys.platform == "win32" else ()
    # `list` fails when there is no gateway to talk to.
    return _succeeds(*wsl, "openshell", "sandbox", "list") and _succeeds(*wsl, *inspect)


# For other modules whose tests need a real Docker sandbox.
needs_docker = pytest.mark.skipif(
    not _ready("docker"), reason="Docker or the image is not available"
)


async def _create(provider: str, repo: Path, policy: SandboxPolicy) -> ExecSandbox:
    if not _ready(provider):
        pytest.skip(f"{provider} or the image is not available")
    if provider == "docker":
        return await DockerSandbox.create(repo, policy)
    return await OpenShellSandbox.create(repo, policy, accept_disk_gap=True)


def _project(folder: Path) -> Path:
    (folder / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (folder / ".env").write_text("KEY=not-real\n", encoding="utf-8")
    return folder


@pytest.fixture(params=["docker", "openshell"])
async def sandbox(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[ExecSandbox]:
    box = await _create(request.param, _project(tmp_path), SandboxPolicy(exec_timeout_s=20))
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


# What the OpenShell provider adds to OpenShell, so it is checked against the real thing.


@pytest.fixture
async def openshell(tmp_path: Path) -> AsyncIterator[ExecSandbox]:
    policy = SandboxPolicy(exec_timeout_s=20, memory_mb=256, workspace_mb=64)
    box = await _create("openshell", _project(tmp_path), policy)
    try:
        yield box
    finally:
        await box.close()


async def test_openshell_passes_arguments_and_names_verbatim(openshell: ExecSandbox) -> None:
    hostile = ["a b", "$HOME", ";id", "`id`", "$(id)", "'", '"', "back\\slash", "new\nline", "*"]
    code = "import json, sys; print(json.dumps(sys.argv[1:]))"

    result = await openshell.exec(["python", "-c", code, *hostile])

    assert json.loads(result.stdout) == hostile
    await openshell.write_text("d/$(id) '.txt", "x" * 3_500_000 + "end")
    size = await openshell.exec(["wc", "-c", "d/$(id) '.txt"])
    assert size.stdout.split()[0] == "3500003"

    # Replacing a file keeps its mode and leaves no temporary file behind.
    await openshell.write_text("run.sh", "#!/bin/sh\necho one\n")
    await openshell.exec(["chmod", "755", "run.sh"])
    await openshell.write_text("run.sh", "#!/bin/sh\necho two\n")
    assert (await openshell.exec(["./run.sh"])).stdout == "two\n"
    assert not [name for name in await openshell.list_files() if ".drydock-" in name]


async def test_openshell_limits_memory_and_time_and_kills_leftovers(
    openshell: ExecSandbox,
) -> None:
    read = "cd /sys/fs/cgroup; cat memory.max memory.swap.max"
    memory, swap = (await openshell.exec(["sh", "-c", read])).stdout.split()
    assert int(memory) + int(swap) <= 256 * 1024 * 1024
    limits = await openshell.exec(["sh", "-c", "grep 'Max processes' /proc/self/limits"])
    assert limits.stdout.split()[2:4] == ["256", "256"]

    await openshell.exec(["sh", "-c", "setsid sleep 299 >/dev/null 2>&1 &"])
    look = "cat /proc/[0-9]*/cmdline 2>/dev/null | tr '\\0' ' '"
    assert "sleep 299" not in (await openshell.exec(["sh", "-c", look])).stdout


async def test_openshell_stops_a_command_that_runs_too_long(tmp_path: Path) -> None:
    box = await _create("openshell", _project(tmp_path), SandboxPolicy(exec_timeout_s=2))
    try:
        assert (await box.exec(["sleep", "60"])).timed_out
        assert (await box.exec(["python", "app.py"])).stdout.strip() == "hi"
    finally:
        await box.close()


async def test_openshell_deletes_a_sandbox_that_outgrows_its_disk(openshell: ExecSandbox) -> None:
    fill = "head -c 70000000 /dev/urandom > big"

    with pytest.raises(SandboxError, match="deleted"):
        await openshell.exec(["sh", "-c", fill])


async def test_openshell_runs_pytest_and_snapshots_binary_files(openshell: ExecSandbox) -> None:
    await openshell.write_text("test_app.py", "def test_ok() -> None:\n    assert True\n")
    make = "open('blob', 'wb').write(bytes(range(256)) * 20000)"
    assert (await openshell.exec(["python", "-c", make])).exit_code == 0

    run = await openshell.exec(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"])
    assert (run.exit_code, "1 passed" in run.stdout) == (0, True)

    copy = await openshell.snapshot()
    try:
        first = await openshell.exec(["sha256sum", "blob"])
        second = await copy.exec(["sha256sum", "blob"])
        assert (second.exit_code, second.stdout) == (0, first.stdout)
    finally:
        await copy.close()


# Each survivor beats into the file `beat` while it lives, and gives up after a minute.
_SURVIVORS = {
    # A process name that looks like the zombie state in /proc/<pid>/stat.
    "a name like a zombie's": """
libc.prctl(15, b"x) Z y", 0, 0, 0)
beat()
""",
    # The main thread ends, so the process shows as a zombie while another thread runs.
    "a thread without its leader": """
threading.Thread(target=beat).start()
libc.pthread_exit(None)
""",
    # Each process forks and exits at once, to be gone before it can be killed.
    "a fork chain": """
forks = 0
while time.time() < end:
    try:
        if os.fork():
            os._exit(0)
    except OSError:
        pass
    forks += 1
    if forks % 20 == 0:
        mark()
""",
}
_SURVIVE = """
import ctypes, os, threading, time
if os.fork():
    os._exit(0)
os.setsid()
for fd in (0, 1, 2):
    os.dup2(os.open(os.devnull, os.O_RDWR), fd)
libc = ctypes.CDLL(None)
end = time.time() + 60
def mark():
    with open("beat", "w") as file:
        file.write(str(time.time_ns()))
def beat():
    while time.time() < end:
        mark()
        time.sleep(0.05)
"""


@pytest.mark.parametrize("survivor", _SURVIVORS)
async def test_openshell_lets_no_process_outlive_its_command(
    openshell: ExecSandbox, survivor: str
) -> None:
    await openshell.write_text("survive.py", _SURVIVE + _SURVIVORS[survivor])
    try:
        assert (await openshell.exec(["python", "survive.py"])).exit_code == 0
    except SandboxError as error:
        assert "deleted" in str(error)  # in doubt, the whole sandbox goes: also safe
        return

    look = "cat beat 2>/dev/null; sleep 1; echo; cat beat 2>/dev/null"
    before, after = (await openshell.exec(["sh", "-c", look])).stdout.split("\n")
    assert before == after
