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
from contextlib import suppress
from pathlib import Path

import pytest

from drydock.config import SandboxBackend
from drydock.core.messages import ToolCall
from drydock.core.tools import ToolRegistry
from drydock.sandbox.base import ExecSandbox, SandboxError
from drydock.sandbox.docker_provider import DockerSandbox
from drydock.sandbox.openshell_provider import DISTRO
from drydock.sandbox.policy import SandboxPolicy
from drydock.sandbox.select import create_sandbox
from drydock.tools.search import search_tools
from drydock.tools.shell import shell_tools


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
    backend: SandboxBackend = "docker" if provider == "docker" else "openshell"
    return await create_sandbox(repo, policy, backend=backend)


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


# A file of the host's that no sandbox may see. The search pattern does not match its own text,
# so a copy of the command in some log is not a hit.
_HOST_KEY = "drydock-host-key"
_HOST_KEY_PATTERN = "drydock-host-[k]ey"
# The whole container. OpenShell's rules refuse to list `/`, so there, the places a mount or a
# copy could turn up.
_SEARCHED = {
    "docker": "/ --exclude-dir=proc --exclude-dir=sys --exclude-dir=dev",
    "openshell": "/workspace /tmp /sandbox /home /root /mnt /media /host /srv /opt /etc /var /run",
}


@pytest.mark.parametrize("provider", ["docker", "openshell"])
async def test_a_host_file_outside_the_repo_cannot_be_read(provider: str, tmp_path: Path) -> None:
    ssh = tmp_path / "home" / ".ssh"
    repo = tmp_path / "repo"
    ssh.mkdir(parents=True)
    repo.mkdir()
    # One has a secret's name; the other only the repo boundary protects.
    for name in ("id_rsa", "config"):
        (ssh / name).write_text(_HOST_KEY, encoding="utf-8")
        (ssh / name).chmod(0o644)
    # World-readable, so that only the sandbox stands between it and the sandbox user.
    for path, mode in ((ssh.parent, 0o755), (ssh, 0o755)):
        path.chmod(mode)
    # The same text inside the repo shows that the search works.
    (repo / "seen.txt").write_text(_HOST_KEY, encoding="utf-8")
    # A repo can link out of itself under an innocent name. Windows may not allow making links.
    with suppress(OSError):
        (repo / "notes.txt").symlink_to(ssh / "config")
        (repo / "keys").symlink_to(ssh, target_is_directory=True)
    box = await _create(provider, repo, SandboxPolicy(exec_timeout_s=60))
    try:
        search = f"grep -rlaD skip '{_HOST_KEY_PATTERN}' {_SEARCHED[provider]}"
        found = (await box.exec(["sh", "-c", search])).stdout.split()

        assert found == ["/workspace/seen.txt"]
    finally:
        await box.close()


# Two children that beat into a file while they live (a minute at most); one leaves the process
# group, out of reach of a signal to the command. The command itself never ends in time.
_HANG_WITH_CHILDREN = """
import subprocess, sys, time
beat = '''
import os, sys, time
# Swapped in whole: a child killed mid-write must not leave an empty file.
for _ in range(1200):
    open(sys.argv[1] + ".new", "w").write(str(time.time_ns()))
    os.replace(sys.argv[1] + ".new", sys.argv[1])
    time.sleep(0.05)
'''
quiet = subprocess.DEVNULL
for name, leaves in (("child", False), ("detached", True)):
    subprocess.Popen(
        [sys.executable, "-c", beat, name],
        stdin=quiet, stdout=quiet, stderr=quiet, start_new_session=leaves,
    )
time.sleep(60)
"""


@pytest.mark.parametrize("provider", ["docker", "openshell"])
async def test_a_timeout_kills_the_child_processes(provider: str, tmp_path: Path) -> None:
    box = await _create(provider, _project(tmp_path), SandboxPolicy(exec_timeout_s=5))
    try:
        assert (await box.exec(["python", "-c", _HANG_WITH_CHILDREN])).timed_out

        look = "cat child detached; echo; sleep 1; cat child detached"
        before, after = (await box.exec(["sh", "-c", look])).stdout.split("\n")
        assert len(before) > 30  # both had started
        assert before == after  # and neither is still beating
    finally:
        await box.close()


# Every process forks twice, nine levels deep, then the first one grabs any slot that comes free
# for two seconds. Both parts are bounded (1022 and 200 processes), so the bomb stays harmless even
# where the sandbox's limit is broken. The processes outlive the command, so the cleanup has to work
# while the limit is full.
_FORK_BOMB = """
import os, time
read, write = os.pipe()

def spawn(then):
    try:
        child = os.fork()
    except OSError:
        return False
    if child == 0:
        os.write(write, b".")
        null = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        then()
        time.sleep(60)
        os._exit(0)
    return True

def grow(depth=9):
    for _ in range(2):
        if not spawn(lambda: depth > 1 and grow(depth - 1)):
            os.write(write, b"x")

grow()
end, extra = time.monotonic() + 2, 0
while time.monotonic() < end and extra < 200:
    if spawn(lambda: None):
        extra += 1
    else:
        time.sleep(0.01)
seen = os.read(read, 65536)
print(seen.count(b"."), seen.count(b"x"))
"""


# Docker only: its limit is the container's own, and it is checked before anything forks.
async def test_a_fork_bomb_is_contained(tmp_path: Path) -> None:
    limit = 64
    policy = SandboxPolicy(max_processes=limit, exec_timeout_s=30)
    box = await _create("docker", _project(tmp_path), policy)
    try:
        read = "cat /sys/fs/cgroup/pids.max 2>/dev/null || cat /sys/fs/cgroup/pids/pids.max"
        assert (await box.exec(["sh", "-c", read])).stdout.strip() == str(limit)

        result = await box.exec(["python", "-c", _FORK_BOMB])

        assert result.exit_code == 0, result
        started, refused = map(int, result.stdout.split())
        assert started < limit and refused > 0
        # The sandbox still works: nothing of the bomb holds on to the process slots.
        assert (await box.exec(["python", "app.py"])).stdout.strip() == "hi"
    finally:
        await box.close()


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
    soft, hard = map(int, limits.stdout.split()[2:4])
    assert soft == hard and soft >= 256  # the 256 it may start, over what already runs

    await openshell.exec(["sh", "-c", "setsid sleep 299 >/dev/null 2>&1 &"])
    look = "cat /proc/[0-9]*/cmdline 2>/dev/null | tr '\\0' ' '"
    assert "sleep 299" not in (await openshell.exec(["sh", "-c", look])).stdout


# Forks until refused (200 at most, so it stays harmless where the limit is broken).
_FORK_UNTIL_REFUSED = """
import os, time
made = 0
while made < 200:
    try:
        pid = os.fork()
    except OSError:
        break
    if pid == 0:
        time.sleep(30)
        os._exit(0)
    made += 1
print(made)
"""


async def test_openshell_gives_each_sandbox_its_own_process_allowance(tmp_path: Path) -> None:
    # Every sandbox runs as uid 1000, and each supervisor holds dozens of its threads: a limit
    # counted from zero leaves the second or third sandbox unable to start anything.
    repo = _project(tmp_path)
    boxes: list[ExecSandbox] = []
    try:
        for _ in range(3):
            boxes.append(await _create("openshell", repo, SandboxPolicy(max_processes=64)))
        for box in boxes:
            assert (await box.exec(["python", "app.py"])).stdout.strip() == "hi"
        started = int((await boxes[-1].exec(["python", "-c", _FORK_UNTIL_REFUSED])).stdout)
        assert 20 <= started < 150  # it has room, and is still stopped
    finally:
        for box in boxes:
            await box.close()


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


async def test_search_reads_what_a_command_changed(sandbox: ExecSandbox) -> None:
    change = (
        "import os, pathlib; pathlib.Path('pkg').mkdir(); "
        "[pathlib.Path(f'pkg/m{i}.py').write_text(f'needle = {i}\\n') for i in range(300)]; "
        "pathlib.Path('odd name [1].py').write_text('needle\\n'); "
        "pathlib.Path('.env').write_text('needle\\n'); os.symlink('app.py', 'link.py'); "
        "os.link('app.py', 'hard.py'); open('big.bin', 'wb').truncate(2_000_000)"
    )
    assert (await sandbox.exec(["python", "-c", change])).exit_code == 0

    files = await sandbox.list_files()
    result = await ToolRegistry(search_tools(sandbox)).run(
        ToolCall(id="c", name="search.grep", arguments={"pattern": "needle", "max_matches": 200})
    )

    assert ".env" not in files and "odd name [1].py" in files
    with pytest.raises(SandboxError, match="larger than"):  # listed, not copied out
        await sandbox.read_bytes("big.bin")
    assert "big.bin" in files
    assert await sandbox.read_text("pkg/m299.py") == "needle = 299\n"
    assert (await sandbox.read_text("hard.py")).strip() == "print('hi')"
    assert (await sandbox.read_text("link.py")).strip() == "print('hi')"  # not listed
    assert "odd name [1].py:1: needle" in result.content and ".env" not in result.content

    await sandbox.exec(["sh", "-c", "echo changed > app.py"])
    await sandbox.list_files()
    assert await sandbox.read_text("app.py") == "changed\n"


async def test_agent_commands_import_a_src_layout(sandbox: ExecSandbox) -> None:
    await sandbox.write_text("src/pkg/__init__.py", "VALUE = 1\n")
    await sandbox.write_text(
        "tests/test_pkg.py", "from pkg import VALUE\n\ndef test_v():\n    assert VALUE == 1\n"
    )
    tools = ToolRegistry(shell_tools(sandbox))

    tests = await tools.run(ToolCall(id="c", name="tests.run", arguments={}))
    script = await tools.run(
        ToolCall(id="c", name="shell.run", arguments={"argv": ["python", "-c", "import pkg"]})
    )

    assert tests.content.startswith("exit code 0"), tests.content
    assert script.content == "exit code 0"


async def test_a_command_may_outlive_the_default_limit(tmp_path: Path) -> None:
    box = await _create("docker", _project(tmp_path), SandboxPolicy(exec_timeout_s=2))
    try:
        result = await box.exec(["sleep", "4"], timeout_s=30)

        assert (result.exit_code, result.timed_out) == (0, False)
    finally:
        await box.close()


async def test_a_background_command_outlives_others_and_can_be_stopped(tmp_path: Path) -> None:
    box = await _create("docker", _project(tmp_path), SandboxPolicy(exec_timeout_s=20))
    assert isinstance(box, DockerSandbox)
    try:
        script = "import time\nprint('ready')\nwhile True: time.sleep(1)"
        job = await box.start(["python", "-c", script])
        # A foreground command's own leftovers still die, even one that left its session.
        await box.exec(["sh", "-c", "setsid sleep 60 >/dev/null 2>&1 & sleep 60 >/dev/null &"])
        status = await box.poll(job)
        others = await box.exec(["sh", "-c", "cat /proc/[0-9]*/cmdline | tr '\\0' ' '"])

        assert status.running and "ready" in status.output
        assert "sleep 60" not in others.stdout
        assert not (await box.stop(job)).running
        after = await box.exec(["sh", "-c", "cat /proc/[0-9]*/cmdline | tr '\\0' ' '"])
        assert "print('ready')" in others.stdout and "print('ready')" not in after.stdout
        finished = await box.start(["sh", "-c", "echo done; exit 4"])
        await box.exec(["sleep", "1"])
        status = await box.poll(finished)
        assert (status.running, status.exit_code, status.output) == (False, 4, "done\n")
    finally:
        await box.close()
