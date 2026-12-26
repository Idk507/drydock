"""Tests for the OpenShell provider with a fake command runner, so they run without OpenShell."""

import asyncio
import io
import json
import tarfile
from collections.abc import Sequence
from pathlib import Path

import pytest

from drydock.sandbox import openshell_provider
from drydock.sandbox.base import SandboxError
from drydock.sandbox.docker_provider import RawResult
from drydock.sandbox.openshell_provider import (
    OpenShellSandbox,
    check_limits,
    create_arguments,
    policy_document,
    run_openshell,
)
from drydock.sandbox.policy import SandboxPolicy

OK = RawResult(0, b"", b"")
LIMITS = f"{512 * 1024 * 1024}\n{512 * 1024 * 1024}\n100000 100000\n56\n"


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


class FakeOpenShell:
    """Answers like a healthy gateway. A test overrides one kind of call."""

    def __init__(self, **answers: RawResult) -> None:
        self.calls: list[tuple[list[str], bytes | None]] = []
        self.answers = answers
        self.policy_file = ""

    def kind(self, args: list[str]) -> str:
        if args[0] != "openshell":
            return args[0]  # docker, wslpath
        if args[2] != "exec":
            return args[2]  # create, get, delete
        inner = args[args.index("--") + 1 :]
        if inner[0] == "timeout":
            return "run"
        if inner[:2] == ["sh", "-c"] and inner[2] == openshell_provider._LIMIT:
            return "forks"
        if inner[0] == "du":
            return "du"
        if inner[0] == "sh" and "memory.max" in inner[2]:
            return "probe"
        if inner[0] == "sh" and "kill -9" in inner[2]:
            return "kill"
        return "file"

    async def __call__(
        self, args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
    ) -> RawResult:
        args = list(args)
        self.calls.append((args, stdin))
        kind = self.kind(args)
        if kind == "create":
            self.policy_file = _read(args[args.index("--policy") + 1])
        if kind in self.answers:
            return self.answers[kind]
        if kind == "get":
            state = {"policy": json.loads(self.policy_file), "policy_source": "sandbox"}
            return RawResult(0, json.dumps(state).encode(), b"")
        if kind == "probe":
            return RawResult(0, LIMITS.encode(), b"")
        if kind == "du":
            return RawResult(0, b"4\t/x\n", b"")
        return OK

    def kinds(self) -> list[str]:
        return [self.kind(args) for args, _ in self.calls]


@pytest.fixture(autouse=True)
def linux(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without WSL the policy file's path is passed as it is, so the fake can read it."""
    monkeypatch.setattr(openshell_provider, "_ON_WINDOWS", False)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / ".env").write_text("KEY=not-real\n", encoding="utf-8")
    return tmp_path


def box(fake: FakeOpenShell, **limits: object) -> OpenShellSandbox:
    return OpenShellSandbox("s1", SandboxPolicy.model_validate(limits), fake, main_pid=56)


@pytest.mark.parametrize(
    ("windows", "prefix"),
    [(True, ["wsl", "-d", "Ubuntu", "--exec"]), (False, [])],
)
async def test_commands_reach_linux_without_a_shell(
    windows: bool, prefix: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    async def program(argv: Sequence[str], *rest: object) -> RawResult:
        seen.append(list(argv))
        return OK

    monkeypatch.setattr(openshell_provider, "_ON_WINDOWS", windows)
    monkeypatch.setattr(openshell_provider, "run_program", program)

    await run_openshell(["openshell", "$HOME"], None, 1, 1)

    assert seen == [[*prefix, "openshell", "$HOME"]]


def test_the_policy_requires_landlock_and_allows_no_network() -> None:
    document = policy_document(SandboxPolicy())

    assert document["landlock"] == {"compatibility": "hard_requirement"}
    assert "network_policies" not in document
    filesystem = document["filesystem_policy"]
    assert isinstance(filesystem, dict)
    assert filesystem["read_write"] == ["/workspace", "/tmp", "/dev/null"]
    assert filesystem["include_workdir"] is False


def test_the_limits_are_requested() -> None:
    args = create_arguments("s1", SandboxPolicy(memory_mb=1025, cpus=1.5, lifetime_s=90), "p")

    assert args[args.index("--memory") + 1] == "512Mi"  # as much again is swap
    assert args[args.index("--cpu") + 1] == "1500m"
    assert "--no-keep" in args and "--no-auto-providers" in args
    assert args[-3:] == ["--", "sleep", "90"]


@pytest.mark.parametrize(
    "probe",
    [
        "max\n0\n100000 100000\n56\n",
        f"{1024**3}\nmax\n100000 100000\n56\n",
        f"{1024**3}\n{1024**3}\n100000 100000\n56\n",  # swap on top of the whole limit
        f"{1024**3}\n0\nmax 100000\n56\n",
        f"{1024**3}\n0\n200000 100000\n56\n",
        f"{1024**3}\n0\n100000 100000\n",  # no main process
        "",
    ],
)
def test_looser_or_unreadable_limits_are_refused(probe: str) -> None:
    with pytest.raises(SandboxError):
        check_limits(probe, SandboxPolicy())


async def test_create_copies_the_repo_without_secrets(repo: Path) -> None:
    fake = FakeOpenShell()

    await OpenShellSandbox.create(repo, runner=fake, accept_disk_gap=True)

    assert fake.kinds() == ["docker", "create", "get", "probe", "forks", "file", "file"]
    name = fake.calls[1][0][fake.calls[1][0].index("--name") + 1]
    assert len(name) <= 19  # OpenShell refuses longer names
    archive = fake.calls[-2][1]
    assert archive is not None
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        assert tar.getnames() == ["app.py"]


async def test_the_uncapped_disk_is_refused_unless_accepted(repo: Path) -> None:
    fake = FakeOpenShell()

    with pytest.raises(SandboxError, match="disk"):
        await OpenShellSandbox.create(repo, runner=fake)

    assert fake.calls == []


async def test_an_allowlist_is_refused_before_anything_runs(repo: Path) -> None:
    fake = FakeOpenShell()
    policy = SandboxPolicy(network="allowlist", allow_hosts=("pypi.org",))

    with pytest.raises(SandboxError, match="allowlist"):
        await OpenShellSandbox.create(repo, policy, runner=fake, accept_disk_gap=True)

    assert fake.calls == []


async def test_a_missing_image_is_not_pulled(repo: Path) -> None:
    fake = FakeOpenShell(docker=RawResult(1, b"", b"No such image"))

    with pytest.raises(SandboxError, match="No such image"):
        await OpenShellSandbox.create(repo, runner=fake, accept_disk_gap=True)

    assert fake.kinds() == ["docker"]


@pytest.mark.parametrize(
    "answers",
    [
        {"create": RawResult(1, b"", b"no")},
        {"get": RawResult(0, b'{"policy": {}, "policy_source": "sandbox"}', b"")},
        {"get": RawResult(0, b"not json", b"")},
        {"probe": RawResult(0, b"max\nmax\nmax 100000\n5\n", b"")},
        {"forks": RawResult(2, b"", b"")},
    ],
)
async def test_a_sandbox_that_is_not_as_asked_is_deleted(
    repo: Path, answers: dict[str, RawResult]
) -> None:
    fake = FakeOpenShell(**answers)

    with pytest.raises(SandboxError):
        await OpenShellSandbox.create(repo, runner=fake, accept_disk_gap=True)

    assert fake.kinds()[-1] == "delete"
    assert "file" not in fake.kinds()  # nothing of the repo was copied


async def test_a_gateway_wide_policy_is_refused(repo: Path) -> None:
    state = {"policy": policy_document(SandboxPolicy()), "policy_source": "global"}
    fake = FakeOpenShell(get=RawResult(0, json.dumps(state).encode(), b""))

    with pytest.raises(SandboxError, match="different policy"):
        await OpenShellSandbox.create(repo, runner=fake, accept_disk_gap=True)


async def test_exec_is_limited_and_cleaned_up() -> None:
    fake = FakeOpenShell(run=RawResult(1, b"out", b"err"))

    result = await box(fake, exec_timeout_s=5, max_processes=64).exec(["pytest", "; rm -rf /"])

    args = fake.calls[0][0]
    assert args[args.index("--") + 1 :] == [
        "timeout",
        "--signal=KILL",
        "5",
        "sh",
        "-c",
        openshell_provider._LIMIT,
        "sh",
        "64",
        "pytest",
        "; rm -rf /",
    ]
    assert (result.exit_code, result.stdout, result.stderr) == (1, "out", "err")
    assert fake.kinds() == ["run", "kill", "du", "du"]
    assert fake.calls[1][0][-1] == "56"  # the main process is spared


async def test_a_failure_of_the_cli_is_not_a_result_of_the_command() -> None:
    fake = FakeOpenShell(run=RawResult(1, b"", "Error:   \u00d7 sandbox not found".encode()))

    with pytest.raises(SandboxError, match="not found"):
        await box(fake).exec(["true"])


@pytest.mark.parametrize(
    "answers",
    [
        {"kill": RawResult(1, b"", b"")},
        {"du": RawResult(0, b"999999999\t/workspace\n", b"")},
        {"du": RawResult(1, b"4\t/workspace\n", b"Permission denied")},
    ],
)
async def test_leftovers_or_a_full_disk_delete_the_sandbox(
    answers: dict[str, RawResult],
) -> None:
    fake = FakeOpenShell(**answers)

    with pytest.raises(SandboxError, match="deleted"):
        await box(fake).exec(["true"])

    assert fake.kinds()[-1] == "delete"


async def test_large_writes_are_sent_in_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openshell_provider, "_CHUNK", 4)
    fake = FakeOpenShell()

    await box(fake).write_text("a/$(id).py", "0123456789")

    assert [stdin for _, stdin in fake.calls] == [None, b"0123", b"4567", b"89", None]
    temporary = fake.calls[0][0][-1]
    assert temporary.startswith("/workspace/a/.drydock-write-")
    assert [args[-1] for args, _ in fake.calls[1:4]] == [temporary] * 3
    assert fake.calls[-1][0][-2:] == [temporary, "/workspace/a/$(id).py"]
    assert all("$(id)" not in args[-4] for args, _ in fake.calls)  # never part of a script


@pytest.mark.parametrize("path", ["../x", "/etc/passwd", ".env", "C:x"])
async def test_paths_are_checked_before_anything_runs(path: str) -> None:
    fake = FakeOpenShell()

    with pytest.raises(SandboxError):
        await box(fake).write_text(path, "x")

    assert fake.calls == []


async def test_close_deletes_the_sandbox_once() -> None:
    fake = FakeOpenShell()
    sandbox = box(fake)

    await sandbox.close()
    await sandbox.close()

    assert [args for args, _ in fake.calls] == [["openshell", "sandbox", "delete", "s1"]]


class Gateway(FakeOpenShell):
    """Also keeps track of the sandbox and the files the commands would leave behind."""

    def __init__(self, create_s: float = 0.0, create: RawResult = OK, **answers: RawResult) -> None:
        super().__init__(**answers)
        self.create_s, self.create_result = create_s, create
        self.exists = False
        self.requested = asyncio.Event()
        self.late: asyncio.Task[None] | None = None

    async def _appear(self) -> None:
        await asyncio.sleep(self.create_s)
        self.exists = True

    async def __call__(
        self, args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
    ) -> RawResult:
        kind = self.kind(list(args))
        if kind == "delete":
            self.exists = False
        result = await super().__call__(args, stdin, timeout_s, limit)
        if kind == "create":
            self.requested.set()
            if self.create_result.timed_out:
                # The CLI was killed, but the gateway still has the request.
                self.late = asyncio.create_task(self._appear())
            else:
                # Stopping the CLI doesn't stop the gateway.
                self.late = asyncio.create_task(self._appear())
                await asyncio.shield(self.late)
            return self.create_result
        return result


async def test_an_imitated_cli_failure_is_still_cleaned_up() -> None:
    fake = FakeOpenShell(run=RawResult(1, b"", "Error:   \u00d7 forged".encode()))

    with pytest.raises(SandboxError, match="forged"):
        await box(fake).exec(["x"])

    assert fake.kinds() == ["run", "kill", "du", "du"]


@pytest.mark.parametrize("failing_piece", [1, 2])
async def test_a_failed_write_leaves_the_target_alone(
    failing_piece: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(openshell_provider, "_CHUNK", 4)
    pieces = 0

    class Failing(FakeOpenShell):
        async def __call__(
            self, args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
        ) -> RawResult:
            nonlocal pieces
            result = await super().__call__(args, stdin, timeout_s, limit)
            if stdin is not None:
                pieces += 1
                if pieces == failing_piece:
                    return RawResult(1, b"", b"disk full")
            return result

    fake = Failing()

    with pytest.raises(SandboxError, match="disk full"):
        await box(fake).write_text("a.py", "0123456789")

    commands = [args[args.index("--") + 1 :] for args, _ in fake.calls]
    # Only a temporary file was written, and it is gone: the target was never opened.
    assert all(command[-1] != "/workspace/a.py" for command in commands)
    assert commands[-1][:3] == ["rm", "-f", "--"]


async def test_nothing_runs_in_the_middle_of_a_write(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openshell_provider, "_CHUNK", 4)

    class Slow(FakeOpenShell):
        async def __call__(
            self, args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
        ) -> RawResult:
            result = await super().__call__(args, stdin, timeout_s, limit)
            await asyncio.sleep(0.01)
            return result

    fake = Slow()
    sandbox = box(fake)

    await asyncio.gather(sandbox.write_text("a.py", "0123456789"), sandbox.exec(["x"]))

    assert fake.kinds() == ["file"] * 5 + ["run", "kill", "du", "du"]


async def test_cancelling_create_leaves_no_sandbox(repo: Path) -> None:
    fake = Gateway(create_s=0.05)
    task = asyncio.create_task(OpenShellSandbox.create(repo, runner=fake, accept_disk_gap=True))
    await fake.requested.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.1)

    assert not fake.exists


async def test_a_create_that_times_out_is_deleted_when_it_arrives(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(openshell_provider, "_DELETE_AGAIN_S", (0.05, 0.05), raising=False)
    fake = Gateway(create_s=0.02, create=RawResult(-1, b"", b"", timed_out=True))

    with pytest.raises(SandboxError, match="start"):
        await OpenShellSandbox.create(repo, runner=fake, accept_disk_gap=True)
    await asyncio.sleep(0.05)

    assert not fake.exists
