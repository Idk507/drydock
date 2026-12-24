"""Tests for the OpenShell provider with a fake command runner, so they run without OpenShell."""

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
        if inner[0] == "prlimit":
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
        "prlimit",
        "--nproc=64:64",
        "--",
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

    assert [stdin for _, stdin in fake.calls] == [None, b"0123", b"4567", b"89"]
    for args, _ in fake.calls:
        assert args[-1] == "/workspace/a/$(id).py" and "$(id)" not in args[-3]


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
