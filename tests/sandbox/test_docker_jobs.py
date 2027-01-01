"""Command timeouts and background commands in the Docker provider, with a fake `docker`."""

import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from drydock.sandbox.base import SandboxError
from drydock.sandbox.docker_provider import MAX_JOBS, DockerSandbox, RawResult
from drydock.sandbox.openshell_provider import OpenShellSandbox
from drydock.sandbox.policy import SandboxPolicy


class Docker:
    """Answers by what a call does, and remembers each call and its time limit."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.limits: list[float] = []
        self.state = b"running\nserving\n"
        self.sid = 40
        self.failing = ""  # calls whose program or script has this fail
        self.raising: type[BaseException] | None = None  # by the next start

    async def __call__(
        self, args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
    ) -> RawResult:
        self.calls.append(list(args))
        self.limits.append(timeout_s)
        script = args[4] if len(args) > 4 else ""
        if self.failing and (args[2] == self.failing or self.failing in script):
            return RawResult(1, b"", b"no")
        if "setsid" in script:
            if self.raising:
                error, self.raising = self.raising, None
                raise error
            self.sid += 1
            return RawResult(0, f"{self.sid}\n".encode(), b"")
        if "echo running" in script:
            return RawResult(0, self.state, b"")
        return RawResult(0, b"", b"")


def box(docker: Docker, **limits: float) -> DockerSandbox:
    return DockerSandbox("c1", SandboxPolicy.model_validate(limits), docker)


@pytest.mark.parametrize(
    ("asked", "used"), [(None, "5"), (900.0, "900"), (99_999.0, "1800"), (2.0, "2")]
)
async def test_a_call_may_set_its_timeout_up_to_the_ceiling(asked: float | None, used: str) -> None:
    docker = Docker()

    await box(docker, exec_timeout_s=5).exec(["x"], timeout_s=asked)

    command = docker.calls[0]
    assert command[command.index("--signal=KILL") + 1] == used
    assert docker.limits[0] == float(used) + 15


async def test_raising_the_default_alone_raises_the_ceiling() -> None:
    assert SandboxPolicy(exec_timeout_s=3600).command_timeout(3000) == 3000


@pytest.mark.parametrize("asked", [None, 300.0, 9000.0])
async def test_a_configured_maximum_caps_every_command(asked: float | None) -> None:
    policy = SandboxPolicy(exec_timeout_s=600, max_exec_timeout_s=60)

    assert policy.command_timeout(asked) == 60


async def test_a_started_job_survives_the_cleanup_of_later_commands() -> None:
    docker = Docker()
    sandbox = box(docker)

    job = await sandbox.start(["python", "-m", "http.server"])
    docker.calls.clear()
    await sandbox.exec(["true"])

    command, second = docker.calls
    assert job == "bg1"
    # Both sweeps name the job's session as one to leave alone, instead of `kill -9 -1`.
    assert "41" in command and "41" in second
    assert all("kill -9 -1" not in call[4] for call in docker.calls)


async def test_poll_reports_output_and_a_finished_job_is_no_longer_spared() -> None:
    docker = Docker()
    sandbox = box(docker)
    job = await sandbox.start(["x"])

    running = await sandbox.poll(job)
    docker.state = b"3\nbye\n"
    done = await sandbox.poll(job)
    docker.calls.clear()
    await sandbox.exec(["true"])

    assert (running.running, running.exit_code, running.output) == (True, None, "serving\n")
    assert (done.running, done.exit_code, done.output) == (False, 3, "bye\n")
    assert "kill -9 -1" in docker.calls[0][4]  # as with no jobs at all


async def test_stop_kills_one_job_and_leaves_the_others() -> None:
    docker = Docker()
    sandbox = box(docker)
    first, _ = await sandbox.start(["a"]), await sandbox.start(["b"])
    docker.state = b"\nstopped here\n"
    docker.calls.clear()

    status = await sandbox.stop(first)

    sweep = docker.calls[0]
    assert "42" in sweep and "41" not in sweep
    assert not status.running and status.output == "stopped here\n"


async def test_jobs_are_bounded_and_unknown_ids_are_refused() -> None:
    docker = Docker()
    sandbox = box(docker)
    for _ in range(MAX_JOBS):
        await sandbox.start(["x"])

    with pytest.raises(SandboxError, match="stop one"):
        await sandbox.start(["x"])
    with pytest.raises(SandboxError, match="no background job"):
        await sandbox.poll("bg99")

    docker.state = b"0\n"  # they have ended: starting again is allowed
    assert await sandbox.start(["x"]) == f"bg{MAX_JOBS + 1}"


async def test_nothing_is_cached_while_a_job_may_be_writing() -> None:
    docker = Docker()
    sandbox = box(docker)
    sandbox._cache = {"old.py": b""}
    job = await sandbox.start(["x"])

    for _ in range(2):
        docker.calls.clear()
        await sandbox.list_files()
        assert [call[2] for call in docker.calls] == ["find"]
        assert sandbox._cache is None

    docker.state = b"0\n"
    await sandbox.poll(job)
    await sandbox.list_files()
    assert sandbox._cache is None  # an empty listing is not archived


async def test_openshell_says_it_has_no_background_commands(tmp_path: Path) -> None:
    sandbox = OpenShellSandbox("c1", SandboxPolicy())

    assert not sandbox.supports_background
    with pytest.raises(SandboxError, match="Docker provider"):
        await sandbox.start(["x"])


async def test_a_job_seen_to_have_ended_takes_what_left_its_session_with_it() -> None:
    docker = Docker()
    sandbox = box(docker)
    job = await sandbox.start(["x"])
    docker.state = b"0\n"
    docker.calls.clear()

    await sandbox.poll(job)

    # A process that started its own session could still be writing to the workspace.
    assert "kill -9 -1" in docker.calls[-1][4]


@pytest.mark.parametrize("ends_by_itself", [False, True])
async def test_a_job_is_not_reported_ended_until_its_cleanup_worked(ends_by_itself: bool) -> None:
    docker = Docker()
    sandbox = box(docker)
    job = await sandbox.start(["x"])
    if ends_by_itself:
        docker.state = b"0\n"
    end = sandbox.poll if ends_by_itself else sandbox.stop

    docker.failing = "kill -"
    with pytest.raises(SandboxError, match="may still be running"):
        await end(job)
    docker.failing = ""
    docker.calls.clear()
    docker.state = b"\n"
    status = await end(job)

    assert not status.running
    assert "kill -9 -1" in docker.calls[0 if not ends_by_itself else 1][4]


@pytest.mark.parametrize("error", [asyncio.CancelledError, OSError])
async def test_a_start_that_is_interrupted_sweeps_what_it_may_have_launched(
    error: type[BaseException],
) -> None:
    docker = Docker()
    sandbox = box(docker)
    await sandbox.start(["kept"])
    docker.calls.clear()
    docker.raising = error

    with pytest.raises(error):
        await sandbox.start(["x"])

    sweep = docker.calls[-1]
    assert "kill -9" in sweep[4] and sweep[-1] == "41"  # the earlier job is spared


async def test_a_log_that_could_not_be_removed_is_tried_again() -> None:
    docker = Docker()
    sandbox = box(docker)
    docker.state = b"0\n"
    for _ in range(8):
        await sandbox.poll(await sandbox.start(["x"]))

    docker.failing = "rm"
    await sandbox.poll(await sandbox.start(["x"]))
    docker.failing = ""
    docker.calls.clear()
    await sandbox.start(["x"])

    removed = [call[-2] for call in docker.calls if call[2] == "rm"]
    assert removed[0].endswith("/bg1")


@pytest.mark.parametrize(("printed", "truncated"), [(1000, False), (1001, True)])
async def test_output_is_marked_cut_only_when_some_was_dropped(
    printed: int, truncated: bool
) -> None:
    docker = Docker()
    sandbox = box(docker, max_output_bytes=1000)
    job = await sandbox.start(["x"])
    # One byte past the limit is kept, to tell a full log from a cut one.
    assert "1001" in docker.calls[0]
    docker.state = b"running\n" + b"a" * printed

    status = await sandbox.poll(job)

    assert (len(status.output), status.truncated) == (1000, truncated)


async def test_a_snapshot_is_refused_while_a_job_may_be_writing() -> None:
    docker = Docker()
    sandbox = box(docker)
    await sandbox.start(["x"])
    docker.calls.clear()

    with pytest.raises(SandboxError, match="stop it"):
        await sandbox.snapshot()

    assert all("tar" not in call for call in docker.calls)
