"""Command timeouts and background commands in the Docker provider, with a fake `docker`."""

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

    async def __call__(
        self, args: Sequence[str], stdin: bytes | None, timeout_s: float, limit: int
    ) -> RawResult:
        self.calls.append(list(args))
        self.limits.append(timeout_s)
        script = args[4] if len(args) > 4 else ""
        if "setsid" in script:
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


async def test_the_ceiling_is_never_below_the_default() -> None:
    assert SandboxPolicy(exec_timeout_s=3600).command_timeout(3000) == 3000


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
