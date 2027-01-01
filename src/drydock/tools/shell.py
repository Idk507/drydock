"""`shell.run`, `tests.run` and background commands, executed only inside an `ExecSandbox`.

There is no shell: the model gives a program and its arguments, so `;` or `&&` are ordinary
characters. These tools can't be built over the read-only `LocalUnsafe` provider: it has no
`exec`, so nothing from the target repo ever runs on the host.
"""

import json

from pydantic import Field, field_validator

from drydock.core.messages import FrozenModel
from drydock.core.tools import Tool, tool
from drydock.pipelines.runners import PYTEST, TestRunner
from drydock.sandbox.base import BackgroundSandbox, ExecResult, ExecSandbox, JobStatus
from drydock.sandbox.policy import SandboxPolicy

# Puts a `src` layout project on the import path as the verifier does (pipelines/proof.py). Set
# per command, not on the container: the verifier's scripts must import pytest before any repo
# folder is importable.
IMPORTABLE = (
    "sh",
    "-c",
    'PYTHONPATH="/workspace:/workspace/src${PYTHONPATH:+:$PYTHONPATH}" exec "$@"',
    "sh",
)


class StartArgs(FrozenModel):
    argv: tuple[str, ...] = Field(
        min_length=1,
        max_length=64,
        description='Program and arguments, e.g. ["python", "-m", "pytest", "-q"]. No shell.',
    )


class TimedArgs(FrozenModel):
    timeout_s: float | None = Field(
        default=None, gt=0, description="Seconds before the command is stopped"
    )


class RunArgs(TimedArgs, StartArgs):
    pass


class JobArgs(FrozenModel):
    id: str = Field(description="The job id that shell.start returned")


class TestArgs(TimedArgs):
    paths: tuple[str, ...] = Field(
        default=(), max_length=20, description="Test files or node ids; empty runs everything"
    )
    keyword: str | None = Field(default=None, description="Only tests matching this (-k)")

    @field_validator("paths", mode="before")
    @classmethod
    def _one_path_as_text(cls, value: object) -> object:
        """Weaker models send `"a.py"` or `'["a.py"]'` where a list is expected."""
        if not isinstance(value, str):
            return value
        if value.lstrip().startswith("["):
            try:
                return json.loads(value)
            except ValueError:
                pass  # a file name that starts with a bracket
        return (value,) if value else ()


def shell_tools(sandbox: ExecSandbox, runner: TestRunner = PYTEST) -> list[Tool]:
    """Tools that run code in `sandbox`. Its policy sets the time and output limits."""
    policy = getattr(sandbox, "policy", None) or SandboxPolicy()
    ceiling = policy.timeout_ceiling_s
    background = (
        sandbox if isinstance(sandbox, BackgroundSandbox) and sandbox.supports_background else None
    )
    limits = f"timeout_s: default {policy.command_timeout(None):g}, at most {ceiling:g}."

    async def execute(argv: tuple[str, ...], asked: float | None) -> str:
        command = (*IMPORTABLE, *argv)
        if asked is None:
            result = await sandbox.exec(command)
        else:
            result = await sandbox.exec(command, timeout_s=asked)
        text = format_result(result)
        if not result.timed_out:
            return text
        used = policy.command_timeout(asked)
        ways = [f"with a larger timeout_s (at most {ceiling:g})"] if used < ceiling else []
        if background:
            ways.append("in the background with shell.start")
        advice = f" Run it {' or '.join(ways)}." if ways else ""
        return f"{text}\n[stopped after {used:g}s.{advice}]"

    about = f"Run a program in the sandboxed copy of the repo. {limits}"

    @tool("shell.run", about, timeout_s=ceiling + 30)
    async def run(args: RunArgs) -> str:
        return await execute(args.argv, args.timeout_s)

    about = f"Run {runner.name} in the sandboxed copy of the repo. {limits}"

    @tool("tests.run", about, timeout_s=ceiling + 30)
    async def run_tests(args: TestArgs) -> str:
        for path in args.paths:
            if path.startswith("-"):
                raise ValueError(f"not a test path: {path!r}")  # would be read as an option
        return await execute(tuple(runner.run_argv(args.paths, args.keyword)), args.timeout_s)

    return [run, run_tests, *(_job_tools(background) if background else [])]


def _job_tools(sandbox: BackgroundSandbox) -> list[Tool]:
    @tool(
        "shell.start",
        "Start a program in the background (a server, a long build or test run) and return "
        "its job id at once. Check on it with shell.poll.",
        timeout_s=180,
    )
    async def start(args: StartArgs) -> str:
        job = await sandbox.start((*IMPORTABLE, *args.argv))
        return f"started job {job}; read it with shell.poll, end it with shell.stop"

    @tool("shell.poll", "A background job's state and output so far.", timeout_s=180)
    async def poll(args: JobArgs) -> str:
        return _format_job(await sandbox.poll(args.id))

    @tool("shell.stop", "Stop a background job and return its output.", timeout_s=180)
    async def stop(args: JobArgs) -> str:
        return _format_job(await sandbox.stop(args.id))

    return [start, poll, stop]


def _format_job(job: JobStatus) -> str:
    if job.running:
        state = "running"
    else:
        state = "stopped" if job.exit_code is None else f"exit code {job.exit_code}"
    parts = [f"job {job.id}: {state}"]
    if job.output.strip():
        parts.append(f"--- output ---\n{job.output.rstrip()}")
    if job.truncated:
        parts.append("[output past the job's size limit was dropped]")
    return "\n".join(parts)


def format_result(result: ExecResult) -> str:
    """Exit code first: it is what the model needs most, and survives output clipping."""
    status = f"exit code {result.exit_code}"
    if result.timed_out:
        status += " (timed out)"
    parts = [status]
    for label, text in (("stdout", result.stdout), ("stderr", result.stderr)):
        if text.strip():
            parts.append(f"--- {label} ---\n{text.rstrip()}")
    if result.truncated:
        parts.append("[output was cut at the sandbox's limit]")
    return "\n".join(parts)
