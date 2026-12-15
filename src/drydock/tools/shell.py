"""`shell.run` and `tests.run`, executed only inside an `ExecSandbox`.

There is no shell: the model gives a program and its arguments, so `;` or `&&` are ordinary
characters. These tools can't be built over the read-only `LocalUnsafe` provider: it has no
`exec`, so nothing from the target repo ever runs on the host.
"""

from pydantic import Field

from drydock.core.messages import FrozenModel
from drydock.core.tools import Tool, tool
from drydock.sandbox.base import ExecResult, ExecSandbox


class RunArgs(FrozenModel):
    argv: tuple[str, ...] = Field(
        min_length=1,
        max_length=64,
        description='Program and arguments, e.g. ["python", "-m", "pytest", "-q"]. No shell.',
    )


class TestArgs(FrozenModel):
    paths: tuple[str, ...] = Field(
        default=(), max_length=20, description="Test files or node ids; empty runs everything"
    )
    keyword: str | None = Field(default=None, description="pytest -k expression")


def shell_tools(sandbox: ExecSandbox) -> list[Tool]:
    """Tools that run code in `sandbox`. Its policy sets the time and output limits."""
    timeout = getattr(getattr(sandbox, "policy", None), "exec_timeout_s", 120.0) + 30

    @tool("shell.run", "Run a program in the sandboxed copy of the repo.", timeout_s=timeout)
    async def run(args: RunArgs) -> str:
        return format_result(await sandbox.exec(args.argv))

    @tool("tests.run", "Run pytest in the sandboxed copy of the repo.", timeout_s=timeout)
    async def run_tests(args: TestArgs) -> str:
        for path in args.paths:
            if path.startswith("-"):
                raise ValueError(f"not a test path: {path!r}")  # would be read as an option
        argv = ["python", "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider"]
        if args.keyword:
            argv += ["-k", args.keyword]
        return format_result(await sandbox.exec([*argv, *args.paths]))

    return [run, run_tests]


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
