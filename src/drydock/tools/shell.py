"""`shell.run` and `tests.run`, executed only inside an `ExecSandbox`.

There is no shell: the model gives a program and its arguments, so `;` or `&&` are ordinary
characters. These tools can't be built over the read-only `LocalUnsafe` provider: it has no
`exec`, so nothing from the target repo ever runs on the host.
"""

import json

from pydantic import Field, field_validator

from drydock.core.messages import FrozenModel
from drydock.core.tools import Tool, tool
from drydock.pipelines.runners import PYTEST, TestRunner
from drydock.sandbox.base import ExecResult, ExecSandbox

# Puts a `src` layout project on the import path as the verifier does (pipelines/proof.py). Set
# per command, not on the container: the verifier's scripts must import pytest before any repo
# folder is importable.
IMPORTABLE = (
    "sh",
    "-c",
    'PYTHONPATH="/workspace:/workspace/src${PYTHONPATH:+:$PYTHONPATH}" exec "$@"',
    "sh",
)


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
    timeout = getattr(getattr(sandbox, "policy", None), "exec_timeout_s", 120.0) + 30

    @tool("shell.run", "Run a program in the sandboxed copy of the repo.", timeout_s=timeout)
    async def run(args: RunArgs) -> str:
        return format_result(await sandbox.exec((*IMPORTABLE, *args.argv)))

    about = f"Run {runner.name} in the sandboxed copy of the repo."

    @tool("tests.run", about, timeout_s=timeout)
    async def run_tests(args: TestArgs) -> str:
        for path in args.paths:
            if path.startswith("-"):
                raise ValueError(f"not a test path: {path!r}")  # would be read as an option
        argv = runner.run_argv(args.paths, args.keyword)
        return format_result(await sandbox.exec((*IMPORTABLE, *argv)))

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
