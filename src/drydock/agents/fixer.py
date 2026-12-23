"""Fixers: several try to fix the bug independently, each with a different hint.

A fixer's answer is what it wrote with `fs.write`. Changes made any other way are thrown away,
and tests and test configuration are off limits, so a fix can't pass by weakening the tests.
"""

from collections.abc import Callable, MutableMapping

from pydantic import Field

from drydock.agents import UNTRUSTED
from drydock.core.agent import AgentSpec
from drydock.core.messages import FrozenModel
from drydock.core.tools import Tool, tool
from drydock.sandbox.base import SKIPPED_DIRS, ExecSandbox, relative_parts

HINTS = {
    "minimal": "Make the smallest change that fixes the reported behaviour.",
    "root-cause": "Fix the underlying cause, even if it is not where the symptom appears.",
    "alternative": "Assume the obvious place is not the best one; look for a better location.",
}

_PROTECTED_NAMES = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        ".pytest.ini",
        "pytest.toml",
        ".pytest.toml",
        "tox.ini",
        "setup.cfg",
        "pyproject.toml",
        "ruff.toml",  # the lint rules a fix is held to
        ".ruff.toml",
        "pytest.py",
        "sitecustomize.py",
        "usercustomize.py",
        "test.py",
        "tests.py",
    }
)
_PROTECTED_DIRS = frozenset({"tests", "test", "testing", "pytest", "_pytest"}) | SKIPPED_DIRS


class Patch(FrozenModel):
    rationale: str = Field(description="What was wrong and why this change fixes it")


class WriteFileArgs(FrozenModel):
    path: str = Field(description="Repo-relative path of a source file, using /")
    content: str = Field(max_length=200_000, description="The whole new content of the file")


def is_protected(path: str) -> bool:
    """Test files and anything that changes how tests run."""
    parts = tuple(part.lower() for part in path.split("/"))
    name = parts[-1]
    return (
        name in _PROTECTED_NAMES
        or name.endswith(".pth")
        or name.startswith("test_")
        or name.endswith("_test.py")
        or not _PROTECTED_DIRS.isdisjoint(parts[:-1])
    )


def write_file_tool(
    sandbox: ExecSandbox,
    changes: MutableMapping[str, str],
    also_protected: Callable[[str], bool] = lambda path: False,
) -> Tool:
    """`also_protected` can only add to what is off limits, never take away."""

    @tool(
        "fs.write",
        "Replace a source file with new content. Only changes made with this tool count.",
    )
    async def write_file(args: WriteFileArgs) -> str:
        if "/".join(relative_parts(args.path)) != args.path:
            raise ValueError("give a plain relative path, e.g. src/package/module.py")
        if is_protected(args.path) or also_protected(args.path):
            raise ValueError("tests and test configuration can't be changed; fix the source")
        await sandbox.write_text(args.path, args.content)
        changes[args.path] = args.content
        return f"wrote {args.path}"

    return write_file


def fixer_spec(hint: str, approach: str | None = None, skills: tuple[str, ...] = ()) -> AgentSpec:
    """A built-in hint, or a plugin's `approach`. Rules and budgets are the same for both."""
    return AgentSpec(
        name=f"fixer-{hint}",
        model_tier="strong",
        max_turns=30,
        max_output_tokens=16_000,
        max_usd=0.60,
        skills=tuple(dict.fromkeys(("minimal-diff", "read-stack-trace", *skills))),
        system_prompt=f"""You fix one bug. A test that fails because of it is already in place.

Your approach: {HINTS[hint] if approach is None else approach}

Read the code, change source files with fs.write (only those changes are kept), and run tests
with tests.run until the reproduction test passes and nothing else breaks. Don't special-case
the test. Keep the change focused.

Deliverable: a Patch (your rationale), submitted with submit_result.

{UNTRUSTED}""",
    )
