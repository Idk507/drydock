"""Reproducer: writes a test that fails because of the bug. It may only add new test files."""

import re
from collections.abc import Collection, MutableMapping

from pydantic import Field

from drydock.agents import UNTRUSTED
from drydock.core.agent import AgentSpec
from drydock.core.messages import FrozenModel
from drydock.core.tools import Tool, tool
from drydock.sandbox.base import ExecSandbox

_TEST_PATH = re.compile(r"tests/(?:[A-Za-z0-9_]+/)*test_[A-Za-z0-9_]+\.py")
_NODE_TEST_PATH = re.compile(r"tests/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.test\.(?:js|mjs|cjs|ts)")


class Repro(FrozenModel):
    # Checked on submit, so a model that names the source file is told and can correct it.
    test_path: str = Field(
        pattern=f"^(?:{_TEST_PATH.pattern}|{_NODE_TEST_PATH.pattern})$",
        description="The test file you wrote with tests.write",
    )
    explanation: str = Field(description="Why this test fails because of the reported bug")


class WriteTestArgs(FrozenModel):
    path: str = Field(description="A new file, e.g. tests/test_issue_12.py")
    content: str = Field(max_length=20_000)


def write_test_tool(
    sandbox: ExecSandbox,
    existing: Collection[str],
    written: MutableMapping[str, str],
    runner: str = "pytest",
) -> Tool:
    """Write a new test file. Existing files are off limits, so no test can be weakened.
    What was written is recorded in `written`; only that can be offered as the reproduction."""
    taken = {path.lower() for path in existing}
    pattern, wanted = _TEST_PATH, "tests/.../test_<name>.py"
    if runner == "node":
        pattern, wanted = _NODE_TEST_PATH, "tests/.../<name>.test.js (or .mjs, .cjs, .ts)"

    @tool("tests.write", "Create or rewrite your reproduction test under tests/.")
    async def write_test(args: WriteTestArgs) -> str:
        if not pattern.fullmatch(args.path):
            raise ValueError(f"write only new files named {wanted}")
        if args.path.lower() in taken:
            raise ValueError(f"{args.path} already exists; choose a new file name")
        await sandbox.write_text(args.path, args.content)
        written[args.path] = args.content
        return f"wrote {args.path}"

    return write_test


REPRODUCER = AgentSpec(
    name="reproducer",
    model_tier="standard",
    max_turns=50,
    max_output_tokens=32_000,
    max_output_ceiling=64_000,
    max_total_tokens=1_000_000,  # real repos' reproducers needed 160-370k, before any margin
    max_usd=1.50,
    skills=("python-pytest-repro", "read-stack-trace"),
    system_prompt=f"""You write one pytest test that fails because of a reported bug.

Write it with tests.write and run it with tests.run until it fails for the reported reason: an
assertion or the reported exception, not an import or syntax error. Never change the code under
test. The test must pass once the bug is fixed.
If you have the research tool, use it when the report depends on how a library behaves.

Deliverable: a Repro, submitted with submit_result.

{UNTRUSTED}""",
)


_FEATURE_PROMPT = f"""You write one pytest test that is the acceptance test for a requested feature.

Write it with tests.write and run it with tests.run until it fails because the behaviour is
missing: a failed assertion, or the exception the missing behaviour raises inside the test.
Import anything that doesn't exist yet inside the test function: a file that can't be imported
proves nothing. Check what the request asks for and no more; where it leaves a name or signature
open, follow the code's conventions. Never change the code under test. The test must pass once
the feature is there.
If you have the research tool, use it when the request depends on how a library behaves.

Deliverable: a Repro, submitted with submit_result.

{UNTRUSTED}"""


def repro_skill(runner: str) -> str:
    return "node-test-repro" if runner == "node" else f"python-{runner}-repro"


def reproducer_spec(runner: str, *, feature: bool = False) -> AgentSpec:
    """The reproducer for a repository whose tests `runner` runs."""
    spec = REPRODUCER
    if feature:
        spec = spec.model_copy(update={"system_prompt": _FEATURE_PROMPT})
    if runner == "pytest":
        return spec
    kind = "node:test" if runner == "node" else runner
    prompt = spec.system_prompt.replace("one pytest test", f"one {kind} test case")
    skills = (repro_skill(runner), "read-stack-trace")
    return spec.model_copy(update={"system_prompt": prompt, "skills": skills})
