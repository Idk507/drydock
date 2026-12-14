"""The verifier: decides by running code, not by asking a model.

Each patch is applied to a fresh copy of the unfixed code that only holds the new test. It is
accepted if the reproduction test passes, every test that passed before still passes, and the
change is within the size budget. Among accepted patches the smallest wins.
"""

from collections.abc import Mapping
from difflib import unified_diff
from uuid import uuid4

from drydock.core.messages import FrozenModel
from drydock.pipelines.proof import SuiteResult, parse_results, suite_command
from drydock.sandbox.base import ExecSandbox, SandboxError

MAX_CHANGED_FILES = 5
MAX_CHANGED_LINES = 200


class Attempt(FrozenModel):
    hint: str
    ok: bool
    reason: str = ""  # why it was rejected
    diff: str = ""
    changed_lines: int = 0
    changed_files: int = 0
    rationale: str = ""


async def run_suite(
    base: ExecSandbox, changes: Mapping[str, str], *paths: str
) -> SuiteResult | None:
    """Tests on a throwaway copy of `base` with `changes` applied."""
    copy = await base.snapshot()
    try:
        for path, content in changes.items():
            await copy.write_text(path, content)
        nonce = uuid4().hex
        result = await copy.exec(suite_command(nonce, *paths))
        return None if result.timed_out else parse_results(result.stdout, nonce)
    finally:
        await copy.close()


async def verify(
    base: ExecSandbox,
    hint: str,
    changes: Mapping[str, str],
    test_path: str,
    baseline: SuiteResult,
) -> Attempt:
    """`base` is the unfixed code plus the reproduction test; `baseline` its test results."""
    diff, lines, files = await _diff(base, changes)

    def attempt(reason: str = "") -> Attempt:
        return Attempt(
            hint=hint,
            ok=not reason,
            reason=reason,
            diff=diff,
            changed_lines=lines,
            changed_files=files,
        )

    if not files:
        return attempt("no source file was changed")
    if files > MAX_CHANGED_FILES or lines > MAX_CHANGED_LINES:
        return attempt(f"too large: {lines} lines in {files} files")
    repro = await run_suite(base, changes, test_path)
    if repro is None or repro.code != 0 or not repro.passed:
        return attempt("the reproduction test does not pass")
    after = await run_suite(base, changes)
    if after is None:
        return attempt("the test suite did not report its results")
    broken = sorted(set(baseline.passed) - set(after.passed))
    if broken:
        return attempt(f"broke {len(broken)} passing test(s), e.g. {broken[0]}")
    return attempt()


def best(attempts: list[Attempt]) -> Attempt | None:
    """The smallest accepted patch, or None."""
    accepted = [a for a in attempts if a.ok]
    return min(accepted, key=lambda a: (a.changed_lines, a.changed_files, a.hint), default=None)


async def _diff(base: ExecSandbox, changes: Mapping[str, str]) -> tuple[str, int, int]:
    chunks: list[str] = []
    changed_lines = changed_files = 0
    for path, content in sorted(changes.items()):
        try:
            before = await base.read_text(path)
            source = f"a/{path}"
        except SandboxError:
            before, source = "", "/dev/null"
        lines = list(
            unified_diff(
                before.splitlines(keepends=True),
                content.splitlines(keepends=True),
                source,
                f"b/{path}",
            )
        )
        if not lines:
            continue
        changed_files += 1
        changed_lines += sum(
            line.startswith(("+", "-"))
            for line in lines[2:]  # [0:2] are the file headers
        )
        chunks += [
            line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"
            for line in lines
        ]
    return "".join(chunks), changed_lines, changed_files
