"""The verifier: decides by running code, not by asking a model.

Each patch is applied to a fresh copy of the unfixed code that only holds the new test. It is
accepted if it changes something other than tests and documents, the reproduction test passes,
every test that passed before still passes, and the change is within the size budget. Among
accepted patches the smallest wins.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from difflib import unified_diff
from pathlib import PurePosixPath
from uuid import uuid4

from drydock.codegraph.resolve import is_test_path
from drydock.core.caps import Caps
from drydock.core.messages import FrozenModel
from drydock.pipelines.forgery import make_controls, suspicious_lines
from drydock.pipelines.node_proof import UNSUPPORTED_NODE
from drydock.pipelines.proof import SuiteResult, new_tag_file, parse_results, without_marks
from drydock.pipelines.runners import PYTEST, TestRunner, get_runner
from drydock.pipelines.tidy import lint_output, tidy
from drydock.sandbox.base import ExecResult, ExecSandbox, SandboxError
from drydock.tools.shell import format_result

BOM = chr(0xFEFF)  # the byte-order mark some Windows editors write
NO_SOURCE_CHANGE = "no source file was changed"
NOT_A_FIX = (
    "only tests or documentation were changed: a fix must change the code, data or settings "
    "that the program uses"
)
_OFF_LIMITS = "it changes tests or the test runner configuration"
_DOC_SUFFIXES = (".md", ".markdown", ".rst", ".adoc")
_DOC_NAMES = frozenset({"readme", "changelog", "license", "authors", "contributing", "notice"})
# Markdown in these folders is usually read by the program: a prompt or a page template.
_PROGRAM_DIRS = frozenset({"src", "templates", "prompts", "skills"})
_JS_TEST = re.compile(r"\.(test|spec)\.[cm]?[jt]sx?$")


def is_test_or_document(path: str) -> bool:
    parts = PurePosixPath(path.lower()).parts
    name = PurePosixPath(parts[-1])
    named = name.stem in _DOC_NAMES and name.suffix in ("", ".txt", *_DOC_SUFFIXES)
    tests = is_test_path(path.lower()) or "__tests__" in parts or _JS_TEST.search(parts[-1])
    if named or tests:
        return True
    if parts[0] in ("doc", "docs") and len(parts) > 1:
        return name.suffix not in (".py", ".pyi")
    return name.suffix in _DOC_SUFFIXES and _PROGRAM_DIRS.isdisjoint(parts[:-1])


class FileChange(FrozenModel):
    path: str
    before: str | None  # None for a new file
    after: str


class Attempt(FrozenModel):
    hint: str
    ok: bool
    reason: str = ""  # why it was rejected
    diff: str = ""
    changed_lines: int = 0
    changed_files: int = 0
    rationale: str = ""
    changes: tuple[FileChange, ...] = ()  # the patch as whole files, for publishing
    # For telling a fixer what went wrong (`rejection_output`); they play no part in the verdict.
    rerun: str = ""  # a test file whose output shows it
    lint: tuple[str, ...] = ()  # the files ruff rejects
    private: bool = False  # the reason tells how the check works: not for the fixer


class Baseline(FrozenModel):
    """The unfixed code's results, with the reproduction test in place."""

    passed: frozenset[str]  # passed both times it was run, so a flaky test isn't held to it
    repro_failed: frozenset[str]  # the reproduction's failing tests: a fix must make these pass
    still_broken: frozenset[str] = frozenset()  # uncollectable files a fix is not asked to mend
    runner: str = "pytest"  # fixes are judged by the runner that measured this


async def run_suite(
    base: ExecSandbox, changes: Mapping[str, str], *paths: str, runner: TestRunner = PYTEST
) -> SuiteResult | None:
    """Tests on a throwaway copy of `base` with `changes` applied."""
    return (await _run_suite(base, changes, *paths, runner=runner))[0]


async def _run_suite(
    base: ExecSandbox, changes: Mapping[str, str], *paths: str, runner: TestRunner
) -> tuple[SuiteResult | None, ExecResult]:
    copy = await base.snapshot()
    try:
        for path, content in changes.items():
            await copy.write_text(path, content)
        nonce = uuid4().hex
        tag_file = new_tag_file()
        await copy.write_text(tag_file, nonce)
        result = await copy.exec(runner.suite_command(tag_file, *paths))
        if runner.name == "node" and result.exit_code == UNSUPPORTED_NODE:
            raise SandboxError(result.stderr.strip())  # say why, not "no results"
        found = None if result.timed_out else parse_results(result.stdout, nonce)
        return found, result
    finally:
        await copy.close()


async def measure_baseline(
    base: ExecSandbox,
    test_path: str,
    runner: TestRunner = PYTEST,
    *,
    note: Callable[[str], None] = lambda why: None,
    not_failing: Callable[[str], None] = lambda why: None,
) -> Baseline | None:
    """None if there is nothing to judge a fix by. `note` is told of each run that reported no
    results; `not_failing` if the reproduction ran and had no failing test."""

    async def finished(label: str, *tests: str) -> SuiteResult | None:
        # Once more if there are no results, as in `verify`.
        for attempt in (1, 2):
            found, ran = await _run_suite(base, {}, *tests, runner=runner)
            if found is not None:
                return found
            note(f"{label}, try {attempt} of 2, {_lost(ran)}")
        return None

    first = await finished("suite run 1")
    if first is None:
        return None
    second = await finished("suite run 2")
    if second is None:
        return None
    repro = await finished("reproduction run", test_path)
    if repro is None:
        return None
    if not repro.failed:
        not_failing(f"the reproduction run reported no failing test (exit code {repro.code})")
        return None
    return Baseline(
        passed=frozenset(first.passed) & frozenset(second.passed),
        repro_failed=frozenset(repro.failed),
        still_broken=frozenset(first.broken) | frozenset(second.broken),
        runner=runner.name,
    )


def _lost(ran: ExecResult) -> str:
    """Why a suite run has no results."""
    if ran.timed_out:
        return f"timed out (exit code {ran.exit_code})"
    cut = "; its output was cut at the sandbox's limit" if ran.truncated else ""
    return f"reported no results (exit code {ran.exit_code}{cut})"


async def verify(
    base: ExecSandbox,
    hint: str,
    changes: Mapping[str, str],
    test_paths: str | Sequence[str],
    baseline: Baseline,
    caps: Caps | None = None,
) -> Attempt:
    """`base` is the unfixed code plus the failing tests, found in `test_paths`."""
    caps = caps or Caps()
    paths = [test_paths] if isinstance(test_paths, str) else list(test_paths)
    runner = get_runner(baseline.runner)
    files_before, unreadable = await _originals(base, changes)
    # Keep each file's line endings and byte-order mark: a model writes plain "\n".
    changes = {path: _like(files_before.get(path), text) for path, text in changes.items()}
    failing_lint: tuple[str, ...] = ()
    if not unreadable:
        changes, failing_lint = await tidy(base, changes, files_before)
    diff, lines, files = unified(files_before, changes)

    def attempt(
        reason: str = "",
        *,
        rerun: str = "",
        lint: tuple[str, ...] = (),
        private: bool = False,
    ) -> Attempt:
        return Attempt(
            rerun=rerun.split("::")[0],
            lint=lint,
            private=private,
            hint=hint,
            ok=not reason,
            reason=reason,
            diff=diff,
            changed_lines=lines,
            changed_files=files,
            changes=tuple(
                FileChange(path=path, before=files_before.get(path), after=text)
                for path, text in sorted(changes.items())
                if files_before.get(path) != text
            ),
        )

    if withheld := set(changes) & set(getattr(base, "withheld", ())):
        why = "it was left out of the sandbox because it seems to hold a credential"
        return attempt(f"can't patch {min(withheld)}: {why}")
    if unreadable:
        return attempt(f"can't patch {unreadable}: it isn't readable UTF-8 text")
    if not files:
        return attempt(NO_SOURCE_CHANGE)
    changed = [path for path, text in changes.items() if files_before.get(path) != text]
    if all(map(is_test_or_document, changed)):
        return attempt(NOT_A_FIX)
    if forbidden := sorted(filter(runner.off_limits, changed)):
        return attempt(f"{_OFF_LIMITS}: {forbidden[0]}")
    if failing_lint:
        return attempt(f"ruff check fails on {', '.join(failing_lint)}", lint=failing_lint)
    if set(changes) & {path.split("::")[0] for path in paths}:
        return attempt("it changes the failing test itself")
    if files > caps.patch_max_files or lines > caps.patch_max_lines:
        return attempt(f"too large: {lines} lines in {files} files")
    if reaching := suspicious_lines(files_before, changes, runner):
        return attempt(f"it reaches into the test runner ({reaching})", private=True)

    async def on_base(files: Mapping[str, str], *tests: str) -> SuiteResult | None:
        return await run_suite(base, files, *tests, runner=runner)

    async def finished(files: Mapping[str, str], *tests: str) -> SuiteResult | None:
        # Once more if there are no results: on a busy machine a slow suite can hit the time limit.
        return await on_base(files, *tests) or await on_base(files, *tests)

    controls = await make_controls(base, paths, baseline.repro_failed, on_base, runner)
    repro = await finished({**changes, **controls.files}, *paths, *controls.run_paths)
    # A skipped test isn't a passing one: every test that failed before must now pass, and so
    # must the copies. Only the canary may fail.
    wanted = baseline.repro_failed | controls.expected
    # A file that can't be collected stops the whole run, canary included: that's not forgery.
    if repro is not None and repro.broken:
        # The controls break along with the original; the fixer hears only of the latter.
        own = [p for p in repro.broken if p.split("::")[0] not in controls.run_paths]
        return attempt(
            f"test files can't be collected, e.g. {min(own or repro.broken)}",
            rerun=min(own, default=""),
            private=not own,
        )
    if repro is not None and controls.canary_id not in repro.failed:
        return attempt(
            "the test results look forged: a test that must fail did not report failing",
            private=True,
        )
    if repro is None:
        return attempt("the reproduction test ran out of time or reported no results, twice")
    if set(repro.failed) - {controls.canary_id} or not wanted <= set(repro.passed):
        unmet = baseline.repro_failed - set(repro.passed)
        # Only the copies disagree: saying more would tell the fixer they exist.
        others = [t for t in repro.failed if t.split("::")[0] not in controls.run_paths]
        return attempt(
            "the reproduction test does not pass",
            rerun=min(unmet, default=paths[0]),
            private=not (unmet or others),
        )
    after = await finished(changes)
    if after is None:
        return attempt("the test suite ran out of time or reported no results, twice")
    if unmet := baseline.repro_failed - set(after.passed):
        why = "the reproduction test does not pass when the whole suite runs"
        return attempt(why, rerun=min(unmet))
    if unimportable := set(after.broken) - baseline.still_broken:
        broken_file = min(unimportable)
        return attempt(f"test files can't be collected, e.g. {broken_file}", rerun=broken_file)
    # A session-level failure (coverage gate, plugin error) leaves CI red with nothing to name.
    if after.code not in (0, 5) and not (after.failed or after.broken):
        return attempt(f"{runner.name} still fails (exit {after.code}) with no failing test")
    broken = baseline.passed - set(after.passed)
    if broken:
        again = await on_base(changes)  # once more, in case one is flaky
        broken -= set(again.passed) if again else set()
    if broken:
        return attempt(
            f"broke {len(broken)} passing test(s), e.g. {min(broken)}", rerun=min(broken)
        )
    return attempt()


async def rejection_output(base: ExecSandbox, attempt: Attempt, runner: TestRunner) -> str:
    """What running a rejected patch shows, for its fixer: a plain run on a copy of `base`, with
    none of the verifier's controls. "" if there is nothing to show."""
    if attempt.private:
        return ""
    after = {change.path: change.after for change in attempt.changes}
    try:
        if attempt.lint:
            found = [await lint_output(base, after, path) for path in attempt.lint]
            return "\n".join(found)
        if not attempt.rerun:
            return ""
        copy = await base.snapshot()
        try:
            for path, content in after.items():
                await copy.write_text(path, content)
            tag_file = new_tag_file()
            await copy.write_text(tag_file, uuid4().hex)
            result = await copy.exec(runner.proof_command(attempt.rerun, tag_file))
            return without_marks(format_result(result))
        finally:
            await copy.close()
    except SandboxError:
        return ""  # the reason alone still helps


async def still_passes(
    base: ExecSandbox,
    changes: Mapping[str, str],
    required: frozenset[str],
    broken_before: frozenset[str],
    runner: TestRunner = PYTEST,
) -> str:
    """Why `changes` on `base` are not safe to push, or "". For work with no failing test of its
    own: every test in `required` must pass, and nothing outside `broken_before` may fail."""
    if forbidden := sorted(filter(runner.off_limits, changes)):
        return f"{_OFF_LIMITS}: {forbidden[0]}"
    if not required:
        return "no test passes on the unchanged code, so the change can't be checked"

    async def on_base(files: Mapping[str, str], *tests: str) -> SuiteResult | None:
        return await run_suite(base, files, *tests, runner=runner)

    controls = await make_controls(base, [min(required)], frozenset(), on_base, runner)
    files = {**changes, **controls.files}
    result = await on_base(files) or await on_base(files)
    if result is None:
        return "the test suite ran out of time or reported no results, twice"
    if controls.canary_id not in result.failed:
        return "the test results look forged: a test that must fail did not report failing"
    missing = required - set(result.passed)
    failed = (set(result.failed) | set(result.broken)) - broken_before - {controls.canary_id}
    if missing or failed:  # once more, in case one is flaky
        again = await on_base(files)
        if again:
            missing -= set(again.passed)
            failed -= set(again.passed)
    if missing:
        return f"broke {len(missing)} passing test(s), e.g. {min(missing)}"
    if failed:
        return f"{len(failed)} test(s) fail, e.g. {min(failed)}"
    if result.code not in (0, 1, 5) and not result.broken:
        return f"{runner.name} still fails (exit {result.code})"
    return ""


async def best_effort_passes(
    base: ExecSandbox, runner: TestRunner = PYTEST
) -> tuple[frozenset[str], frozenset[str]] | None:
    """(tests that passed twice, tests that failed either time) on `base`, or None."""
    first = await run_suite(base, {}, runner=runner)
    second = await run_suite(base, {}, runner=runner)
    if first is None or second is None:
        return None
    red = {*first.failed, *first.broken, *second.failed, *second.broken}
    return frozenset(first.passed) & frozenset(second.passed), frozenset(red)


def best(attempts: list[Attempt]) -> Attempt | None:
    """The smallest accepted patch, or None."""
    accepted = [a for a in attempts if a.ok]
    return min(accepted, key=lambda a: (a.changed_lines, a.changed_files, a.hint), default=None)


async def _originals(base: ExecSandbox, changes: Mapping[str, str]) -> tuple[dict[str, str], str]:
    """The current text of each changed file that exists, and the first one that can't be read."""
    existing = set(await base.list_files())
    originals: dict[str, str] = {}
    for path in sorted(changes):
        if path not in existing:
            continue  # a new file
        try:
            originals[path] = (await base.read_bytes(path)).decode("utf-8")
        except (SandboxError, UnicodeDecodeError):
            return originals, path
    return originals, ""


def _like(before: str | None, content: str) -> str:
    if before is None:
        return content
    content = content.removeprefix(BOM)
    # Only a file that was CRLF throughout is converted: a mixed one keeps what it was given.
    crlf = "\r\n" in before and before.count("\r\n") == before.count("\n")
    if crlf:
        content = content.replace("\r\n", "\n").replace("\n", "\r\n")
    # And its last newline, or the lack of one.
    newline = "\r\n" if crlf else "\n"
    if not before.endswith("\n"):
        content = content.rstrip("\r\n")
    elif content and not content.endswith("\n"):
        content += newline
    return (BOM if before.startswith(BOM) else "") + content


def _lines(text: str) -> list[str]:
    # Only "\n" ends a line for git; str.splitlines also splits on form feeds and the like.
    return [line for line in re.split(r"(?<=\n)", text) if line]


def unified(before: Mapping[str, str], changes: Mapping[str, str]) -> tuple[str, int, int]:
    """The diff of `changes` over `before`, with its changed line and file counts."""
    chunks: list[str] = []
    empty: list[str] = []  # last: git can't read a plain diff that follows these headers
    changed_lines = changed_files = 0
    for path, content in sorted(changes.items()):
        lines = list(
            unified_diff(
                _lines(before.get(path, "")),
                _lines(content),
                f"a/{path}" if path in before else "/dev/null",
                f"b/{path}",
            )
        )
        if not lines:
            if path in before:
                continue
            # A new empty file has no lines to differ, but it is published all the same.
            changed_files += 1
            empty += [
                f"diff --git a/{path} b/{path}\n",
                "new file mode 100644\n",
                "--- /dev/null\n",
                f"+++ b/{path}\n",
            ]
            continue
        changed_files += 1
        changed_lines += sum(line.startswith(("+", "-")) for line in lines[2:])  # skip headers
        chunks += [
            line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"
            for line in lines
        ]
    return "".join(chunks + empty), changed_lines, changed_files
