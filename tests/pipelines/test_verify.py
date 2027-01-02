"""The patch text must apply with real `git apply`, and keep each file's own conventions."""

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

from drydock.core.diff import parse_diff
from drydock.pipelines import verify as verify_module
from drydock.pipelines.proof import _MARK, SuiteResult
from drydock.pipelines.verify import BOM, Baseline, _like, unified
from drydock.sandbox.base import ExecResult, ExecSandbox, SandboxError

PAGE_BREAK, LINE_SEP = chr(12), chr(0x2028)  # str.splitlines breaks on both; git does not


def git_apply(root: Path, diff: str) -> None:
    (root / "fix.patch").write_bytes(diff.encode("utf-8"))
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, timeout=30)
    command = ["git", "-c", "core.autocrlf=false", "apply", "fix.patch"]
    subprocess.run(command, cwd=root, check=True, timeout=30)


@pytest.mark.parametrize(
    ("original", "written"),
    [
        ("a = 1\nb = 2\n", "a = 1\nb = 3\n"),
        ("a = 1\r\nb = 2\r\n", "a = 1\nb = 3\n"),
        (BOM + "a = 1\nb = 2\n", "a = 9\nb = 2\n"),
        (
            f"a = 1\n{PAGE_BREAK}b = 2\n{LINE_SEP}c = 3\n",
            f"a = 1\n{PAGE_BREAK}b = 5\n{LINE_SEP}c = 3\n",
        ),
        ("a = 1\nb = 2", "a = 1\nb = 3"),
        # Models often drop the last newline, or add one the file didn't have.
        ("a = 1\nb = 2\n", "a = 1\nb = 3"),
        ("a = 1\r\nb = 2\r\n", "a = 1\nb = 3"),
        ("a = 1\nb = 2", "a = 1\nb = 3\n\n\n"),
    ],
    ids=["lf", "crlf", "bom", "odd-breaks", "no-final-newline", "dropped", "dropped-crlf", "added"],
)
def test_the_patch_applies(tmp_path: Path, original: str, written: str) -> None:
    after = _like(original, written)
    diff, lines, files = unified({"app.py": original}, {"app.py": after})
    (tmp_path / "app.py").write_bytes(original.encode("utf-8"))

    git_apply(tmp_path, diff)

    assert after.endswith("\n") == original.endswith("\n")
    assert (tmp_path / "app.py").read_bytes() == after.encode("utf-8")
    assert (files, lines) == (1, 2)  # a line-ending difference isn't counted as a change


def test_a_new_file_patch_applies(tmp_path: Path) -> None:
    diff, _, _ = unified({}, {"pkg/new.py": "x = 1\n"})

    git_apply(tmp_path, diff)

    assert (tmp_path / "pkg" / "new.py").read_text(encoding="utf-8") == "x = 1\n"


@pytest.mark.parametrize(("in_full_suite", "accepted"), [("passed", True), ("skipped", False)])
async def test_the_reproduction_must_pass_in_the_full_suite(
    monkeypatch: pytest.MonkeyPatch, in_full_suite: str, accepted: bool
) -> None:
    repro = "tests/test_x.py::test_bug"

    async def run_suite(base: object, changes: object, *paths: str, **_: object) -> SuiteResult:
        ran = bool(paths) or in_full_suite == "passed"
        canary = tuple(
            f"{p}::test_canary_{p[:-3].rsplit('_', 1)[1]}" for p in paths if "canary" in p
        )
        return SuiteResult(code=0, passed=(repro,) if ran else (), failed=canary)

    class Empty:
        async def list_files(self) -> list[str]:
            return []

        async def read_bytes(self, path: str) -> bytes:
            raise SandboxError(path)

    monkeypatch.setattr(verify_module, "run_suite", run_suite)
    baseline = Baseline(passed=frozenset(), repro_failed=frozenset({repro}))

    attempt = await verify_module.verify(
        cast(ExecSandbox, Empty()), "minimal", {"new.py": "x = 1\n"}, "tests/test_x.py", baseline
    )

    assert attempt.ok is accepted


def test_a_new_empty_file_is_still_in_the_diff() -> None:
    diff, lines, files = unified({}, {"pkg/__init__.py": "", "pkg/new.py": "x = 1\n"})

    assert sorted((f.path, f.status) for f in parse_diff(diff)) == [
        ("pkg/__init__.py", "added"),
        ("pkg/new.py", "added"),
    ]
    assert (lines, files) == (1, 2)


def test_git_can_apply_a_new_empty_file_next_to_an_edit(tmp_path: Path) -> None:
    (tmp_path / "z.py").write_bytes(b"old\n")
    diff, _, files = unified({"z.py": "old\n"}, {"a/__init__.py": "", "z.py": "new\n"})
    assert files == 2

    git_apply(tmp_path, diff)

    assert (tmp_path / "a" / "__init__.py").read_bytes() == b""
    assert (tmp_path / "z.py").read_text() == "new\n"


@pytest.mark.parametrize("stage", ["reproduction", "suite"])
@pytest.mark.parametrize(("lost", "accepted"), [(1, True), (2, False)])
async def test_a_run_without_results_is_tried_once_more(
    monkeypatch: pytest.MonkeyPatch, stage: str, lost: int, accepted: bool
) -> None:
    repro = "tests/test_x.py::test_bug"
    left = lost

    async def run_suite(
        base: object, changes: object, *paths: str, **_: object
    ) -> SuiteResult | None:
        nonlocal left
        canary = tuple(
            f"{p}::test_canary_{p[:-3].rsplit('_', 1)[1]}" for p in paths if "canary" in p
        )
        if left and bool(paths) == (stage == "reproduction"):
            left -= 1
            return None
        return SuiteResult(code=0, passed=(repro,), failed=canary)

    class Empty:
        async def list_files(self) -> list[str]:
            return []

        async def read_bytes(self, path: str) -> bytes:
            raise SandboxError(path)

    monkeypatch.setattr(verify_module, "run_suite", run_suite)
    baseline = Baseline(passed=frozenset(), repro_failed=frozenset({repro}))

    attempt = await verify_module.verify(
        cast(ExecSandbox, Empty()), "minimal", {"new.py": "x = 1\n"}, "tests/test_x.py", baseline
    )

    assert attempt.ok is accepted
    assert accepted or "ran out of time" in attempt.reason


class _OnePage:
    async def list_files(self) -> list[str]:
        return []

    async def read_bytes(self, path: str) -> bytes:
        raise SandboxError(path)


@pytest.mark.parametrize(
    "paths",
    [
        ["README.md"],
        ["CHANGELOG"],
        ["docs/guide.txt", "docs/logo.svg"],
        ["conftest.py"],
        ["tests/data/case.json", "test_other.py", "NOTES.rst"],
    ],
)
async def test_a_patch_of_only_tests_and_documents_is_rejected(paths: list[str]) -> None:
    baseline = Baseline(passed=frozenset(), repro_failed=frozenset({"tests/test_x.py::test_bug"}))

    attempt = await verify_module.verify(
        cast(ExecSandbox, _OnePage()),
        "minimal",
        dict.fromkeys(paths, "text\n"),
        "tests/test_x.py",
        baseline,
    )

    assert not attempt.ok
    assert attempt.reason == verify_module.NOT_A_FIX
    assert attempt.diff and not attempt.private  # the fixer is told, and sees what it changed


@pytest.mark.parametrize(
    "path",
    ["app.py", "requirements.txt", "pkg/data.json", "src/pkg/prompt.md", "templates/page.md"],
)
def test_code_data_and_templates_count_as_a_fix(path: str) -> None:
    assert not verify_module.is_test_or_document(path)


async def test_a_patch_to_a_withheld_file_is_rejected() -> None:
    class Withholding(_OnePage):
        withheld = frozenset({"hosts.yml"})

    baseline = Baseline(passed=frozenset(), repro_failed=frozenset({"tests/test_x.py::test_bug"}))

    attempt = await verify_module.verify(
        cast(ExecSandbox, Withholding()),
        "minimal",
        {"hosts.yml": "oauth:\n"},
        "tests/test_x.py",
        baseline,
    )

    assert not attempt.ok and "hosts.yml" in attempt.reason and "credential" in attempt.reason


@pytest.mark.parametrize(
    "path", ["Tests/helper.py", "Test_app.py", "app.test.js", "ui.spec.tsx", "__tests__/a.js"]
)
def test_other_test_namings_are_tests(path: str) -> None:
    assert verify_module.is_test_or_document(path)


@pytest.mark.parametrize("path", ["pkg/prompts/system.md", "pkg/skills/review/SKILL.md"])
def test_markdown_the_program_reads_counts_as_a_fix(path: str) -> None:
    assert not verify_module.is_test_or_document(path)


class Runs:
    """A sandbox whose suite runs are scripted: "ok", "timeout", "crash", "cut" or "green"."""

    def __init__(self, *outcomes: str) -> None:
        self.outcomes = list(outcomes)
        self.tags: dict[str, str] = {}

    async def snapshot(self) -> "Runs":
        return self

    async def write_text(self, path: str, text: str) -> None:
        self.tags[path] = text

    async def close(self) -> None:
        pass

    async def exec(self, argv: list[str]) -> ExecResult:
        outcome = self.outcomes.pop(0)
        if outcome == "timeout":
            return ExecResult(exit_code=124, stdout="", stderr="", timed_out=True)
        if outcome in ("crash", "cut"):
            return ExecResult(exit_code=3, stdout="", stderr="", truncated=outcome == "cut")
        nonce = next(self.tags[arg] for arg in argv if arg in self.tags)
        failed = () if outcome == "green" else ("tests/test_x.py::test_bug",)
        result = SuiteResult(code=1, passed=("tests/test_y.py::test_old",), failed=failed)
        return ExecResult(
            exit_code=1, stdout=f"{_MARK} {nonce} {result.model_dump_json()}", stderr=""
        )


async def measure(
    *outcomes: str, not_failing: Callable[[str], None] = lambda why: None
) -> tuple[Baseline | None, list[str], Runs]:
    sandbox, notes = Runs(*outcomes), []
    baseline = await verify_module.measure_baseline(
        cast(ExecSandbox, sandbox), "tests/test_x.py", note=notes.append, not_failing=not_failing
    )
    return baseline, notes, sandbox


@pytest.mark.parametrize("lost", [0, 1, 2])
async def test_a_baseline_run_without_results_is_tried_once_more(lost: int) -> None:
    outcomes = ["ok", "ok", "ok"]
    outcomes.insert(lost, "timeout")

    baseline, notes, sandbox = await measure(*outcomes)

    assert baseline is not None and baseline.passed == {"tests/test_y.py::test_old"}
    assert not sandbox.outcomes
    [note] = notes
    assert ["suite run 1", "suite run 2", "reproduction run"][lost] in note
    assert "timed out (exit code 124)" in note


@pytest.mark.parametrize(
    ("outcome", "why"),
    [
        ("timeout", "timed out (exit code 124)"),
        ("crash", "reported no results (exit code 3)"),
        ("cut", "output was cut"),
    ],
)
async def test_two_lost_runs_give_no_baseline_and_say_why(outcome: str, why: str) -> None:
    baseline, notes, sandbox = await measure("ok", outcome, outcome)

    assert baseline is None and not sandbox.outcomes  # the reproduction is not run
    assert len(notes) == 2
    assert "suite run 2" in notes[-1] and why in notes[-1]


async def test_a_reproduction_that_does_not_fail_gives_no_baseline() -> None:
    green: list[str] = []

    baseline, lost, _ = await measure("timeout", "ok", "ok", "green", not_failing=green.append)

    assert baseline is None and len(lost) == 1  # the retried run, and nothing else
    assert "no failing test" in green[-1]
