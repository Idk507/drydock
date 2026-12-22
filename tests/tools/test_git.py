"""Tests for drydock.tools.git.

The "sandbox" here runs real git on a throwaway repository that the test itself creates, so the
flags are proven against git and not only against what we think it does.
"""

import asyncio
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from drydock.core.messages import ToolCall
from drydock.core.tools import ToolRegistry
from drydock.sandbox.base import ExecResult
from drydock.tools.git import git_tools

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


class RepoBox:
    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.ran: list[list[str]] = []

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        self.ran.append(list(argv))
        done = await asyncio.to_thread(
            subprocess.run, list(argv), cwd=self.repo, capture_output=True
        )
        return ExecResult(
            exit_code=done.returncode,
            stdout=done.stdout.decode("utf-8", errors="replace"),
            stderr=done.stderr.decode("utf-8", errors="replace"),
        )


def git(repo: Path, *args: str) -> str:
    base = ["git", "-c", "user.name=T", "-c", "user.email=t@example.invalid"]
    done = subprocess.run([*base, *args], cwd=repo, check=True, capture_output=True, text=True)
    return done.stdout.strip()


@pytest.fixture
def box(tmp_path: Path) -> RepoBox:
    git(tmp_path, "init", "--quiet")
    (tmp_path / "app.py").write_text("x = 1\n")
    (tmp_path / ".env").write_text("TOKEN=hunter2\n")
    git(tmp_path, "add", "-f", "app.py", ".env")
    git(tmp_path, "commit", "--quiet", "-m", "first")
    (tmp_path / "app.py").write_text("x = 2\n")
    (tmp_path / ".env").write_text("TOKEN=hunter3\n")
    return RepoBox(tmp_path)


async def run(box: RepoBox, name: str, **arguments: object) -> tuple[str, bool]:
    registry = ToolRegistry(git_tools(box))  # type: ignore[arg-type]
    result = await registry.run(ToolCall(id="c", name=name, arguments=arguments))  # type: ignore[arg-type]
    return result.content, result.is_error


async def test_status_and_diff_show_changes_but_not_secrets(box: RepoBox) -> None:
    status, _ = await run(box, "git.status")
    diff, _ = await run(box, "git.diff")

    assert status == " M app.py"
    assert "+x = 2" in diff
    assert "hunter" not in diff and "left out" in diff


async def test_only_secret_changes_never_fall_back_to_a_full_diff(box: RepoBox) -> None:
    diff, _ = await run(box, "git.diff", paths=[".env"])

    assert diff.startswith("no file changes to show")
    assert "hunter" not in diff


async def test_log_and_show(box: RepoBox) -> None:
    log, _ = await run(box, "git.log")
    show, _ = await run(box, "git.show")

    assert log.startswith("exit code 0") and "T: first" in log
    assert "first" in show and "+x = 1" in show
    assert "hunter" not in show


@pytest.mark.parametrize(
    "revision", ["--output=out.txt", "--ext-diff", "--textconv", "-c", "HEAD:.env", "HEAD..x"]
)
@pytest.mark.parametrize(
    ("name", "field"), [("git.diff", "base"), ("git.log", "revision"), ("git.show", "revision")]
)
async def test_options_and_blob_paths_are_refused(
    box: RepoBox, name: str, field: str, revision: str
) -> None:
    content, is_error = await run(box, name, **{field: revision})

    assert is_error and "not a revision" in content
    assert box.ran == []


async def test_a_blob_hash_is_not_printed(box: RepoBox) -> None:
    blob = git(box.repo, "rev-parse", "HEAD:.env")

    content, _ = await run(box, "git.show", revision=blob)

    assert "hunter" not in content


async def test_a_path_that_looks_like_an_option_stays_a_path(box: RepoBox) -> None:
    await run(box, "git.log", paths=["--output=out.txt"])

    assert not (box.repo / "out.txt").exists()
    assert box.ran[0][-2:] == ["--", "--output=out.txt"]


async def test_external_diff_and_textconv_programs_do_not_run(box: RepoBox) -> None:
    git(box.repo, "config", "diff.external", "touch ran-external")
    git(box.repo, "config", "diff.evil.textconv", "touch ran-textconv;")
    (box.repo / ".gitattributes").write_text("*.py diff=evil\n")

    diff, is_error = await run(box, "git.diff")
    await run(box, "git.show")

    assert not is_error and "+x = 2" in diff
    assert not list(box.repo.glob("ran-*"))


async def test_paths_outside_the_repo_are_refused(box: RepoBox) -> None:
    _, is_error = await run(box, "git.diff", paths=["../elsewhere"])

    assert is_error
    assert box.ran == []
