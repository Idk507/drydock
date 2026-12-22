"""Read-only `git.status`, `git.diff`, `git.log` and `git.show`, run only inside an `ExecSandbox`.

The model never passes git options: each tool takes typed fields and builds the command itself, so
`--output`, `--ext-diff`, `--textconv`, `-c` and the pager can't be asked for. Revisions are
checked and must name a commit (not a blob), paths go after `--` and are taken literally, and
files that conventionally hold secrets are left out of every result.

A repository's own config can still name programs for git to run (a clean filter, for one), which
is why these exist only over a sandbox. `DockerSandbox` does not copy `.git` in, so there they
report "not a git repository"; no agent is given them yet.
"""

import re
from collections.abc import Sequence

from pydantic import Field

from drydock.core.messages import FrozenModel
from drydock.core.tools import Tool, tool
from drydock.sandbox.base import ExecResult, ExecSandbox, is_secret_path, relative_parts
from drydock.tools.shell import format_result

_GIT = (
    "git",
    "--no-pager",
    "--no-optional-locks",  # `status` would otherwise rewrite the index
    "--literal-pathspecs",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "log.showSignature=false",  # would run gpg
)
_NO_PROGRAMS = ("--no-ext-diff", "--no-textconv", "--no-renames", "--ignore-submodules=all")
# A branch, tag or hash, with `~` and `^`. No leading "-", no ":" (`HEAD:.env`), no ranges.
_REVISION = re.compile(r"(?!-)(?!.*\.\.)[\w./~^-]{1,200}")
MAX_FILES = 200


class StatusArgs(FrozenModel):
    pass


class DiffArgs(FrozenModel):
    base: str | None = Field(default=None, description="Commit to compare from")
    head: str | None = Field(default=None, description="Commit to compare to; needs base")
    staged: bool = Field(default=False, description="Show what is staged instead")
    paths: tuple[str, ...] = Field(default=(), max_length=20, description="Files or folders")


class LogArgs(FrozenModel):
    revision: str = Field(default="HEAD", description="Where to start")
    max_count: int = Field(default=20, ge=1, le=100)
    paths: tuple[str, ...] = Field(default=(), max_length=20, description="Files or folders")


class ShowArgs(FrozenModel):
    revision: str = Field(default="HEAD", description="The commit to show")
    paths: tuple[str, ...] = Field(default=(), max_length=20, description="Files or folders")


def _commit(revision: str) -> str:
    if not _REVISION.fullmatch(revision):
        raise ValueError(f"not a revision: {revision!r}")
    return f"{revision}^{{commit}}"  # a blob hash would print a file, secret or not


def _paths(paths: Sequence[str]) -> list[str]:
    for path in paths:
        relative_parts(path)  # raises for absolute paths and `..`
    return list(paths)


def git_tools(sandbox: ExecSandbox) -> list[Tool]:
    """Git tools over the repository in `sandbox`."""
    timeout = 2 * getattr(getattr(sandbox, "policy", None), "exec_timeout_s", 120.0) + 30

    async def git(*args: str) -> ExecResult:
        return await sandbox.exec([*_GIT, *args])

    async def patch(command: Sequence[str], revisions: Sequence[str], paths: list[str]) -> str:
        """Run a diff-printing command on the changed files that are not secret."""
        tail = ["--end-of-options", *revisions, "--"]
        names_command = [*command, *_NO_PROGRAMS, "--name-only", "-z", "--format="]
        listed = await git(*names_command, *tail, *paths)
        if listed.exit_code != 0 or listed.timed_out:
            return format_result(listed)
        names = [name for name in listed.stdout.strip("\n").split("\0") if name]
        shown = [name for name in names if not is_secret_path(name)]
        notes = []
        if len(shown) < len(names):
            notes.append("[files that may hold secrets are left out]")
        if len(shown) > MAX_FILES or listed.truncated:
            notes.append(f"[only the first {MAX_FILES} files or fewer; narrow with paths]")
            shown = shown[:MAX_FILES]
        if not shown:
            # Without paths git would print everything, secrets included.
            return "\n".join(["no file changes to show", *notes])
        result = await git(*command, *_NO_PROGRAMS, "--format=", "--patch", *tail, *shown)
        return "\n".join([format_result(result), *notes])

    @tool("git.status", "Changed and untracked files (porcelain format).", timeout_s=timeout)
    async def status(args: StatusArgs) -> str:
        result = await git(
            "status", "--porcelain=v1", "-z", "--no-renames", "--ignore-submodules=all"
        )
        if result.exit_code != 0 or result.timed_out:
            return format_result(result)
        entries = [e for e in result.stdout.split("\0") if e and not is_secret_path(e[3:])]
        if result.truncated:
            entries.append("[the list is incomplete]")
        return "\n".join(entries) or "nothing changed"

    @tool("git.diff", "Changes in the working tree, index or between commits.", timeout_s=timeout)
    async def diff(args: DiffArgs) -> str:
        if args.head and not args.base:
            raise ValueError("head needs base")
        if args.head and args.staged:
            raise ValueError("staged can't be combined with head")
        command = ["diff", "--cached"] if args.staged else ["diff"]
        revisions = [_commit(r) for r in (args.base, args.head) if r]
        return await patch(command, revisions, _paths(args.paths))

    @tool("git.log", "Commit history: hash, date, author and subject.", timeout_s=timeout)
    async def log(args: LogArgs) -> str:
        return format_result(
            await git(
                "log",
                f"--max-count={args.max_count}",
                "--date=short",
                "--format=%h %ad %an: %s",
                "--end-of-options",
                _commit(args.revision),
                "--",
                *_paths(args.paths),
            )
        )

    @tool("git.show", "One commit: its message and changes.", timeout_s=timeout)
    async def show(args: ShowArgs) -> str:
        revision = _commit(args.revision)
        header = await git(
            "log", "--max-count=1", "--format=%H%n%an, %ad%n%n%B", "--end-of-options",
            revision, "--",
        )  # fmt: skip
        if header.exit_code != 0 or header.timed_out:
            return format_result(header)
        changes = await patch(
            ["show", "--diff-merges=first-parent"], [revision], _paths(args.paths)
        )
        return f"{header.stdout.rstrip()}\n\n{changes}"

    return [status, diff, log, show]
