"""`fs.read` and `fs.list`, over a sandbox."""

from pydantic import Field

from drydock.core.messages import FrozenModel
from drydock.core.tools import Tool, tool
from drydock.sandbox.base import Sandbox, incomplete_note, path_matches

MAX_READ_LINES = 2000
MAX_LISTED = 500
MAX_READ_CHARS = 28_000  # below the registry's output limit
MAX_LINE_CHARS = 2_000


class ReadArgs(FrozenModel):
    path: str = Field(description="File path relative to the repo root, e.g. src/app.py")
    start_line: int = Field(default=1, ge=1, description="First line to return (1-based)")
    max_lines: int = Field(default=MAX_READ_LINES, ge=1, le=MAX_READ_LINES)


class ListArgs(FrozenModel):
    pattern: str = Field(
        default="*",
        description="Glob matched against the whole path; '*' also crosses '/', e.g. src/*.py",
    )


def fs_tools(sandbox: Sandbox) -> list[Tool]:
    """The read-only file tools for one repository."""

    @tool(
        "fs.read",
        "Read a text file from the repo. Lines are numbered. For long files, ask for a range.",
    )
    async def read(args: ReadArgs) -> str:
        lines = (await sandbox.read_text(args.path)).splitlines()
        first = args.start_line - 1
        shown = lines[first : first + args.max_lines]
        if not shown:
            return f"[{args.path} has {len(lines)} lines; nothing from line {args.start_line}]"
        # Stop on a line boundary within the character budget, so the registry's clipping never
        # removes the note saying where to continue.
        numbered: list[str] = []
        size = 0
        for number, line in enumerate(shown, first + 1):
            entry = f"{number}\t{line[:MAX_LINE_CHARS]}"
            if numbered and size + len(entry) > MAX_READ_CHARS:
                break
            numbered.append(entry)
            size += len(entry) + 1
        body = "\n".join(numbered)
        remaining = len(lines) - (first + len(numbered))
        if remaining > 0:
            body += (
                f"\n[{remaining} more lines; continue with start_line={first + len(numbered) + 1}]"
            )
        return body

    @tool("fs.list", "List files in the repo, optionally filtered by a glob pattern.")
    async def list_files(args: ListArgs) -> str:
        files = [f for f in await sandbox.list_files() if path_matches(f, args.pattern)]
        partial = incomplete_note(sandbox)
        if not files:
            return f"[no files match {args.pattern!r}]{partial}"
        shown = "\n".join(files[:MAX_LISTED])
        if len(files) > MAX_LISTED:
            shown += f"\n[{len(files) - MAX_LISTED} more; use a narrower pattern]"
        return shown + partial

    return [read, list_files]
