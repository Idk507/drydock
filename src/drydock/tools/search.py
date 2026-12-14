"""`search.grep`: regular-expression search over a sandbox's files.

Plain Python, so it behaves the same on Windows and Linux. The pattern comes from the model, so
long lines are cut before matching to keep a pathological pattern from running away.
"""

import asyncio
import re
from fnmatch import fnmatchcase

from pydantic import Field

from drydock.core.messages import FrozenModel
from drydock.core.tools import Tool, tool
from drydock.sandbox.base import Sandbox, SandboxError

MAX_LINE_CHARS = 500


class GrepArgs(FrozenModel):
    pattern: str = Field(min_length=1, max_length=200, description="Python regular expression")
    glob: str = Field(default="*", description="Only search paths matching this, e.g. *.py")
    ignore_case: bool = False
    max_matches: int = Field(default=50, ge=1, le=200)


def search_tools(sandbox: Sandbox) -> list[Tool]:
    @tool(
        "search.grep",
        "Search file contents with a regular expression. Returns 'path:line: text'. "
        "Use it to find where something is defined or used before reading files.",
        timeout_s=60,
    )
    async def grep(args: GrepArgs) -> str:
        try:
            regex = re.compile(args.pattern, re.IGNORECASE if args.ignore_case else 0)
        except re.error as error:
            raise ValueError(f"invalid regular expression: {error}") from None
        matches: list[str] = []
        for path in await sandbox.list_files():
            if not fnmatchcase(path, args.glob):
                continue
            try:
                text = await sandbox.read_text(path)
            except SandboxError:
                continue  # binary or too large: not searchable
            room = args.max_matches - len(matches)
            matches += await asyncio.to_thread(_matching_lines, regex, path, text, room + 1)
            if len(matches) > args.max_matches:
                kept = "\n".join(matches[: args.max_matches])
                return f"{kept}\n[more matches; narrow the pattern or glob]"
        return "\n".join(matches) if matches else f"[no matches for {args.pattern!r}]"

    return [grep]


def _matching_lines(regex: re.Pattern[str], path: str, text: str, limit: int) -> list[str]:
    found: list[str] = []
    for number, line in enumerate(text.splitlines(), 1):
        cut = line[:MAX_LINE_CHARS]
        if regex.search(cut):
            found.append(f"{path}:{number}: {cut.strip()}")
            if len(found) >= limit:
                break
    return found
