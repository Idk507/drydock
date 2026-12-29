"""`search.grep`: regular-expression search over a sandbox's files.

Plain Python, so it behaves the same on Windows and Linux. The pattern comes from the model, so
it is matched with the `regex` library, whose timeout stops a pattern that backtracks without
end (the standard `re` would hold the interpreter, and no asyncio timeout could interrupt it).
"""

import asyncio
import time

import regex
from pydantic import Field, model_validator

from drydock.core.messages import FrozenModel
from drydock.core.tools import Tool, tool
from drydock.sandbox.base import Sandbox, SandboxError, incomplete_note, path_matches

MAX_LINE_CHARS = 500
SEARCH_BUDGET_S = 30.0  # total time spent matching, per call


class GrepArgs(FrozenModel):
    pattern: str = Field(min_length=1, max_length=200, description="Python regular expression")
    glob: str = Field(default="*", description="Only search paths matching this, e.g. *.py")
    ignore_case: bool = False
    max_matches: int = Field(default=50, ge=1, le=200)

    @model_validator(mode="before")
    @classmethod
    def _include_means_glob(cls, data: object) -> object:
        """Other search tools call it `include`, and weaker models do too."""
        if isinstance(data, dict) and "include" in data and "glob" not in data:
            return {("glob" if key == "include" else key): value for key, value in data.items()}
        return data


def search_tools(sandbox: Sandbox, *, budget_s: float = SEARCH_BUDGET_S) -> list[Tool]:
    @tool(
        "search.grep",
        "Search file contents with a regular expression. Returns 'path:line: text'. "
        "Use it to find where something is defined or used before reading files.",
        timeout_s=150,
    )
    async def grep(args: GrepArgs) -> str:
        flags = regex.IGNORECASE if args.ignore_case else 0
        literal = ""
        try:
            compiled = regex.compile(args.pattern, flags)
        except regex.error:
            # Models often search for code such as `def f(`, which is not a valid expression.
            compiled = regex.compile(regex.escape(args.pattern), flags)
            literal = "\n[not a valid regular expression, so searched as plain text]"
        matches: list[str] = []
        left = budget_s
        files = await sandbox.list_files()
        partial = incomplete_note(sandbox)
        for path in files:
            if not path_matches(path, args.glob):
                continue
            try:
                text = await sandbox.read_text(path)
            except SandboxError:
                continue  # binary or too large: not searchable
            room = args.max_matches - len(matches)
            started = time.monotonic()
            try:
                matches += await asyncio.to_thread(
                    _matching_lines, compiled, path, text, room + 1, left
                )
            except TimeoutError:
                raise ValueError(
                    "the pattern took too long to match; use a simpler one (no nested repeats)"
                ) from None
            left -= time.monotonic() - started
            if len(matches) > args.max_matches:
                kept = "\n".join(matches[: args.max_matches])
                return f"{kept}\n[more matches; narrow the pattern or glob]{literal}{partial}"
        found = "\n".join(matches) if matches else f"[no matches for {args.pattern!r}]"
        return found + literal + partial

    return [grep]


def _matching_lines(
    compiled: "regex.Pattern[str]", path: str, text: str, limit: int, budget_s: float
) -> list[str]:
    """Up to `limit` matching lines. Raises `TimeoutError` once `budget_s` is used up."""
    found: list[str] = []
    deadline = time.monotonic() + budget_s
    for number, line in enumerate(text.splitlines(), 1):
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        if compiled.search(line, timeout=left):
            found.append(f"{path}:{number}: {line[:MAX_LINE_CHARS].strip()}")
            if len(found) >= limit:
                break
    return found
