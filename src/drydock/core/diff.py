"""Read a unified diff (what `git diff` and GitHub give) without running git.

Only what review needs: which files changed, which lines were added, and which lines of the new
file a comment can be attached to.
"""

import re
from typing import Literal

from drydock.core.messages import FrozenModel

Status = Literal["added", "modified", "deleted", "renamed"]

_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class FileDiff(FrozenModel):
    path: str  # the new name, or the old one for a deleted file
    old_path: str | None = None  # set when renamed
    status: Status = "modified"
    added: tuple[tuple[int, str], ...] = ()  # (line number in the new file, text)
    commentable: frozenset[int] = frozenset()  # new-file lines shown in the diff
    context: tuple[tuple[int, str], ...] = ()  # the unchanged ones among them
    patch: str = ""  # this file's part of the diff

    def touches(self, path: str) -> bool:
        return path in (self.path, self.old_path)


class _File:
    def __init__(self) -> None:
        self.old: str | None = None
        self.new: str | None = None
        self.status: Status = "modified"
        self.added: list[tuple[int, str]] = []
        self.commentable: set[int] = set()
        self.context: list[tuple[int, str]] = []
        self.lines: list[str] = []
        self.in_body = False  # a hunk or the ---/+++ pair has been seen

    def build(self) -> FileDiff | None:
        path = self.old if self.status == "deleted" else self.new or self.old
        if path is None:
            return None
        return FileDiff(
            path=path,
            old_path=self.old if self.status == "renamed" else None,
            status=self.status,
            added=tuple(self.added),
            commentable=frozenset(self.commentable),
            context=tuple(self.context),
            patch="\n".join(self.lines) + "\n",
        )


def parse_diff(text: str) -> tuple[FileDiff, ...]:
    files: list[_File] = []
    current: _File | None = None
    old_left = new_left = line_number = 0

    for line in text.replace("\r\n", "\n").split("\n"):
        # Inside a hunk the counts decide, so a removed line such as "-- x" (shown as "--- x")
        # is never mistaken for a header.
        if current is not None and (old_left > 0 or new_left > 0):
            current.lines.append(line)
            mark = line[:1]
            if mark == "+":
                current.added.append((line_number, line[1:]))
                current.commentable.add(line_number)
                line_number += 1
                new_left -= 1
            elif mark == "-":
                old_left -= 1
            elif mark != "\\":
                current.commentable.add(line_number)
                current.context.append((line_number, line[1:]))
                line_number += 1
                old_left -= 1
                new_left -= 1
            continue

        if line.startswith("diff --git ") or (
            line.startswith("--- ") and (current is None or current.in_body)
        ):
            current = _File()
            files.append(current)
            if line.startswith("diff --git "):
                current.old, current.new = _git_header(line[len("diff --git ") :])
        if current is None:
            continue
        current.lines.append(line)

        if line.startswith("--- "):
            name = _path(line[4:], "a/")
            if name is None:
                current.status = "added"
            else:
                current.old = name
            current.in_body = True
        elif line.startswith("+++ "):
            name = _path(line[4:], "b/")
            if name is None:
                current.status = "deleted"
            else:
                current.new = name
        elif line.startswith("new file mode"):
            current.status = "added"
        elif line.startswith("deleted file mode"):
            current.status = "deleted"
        elif line.startswith("rename from "):
            current.status, current.old = "renamed", _unquote(line[len("rename from ") :])
        elif line.startswith("rename to "):
            current.status, current.new = "renamed", _unquote(line[len("rename to ") :])
        elif match := _HUNK.match(line):
            old_left = int(match[1] or 1)
            line_number = int(match[2])
            new_left = int(match[3] or 1)
            current.in_body = True

    return tuple(diff for f in files if (diff := f.build()) is not None)


def _git_header(rest: str) -> tuple[str | None, str | None]:
    """The two names of a `diff --git` line. Needed for changes with no ---/+++ (mode, binary)."""
    if rest.startswith('"'):
        match = re.match(r'("(?:\\.|[^"\\])*") (.*)', rest)
        if match is None:
            return None, None
        return _path(match[1], "a/"), _path(match[2], "b/")
    # Unquoted names may contain spaces; both halves are the same name unless renamed, and
    # renames have their own `rename from/to` lines.
    old, separator, new = rest.partition(" b/")
    return (_path(old, "a/"), new) if separator else (None, None)


def _path(raw: str, prefix: str) -> str | None:
    name = _unquote(raw.split("\t")[0].strip())
    return None if name == "/dev/null" else name.removeprefix(prefix)


def _unquote(name: str) -> str:
    """Git quotes unusual names C-style, with non-ASCII as octal bytes."""
    if not (len(name) >= 2 and name.startswith('"') and name.endswith('"')):
        return name
    raw = name[1:-1].encode("utf-8").decode("unicode_escape")
    return raw.encode("latin-1", errors="replace").decode("utf-8", errors="replace")
