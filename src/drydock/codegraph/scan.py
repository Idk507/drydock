"""Find and read a repository's Python files, within limits, without leaving its root.

Links (symlinks and Windows junctions) are never followed, so nothing outside the root is read
and no loop is walked. The secret files and folders the sandbox copy skips are skipped here.
"""

import os
import stat
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path

from drydock.sandbox.base import SKIPPED_DIRS, SandboxError, is_secret_path, relative_parts

MAX_FILE_BYTES = 1_000_000
MAX_TOTAL_BYTES = 200_000_000
MAX_FILES = 20_000
MAX_ENTRIES = 200_000


@dataclass(frozen=True)
class SourceFile:
    path: str
    data: bytes


@dataclass(frozen=True)
class Scan:
    files: tuple[SourceFile, ...]
    skipped: int
    truncated: bool


class BuildStopped(Exception):
    """The caller no longer wants the graph."""


def scan_repo(
    root: Path,
    only: Collection[str] | None = None,
    stopped: Callable[[], bool] = lambda: False,
) -> Scan:
    """With `only`, no other file is opened."""
    top = root.resolve()
    found: list[SourceFile] = []
    skipped = entries = total = 0
    truncated = False
    folders = [""]
    while folders and not truncated:
        folder = folders.pop()
        try:
            with os.scandir(top / folder) as listing:
                children = sorted(listing, key=lambda entry: entry.name)
        except OSError:
            skipped += 1
            continue
        below: list[str] = []
        for entry in children:
            if stopped():
                raise BuildStopped
            entries += 1
            if entries > MAX_ENTRIES:
                truncated = True
                break
            path = f"{folder}/{entry.name}" if folder else entry.name
            try:
                if entry.is_symlink() or entry.is_junction():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if entry.name.lower() not in SKIPPED_DIRS:
                        below.append(path)
                    continue
                if not entry.name.endswith(".py") or is_secret_path(path) or not _safe(path):
                    continue
                if only is not None and path not in only:
                    continue
                info = entry.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):  # a pipe would block the read
                    continue
                if info.st_size > MAX_FILE_BYTES:
                    skipped += 1
                    continue
                with Path(entry.path).open("rb") as handle:
                    data = handle.read(MAX_FILE_BYTES + 1)
            except OSError:
                skipped += 1
                continue
            if len(data) > MAX_FILE_BYTES:
                skipped += 1
                continue
            if len(found) >= MAX_FILES or total + len(data) > MAX_TOTAL_BYTES:
                truncated = True
                break
            total += len(data)
            found.append(SourceFile(path, data))
        folders.extend(reversed(below))
    found.sort(key=lambda source: source.path)
    return Scan(tuple(found), skipped, truncated)


def _safe(path: str) -> bool:
    """False for names with control characters or bytes that aren't text."""
    try:
        path.encode("utf-8")
        relative_parts(path)
    except (UnicodeEncodeError, SandboxError):
        return False
    return True
