"""The host filesystem as a "sandbox". NOT isolation.

No command gives it to an agent: the Docker provider uses it to choose which files to copy into
a container, and tests use it in place of one. It only reads, confines every path to the repo
root and refuses secret files (by name, and by
content: `holds_credential`), but it is ordinary host code: nothing contains a bug in it.
"""

import asyncio
import logging
from collections.abc import Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath

from drydock.core.trace import redact
from drydock.sandbox.base import (
    CHECKED_BYTES,
    SKIPPED_DIRS,
    SandboxError,
    holds_credential,
    is_secret_path,
)

MAX_FILE_BYTES = 1_000_000
MAX_FILES = 20_000

_log = logging.getLogger(__name__)


def warn_withheld(path: str) -> None:
    _log.warning("left out, it seems to hold a credential: %s", redact(path))


class LocalUnsafeSandbox:
    """Read-only access to `root` on this machine."""

    def __init__(
        self,
        root: Path,
        *,
        max_file_bytes: int = MAX_FILE_BYTES,
        max_files: int = MAX_FILES,
        exclude: Sequence[Path] = (),
    ) -> None:
        if not root.is_dir():
            raise SandboxError(f"not a directory: {root}")
        self._root = root.resolve()
        # Folders that are never read, e.g. Drydock's own run traces inside the repo.
        self._exclude = tuple(path.resolve() for path in exclude)
        self._max_file_bytes = max_file_bytes
        self._max_files = max_files
        self.truncated = False  # the last listing hit a cap, so files are missing from it
        self.withheld: set[str] = set()  # listed files left out for their contents

    async def read_text(self, path: str) -> str:
        return await asyncio.to_thread(self._read, path)

    async def list_files(self) -> Sequence[str]:
        return await asyncio.to_thread(self._list)

    def _resolve(self, path: str) -> Path:
        """The real file behind a repo-relative path, or a `SandboxError`."""
        windows = PureWindowsPath(path)
        parts = PurePosixPath(path.replace("\\", "/")).parts
        control = any(ord(c) < 32 or ord(c) == 127 for c in path)
        if not path or windows.drive or windows.root or ":" in path or control:
            # ":" also covers NTFS streams such as ".env::$DATA".
            raise SandboxError(f"path must be relative to the repo root: {path!r}")
        if any(part != ".." and part != part.rstrip(". ") for part in parts):
            # Windows drops trailing dots and spaces, so ".env." would open ".env".
            raise SandboxError(f"path parts can't end with a dot or a space: {path!r}")
        # resolve() follows links and expands Windows short names, so the checks below see the
        # file that would really be opened.
        target = self._root.joinpath(*parts).resolve()
        if not target.is_relative_to(self._root):
            raise SandboxError(f"path leaves the repo: {path!r}")
        relative = target.relative_to(self._root)
        if any(target.is_relative_to(folder) for folder in self._exclude):
            raise SandboxError(f"path is in an excluded directory: {path!r}")
        if any(part.lower() in SKIPPED_DIRS for part in relative.parts[:-1]) or (
            relative.name.lower() == ".git"
        ):
            raise SandboxError(f"path is in an excluded directory: {path!r}")
        if is_secret_path(relative.as_posix()) or is_secret_path("/".join(parts)):
            raise SandboxError(f"refused: {path!r} may hold secrets")
        return target

    def _read(self, path: str) -> str:
        target = self._resolve(path)
        try:
            if not target.is_file():
                raise SandboxError(f"no such file: {path!r}")
            with target.open("rb") as handle:
                data = handle.read(self._max_file_bytes + 1)
        except OSError as error:
            raise SandboxError(f"can't read {path!r}: {type(error).__name__}") from None
        if len(data) > self._max_file_bytes:
            raise SandboxError(f"{path!r} is larger than {self._max_file_bytes} bytes")
        if holds_credential(target.name, data):
            raise SandboxError(f"refused: {path!r} may hold secrets")
        if b"\0" in data:
            raise SandboxError(f"{path!r} looks binary")
        return data.decode("utf-8-sig", errors="replace")

    def _list(self) -> list[str]:
        found: list[str] = []
        visited = 0
        self.truncated = False
        self.withheld = set()
        for folder, directories, files in self._root.walk():
            # Never enter linked folders: walk() skips symlinks but follows Windows junctions,
            # which can lead out of the repo or back into it.
            directories[:] = sorted(
                d
                for d in directories
                if d.lower() not in SKIPPED_DIRS
                and not (folder / d).is_junction()
                and not (folder / d).is_symlink()
                and (folder / d) not in self._exclude
            )
            visited += len(files) + len(directories)
            if visited > self._max_files * 5:
                self.truncated = True
                break  # an enormous tree: stop rather than walk it all
            for name in sorted(files):
                if not (folder / name).is_file():
                    continue  # walk() lists a link to a folder among the files
                path = (folder / name).relative_to(self._root).as_posix()
                try:
                    target = self._resolve(path)  # drops secrets and links that leave the repo
                except (SandboxError, OSError):
                    continue
                try:
                    with target.open("rb") as handle:
                        start = handle.read(CHECKED_BYTES)
                except OSError:
                    start = b""  # still listed, so that copying it fails aloud
                if holds_credential(target.name, start):
                    warn_withheld(path)
                    self.withheld.add(path)
                    continue
                found.append(path)
                if len(found) >= self._max_files:
                    self.truncated = True
                    return sorted(found)
        return sorted(found)
