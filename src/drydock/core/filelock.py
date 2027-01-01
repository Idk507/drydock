"""A lock between processes, on a file of its own.

The operating system holds it and gives it up when the process ends, however it ends, so a
crashed process never leaves a stale lock behind. The file itself stays: removing it would let two
processes lock two different files of the same name.
"""

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep

if sys.platform == "win32":
    import msvcrt

    def _try_lock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class LockBusy(OSError):
    """Someone else held the lock for as long as we were willing to wait."""


@contextmanager
def locked(path: Path, *, wait_s: float = 0.0) -> Iterator[None]:
    """Hold the lock at `path`, trying for `wait_s` seconds. Not reentrant: a second hold in the
    same process is busy too."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        give_up = monotonic() + wait_s
        while True:
            try:
                _try_lock(fd)
                break
            except OSError as error:
                if monotonic() >= give_up:
                    raise LockBusy(f"{path} is locked by another process") from error
                sleep(0.02)
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)
