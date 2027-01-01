"""A lock file that the system gives up when its process ends."""

import subprocess
import sys
from pathlib import Path

import pytest

from drydock.core.filelock import LockBusy, locked

HOLD = """
import sys, time
from pathlib import Path
from drydock.core.filelock import locked

with locked(Path(sys.argv[1])):
    print("held", flush=True)
    time.sleep(60)
"""


def test_a_held_lock_is_busy_and_a_dead_holder_frees_it(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "x.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLD, str(path)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        with pytest.raises(LockBusy), locked(path, wait_s=0.1):
            pass
    finally:
        holder.kill()  # no chance to release it
        holder.communicate()

    with locked(path, wait_s=5), pytest.raises(LockBusy), locked(path):
        pass
    with locked(path):  # released, and the file left behind is harmless
        pass
