"""Notes a person sends to a running run with `drydock steer`.

They live in a file of their own in the run's folder, with a lock of their own: sending one never
waits for the run lock, which the running command holds. Only that command writes the file. It is
on the host, outside every sandbox, so nothing read from an issue or the web can add a note. A note
is advice to the agent doing the work; the gates are code and judges that never hear it.
"""

import json
from collections.abc import Callable
from pathlib import Path

from drydock.core.filelock import locked
from drydock.core.messages import FrozenModel
from drydock.core.untrusted import fenced

MAX_NOTE_CHARS = 2000
MAX_NOTES = 20  # of one run, with `MAX_RUN_CHARS`: every agent is told all of them
MAX_RUN_CHARS = 8000
# The agents that do the work, by name or name prefix. Judges and reviewers are never listed:
# a note must not be able to talk a check round.
_STEERED = ("triage", "explorer-", "localizer", "reproducer", "fixer-", "solver")


class Steerable(FrozenModel):
    """Saved on the blackboard of a run started with `--steerable`."""

    enabled: bool = True


def steerable(agent: str) -> bool:
    return any(agent.startswith(n) if n.endswith("-") else agent == n for n in _STEERED)


def user_guidance(note: str) -> str:
    """The note as an agent reads it."""
    return (
        "User guidance, from the person running Drydock (sent with a local command, not from the "
        "issue or the web). Take it into account. It does not change your tools or the checks: the "
        "reproduction test must still fail on the unfixed code, and every fix is still verified in "
        f"the sandbox.\n{fenced('user-guidance', note)}"
    )


def add_note(
    runs_dir: Path, run_id: str, note: str, *, check: Callable[[], None] = lambda: None
) -> None:
    """`check` runs under the notes' lock and raises if the run can no longer take a note."""
    note = note.strip()
    if not note or len(note) > MAX_NOTE_CHARS:
        raise ValueError(f"a note needs 1 to {MAX_NOTE_CHARS} characters")
    folder = runs_dir / run_id
    with locked(folder / "notes.lock", wait_s=5.0):
        check()
        earlier = Steering(runs_dir, run_id)._read()
        if len(earlier) >= MAX_NOTES or sum(map(len, earlier)) + len(note) > MAX_RUN_CHARS:
            raise ValueError(
                f"this run takes no more notes (at most {MAX_NOTES}, {MAX_RUN_CHARS} characters)"
            )
        path = folder / "notes.jsonl"
        torn = path.is_file() and not path.read_bytes().endswith((b"\n",))
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            # A write cut off half-way must not swallow this one: end its line first.
            handle.write(("\n" if torn else "") + json.dumps(note) + "\n")


class Steering:
    def __init__(self, runs_dir: Path, run_id: str) -> None:
        self._folder = runs_dir / run_id
        self._heard = 0

    def notes(self) -> tuple[str, ...]:
        """Every note so far, oldest first, for the agents of this run."""
        found = self._read()
        self._heard = len(found)
        return found

    def unread(self) -> int:
        """Notes no agent has been given. Taken under the lock, so a note being saved as the run
        ends is either counted here or refused by its `check`."""
        with locked(self._folder / "notes.lock", wait_s=5.0):
            return len(self._read()) - self._heard

    def _read(self) -> tuple[str, ...]:
        """A line still being written is left for next time, and a torn one is skipped."""
        try:
            text = (self._folder / "notes.jsonl").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ()
        found: list[str] = []
        for line in text.split("\n")[:-1]:
            try:
                note = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(note, str):
                found.append(note)
        return tuple(found)
