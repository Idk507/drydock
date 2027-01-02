"""Notes a person sends to a running run with `drydock steer`.

They live in a file of their own in the run's folder, with a lock of their own: sending one never
waits for the run lock, which the running command holds. Only that command writes the file. It is
on the host, outside every sandbox, so nothing read from an issue or the web can add a note. A note
is advice to the agent doing the work; the gates are code and judges that never hear it.
"""

import json
from pathlib import Path

from drydock.core.filelock import locked
from drydock.core.untrusted import fenced

MAX_NOTE_CHARS = 2000
# The agents that do the work, by name or name prefix. Judges and reviewers are never listed:
# a note must not be able to talk a check round.
_STEERED = ("triage", "explorer-", "localizer", "reproducer", "fixer-", "solver")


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


def add_note(runs_dir: Path, run_id: str, note: str) -> None:
    note = note.strip()
    if not note or len(note) > MAX_NOTE_CHARS:
        raise ValueError(f"a note needs 1 to {MAX_NOTE_CHARS} characters")
    folder = runs_dir / run_id
    with (
        locked(folder / "notes.lock", wait_s=5.0),
        (folder / "notes.jsonl").open("a", encoding="utf-8", newline="\n") as handle,
    ):
        handle.write(json.dumps(note) + "\n")


class Steering:
    def __init__(self, runs_dir: Path, run_id: str) -> None:
        self._path = runs_dir / run_id / "notes.jsonl"

    def notes(self) -> tuple[str, ...]:
        """Every note so far, oldest first. A line still being written is left for next time."""
        try:
            text = self._path.read_text(encoding="utf-8", errors="replace")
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
