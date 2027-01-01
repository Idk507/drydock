"""The shared state of one run, saved after every change so a crashed run can resume.

Stages follow docs/ARCHITECTURE.md §3. Entries are typed: you put a `FrozenModel` under a key
and read it back with the same type, so a stale or wrong entry fails loudly.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import sleep
from typing import Literal

from pydantic import Field, JsonValue

from drydock.core.filelock import LockBusy, locked
from drydock.core.messages import FrozenModel

Stage = Literal[
    "INTAKE",
    "TRIAGED",
    "EXPLORED",
    "LOCALIZED",
    "REPRODUCED",
    "FIXING",
    "VERIFIED",
    "REVIEWED",
    "PR_OPENED",
    "NEEDS_INFO",
    "NO_VALID_FIX",
]

_NEXT: dict[Stage, tuple[Stage, ...]] = {
    "INTAKE": ("TRIAGED", "NEEDS_INFO"),
    "TRIAGED": ("EXPLORED", "REPRODUCED", "NEEDS_INFO"),  # REPRODUCED: solo mode
    "EXPLORED": ("LOCALIZED", "NEEDS_INFO"),
    "LOCALIZED": ("REPRODUCED", "NEEDS_INFO"),
    "REPRODUCED": ("FIXING",),
    "FIXING": ("VERIFIED", "NO_VALID_FIX"),
    "VERIFIED": ("REVIEWED",),
    "REVIEWED": ("PR_OPENED", "NO_VALID_FIX"),
    "PR_OPENED": (),
    "NEEDS_INFO": (),
    "NO_VALID_FIX": (),
}


SWAP_TRIES = 10  # about a second in all


@contextmanager
def run_lock(runs_dir: Path, run_id: str) -> Iterator[None]:
    """Held by the one process working on a run. Taken before the run's state is opened."""
    try:
        with locked(runs_dir / run_id / "run.lock"):
            yield
    except LockBusy:
        why = f"another drydock process is already working on run {run_id}"
        raise LockBusy(why) from None


class RunState(FrozenModel):
    run_id: str
    stage: Stage = "INTAKE"
    entries: dict[str, JsonValue] = Field(default_factory=dict)


class Blackboard:
    def __init__(self, state: RunState, path: Path | None = None) -> None:
        self._state = state
        self._path = path

    @classmethod
    def open(cls, runs_dir: Path, run_id: str) -> "Blackboard":
        """Resume the run if it was saved before, else start a new one."""
        path = runs_dir / run_id / "state.json"
        if path.is_file():
            state = RunState.model_validate_json(path.read_text(encoding="utf-8"))
        else:
            state = RunState(run_id=run_id)
        board = cls(state, path)
        board._save()
        return board

    @property
    def run_id(self) -> str:
        return self._state.run_id

    @property
    def stage(self) -> Stage:
        return self._state.stage

    @property
    def finished(self) -> bool:
        return not _NEXT[self.stage]

    def advance(self, to: Stage) -> None:
        if to not in _NEXT[self.stage]:
            allowed = ", ".join(_NEXT[self.stage]) or "nothing (the run is over)"
            raise ValueError(f"can't go from {self.stage} to {to}; allowed: {allowed}")
        self._state = self._state.model_copy(update={"stage": to})
        self._save()

    def put(self, key: str, value: FrozenModel) -> None:
        entries = {**self._state.entries, key: value.model_dump(mode="json")}
        self._state = self._state.model_copy(update={"entries": entries})
        self._save()

    def get[T: FrozenModel](self, key: str, kind: type[T]) -> T | None:
        raw = self._state.entries.get(key)
        return None if raw is None else kind.model_validate(raw)

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Write beside, then swap: a crash leaves the old state, never half a file.
        partial = self._path.with_suffix(".json.tmp")
        partial.write_text(self._state.model_dump_json(indent=2), encoding="utf-8")
        swap_in(partial, self._path)


def swap_in(partial: Path, path: Path) -> None:
    # Windows refuses to replace a file another program is reading (antivirus, an indexer,
    # someone watching the run), which is over in a moment.
    for attempt in range(SWAP_TRIES - 1):
        try:
            partial.replace(path)
            return
        except PermissionError:
            sleep(0.02 * (attempt + 1))
    partial.replace(path)
