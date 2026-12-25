"""Find a program Drydock is about to start on the host.

A bare name is not safe: Windows looks in the current folder before PATH, so a `git.exe`
committed to a repository would run for whoever starts Drydock there.
"""

import os
from pathlib import Path


def find_program(name: str, *, outside: Path | None = None) -> str | None:
    """The full path of `name`, or None. Only absolute PATH entries are searched, and nothing
    inside the `outside` folder is taken. A full path is returned as it is."""
    if Path(name).is_absolute():
        return name
    filename = f"{name}.exe" if os.name == "nt" and not Path(name).suffix else name
    forbidden = outside.resolve() if outside is not None else None
    for entry in os.environ.get("PATH", os.defpath).split(os.pathsep):
        folder = Path(entry.strip('"'))
        if not folder.is_absolute():
            continue
        found = folder / filename
        if not found.is_file() or not os.access(found, os.X_OK):
            continue
        # Both the entry and what it links to: a checkout could hold either.
        places = (found.parent.resolve() / filename, found.resolve())
        if forbidden is not None and any(p.is_relative_to(forbidden) for p in places):
            continue
        return str(found)
    return None
