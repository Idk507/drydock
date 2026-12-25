"""`deps.version`: which version of a library the target repository uses. Reads files only.

The repository is untrusted and the answer ends up beside web search queries, so only strings
shaped like a version are passed on, never other text from the files.
"""

import json
import re
import tomllib
from collections.abc import Callable, Iterator
from fnmatch import fnmatchcase
from pathlib import PurePosixPath

from pydantic import Field

from drydock.core.messages import FrozenModel
from drydock.core.tools import Tool, tool
from drydock.sandbox.base import Sandbox, SandboxError, incomplete_note

MAX_FOUND = 10
# Most exact first. A lock file says what is installed; pyproject.toml usually only a range.
_FILES = ("uv.lock", "package-lock.json", "requirements*.txt", "pyproject.toml")

_VERSION = r"[0-9][A-Za-z0-9.+!_*-]{0,40}"
_EXACT = re.compile(_VERSION)
_CLAUSE = rf"(?:===|==|~=|!=|>=|<=|>|<){_VERSION}"
_SPECIFIER = re.compile(rf"{_CLAUSE}(?:,{_CLAUSE})*")
_REQUIREMENT = re.compile(r"\s*([A-Za-z0-9._-]+)\s*(?:\[[^\]]*\])?\s*([^;#\\]*?)\s*(?:$|[;#\\]|--)")


class VersionArgs(FrozenModel):
    package: str = Field(
        max_length=100,
        pattern=r"^(@[A-Za-z0-9._-]+/)?[A-Za-z0-9._-]+$",
        description="The package name, e.g. pydantic or @types/node",
    )


def deps_tool(sandbox: Sandbox, seen: Callable[[str], None] = lambda _: None) -> Tool:
    """`seen` is told each "package version" the tool returns."""

    @tool(
        "deps.version",
        "The version of a library that the repository under study uses, from its lock or "
        "requirement files.",
    )
    async def version(args: VersionArgs) -> str:
        files = await sandbox.list_files()
        found: list[str] = []
        unreadable: list[str] = []
        for pattern in _FILES:
            for path in files:
                kind = PurePosixPath(path).name
                if not fnmatchcase(kind, pattern):
                    continue
                try:
                    versions = list(_versions(pattern, await sandbox.read_text(path), args.package))
                except (SandboxError, ValueError):  # too large, or not the format its name says
                    unreadable.append(path)
                    continue
                for v in dict.fromkeys(versions):
                    found.append(f"{path}: {v}")
                    seen(f"{args.package} {v}")
        lines = found[:MAX_FOUND] or [f"[no version of {args.package!r} found]"]
        if unreadable:
            lines.append(f"[could not read: {', '.join(unreadable[:MAX_FOUND])}]")
        return "\n".join(lines) + incomplete_note(sandbox)

    return version


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()  # PEP 503: these spell the same Python package


def _versions(kind: str, text: str, name: str) -> Iterator[str]:
    if kind == "uv.lock":
        for package in _list(tomllib.loads(text).get("package")):
            entry = _table(package)
            value = str(entry.get("version", ""))
            if _normal(str(entry.get("name", ""))) == _normal(name) and _EXACT.fullmatch(value):
                yield value
    elif kind == "package-lock.json":
        lock = _table(json.loads(text))
        entry = _table(
            _table(lock.get("packages")).get(f"node_modules/{name}")  # lockfile version 2 and 3
            or _table(lock.get("dependencies")).get(name)  # version 1
        )
        value = str(entry.get("version", ""))
        if _EXACT.fullmatch(value):
            yield value
    else:
        for line in _requirements(kind, text):
            match = _REQUIREMENT.match(line)
            if match and _normal(match[1]) == _normal(name):
                # Only spaces beside operators go, so trailing words can't join onto a version.
                specifier = re.sub(r"\s*([<>=!~,]+)\s*", r"\1", match[2])
                if _SPECIFIER.fullmatch(specifier):
                    yield specifier


def _requirements(kind: str, text: str) -> Iterator[str]:
    if kind != "pyproject.toml":
        yield from text.splitlines()
        return
    data = tomllib.loads(text)
    project = _table(data.get("project"))
    groups = [
        project.get("dependencies"),
        *_table(project.get("optional-dependencies")).values(),
        *_table(data.get("dependency-groups")).values(),
    ]
    for group in groups:
        yield from (item for item in _list(group) if isinstance(item, str))


def _table(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _list(value: object) -> list[object]:
    return value if isinstance(value, list) else []
