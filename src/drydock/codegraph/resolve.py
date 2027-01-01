"""Turn the facts of every file into links between symbols.

A link is `exact` when the name resolves statically to one definition: a local definition, an
import that leads to a file of the repo, or a method of the class or its bases through `self`.
It is a `guess` when only the name matches. Calls into modules outside the repo give no link.
Run-time behaviour (dynamic dispatch, `getattr`, fixtures, patching) is invisible, so a missing
link proves nothing.
"""

import builtins
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from drydock.codegraph.models import Confidence, LinkKind
from drydock.codegraph.parse import Call, Definition, FileFacts, Import

# A name defined in more places than this says too little to guess from.
MAX_GUESSES = 3
_MAX_DEPTH = 8
_BUILTINS = frozenset(dir(builtins))
# `x.get()` is almost always a dict's, not the repo's.
_COMMON_METHODS = frozenset(name for kind in (dict, list, str, set, bytes) for name in dir(kind))

Node = tuple[str, str]  # (path, qualname); a file has an empty qualname
Edge = tuple[LinkKind, Node, Node]


def is_test_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    name = parts[-1]
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
        or any(part in ("test", "tests", "testing") for part in parts[:-1])
    )


@dataclass(frozen=True)
class _Target:
    node: Node
    confidence: Confidence


class _Resolver:
    def __init__(self, files: Mapping[str, FileFacts]) -> None:
        self.files = files
        self.defs: dict[str, dict[str, Definition]] = {
            path: {d.qualname: d for d in facts.defs} for path, facts in files.items()
        }
        self.modules: dict[str, list[str]] = {}
        for path in files:
            for name in self._module_names(path):
                self.modules.setdefault(name, []).append(path)
        self.methods: dict[str, list[Node]] = {}
        self.top_level: dict[str, list[Node]] = {}
        for path, defs in self.defs.items():
            for qualname in defs:
                parent, _, name = qualname.rpartition(".")
                if not parent:
                    self.top_level.setdefault(name, []).append((path, qualname))
                elif (owner := defs.get(parent)) and owner.kind == "class":
                    self.methods.setdefault(name, []).append((path, qualname))
        self.aliases: dict[str, dict[str, list[Import]]] = {}
        for path, facts in files.items():
            table: dict[str, dict[Import, None]] = {}  # a repeated import says nothing new
            for item in facts.imports:
                table.setdefault(item.alias, {})[item] = None
            self.aliases[path] = {alias: list(items) for alias, items in table.items()}
        self._bases: dict[Node, list[_Target]] = {}
        self._open_bases = 0

    def _module_names(self, path: str) -> set[str]:
        """The dotted names this file can be imported by: from the repo root, and from the
        folder above its outermost package (which covers a `src/` layout)."""
        parts = list(PurePosixPath(path).with_suffix("").parts)
        start = len(parts) - 1
        while start > 0 and "/".join((*parts[:start], "__init__.py")) in self.files:
            start -= 1
        if parts[-1] == "__init__":
            parts.pop()
        names = [parts]
        # `import json` means the standard library, not some `examples/json.py`.
        if start < len(parts) and parts[start] not in sys.stdlib_module_names:
            names.append(parts[start:])
        return {".".join(p) for p in names if p}

    def module(self, importer: str, name: str, level: int) -> list[_Target]:
        """The files an import names. Empty when it is not part of the repo."""
        if level:
            folder = list(PurePosixPath(importer).parts[:-1])
            if level - 1 > len(folder):
                return []
            base = folder[: len(folder) - (level - 1)] + (name.split(".") if name else [])
            for candidate in (f"{'/'.join(base)}.py", "/".join((*base, "__init__.py"))):
                if candidate in self.files:
                    return [_Target((candidate, ""), "exact")]
            return []
        found = self.modules.get(name, [])
        folder_init = PurePosixPath(importer).with_name("__init__.py").as_posix()
        if not found and folder_init not in self.files:  # a script importing its neighbour
            beside = PurePosixPath(importer).parent.joinpath(*name.split(".")).as_posix() + ".py"
            return [_Target((beside, ""), "guess")] if beside in self.files else []
        confidence: Confidence = "exact" if len(found) == 1 else "guess"
        return [_Target((path, ""), confidence) for path in found[:MAX_GUESSES]]

    def bound(
        self, path: str, item: Import, depth: int = 0, seen: set[Node] | None = None
    ) -> list[_Target]:
        """What the name an import binds stands for: files or definitions."""
        if item.name is None:
            return self.module(path, item.module, item.level)
        results: list[_Target] = []
        for source in self.module(path, item.module, item.level):
            for target in self.member(source.node[0], item.name, depth + 1, seen):
                confidence: Confidence = source.confidence
                results.append(
                    _Target(target.node, confidence if target.confidence == "exact" else "guess")
                )
        # As in Python: a name the package already has wins over its submodule of that name.
        return results or self.submodule(path, item)

    def submodule(self, path: str, item: Import) -> list[_Target]:
        """The files `from module import name` means if `name` is a module."""
        name = f"{item.module}.{item.name}" if item.module else str(item.name)
        return self.module(path, name, item.level)

    def member(
        self, path: str, name: str, depth: int = 0, seen: set[Node] | None = None
    ) -> list[_Target]:
        """The top-level `name` of a file, following re-exports."""
        seen = set() if seen is None else seen
        # Once each: files that star-import each other would otherwise be walked exponentially.
        if depth > _MAX_DEPTH or (path, name) in seen:
            return []
        seen.add((path, name))
        if name in self.defs[path]:
            return [_Target((path, name), "exact")]
        for item in self.aliases[path].get(name, []):
            if found := self.bound(path, item, depth + 1, seen):
                return found
        for item in self.aliases[path].get("*", []):
            for source in self.module(path, item.module, item.level):
                if found := self.member(source.node[0], name, depth + 1, seen):
                    return found
        return []

    def method(self, owner: Node, name: str, seen: set[Node]) -> list[_Target]:
        """`name` on a class or on a base of it."""
        if owner in seen or len(seen) > _MAX_DEPTH * 4:
            return []
        seen.add(owner)
        path, qualname = owner
        if f"{qualname}.{name}" in self.defs[path]:
            return [_Target((path, f"{qualname}.{name}"), "exact")]
        for base in self.bases(owner):
            if found := self.method(base.node, name, seen):
                return found
        return []

    def bases(self, owner: Node) -> list[_Target]:
        """The base classes of a class that are in the repo."""
        if owner in self._bases:
            return self._bases[owner]
        # `class A(A.x)` leads back here, and a long chain of dotted bases nests deeply.
        if self._open_bases >= _MAX_DEPTH:
            return []
        self._bases[owner] = []
        self._open_bases += 1
        path, qualname = owner
        found = [
            target
            for base in self.defs[path][qualname].bases
            for target in self.name(path, qualname.rpartition(".")[0], base.split("."))
            if target.node[1]
            and target.node != owner
            and self.defs[target.node[0]][target.node[1]].kind == "class"
        ]
        self._open_bases -= 1
        self._bases[owner] = found
        return found

    def descend(self, start: _Target, rest: list[str]) -> list[_Target]:
        """Follow `a.b.c` from a file or definition."""
        current = [start]
        for part in rest:
            following: list[_Target] = []
            for target in current:
                path, qualname = target.node
                if not qualname:
                    found = self.member(path, part)
                elif self.defs[path][qualname].kind == "class":
                    found = self.method(target.node, part, set())
                else:
                    found = []
                following += [
                    _Target(f.node, f.confidence if target.confidence == "exact" else "guess")
                    for f in found
                ]
            current = following[:MAX_GUESSES]
        return current

    def guess(self, name: str, table: Mapping[str, list[Node]]) -> list[_Target]:
        if name.startswith("__") or (table is self.methods and name in _COMMON_METHODS):
            return []
        found = table.get(name, [])
        return [_Target(node, "guess") for node in found] if len(found) <= MAX_GUESSES else []

    def name(self, path: str, scope: str, parts: list[str]) -> list[_Target]:
        """What a dotted name used inside `scope` of `path` refers to."""
        defs, head = self.defs[path], parts[0]
        inside = scope
        while True:  # enclosing scopes, innermost first; a class body is invisible to methods
            owner = defs.get(inside)
            if owner is None or owner.kind != "class" or inside == scope:
                candidate = f"{inside}.{head}" if inside else head
                if candidate in defs:
                    return self.descend(_Target((path, candidate), "exact"), parts[1:])
            if owner is not None and head in owner.local_names:
                return self.guess(parts[-1], self.methods) if len(parts) > 1 else []
            if not inside:
                break
            inside = inside.rpartition(".")[0]
        for size in range(len(parts), 0, -1):  # the longest imported prefix: `a.b` in `a.b.f`
            if items := self.aliases[path].get(".".join(parts[:size])):
                return [
                    found
                    for item in items[:MAX_GUESSES]
                    for start in self.bound(path, item)
                    for found in self.descend(start, parts[size:])
                ]
        for item in self.aliases[path].get("*", []):
            for source in self.module(path, item.module, item.level):
                if self.member(source.node[0], head):
                    return self.descend(source, parts)
        if len(parts) > 1:
            return self.guess(parts[-1], self.methods)
        return [] if head in _BUILTINS else self.guess(head, self.top_level)

    def call(self, path: str, call: Call) -> list[_Target]:
        parts = call.callee.split(".")
        if parts[0] in ("self", "cls", "super") and len(parts) == 2:
            owner = call.caller
            while owner and (
                owner not in self.defs[path] or self.defs[path][owner].kind != "class"
            ):
                owner = owner.rpartition(".")[0]
            if owner:
                if parts[0] == "super":
                    for base in self.bases((path, owner)):
                        if found := self.method(base.node, parts[1], {(path, owner)}):
                            return found
                elif found := self.method((path, owner), parts[1], set()):
                    return found
            return self.guess(parts[1], self.methods)
        if parts[0] in ("?", "super", "self", "cls"):
            return self.guess(parts[-1], self.methods)
        return self.name(path, call.caller, parts)

    def edges(self) -> Iterator[tuple[Edge, Confidence]]:
        for path, facts in self.files.items():
            for definition in facts.defs:
                parent = definition.qualname.rpartition(".")[0]
                node = (path, definition.qualname)
                yield (
                    ("contains", (path, parent if parent in self.defs[path] else ""), node),
                    ("exact"),
                )
                if definition.kind == "class":
                    for base in self.bases(node):
                        yield ("inherits", node, base.node), base.confidence
            for item in facts.imports:
                # A definition of that name means the package was imported, not a submodule.
                targets = (
                    []
                    if item.name in (None, "*") or any(t.node[1] for t in self.bound(path, item))
                    else self.submodule(path, item)
                )
                targets = targets or self.module(path, item.module, item.level)
                for target in targets:
                    if target.node[0] != path:
                        yield ("imports", (path, ""), target.node), target.confidence
                        if is_test_path(path) and not is_test_path(target.node[0]):
                            yield ("tests", (path, ""), target.node), target.confidence
            for call in facts.calls:
                caller = call.caller if call.caller in self.defs[path] else ""
                for target in self.call(path, call):
                    # A file is not callable: `module()` resolves to nothing.
                    if not target.node[1]:
                        continue
                    yield ("calls", (path, caller), target.node), target.confidence
                    if is_test_path(path) and not is_test_path(target.node[0]):
                        yield ("tests", (path, caller), target.node), target.confidence
        yield from self._named_tests()

    def _named_tests(self) -> Iterator[tuple[Edge, Confidence]]:
        """`test_cart.py` probably tests `cart.py`."""
        by_name: dict[str, list[str]] = {}
        for path in self.files:
            if not is_test_path(path):
                by_name.setdefault(PurePosixPath(path).name, []).append(path)
        for path in self.files:
            name = PurePosixPath(path).name
            if is_test_path(path) and name.startswith("test_"):
                found = by_name.get(name.removeprefix("test_"), [])
                if len(found) <= MAX_GUESSES:
                    for other in found:
                        yield ("tests", (path, ""), (other, "")), "guess"


def resolve(files: Mapping[str, FileFacts]) -> dict[Edge, Confidence]:
    """Every link once; `exact` wins over `guess`."""
    links: dict[Edge, Confidence] = {}
    for edge, confidence in _Resolver(files).edges():
        if confidence == "exact" or edge not in links:
            links[edge] = confidence
    return links
