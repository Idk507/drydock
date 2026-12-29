"""What the graph holds."""

from typing import Literal

from drydock.core.messages import FrozenModel

SymbolKind = Literal["file", "class", "function", "test"]
LinkKind = Literal["contains", "imports", "calls", "inherits", "tests"]
# `exact`: the name resolves statically to one definition. `guess`: matched by name only.
Confidence = Literal["exact", "guess"]


class Symbol(FrozenModel):
    kind: SymbolKind
    path: str  # relative to the repo root, with `/`
    qualname: str = ""  # empty for a file
    line: int = 1

    @property
    def label(self) -> str:
        return f"{self.path}::{self.qualname}" if self.qualname else self.path


class Link(FrozenModel):
    kind: LinkKind
    src: Symbol
    dst: Symbol
    confidence: Confidence


class BuildStats(FrozenModel):
    files: int
    parsed: int  # new or changed since the last build
    removed: int
    unparsed: int  # kept as files, without contents
    skipped: int  # too large or unreadable
    truncated: bool  # the repository was too large to read all of it
