"""The graph in SQLite.

Each file's facts are stored under a hash of its content, so a build parses only the files that
changed. Links depend on several files, so they are resolved again whenever anything changed.
"""

import hashlib
import sqlite3
from collections.abc import Callable, Collection
from contextlib import closing
from pathlib import Path
from typing import Any, Self

from pydantic import ValidationError

from drydock.codegraph.models import BuildStats, Confidence, Link, Symbol
from drydock.codegraph.parse import FileFacts, parse_source
from drydock.codegraph.resolve import is_test_path, resolve
from drydock.codegraph.scan import BuildStopped, scan_repo

# Change it when parsing or resolving changes, so old stores are rebuilt.
VERSION = "3"
# How many calls away a test may be from what it reaches.
MAX_TEST_DEPTH = 4

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, hash TEXT, facts TEXT);
CREATE TABLE IF NOT EXISTS symbols
    (id INTEGER PRIMARY KEY, kind TEXT, path TEXT, qualname TEXT, name TEXT, line INTEGER);
CREATE TABLE IF NOT EXISTS links (kind TEXT, src INTEGER, dst INTEGER, confidence TEXT);
CREATE INDEX IF NOT EXISTS symbol_names ON symbols (name);
CREATE INDEX IF NOT EXISTS symbol_paths ON symbols (path);
CREATE INDEX IF NOT EXISTS link_sources ON links (src);
CREATE INDEX IF NOT EXISTS link_targets ON links (dst);
"""

_LINKS = """
SELECT l.kind, l.confidence,
       a.kind, a.path, a.qualname, a.line, b.kind, b.path, b.qualname, b.line
FROM links l JOIN symbols a ON a.id = l.src JOIN symbols b ON b.id = l.dst
"""


class CodeGraph:
    def __init__(self, database: Path | str) -> None:
        if database != ":memory:":
            Path(database).parent.mkdir(parents=True, exist_ok=True)
        # A build may run in a worker thread; it ends before anything queries.
        self._db = sqlite3.connect(database, check_same_thread=False)
        try:
            self._db.executescript(_SCHEMA)
        except sqlite3.Error:
            self._db.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._db.close()

    def build(
        self,
        root: Path,
        only: Collection[str] | None = None,
        stopped: Callable[[], bool] = lambda: False,
    ) -> BuildStats:
        """`only` limits which files are opened. `stopped` is asked between files; once it says
        yes, `BuildStopped` is raised and the store is left as it was."""
        scan = scan_repo(root, only, stopped)
        with self._db, closing(self._db.cursor()) as db:
            row = db.execute("SELECT value FROM meta WHERE key = 'version'").fetchone()
            if row is None or row[0] != VERSION:
                db.execute("DELETE FROM files")
            old: dict[str, tuple[str, str | None]] = {
                path: (digest, facts)
                for path, digest, facts in db.execute("SELECT path, hash, facts FROM files")
            }
            facts: dict[str, FileFacts] = {}
            parsed = unparsed = 0
            for source in scan.files:
                if stopped():
                    raise BuildStopped
                digest = hashlib.sha256(source.data).hexdigest()
                known = old.get(source.path)
                if known is not None and known[0] == digest:
                    stored = known[1]
                    found = None if stored is None else _load(stored)
                else:
                    parsed += 1
                    found = parse_source(source.data, is_test_file=is_test_path(source.path))
                    db.execute(
                        "INSERT OR REPLACE INTO files VALUES (?, ?, ?)",
                        (source.path, digest, None if found is None else found.model_dump_json()),
                    )
                if found is None:
                    unparsed += 1
                facts[source.path] = found or FileFacts()
            removed = sorted(set(old) - set(facts))
            db.executemany("DELETE FROM files WHERE path = ?", [(path,) for path in removed])
            if parsed or removed or row is None or row[0] != VERSION:
                self._link(db, facts)
                db.execute("INSERT OR REPLACE INTO meta VALUES ('version', ?)", (VERSION,))
        return BuildStats(
            files=len(facts),
            parsed=parsed,
            removed=len(removed),
            unparsed=unparsed,
            skipped=scan.skipped,
            truncated=scan.truncated,
        )

    def _link(self, db: sqlite3.Cursor, facts: dict[str, FileFacts]) -> None:
        db.execute("DELETE FROM symbols")
        db.execute("DELETE FROM links")
        rows: list[tuple[int, str, str, str, str, int]] = []
        ids: dict[tuple[str, str], int] = {}
        for path, found in facts.items():
            ids[path, ""] = len(rows)
            rows.append((len(rows), "file", path, "", path.rpartition("/")[2], 1))
            for d in found.defs:
                ids[path, d.qualname] = len(rows)
                name = d.qualname.rpartition(".")[2]
                rows.append((len(rows), d.kind, path, d.qualname, name, d.line))
        db.executemany("INSERT INTO symbols VALUES (?, ?, ?, ?, ?, ?)", rows)
        db.executemany(
            "INSERT INTO links VALUES (?, ?, ?, ?)",
            [
                (kind, ids[src], ids[dst], confidence)
                for (kind, src, dst), confidence in resolve(facts).items()
            ],
        )

    def find(self, name: str) -> list[Symbol]:
        """Symbols called `name`: a name, a qualified name (`Cart.checkout`), one with its
        module (`shop.cart.Cart`), or a file's path."""
        last = name.replace("\\", "/").rpartition("/")[2]
        last = last if name.endswith(".py") else last.rpartition(".")[2]
        rows = self._db.execute(
            "SELECT kind, path, qualname, line FROM symbols WHERE name = ? ORDER BY path, line",
            (last,),
        )
        symbols = (Symbol(kind=k, path=p, qualname=q, line=n) for k, p, q, n in rows)
        return [s for s in symbols if _named(s, name.replace("\\", "/"))]

    def links(self, where: str = "", values: tuple[Any, ...] = ()) -> list[Link]:
        query = f"{_LINKS} {where} ORDER BY a.path, a.line, b.path, b.line, l.kind"
        return [_link(row) for row in self._db.execute(query, values)]

    def callers(self, symbol: str) -> list[Link]:
        return [
            link
            for target in self.find(symbol)
            for link in self._around(target, "b")
            if link.kind == "calls"
        ]

    def related(self, path: str) -> list[Link]:
        """Links between this file and other files: what it uses and what uses it."""
        path = path.replace("\\", "/").removeprefix("./")
        return self.links(
            "WHERE (a.path = ? OR b.path = ?) AND a.path != b.path AND l.kind != 'contains'",
            (path, path),
        )

    def tests_for(self, symbol: str) -> list[Link]:
        """Tests that call the symbol, directly or through other code, and test files that
        import a file asked for. A path with any `guess` step is a `guess`."""
        found: dict[tuple[Symbol, Symbol], Confidence] = {}
        for target in self.find(symbol):
            origins = [target]
            if target.kind == "class":  # a test of a method is a test of its class
                origins += [x.dst for x in self._around(target, "a") if x.kind == "contains"]
            for node, confidence in self._reaching(origins).items():
                is_test = node.kind == "test" or (node.kind == "file" and is_test_path(node.path))
                if is_test and node not in origins and found.get((node, target)) != "exact":
                    found[node, target] = confidence
        links = [
            Link(kind="tests", src=src, dst=dst, confidence=confidence)
            for (src, dst), confidence in found.items()
        ]
        return sorted(links, key=lambda x: (x.confidence, x.src.label, x.dst.label))

    def _reaching(self, origins: list[Symbol]) -> dict[Symbol, Confidence]:
        """Everything that leads to one of `origins`, and how surely."""
        best: dict[Symbol, Confidence] = dict.fromkeys(origins, "exact")
        frontier = origins
        for _ in range(MAX_TEST_DEPTH):
            following: list[Symbol] = []
            for node in frontier:
                for link in self._around(node, "b"):
                    direct = link.kind == "tests" and not node.qualname
                    if link.kind != "calls" and not direct:
                        continue
                    step: Confidence = (
                        "exact" if best[node] == link.confidence == "exact" else "guess"
                    )
                    if link.src not in best or (step == "exact" and best[link.src] != step):
                        best[link.src] = step
                        following.append(link.src)
            frontier = following
        return best

    def _around(self, symbol: Symbol, end: str) -> list[Link]:
        """Links from (`a`) or to (`b`) a symbol."""
        return self.links(
            f"WHERE {end}.path = ? AND {end}.qualname = ?", (symbol.path, symbol.qualname)
        )


def _load(text: str) -> FileFacts | None:
    try:
        return FileFacts.model_validate_json(text)
    except ValidationError:
        return None


def _link(row: tuple[Any, ...]) -> Link:
    kind, confidence, *rest = row
    src, dst = (Symbol(kind=k, path=p, qualname=q, line=n) for k, p, q, n in (rest[:4], rest[4:]))
    return Link(kind=kind, src=src, dst=dst, confidence=confidence)


def _named(symbol: Symbol, name: str) -> bool:
    if not symbol.qualname:
        return symbol.path == name or symbol.path.endswith(f"/{name}")
    if "." not in name:
        return True
    if symbol.qualname == name or symbol.qualname.endswith(f".{name}"):
        return True
    module = symbol.path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
    full = f"{module}.{symbol.qualname}"
    return full == name or full.endswith(f".{name}")
