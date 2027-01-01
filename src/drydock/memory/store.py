"""The records, in one SQLite file with a full-text index. No model is needed to search it."""

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from drydock.memory.models import MAX_WEIGHT, MIN_WEIGHT, Kind, MemoryRecord

_WORD = re.compile(r"[A-Za-z0-9_]{3,}")
MAX_WORDS = 60
CANDIDATES = 50


class MemoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            with connection:  # commits, or rolls back
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, repo TEXT, data TEXT)"
                )
                connection.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(id UNINDEXED, text)"
                )
                yield connection
        finally:
            connection.close()  # Windows keeps an open file locked

    def add(self, record: MemoryRecord) -> MemoryRecord:
        """Save it, replacing an older copy but keeping what was learned about that one."""
        old = self.get(record.id)
        if old is not None:
            record = record.model_copy(
                update={
                    "weight": old.weight,
                    "pr_url": record.pr_url or old.pr_url,
                    "outcome": record.outcome or old.outcome,
                    "earlier_prs": tuple(dict.fromkeys((*old.earlier_prs, *record.earlier_prs))),
                }
            )
        with self._open() as db:
            db.execute(
                "REPLACE INTO records VALUES (?, ?, ?)",
                (record.id, record.repo, record.model_dump_json()),
            )
            db.execute("DELETE FROM words WHERE id = ?", (record.id,))
            text = " ".join((record.summary, record.detail, *record.paths))
            db.execute("INSERT INTO words VALUES (?, ?)", (record.id, text))
        return record

    def get(self, record_id: str) -> MemoryRecord | None:
        found = self._select("SELECT data FROM records WHERE id = ?", (record_id,))
        return found[0] if found else None

    def all(self, repo: str | None = None) -> list[MemoryRecord]:
        if repo is None:
            return self._select("SELECT data FROM records ORDER BY rowid", ())
        return self._select("SELECT data FROM records WHERE repo = ? ORDER BY rowid", (repo,))

    def search(
        self, repo: str, text: str, *, kind: Kind | None = None, limit: int = 5
    ) -> list[MemoryRecord]:
        """Best matches first: by shared words (BM25), scaled by the record's weight."""
        words = list(dict.fromkeys(w.lower() for w in _WORD.findall(text)))[:MAX_WORDS]
        if not words:
            return []
        # Each word quoted, so nothing in it is read as query syntax.
        query = " OR ".join(f'"{word}"' for word in words)
        with self._open() as db:
            rows = db.execute(
                "SELECT records.data, bm25(words) FROM words "
                "JOIN records ON records.id = words.id "
                "WHERE words MATCH ? AND records.repo = ? ORDER BY bm25(words) LIMIT ?",
                (query, repo, CANDIDATES),
            ).fetchall()
        scored = [(MemoryRecord.model_validate_json(data), -score) for data, score in rows]
        scored.sort(key=lambda pair: pair[1] * pair[0].weight, reverse=True)
        return [record for record, _ in scored if kind is None or record.kind == kind][:limit]

    def forget(self, record_id: str) -> bool:
        with self._open() as db:
            db.execute("DELETE FROM words WHERE id = ?", (record_id,))
            return db.execute("DELETE FROM records WHERE id = ?", (record_id,)).rowcount > 0

    def update(
        self,
        record: MemoryRecord,
        *,
        weight_factor: float = 1.0,
        pr_url: str = "",
        outcome: Literal["", "merged", "closed"] = "",
        read_pr: str = "",  # an earlier PR whose outcome this applies
    ) -> None:
        earlier, known = record.earlier_prs, record.outcome
        if pr_url and pr_url != record.pr_url:  # a new PR: its outcome is not known yet
            earlier, known = record.unread_prs, ""
        weight = min(MAX_WEIGHT, max(MIN_WEIGHT, record.weight * weight_factor))
        changed = record.model_copy(
            update={
                "weight": weight,
                "pr_url": pr_url or record.pr_url,
                "outcome": outcome or known,
                "earlier_prs": tuple(url for url in earlier if url not in (pr_url, read_pr)),
            }
        )
        with self._open() as db:
            db.execute(
                "UPDATE records SET data = ? WHERE id = ?", (changed.model_dump_json(), record.id)
            )

    def dump(self, repo: str | None = None) -> str:
        return json.dumps([r.model_dump(mode="json") for r in self.all(repo)], indent=2)

    def load(self, text: str) -> int:
        """Add records from `dump`. A malformed one raises before anything is saved."""
        items = json.loads(text)
        if not isinstance(items, list):
            raise ValueError("expected a list of records")
        records = [MemoryRecord.model_validate(item) for item in items]
        for record in records:
            self.add(record)
            self.update(record, pr_url=record.pr_url)
        return len(records)

    def _select(self, sql: str, args: tuple[str, ...]) -> list[MemoryRecord]:
        with self._open() as db:
            rows = db.execute(sql, args).fetchall()
        return [MemoryRecord.model_validate_json(row[0]) for row in rows]
