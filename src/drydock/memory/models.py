"""One thing remembered from a run."""

from datetime import UTC, datetime
from hashlib import sha256
from typing import Literal

from pydantic import Field

from drydock.core.messages import FrozenModel

# episode: a fix that passed. pitfall: what did not work. insight: a fact about the repository.
Kind = Literal["episode", "pitfall", "insight"]

MAX_WEIGHT = 4.0
MIN_WEIGHT = 0.25


class MemoryRecord(FrozenModel):
    id: str
    repo: str
    kind: Kind
    summary: str
    detail: str = ""
    paths: tuple[str, ...] = ()  # the code it is about; checked before it is recalled
    weight: float = Field(default=1.0, ge=MIN_WEIGHT, le=MAX_WEIGHT)
    run_id: str = ""
    pr_url: str = ""
    outcome: Literal["", "merged", "closed"] = ""  # of its PR, once read
    created: str = ""

    @classmethod
    def create(
        cls,
        *,
        repo: str,
        kind: Kind,
        summary: str,
        detail: str = "",
        paths: tuple[str, ...] = (),
        run_id: str = "",
    ) -> "MemoryRecord":
        # The same lesson learned twice is one record.
        key = "\0".join((repo, kind, summary, detail))
        return cls(
            id=sha256(key.encode("utf-8", "replace")).hexdigest()[:12],
            repo=repo,
            kind=kind,
            summary=summary,
            detail=detail,
            paths=paths,
            run_id=run_id,
            created=datetime.now(UTC).isoformat(timespec="seconds"),
        )
