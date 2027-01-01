"""The run trace: one JSON object per line in `runs/<run_id>/trace.jsonl`.

Everything written is redacted first, because a trace holds tool output (file contents from the
target repo) and is the thing people attach to bug reports. Redaction covers the secrets Drydock
itself holds, passed in by value, and anything shaped like a common API key.
"""

import json
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

REDACTED = "[redacted]"
_KEY_SHAPES = re.compile(
    r"nvapi-[A-Za-z0-9_-]{10,}"
    r"|\bsk-[A-Za-z0-9_-]{20,}"
    r"|\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|tvly-[A-Za-z0-9]{10,}"
    r"|\bhf_[A-Za-z0-9]{20,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"  # AWS access key id
    r"|\bAIza[0-9A-Za-z_-]{30,}"  # Google API key
    r"|\bxox[abeoprs]-[0-9A-Za-z-]{10,}"  # Slack token
    r"|hooks\.slack\.com/services/T\w+/B\w+/\w{20,}"  # Slack webhook
    r"|\bgsk_[A-Za-z0-9]{20,}"  # Groq
    r"|\blsv2_(?:pt|sk)_[A-Za-z0-9_]{20,}"  # LangSmith
    r"|\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{20,}"  # Stripe
    r"|\bglpat-[A-Za-z0-9_-]{20,}"  # GitLab
    r"|\bnpm_[A-Za-z0-9]{36}"
    r"|\bpypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{20,}"
    r"|\bSG\.[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{40,}"  # SendGrid
    # A private key is its header plus the base64 lines under it (plain, escaped in a string, or
    # in a diff). Stopping at the first line of anything else matters: a header quoted in code
    # must not hide the code after it.
    r"|-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"
    r"(?:(?:\\[rn]|\r?\n)[ \t+\->\"']*"
    r"(?:[A-Za-z0-9+/]*={0,2}|(?:Proc-Type|DEK-Info|Version|Comment):[^\r\n\\]*)"
    r"(?=[\"',+ \t]*(?:\\[rn]|\r?\n|\Z))[\"',+ \t]*)*"
    r"(?:(?:\\[rn]|\r?\n)?[ \t+\->\"']*-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----)?"
)


def redact(text: str, secrets: Iterable[str] = (), *, keep_lines: bool = False) -> str:
    """`text` with known secret values and key-shaped strings replaced. With `keep_lines`, line
    numbers in the result still point at the same places."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, REDACTED)
    return _KEY_SHAPES.sub(
        lambda m: REDACTED + ("\n" * m[0].count("\n") if keep_lines else ""), text
    )


def key_like(text: str, secrets: Iterable[str] = ()) -> set[str]:
    """The secrets and key-shaped strings in `text`."""
    found = {secret for secret in secrets if secret and secret in text}
    return found | {match[0] for match in _KEY_SHAPES.finditer(text)}


def new_run_id() -> str:
    """Sortable by time, unique enough to never collide in one runs folder."""
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"


class Tracer:
    """Appends events to a JSONL file. With no path, events are dropped (tests, dry runs)."""

    def __init__(self, path: Path | None = None, *, secrets: Iterable[str] = ()) -> None:
        self.path = path
        # Longest first, so a secret that contains another is replaced whole.
        self._secrets = sorted((s for s in secrets if s), key=len, reverse=True)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def redact(self, text: str) -> str:
        """`text` without the run's configured secrets or anything shaped like a key."""
        return redact(text, self._secrets)

    @classmethod
    def for_run(cls, runs_dir: Path, run_id: str, *, secrets: Iterable[str] = ()) -> "Tracer":
        return cls(runs_dir / run_id / "trace.jsonl", secrets=secrets)

    def event(self, kind: str, **data: Any) -> None:
        if self.path is None:
            return
        record = {"ts": datetime.now(UTC).isoformat(), "kind": kind, **data}
        line = json.dumps(self.clean(record), ensure_ascii=False)
        # errors="replace": model text can hold lone surrogates, which strict UTF-8 refuses.
        with self.path.open("a", encoding="utf-8", errors="replace") as handle:
            handle.write(line + "\n")

    def clean(self, value: Any) -> Any:
        """JSON-ready copy of `value` with every string redacted."""
        if isinstance(value, BaseModel):
            return self.clean(value.model_dump(mode="json"))
        if isinstance(value, str):
            return redact(value, self._secrets)
        if isinstance(value, Mapping):
            return {self.clean(str(k)): self.clean(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [self.clean(item) for item in value]
        if value is None or isinstance(value, bool | int | float):
            return value
        return redact(str(value), self._secrets)


def read_trace(path: Path) -> list[dict[str, Any]]:
    """The events of a finished (or half-written) run. A torn last line is ignored."""
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events
