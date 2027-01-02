"""Signals: what people and the gates said about Drydock's work on one repository.

Three sources: comments by trusted people on its pull requests, pull requests closed without a
merge, and patches the gates rejected, from the traces of that repository's runs. Each signal
keeps the run it is about and the skills that run loaded or was given. All of it is untrusted
text: it is redacted here, and nothing reads it as instructions.
"""

import json
from collections.abc import Iterable, Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from drydock.core.messages import FrozenModel
from drydock.core.trace import read_trace, redact
from drydock.core.untrusted import visible, without_hidden_comments
from drydock.integrations.github_api import Comment
from drydock.memory.feedback import trusted
from drydock.pipelines.fixers import NOT_ACCEPTED

SIGNALS = "signals.jsonl"
MAX_TEXT = 2000
_NOT_A_PATCH = "no file was changed"

Kind = Literal["comment", "closed_pr", "rejected_patch"]
_ORDER: Mapping[str, int] = {"comment": 0, "closed_pr": 1, "rejected_patch": 2}


class Signal(FrozenModel):
    id: str
    kind: Kind
    text: str
    pr_url: str = ""
    author_association: str = ""
    run_id: str = ""
    agent: str = ""
    skills_loaded: tuple[str, ...] = ()
    skills_injected: tuple[str, ...] = ()


class RunRecord(FrozenModel):
    """What one run of this repository left in its trace."""

    run_id: str
    pr_urls: tuple[str, ...] = ()
    rejected: tuple[tuple[str, str], ...] = ()  # (agent, why)


def _events(path: Path) -> list[dict[str, Any]]:
    try:
        return read_trace(path)
    except (OSError, UnicodeDecodeError):
        return []


def run_skills(trace: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The skills a run loaded itself, and those put into its agents' prompts."""
    events = _events(trace)

    def named(kind: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys(str(e.get("skill")) for e in events if e.get("kind") == kind))

    return named("skill_loaded"), named("skill_injected")


def repo_runs(runs_dir: Path, key: str, known: Iterable[str] = ()) -> tuple[RunRecord, ...]:
    """The runs on the repository `key` names: those whose trace says so, and `known` ones."""
    known = set(known)
    found: list[RunRecord] = []
    for trace in sorted(runs_dir.glob("*/trace.jsonl")):
        events = _events(trace)
        said = any(e.get("kind") == "run_repo" and e.get("repo") == key for e in events)
        if not said and trace.parent.name not in known:
            continue
        urls = [str(e["url"]) for e in events if e.get("kind") == "stage" and e.get("url")]
        rejected = [pair for e in events if (pair := _rejection(e))]
        found.append(
            RunRecord(run_id=trace.parent.name, pr_urls=tuple(urls), rejected=tuple(rejected))
        )
    return tuple(found)


def _rejection(event: Mapping[str, Any]) -> tuple[str, str] | None:
    agent = str(event.get("agent", ""))
    if event.get("kind") == "fixer_retry":
        why = str(event.get("reason", ""))
        if why == _NOT_A_PATCH:
            return None
    elif event.get("kind") == "tool_result" and event.get("tool") == "submit.patch":
        why = str(event.get("content", ""))
        if not why.startswith("rejected"):
            return None
    else:
        return None
    # A private rejection says how gaming is caught: no later agent may read it.
    return None if NOT_ACCEPTED in why or not why else (agent, why)


def _clean(text: str, secrets: Iterable[str]) -> str:
    return redact(visible(without_hidden_comments(text)).strip(), secrets)[:MAX_TEXT]


def _signal(kind: Kind, text: str, about: str, **fields: Any) -> Signal:
    digest = sha256("\0".join((kind, about, text)).encode("utf-8", "replace")).hexdigest()
    return Signal(id=digest[:12], kind=kind, text=text, **fields)


def pr_signals(
    url: str,
    state: str,
    written: Iterable[Comment],
    *,
    run_id: str = "",
    secrets: Iterable[str] = (),
) -> list[Signal]:
    secrets = tuple(secrets)
    found = [
        _signal(
            "comment",
            text,
            url,
            pr_url=url,
            run_id=run_id,
            author_association=c.author_association,
        )
        for c in trusted(written)
        if (text := _clean(c.body, secrets))
    ]
    if state == "closed":
        why = "the pull request was closed without being merged"
        found.append(_signal("closed_pr", why, url, pr_url=url, run_id=run_id))
    return found


def patch_signals(run: RunRecord, *, secrets: Iterable[str] = ()) -> list[Signal]:
    secrets = tuple(secrets)
    return [
        _signal("rejected_patch", text, run.run_id, run_id=run.run_id, agent=agent)
        for agent, why in run.rejected
        if (text := _clean(why, secrets))
    ]


def read_signals(folder: Path) -> list[Signal]:
    path = folder / SIGNALS
    if not path.is_file():
        return []
    return [
        Signal.model_validate(json.loads(line))
        # Only "\n" ends a line: U+2028 and the like are written unescaped inside a string.
        for line in path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]


def save_signals(folder: Path, runs_dir: Path, found: Iterable[Signal]) -> tuple[int, int]:
    """Add the new ones, each with the skills of its run. Returns (all, new)."""
    kept = {s.id: s for s in read_signals(folder)}
    before = len(kept)
    for signal in found:
        if signal.id in kept:
            continue
        if signal.run_id:
            loaded, injected = run_skills(runs_dir / signal.run_id / "trace.jsonl")
            signal = signal.model_copy(
                update={"skills_loaded": loaded, "skills_injected": injected}
            )
        kept[signal.id] = signal
    ordered = sorted(kept.values(), key=lambda s: _ORDER[s.kind])
    folder.mkdir(parents=True, exist_ok=True)
    text = "".join(s.model_dump_json() + "\n" for s in ordered)
    (folder / SIGNALS).write_text(text, encoding="utf-8", errors="replace", newline="\n")
    return len(kept), len(kept) - before
