"""Issue -> likely duplicates (by words, in code) -> one model call -> filtered suggestions.

The model only suggests. Code drops anything it invented and decides what may be applied: at
most a few labels the repository already has, only at high confidence, and never one that
looks as if it starts automation (an issue's author can steer what a model says).
"""

import math
import re
from collections import Counter
from collections.abc import Sequence

from drydock.agents.labeller import LABELLER, LabelSuggestion, TriageSuggestion
from drydock.core.messages import FrozenModel
from drydock.core.subagent import Spawner
from drydock.core.tools import ToolRegistry
from drydock.core.untrusted import fenced, without_hidden_comments
from drydock.integrations.github_api import Issue

MAX_CANDIDATES = 5
MIN_SIMILARITY = 0.12
MAX_APPLIED = 3
MAX_LABELS_SHOWN = 200
# A label with one of these words can set off a workflow or a bot.
_ACTION_WORDS = frozenset(
    {"approve", "approved", "auto", "automerge", "ci", "deploy", "e2e", "lgtm", "merge", "ok",
     "publish", "release", "run", "safe", "ship", "test", "tests", "trigger"}
)  # fmt: skip


class TriageResult(FrozenModel):
    suggestion: TriageSuggestion | None = None  # already filtered; None if the model failed
    applicable: tuple[str, ...] = ()  # labels safe to add without a person
    reason: str = ""  # why there is no suggestion
    cost_usd: float = 0.0


def similar_issues(issue: Issue, others: Sequence[Issue]) -> list[tuple[Issue, float]]:
    """The issues most alike in wording, best first (TF-IDF cosine; titles count twice)."""
    others = [other for other in others if other.number != issue.number]
    documents = [_terms(i) for i in (issue, *others)]
    seen = Counter(term for document in documents for term in document)
    total = len(documents)

    def vector(document: Counter[str]) -> dict[str, float]:
        weights = {t: n * math.log((total + 1) / seen[t]) for t, n in document.items()}
        length = math.sqrt(sum(w * w for w in weights.values()))
        return {t: w / length for t, w in weights.items()} if length else {}

    mine = vector(documents[0])
    scored = [
        (other, sum(w * mine.get(t, 0.0) for t, w in vector(document).items()))
        for other, document in zip(others, documents[1:], strict=True)
    ]
    scored.sort(key=lambda pair: (-pair[1], -pair[0].number))
    return [pair for pair in scored[:MAX_CANDIDATES] if pair[1] >= MIN_SIMILARITY]


def _clean(spawner: Spawner, text: str) -> str:
    """Without keys someone pasted, or comments a reader can't see."""
    return without_hidden_comments(spawner.tracer.redact(text))


async def triage_issue(
    issue: Issue, others: Sequence[Issue], labels: Sequence[str], spawner: Spawner
) -> TriageResult:
    candidates = similar_issues(issue, others)
    listed = "\n\n".join(
        f"#{other.number} ({other.state}): {_clean(spawner, other.title)}\n"
        f"{_clean(spawner, other.body)[:600]}"
        for other, _ in candidates
    )
    # Apart, so an unclosed comment in the title can't swallow the body.
    text = f"{_clean(spawner, issue.title)}\n\n{_clean(spawner, issue.body)}"
    task = (
        f"The issue:\n{fenced('issue', text)}\n\n"
        f"Labels:\n{fenced('labels', chr(10).join(labels[:MAX_LABELS_SHOWN]))}\n\n"
        f"Possible duplicates:\n{fenced('candidates', listed or 'none')}"
    )
    result = await spawner.spawn(LABELLER, task, tools=ToolRegistry(), output_type=TriageSuggestion)
    output = result.output
    if output is None:
        return TriageResult(
            reason=f"{result.stop_reason}: {result.summary}", cost_usd=result.cost_usd
        )

    existing = {name.casefold(): name for name in labels}
    kept: dict[str, LabelSuggestion] = {}
    for label in output.labels:
        name = existing.get(label.name.casefold())
        if name is not None and name not in kept:
            kept[name] = label.model_copy(update={"name": name})
    known = {other.number for other, _ in candidates}
    duplicates = tuple(d for d in output.duplicates if d.number in known)
    applicable = [
        name
        for name, label in kept.items()
        if label.confidence == "high" and name not in issue.labels and not _starts_things(name)
    ]
    return TriageResult(
        suggestion=output.model_copy(
            update={"labels": tuple(kept.values()), "duplicates": duplicates}
        ),
        applicable=tuple(applicable[:MAX_APPLIED]),
        cost_usd=result.cost_usd,
    )


def _starts_things(label: str) -> bool:
    return not _ACTION_WORDS.isdisjoint(re.findall(r"[a-z0-9]+", label.casefold()))


def _terms(issue: Issue) -> Counter[str]:
    words = re.findall(r"[a-z0-9_]{3,}", f"{issue.title} {issue.title} {issue.body}".lower())
    return Counter(words)
