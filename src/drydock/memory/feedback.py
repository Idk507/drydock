"""Which words on a pull request Drydock learns from, for `memory sync` and `improve collect`."""

import re
from collections.abc import Iterable

from drydock.agents.steward import MARKER
from drydock.integrations.github_api import TRUSTED_AUTHORS, Comment

# Starts everything `publish.post_review` writes. It goes out under the user's own token, so
# nothing else tells it from a person's words. Not the steward's mark: the steward may act on
# these findings.
REVIEW_MARKER = "<!-- drydock-review -->"
# Reviews posted before the mark: the summary's heading, an inline finding's first words.
_UNMARKED = re.compile(
    r"## Drydock review: \d+ important|\*\*(?:important|nit|pre_existing)\*\* "
    r"\((?:correctness|security|tests|maintainability)\): "
)


def _drydock_wrote(body: str) -> bool:
    return body.startswith((MARKER, REVIEW_MARKER)) or _UNMARKED.match(body) is not None


def trusted(written: Iterable[Comment]) -> tuple[Comment, ...]:
    """Anyone can comment on a public PR: only people with a say in the repo are kept, and
    neither bots nor Drydock's own replies and reviews."""
    return tuple(
        c
        for c in written
        if c.author_association in TRUSTED_AUTHORS and not c.bot and not _drydock_wrote(c.body)
    )
