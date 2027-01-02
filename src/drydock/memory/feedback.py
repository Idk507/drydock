"""Which words on a pull request Drydock learns from, for `memory sync` and `improve collect`."""

from collections.abc import Iterable

from drydock.agents.steward import MARKER
from drydock.integrations.github_api import TRUSTED_AUTHORS, Comment


def trusted(written: Iterable[Comment]) -> tuple[Comment, ...]:
    """Anyone can comment on a public PR: only people with a say in the repo are kept, and
    neither bots nor Drydock's own replies."""
    return tuple(
        c
        for c in written
        if c.author_association in TRUSTED_AUTHORS and not c.bot and not c.body.startswith(MARKER)
    )
