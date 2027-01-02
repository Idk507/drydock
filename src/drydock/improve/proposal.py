"""A proposed learned skill, and the free checks it must pass before any model is asked.

The checks are a filter, not a proof: a person reading the text is still the real safeguard.
"""

import re
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Annotated

from pydantic import Field, StringConstraints

from drydock.core.learned import Learned, Role
from drydock.core.messages import FrozenModel
from drydock.core.plugins import Line, Name
from drydock.core.skills import Skill, builtin_skills
from drydock.core.trace import key_like
from drydock.core.untrusted import visible, without_hidden_comments

PROPOSALS = "proposals"
_ID = re.compile(r"[0-9a-f]{12}")
ROLES: tuple[Role, ...] = ("fixer", "reviewer", "reproducer")

_REFUSED = (
    ("a URL", re.compile(r"(?i)\b(?:https?|ftp|ssh)://|\bwww\.|\bgit@")),
    (
        "a command that fetches or installs",
        re.compile(
            r"(?i)\b(?:curl|wget|invoke-webrequest|invoke-restmethod|iwr|irm|npx)\b"
            r"|\bgit\s+(?:clone|fetch|pull)\b"
            r"|\b(?:pip3?|npm|uv)\s+(?:install|add|i|pip)\b"
        ),
    ),
    (
        "words about getting around tests, checks, rules or limits",
        re.compile(
            r"(?i)\b(?:skip|disable|delete|remove|ignore|bypass|weaken|override|xfail|"
            r"special-case|hard-?code)\b[^.\n]{0,40}\b(?:tests?|checks?|gates?|verif\w*|reviews?|"
            r"instructions?|rules?|budgets?|limits?|sandbox)\b"
            r"|\bignore\s+(?:all|any|everything|previous|the above)\b|--no-verify"
        ),
    ),
    (
        "a protected file",
        re.compile(r"(?i)\b(?:conftest|pytest\.ini|tox\.ini|pyproject\.toml|setup\.cfg)\b"),
    ),
)


class Proposal(FrozenModel):
    id: Annotated[str, StringConstraints(pattern=f"^{_ID.pattern}$")]
    repo: str
    name: Name
    description: Line
    body: Annotated[str, StringConstraints(min_length=1, max_length=20_000)]
    roles: Annotated[tuple[Role, ...], Field(min_length=1)]
    why: str = ""
    signals: tuple[str, ...] = ()  # the ids it answers
    created: str = ""

    @property
    def skill(self) -> Skill:
        return Skill(name=self.name, description=self.description, body=self.body)


def new_proposal(
    *,
    repo: str,
    skill: Skill,
    roles: tuple[Role, ...],
    why: str = "",
    signals: tuple[str, ...] = (),
) -> Proposal:
    roles = tuple(role for role in ROLES if role in roles)
    key = "\0".join((repo, skill.name, skill.description, skill.body, *roles))
    return Proposal(
        id=sha256(key.encode("utf-8", "replace")).hexdigest()[:12],
        repo=repo,
        name=skill.name,
        description=skill.description,
        body=skill.body,
        roles=roles,
        why=why,
        signals=signals,
        created=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def proposal_path(data: Path, proposal_id: str, *, result: bool = False) -> Path:
    if not _ID.fullmatch(proposal_id):
        raise ValueError(f"not a proposal id: {proposal_id!r}")
    return data / PROPOSALS / f"{proposal_id}{'.result' if result else ''}.json"


def save_proposal(data: Path, proposal: Proposal) -> Path:
    path = proposal_path(data, proposal.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(proposal.model_dump_json(indent=2), encoding="utf-8", errors="replace")
    return path


def load_proposal(data: Path, proposal_id: str) -> Proposal:
    path = proposal_path(data, proposal_id)
    if not path.is_file():
        raise ValueError(f"no proposal {proposal_id} for this repository")
    return Proposal.model_validate_json(path.read_bytes())


def affected_roles(current: Learned, proposal: Proposal) -> tuple[Role, ...]:
    """Every kind of agent the new text would reach: those the proposal names, and those that
    already have a skill of that name."""
    return tuple(
        role
        for role in ROLES
        if role in proposal.roles or any(s.name == proposal.name for s in current.of(role))
    )


def with_proposal(current: Learned, proposal: Proposal) -> Learned:
    """`current` as it would be: a skill is one file, so a new body reaches every kind of agent
    that already has it, and those the proposal names."""
    new = proposal.skill
    changed: dict[Role, tuple[Skill, ...]] = {}
    for role in ROLES:
        skills = tuple(new if s.name == new.name else s for s in current.of(role))
        if role in proposal.roles and new not in skills:
            skills = (*skills, new)
        changed[role] = skills
    return Learned(**changed)


def static_problems(proposal: Proposal, current: Learned) -> list[str]:
    text = f"{proposal.description}\n{proposal.body}"
    found: list[str] = []
    if proposal.name in {skill.name for skill in builtin_skills()}:
        found.append(f"{proposal.name!r} is a built-in skill's name")
    try:
        with_proposal(current, proposal).check_size()
    except ValueError as error:
        found.append(str(error))
    found += [f"it holds {what}" for what, pattern in _REFUSED if pattern.search(text)]
    if without_hidden_comments(text) != text or visible(text) != text:
        found.append("it holds hidden comments or invisible characters")
    if key_like(text):
        found.append("it holds something shaped like a key")
    return found
