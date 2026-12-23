"""Skills: short how-to guides an agent loads only when it needs one.

A skill is one Markdown file with a header:

    ---
    name: minimal-diff
    description: One line that says when to load it.
    ---
    The body.

An agent sees each offered skill's name and description in its system prompt and fetches a body
with the `skills.load` tool, so unused guides cost almost no context. Every load is traced as
`skill_loaded`.

Skills are instructions the model follows, so they come only from Drydock's own `skills` folder.
The target repository is untrusted and is never searched for them.
"""

import re
from collections.abc import Sequence
from functools import cache
from pathlib import Path

from drydock.core.messages import FrozenModel
from drydock.core.tools import DEFAULT_MAX_OUTPUT_CHARS, Tool, tool
from drydock.core.trace import Tracer

SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"
LOAD_TOOL = "skills.load"

_FILE = re.compile(
    r"---\nname: (?P<name>[a-z0-9]+(?:-[a-z0-9]+)*)\n"
    r"description: (?P<description>[^\n]+)\n---\n(?P<body>.+)",
    re.DOTALL,
)


class Skill(FrozenModel):
    name: str
    description: str
    body: str


class LoadSkillArgs(FrozenModel):
    skill: str


def parse_skill(path: Path) -> Skill:
    found = _FILE.fullmatch(path.read_text(encoding="utf-8"))
    if found is None:
        raise ValueError(f"{path.name}: expected a '---' header with name and description")
    skill = Skill(
        name=found["name"],
        description=found["description"].strip(),
        body=found["body"].strip(),
    )
    if skill.name != path.stem:
        raise ValueError(f"{path.name}: the name in the header is {skill.name!r}")
    if len(skill.body) > DEFAULT_MAX_OUTPUT_CHARS:
        raise ValueError(f"{path.name}: the body would be cut off when loaded")
    return skill


@cache
def builtin_skills() -> tuple[Skill, ...]:
    """The skills shipped with Drydock."""
    return tuple(parse_skill(path) for path in sorted(SKILLS_DIR.glob("*.md")))


def select(names: Sequence[str], skills: Sequence[Skill]) -> tuple[Skill, ...]:
    """The named skills, in that order. A name that doesn't exist is a bug, so it raises."""
    known = {skill.name: skill for skill in skills}
    missing = [name for name in names if name not in known]
    if missing:
        raise ValueError(f"unknown skill(s): {', '.join(missing)}")
    return tuple(known[name] for name in names)


def catalog(skills: Sequence[Skill]) -> str:
    """What goes into the system prompt: names and descriptions, no bodies."""
    listed = "\n".join(f"- {skill.name}: {skill.description}" for skill in skills)
    how = "If one fits the task, load it before you start"
    return f"Guides you can load with {LOAD_TOOL}. {how}:\n{listed}"


def skill_tool(skills: Sequence[Skill], tracer: Tracer, agent: str) -> Tool:
    """`skills.load` for one agent, limited to the skills it was offered."""
    offered = {skill.name: skill for skill in skills}

    @tool(LOAD_TOOL, "Load the full text of one of the guides listed in your instructions.")
    async def load_skill(args: LoadSkillArgs) -> str:
        skill = offered.get(args.skill)
        if skill is None:
            raise ValueError(f"no such guide; choose one of: {', '.join(offered)}")
        tracer.event("skill_loaded", agent=agent, skill=skill.name)
        return skill.body

    return load_skill
