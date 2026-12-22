"""Approvals: would this pull request need a human? Observe mode only: it reports, and nothing
here can approve or merge.

The policy is `.drydock/approvals.yml`, read from the PR's base commit, so a PR can't write its
own rules. Code decides first. A model is asked only when the rules would let a change through,
and can only say that a human is needed after all.

    version: 1
    mode: observe            # the only mode
    allowed_paths:           # every changed file must match one; `*` also crosses `/`
      - "docs/*"
      - "*.md"
    denied_paths:            # optional; wins over allowed_paths
      - "docs/security/*"
    max_files: 5
    max_changed_lines: 100   # additions plus deletions
    trusted_authors_only: true
    model_review: false

Only that shape of YAML is accepted: one `key: value` per line, lists as `- item` lines. Quote
anything with a `*`. Whatever else is in the file makes the policy invalid.
"""

import re
from typing import Literal

from pydantic import Field, ValidationError

from drydock.agents import UNTRUSTED
from drydock.core.agent import AgentSpec
from drydock.core.messages import FrozenModel
from drydock.core.trace import key_like
from drydock.integrations.github_api import TRUSTED_AUTHORS, PullFacts, PullFile
from drydock.sandbox.base import SandboxError, is_secret_path, path_matches, relative_parts

POLICY_PATH = ".drydock/approvals.yml"
MAX_POLICY_CHARS = 16_000

# Always for a human, whatever the policy says: these steer CI, builds, dependencies, agents or
# the policy itself. Matched without regard to case.
ALWAYS_HUMAN = (
    "*.github/*",
    "*codeowners",
    "*.drydock/*",
    "*.claude/*",
    "*.githooks/*",
    "*claude.md",
    "*agents.md",
    "*review.md",
    "*skill.md",
    "*.mcp.json",
    "*.gitattributes",
    "*.gitmodules",
    "*.gitlab-ci.yml",
    "*.circleci/*",
    "*.travis.yml",
    "*.buildkite/*",
    "*azure-pipelines*",
    "*jenkinsfile*",
    "*action.yml",
    "*action.yaml",
    "*.pre-commit-config.yaml",
    "*dockerfile*",
    "*compose*.yml",
    "*compose*.yaml",
    "*makefile",
    "*.sh",
    "*.ps1",
    "*.bat",
    "*.cmd",
    "*setup.py",
    "*setup.cfg",
    "*conftest.py",
    "*sitecustomize.py",
    "*.pth",
    "*tox.ini",
    "*pytest.ini",
    "*noxfile.py",
    "*pyproject.toml",
    "*uv.lock",
    "*poetry.lock",
    "*pipfile*",
    "*requirements*.txt",
    "*package.json",
    "*package-lock.json",
    "*yarn.lock",
    "*pnpm-lock.yaml",
    "*cargo.toml",
    "*cargo.lock",
    "*go.mod",
    "*go.sum",
    "*gemfile*",
    "*.env*",
)

# The file modes a diff names. Anything but an ordinary file (a link, a submodule, an
# executable) is for a human. Lines inside a hunk start with +, - or a space, so can't match.
_MODE = re.compile(
    r"^(?:new file mode |deleted file mode |old mode |new mode |index [0-9a-f]+\.\.[0-9a-f]+ )"
    r"(\d{6})\r?$",
    re.MULTILINE,
)
_KEY = re.compile(r"([a-z_]+):(?:[ \t]+(.*))?")
_QUOTED = re.compile(r"""(?:"([^"\\]*)"|'([^']*)')(?:[ \t]+#.*)?""")


class PolicyError(Exception):
    pass


class Policy(FrozenModel):
    version: Literal[1]
    mode: Literal["observe"]
    allowed_paths: tuple[str, ...] = Field(min_length=1, max_length=100)
    denied_paths: tuple[str, ...] = Field(default=(), max_length=100)
    max_files: int = Field(ge=1, le=100)
    max_changed_lines: int = Field(ge=1, le=2000)
    trusted_authors_only: bool = True
    model_review: bool = False


class Assessment(FrozenModel):
    needs_human: bool
    reasons: tuple[str, ...] = Field(default=(), description="Why, one short sentence each")


APPROVALS = AgentSpec(
    name="approvals",
    model_tier="strong",
    max_turns=3,
    max_usd=0.10,
    system_prompt=f"""A pull request has passed a repository's size and path rules. Decide whether
a person should still review it: it changes behaviour in a risky way, weakens a check or a test,
does something its title doesn't say, hides something, or you can't tell. When in doubt it needs a
human. You can't approve anything: saying no human is needed only leaves the rules' result as it
was.

Deliverable: an Assessment, submitted with submit_result.

{UNTRUSTED}""",
)


def parse_policy(text: str) -> Policy:
    """The policy, or `PolicyError`. Strict on purpose: a rule that is misread could let a
    change through."""
    if len(text) > MAX_POLICY_CHARS:
        raise PolicyError(f"the file is over {MAX_POLICY_CHARS} characters")
    data: dict[str, object] = {}
    items: list[str] | None = None  # the list being filled
    lines = text.removeprefix("\ufeff").replace("\r\n", "\n").split("\n")
    for number, line in enumerate(lines, 1):
        bare = line.strip()
        if not bare or bare.startswith("#"):
            continue
        if not all(c.isprintable() for c in line):
            raise PolicyError(f"line {number}: tabs and control characters are not accepted")
        if bare.startswith("- ") and items is not None:
            items.append(_text(bare[2:].strip(), number))
            continue
        match = _KEY.fullmatch(line.rstrip())
        if match is None or match[1] in data:
            raise PolicyError(f"line {number}: expected a new `key: value` or a `- item`")
        value = (match[2] or "").strip()
        if not value or value.startswith("#"):
            items = []
            data[match[1]] = items
        else:
            items = None
            data[match[1]] = _scalar(value, number)
    try:
        return Policy.model_validate(
            {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}, strict=True
        )
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise PolicyError(f"{where}: {first['msg']}") from None


def _scalar(value: str, number: int) -> object:
    plain = value.split(" #")[0].rstrip()
    if plain in ("true", "false"):
        return plain == "true"
    if re.fullmatch(r"0|[1-9]\d{0,8}", plain):
        return int(plain)
    return _text(value, number)


def _text(value: str, number: int) -> str:
    if quoted := _QUOTED.fullmatch(value):
        return quoted[1] if quoted[1] is not None else quoted[2]
    plain = value.split(" #")[0].rstrip()
    # These mean something else in YAML (an alias, a tag, a mapping...), so must be quoted.
    special = "\"'[]{}&*!|>%@`#,?:-"
    if not plain or plain[0] in special or ": " in plain or plain.endswith(":"):
        raise PolicyError(f"line {number}: quote this value")
    return plain


def rule_reasons(
    pull: PullFacts, policy: Policy | None, files: tuple[PullFile, ...], diff: str
) -> tuple[str, ...]:
    """Why the deterministic rules want a human; empty if they don't. With no policy, the
    checks that need none still run, so the report says all that is known."""
    reasons: list[str] = []
    if pull.draft:
        reasons.append("the pull request is a draft")
    if not files:
        reasons.append("no changed files were listed")
    if len(files) != pull.changed_files:
        reasons.append(
            f"the file list is incomplete: {len(files)} of {pull.changed_files} files listed"
        )
    if sum(line.startswith("diff --git ") for line in diff.split("\n")) != len(files):
        reasons.append("the diff doesn't match the file list, so it may be cut short")
    if any(mode != "100644" for mode in _MODE.findall(diff)):
        reasons.append("a link, submodule, executable or mode change is part of this")
    if policy is not None:
        if policy.trusted_authors_only and pull.author_association not in TRUSTED_AUTHORS:
            reasons.append(f"the author is not trusted ({pull.author_association})")
        if len(files) > policy.max_files:
            reasons.append(f"{len(files)} files changed, over the limit of {policy.max_files}")
        total = sum(f.additions + f.deletions for f in files)
        if total > policy.max_changed_lines:
            reasons.append(f"{total} lines changed, over the limit of {policy.max_changed_lines}")
    for changed in files:
        reasons += _file_reasons(changed, policy)
    return tuple(dict.fromkeys(reasons))


def _file_reasons(changed: PullFile, policy: Policy | None) -> list[str]:
    reasons: list[str] = []
    name = changed.filename
    if changed.status not in ("added", "modified", "removed", "renamed", "copied"):
        reasons.append(f"{name}: unexpected status {changed.status!r}")
    if changed.status in ("renamed", "copied") and changed.previous_filename is None:
        reasons.append(f"{name}: the old name is missing")
    for path in (name, changed.previous_filename):
        if path is None:
            continue
        try:
            relative_parts(path)
        except SandboxError:
            reasons.append(f"{path!r}: not an ordinary repository path")
        lower = path.lower()
        if is_secret_path(path):
            reasons.append(f"{path}: a file that normally holds credentials")
        if any(path_matches(lower, pattern) for pattern in ALWAYS_HUMAN):
            reasons.append(f"{path}: steers CI, builds, dependencies, agents or approvals")
        if policy is None:
            continue
        if any(path_matches(lower, pattern.lower()) for pattern in policy.denied_paths):
            reasons.append(f"{path}: denied by the policy")
        elif not any(path_matches(path, pattern) for pattern in policy.allowed_paths):
            reasons.append(f"{path}: not in allowed_paths")

    if changed.patch is None:
        # Only a pure rename has nothing to show. Binary and oversized files land here too.
        if changed.status != "renamed" or changed.additions or changed.deletions:
            reasons.append(f"{name}: the change can't be read (binary or too large)")
        return reasons
    lines = changed.patch.split("\n")
    added = [line[1:] for line in lines if line.startswith("+")]
    removed = sum(line.startswith("-") for line in lines)
    if len(added) != changed.additions or removed != changed.deletions:
        reasons.append(f"{name}: the patch is cut short")
    if key_like("\n".join(added)):
        reasons.append(f"{name}: an added line looks like a credential")
    if any(line[1:].startswith("Subproject commit ") for line in lines if line[:1] in "+-"):
        reasons.append(f"{name}: a submodule change")
    return reasons
