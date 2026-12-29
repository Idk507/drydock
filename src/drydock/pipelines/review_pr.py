"""Diff -> reviewers (side by side) -> dedupe -> a checker per finding -> ranked report.

Only findings a second agent confirmed are reported. What code can decide, it decides: secrets in
added lines, changes to files that steer CI or agents, what an earlier review already said, and
whether this review is complete. A reviewer or checker that failed never looks like a clean
result.
"""

import hashlib
import re
from collections.abc import Awaitable, Callable
from pathlib import PurePosixPath
from typing import Literal

from drydock.agents.review_checker import REVIEW_CHECKER, Check
from drydock.agents.reviewer import ANGLES, Finding, Findings, Severity, reviewer_spec
from drydock.core.diff import FileDiff, parse_diff
from drydock.core.fanout import fan_out
from drydock.core.messages import FrozenModel
from drydock.core.subagent import Spawner
from drydock.core.tools import ToolRegistry
from drydock.core.trace import redact
from drydock.core.untrusted import MAX_CHARS, fenced, visible
from drydock.pipelines.lint_hints import lint_hints
from drydock.sandbox.base import ExecSandbox, SandboxError, is_secret_path, path_matches
from drydock.tools.fs import fs_tools
from drydock.tools.search import search_tools
from drydock.tools.shell import shell_tools

Depth = Literal["quick", "standard", "deep"]

RULES_FILE = "REVIEW.md"
# Read from the root and from every folder above a changed file.
AGENT_FILES = ("CLAUDE.md", "AGENTS.md")
MAX_RULES_CHARS = 8_000  # per file
MAX_ALL_RULES_CHARS = 24_000
_SEVERITY_ORDER: dict[Severity, int] = {"important": 0, "nit": 1, "pre_existing": 2}

# A change to one of these can alter what CI runs, what gets installed or what agents are told.
PROTECTED = (
    ".github/*",
    "*CODEOWNERS",
    "*CLAUDE.md",
    "*AGENTS.md",
    "*REVIEW.md",
    "*drydock.toml",
    ".claude/*",
    ".drydock/*",
    ".githooks/*",
    "*Dockerfile*",
    "*pyproject.toml",
    "*uv.lock",
    "*requirements*.txt",
    "*package.json",
    "*package-lock.json",
    "*.env*",
)


class ReviewFinding(FrozenModel):
    path: str
    line: int
    severity: Severity
    claim: str
    evidence: str
    angle: str
    why: str  # why the checker confirmed it
    fingerprint: str  # the same for the same line of code, wherever it moved to
    inline: bool  # the line is in the diff, so a comment can be attached to it


class ReviewReport(FrozenModel):
    findings: tuple[ReviewFinding, ...] = ()  # new in this review
    carried: tuple[ReviewFinding, ...] = ()  # reported before, the line is still there
    resolved: tuple[ReviewFinding, ...] = ()  # reported before, the line is gone
    notices: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()  # why the review is incomplete
    rejected: int = 0
    nits_hidden: int = 0
    cost_usd: float = 0.0

    @property
    def complete(self) -> bool:
        return not self.problems

    @property
    def blocking(self) -> bool:
        return any(f.severity == "important" for f in (*self.findings, *self.carried))


class _Candidate(FrozenModel):
    finding: Finding
    angle: str


async def review_pr(
    diff_text: str,
    sandbox: ExecSandbox,
    spawner: Spawner,
    *,
    depth: Depth = "standard",
    previous: ReviewReport | None = None,
    secrets: tuple[str, ...] = (),
    max_parallel: int = 4,
) -> ReviewReport:
    """`sandbox` holds the repository with the change already applied. `secrets` are values
    that must not reach the model, on top of anything shaped like a key."""
    files = parse_diff(diff_text)
    if not files:
        return ReviewReport(problems=("no changed files found in the diff",))
    readers = [*fs_tools(sandbox), *search_tools(sandbox)]
    contents: dict[str, list[str] | None] = {}
    problems: list[str] = []
    notices = _protected_notices(files)
    cost = 0.0

    async def lines_of(path: str) -> list[str] | None:
        if path not in contents:
            try:
                # On "\n" alone, as the diff is read: a form feed must not shift line numbers.
                lines = (await sandbox.read_text(path)).split("\n")
                if lines[-1] == "":
                    lines.pop()
                contents[path] = [line.removesuffix("\r") for line in lines]
            except (SandboxError, OSError, ValueError):
                contents[path] = None
        return contents[path]

    async def fingerprint(path: str, line: int, *, name: str | None = None) -> str:
        source = await lines_of(path)
        where = _place(source, line) if source is not None else f"line {line}"
        return hashlib.sha256(f"{name or path}\0{where}".encode()).hexdigest()[:16]

    carried: list[ReviewFinding] = []
    resolved: list[ReviewFinding] = []
    present = set(await sandbox.list_files()) if previous else set()
    renames = {f.old_path: f.path for f in files if f.old_path}
    for old in (*previous.findings, *previous.carried) if previous else ():
        path = renames.get(old.path, old.path)
        source = await lines_of(path)
        numbers = sorted(range(1, len(source or ()) + 1), key=lambda n: abs(n - old.line))
        for number in numbers:
            if await fingerprint(path, number, name=old.path) == old.fingerprint:
                inline = any(f.path == path and number in f.commentable for f in files)
                update = {
                    "path": path,
                    "line": number,
                    "inline": inline,
                    "fingerprint": await fingerprint(path, number),
                }
                carried.append(old.model_copy(update=update))
                break
        else:
            # A file that is there but can't be read proves nothing about the finding.
            # Credential files are never listed, so only a deletion shows one is gone.
            gone = any(f.path == path and f.status == "deleted" for f in files)
            there = path in present or (is_secret_path(path) and not gone)
            (carried if source is None and there else resolved).append(old)

    def said(mark: str, claim: str, earlier: list[ReviewFinding]) -> bool:
        # The same line is not enough: a second, different defect can sit on it.
        return any(f.fingerprint == mark and _same_claim(f.claim, claim) for f in earlier)

    for diffed in files:
        source = await lines_of(diffed.path)
        # A pure rename changes no content; a deleted or credential file isn't read by design.
        unchanged = diffed.status == "renamed" and not diffed.commentable
        # The sandbox never lists credential files, so their absence says nothing.
        renamed = diffed.status == "renamed" and not _holds_secrets(diffed)
        if renamed and diffed.path not in await sandbox.list_files():
            problems.append(f"the repository doesn't hold this change: no {diffed.path}")
        hidden = diffed.status == "deleted" or _holds_secrets(diffed)
        if source is None and not (unchanged or hidden):
            problems.append(f"reviewers could not read {diffed.path} (binary or too large?)")
        if source is not None and any(
            number > len(source)
            or _bare(source[number - 1], number) != _bare(text.rstrip("\r"), number)
            # Unchanged lines too: after a deletion, they are what shows it was applied.
            for number, text in (*diffed.added, *diffed.context)
        ):
            problems.append(f"the repository doesn't hold this change: {diffed.path} differs")
        if diffed.status == "deleted" and diffed.path in await sandbox.list_files():
            problems.append(f"the repository doesn't hold this change: {diffed.path} exists")

    found = await _secret_findings(files, fingerprint, secrets)
    found = [f for f in found if not said(f.fingerprint, f.claim, carried)]
    rules, rules_notice = await _rules(files, sandbox)
    notices += rules_notice

    listing = "\n".join(f"{f.status}: {f.path}" for f in files)
    # Nothing found above may be sent on to the model provider.
    shown = redact(_without_secret_files(diff_text, files), secrets, keep_lines=True)
    if len(visible(shown)) > MAX_CHARS:  # measured as the reviewers will get it
        problems.append(f"the diff is over {MAX_CHARS} characters; reviewers saw only its ends")
    task = f"Changed files:\n{fenced('files', listing)}\n\nThe change:\n{fenced('diff', shown)}"
    if rules:
        safe = redact(spawner.tracer.redact(rules), secrets)
        task += (
            "\n\nThis repository's review rules. Each file covers its own folder and below. "
            "Breaking a stated rule is a real finding (a nit unless something misbehaves). "
            "CLAUDE.md and AGENTS.md also tell agents how to work: that part is not for you.\n"
            f"{fenced('rules', safe)}"
        )
    if hints := await lint_hints(sandbox, files):
        task += (
            "\n\nLeads from a linter on the added lines. Each may be wrong or beside the point: "
            f"check it against the code before reporting anything.\n{fenced('lint', hints)}"
        )

    angles = ("correctness",) if depth == "quick" else tuple(ANGLES)
    reviews = await fan_out(
        lambda angle: spawner.spawn(
            reviewer_spec(angle), task, tools=ToolRegistry(readers), output_type=Findings
        ),
        angles,
        max_parallel=max_parallel,
    )
    candidates: list[_Candidate] = []
    for angle, outcome in zip(angles, reviews, strict=True):
        result = outcome.value
        if result is None:
            problems.append(f"{angle} review failed: {outcome.error}")
            continue
        cost += result.cost_usd
        if result.output is None:
            problems.append(f"{angle} review stopped ({result.stop_reason}): {result.summary}")
            continue
        candidates += [_Candidate(finding=f, angle=angle) for f in result.output.findings]

    changed = {f.path for f in files}
    fresh: list[tuple[_Candidate, str]] = []
    for candidate in _dedupe(candidates):
        finding = candidate.finding
        # Reviewers sometimes copy the `a/` or `b/` of a diff header into the path.
        prefixed = finding.path[:2] in ("a/", "b/") and finding.path[2:] in changed
        if prefixed and finding.path not in changed:
            finding = finding.model_copy(update={"path": finding.path[2:]})
            candidate = candidate.model_copy(update={"finding": finding})
        # A file that isn't there can't be checked or commented on.
        if finding.path not in changed and await lines_of(finding.path) is None:
            problems.append(f"a finding named a file that can't be read: {finding.path}")
            continue
        mark = await fingerprint(finding.path, finding.line)
        if not said(mark, finding.claim, carried) and not said(mark, finding.claim, found):
            fresh.append((candidate, mark))
    max_checks, max_nits = spawner.caps.review_max_checks, spawner.caps.review_max_nits
    fresh.sort(key=lambda pair: _SEVERITY_ORDER[pair[0].finding.severity])
    if len(fresh) > max_checks:
        problems.append(f"{len(fresh) - max_checks} findings were not checked (limit {max_checks})")

    async def check(pair: tuple[_Candidate, str]) -> tuple[Check | None, str, float]:
        finding = pair[0].finding
        claim = (
            f"File: {finding.path}\nLine: {finding.line}\nSeverity: {finding.severity}\n"
            f"Claim: {finding.claim}\nEvidence: {finding.evidence}"
        )
        text = f"{task}\n\nThe finding to disprove:\n{fenced('finding', claim)}"
        # Only a deep review lets the checker run code, each in its own copy.
        workspace = await sandbox.snapshot() if depth == "deep" else None
        try:
            tools = [*readers]
            if workspace is not None:
                tools = [*fs_tools(workspace), *search_tools(workspace), *shell_tools(workspace)]
            result = await spawner.spawn(
                REVIEW_CHECKER, text, tools=ToolRegistry(tools), output_type=Check
            )
        finally:
            if workspace is not None:
                await workspace.close()
        return result.output, f"{result.stop_reason}: {result.summary}", result.cost_usd

    checked = await fan_out(check, fresh[:max_checks], max_parallel=max_parallel)
    rejected = 0
    for (candidate, mark), done in zip(fresh[:max_checks], checked, strict=True):
        finding = candidate.finding
        verdict, why, spent = done.value or (None, done.error or "cancelled", 0.0)
        cost += spent
        if verdict is None:
            problems.append(f"could not check {finding.path}:{finding.line} ({why})")
        elif verdict.verdict == "rejected" or verdict.basis == "speculative":
            rejected += 1
        else:
            inline = any(f.path == finding.path and finding.line in f.commentable for f in files)
            severity = verdict.severity
            if verdict.basis == "missing_test" and severity == "important":
                severity = "nit"  # nothing misbehaves
            found.append(
                ReviewFinding(
                    path=finding.path,
                    line=finding.line,
                    severity=severity,
                    claim=finding.claim,
                    evidence=finding.evidence,
                    angle=candidate.angle,
                    why=verdict.reason,
                    fingerprint=mark,
                    inline=inline,
                )
            )

    found.sort(key=lambda f: (_SEVERITY_ORDER[f.severity], f.path, f.line))
    nits = 0
    reported: list[ReviewFinding] = []
    for f in found:
        nits += f.severity == "nit"
        if f.severity != "nit" or nits <= max_nits:
            reported.append(f)
    return ReviewReport(
        findings=tuple(reported),
        carried=tuple(carried),
        resolved=tuple(resolved),
        notices=tuple(notices),
        problems=tuple(problems),
        rejected=rejected,
        nits_hidden=max(0, nits - max_nits),
        cost_usd=cost,
    )


def _holds_secrets(diff: FileDiff) -> bool:
    return is_secret_path(diff.path) or is_secret_path(diff.old_path or "")


def _without_secret_files(diff_text: str, files: tuple[FileDiff, ...]) -> str:
    """The diff as reviewers may see it: a credential file is named, never quoted. Its values
    need not look like a key (`PASSWORD=hunter2`)."""
    if not any(_holds_secrets(f) for f in files):
        return diff_text
    withheld = "[contents withheld: a credential file]"
    return "".join(f"--- {f.path}\n{withheld}\n" if _holds_secrets(f) else f.patch for f in files)


async def _secret_findings(
    files: tuple[FileDiff, ...],
    fingerprint: Callable[[str, int], Awaitable[str]],
    secrets: tuple[str, ...],
) -> list[ReviewFinding]:
    """Credential files and added lines that look like a key. Neither is ever quoted."""
    found: list[ReviewFinding] = []
    for diff in files:
        if _holds_secrets(diff) and diff.status != "deleted":
            number = diff.added[0][0] if diff.added else 1
            found.append(
                ReviewFinding(
                    path=diff.path,
                    line=number,
                    severity="important",
                    claim="A file that normally holds credentials is part of this change.",
                    evidence="Its name marks it as an environment, key or credential file.",
                    angle="secrets",
                    why="Found by name, not by a model. Revoke anything real in it.",
                    fingerprint=await fingerprint(diff.path, number),
                    inline=number in diff.commentable,
                )
            )
            continue
        for number, text in diff.added:
            if redact(text, secrets) == text:
                continue
            found.append(
                ReviewFinding(
                    path=diff.path,
                    line=number,
                    severity="important",
                    claim="This line looks like it contains a credential.",
                    evidence="It matches the shape of an API key or private key.",
                    angle="secrets",
                    why="Found by pattern, not by a model. Revoke the key if it is real.",
                    fingerprint=await fingerprint(diff.path, number),
                    inline=True,
                )
            )
    return found


async def _rules(files: tuple[FileDiff, ...], sandbox: ExecSandbox) -> tuple[str, list[str]]:
    """The base branch's review rules and agent files. A change may not rewrite the rules that
    review it, so a file the diff touches is left out."""
    folders = {folder for f in files for folder in PurePosixPath(f.path).parents}
    ordered = sorted(folders, key=lambda p: (len(p.parts), p.as_posix()))
    names = [
        RULES_FILE,
        *((folder / name).as_posix() for folder in ordered for name in AGENT_FILES),
    ]
    parts: list[str] = []
    notices: list[str] = []
    left = MAX_ALL_RULES_CHARS
    for name in names:
        if any(f.touches(name) for f in files):
            notices.append(f"{name} is changed by this diff, so it was not used for the review.")
            continue
        try:
            text = await sandbox.read_text(name)
        except (SandboxError, OSError, ValueError):
            continue
        keep = min(MAX_RULES_CHARS, left)
        if len(text) > keep:
            notices.append(f"{name} was cut: only {keep} of its characters were used.")
        if keep:
            parts.append(f"# {name}\n{text[:keep]}")
            left -= len(text[:keep])
    return "\n\n".join(parts), notices


def _protected_notices(files: tuple[FileDiff, ...]) -> list[str]:
    touched = sorted(
        name
        for f in files
        for name in {f.path, f.old_path or f.path}
        if any(path_matches(name, pattern) for pattern in PROTECTED)
    )
    if not touched:
        return []
    return [f"Changes files that steer CI, dependencies or agents: {', '.join(touched)}"]


def _bare(line: str, number: int) -> str:
    """Without the byte-order mark a file's first line may carry, on either side."""
    return line.removeprefix("\ufeff") if number == 1 else line


def _place(source: list[str], line: int) -> str:
    """Where a finding sits, in a form that survives moving: the line's text and the headers
    (function, class, block) it is nested in, found by indentation."""
    if not 0 < line <= len(source):
        return f"line {line}"
    text = source[line - 1]
    place = [text.strip()]
    indent = len(text) - len(text.lstrip())
    for above in reversed(source[: line - 1]):
        if indent == 0:
            break
        depth = len(above) - len(above.lstrip())
        if above.strip() and depth < indent:
            place.append(above.strip())
            indent = depth
    return "\0".join(place)


_COMMON = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "be",
        "by",
        "for",
        "if",
        "in",
        "into",
        "is",
        "it",
        "not",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower())) - _COMMON


def _dedupe(candidates: list[_Candidate]) -> list[_Candidate]:
    """One per defect: the same line and mostly the same words. The worst grade wins. Being
    strict costs a second check; being loose would drop a defect unchecked."""
    kept: list[_Candidate] = []
    ordered = sorted(candidates, key=lambda c: _SEVERITY_ORDER[c.finding.severity])
    for candidate in ordered:
        new = candidate.finding
        for other in kept:
            old = other.finding
            if (old.path, old.line) == (new.path, new.line) and _same_claim(old.claim, new.claim):
                break
        else:
            kept.append(candidate)
    return kept


def _same_claim(one: str, other: str) -> bool:
    first, second = _words(one), _words(other)
    return len(first & second) >= 0.6 * min(len(first), len(second))


def scrubbed(report: ReviewReport, secrets: tuple[str, ...]) -> ReviewReport:
    """The report without secrets, cleaned field by field so a match can't swallow its
    neighbours."""

    def clean(findings: tuple[ReviewFinding, ...]) -> tuple[ReviewFinding, ...]:
        fields = ("path", "claim", "evidence", "why")
        return tuple(
            f.model_copy(update={k: redact(getattr(f, k), secrets) for k in fields})
            for f in findings
        )

    return report.model_copy(
        update={
            "findings": clean(report.findings),
            "carried": clean(report.carried),
            "resolved": clean(report.resolved),
            "notices": tuple(redact(n, secrets) for n in report.notices),
            "problems": tuple(redact(p, secrets) for p in report.problems),
        }
    )


def render(report: ReviewReport, *, listed: tuple[ReviewFinding, ...] | None = None) -> str:
    """The report as Markdown. `listed` limits which new findings are written out in full (the
    rest are inline comments); the counts are always of all of them."""
    counts = {s: sum(f.severity == s for f in report.findings) for s in _SEVERITY_ORDER}
    summary = (
        f"{counts['important']} important, {counts['nit']} nit, "
        f"{counts['pre_existing']} pre-existing"
    )
    out = [f"## Drydock review: {summary}"]
    if report.problems:
        out.append("**Incomplete review.** It does not show that the change is clean.")
        out += [f"- {p}" for p in report.problems]
    out += [f"> {n}" for n in report.notices]
    for f in report.findings if listed is None else listed:
        out.append(
            f"### [{f.severity}] `{f.path}:{f.line}` ({f.angle})\n{f.claim}\n\n"
            f"Trigger: {f.evidence}\n\nChecked: {f.why}"
        )
    for title, group in (("Still open", report.carried), ("Resolved", report.resolved)):
        if group:
            out.append(f"### {title}")
            out += [f"- `{f.path}:{f.line}` {f.claim}" for f in group]
    footer = f"{report.rejected} findings rejected by the checker"
    if report.nits_hidden:
        footer += f", {report.nits_hidden} more nits not shown"
    out.append(f"_{footer}._")
    return "\n\n".join(out) + "\n"
