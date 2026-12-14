"""Diff -> reviewers (side by side) -> dedupe -> a checker per finding -> ranked report.

Only findings a second agent confirmed are reported. What code can decide, it decides: secrets in
added lines, changes to files that steer CI or agents, what an earlier review already said, and
whether this review is complete. A reviewer or checker that failed never looks like a clean
result.
"""

import hashlib
import re
from collections.abc import Awaitable, Callable
from typing import Literal

from drydock.agents.review_checker import REVIEW_CHECKER, Check
from drydock.agents.reviewer import ANGLES, Finding, Findings, Severity, reviewer_spec
from drydock.core.diff import FileDiff, parse_diff
from drydock.core.fanout import fan_out
from drydock.core.messages import FrozenModel
from drydock.core.subagent import Spawner
from drydock.core.tools import ToolRegistry
from drydock.core.trace import redact
from drydock.core.untrusted import MAX_CHARS, fenced
from drydock.sandbox.base import ExecSandbox, SandboxError, path_matches
from drydock.tools.fs import fs_tools
from drydock.tools.search import search_tools
from drydock.tools.shell import shell_tools

Depth = Literal["quick", "standard", "deep"]

RULES_FILE = "REVIEW.md"
MAX_CHECKS = 20
MAX_NITS = 5
MAX_RULES_CHARS = 8_000
_SEVERITY_ORDER: dict[Severity, int] = {"important": 0, "nit": 1, "pre_existing": 2}

# A change to one of these can alter what CI runs, what gets installed or what agents are told.
PROTECTED = (
    ".github/*",
    "*CODEOWNERS",
    "*CLAUDE.md",
    "*AGENTS.md",
    "*REVIEW.md",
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
    max_parallel: int = 4,
) -> ReviewReport:
    """`sandbox` holds the repository with the change already applied."""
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
                contents[path] = (await sandbox.read_text(path)).splitlines()
            except (SandboxError, OSError, ValueError):
                contents[path] = None
        return contents[path]

    async def fingerprint(path: str, line: int) -> str:
        source = await lines_of(path)
        known = source is not None and 0 < line <= len(source)
        text = source[line - 1].strip() if source is not None and known else f"line {line}"
        return hashlib.sha256(f"{path}\0{text}".encode()).hexdigest()[:16]

    carried: list[ReviewFinding] = []
    resolved: list[ReviewFinding] = []
    present = set(await sandbox.list_files()) if previous else set()
    for old in (*previous.findings, *previous.carried) if previous else ():
        source = await lines_of(old.path)
        for number in range(1, len(source or ()) + 1):
            if await fingerprint(old.path, number) == old.fingerprint:
                inline = any(f.path == old.path and number in f.commentable for f in files)
                carried.append(old.model_copy(update={"line": number, "inline": inline}))
                break
        else:
            # A file that is there but can't be read proves nothing about the finding.
            (carried if source is None and old.path in present else resolved).append(old)
    known = {f.fingerprint for f in carried}

    found = await _secret_findings(files, fingerprint)
    rules, rules_notice = await _rules(files, sandbox)
    notices += rules_notice

    listing = "\n".join(f"{f.status}: {f.path}" for f in files)
    shown = redact(diff_text)  # a key found above must not be sent on to the model provider
    if len(shown) > MAX_CHARS:
        problems.append(f"the diff is over {MAX_CHARS} characters; reviewers saw only its ends")
    task = f"Changed files:\n{fenced('files', listing)}\n\nThe change:\n{fenced('diff', shown)}"
    if rules:
        task += f"\n\nThis repository's review rules:\n{fenced('rules', rules)}"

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
        mark = await fingerprint(finding.path, finding.line)
        outside = finding.path not in changed and finding.severity != "pre_existing"
        # A path the reviewer made up can't be checked or commented on.
        if outside and await lines_of(finding.path) is None:
            continue
        if mark not in known and mark not in {f.fingerprint for f in found}:
            fresh.append((candidate, mark))
    fresh.sort(key=lambda pair: _SEVERITY_ORDER[pair[0].finding.severity])
    if len(fresh) > MAX_CHECKS:
        problems.append(f"{len(fresh) - MAX_CHECKS} findings were not checked (limit {MAX_CHECKS})")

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

    checked = await fan_out(check, fresh[:MAX_CHECKS], max_parallel=max_parallel)
    rejected = 0
    for (candidate, mark), done in zip(fresh[:MAX_CHECKS], checked, strict=True):
        finding = candidate.finding
        verdict, why, spent = done.value or (None, done.error or "cancelled", 0.0)
        cost += spent
        if verdict is None:
            problems.append(f"could not check {finding.path}:{finding.line} ({why})")
        elif verdict.verdict == "rejected":
            rejected += 1
        else:
            inline = any(f.path == finding.path and finding.line in f.commentable for f in files)
            found.append(
                ReviewFinding(
                    path=finding.path,
                    line=finding.line,
                    severity=verdict.severity,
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
        if f.severity != "nit" or nits <= MAX_NITS:
            reported.append(f)
    return ReviewReport(
        findings=tuple(reported),
        carried=tuple(carried),
        resolved=tuple(resolved),
        notices=tuple(notices),
        problems=tuple(problems),
        rejected=rejected,
        nits_hidden=max(0, nits - MAX_NITS),
        cost_usd=cost,
    )


async def _secret_findings(
    files: tuple[FileDiff, ...], fingerprint: Callable[[str, int], Awaitable[str]]
) -> list[ReviewFinding]:
    """Added lines that look like a key. The line itself is never quoted."""
    found: list[ReviewFinding] = []
    for diff in files:
        for number, text in diff.added:
            if redact(text) == text:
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
    """The base branch's review rules. A change may not rewrite the rules that review it."""
    if any(f.touches(RULES_FILE) for f in files):
        return "", [f"{RULES_FILE} is changed by this diff, so it was not used for the review."]
    try:
        return (await sandbox.read_text(RULES_FILE))[:MAX_RULES_CHARS], []
    except (SandboxError, OSError):
        return "", []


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


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def _dedupe(candidates: list[_Candidate]) -> list[_Candidate]:
    """One per defect: same file, nearby line, mostly the same words. The worst grade wins."""
    kept: list[_Candidate] = []
    ordered = sorted(candidates, key=lambda c: _SEVERITY_ORDER[c.finding.severity])
    for candidate in ordered:
        new = candidate.finding
        words = _words(new.claim)
        for other in kept:
            old = other.finding
            if old.path != new.path or abs(old.line - new.line) > 3:
                continue
            shared = _words(old.claim)
            if len(words & shared) >= 0.5 * min(len(words), len(shared)):
                break
        else:
            kept.append(candidate)
    return kept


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
