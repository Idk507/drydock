"""Static analysis as a hint for the reviewers, never as a finding.

Ruff runs inside the sandbox over the changed Python files, ignoring the repository's own
configuration (so a change can't switch the rules off), and only what lands on a line the change
added is kept. Reviewers get the list as a lead to check against the code: a tool is often
right about a line and wrong about what it means.
"""

import json
from collections.abc import Sequence

from drydock.core.diff import FileDiff
from drydock.sandbox.base import ExecSandbox, SandboxError

MAX_HINTS = 30
RULES = "F,B,E9"  # pyflakes, bugbear and syntax errors: few false alarms


async def lint_hints(sandbox: ExecSandbox, files: Sequence[FileDiff]) -> str:
    """One line per hint, or an empty string when there is nothing or ruff isn't available."""
    added = {f.path: {number for number, _ in f.added} for f in files if f.path.endswith(".py")}
    if not added or all(not lines for lines in added.values()):
        return ""
    command = ["ruff", "check", "--isolated", "--no-cache", "--select", RULES]
    command += ["--output-format=json", "--", *sorted(added)]  # "--": names are not options
    try:
        result = await sandbox.exec(command)
    except SandboxError:
        return ""
    if result.timed_out or result.exit_code not in (0, 1):  # 2 and up: ruff itself failed
        return ""
    try:
        reports = json.loads(result.stdout or "[]")
    except ValueError:
        return ""
    hints: list[str] = []
    for report in reports if isinstance(reports, list) else []:
        try:
            path = str(report["filename"]).replace("\\", "/").removeprefix("./")
            line = int(report["location"]["row"])
            code, message = str(report["code"]), str(report["message"])
        except (KeyError, TypeError, ValueError):
            continue
        # Ruff prints absolute paths in some versions: match by the end.
        match = next((p for p in added if path == p or path.endswith("/" + p)), None)
        if match is not None and line in added[match]:
            hints.append(f"{match}:{line} {code} {message[:200]}")
    return "\n".join(sorted(hints)[:MAX_HINTS])
