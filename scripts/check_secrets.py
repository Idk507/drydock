"""Block a push that would publish a secret. Run by `.githooks/pre-push`, and usable by hand.

Checks the commits being pushed (not already on any remote) for:
  * an env file other than `.env.example`, and
  * key-shaped strings in added lines.

It reports file names and the kind of key only, never the matched text, so the hook's own output
can't leak what it found.
"""

import re
import subprocess
import sys
from pathlib import Path

ZERO = "0" * 40

# (name, pattern) for the providers Drydock talks to, plus generic private keys.
KEY_PATTERNS = {
    "NVIDIA key": re.compile(r"nvapi-[A-Za-z0-9_-]{10,}"),
    "Anthropic key": re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"),
    "OpenAI-style key": re.compile(r"\bsk-(?!ant-)(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{32,}"),
    "GitHub token": re.compile(
        r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    ),
    "Tavily key": re.compile(r"tvly-[A-Za-z0-9]{10,}"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
ENV_FILE = re.compile(r"(^|/)\.env(\..*)?$")


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return result.stdout


def findings_for(sha: str) -> list[str]:
    """What is wrong in the commits reachable from `sha` that no remote has yet."""
    return scan_log(sha, "--not", "--remotes")


def scan_log(*selection: str) -> list[str]:
    """What is wrong in the commits `git log <selection>` lists, whatever later commits did."""
    problems: list[str] = []
    changed = git("log", *selection, "--name-only", "--format=").splitlines()
    for name in sorted(set(changed)):
        if ENV_FILE.search(name) and not name.endswith(".env.example"):
            problems.append(f"env file in the push: {name}")

    current_file = ""
    seen: set[tuple[str, str]] = set()
    patch = git("log", *selection, "-p", "--format=", "--no-color")
    for line in patch.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:]
        elif line.startswith("+") and not line.startswith("+++"):
            for kind, pattern in KEY_PATTERNS.items():
                if pattern.search(line) and (current_file, kind) not in seen:
                    seen.add((current_file, kind))
                    problems.append(f"{kind} in {current_file}")
    return problems


def tree_findings() -> list[str]:
    """What is wrong in the files tracked right now (for CI, where nothing is 'unpushed')."""
    problems: list[str] = []
    for name in git("ls-files").splitlines():
        if ENV_FILE.search(name) and not name.endswith(".env.example"):
            problems.append(f"env file tracked: {name}")
            continue
        try:
            text = Path(name).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for kind, pattern in KEY_PATTERNS.items():
            if pattern.search(text):
                problems.append(f"{kind} in {name}")
    return problems


def main() -> int:
    args = sys.argv[1:]
    if "--tree" in args:
        problems = tree_findings()
    elif "--range" in args:
        # e.g. origin/main..HEAD: every commit of a pull request, even a key added then removed.
        problems = scan_log(args[args.index("--range") + 1])
    else:
        # git feeds "<local ref> <local sha> <remote ref> <remote sha>" lines to a pre-push hook.
        shas = [parts[1] for parts in (line.split() for line in sys.stdin) if len(parts) == 4]
        problems = [p for sha in shas if sha != ZERO for p in findings_for(sha)]
    if not problems:
        return 0
    print("push blocked: possible secrets (values not shown)", file=sys.stderr)
    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)
    print("Remove them from the commits (and rotate the key) before pushing.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
