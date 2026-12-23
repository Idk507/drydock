"""Block a push that would publish a secret. Stdlib only, works in any git repository.

As a pre-push hook it checks the commits being pushed (not already on any remote) for:
  * an env file other than a template (`.env.example`, `.sample`, `.template`),
  * provider-format keys and private keys,
  * literal passwords, secrets, tokens and API keys in assignments, and
  * passwords in connection URLs.

Also usable by hand: `--tree` (tracked files) and `--range A..B` (every commit in a range).

It reports file names and the kind of secret only, never the matched text, so the hook's own output
can't leak what it found. A deliberate fake (a test fixture) can be marked on its line with
`secret-scan: allow`. The marker never silences provider-format keys or private keys.
"""

import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

ALLOW = "secret-scan: allow"

# (name, pattern) for keys recognisable by their format. The allow marker does not apply to these.
KEY_PATTERNS = {
    "NVIDIA key": re.compile(r"nvapi-[A-Za-z0-9_-]{10,}"),
    "Anthropic key": re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"),
    "OpenAI-style key": re.compile(r"\bsk-(?!ant-)(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{32,}"),
    "GitHub token": re.compile(
        r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    ),
    "Tavily key": re.compile(r"tvly-[A-Za-z0-9]{10,}"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}"),
    "Groq key": re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),
    # AWS's own documentation keys end in EXAMPLE.
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)(?![0-9A-Z]{9}EXAMPLE)[0-9A-Z]{16}\b"),
    "LangSmith key": re.compile(r"\blsv2_(?:pt|sk)_[A-Za-z0-9_]{20,}"),
    "Slack token": re.compile(r"\bxox[abeoprs]-[A-Za-z0-9-]{10,}"),
    "Slack webhook": re.compile(r"hooks\.slack\.com/services/T\w+/B\w+/\w{20,}"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
ENV_FILE = re.compile(r"(^|/)\.env(\..*)?$")
ENV_TEMPLATE = (".env.example", ".env.sample", ".env.template")

# Cheap test that skips almost every line before the slower ones.
HINT = re.compile(r"(?i)passw|pwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key|://")
IDENTIFIER = re.compile(r"[A-Za-z0-9_.-]+")
# The name must end in the keyword, so `max_tokens`, `token_url` and `password_file` don't count.
SECRET_NAME = re.compile(
    r"(?i)(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key)"
    r"(?:[_-]?(?:key|value|str|raw|base))?$"
)
# What may stand between a name and its value: `=`, `:`, `=>`, `:=`, `: str =`, `"]`.
SEPARATOR = re.compile(
    r"""["']?\]?[ \t]*"""
    r"""(?::[ \t]*(?:str|string|Final|SecretStr)\b[\w\[\] |.]*=|=>|:=|=(?!=)|:)[ \t]*"""
)
QUOTED = re.compile(
    r"""(?:(?:SecretStr|str|String)?\([ \t]*){0,3}"""  # `("...")`, `SecretStr("...")`
    r"""([rRbBuUfF]{0,2})(["'`])((?:\\.|(?!\2)[^\\])*)\2"""
)
UNQUOTED_LINE = re.compile(r"""([^\s"'`#,;]+)[,;]?\s*(?:#.*)?$""")
UNQUOTED_ENV = re.compile(r"""([^\s"'`#,;]+)""")
URL_PASSWORD = re.compile(r"""\b[a-zA-Z][a-zA-Z0-9+.-]{1,30}://[^\s/:@"'`]*:([^\s/@"'`]+)@""")
PLACEHOLDER = re.compile(
    r"(?i)^(?:[x*._\-•]+|change[-_ ]?me|replace[-_ ]?me|placeholder|redacted|dummy|example|sample|"
    r"none|null|nil|true|false|todo|tbd|str|string|required|optional|<.*>|\[.*\]|your[-_ ].*|"
    r".*[-_ ]here|.*\.\.\.|%\w+%|\$[A-Za-z_(].*)$|\$\{|\{\w*\}|\{\{"
)
# An upper-case value is a variable's name only if it says what it holds: `DB_PASSWORD` does,
# `FZP3_TYR7_QP0F` doesn't.
ENV_NAME = re.compile(
    r"^(?=.*(?:^|_)(?:PASSWORD|PASSWD|PWD|SECRET|TOKEN|KEY)(?:_|$))[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$"
)
# In source code only quoted values are literals; anything bare is an expression.
CODE_SUFFIXES = frozenset(
    {
        ".py",
        ".pyi",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".go",
        ".java",
        ".kt",
        ".cs",
        ".rb",
        ".php",
        ".rs",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".swift",
        ".scala",
        ".dart",
        ".ps1",
    }
)
CONFIG_SUFFIXES = frozenset(
    {
        ".env",
        ".yaml",
        ".yml",
        ".ini",
        ".cfg",
        ".conf",
        ".properties",
        ".toml",
        ".sh",
        ".bash",
        ".zsh",
        ".envrc",
    }
)


class GitError(RuntimeError):
    """Git failed, so nothing was checked: the push must not go through."""


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-c", "core.quotePath=false", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise GitError(f"git {args[0]} failed with exit code {result.returncode}")
    return result.stdout


def is_env_file(name: str) -> bool:
    return bool(ENV_FILE.search(name)) and not name.endswith(ENV_TEMPLATE)


def is_placeholder(value: str, name: str = "") -> bool:
    if PLACEHOLDER.search(value) or ENV_NAME.match(value):
        return True
    # `github_token: "github_token"` names a field; `password: password` is still reported.
    return ("_" in name or "." in name) and value.lower() == name.lower()


def literal_assignments(path: str, line: str) -> Iterator[str]:
    """The names on this line that are given a literal secret."""
    file = path.rsplit("/", 1)[-1].lower()
    suffix = file[file.rfind(".") :] if "." in file else ""
    is_code = suffix in CODE_SUFFIXES
    is_config = (
        suffix in CONFIG_SUFFIXES or file.startswith((".env", "dockerfile")) or ".env" in file
    )
    for found in IDENTIFIER.finditer(line):
        name = found.group()
        # PWD is the shell's working directory, not a password.
        if name in ("PWD", "OLDPWD") or not SECRET_NAME.search(name):
            continue
        separator = SEPARATOR.match(line, found.end())
        if not separator:
            continue
        start = separator.end()
        quoted = QUOTED.match(line, start)
        if quoted:
            value = quoted.group(3)
            if "f" in quoted.group(1).lower():  # only the literal parts of an f-string can leak
                value = re.sub(r"\{[^{}]*\}", "", value)
        else:
            shouting = name.isupper()
            if is_code or not (is_config or shouting):
                continue
            # `-e DB_PASSWORD=value image` has more after the value; YAML has the value alone.
            env_style = shouting and separator.group().strip(" \t\"']") == "="
            bare = (UNQUOTED_ENV if env_style else UNQUOTED_LINE).match(line, start)
            if not bare:
                continue
            value = bare.group(1)
            if value.startswith(("$", "{", "[", "(", "<", "!", "*", "&", "|", ">")) or "(" in value:
                continue
        if name.lower() == "id-token" and value in ("read", "write"):
            continue  # a GitHub Actions permission
        if len(value) >= 4 and not is_placeholder(value, name):
            yield name


def line_findings(path: str, line: str) -> list[str]:
    """The kinds of secret on one line. Never returns any part of the line."""
    kinds = [kind for kind, pattern in KEY_PATTERNS.items() if pattern.search(line)]
    if ALLOW in line or not HINT.search(line):
        return kinds
    if any(True for _ in literal_assignments(path, line)):
        kinds.append("hardcoded password or secret")
    for match in URL_PASSWORD.finditer(line):
        password = match.group(1)
        if password.lower() not in ("password", "pass") and not is_placeholder(password):
            kinds.append("password in a URL")
            break
    return kinds


def shown(path: str) -> str:
    """A file name safe to print, in case the name itself holds a key."""
    for pattern in KEY_PATTERNS.values():
        path = pattern.sub("[redacted]", path)
    return path


def findings_for(sha: str) -> list[str]:
    """What is wrong in the commits reachable from `sha` that no remote has yet."""
    return scan_log(sha, "--not", "--remotes")


def scan_log(*selection: str) -> list[str]:
    """What is wrong in the commits `git log <selection>` lists, whatever later commits did."""
    problems: list[str] = []
    # `remerge` shows what was typed while resolving a merge, which plain `log -p` leaves out.
    options = ("--diff-merges=remerge", "--no-renames", "--format=")
    changed = git("log", *options, "--name-only", "--diff-filter=d", *selection, "--").splitlines()
    for name in sorted(set(changed)):
        if is_env_file(name):
            problems.append(f"env file in the push: {shown(name)}")

    # The prefixes and flags override user settings that would change the patch format.
    patch = git(
        "log",
        *options,
        "-p",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        *selection,
        "--",
    )
    current_file = ""
    in_header = False
    seen: set[tuple[str, str]] = set()
    for line in patch.split("\n"):
        if line.startswith("diff --git "):
            in_header = True
        elif line.startswith("@@"):
            in_header = False
        elif in_header:
            if line.startswith("+++ b/"):
                current_file = line[6:].rstrip("\t\r")
        elif line.startswith("+"):
            for kind in line_findings(current_file, line[1:].rstrip("\r")):
                if (current_file, kind) not in seen:
                    seen.add((current_file, kind))
                    problems.append(f"{kind} in {shown(current_file)}")
    return problems


def tree_findings() -> list[str]:
    """What is wrong in the files tracked right now (for CI, where nothing is 'unpushed')."""
    root = Path(git("rev-parse", "--show-toplevel").rstrip("\n"))
    problems: list[str] = []
    for name in git("-C", str(root), "ls-files", "-z").split("\0"):
        if not name:
            continue
        if is_env_file(name):
            problems.append(f"env file tracked: {shown(name)}")
            continue
        path = root / name
        if path.is_symlink() or not path.is_file():
            continue  # a submodule, a link, or deleted in the working copy
        data = path.read_bytes()
        encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8"
        kinds: dict[str, None] = {}
        for line in data.decode(encoding, errors="replace").splitlines():
            kinds.update(dict.fromkeys(line_findings(name, line)))
        problems.extend(f"{kind} in {shown(name)}" for kind in kinds)
    return problems


def main() -> int:
    args = sys.argv[1:]
    try:
        if "--tree" in args:
            problems = tree_findings()
        elif "--range" in args:
            # e.g. origin/main..HEAD: every commit of a pull request, even a key added then removed.
            problems = scan_log(args[args.index("--range") + 1])
        else:
            # git feeds "<local ref> <local sha> <remote ref> <remote sha>" lines to pre-push.
            lines = (line.split() for line in sys.stdin)
            shas = [parts[1] for parts in lines if len(parts) == 4]
            # An all-zero sha is a branch being deleted.
            problems = [p for sha in shas if sha.strip("0") for p in findings_for(sha)]
    except (GitError, OSError) as error:
        print(f"push blocked: the secret check could not run ({error})", file=sys.stderr)
        return 2
    if not problems:
        return 0
    print("push blocked: possible secrets (values not shown)", file=sys.stderr)
    for problem in dict.fromkeys(problems):
        print(f"  - {problem}", file=sys.stderr)
    print("Remove them from the commits (and rotate the key) before pushing.", file=sys.stderr)
    print(f"For a deliberate fake, put `{ALLOW}` on its line.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
