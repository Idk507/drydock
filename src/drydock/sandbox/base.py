"""What tools may do to a target repository, whatever isolates it.

Phase 1 needs only reading; Session 2.1 grows this into the full `Sandbox` protocol (exec,
write, snapshot). Tools depend on this protocol, never on a provider, so swapping
`LocalUnsafe` for Docker later changes no tool.

Every path crossing this boundary is relative to the repo root and uses `/`.
"""

import re
from collections.abc import Sequence
from fnmatch import fnmatchcase
from pathlib import PurePosixPath
from typing import Protocol, runtime_checkable

from drydock.core.messages import FrozenModel
from drydock.core.trace import key_like

# Never read or listed, by any provider: their contents would be sent to the LLM provider.
_SECRET_NAMES = frozenset(
    {
        ".npmrc",
        ".pypirc",
        ".netrc",
        "_netrc",
        ".git-credentials",
        ".envrc",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "credentials",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.toml",
    }
)
_SECRET_SUFFIXES = (
    ".pem",
    ".key",
    ".pfx",
    ".p12",
    ".ppk",
    ".jks",
    ".keystore",
    ".tfstate",
    ".tfstate.backup",
    ".tfvars",
)
_TEMPLATE_ENV = frozenset({".env.example", ".env.sample", ".env.template"})
# Directories that are noise or internal state (`.git/config` can hold a token).
SKIPPED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".tox",
        "dist",
        "build",
    }
)


class SandboxError(Exception):
    """A file operation was refused or failed. The message is safe to show the model."""


def is_secret_path(path: str) -> bool:
    """True for files that hold credentials by convention. Case-insensitive, for Windows."""
    parts = [part.lower() for part in PurePosixPath(path).parts]
    if not parts:
        return False
    name = parts[-1]
    if name in _TEMPLATE_ENV:
        return False
    return (
        name == ".env"
        or name.startswith((".env.", ".env-", ".env_"))
        or name.endswith(".env")
        or name in _SECRET_NAMES
        or name.endswith(_SECRET_SUFFIXES)
    )


# A file's contents are checked too, for the key shapes redaction knows. Code is exempt: a module
# that is missing breaks the target's tests, and redaction still covers what agents read of it.
_CODE_SUFFIXES = (
    *(".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"),
    # What a Python package may need to build its extensions.
    *(".pyx", ".pxd", ".c", ".h", ".cpp", ".hpp", ".rs"),
)
CHECKED_BYTES = 1_000_000  # a listing checks only this much; the copy checks all it packs
_FAKE_MARKS = ("example", "fake", "dummy")
_MIN_PRIVATE_KEY = 64  # base64 characters: a header quoted on its own is not a key


def _looks_real(match: str) -> bool:
    """False for a key-shaped string that is plainly a placeholder or an ordinary name."""
    if match.startswith("-----"):
        body = re.sub(r"-----[^-]*-----|\\[rn]|[^A-Za-z0-9+/]", "", match)
        return len(body) >= _MIN_PRIVATE_KEY
    if any(mark in match.lower() for mark in _FAKE_MARKS):
        return False
    if len(set(match[-16:])) <= 3:  # xxxx..., 0000...
        return False
    # Short lower-case words, such as a CSS class, are not a random key. A long unbroken run is.
    return any(c.isdigit() or c.isupper() for c in match) or any(
        len(word) >= 16 for word in re.split(r"[-_.]", match)
    )


def holds_credential(path: str, data: bytes) -> bool:
    """True for a file, other than code, where `data` holds what looks like a real key."""
    if path.lower().endswith(_CODE_SUFFIXES):
        return False
    text = data.decode("latin-1")  # any bytes; keys are ASCII
    return any(_looks_real(match) for match in key_like(text))


def relative_parts(path: str) -> tuple[str, ...]:
    """The parts of a repo-relative path, or `SandboxError` if it is anything else."""
    normal = path.replace("\\", "/")
    parts = PurePosixPath(normal).parts
    # Control characters too: a newline in a file name can forge lines in a patch.
    control = any(ord(c) < 32 or ord(c) == 127 for c in path)
    if not parts or normal.startswith("/") or ":" in path or control or ".." in parts:
        raise SandboxError(f"path must be relative to the repo root: {path!r}")
    return parts


class ExecResult(FrozenModel):
    """What a command did inside the sandbox. A failing command is a result, not an error."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False


class JobStatus(FrozenModel):
    """A background command, as last seen."""

    id: str
    running: bool
    output: str  # stdout and stderr together
    exit_code: int | None = None  # None while running, or if it was stopped
    truncated: bool = False


def path_matches(path: str, pattern: str) -> bool:
    """Glob match on a whole relative path. `*` crosses `/`, and a leading `**/` is optional,
    so `**/*.py` also finds files in the root."""
    if fnmatchcase(path, pattern):
        return True
    return pattern.startswith("**/") and path_matches(path, pattern[3:])


def incomplete_note(sandbox: object) -> str:
    """A warning to add to a result when the sandbox could not list every file."""
    if not getattr(sandbox, "truncated", False):
        return ""
    return "\n[the file list is incomplete: the repository is too large to search all of it]"


class Sandbox(Protocol):
    """Read access to one target repository."""

    async def read_text(self, path: str) -> str:
        """The file's text. Raises `SandboxError` if refused, missing, binary or too large."""
        ...

    async def list_files(self) -> Sequence[str]:
        """Every readable file, sorted. Secret files and `SKIPPED_DIRS` are left out."""
        ...


class ExecSandbox(Sandbox, Protocol):
    """A sandbox that isolates well enough to change files and run code."""

    async def read_bytes(self, path: str) -> bytes:
        """The file exactly as stored, with the same refusals and size limit as `read_text`."""
        ...

    async def write_text(self, path: str, text: str) -> None: ...

    async def exec(self, argv: Sequence[str], *, timeout_s: float | None = None) -> ExecResult:
        """Run a program (no shell) in the repo root, under the policy's limits.

        `timeout_s` replaces the policy's default time limit, up to the policy's ceiling."""
        ...

    async def snapshot(self) -> "ExecSandbox":
        """An independent copy of the current workspace. Each fixer gets its own."""
        ...

    async def close(self) -> None: ...


@runtime_checkable
class BackgroundSandbox(Protocol):
    """A sandbox that can also leave commands running. They end with the sandbox at the latest."""

    supports_background: bool

    async def start(self, argv: Sequence[str]) -> str:
        """Start a program and return its job id at once."""
        ...

    async def poll(self, job_id: str) -> JobStatus: ...

    async def stop(self, job_id: str) -> JobStatus: ...
