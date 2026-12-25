"""git on the user's own checkout, for `drydock ship`: reads, and one plain push.

This is the only place Drydock runs git on the host. Commands are argument lists (no shell),
hooks run as usual on the push, and no token is passed in: it uses the user's own git credentials.

Reads run no program the repository's own config names (fsmonitor, filters, signature checks,
a submodule's diff) and fetch nothing, so a partial clone must already hold what is read.
The user's filters in global and system settings are theirs and still apply.
"""

import gzip
import os
import re
import subprocess
from functools import cached_property
from pathlib import Path

from drydock.core.programs import find_program

PUSH_TIMEOUT_S = 600.0
READ_TIMEOUT_S = 120.0

_GITHUB_URL = re.compile(
    r"(?:https://(?:[^/@]+@)?github\.com/|ssh://git@github\.com/|git@github\.com:)"
    r"(?P<slug>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?"
)
_CREDENTIALS = re.compile(r"(?<=://)[^/\s]*@")
# The user's settings must not change what is read: no external or converted diffs.
_PLAIN = (
    "--no-ext-diff",
    "--no-textconv",
    "--no-color",
    "--submodule=short",  # `diff` would run git, and the diff program, inside the submodule
    "--src-prefix=a/",
    "--dst-prefix=b/",
)
# A full path, as a bare name would be looked up on PATH, which may name the checkout. Nothing
# can be below a file.
_NOT_A_PROGRAM = f"{Path(__file__).resolve().as_posix()}/none"
_NO_PROGRAMS = (
    ("core.fsmonitor", "false"),
    ("log.showSignature", "false"),  # would run gpg
    ("diff.submodule", "short"),
    # `$Format:%G?$` in an export-subst file makes `archive` check a signature.
    *(
        (key, _NOT_A_PROGRAM)
        for key in ("gpg.program", "gpg.openpgp.program", "gpg.x509.program", "gpg.ssh.program")
    ),
)
# A missing object in a partial clone is fetched on demand, running what the remote's settings
# name. git 2.45 and the security releases of 2024 honour the first; no transport being
# allowed stops older ones.
_NO_FETCH = {"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "none"}
_PARTIAL_CLONE = ("extensions.partialclone", ".promisor", ".partialclonefilter")
_FETCH_FIRST = (
    "\nThis is a partial clone and Drydock fetches nothing while reading. Get the missing "
    "objects first: git fetch --refetch --no-filter"
)


class GitError(Exception):
    pass


class Checkout:
    def __init__(self, root: Path) -> None:
        self.root = root

    @cached_property
    def _program(self) -> str:
        root = self.root.resolve()
        top = next((f for f in (root, *root.parents) if (f / ".git").exists()), root)
        program = find_program("git", outside=top)
        if program is None:
            raise GitError("git was not found on PATH (outside this checkout)")
        return program

    def branch(self) -> str:
        """The current branch, or "" when HEAD is detached."""
        return self._maybe("symbolic-ref", "--quiet", "--short", "HEAD")

    def commit(self, ref: str) -> str:
        """The commit id `ref` names, or "" if there is no such ref."""
        return self._maybe(
            "rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}"
        )

    def default_branch(self, remote: str) -> str:
        """The remote's default branch as last seen by this checkout, or ""."""
        head = self._maybe("symbolic-ref", "--quiet", f"refs/remotes/{remote}/HEAD")
        return head.removeprefix(f"refs/remotes/{remote}/")

    def github_slug(self, remote: str) -> str:
        """owner/name of the GitHub repository a push to `remote` would go to."""
        # The URL itself is never shown: it can hold a password.
        urls = self._git("remote", "get-url", "--push", "--all", remote).split()
        match = _GITHUB_URL.fullmatch(urls[0]) if len(urls) == 1 else None
        if match is None:
            raise GitError(f"remote {remote!r} must push to exactly one github.com repository")
        return match["slug"]

    def dirty(self) -> bool:
        """Whether the checkout has changes or untracked (not ignored) files: review sees them."""
        # Looking inside a submodule would run git under that submodule's own config.
        return bool(self._git("status", "--porcelain", "--ignore-submodules=dirty").strip())

    def archive(self, sha: str) -> bytes:
        """The committed files of `sha` as a tar.gz under one folder: nothing from the checkout."""
        # Compressed here: for tar.gz, git runs whatever `tar.tar.gz.command` says.
        done = self._run(("archive", "--format=tar", "--prefix=repo/", sha, "--"), 120)
        if done.returncode != 0:
            raise GitError(f"git archive failed{self._hint()}")
        return gzip.compress(done.stdout, mtime=0)

    def diff(self, base: str, head: str) -> str:
        """What `head` changes since it left `base`, as a pull request shows it."""
        return self._git("diff", *_PLAIN, f"{base}...{head}", "--")

    def subjects(self, base: str, head: str) -> tuple[str, ...]:
        """One line per commit, oldest first."""
        out = self._git("log", "--reverse", "--format=%s", f"{base}..{head}", "--")
        return tuple(out.splitlines())

    def messages(self, base: str, head: str) -> str:
        return self._git("log", "--format=%B", f"{base}..{head}", "--")

    def patches(self, base: str, head: str) -> str:
        """Every commit's own patch: what is pushed, including lines a later commit removes."""
        return self._git(*self._history(base, head), "-p", "-U0", "--text")

    def touched(self, base: str, head: str) -> tuple[str, ...]:
        """Every file any of those commits adds or changes."""
        out = self._git(*self._history(base, head), "--name-only", "--diff-filter=d", "-z")
        return tuple(sorted({name.strip("\n") for name in out.split("\0")} - {""}))

    def push(self, remote: str, sha: str, branch: str) -> None:
        """Send exactly `sha` to `branch`. Never forced: the remote refuses all but a
        fast-forward. Tags and submodules stay where they are."""
        self._git(
            "push",
            "--no-follow-tags",
            "--no-recurse-submodules",
            remote,
            f"{sha}:refs/heads/{branch}",
            timeout=PUSH_TIMEOUT_S,
            read_only=False,  # the user's hooks must see the configuration as it is
        )

    def _history(self, base: str, head: str) -> tuple[str, ...]:
        # For a merge, `cc` shows only what differs from both sides.
        options = ("--format=", "--no-renames", "--diff-merges=cc", *_PLAIN)
        return ("log", *options, f"{base}..{head}")

    def _maybe(self, *args: str) -> str:
        done = self._run(args, READ_TIMEOUT_S)
        return done.stdout.decode("utf-8", "replace").strip() if done.returncode == 0 else ""

    def _git(self, *args: str, timeout: float = READ_TIMEOUT_S, read_only: bool = True) -> str:
        done = self._run(args, timeout, read_only=read_only)
        if done.returncode != 0:
            detail = _CREDENTIALS.sub("", done.stderr.decode("utf-8", "replace")).strip()
            hint = self._hint() if read_only else ""
            raise GitError(f"git {args[0]} failed: {detail[-1500:]}{hint}")
        return done.stdout.decode("utf-8", "replace")

    def _run(
        self, args: tuple[str, ...], timeout: float, *, read_only: bool = True
    ) -> subprocess.CompletedProcess[bytes]:
        overrides = self._overrides() if read_only else ()
        return self._exec(args, timeout, overrides)

    def _config_names(self) -> list[tuple[str, str]]:
        """(scope, key) of every filter and partial clone setting that applies here."""
        pattern = (
            r"^(filter\.|extensions\.partialclone$|remote\..*\.(promisor|partialclonefilter)$)"
        )
        listed = self._exec(
            ("config", "--null", "--show-scope", "--name-only", "--get-regexp", pattern),
            READ_TIMEOUT_S,
        )
        if listed.returncode not in (0, 1):  # 1: there are none
            raise GitError("can't read the git configuration")
        try:
            # A name altered in decoding would be overridden in vain and its program would run.
            fields = listed.stdout.decode("utf-8").split("\0")
        except UnicodeDecodeError:
            raise GitError("a name in the git configuration isn't valid UTF-8") from None
        return list(zip(fields[::2], fields[1::2], strict=False))

    def _hint(self) -> str:
        partial = any(key.endswith(_PARTIAL_CLONE) for _, key in self._config_names())
        return _FETCH_FIRST if partial else ""

    def _overrides(self) -> tuple[tuple[str, str], ...]:
        """Settings that switch off the programs this repository's config names for reads."""
        drivers = {
            key.rpartition(".")[0]
            for scope, key in self._config_names()
            if scope in ("local", "worktree") and key.startswith("filter.")
        }
        off = tuple(
            (f"{driver}.{name}", value)
            for driver in sorted(drivers)
            for name, value in (
                ("clean", ""),
                ("smudge", ""),
                ("process", ""),
                ("required", "false"),
            )
        )
        return _NO_PROGRAMS + off

    def _exec(
        self, args: tuple[str, ...], timeout: float, overrides: tuple[tuple[str, str], ...] = ()
    ) -> subprocess.CompletedProcess[bytes]:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        if args[:1] != ("push",):
            env.update(_NO_FETCH)
        # Passed in the environment because `-c` can't express a filter name holding "=".
        if overrides:
            first = int(env.get("GIT_CONFIG_COUNT") or 0)
            for number, (key, value) in enumerate(overrides, first):
                env[f"GIT_CONFIG_KEY_{number}"] = key
                env[f"GIT_CONFIG_VALUE_{number}"] = value
            env["GIT_CONFIG_COUNT"] = str(first + len(overrides))
        command = [
            self._program,
            "--no-optional-locks",
            "--no-replace-objects",
            "-c",
            "core.quotePath=false",
            *args,
        ]
        try:
            return subprocess.run(
                command,
                cwd=self.root,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                env=env,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise GitError(f"git {args[0]} took too long") from None
        except OSError as error:
            raise GitError(f"can't run git: {error}") from None
