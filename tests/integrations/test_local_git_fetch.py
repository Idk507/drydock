"""Fetching a PR head: the content is untrusted and the user's checkout is not touched."""

import base64
import shutil
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from drydock.integrations import local_git
from drydock.integrations.local_git import GitError, pull_head_archive

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")

TOKEN = "test-token-not-real"  # secret-scan: allow


def git(repo: Path, *args: str) -> str:
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
    done = subprocess.run(command, cwd=repo, check=True, capture_output=True)
    return done.stdout.decode().strip()


def pull_request(tmp_path: Path, files: dict[str, bytes]) -> tuple[str, str]:
    """A bare repository holding one pull request, #7. Returns its path and head commit."""
    source, bare = tmp_path / "source", tmp_path / "remote.git"
    source.mkdir()
    git(source, "init", "-q", "-b", "main")
    git(source, "config", "core.autocrlf", "false")
    (source / "a.txt").write_bytes(b"one\n")
    git(source, "add", "-A")
    git(source, "commit", "-qm", "one")
    # Attributes go in last, so they don't convert or reject the files as they are added.
    for name, data in sorted(files.items(), key=lambda item: item[0] == ".gitattributes"):
        (source / name).write_bytes(data)
        git(source, "add", "--", name)
        git(source, "commit", "-qm", name)
    head = git(source, "rev-parse", "HEAD")
    git(tmp_path, "clone", "-q", "--bare", source.as_posix(), bare.as_posix())
    git(bare, "update-ref", "refs/pull/7/head", head)
    return bare.as_posix(), head


def contents(archive: bytes) -> dict[str, bytes]:
    out = {}
    with tarfile.open(fileobj=BytesIO(archive), mode="r:gz") as packed:
        for member in packed:
            if member.isfile():
                source = packed.extractfile(member)
                assert source is not None
                out[member.name.removeprefix("repo/")] = source.read()
    return out


def test_the_archive_is_the_head_exactly_and_runs_nothing_the_pr_selects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attributes = (
        b"hidden.py export-ignore\n"
        b"v.txt export-subst\n"
        b"f.txt filter=evil\n"
        b"e.txt text eol=crlf ident\n"
        b"w.txt working-tree-encoding=UTF-16\n"
    )
    url, head = pull_request(
        tmp_path,
        {
            ".gitattributes": attributes,
            "hidden.py": b"import os\n",
            "v.txt": b"$Format:%H$\n",
            "f.txt": b"f\n",
            "e.txt": b"$Id$\n",
            "w.txt": b"w\n",
        },
    )
    # A filter the user has set up for themselves, which the PR's attributes ask for.
    ran = tmp_path / "ran-smudge"
    settings = tmp_path / "gitconfig"
    git(
        tmp_path,
        "config",
        "--file",
        settings.as_posix(),
        "filter.evil.smudge",
        f"touch '{ran.as_posix()}'; cat",
    )
    git(tmp_path, "config", "--file", settings.as_posix(), "core.autocrlf", "true")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(settings))

    got = contents(pull_head_archive(url, 7, head))

    assert not ran.exists()
    assert got["hidden.py"] == b"import os\n"
    assert got["v.txt"] == b"$Format:%H$\n"
    assert got["f.txt"] == b"f\n"
    assert got["e.txt"] == b"$Id$\n"
    assert got["w.txt"] == b"w\n"


def test_a_head_that_unpacks_huge_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A few hundred bytes to fetch, far more to archive: one blob under many names does this.
    url, head = pull_request(tmp_path, {"zeros.bin": bytes(3_000_000)})
    monkeypatch.setattr(local_git, "MAX_TAR_BYTES", 1_000_000, raising=False)

    with pytest.raises(GitError, match="too large"):
        pull_head_archive(url, 7, head)


def test_trace2_settings_of_the_user_record_nothing_of_the_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Trace2 can write settings and variables to a file, the token header among them.
    url, head = pull_request(tmp_path, {"b.txt": b"b\n"})
    settings, log = tmp_path / "gitconfig", tmp_path / "trace2.log"
    for name in ("normalTarget", "eventTarget", "perfTarget"):
        git(tmp_path, "config", "--file", settings.as_posix(), f"trace2.{name}", log.as_posix())
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(settings))

    pull_head_archive(url, 7, head)

    assert not log.exists()


def test_an_inherited_git_dir_is_not_written_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, head = pull_request(tmp_path, {"b.txt": b"b\n"})
    mine = tmp_path / "mine"
    mine.mkdir()
    git(mine, "init", "-q", "-b", "main")
    before = sorted(p.relative_to(mine) for p in mine.rglob("*"))
    monkeypatch.setenv("GIT_DIR", str(mine / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(mine))

    got = contents(pull_head_archive(url, 7, head))

    monkeypatch.delenv("GIT_DIR")
    monkeypatch.delenv("GIT_WORK_TREE")
    assert got["b.txt"] == b"b\n"
    assert sorted(p.relative_to(mine) for p in mine.rglob("*")) == before


def test_a_head_that_moved_is_refused(tmp_path: Path) -> None:
    url, _ = pull_request(tmp_path, {"b.txt": b"b\n"})

    with pytest.raises(GitError, match="moved"):
        pull_head_archive(url, 7, "0" * 40)


def test_the_token_is_only_in_the_environment_and_never_in_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded = base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()
    real = subprocess.run
    calls: list[tuple[list[str], dict[str, str]]] = []

    def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[bytes]:
        calls.append((command, options["env"]))
        if "fetch" not in command:
            return real(command, **options)
        leak = f"fatal: {TOKEN} Authorization: Basic {encoded}".encode()
        return subprocess.CompletedProcess(command, 128, b"", leak)

    monkeypatch.setattr(local_git.subprocess, "run", run)
    monkeypatch.setenv("GIT_TRACE_CURL", "1")
    monkeypatch.setenv("GIT_TRACE_REDACT", "0")

    with pytest.raises(GitError) as error:
        pull_head_archive("https://github.com/o/r.git", 7, "0" * 40, TOKEN)

    assert TOKEN not in str(error.value) and encoded not in str(error.value)
    (command, env) = next(c for c in calls if "fetch" in c[0])
    assert not any(TOKEN in part or encoded in part for part in command)
    assert all(value == "0" for name, value in env.items() if name.startswith("GIT_TRACE"))
    assert env["GIT_ALLOW_PROTOCOL"] == "https:ssh"
    keys = {env[k]: env[k.replace("KEY", "VALUE")] for k in env if k.startswith("GIT_CONFIG_KEY_")}
    assert keys["http.https://github.com/.extraHeader"] == f"Authorization: Basic {encoded}"
    assert keys["credential.helper"] == ""
    # git sends the extra header on to wherever a redirect points.
    assert keys["http.followRedirects"] == "false"
