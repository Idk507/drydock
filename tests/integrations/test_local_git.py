"""Reading the user's checkout must not run programs the repository's own config names."""

import os
import shutil
import subprocess
import sys
import tarfile
from io import BytesIO
from pathlib import Path

import pytest

from drydock.integrations import local_git
from drydock.integrations.local_git import Checkout, GitError

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def git(repo: Path, *args: str) -> None:
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
    subprocess.run(command, cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "core.autocrlf", "false")
    (root / "a.txt").write_bytes(b"one\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "one")
    git(root, "switch", "-qc", "feature")
    (root / "a.txt").write_bytes(b"two\n")
    git(root, "commit", "-qam", "two")
    return root


def read_everything(root: Path) -> None:
    checkout = Checkout(root)
    checkout.dirty()
    checkout.archive(checkout.commit("HEAD"))
    checkout.diff("main", "HEAD")
    checkout.patches("main", "HEAD")
    checkout.touched("main", "HEAD")
    checkout.messages("main", "HEAD")


def make_stale(root: Path) -> None:
    (root / "a.txt").write_bytes(b"six\n")  # same size, so `status` has to read it again


def test_fsmonitor_from_the_repository_is_not_run(repo: Path) -> None:
    git(repo, "config", "core.fsmonitor", "touch ran-fsmonitor;")

    read_everything(repo)

    assert not (repo / "ran-fsmonitor").exists()


@pytest.mark.parametrize("name", ["evil", "a=b.c"])
def test_filters_from_the_repository_are_not_run(repo: Path, name: str) -> None:
    (repo / ".git" / "info" / "attributes").write_text(f"*.txt filter={name}\n")
    git(repo, "config", f"filter.{name}.clean", "touch ran-clean; cat")
    git(repo, "config", f"filter.{name}.smudge", "touch ran-smudge; cat")
    git(repo, "config", f"filter.{name}.required", "true")
    make_stale(repo)

    read_everything(repo)

    assert not (repo / "ran-clean").exists()
    assert not (repo / "ran-smudge").exists()


def test_a_filter_process_from_the_repository_is_not_run(repo: Path) -> None:
    (repo / ".git" / "info" / "attributes").write_text("*.txt filter=evil\n")
    git(repo, "config", "filter.evil.process", "touch ran-process;")
    make_stale(repo)

    read_everything(repo)

    assert not (repo / "ran-process").exists()


def test_signature_checks_and_archive_commands_are_not_run(repo: Path) -> None:
    git(repo, "config", "log.showSignature", "true")
    git(repo, "config", "gpg.program", "./gpg-not-there")
    git(repo, "config", "tar.tar.gz.command", "touch ran-tar; cat")

    checkout = Checkout(repo)
    packed = checkout.archive(checkout.commit("HEAD"))

    assert not (repo / "ran-tar").exists()
    with tarfile.open(fileobj=BytesIO(packed), mode="r:gz") as archive:
        assert "repo/a.txt" in archive.getnames()
    assert checkout.subjects("main", "HEAD") == ("two",)


def output(repo: Path, *args: str, data: bytes | None = None) -> str:
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
    done = subprocess.run(command, cwd=repo, check=True, capture_output=True, input=data)
    return done.stdout.decode().strip()


def marker(repo: Path, name: str) -> str:
    """A shell command that leaves a file behind, wherever it is run from."""
    return f"touch '{(repo.parent / name).as_posix()}'"


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows searches the current folder")
def test_a_git_exe_in_the_checkout_is_not_run(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    system = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
    shutil.copy(system / "whoami.exe", repo / "git.exe")
    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)
    monkeypatch.chdir(repo)

    assert Checkout(Path()).branch() == "feature"


@pytest.mark.parametrize("lazy_variable", [True, False], ids=["new git", "old git"])
@pytest.mark.parametrize("how", ["uploadpack", "ssh", "ext"])
def test_a_partial_clone_fetches_nothing(
    repo: Path, how: str, lazy_variable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not lazy_variable:  # git before GIT_NO_LAZY_FETCH ignores it
        monkeypatch.setattr(local_git, "_NO_FETCH", {"GIT_ALLOW_PROTOCOL": "none"})
    ran = repo.parent / "ran-fetch"
    settings = {
        "uploadpack": {
            "remote.origin.url": repo.as_posix(),
            "remote.origin.uploadpack": marker(repo, "ran-fetch") + "; git-upload-pack",
        },
        "ssh": {
            "remote.origin.url": "git@example.invalid:a/b.git",
            "core.sshCommand": marker(repo, "ran-fetch") + "; false",
        },
        "ext": {
            "remote.origin.url": f"ext::sh -c touch% {ran.as_posix()}",
            "protocol.ext.allow": "always",
        },
    }[how]
    settings |= {
        "core.repositoryformatversion": "1",
        "extensions.partialClone": "origin",
        "remote.origin.promisor": "true",
    }
    for key, value in settings.items():
        git(repo, "config", key, value)
    blob = output(repo, "rev-parse", "HEAD:a.txt")
    loose = repo / ".git" / "objects" / blob[:2] / blob[2:]
    loose.chmod(0o666)
    loose.unlink()
    checkout = Checkout(repo)

    for read in (
        lambda: checkout.diff("main", "HEAD"),
        lambda: checkout.patches("main", "HEAD"),
        lambda: checkout.archive(checkout.commit("HEAD")),
    ):
        with pytest.raises(GitError, match="git fetch"):
            read()

    assert not ran.exists()


def test_a_submodules_diff_program_is_not_run(repo: Path, tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    git(source, "init", "-q")
    (source / "s.txt").write_bytes(b"one\n")
    git(source, "add", "-A")
    git(source, "commit", "-qm", "one")
    allow = ("-c", "protocol.file.allow=always")
    git(repo, *allow, "submodule", "add", "-q", source.as_posix(), "sub")
    git(repo, "commit", "-qm", "sub")
    git(repo, "branch", "-f", "main", "HEAD")
    (repo / "sub" / "s.txt").write_bytes(b"two\n")
    git(repo / "sub", "commit", "-qam", "two")
    git(repo, "commit", "-qam", "bump")
    git(repo, "config", "diff.submodule", "diff")
    git(repo / "sub", "config", "diff.external", marker(repo, "ran-diff") + "; :")

    read_everything(repo)

    assert not (tmp_path / "ran-diff").exists()


@pytest.mark.parametrize("key", ["gpg.program", "gpg.openpgp.program"])
def test_export_subst_runs_no_signature_program(repo: Path, key: str) -> None:
    (repo / "v").write_bytes(b"$Format:%G?$\n")
    (repo / ".gitattributes").write_bytes(b"v export-subst\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "subst")
    head, message = output(repo, "cat-file", "commit", "HEAD").split("\n\n", 1)
    signed = (
        f"{head}\ngpgsig -----BEGIN PGP SIGNATURE-----\n \n abc\n"
        f" -----END PGP SIGNATURE-----\n\n{message}\n"
    )
    commit = output(repo, "hash-object", "-t", "commit", "-w", "--stdin", data=signed.encode())
    program = repo.parent / "gpg.sh"
    program.write_bytes(f"#!/bin/sh\n{marker(repo, 'ran-gpg')}\n".encode())
    program.chmod(0o755)
    git(repo, "config", key, program.as_posix())

    Checkout(repo).archive(commit)

    assert not (repo.parent / "ran-gpg").exists()


def test_the_stand_in_for_gpg_is_not_looked_up_on_path() -> None:
    # With "." on PATH a bare name could be a file the repository holds.
    programs = [Path(value) for key, value in local_git._NO_PROGRAMS if key.startswith("gpg.")]
    assert len(programs) == 4
    assert all(p.is_absolute() and not p.exists() for p in programs)


def test_a_filter_name_that_is_not_utf8_stops_the_read(repo: Path) -> None:
    (repo / ".git" / "info" / "attributes").write_bytes(b"*.txt filter=\xff\n")
    with (repo / ".git" / "config").open("ab") as config:
        clean = marker(repo, "ran-clean").encode()
        config.write(b'[filter "\xff"]\n\tclean = "' + clean + b'; cat"\n')
    make_stale(repo)

    with pytest.raises(GitError, match="UTF-8"):
        Checkout(repo).dirty()

    assert not (repo.parent / "ran-clean").exists()
