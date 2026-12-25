"""Reading the user's checkout must not run programs the repository's own config names."""

import shutil
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path

import pytest

from drydock.integrations.local_git import Checkout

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
