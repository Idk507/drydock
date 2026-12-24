"""Tests for scripts/install_global_hook.py, with a temporary HOME and global git config."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "install_global_hook.py"


def _hooks_can_run() -> bool:
    """False where the temporary folder is mounted noexec, as in Drydock's own sandbox."""
    if os.name == "nt":  # Git for Windows runs hooks through its shell
        return True
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / "probe"
        script.write_text("#!/bin/sh\n", encoding="utf-8")
        script.chmod(0o755)
        try:
            return subprocess.run([str(script)]).returncode == 0
        except PermissionError:
            return False


runs_hooks = pytest.mark.skipif(not _hooks_can_run(), reason="temporary folder is noexec")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home with space"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    return home


def git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)


def installer(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def make_repo(root: Path) -> Path:
    """A repository with a bare `origin` and none of this project's layout."""
    remote, work = root / "remote.git", root / "work"
    git(root, "init", "-q", "--bare", str(remote))
    git(root, "init", "-q", str(work))
    git(work, "config", "user.email", "t@example.com")
    git(work, "config", "user.name", "t")
    git(work, "remote", "add", "origin", str(remote))
    return work


def add_hook(work: Path, name: str, body: str) -> None:
    hook = work / ".git" / "hooks" / name
    hook.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8", newline="\n")
    hook.chmod(0o755)


def commit(work: Path, name: str, content: str) -> subprocess.CompletedProcess[str]:
    (work / name).write_text(content, encoding="utf-8")
    git(work, "add", name)
    return git(work, "commit", "-qm", "c")


@runs_hooks
def test_install_chains_the_repository_hooks(home: Path, tmp_path: Path) -> None:
    assert installer().returncode == 0
    work = make_repo(tmp_path)
    add_hook(work, "pre-commit", "echo ran > pre-commit.log")
    add_hook(work, "commit-msg", 'echo "$1" > commit-msg.log')
    add_hook(work, "pre-push", 'echo "$1" > args.log; cat > stdin.log')

    assert commit(work, "a.txt", "fine\n").returncode == 0
    pushed = git(work, "push", "-q", "origin", "HEAD:refs/heads/main")

    assert pushed.returncode == 0, pushed.stderr
    assert (work / "pre-commit.log").exists()
    assert "COMMIT_EDITMSG" in (work / "commit-msg.log").read_text()
    assert (work / "args.log").read_text().strip() == "origin"
    assert "refs/heads/main" in (work / "stdin.log").read_text()


@runs_hooks
def test_a_secret_stops_the_push_before_the_repository_hook(home: Path, tmp_path: Path) -> None:
    assert installer().returncode == 0
    work = make_repo(tmp_path)
    add_hook(work, "pre-push", "echo ran > ran.log")
    fake = "hunter" + "2222"
    commit(work, "db.yml", f"POSTGRES_PASSWORD: {fake}\n")

    pushed = git(work, "push", "origin", "HEAD:refs/heads/main")

    assert pushed.returncode != 0
    assert "db.yml" in pushed.stderr
    assert fake not in pushed.stdout + pushed.stderr
    assert not (work / "ran.log").exists()


@runs_hooks
def test_a_failing_repository_hook_still_fails(home: Path, tmp_path: Path) -> None:
    assert installer().returncode == 0
    work = make_repo(tmp_path)
    add_hook(work, "pre-commit", "exit 1")

    assert commit(work, "a.txt", "fine\n").returncode != 0


def test_another_global_hooks_path_is_not_replaced(home: Path) -> None:
    git(home, "config", "--global", "core.hooksPath", "/somewhere/else")

    assert installer().returncode == 1
    assert git(home, "config", "--global", "core.hooksPath").stdout.strip() == "/somewhere/else"
    assert installer("--uninstall").returncode == 0
    assert git(home, "config", "--global", "core.hooksPath").stdout.strip() == "/somewhere/else"


def test_uninstall_undoes_install(home: Path) -> None:
    assert installer().returncode == 0
    assert installer().returncode == 0  # running it again updates in place

    assert installer("--uninstall").returncode == 0

    assert git(home, "config", "--global", "core.hooksPath").returncode == 1
    assert not (home / ".config" / "git-secret-guard").exists()
