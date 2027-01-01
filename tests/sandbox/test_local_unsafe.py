"""Tests for drydock.sandbox (LocalUnsafe and the secret-path rules)."""

import sys
from pathlib import Path

import pytest

from drydock.sandbox.base import SandboxError, is_secret_path
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "src" / "app.py").write_text("def main():\n    pass\n", encoding="utf-8")
    (root / ".env").write_text("KEY=not-a-real-value\n", encoding="utf-8")
    (root / ".env.example").write_text("KEY=\n", encoding="utf-8")
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (root / "blob.bin").write_bytes(b"\0\1\2")
    (tmp_path / "outside.txt").write_text("outside\n", encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("path", "secret"),
    [
        (".env", True),
        ("a/.ENV", True),
        (".env.local", True),
        ("prod.env", True),
        ("certs/server.pem", True),
        (".env.example", False),
        ("src/env.py", False),
    ],
)
def test_secret_paths(path: str, secret: bool) -> None:
    assert is_secret_path(path) is secret


async def test_reads_a_file(repo: Path) -> None:
    assert "def main" in await LocalUnsafeSandbox(repo).read_text("src/app.py")


async def test_backslashes_work_too(repo: Path) -> None:
    assert "def main" in await LocalUnsafeSandbox(repo).read_text("src\\app.py")


@pytest.mark.parametrize(
    "path",
    [
        "../outside.txt",
        "src/../../outside.txt",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "",
        ".env",
        ".ENV",
        ".env.",
        ".env ",
        ".env::$DATA",
        "src/../.env",
        ".git/config",
        "blob.bin",
        "nope.py",
    ],
)
async def test_refused_reads(repo: Path, path: str) -> None:
    with pytest.raises(SandboxError):
        await LocalUnsafeSandbox(repo).read_text(path)


async def test_listing_hides_secrets_and_internal_folders(repo: Path) -> None:
    files = await LocalUnsafeSandbox(repo).list_files()

    assert list(files) == [".env.example", "blob.bin", "src/app.py"]


async def test_size_limit(repo: Path) -> None:
    with pytest.raises(SandboxError, match="larger"):
        await LocalUnsafeSandbox(repo, max_file_bytes=5).read_text("src/app.py")


async def test_a_link_that_leaves_the_repo_is_refused(repo: Path) -> None:
    link = repo / "link.txt"
    try:
        link.symlink_to(repo.parent / "outside.txt")
    except OSError:
        pytest.skip("symlinks need privileges on this machine")

    sandbox = LocalUnsafeSandbox(repo)

    assert "link.txt" not in await sandbox.list_files()
    with pytest.raises(SandboxError, match="leaves the repo"):
        await sandbox.read_text("link.txt")


def test_root_must_be_a_directory(tmp_path: Path) -> None:
    with pytest.raises(SandboxError):
        LocalUnsafeSandbox(tmp_path / "missing")


@pytest.mark.parametrize(
    "name",
    [
        ".git-credentials",
        ".envrc",
        ".env-local",
        "credentials.json",
        "secrets.json",
        "id_ecdsa",
        "key.ppk",
        "infra/terraform.tfstate",
        "prod.tfvars",
        "app.keystore",
    ],
)
def test_more_secret_files_are_refused(name: str) -> None:
    assert is_secret_path(name)


def _junction(link: Path, target: Path) -> None:
    if sys.platform != "win32":
        pytest.skip("junctions are a Windows feature")
    import _winapi

    _winapi.CreateJunction(str(target), str(link))


async def test_junctions_are_not_walked(repo: Path) -> None:
    (repo.parent / "far").mkdir()
    (repo.parent / "far" / "x.txt").write_text("x", encoding="utf-8")
    _junction(repo / "ext", repo.parent / "far")
    _junction(repo / "loop", repo)
    sandbox = LocalUnsafeSandbox(repo)

    assert list(await sandbox.list_files()) == [".env.example", "blob.bin", "src/app.py"]
    with pytest.raises(SandboxError, match="leaves the repo"):
        await sandbox.read_text("ext/x.txt")


async def test_excluded_folders_are_invisible(repo: Path) -> None:
    (repo / "runs").mkdir()
    (repo / "runs" / "trace.jsonl").write_text("{}", encoding="utf-8")
    sandbox = LocalUnsafeSandbox(repo, exclude=[repo / "runs"])

    assert "runs/trace.jsonl" not in await sandbox.list_files()
    with pytest.raises(SandboxError, match="excluded"):
        await sandbox.read_text("runs/trace.jsonl")


async def test_a_link_to_a_folder_is_not_listed_as_a_file(repo: Path) -> None:
    try:
        (repo / "linked").symlink_to(repo / "src", target_is_directory=True)
    except OSError:
        pytest.skip("creating symlinks needs developer mode on Windows")

    assert "linked" not in await LocalUnsafeSandbox(repo).list_files()


# Built at runtime, so the repository's own secret check sees no key here.
_BODY = "Ab3dE6gH9jK2mN5pQ8sT1vW4"
_KEY = "sk-ant-" + _BODY
_DASHES = "-" * 5
_PEM_HEAD = f"{_DASHES}BEGIN RSA PRIVATE KEY{_DASHES}"
_PEM = f"{_PEM_HEAD}\n{_BODY * 3}\n{_DASHES}END RSA PRIVATE KEY{_DASHES}\n"


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("settings.ini", f"api = {_KEY}\n"),
        ("notes/deploy.txt", _PEM),
        ("service.json", '{"pem": "' + _PEM.replace("\n", "\\n") + '"}'),
    ],
)
async def test_a_file_holding_a_credential_is_withheld_and_named(
    repo: Path, caplog: pytest.LogCaptureFixture, name: str, content: str
) -> None:
    (repo / name).parent.mkdir(exist_ok=True)
    (repo / name).write_text(content, encoding="utf-8")
    sandbox = LocalUnsafeSandbox(repo)

    assert name not in await sandbox.list_files()
    with pytest.raises(SandboxError, match="may hold secrets"):
        await sandbox.read_text(name)
    assert name in caplog.text
    assert _BODY not in caplog.text


@pytest.mark.parametrize(
    ("name", "content"),
    [
        # Code is never withheld: tests would fail to import it, and redaction covers it.
        ("src/client.py", f'KEY = "{_KEY}"\n'),
        # Obvious fakes, and text that only looks like a key.
        ("fixtures/a.json", '{"key": "' + "sk-ant-" + "B" * 24 + '"}'),
        ("fixtures/b.yml", "key: " + "nvapi-" + "x" * 20),
        ("fixtures/c.txt", "AKIA" + "IOSFODNN7" + "EXAMPLE"),
        ("spinner.css", ".sk-chase-dot-before-animation { }"),
        ("docs.txt", f"the file starts with {_PEM_HEAD}\n"),
    ],
)
async def test_code_and_obvious_fakes_are_still_copied(repo: Path, name: str, content: str) -> None:
    (repo / name).parent.mkdir(exist_ok=True)
    (repo / name).write_text(content, encoding="utf-8")

    assert name in await LocalUnsafeSandbox(repo).list_files()


async def test_only_the_start_of_a_large_file_is_checked(repo: Path) -> None:
    (repo / "big.log").write_text("." * 1_000_000 + f" {_KEY}\n", encoding="utf-8")

    assert "big.log" in await LocalUnsafeSandbox(repo).list_files()


@pytest.mark.parametrize(
    ("name", "content", "copied"),
    [
        # A key of lower-case letters alone is still a key; a long CSS class is not.
        ("a.yml", "token: " + "ghp_" + "qjzkvmwxptrhbnsdlfgc" + "yaeo", False),
        ("spin.css", ".sk-folding-cube-before-animation { }", True),
        # Sources a Python package may need to build.
        ("ext.pyx", f'KEY = "{_KEY}"\n', True),
        ("native.c", f'char *key = "{_KEY}";\n', True),
    ],
)
async def test_which_files_are_withheld(repo: Path, name: str, content: str, copied: bool) -> None:
    (repo / name).write_text(content, encoding="utf-8")

    assert (name in await LocalUnsafeSandbox(repo).list_files()) is copied
