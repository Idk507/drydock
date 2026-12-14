"""Tests for scripts/check_secrets.py, in a throwaway git repo (no network, no real keys)."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_secrets.py"


def load_script():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("check_secrets", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    run(tmp_path, "init", "-q")
    run(tmp_path, "config", "user.email", "t@example.com")
    run(tmp_path, "config", "user.name", "t")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def commit(repo: Path, name: str, content: str) -> str:
    (repo / name).write_text(content, encoding="utf-8")
    run(repo, "add", "-f", name)
    run(repo, "commit", "-qm", "c")
    return run(repo, "rev-parse", "HEAD")


def test_a_clean_commit_passes(repo: Path) -> None:
    sha = commit(repo, "a.txt", "nothing secret here\n")

    assert load_script().findings_for(sha) == []


def test_a_key_shaped_string_is_reported_without_its_value(repo: Path) -> None:
    fake = "nvapi-" + "A" * 24  # built at runtime, and not a real key
    sha = commit(repo, "settings.txt", f"key={fake}\n")

    problems = load_script().findings_for(sha)

    assert problems == ["NVIDIA key in settings.txt"]
    assert fake not in "".join(problems)


def test_an_env_file_is_reported_but_the_template_is_not(repo: Path) -> None:
    commit(repo, ".env.example", "KEY=\n")
    sha = commit(repo, ".env", "KEY=\n")

    assert load_script().findings_for(sha) == ["env file in the push: .env"]


def test_tree_mode_scans_tracked_files(repo: Path) -> None:
    fake = "sk-ant-" + "B" * 24  # built at runtime, and not a real key
    commit(repo, "ok.txt", "fine\n")
    commit(repo, "leak.txt", f"{fake}\n")

    assert load_script().tree_findings() == ["Anthropic key in leak.txt"]


def test_project_prefixed_openai_keys_are_found(repo: Path) -> None:
    fake = "sk-proj-" + "C" * 40  # built at runtime, and not a real key
    sha = commit(repo, "k.txt", f"{fake}\n")

    assert load_script().findings_for(sha) == ["OpenAI-style key in k.txt"]


def test_range_scan_catches_a_key_added_then_removed(repo: Path) -> None:
    fake = "nvapi-" + "D" * 24  # built at runtime, and not a real key
    base = commit(repo, "a.txt", "ok\n")
    commit(repo, "b.txt", f"{fake}\n")
    commit(repo, "b.txt", "removed\n")

    assert load_script().tree_findings() == []  # gone from the final tree...
    assert load_script().scan_log(f"{base}..HEAD") == ["NVIDIA key in b.txt"]  # ...not history
