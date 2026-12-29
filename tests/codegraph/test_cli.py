from pathlib import Path

import pytest
from typer.testing import CliRunner

from drydock.cli import app

runner = CliRunner()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)  # no `.env` here
    monkeypatch.setenv("DRYDOCK_RUNS_DIR", str(tmp_path / "runs"))
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("def f():\n    pass\n\ndef g():\n    f()\n", encoding="utf-8")
    return root


def test_build_and_query(repo: Path) -> None:
    built = runner.invoke(app, ["graph", "build", "--repo", str(repo)])
    assert built.exit_code == 0, built.output
    assert "1 files" in built.output
    for what, name, expected in (
        ("find", "f", "a.py:1"),
        ("callers", "f", "[exact]"),
        ("tests-for", "f", "Nothing found"),
        ("related", "a.py", "Nothing found"),
    ):
        result = runner.invoke(app, ["graph", "query", what, name, "--repo", str(repo)])
        assert result.exit_code == 0, result.output
        assert expected in result.output


def test_bad_input_is_an_error(repo: Path) -> None:
    assert runner.invoke(app, ["graph", "build", "--repo", str(repo / "no")]).exit_code == 2
    args = ["graph", "query", "eat", "f", "--repo", str(repo)]
    assert runner.invoke(app, args).exit_code == 2


def test_names_the_console_cannot_show_do_not_crash(repo: Path) -> None:
    (repo / "b.py").write_text("def \u4e2d():\n    pass\n", encoding="utf-8")
    result = CliRunner(charset="cp1252").invoke(
        app, ["graph", "query", "find", "b.py", "--repo", str(repo)]
    )
    assert result.exit_code == 0, result.exception
    result = CliRunner(charset="cp1252").invoke(
        app, ["graph", "query", "related", "b.py", "--repo", str(repo)]
    )
    assert result.exit_code == 0, result.exception
    (repo / "c.py").write_text("from b import \u4e2d\n\u4e2d()\n", encoding="utf-8")
    result = CliRunner(charset="cp1252").invoke(
        app, ["graph", "query", "callers", "\u4e2d", "--repo", str(repo)]
    )
    assert result.exit_code == 0, result.exception
    assert "c.py" in result.stdout
