"""Tests for drydock.tools.fs and drydock.tools.search, through the registry."""

import time
from pathlib import Path

import pytest

from drydock.core.messages import ToolCall, ToolResult
from drydock.core.tools import ToolRegistry
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox
from drydock.tools.fs import fs_tools
from drydock.tools.search import search_tools


@pytest.fixture
def registry(tmp_path: Path) -> ToolRegistry:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "auth.py").write_text(
        "import os\n\ndef login(user):\n    return user\n", encoding="utf-8"
    )
    (tmp_path / "README.md").write_text("Login docs\n", encoding="utf-8")
    (tmp_path / ".env").write_text("LOGIN=not-real\n", encoding="utf-8")
    sandbox = LocalUnsafeSandbox(tmp_path)
    return ToolRegistry([*fs_tools(sandbox), *search_tools(sandbox)])


async def run(registry: ToolRegistry, name: str, **arguments: object) -> ToolResult:
    return await registry.run(ToolCall(id="c", name=name, arguments=arguments))  # type: ignore[arg-type]


async def test_read_numbers_lines(registry: ToolRegistry) -> None:
    result = await run(registry, "fs.read", path="src/auth.py")

    assert not result.is_error
    assert "3\tdef login(user):" in result.content


async def test_read_a_range_says_how_to_continue(registry: ToolRegistry) -> None:
    result = await run(registry, "fs.read", path="src/auth.py", start_line=1, max_lines=2)

    assert "start_line=3" in result.content


async def test_read_past_the_end(registry: ToolRegistry) -> None:
    result = await run(registry, "fs.read", path="src/auth.py", start_line=99)

    assert "has 4 lines" in result.content


async def test_read_of_a_secret_is_an_error(registry: ToolRegistry) -> None:
    result = await run(registry, "fs.read", path=".env")

    assert result.is_error
    assert "secrets" in result.content
    assert "not-real" not in result.content


async def test_list_with_a_pattern(registry: ToolRegistry) -> None:
    assert (await run(registry, "fs.list", pattern="*.py")).content == "src/auth.py"
    assert ".env" not in (await run(registry, "fs.list")).content


async def test_grep_finds_definitions_and_skips_secrets(registry: ToolRegistry) -> None:
    result = await run(registry, "search.grep", pattern="login", ignore_case=True)

    assert "src/auth.py:3: def login(user):" in result.content
    assert "README.md:1:" in result.content
    assert "not-real" not in result.content


async def test_grep_caps_matches(registry: ToolRegistry) -> None:
    result = await run(registry, "search.grep", pattern=".", max_matches=2)

    assert result.content.count("\n") == 2
    assert "more matches" in result.content


async def test_grep_searches_a_bad_pattern_as_plain_text(registry: ToolRegistry) -> None:
    result = await run(registry, "search.grep", pattern="def login(")

    assert not result.is_error
    assert "src/auth.py:3: def login(user):" in result.content
    assert "searched as plain text" in result.content


async def test_a_catastrophic_pattern_is_stopped(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text(("a" * 400 + "!\n") * 3, encoding="utf-8")
    sandbox = LocalUnsafeSandbox(tmp_path)
    registry = ToolRegistry(search_tools(sandbox, budget_s=0.5))
    started = time.monotonic()

    result = await run(registry, "search.grep", pattern="(a|a?)+$")

    assert time.monotonic() - started < 10
    assert result.is_error or "no matches" in result.content


async def test_double_star_also_matches_root_files(registry: ToolRegistry) -> None:
    listed = (await run(registry, "fs.list", pattern="**/*.md")).content

    assert listed == "README.md"


async def test_long_files_keep_the_resume_note(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text(("x" * 100 + "\n") * 1000, encoding="utf-8")
    registry = ToolRegistry(fs_tools(LocalUnsafeSandbox(tmp_path)))

    result = await run(registry, "fs.read", path="big.txt")

    assert result.content.endswith("]") and "continue with start_line=" in result.content


async def test_keys_in_files_are_redacted_before_the_model_sees_them(tmp_path: Path) -> None:
    fake = "nvapi-" + "E" * 24  # built at runtime, and not a real key
    (tmp_path / "conf.py").write_text(f"KEY = '{fake}'\n", encoding="utf-8")
    registry = ToolRegistry(fs_tools(LocalUnsafeSandbox(tmp_path)))

    result = await run(registry, "fs.read", path="conf.py")

    assert fake not in result.content and "[redacted]" in result.content


async def test_grep_matches_past_the_display_limit(tmp_path: Path) -> None:
    (tmp_path / "wide.py").write_text("x" * 900 + " needle\n", encoding="utf-8")
    registry = ToolRegistry(search_tools(LocalUnsafeSandbox(tmp_path)))

    found = (await run(registry, "search.grep", pattern="needle$")).content

    assert found.startswith("wide.py:1: xxx") and len(found) < 600


async def test_a_partial_listing_says_so(tmp_path: Path) -> None:
    for name in ("a.py", "b.py", "c.py"):
        (tmp_path / name).write_text("x\n", encoding="utf-8")
    sandbox = LocalUnsafeSandbox(tmp_path, max_files=2)
    registry = ToolRegistry([*fs_tools(sandbox), *search_tools(sandbox)])

    listed = (await run(registry, "fs.list")).content
    missed = (await run(registry, "search.grep", pattern="nothing")).content

    assert "incomplete" in listed and "incomplete" in missed


@pytest.mark.parametrize("path", ["notes\n+++ b/setup.py", "a\rb", "a\x7fb"])
async def test_a_file_name_cannot_hold_control_characters(
    registry: ToolRegistry, path: str
) -> None:
    result = await run(registry, "fs.read", path=path)

    assert result.is_error and "relative to the repo root" in result.content


async def test_include_means_glob(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("needle\n", encoding="utf-8")
    (tmp_path / "a.txt").write_text("needle\n", encoding="utf-8")
    registry = ToolRegistry(search_tools(LocalUnsafeSandbox(tmp_path)))

    result = await run(registry, "search.grep", pattern="needle", include="*.py")

    assert result.content == "a.py:1: needle"


async def test_a_long_file_is_read_in_one_call(tmp_path: Path) -> None:
    (tmp_path / "long.py").write_text("x = 1\n" * 1500, encoding="utf-8")
    registry = ToolRegistry(fs_tools(LocalUnsafeSandbox(tmp_path)))

    result = await run(registry, "fs.read", path="long.py")

    assert "1500\tx = 1" in result.content and "more lines" not in result.content
