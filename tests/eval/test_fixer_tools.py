"""The fixer's writing tools: a small edit keeps the rest of the file."""

import asyncio
from pathlib import Path

from drydock.agents.fixer import writing_tools
from drydock.core.messages import ToolCall, ToolResult
from drydock.core.tools import ToolRegistry
from drydock.pipelines.verify import _like

from .test_end_to_end import HostSandbox

MODULE = "".join(f"def f{n}():\r\n    return {n}\r\n\r\n" for n in range(100))


def tools(tmp_path: Path) -> tuple[ToolRegistry, dict[str, str]]:
    source, scratch = tmp_path / "source", tmp_path / "scratch"
    source.mkdir()
    scratch.mkdir()
    (source / "app.py").write_bytes(MODULE.encode("utf-8"))
    (source / "conftest.py").write_bytes(b"x = 1\n")
    sandbox = HostSandbox(source, scratch)
    changes: dict[str, str] = {}
    return ToolRegistry(writing_tools(sandbox, changes)), changes


async def run(registry: ToolRegistry, name: str, **arguments: str) -> ToolResult:
    return await registry.run(ToolCall(id="c", name=name, arguments=dict(arguments)))


async def test_edits_change_one_place_and_build_on_each_other(tmp_path: Path) -> None:
    registry, changes = tools(tmp_path)

    first = await run(registry, "fs.edit", path="app.py", old="return 7\n", new="return 70\n")
    second = await run(registry, "fs.edit", path="app.py", old="return 8\n", new="return 80\n")

    assert not first.is_error and not second.is_error, (first, second)
    expected = MODULE.replace("\r\n", "\n")
    expected = expected.replace("return 7\n", "return 70\n").replace("return 8\n", "return 80\n")
    assert changes == {"app.py": expected}


async def test_text_that_is_missing_or_repeated_changes_nothing(tmp_path: Path) -> None:
    registry, changes = tools(tmp_path)

    missing = await run(registry, "fs.edit", path="app.py", old="return 500", new="x")
    repeated = await run(registry, "fs.edit", path="app.py", old="    return ", new="x")

    assert missing.is_error and "not found" in missing.content
    assert repeated.is_error and "100 places" in repeated.content
    assert changes == {}


async def test_an_edit_cannot_touch_test_configuration(tmp_path: Path) -> None:
    registry, changes = tools(tmp_path)

    result = await run(registry, "fs.edit", path="conftest.py", old="1", new="2")

    assert result.is_error and changes == {}


async def test_a_write_that_drops_most_of_a_file_is_refused(tmp_path: Path) -> None:
    registry, changes = tools(tmp_path)

    result = await run(registry, "fs.write", path="app.py", content="def f7():\n    return 70\n")

    assert result.is_error and "fs.edit" in result.content
    assert changes == {}


async def test_new_files_are_still_written(tmp_path: Path) -> None:
    registry, changes = tools(tmp_path)

    result = await run(registry, "fs.write", path="helper.py", content="y = 1\n")

    assert not result.is_error and changes == {"helper.py": "y = 1\n"}


async def test_two_edits_in_one_turn_both_land(tmp_path: Path) -> None:
    registry, changes = tools(tmp_path)

    await asyncio.gather(
        run(registry, "fs.edit", path="app.py", old="return 7\n", new="return 70\n"),
        run(registry, "fs.edit", path="app.py", old="return 8\n", new="return 80\n"),
    )

    assert "return 70\n" in changes["app.py"] and "return 80\n" in changes["app.py"]


async def test_an_edit_sees_what_a_command_changed(tmp_path: Path) -> None:
    registry, changes = tools(tmp_path)
    await run(registry, "fs.edit", path="app.py", old="return 7\n", new="return 70\n")
    workspace = next((tmp_path / "scratch").iterdir()) / "app.py"
    workspace.write_bytes(workspace.read_bytes().replace(b"return 8\n", b"return 800\n"))

    result = await run(registry, "fs.edit", path="app.py", old="return 800\n", new="return 8\n")

    assert not result.is_error and "return 70\n" in changes["app.py"], result


async def test_mixed_line_endings_are_left_alone(tmp_path: Path) -> None:
    registry, changes = tools(tmp_path)
    workspace = next((tmp_path / "scratch").iterdir()) / "app.py"
    workspace.write_bytes(b"a = 1\nb = 2\r\nc = 3\n")

    await run(registry, "fs.edit", path="app.py", old="c = 3", new="c = 4")

    assert changes["app.py"] == "a = 1\nb = 2\r\nc = 4\n"
    assert _like("a = 1\nb = 2\r\nc = 3\n", changes["app.py"]) == changes["app.py"]


async def test_overlapping_matches_are_ambiguous(tmp_path: Path) -> None:
    registry, changes = tools(tmp_path)
    workspace = next((tmp_path / "scratch").iterdir()) / "app.py"
    workspace.write_bytes(b"end()\n" * 3)

    result = await run(registry, "fs.edit", path="app.py", old="end()\nend()\n", new="x\n")

    assert result.is_error and changes == {}
