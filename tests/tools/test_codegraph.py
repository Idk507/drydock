"""The code graph as an agent tool: built from the host copy by parsing, never by running it."""

import asyncio
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from drydock.codegraph.scan import BuildStopped
from drydock.codegraph.store import CodeGraph
from drydock.core.messages import ToolCall, ToolResult
from drydock.core.tools import ToolRegistry
from drydock.core.trace import Tracer, read_trace
from drydock.sandbox.base import SandboxError
from drydock.sandbox.local_unsafe import LocalUnsafeSandbox
from drydock.tools.codegraph import code_graph


def repo(root: Path) -> Path:
    (root / "shop").mkdir()
    (root / "shop" / "__init__.py").write_bytes(b"")
    (root / "shop" / "cart.py").write_bytes(b"def total():\n    return 1\n")
    (root / "shop" / "app.py").write_bytes(
        b"from shop.cart import total\n\n\ndef checkout():\n    return total()\n"
    )
    (root / "setup.py").write_bytes(b"open('ran', 'w').close()\n")
    return root


async def ask(registry: ToolRegistry, relation: str, name: str) -> ToolResult:
    arguments = {"relation": relation, "name": name}
    return await registry.run(ToolCall(id="c", name="code.graph", arguments=arguments))


async def test_definitions_callers_and_imports(tmp_path: Path) -> None:
    root = repo(tmp_path)
    async with code_graph(root, LocalUnsafeSandbox(root), enabled=True) as tools:
        registry = ToolRegistry(tools)
        found = await ask(registry, "definitions", "total")
        callers = await ask(registry, "callers", "total")
        imports = await ask(registry, "imports", "shop/cart.py")
        nothing = await ask(registry, "callers", "checkout")

    assert "shop/cart.py:1: function total" in found.content
    assert "shop/app.py:4: checkout calls shop/cart.py::total (exact)" in callers.content
    assert "shop/app.py imports shop/cart.py (exact)" in imports.content
    assert "proves nothing" in nothing.content
    assert "incomplete" in tools[0].description
    assert not (root / "ran").exists()  # parsed, never executed


async def test_off_gives_no_tool(tmp_path: Path) -> None:
    root = repo(tmp_path)
    async with code_graph(root, LocalUnsafeSandbox(root), enabled=False) as tools:
        assert tools == []


async def test_files_the_sandbox_does_not_hold_are_not_shown(tmp_path: Path) -> None:
    (tmp_path / "host").mkdir()
    (tmp_path / "box").mkdir()
    root = repo(tmp_path / "host")
    (tmp_path / "box" / "shop").mkdir()
    (tmp_path / "box" / "shop" / "cart.py").write_bytes(b"def total():\n    return 1\n")

    async with code_graph(root, LocalUnsafeSandbox(tmp_path / "box"), enabled=True) as tools:
        callers = await ask(ToolRegistry(tools), "callers", "total")

    assert "app.py" not in callers.content


async def test_only_files_the_sandbox_holds_are_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = repo(tmp_path)
    (root / "runs").mkdir()
    (root / "runs" / "saved.py").write_bytes(b"def total():\n    return 2\n")
    opened: set[str] = set()
    real = Path.open

    def spy(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.suffix == ".py":
            opened.add(self.relative_to(root.resolve()).as_posix())
        return real(self, *args, **kwargs)

    sandbox = LocalUnsafeSandbox(root, exclude=[root / "runs"])
    held = set(await sandbox.list_files())
    monkeypatch.setattr(Path, "open", spy)
    async with code_graph(root, sandbox, enabled=True) as tools:
        assert tools

    assert opened and opened <= held
    assert "runs/saved.py" not in opened


async def test_a_sandbox_that_cannot_list_gives_no_tool(tmp_path: Path) -> None:
    class Broken(LocalUnsafeSandbox):
        async def list_files(self) -> Sequence[str]:
            raise SandboxError("too many files to list")

    root = repo(tmp_path)
    trace = tmp_path / "trace.jsonl"
    async with code_graph(root, Broken(root), enabled=True, tracer=Tracer(trace)) as tools:
        assert tools == []

    assert [e["kind"] for e in read_trace(trace)] == ["code_graph_failed"]


async def test_cancelling_stops_the_build_and_waits_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, ended = threading.Event(), threading.Event()

    def slow(self: CodeGraph, root: Path, only: object, stopped: Callable[[], bool]) -> None:
        started.set()
        deadline = time.monotonic() + 10
        while not stopped() and time.monotonic() < deadline:
            time.sleep(0.01)
        ended.set()
        raise BuildStopped

    monkeypatch.setattr(CodeGraph, "build", slow)
    root = repo(tmp_path)

    async def enter() -> None:
        async with code_graph(root, LocalUnsafeSandbox(root), enabled=True):
            pass

    task = asyncio.create_task(enter())
    await asyncio.to_thread(started.wait, 5)
    began = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert ended.is_set() and time.monotonic() - began < 5


def test_a_stopped_build_raises(tmp_path: Path) -> None:
    with CodeGraph(":memory:") as graph, pytest.raises(BuildStopped):
        graph.build(repo(tmp_path), stopped=lambda: True)
