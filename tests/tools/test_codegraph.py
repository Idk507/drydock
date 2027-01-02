"""The code graph as an agent tool: built from the host copy by parsing, never by running it."""

from pathlib import Path

from drydock.core.messages import ToolCall, ToolResult
from drydock.core.tools import ToolRegistry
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
