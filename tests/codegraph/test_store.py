import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from drydock.codegraph.models import Link
from drydock.codegraph.store import CodeGraph

FILES = {
    "src/shop/__init__.py": "from .cart import Cart\n",
    "src/shop/base.py": "class Base:\n    def validate(self):\n        pass\n",
    "src/shop/cart.py": (
        "from shop.base import Base\n"
        "from .money import total\n"
        "class Cart(Base):\n"
        "    def checkout(self):\n"
        "        self.validate()\n"
        "        return total([])\n"
    ),
    "src/shop/money.py": "def total(items):\n    return sum(items)\n",
    "src/shop/report.py": "def show(thing):\n    thing.checkout()\n",
    "tests/test_cart.py": (
        "from shop import Cart\n\ndef test_checkout():\n    Cart().checkout()\n"
    ),
}


def write(root: Path, files: dict[str, str]) -> None:
    for path, text in files.items():
        target = root.joinpath(*path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    write(root, FILES)
    return root


@pytest.fixture
def graph(tmp_path: Path, repo: Path) -> Iterator[CodeGraph]:
    with CodeGraph(tmp_path / "db" / "graph.db") as built:
        built.build(repo)
        yield built


def edges(links: list[Link]) -> set[tuple[str, str, str]]:
    return {(link.src.label, link.dst.label, link.confidence) for link in links}


def test_find(graph: CodeGraph) -> None:
    assert [(s.kind, s.label) for s in graph.find("total")] == [
        ("function", "src/shop/money.py::total")
    ]
    assert [s.label for s in graph.find("Cart.checkout")] == ["src/shop/cart.py::Cart.checkout"]
    assert [s.label for s in graph.find("shop.cart.Cart")] == ["src/shop/cart.py::Cart"]
    assert graph.find("nothing") == []


def test_callers_mark_exact_and_guess(graph: CodeGraph) -> None:
    assert edges(graph.callers("total")) == {
        ("src/shop/cart.py::Cart.checkout", "src/shop/money.py::total", "exact")
    }
    # inherited through `self`
    assert edges(graph.callers("validate")) == {
        ("src/shop/cart.py::Cart.checkout", "src/shop/base.py::Base.validate", "exact")
    }
    # the type of `thing` is unknown: matched by name only
    assert (
        "src/shop/report.py::show",
        "src/shop/cart.py::Cart.checkout",
        "guess",
    ) in edges(graph.callers("Cart.checkout"))


def test_re_exported_names_resolve(graph: CodeGraph) -> None:
    assert (
        "tests/test_cart.py::test_checkout",
        "src/shop/cart.py::Cart",
        "exact",
    ) in edges(graph.callers("Cart"))


def test_related_lists_imports_both_ways(graph: CodeGraph) -> None:
    found = {
        (link.kind, link.src.path, link.dst.path) for link in graph.related("src/shop/cart.py")
    }
    assert ("imports", "src/shop/cart.py", "src/shop/money.py") in found
    assert ("imports", "src/shop/__init__.py", "src/shop/cart.py") in found
    assert ("inherits", "src/shop/cart.py", "src/shop/base.py") in found
    assert ("tests", "tests/test_cart.py", "src/shop/cart.py") in found


def test_tests_for_reaches_through_calls(graph: CodeGraph) -> None:
    for name in ("total", "Cart", "Cart.checkout"):
        assert [link.src.label for link in graph.tests_for(name)] == [
            "tests/test_cart.py::test_checkout"
        ], name


def test_contains_links(graph: CodeGraph) -> None:
    contains = edges([link for link in graph.links() if link.kind == "contains"])
    assert ("src/shop/cart.py", "src/shop/cart.py::Cart", "exact") in contains
    assert ("src/shop/cart.py::Cart", "src/shop/cart.py::Cart.checkout", "exact") in contains


def test_a_local_name_is_not_taken_for_the_module_function(tmp_path: Path) -> None:
    write(tmp_path / "r", {"a.py": "def run():\n    pass\n\ndef use(run):\n    run()\n"})
    with CodeGraph(":memory:") as graph:
        graph.build(tmp_path / "r")
        assert graph.callers("run") == []


def test_calls_into_external_modules_are_not_guessed(tmp_path: Path) -> None:
    source = "import json\ndef loads():\n    pass\ndef use():\n    json.loads('')\n"
    write(tmp_path / "r", {"a.py": source})
    with CodeGraph(":memory:") as graph:
        graph.build(tmp_path / "r")
        assert graph.callers("loads") == []


def test_only_changed_files_are_parsed_again(tmp_path: Path, repo: Path) -> None:
    db = tmp_path / "graph.db"
    with CodeGraph(db) as graph:
        first = graph.build(repo)
        assert (first.files, first.parsed, first.removed) == (6, 6, 0)
    with CodeGraph(db) as graph:
        assert graph.build(repo).parsed == 0
        write(repo, {"src/shop/money.py": "def subtotal(items):\n    return 0\n"})
        (repo / "src" / "shop" / "report.py").unlink()
        again = graph.build(repo)
        assert (again.files, again.parsed, again.removed) == (5, 1, 1)
        assert graph.find("total") == []
        assert graph.find("show") == []
        assert graph.find("subtotal")


def test_a_broken_file_is_kept_as_a_file(tmp_path: Path) -> None:
    write(tmp_path / "r", {"bad.py": "def (:\n"})
    with CodeGraph(":memory:") as graph:
        stats = graph.build(tmp_path / "r")
        assert stats.unparsed == 1
        assert [s.label for s in graph.find("bad.py")] == ["bad.py"]


@pytest.mark.parametrize(
    "source",
    [
        "class A(A.Inner):\n    pass\n",
        "class A(B.x):\n    pass\nclass B(A.x):\n    pass\n",
        "class C0:\n    pass\n"
        + "".join(f"class C{i}(C{i - 1}.x):\n    pass\n" for i in range(1, 2_000)),
    ],
)
def test_hostile_base_classes_do_not_recurse_for_ever(tmp_path: Path, source: str) -> None:
    write(tmp_path / "r", {"a.py": source})
    with CodeGraph(":memory:") as graph:
        assert graph.build(tmp_path / "r").files == 1


def test_star_imports_in_a_circle_end(tmp_path: Path) -> None:
    write(
        tmp_path / "r",
        {"a.py": "from b import *\n" * 40, "b.py": "from a import *\n" * 40 + "x()\n"},
    )
    with CodeGraph(":memory:") as graph:
        assert graph.build(tmp_path / "r").files == 2


def test_a_standard_library_import_is_not_a_file_of_the_repo(tmp_path: Path) -> None:
    write(
        tmp_path / "r",
        {
            "examples/json.py": "def dumps():\n    pass\n",
            "use.py": "import json\njson.dumps()\n",
            "pkg/__init__.py": "",
            "pkg/logging.py": "def getLogger():\n    pass\n",
            "pkg/a.py": "import logging\nlogging.getLogger()\n",
        },
    )
    with CodeGraph(":memory:") as graph:
        graph.build(tmp_path / "r")
        assert [x for x in graph.links() if x.kind in ("imports", "calls")] == []


@pytest.mark.parametrize(
    ("init", "target", "imported"),
    [
        ("def config():\n    pass\n", "p/__init__.py::config", "p/__init__.py"),
        ("from .other import config\n", "p/other.py::config", "p/__init__.py"),
        ("", "p/config.py::load", "p/config.py"),
        ("from . import config\n", "p/config.py::load", "p/config.py"),
    ],
)
def test_a_name_in_a_package_wins_over_a_submodule_of_the_same_name(
    tmp_path: Path, init: str, target: str, imported: str
) -> None:
    """As Python does: `from p import config` takes `p.config` if `p` already has it."""
    call = "config.load()" if target.endswith("load") else "config()"
    write(
        tmp_path / "r",
        {
            "p/__init__.py": init,
            "p/config.py": "def load():\n    pass\n",
            "p/other.py": "def config():\n    pass\n",
            "a.py": f"from p import config\ndef use():\n    {call}\n",
        },
    )
    with CodeGraph(":memory:") as graph:
        graph.build(tmp_path / "r")
        links = graph.links()

    calls = edges([x for x in links if x.kind == "calls" and x.src.label == "a.py::use"])
    assert calls == {("a.py::use", target, "exact")}
    assert {x.dst.path for x in links if x.kind == "imports" and x.src.path == "a.py"} == {imported}


def test_a_store_built_by_the_old_resolver_is_linked_again(tmp_path: Path, repo: Path) -> None:
    db = tmp_path / "graph.db"
    with CodeGraph(db) as graph:
        graph.build(repo)
    with closing(sqlite3.connect(db)) as old, old:
        old.execute("DELETE FROM links")
        old.execute("UPDATE meta SET value = '2' WHERE key = 'version'")

    with CodeGraph(db) as graph:
        graph.build(repo)
        assert graph.links()
