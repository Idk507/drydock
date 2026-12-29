from pathlib import Path

from drydock.codegraph.parse import MAX_NAME, parse_source

SOURCE = b"""
import os.path
from . import helper as h


class Box(Base):
    def open(self):
        self.close()


def top(arg):
    local = h.run(arg)

    def inner():
        return local()
"""


def test_definitions_imports_and_calls() -> None:
    facts = parse_source(SOURCE, is_test_file=False)
    assert facts is not None
    assert [(d.kind, d.qualname) for d in facts.defs] == [
        ("class", "Box"),
        ("function", "Box.open"),
        ("function", "top"),
        ("function", "top.inner"),
    ]
    assert facts.defs[0].bases == ("Base",)
    assert {(i.module, i.level, i.name, i.alias) for i in facts.imports} == {
        ("os.path", 0, None, "os.path"),
        ("", 1, "helper", "h"),
    }
    assert {(c.caller, c.callee) for c in facts.calls} == {
        ("Box.open", "self.close"),
        ("top", "h.run"),
        ("top.inner", "local"),
    }
    assert set(facts.defs[2].local_names) == {"arg", "local", "inner"}


def test_tests_are_marked_only_in_test_files() -> None:
    source = b"def test_a():\n    pass\n"
    in_tests = parse_source(source, is_test_file=True)
    elsewhere = parse_source(source, is_test_file=False)
    assert in_tests is not None and in_tests.defs[0].kind == "test"
    assert elsewhere is not None and elsewhere.defs[0].kind == "function"


def test_hostile_sources_give_none_and_do_not_raise() -> None:
    for source in (
        b"def broken(:\n",
        b"x = " + b"(" * 5_000 + b")" * 5_000,
        b"x = " + b"-" * 200_000 + b"1",
        b"x = 1" + b"+1" * 200_000,
        b"a\x00b",
    ):
        facts = parse_source(source, is_test_file=False)
        assert facts is None or facts.defs == ()


def test_deeply_nested_blocks_are_walked_without_recursion() -> None:
    source = "".join(f"{'    ' * i}def f{i}():\n" for i in range(60))
    source += "    " * 60 + "pass\n"
    facts = parse_source(source.encode(), is_test_file=False)
    assert facts is not None and len(facts.defs) == 60


def test_parsing_never_runs_the_code(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    source = f"open({str(marker)!r}, 'w').close()\n".encode()
    assert parse_source(source, is_test_file=False) is not None
    assert not marker.exists()


def test_a_huge_name_is_not_copied_into_everything_inside_it() -> None:
    source = b"class " + b"A" * 100_000 + b":\n    def f(self, x):\n        g()\n"
    facts = parse_source(source, is_test_file=False)
    assert facts is not None
    assert all(len(call.caller) <= 2 * MAX_NAME for call in facts.calls)
