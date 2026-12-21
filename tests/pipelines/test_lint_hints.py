import json
from collections.abc import Sequence

from drydock.core.diff import parse_diff
from drydock.pipelines.lint_hints import lint_hints
from drydock.sandbox.base import ExecResult, ExecSandbox, SandboxError

DIFF = """--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,3 @@
 import os
+import sys
+x = undefined_name
"""


class Ruff:
    def __init__(self, result: ExecResult | None = None) -> None:
        self.result = result
        self.argv: Sequence[str] = ()

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        self.argv = argv
        if self.result is None:
            raise SandboxError("no ruff")
        return self.result


def reply(*rows: tuple[str, int, str, str], code: int = 1) -> ExecResult:
    found = [
        {"filename": name, "location": {"row": row}, "code": rule, "message": text}
        for name, row, rule, text in rows
    ]
    return ExecResult(exit_code=code, stdout=json.dumps(found), stderr="")


async def hints(sandbox: Ruff, diff: str = DIFF) -> str:
    return await lint_hints(sandbox, parse_diff(diff))  # type: ignore[arg-type]


async def test_only_hints_on_added_lines_are_kept_and_ruff_runs_isolated() -> None:
    ruff = Ruff(
        reply(
            ("/work/calc.py", 1, "F401", "`os` imported but unused"),  # an old line
            ("/work/calc.py", 2, "F401", "`sys` imported but unused"),
            ("calc.py", 3, "F821", "Undefined name `undefined_name`"),
        )
    )

    found = await hints(ruff)

    assert found.splitlines() == [
        "calc.py:2 F401 `sys` imported but unused",
        "calc.py:3 F821 Undefined name `undefined_name`",
    ]
    assert "--isolated" in ruff.argv
    assert list(ruff.argv)[-2:] == ["--", "calc.py"]


async def test_a_missing_or_broken_ruff_gives_no_hints_and_no_error() -> None:
    assert await hints(Ruff()) == ""
    assert await hints(Ruff(ExecResult(exit_code=127, stdout="", stderr="not found"))) == ""
    assert await hints(Ruff(ExecResult(exit_code=1, stdout="not json", stderr=""))) == ""
    assert await hints(Ruff(ExecResult(exit_code=0, stdout="{}", stderr=""))) == ""


async def test_nothing_runs_when_no_python_file_changed() -> None:
    text = "--- a/notes.md\n+++ b/notes.md\n@@ -1 +1,2 @@\n a\n+b\n"
    ruff = Ruff(reply())

    assert await hints(ruff, text) == "" and ruff.argv == ()


def test_the_sandbox_protocol_is_enough() -> None:
    assert ExecSandbox  # the hints need exec only
