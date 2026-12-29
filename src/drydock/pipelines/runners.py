"""The test runners Drydock knows, and which one a repository gets.

pytest is the default and also runs most `unittest` suites. The unittest runner is only chosen
when nothing at all points to pytest and `python -m unittest` would find every test file, so a
test that used to be held to "still passes" is never silently left out.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from posixpath import basename, join

from drydock.pipelines import proof, unittest_proof
from drydock.sandbox.base import Sandbox, SandboxError


@dataclass(frozen=True)
class TestRunner:
    name: str
    proof_script: str | None  # None: pytest's own commands from `proof`
    suite_script: str | None
    reaches_in: re.Pattern[str] | None  # more of what a faker needs, on top of the shared scan
    protects: Callable[[str], bool]  # more files a fixer may not change

    __test__ = False  # not a test class, whatever pytest makes of the name

    def proof_command(self, test_path: str, tag_file: str, python: str = "python") -> list[str]:
        if self.proof_script is None:
            return proof.proof_command(test_path, tag_file, python)
        return [python, "-P", "-c", self.proof_script, tag_file, test_path]

    def suite_command(self, tag_file: str, *paths: str, python: str = "python") -> list[str]:
        if self.suite_script is None:
            return proof.suite_command(tag_file, *paths, python=python)
        return [python, "-P", "-c", self.suite_script, tag_file, *paths]

    def run_argv(self, paths: Sequence[str], keyword: str | None) -> list[str]:
        """What the `tests.run` tool executes."""
        argv = ["python", "-m", self.name]
        if self.name == "pytest":
            argv += ["-q", "--no-header", "-p", "no:cacheprovider"]
        else:
            paths = [_dotted(path) for path in paths]
        if keyword:
            argv += ["-k", keyword]
        return [*argv, *paths]

    def canary(self, folder: str, tag: str) -> tuple[str, str, str]:
        """A test that always fails: its file, its source and its name within the file."""
        path = join(folder, f"test_drydock_canary_{tag}.py")
        if self.name == "pytest":
            name = f"test_canary_{tag}"
            return path, f"def {name}():\n    assert False, 'control'\n", name
        body = f"    def test_canary_{tag}(self):\n        self.fail('control')\n"
        source = f"import unittest\n\n\nclass Canary{tag}(unittest.TestCase):\n{body}"
        return path, source, f"Canary{tag}.test_canary_{tag}"


def _dotted(path: str) -> str:
    file, _, rest = path.partition("::")
    name = file.removesuffix(".py").replace("/", ".")
    return f"{name}.{rest}" if rest else name


def _unittest_file(path: str) -> bool:
    name = basename(path).lower()
    return name.startswith("test") and name.endswith(".py")


PYTEST = TestRunner("pytest", None, None, None, lambda path: False)
UNITTEST = TestRunner(
    "unittest",
    unittest_proof.PROOF_SCRIPT,
    unittest_proof.SUITE_SCRIPT,
    re.compile(
        r"\bunittest\b(?!\.mock\b| import mock(?: as \w+)?[ \t]*(?:#|$))"
        r"|addSuccess|addFailure|addError|addSubTest"
        r"|_callTestMethod|TestResult"
    ),
    _unittest_file,
)
_RUNNERS = {runner.name: runner for runner in (PYTEST, UNITTEST)}


def get_runner(name: str) -> TestRunner:
    return _RUNNERS[name]


_PYTEST_FILES = frozenset({"conftest.py", "pytest.ini", ".pytest.ini", "pytest.toml"})
_IMPORTS_UNITTEST = re.compile(r"(?m)^\s*(?:import|from)\s+unittest\b")
# Tests `python -m unittest` would not run.
_PYTEST_STYLE = re.compile(
    r"(?m)^(?:async\s+)?def\s+test|^class\s+Test\w*\s*(?:\(\s*(?:object)?\s*\))?\s*:|\bpytest\b"
)


async def detect_runner(sandbox: Sandbox) -> TestRunner:
    """Judge from the unchanged repository, before anything has run in it."""
    files = set(await sandbox.list_files())
    # A plain `tests` package: where the reproduction goes, and discovery must reach it.
    if "tests/__init__.py" not in files or getattr(sandbox, "truncated", False):
        return PYTEST
    found = False
    try:
        for path in sorted(files):
            name = basename(path).lower()
            if name in _PYTEST_FILES:
                return PYTEST
            settings = name in ("pyproject.toml", "setup.cfg", "tox.ini", "setup.py")
            if settings or (name.endswith(".txt") and "requirements" in name):
                if "pytest" in (await sandbox.read_text(path)).lower():
                    return PYTEST
                continue
            if not name.endswith(".py") or not (
                name.startswith("test") or name.endswith("_test.py")
            ):
                continue
            text = await sandbox.read_text(path)
            if _PYTEST_STYLE.search(text):
                return PYTEST
            parts = path.split("/")
            packaged = all(
                parts[i - 1].isidentifier() and "/".join([*parts[:i], "__init__.py"]) in files
                for i in range(1, len(parts))
            )
            if name.endswith("_test.py") and not name.startswith("test"):
                return PYTEST  # pytest collects it, unittest's pattern does not
            if not packaged or not parts[-1].removesuffix(".py").isidentifier():
                return PYTEST
            found = found or bool(_IMPORTS_UNITTEST.search(text))
    except SandboxError:
        return PYTEST
    return UNITTEST if found else PYTEST
