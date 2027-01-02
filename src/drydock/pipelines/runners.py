"""The test runners Drydock knows, and which one a repository gets.

A Node project whose `test` script is exactly `node --test` gets the node runner (see
`docs/JAVASCRIPT.md`). Otherwise pytest is the default and also runs most `unittest` suites. The
unittest runner is only chosen when nothing at all points to pytest and `python -m unittest` would
find every test file, so a
test that used to be held to "still passes" is never silently left out.
"""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from posixpath import basename, join, splitext

from drydock.pipelines import node_proof, proof, unittest_proof
from drydock.sandbox.base import Sandbox, SandboxError


@dataclass(frozen=True)
class TestRunner:
    name: str
    proof_script: str | None  # None: pytest's own commands from `proof`
    suite_script: str | None
    reaches_in: re.Pattern[str] | None  # more of what a faker needs, on top of the shared scan
    protects: Callable[[str], bool]  # more files a fixer may not change

    # How the scripts are started, if not with Python.
    launch: tuple[str, ...] | None = None
    # Files no patch may change, checked by the verifier as well as by the writing tools.
    off_limits: Callable[[str], bool] = lambda path: False

    __test__ = False  # not a test class, whatever pytest makes of the name

    def proof_command(self, test_path: str, tag_file: str, python: str = "python") -> list[str]:
        if self.proof_script is None:
            return proof.proof_command(test_path, tag_file, python)
        return [*self._launch(python), self.proof_script, *self._end(), tag_file, test_path]

    def suite_command(self, tag_file: str, *paths: str, python: str = "python") -> list[str]:
        if self.suite_script is None:
            return proof.suite_command(tag_file, *paths, python=python)
        return [*self._launch(python), self.suite_script, *self._end(), tag_file, *paths]

    def _launch(self, python: str) -> tuple[str, ...]:
        return self.launch or (python, "-P", "-c")

    def _end(self) -> tuple[str, ...]:
        return ("--",) if self.launch else ()  # what follows is not an option of node

    def run_argv(self, paths: Sequence[str], keyword: str | None) -> list[str]:
        """What the `tests.run` tool executes."""
        if self.name == "node":
            argv = ["node", "--test", "--test-reporter=spec"]
            # Node matches a pattern against a test's names joined by spaces. Named tests are
            # only filtered if every path names one, or a whole file's tests would be left out.
            named = [path.split("::", 1)[1] for path in paths if "::" in path]
            if keyword:
                argv.append(f"--test-name-pattern={keyword}")
            elif paths and len(named) == len(paths):
                argv += [f"--test-name-pattern={_name_pattern(name)}" for name in named]
            return [*argv, *(path.split("::")[0] for path in paths)]
        argv = ["python", "-m", self.name]
        if self.name == "pytest":
            argv += ["-q", "--no-header", "-p", "no:cacheprovider"]
        else:
            paths = [_dotted(path) for path in paths]
        if keyword:
            argv += ["-k", keyword]
        return [*argv, *paths]

    def copy_name(self, original: str, tag: str, number: int) -> str:
        """The file name for a copy of the test file `original`."""
        if self.name == "node":
            return f"drydock_copy_{tag}_{number}.test{splitext(original)[1] or '.js'}"
        return f"test_drydock_copy_{tag}_{number}.py"

    def canary(
        self, folder: str, tag: str, like: str = "", source: str = ""
    ) -> tuple[str, str, str]:
        """A test that always fails: its file, its source and its name within the file.

        For node it is added to `source`, a copy of the test file `like`, so that it runs in one
        process with the code under test: a patch that fakes results there shows it passing."""
        if self.name == "node":
            name = f"drydock_canary_{tag}"
            path = join(folder, f"{name}.test{splitext(like)[1] or '.js'}")
            # `require` where the file has it, so a stand-in for it affects the canary too.
            added = (
                "\n;(typeof require === 'function' ? require('node:test')"
                " : process.getBuiltinModule('node:test'))\n"
                f"  .test('{name}', () => {{ throw new Error('control') }})\n"
            )
            return path, source + added, name
        path = join(folder, f"test_drydock_canary_{tag}.py")
        if self.name == "pytest":
            name = f"test_canary_{tag}"
            return path, f"def {name}():\n    assert False, 'control'\n", name
        body = f"    def test_canary_{tag}(self):\n        self.fail('control')\n"
        source = f"import unittest\n\n\nclass Canary{tag}(unittest.TestCase):\n{body}"
        return path, source, f"Canary{tag}.test_canary_{tag}"


def _name_pattern(name: str) -> str:
    """The `--test-name-pattern` for one test id's name, as `node_proof` writes it."""
    name = re.sub(r" #\d+$", "", name).replace(" > ", " ")
    plain = re.sub(r"\\([\\#>])", r"\1", name)
    return "^" + re.sub(r"[.*+?^${}()|\[\]\\/]", r"\\\g<0>", plain) + "$"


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


# Lock files, and config that Node or a tool beside it reads.
_NODE_CONFIG = re.compile(
    r"bun\.lockb?|package(?:-lock)?\.json|npm-shrinkwrap\.json|yarn\.lock|pnpm-lock\.yaml|node\.config\.json"
    r"|(?:ts|js)config(?:\.[\w-]+)*\.json|\.babelrc.*|\.mocharc.*|\.c8rc.*|\.nycrc.*"
    r"|(?:babel|jest|vite|vitest)\.(?:config|setup|workspace)\..+"
)
_NODE_TEST = re.compile(r"(?:test|test-.*|.*[._-](?:test|spec))\.[cm]?[jt]sx?")
_NODE_TEST_DIRS = frozenset({"test", "tests", "__tests__", "__mocks__", "node_modules"})


def _node_protected(path: str) -> bool:
    parts = path.lower().split("/")
    name = parts[-1]
    return bool(
        _NODE_CONFIG.fullmatch(name)
        or _NODE_TEST.fullmatch(name)
        or not _NODE_TEST_DIRS.isdisjoint(parts[:-1])
    )


NODE = TestRunner(
    "node",
    node_proof.PROOF_SCRIPT,
    node_proof.SUITE_SCRIPT,
    re.compile(
        r"node:(?:test|assert|v8|inspector)|getBuiltinModule|/proc/|_debugProcess"
        r"|(?:require\(|from )\s*['\"](?:assert(?:/strict)?|inspector|v8)['\"]"
        r"|\bprocess\.(?:stdout|stderr|exit|exitCode|reallyExit|abort|kill|ppid|binding|_\w+)\b"
        r"|\bwriteSync\(\s*[12]\b"
    ),
    _node_protected,
    node_proof.LAUNCH,
    _node_protected,
)
_RUNNERS = {runner.name: runner for runner in (PYTEST, UNITTEST, NODE)}


def get_runner(name: str) -> TestRunner:
    return _RUNNERS[name]


_PYTEST_FILES = frozenset({"conftest.py", "pytest.ini", ".pytest.ini", "pytest.toml"})
_IMPORTS_UNITTEST = re.compile(r"(?m)^\s*(?:import|from)\s+unittest\b")
# Tests `python -m unittest` would not run.
_PYTEST_STYLE = re.compile(
    r"(?m)^(?:async\s+)?def\s+test|^class\s+Test\w*\s*(?:\(\s*(?:object)?\s*\))?\s*:|\bpytest\b"
)


_PYTHON_FILES = _PYTEST_FILES | {"pyproject.toml", "setup.py", "setup.cfg", "tox.ini"}


async def _node_project(sandbox: Sandbox, files: set[str]) -> bool:
    """Only the one setup whose results don't depend on code or config of the repository."""
    if "package.json" not in files or getattr(sandbox, "truncated", False):
        return False
    for path in files:
        parts = path.lower().split("/")
        name = parts[-1]
        python_test = name.endswith(".py") and (
            name.startswith("test") or name.endswith("_test.py") or "tests" in parts[:-1]
        )
        jsx_test = name.endswith((".jsx", ".tsx")) and _NODE_TEST.fullmatch(name)
        if name in _PYTHON_FILES or python_test or jsx_test:
            return False
    try:
        package = json.loads((await sandbox.read_text("package.json")).removeprefix("\ufeff"))
    except (SandboxError, ValueError):
        return False
    if not isinstance(package, dict) or "workspaces" in package:
        return False
    scripts = package.get("scripts")
    return (
        isinstance(scripts, dict)
        and scripts.get("test") == "node --test"
        and not {"pretest", "posttest"} & set(scripts)  # `npm test` runs them, we don't
    )


async def detect_runner(sandbox: Sandbox) -> TestRunner:
    """Judge from the unchanged repository, before anything has run in it."""
    files = set(await sandbox.list_files())
    if await _node_project(sandbox, files):
        return NODE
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
