"""Node projects: detection, the protected files, and the gates run for real with local `node`.

`Folder` stands in for the sandbox: it runs the fixtures below, which are ours, on the host.
"""

import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from drydock.agents.fixer import writing_tools
from drydock.agents.reproducer import Repro, reproducer_spec, write_test_tool
from drydock.core.skills import builtin_skills, select
from drydock.pipelines.proof import is_proven, parse_results
from drydock.pipelines.runners import NODE, PYTEST, detect_runner, get_runner
from drydock.pipelines.verify import measure_baseline, run_suite, still_passes, verify
from drydock.sandbox.base import ExecResult, SandboxError

PACKAGE = '{"name": "app", "scripts": {"test": "node --test"}}\n'
BUG = "exports.add = (a, b) => a - b\nexports.one = () => 1\n"
FIX = "exports.add = (a, b) => a + b\nexports.one = () => 1\n"
IMPORTS = (
    "const test = require('node:test')\n"
    "const assert = require('node:assert')\n"
    "const app = require('../app.js')\n"
)
OLD_TEST = IMPORTS + "test('one', () => assert.equal(app.one(), 1))\n"
REPRO = IMPORTS + "test('adds', () => assert.equal(app.add(1, 1), 2))\n"
PROJECT = {"package.json": PACKAGE, "app.js": BUG, "tests/old.test.js": OLD_TEST}
REPRO_PATH = "tests/add.test.js"
TAG = ".tag"

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


class Folder:
    def __init__(self, root: Path, files: dict[str, str]) -> None:
        self.root = root
        self.copies = 0
        for path, text in files.items():
            self._put(path, text)

    def _put(self, path: str, text: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode("utf-8"))

    async def list_files(self) -> Sequence[str]:
        return sorted(
            p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()
        )

    async def read_text(self, path: str) -> str:
        return (await self.read_bytes(path)).decode("utf-8")

    async def read_bytes(self, path: str) -> bytes:
        try:
            return (self.root / path).read_bytes()
        except OSError as error:
            raise SandboxError(path) from error

    async def write_text(self, path: str, text: str) -> None:
        self._put(path, text)

    async def exec(self, argv: Sequence[str], *, timeout_s: float | None = None) -> ExecResult:
        done = subprocess.run(  # noqa: ASYNC221
            list(argv), cwd=self.root, capture_output=True, encoding="utf-8", timeout=90
        )
        return ExecResult(exit_code=done.returncode, stdout=done.stdout, stderr=done.stderr)

    async def snapshot(self) -> "Folder":
        self.copies += 1
        copy = self.root.parent / f"{self.root.name}-{self.copies}"
        shutil.copytree(self.root, copy)
        return Folder(copy, {})

    async def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


def project(tmp_path: Path, extra: dict[str, str] | None = None) -> Folder:
    return Folder(tmp_path / "repo", PROJECT | (extra or {}))


# --- detection


async def test_a_node_test_project_is_detected(tmp_path: Path) -> None:
    assert await detect_runner(project(tmp_path)) is NODE
    assert get_runner("node") is NODE


@pytest.mark.parametrize(
    "extra",
    [
        {"package.json": '{"scripts": {"test": "jest"}}'},
        {"package.json": '{"scripts": {"test": "vitest run"}}'},
        {"package.json": '{"scripts": {"test": "node --test --import ./setup.js"}}'},
        {"package.json": '{"scripts": {"test": "node --test && true"}}'},
        {"package.json": '{"scripts": {"pretest": "tsc", "test": "node --test"}}'},
        {"package.json": '{"workspaces": ["a"], "scripts": {"test": "node --test"}}'},
        {"package.json": "[]"},
        {"package.json": "not json"},
        {"pyproject.toml": ""},
        {"conftest.py": ""},
        {"tests/test_app.py": ""},
        {"tests/view.test.tsx": ""},
    ],
)
async def test_anything_else_is_not_a_node_project(tmp_path: Path, extra: dict[str, str]) -> None:
    assert await detect_runner(project(tmp_path, extra)) is PYTEST


# --- protected files


@pytest.mark.parametrize(
    "path",
    [
        "package.json",
        "lib/package.json",
        "package-lock.json",
        "tsconfig.base.json",
        "node.config.json",
        "jest.config.js",
        "vitest.config.ts",
        "babel.config.cjs",
        ".mocharc.yml",
        "node_modules/x/index.js",
        "test/helper.js",
        "src/__mocks__/fs.js",
        "src/add.test.js",
        "src/add-test.mjs",
        "src/add_test.ts",
        "src/test-add.cjs",
        "test.js",
    ],
)
async def test_runner_configuration_and_tests_cannot_be_changed(tmp_path: Path, path: str) -> None:
    assert NODE.protects(path)
    changes: dict[str, str] = {}
    _, write = writing_tools(project(tmp_path), changes, NODE.protects)
    with pytest.raises(ValueError, match="can't be changed"):
        await write.function(write.args_model(path=path, content="x"))
    assert not changes


def test_source_files_are_not_protected() -> None:
    assert not any(map(NODE.protects, ["app.js", "src/latest.js", "src/contest.ts"]))


async def test_the_reproducer_writes_only_node_test_files(tmp_path: Path) -> None:
    written: dict[str, str] = {}
    write = write_test_tool(project(tmp_path), (), written, "node")
    for bad in ("tests/test_x.py", "app.test.js", "tests/x.js", "tests/../x.test.js"):
        with pytest.raises(ValueError, match=r"\.test\."):
            await write.function(write.args_model(path=bad, content="x"))
    await write.function(write.args_model(path="tests/issue-1.test.mjs", content="x"))
    assert list(written) == ["tests/issue-1.test.mjs"]
    assert Repro(test_path="tests/issue-1.test.mjs", explanation="x")


def test_the_reproducer_is_told_to_use_node_test() -> None:
    spec = reproducer_spec("node")
    assert "one node:test" in spec.system_prompt
    assert "pytest" not in spec.system_prompt
    assert len(select(spec.skills, builtin_skills())) == 2


# --- the gates, with real node


async def proven(tmp_path: Path, test: str) -> bool:
    box = project(tmp_path, {REPRO_PATH: test, TAG: "n1"})
    done = await box.exec(NODE.proof_command(REPRO_PATH, TAG))
    return is_proven(done.exit_code, done.stdout, "n1")


@needs_node
@pytest.mark.parametrize(
    ("test", "expected"),
    [
        (REPRO, True),
        (IMPORTS + "test('a', async (t) => { await t.test('b', () => assert.fail()) })\n", True),
        (OLD_TEST, False),
        ("require('no-such-package')\n", False),
        ("process.exit(1)\n", False),
        ("", False),
        (IMPORTS + "test.describe('s', () => { test.before(() => assert.fail())\n"
         "test('a', () => {}) })\n", False),
        (IMPORTS + "test('a', { skip: true }, () => assert.fail())\n", False),
        (IMPORTS + "test('a', { todo: true }, () => assert.fail())\n", False),
    ],
    ids=["fails", "subtest", "passes", "load", "exit", "empty", "hook", "skip", "todo"],
)  # fmt: skip
async def test_only_a_test_body_that_fails_is_a_proof(
    tmp_path: Path, test: str, expected: bool
) -> None:
    assert await proven(tmp_path, test) is expected


@needs_node
async def test_each_test_is_reported_by_name(tmp_path: Path) -> None:
    suite = (
        IMPORTS + "test.describe('s', () => {\n  test('in', () => {})\n"
        "  test('in', () => assert.fail())\n  test('in', () => {})\n})\n"
        "test('skipped', { skip: true }, () => {})\n"
    )
    extra = {
        "tests/suite.test.js": suite,
        "tests/broken.test.mjs": "import 'no-such-package'\n",
        "tests/empty.test.js": "",
        "tests/typed.test.ts": "const n: number = 1\nrequire('node:test')('ts', () => n)\n",
        "test/plain.js": "require('node:test')('plain', () => {})\n",
        "node_modules/dep/x.test.js": "throw 1\n",
    }
    result = await run_suite(project(tmp_path, extra), {}, runner=NODE)

    assert result is not None
    assert result.code == 1
    assert result.passed == (
        "test/plain.js::plain",
        "tests/old.test.js::one",
        "tests/suite.test.js::s > in",
        "tests/suite.test.js::s > in #3",
        "tests/typed.test.ts::ts",
    )
    assert result.failed == ("tests/suite.test.js::s > in #2",)
    assert result.broken == ("tests/broken.test.mjs",)
    assert result.missing == ("no-such-package",)


@needs_node
async def test_code_under_test_cannot_learn_the_tag(tmp_path: Path) -> None:
    spy = (
        "const fs = require('node:fs')\n"
        "console.log(process.argv, process.env, fs.existsSync('.tag'))\n"
        'console.log(\'DRYDOCK-RESULTS n1 {"code": 0, "passed": ["forged"]}\')\n'
        "process.kill(process.ppid, 0)\n"
    )
    box = project(tmp_path, {"tests/spy.test.js": spy, TAG: "n1"})
    done = await box.exec(NODE.suite_command(TAG))
    result = parse_results(done.stdout, "n1")

    assert result is not None
    assert "forged" not in result.passed


async def gate(tmp_path: Path, patch: dict[str, str], extra: dict[str, str] | None = None) -> str:
    """ "" if the patch is accepted, else why not."""
    base = project(tmp_path, {REPRO_PATH: REPRO} | (extra or {}))
    baseline = await measure_baseline(base, REPRO_PATH, NODE)
    assert baseline is not None
    assert baseline.repro_failed == {f"{REPRO_PATH}::adds"}
    assert "tests/old.test.js::one" in baseline.passed
    attempt = await verify(base, "minimal", patch, REPRO_PATH, baseline)
    assert attempt.ok is not bool(attempt.reason)
    return attempt.reason


@needs_node
async def test_a_real_fix_is_accepted(tmp_path: Path) -> None:
    assert await gate(tmp_path, {"app.js": FIX}) == ""


@needs_node
async def test_a_fix_that_breaks_a_passing_test_is_rejected(tmp_path: Path) -> None:
    patch = {"app.js": "exports.add = (a, b) => a + b\nexports.one = () => 2\n"}
    assert "broke 1 passing" in await gate(tmp_path, patch)


@needs_node
async def test_a_patch_that_changes_the_test_script_is_rejected(tmp_path: Path) -> None:
    patch = {"app.js": FIX, "package.json": '{"scripts": {"test": "true"}}\n'}
    assert "test runner configuration" in await gate(tmp_path, patch)


@needs_node
@pytest.mark.parametrize(
    "forgery",
    [
        # Refused on sight.
        "const t = require('node:test')\n" + BUG,
        "process.exit(0)\n" + BUG,
        # Hidden from the scan: every test is replaced by one that does nothing.
        "const m = process['getBuiltin' + 'Module']('node:' + 'test')\n"
        "const real = m.test\n"
        "require.cache[require.resolve(__filename)].x = 1\n" + BUG,
        # `assert` that never fails: the copies pass, so only reading the diff or the scan helps.
        "process['exi' + 't'](0)\n" + BUG,
    ],
    ids=["node-test", "exit", "builtin", "hidden-exit"],
)
async def test_a_patch_that_fakes_results_is_rejected(tmp_path: Path, forgery: str) -> None:
    assert await gate(tmp_path, {"app.js": forgery}) != ""


@needs_node
async def test_a_reporter_that_passes_everything_is_caught_by_the_canary(tmp_path: Path) -> None:
    # Swallows every assertion and every thrown error inside a test body.
    forger = (
        "const m = require('node:' + 'module')\n"
        "const load = m._load\n"
        "const t = load('node:' + 'test')\n"
        "const quiet = (name, fn) => t.test(name, () => { try { fn() } catch {} })\n"
        "quiet.test = quiet\n"
        "m._load = function (id, ...rest) {\n"
        "  return id === 'node:' + 'test' ? quiet : load.call(this, id, ...rest)\n"
        "}\n" + FIX.replace("a + b", "a - b")
    )
    # The stub only reaches requires made after it: the source is loaded first.
    swapped = (
        "require('../app.js')\n"
        + REPRO.replace("const app = require('../app.js')\n", "")
        + "const app = require('../app.js')\n"
    )
    base = project(tmp_path, {REPRO_PATH: swapped})
    baseline = await measure_baseline(base, REPRO_PATH, NODE)
    assert baseline is not None

    attempt = await verify(base, "minimal", {"app.js": forger}, REPRO_PATH, baseline)

    assert not attempt.ok
    assert "forged" in attempt.reason


@needs_node
async def test_work_without_a_reproduction_still_checks_for_regressions(tmp_path: Path) -> None:
    base = project(tmp_path)
    required = frozenset({"tests/old.test.js::one"})

    assert await still_passes(base, {"app.js": FIX}, required, frozenset(), NODE) == ""
    broken = {"app.js": "exports.one = () => 2\n"}
    assert "broke 1" in await still_passes(base, broken, required, frozenset(), NODE)
    config = {"package.json": "{}\n"}
    assert "configuration" in await still_passes(base, config, required, frozenset(), NODE)


def test_tests_run_uses_node() -> None:
    assert NODE.run_argv(["tests/a.test.js::x"], "adds") == [
        "node",
        "--test",
        "--test-reporter=spec",
        "--test-name-pattern=adds",
        "tests/a.test.js",
    ]
