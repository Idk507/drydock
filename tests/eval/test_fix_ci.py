"""`fix_ci` with real pytest (unisolated: toy code only) and a scripted model."""

from pathlib import Path

from drydock.core.agent import SUBMIT_TOOL
from drydock.core.subagent import Spawner
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.fix_ci import fix_ci

from .test_end_to_end import HostSandbox

BROKEN = "def double(n):\n    return n + 1\n"
FIXED = "def double(n):\n    return n * 2\n"
TESTS = "from app import double\n\ndef test_double():\n    assert double(3) == 6\n"


def project(tmp_path: Path, tests: str = TESTS, code: str = BROKEN) -> HostSandbox:
    source = tmp_path / "source"
    (source / "tests").mkdir(parents=True)
    (source / "app.py").write_text(code, encoding="utf-8", newline="\n")
    (source / "tests" / "test_app.py").write_text(tests, encoding="utf-8")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    return HostSandbox(source, scratch)


def fixer(content: str) -> FakeLLMClient:
    return FakeLLMClient(
        [
            FakeLLMClient.tool_call("fs.write", path="app.py", content=content),
            FakeLLMClient.tool_call(SUBMIT_TOOL, rationale="doubling adds one"),
        ]
    )


async def test_a_failing_test_is_found_and_fixed(tmp_path: Path) -> None:
    sandbox = project(tmp_path)
    client = fixer(FIXED)

    report = await fix_ci(sandbox, Spawner(client), log="E assert 4 == 6", hints=("minimal",))

    assert report.outcome == "VERIFIED", report
    assert report.failing == ("tests/test_app.py::test_double",)
    assert report.fix is not None and "+    return n * 2" in report.fix.diff
    assert "assert 4 == 6" in client.requests[0].messages[1].text
    assert (await sandbox.read_text("app.py")) == BROKEN  # the checkout is untouched
    await sandbox.close()


async def test_a_wrong_patch_is_rejected(tmp_path: Path) -> None:
    client = fixer("def double(n):\n    return n + 2\n")

    report = await fix_ci(project(tmp_path), Spawner(client), hints=("minimal",))

    assert report.outcome == "NO_VALID_FIX" and report.fix is None


async def test_green_tests_ask_no_model(tmp_path: Path) -> None:
    report = await fix_ci(project(tmp_path, code=FIXED), Spawner(FakeLLMClient([])))

    assert report.outcome == "NOTHING_FAILS"


async def test_an_import_error_is_not_reported_as_green(tmp_path: Path) -> None:
    sandbox = project(tmp_path, tests="import not_a_module\n", code=FIXED)

    report = await fix_ci(sandbox, Spawner(fixer(FIXED + "\n")), hints=("minimal",))

    assert report.outcome == "NO_VALID_FIX" and report.failing == ("tests/test_app.py",)


async def test_fixing_one_failure_beside_an_import_error_is_not_enough(tmp_path: Path) -> None:
    sandbox = project(tmp_path)
    await sandbox.write_text("tests/test_other.py", "import not_a_module\n")

    report = await fix_ci(sandbox, Spawner(fixer(FIXED)), hints=("minimal",))

    assert report.outcome == "NO_VALID_FIX", report


async def test_a_patch_may_not_rewrite_the_failing_test(tmp_path: Path) -> None:
    sandbox = project(tmp_path)
    await sandbox.write_text("check_app.py", "def test_zero():\n    assert 0\n")
    await sandbox.write_text("pytest.ini", "[pytest]\npython_files = check_*.py test_*.py\n")
    client = FakeLLMClient(
        [
            FakeLLMClient.tool_call(
                "fs.write", path="check_app.py", content="def test_zero():\n    pass\n"
            ),
            FakeLLMClient.tool_call("fs.write", call_id="2", path="app.py", content=FIXED),
            FakeLLMClient.tool_call(SUBMIT_TOOL, rationale="r"),
        ]
    )

    report = await fix_ci(sandbox, Spawner(client), hints=("minimal",))

    assert report.outcome == "NO_VALID_FIX"
    assert "failing test itself" in report.attempts[0].reason


async def test_a_flaky_test_is_named_not_fixed(tmp_path: Path) -> None:
    # Fails on the first run only: the marker outside the snapshot remembers.
    marker = (tmp_path / "ran").as_posix()
    tests = (
        "from pathlib import Path\n\n"
        f"def test_once():\n    path = Path({marker!r})\n"
        "    seen = path.exists()\n    path.touch()\n    assert seen\n"
    )

    report = await fix_ci(project(tmp_path, tests=tests), Spawner(FakeLLMClient([])))

    assert report.outcome == "NOTHING_FAILS"
    assert report.flaky == ("tests/test_app.py::test_once",)


async def test_a_session_level_failure_is_not_verified(tmp_path: Path) -> None:
    sandbox = project(tmp_path)
    await sandbox.write_text(
        "conftest.py",
        "def pytest_sessionfinish(session, exitstatus):\n"
        "    if session.testscollected > 1:  # only the whole suite, like a coverage gate\n"
        "        session.exitstatus = 1\n",
    )
    await sandbox.write_text("tests/test_other.py", "def test_other():\n    pass\n")

    report = await fix_ci(sandbox, Spawner(fixer(FIXED)), hints=("minimal",))

    assert report.outcome == "NO_VALID_FIX"
    assert "no failing test" in report.attempts[0].reason


async def test_a_flaky_neighbour_does_not_reject_a_good_fix(tmp_path: Path) -> None:
    marker = (tmp_path / "count").as_posix()
    tests = TESTS + (
        "\nfrom pathlib import Path\n\n"
        "def test_every_third_run_fails():\n"
        f"    path = Path({marker!r})\n"
        "    n = int(path.read_text()) if path.exists() else 0\n"
        "    path.write_text(str(n + 1))\n"
        "    assert n != 0 and n != 2\n"
    )

    report = await fix_ci(project(tmp_path, tests=tests), Spawner(fixer(FIXED)), hints=("minimal",))

    assert report.outcome == "VERIFIED", report
    assert report.flaky == ("tests/test_app.py::test_every_third_run_fails",)
