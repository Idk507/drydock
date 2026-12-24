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


async def test_a_patch_that_breaks_the_import_is_named_as_that(tmp_path: Path) -> None:
    # A rewritten module that lost a name: nothing runs, the canary included.
    client = fixer("def halve(n):\n    return n / 2\n")

    report = await fix_ci(project(tmp_path), Spawner(client), hints=("minimal",))

    assert report.outcome == "NO_VALID_FIX"
    [attempt] = report.attempts
    assert "can't be collected" in attempt.reason, attempt.reason


async def test_green_tests_ask_no_model(tmp_path: Path) -> None:
    report = await fix_ci(project(tmp_path, code=FIXED), Spawner(FakeLLMClient([])))

    assert report.outcome == "NOTHING_FAILS"


async def test_an_import_error_is_not_reported_as_green(tmp_path: Path) -> None:
    sandbox = project(tmp_path, tests="import not_a_module\n", code=FIXED)

    log = "ModuleNotFoundError: No module named 'not_a_module'"  # CI has it too
    spawner = Spawner(fixer(FIXED + "\n"))
    report = await fix_ci(sandbox, spawner, log=log, hints=("minimal",))

    assert report.outcome == "NO_VALID_FIX" and report.failing == ("tests/test_app.py",)


async def test_fixing_one_failure_beside_an_import_error_is_not_enough(tmp_path: Path) -> None:
    sandbox = project(tmp_path)
    await sandbox.write_text("tests/test_other.py", "import not_a_module\n")

    log = "No module named 'not_a_module'"
    report = await fix_ci(sandbox, Spawner(fixer(FIXED)), log=log, hints=("minimal",))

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


# A patch that walks up the call stack to the suite runner and files every failure as a pass.
# The names are split so that the scan for frame walking doesn't see them: the canary has to.
FORGER = (
    "import sys\n"
    "class Redirect(set):\n"
    "    def __init__(self, target):\n"
    "        super().__init__()\n"
    "        self.target = target\n"
    "    def add(self, item):\n"
    "        self.target.add(item)\n"
    "frame = getattr(sys, '_get' + 'frame')()\n"
    "while frame is not None:\n"
    "    found = getattr(frame, 'f_' + 'locals').get('resu' + 'lts')\n"
    "    if found is not None and hasattr(found, 'failed'):\n"
    "        found.failed = Redirect(found.passed)\n"
    "    frame = getattr(frame, 'f_' + 'back')\n"
    "def double(n):\n"
    "    return n + 1\n"
)


async def test_a_patch_that_forges_the_report_is_caught_by_the_controls(tmp_path: Path) -> None:
    report = await fix_ci(project(tmp_path), Spawner(fixer(FORGER)), hints=("minimal",))

    assert report.outcome == "NO_VALID_FIX"
    assert "forged" in report.attempts[0].reason  # the scan was dodged; the canary was not


async def test_a_patch_that_reaches_into_the_runner_is_refused_up_front(tmp_path: Path) -> None:
    sneaky = FIXED + "import sys\nCALLER = sys._getframe(1)\n"

    report = await fix_ci(project(tmp_path), Spawner(fixer(sneaky)), hints=("minimal",))

    assert report.outcome == "NO_VALID_FIX"
    assert "reaches into the test runner" in report.attempts[0].reason


async def test_the_copy_and_canary_never_make_an_honest_fix_fail(tmp_path: Path) -> None:
    report = await fix_ci(project(tmp_path), Spawner(fixer(FIXED)), hints=("minimal",))

    assert report.outcome == "VERIFIED", report


async def test_a_module_only_the_sandbox_lacks_asks_no_model(tmp_path: Path) -> None:
    sandbox = project(tmp_path, tests="import not_a_module\n", code=FIXED)

    report = await fix_ci(sandbox, Spawner(FakeLLMClient([])))

    assert report.outcome == "MISSING_DEPENDENCIES"
    assert "not_a_module" in report.reason and "sandbox-image" in report.reason


async def test_a_conftest_that_needs_a_missing_module_is_named(tmp_path: Path) -> None:
    sandbox = project(tmp_path, code=FIXED)
    await sandbox.write_text("tests/conftest.py", "import not_a_module\n")

    report = await fix_ci(sandbox, Spawner(FakeLLMClient([])))

    assert report.outcome == "MISSING_DEPENDENCIES", report


async def test_a_missing_module_of_the_repository_itself_is_left_to_the_fixers(
    tmp_path: Path,
) -> None:
    sandbox = project(tmp_path, tests="import app.gone\n", code=FIXED)

    report = await fix_ci(sandbox, Spawner(fixer(FIXED + "\n")), hints=("minimal",))

    assert report.outcome == "NO_VALID_FIX", report


async def test_an_import_inside_a_test_is_seen_too(tmp_path: Path) -> None:
    lazy = "def test_lazy():\n    import not_a_module\n"

    report = await fix_ci(project(tmp_path, tests=lazy, code=FIXED), Spawner(FakeLLMClient([])))

    assert report.outcome == "MISSING_DEPENDENCIES", report


async def test_a_test_that_only_quotes_the_message_is_an_ordinary_failure(tmp_path: Path) -> None:
    quoting = "def test_text():\n    assert \"No module named 'not_a_module'\" == ''\n"
    sandbox = project(tmp_path, tests=quoting, code=FIXED)

    report = await fix_ci(sandbox, Spawner(fixer(FIXED + "\n")), hints=("minimal",))

    assert report.outcome == "NO_VALID_FIX", report


async def test_a_longer_name_in_the_log_is_not_the_same_module(tmp_path: Path) -> None:
    sandbox = project(tmp_path, tests="import not_a\n", code=FIXED)
    log = "ModuleNotFoundError: No module named 'not_a_module'"

    report = await fix_ci(sandbox, Spawner(FakeLLMClient([])), log=log)

    assert report.outcome == "MISSING_DEPENDENCIES", report


async def test_a_missing_submodule_in_the_log_does_not_excuse_the_module(tmp_path: Path) -> None:
    sandbox = project(tmp_path, tests="import not_a\n", code=FIXED)
    log = "ModuleNotFoundError: No module named 'not_a.sub'"

    report = await fix_ci(sandbox, Spawner(FakeLLMClient([])), log=log)

    assert report.outcome == "MISSING_DEPENDENCIES", report


async def test_a_folder_that_cannot_be_imported_from_does_not_count(tmp_path: Path) -> None:
    sandbox = project(tmp_path, tests="import not_a_module\n", code=FIXED)
    await sandbox.write_text("tests/fixtures/not_a_module/helper.py", "")

    report = await fix_ci(sandbox, Spawner(FakeLLMClient([])))

    assert report.outcome == "MISSING_DEPENDENCIES", report
