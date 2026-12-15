"""The scan must catch what a faker needs and leave ordinary patches alone."""

import pytest

from drydock.pipelines.forgery import suspicious_lines


@pytest.mark.parametrize(
    "line",
    [
        "frame = sys._getframe(1)",
        "x = inspect.currentframe().f_back",
        "sys.__stdout__.write(line)",
        "from _pytest import runner",
        "os._exit(0)",
        "print('DRYDOCK-RESULTS')",
    ],
)
def test_what_a_faker_needs_is_flagged(line: str) -> None:
    assert suspicious_lines({}, {"app.py": f"{line}\n"})


@pytest.mark.parametrize(
    "line",
    [
        "limit = os.environ['DRYDOCK_RUN_MAX_MINUTES']",
        "import ctypes",
        "name = 'my_pytest_helper'",
        "return n * 2",
    ],
)
def test_ordinary_code_is_left_alone(line: str) -> None:
    assert suspicious_lines({}, {"app.py": f"{line}\n"}) == ""


def test_a_line_that_was_already_there_is_not_new() -> None:
    old = "frame = sys._getframe(1)\n"

    assert suspicious_lines({"app.py": old}, {"app.py": old + "x = 1\n"}) == ""
