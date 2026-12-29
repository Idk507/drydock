"""docs/examples/drydock-issue.yml, which people copy as it is. Read as text: no YAML parser."""

import re
from pathlib import Path

EXAMPLE = Path(__file__).parent.parent / "docs" / "examples" / "drydock-issue.yml"


def workflow() -> str:
    return EXAMPLE.read_text(encoding="utf-8")


def test_attempts_and_stops_are_saved_after_a_failed_run_too() -> None:
    text = workflow()

    assert "uses: actions/cache@" not in text  # it saves only when the job succeeded
    assert re.search(r"- uses: actions/cache/save@\S+\n\s+if: always\(\)\n", text)


def test_a_strangers_comment_cannot_displace_a_waiting_run() -> None:
    text = workflow()

    # Workflow-wide, every comment would join the group and replace the run waiting in it.
    assert not re.search(r"(?m)^concurrency:", text)
    assert re.search(r"(?m)^    concurrency:", text)
    assert "github.event.comment.author_association" in text


def test_no_event_text_is_pasted_into_a_script() -> None:
    assert not re.search(r"run:.*\$\{\{", workflow())
