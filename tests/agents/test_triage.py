from drydock.agents.triage import TRIAGE


def test_triage_is_told_what_separates_a_bug_from_a_feature() -> None:
    # Live, a small model called "median of an even list is wrong" a feature, twice, and
    # `fix` stopped: the types were only named in the output schema.
    assert "a wrong result is a bug" in TRIAGE.system_prompt
