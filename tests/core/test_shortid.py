from drydock.core.shortid import short_id


def test_short_id_has_six_characters() -> None:
    assert len(short_id("20261229-082956-3cf8a8")) == 6
