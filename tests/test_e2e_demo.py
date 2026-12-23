from drydock.e2e_demo import clamp


def test_clamp_keeps_a_value_inside_the_range() -> None:
    assert clamp(5, 0, 10) == 5
