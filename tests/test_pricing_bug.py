def test_cost_text_unpriced_zero():
    from drydock.llm.pricing import cost_text

    # This should show "unknown" when a call is unpriced and has zero cost,
    # but currently it shows "$0.0000".
    assert cost_text(0.0, True) == "unknown"
