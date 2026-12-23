"""Throwaway module for an end-to-end check."""


def clamp(value: int, low: int, high: int) -> int:
    """`value`, kept within `low` and `high`."""
    return max(low, min(value, low))
