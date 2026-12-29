"""Short forms of run ids, for display."""


def short_id(run_id: str) -> str:
    """The last six characters of a run id."""
    return run_id[-6:]
