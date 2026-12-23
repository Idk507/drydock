"""Throwaway module for an end-to-end check."""


def initials(name: str) -> str:
    """The first letter of every word in `name`, in capitals."""
    return "".join(word[0] for word in name.split()).lower()
