import pytest
from src.drydock.e2e_words import initials

def test_initials_capitals():
    # The function should return capital letters according to the docstring
    assert initials("ada lovelace") == "AL"