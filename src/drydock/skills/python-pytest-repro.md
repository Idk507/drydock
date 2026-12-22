---
name: python-pytest-repro
description: How to write a small pytest that fails because of a reported bug and passes once fixed.
---
# Reproducing a bug with pytest

1. From the report, write down one input, what happens, and what should happen.
2. Read how the existing tests import the code, and copy that style. Read the function under
   test so you call it the way real callers do.
3. Write one new file, `tests/test_<topic>.py`, with one test function:

```python
from package.module import function


def test_function_handles_the_reported_case():
    assert function(reported_input) == expected_output
```

4. Run only that file with tests.run and read why it failed.

## What counts as reproduced

- The test body ran and failed: an assertion, or the exception from the report.
- An import, syntax or fixture error does not count. Fix the test, not the code under test.
- A pass means the input or the expectation is wrong. Re-read the report.

## Pitfalls

- Assert the correct behaviour, not the current one, so the test passes after the fix.
- If the report says an exception is the correct behaviour, use `pytest.raises`.
- For a crash, just make the call and assert on its result; let the exception fail the test.
- No network, sleeping, real clock or random data. Use `tmp_path` and `monkeypatch` instead.
- Don't assert on wording or ordering that the report doesn't ask for: a correct fix may differ.
