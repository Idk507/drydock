---
name: python-unittest-repro
description: How to write a small unittest test that fails because of a reported bug and passes once fixed.
---
# Reproducing a bug with unittest

1. From the report, write down one input, what happens, and what should happen.
2. Read how the existing tests import the code, and copy that style. Read the function under
   test so you call it the way real callers do.
3. Write one new file, `tests/test_<topic>.py`, with one test case:

```python
import unittest

from package.module import function


class TestTopic(unittest.TestCase):
    def test_reported_behaviour(self):
        self.assertEqual(function(given), expected)
```

4. Run it with tests.run. The failure must come from the test method itself, not from an import,
   `setUp` or `setUpClass`.

- This project does not use pytest: no fixtures, no bare `assert` functions.
- If the report says an exception is the correct behaviour, use `self.assertRaises`.
