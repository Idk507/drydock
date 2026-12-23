---
name: jest-repro
description: Load before writing a test for any JavaScript bug. The test is a pytest file that runs node.
---
Drydock only accepts a pytest file, so write `tests/test_<name>.py` and let it run the JavaScript
with node. Expect what you would in `expect(actual).toEqual(expected)`, written with `node:assert`:

```python
import shutil
import subprocess
import uuid

import pytest

SCRIPT = """
const assert = require('node:assert/strict');
const { add } = require('./src/math');
assert.deepEqual(add(1, 1), 2);
console.log(process.argv[1]);
"""


def test_reported_bug():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed in this sandbox")
    mark = uuid.uuid4().hex
    done = subprocess.run(
        [node, "-e", SCRIPT, mark], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert mark in done.stdout, "the script ended before its assertions finished"
```

Rules:
- Keep both final asserts. Without the mark, a `process.exit(0)` in the code would look like a pass.
- ES modules: use `node --input-type=module -e` and `await import('./src/math.js')`.
- The failure must be the assertion from the issue, not "Cannot find module" or a syntax error.
  Read the test output before you submit.
- If the test is skipped, node is missing: say so in your explanation. Don't fake a failure.

Existing Jest tests are only checked if your file also runs them. If `shutil.which("jest")`
finds Jest, add a second test that runs `[jest, "--ci"]` and asserts exit code 0. Keep it only if
it passes before any fix, and skip it when Jest is missing. Don't try to install anything.
