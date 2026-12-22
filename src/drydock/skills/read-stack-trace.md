---
name: read-stack-trace
description: How to read a Python traceback or pytest failure and find where the fault starts.
---
# Reading a Python traceback

1. Start at the bottom: the last line is the exception type and message.
2. Frames are listed oldest first, so the last frame is where it was raised.
3. Walk upwards to the last frame in the project's own code. Library and standard-library frames
   usually only show that the project passed them something bad.
4. Raising is not causing. A `None`, wrong type or missing key was produced earlier: find where
   that value came from and check there.

## Chains and groups

- "During handling of the above exception" or "direct cause": read the first traceback too; it
  is usually the real one.
- `ExceptionGroup` (from `asyncio.TaskGroup`): each numbered sub-exception has its own frames.

## In pytest output

- Lines starting with `E` are the failure; `>` marks the line that was running.
- `file.py:12: AssertionError` under the block gives the location.
- "ERROR at setup of" or "collected 0 items / 1 error" means a fixture or an import failed, not
  the code path you meant to test.

A traceback in an issue may come from an older version: check line numbers against the files.
