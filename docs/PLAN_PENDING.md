# Plan: pending implementation issues

Drafted 2027-01-01. One branch and pull request per group, tests first.

## Wave 1 (parallel, separate files)

| Branch | Issue | Approach | Option rejected |
|---|---|---|---|
| `fix/secrets-and-verify-gate` | Credential in an unlisted filename reaches the model | Also check file **content** for key shapes when copying a repo; skip and report the file | A longer filename list alone: never complete |
| | Redaction misses unconfigured keys | Add common key shapes only | Entropy guessing: corrupts code shown to the agent |
| | Patch with no source change is "verified" | Require at least one changed file that is not a test or a document | Requiring `.py`: rejects real fixes to data or templates |
| `fix/durable-state` | Webhook work lost on restart | Write each accepted job to disk, remove it when done, reload on start | A database or queue service: too much for one user |
| | Two processes exceed the attempt limit | Lock file around read, change, write | A server process |
| | Concurrent `--resume` | One lock per run; the second resume stops with a message | Merging states |
| | Time limit uses up an attempt | Refund it, as provider errors already do | |
| `feature/issue-memory-and-prices` | Issue-triggered fixes use no memory or solo mode | Pass both through from settings | |
| | Dollar limits only work with Anthropic | Prices set by the user in settings; unknown stays "unpriced" | Built-in price guesses for other providers |
| | Code graph resolves some imports wrongly | Reproduce, then fix | |

## Wave 2

- OpenShell timeout reported as exit 137: reproduce, then fix.
- Try live: background commands in Docker, solo mode, review then PR, conflict fixing, MCP tools.
- Rerun benchmark cases hit by the old limits.

## Later (new features, each its own design)

- JavaScript projects: needs a way to stop a patch faking test results.
- Approving a plan and steering a run.
- Giving agents the code graph: measured no gain for finding files, so only with new evidence.

## Not doing without approval

- Network access for dependency installs (loosens the sandbox).
- Disabling git hooks on `ship --push` (documented behaviour).
