# Starting a fix from an issue

With `--fix-issues`, `steward-serve` runs `fix` for an issue when someone with **write access**:

- adds the `drydock` label (`--label` changes the name),
- assigns it to the bot account (`--assignee login`; off without it), or
- comments `@drydock fix` on a line of its own.

```powershell
uv run drydock steward-serve --github owner/name --fix-issues           # dry run: saves patches
uv run drydock steward-serve --github owner/name --fix-issues --push    # draft PRs and replies
```

Set up the server as in [GITHUB_APP.md](GITHUB_APP.md), and in addition subscribe to **Issues**,
give the token **Issues: Read and write** and **Contents** and **Pull requests: Read and write**.

For GitHub Actions instead of a server, see [examples/drydock-issue.yml](examples/drydock-issue.yml).
It uses `drydock issue-event`, which handles one event file written by GitHub.

## What happens

The fix runs on the default branch's head in a sandbox: reproduce, fix, verify, then review. Only
with `--push` does Drydock reply on the issue (started, then the draft PR link or why there is
none) and open the PR. It is always a draft and is never merged.

- The issue text is untrusted. The title and body are taken as they were when the fix was asked
  for; only maintainers' comments are added. Anyone can write an issue, so **read it before you
  label it**, and read the diff: your CI will run it.
- Each issue gets at most 3 attempts (`steward_max_attempts`; dry runs counted apart), and the same issue text is tried
  once. Add a comment and `@drydock fix` to try again.
- `@drydock stop` on the issue, from a writer, is permanent for it.
- Repeated deliveries, bots and Drydock's own comments are ignored.

## Limits

- Python with pytest or `unittest` only. No `--web`, plugins or MCP here.
- Memory across runs is used as in `drydock fix`, keyed to `owner/name` (`--no-memory` turns it off).
  The Actions example does not keep `runs/memory.db` between jobs, so there it starts empty.
- `--mode solo` on `steward-serve` or `issue-event` uses one agent instead of the pipeline.
- An edit to the issue between the request and GitHub building the event is read.
- The server saves an accepted job until it ends and runs it again after a restart, at most 3 starts. The requester's write access is checked again first. A job that has begun publishing its pull request is not run again: if none appeared, change the issue or add a comment, then ask again.
- Tested with a fake model and a fake GitHub only.
- In Actions, a PR opened with `GITHUB_TOKEN` does not start your CI workflows.
