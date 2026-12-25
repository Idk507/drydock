# Running the Steward

The Steward watches pull requests for failing CI, fixes the failing **pytest** tests in a sandbox and,
only with `--push`, adds one commit to the PR's branch and comments what changed and how to undo it.

> **Read this before using `--push`.** The pushed commit is written by a model that was shown CI
> output, and your CI will run it, with whatever secrets CI gives same-repository branches. Drydock
> verifies that the tests pass, not that the code is harmless. Start with dry runs, use it on
> repositories where everyone with push access is trusted, and keep secrets out of PR workflows.

## What you need

- Docker, and the sandbox image built from `docker/sandbox.Dockerfile`.
- `uv sync --extra steward` (FastAPI and uvicorn, for the server).
- In Drydock's own `.env`: the LLM settings, `GITHUB_TOKEN` and, for the server,
  `GITHUB_WEBHOOK_SECRET`.

## One pull request, by hand

```powershell
uv run drydock steward --github owner/name --pr 12                 # dry run: saves a patch
uv run drydock steward --github owner/name --pr 12 --push          # commit, push, comment
```

## GitHub App setup

1. **Settings -> Developer settings -> GitHub Apps -> New GitHub App.**
2. **Webhook URL:** `https://<your public address>/webhook`. **Webhook secret:** a long random string,
   the same as `GITHUB_WEBHOOK_SECRET`. Generate one with
   `uv run python -c "import secrets; print(secrets.token_hex(32))"`. Keep SSL verification on.
3. **Repository permissions:**

   | Permission | Access | Why |
   |---|---|---|
   | Contents | Read (dry run) or Read and write (`--push`) | download the commit, push the fix |
   | Pull requests | Read and write | read the PR, comment |
   | Issues | Read | PR comments, where stop commands are |
   | Checks | Read | failed check annotations |
   | Metadata | Read | who has write access |

   Grant nothing else. In particular not **Workflows** or **Administration**.
4. **Subscribe to events:** Check run, Issue comment, Pull request.
5. Install the app on the one repository you want stewarded.

A plain repository webhook (Settings -> Webhooks, content type `application/json`, the same three
events) with a fine-grained token limited to that repository also works, and is simpler to start with.

**Tokens.** Drydock reads `GITHUB_TOKEN` and does not mint App installation tokens. An installation
token expires after an hour, so for a long-running server use a fine-grained personal access token,
or restart the server with a fresh token. Fine-grained tokens may not be able to read check
annotations; the check's summary from the webhook is used then.

## The server

```powershell
uv run drydock steward-serve --github owner/name           # dry run
uv run drydock steward-serve --github owner/name --push
```

It listens on `127.0.0.1:8787`. GitHub cannot reach that directly: put a TLS tunnel or reverse proxy
in front of it and forward only `POST /webhook`. `--host` changes the address; do that only behind a
firewall, since the server itself speaks plain HTTP.

## Stopping it

Someone with write access comments, on a line of its own:

```
@drydock stop
```

The stop is saved and is permanent for that pull request. A fix already running finishes, but
nothing is pushed. It is also read from the PR's comments at the start of a run and just before a
push, so it counts even if the webhook was missed. To allow the PR again, delete the comment and its
entry in `runs/steward/state.json`.

## What it will not do

- Act on forks, or push to the default branch, the PR's base branch, `main`, `master` or a protected
  branch. It never force-pushes or merges, and it refuses changes to `.github/`, tests and test
  configuration.
- Try the same commit twice, or more than 3 times per pull request (dry runs counted separately).
- Believe a delivery without a valid signature, or obey bots or people without write access.
- Run the repository's code outside the sandbox (no network, deny by default).

## Known limits

- Only Python with pytest. Lint, type or build failures end as "nothing fails here".
- The sandbox has only the packages in its image; a project with other dependencies can't be judged.
  Without `--image`, the image `sandbox-image` built for the base branch's `uv.lock` is used if
  there is one (images built with `--base` or `--tag` must be named).
- The code comes from GitHub's archive, which leaves out `export-ignore` paths and submodules.
- Merge conflicts and review comments are not handled.
- A pull request with 1,000 or more comments is skipped: a recent stop might not be among those read.
- The fixer can't edit tests, pytest configuration or `.github/`, but other files CI runs
  (`setup.py`, `noxfile.py`, a `Makefile`) are not protected: read the diff.
- The saved `.patch` file is not redacted, so that it still applies.
- One server per `runs` folder: two processes writing the state file at once can lose a change.
- A push made between Drydock's last check and its ref update is refused by GitHub (not a
  fast-forward). A branch rewound to an older commit in that same instant would be moved forward
  again.
- Jobs are held in memory: restarting the server drops the queued ones.
