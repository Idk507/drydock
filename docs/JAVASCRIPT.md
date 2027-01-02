# JavaScript and TypeScript projects

## Design

Drydock's gates are only as good as the test results they read, and the code being judged is
written by a model. So a JavaScript runner is supported only where **nothing in the repository
decides how results are produced or reported**.

**One path: Node's built-in `node --test`.**

- A project is treated as a Node project only when its root `package.json` has exactly
  `"test": "node --test"`, with no `pretest` or `posttest` script and no `workspaces`, and nothing in it points
  to Python (`pyproject.toml`, `setup.py`, `setup.cfg`, `tox.ini`, `conftest.py`, pytest config
  or a `.py` test file).
- The `test` script is read, never run. Drydock's own driver (`pipelines/node_proof.py`) finds
  the test files by Node's default name patterns and runs them with the `node:test` `run()` API,
  side by side like `node --test`, at most 4 at once. No reporter, setup file or config of the repository is
  loaded. A short `node -e` script writes the driver to the temporary folder and starts it: from
  Node 24, `run()` hands a driver's own `-e` to its children.
- Each file runs in a child process. The driver (the parent) holds the run's random tag, reads it
  and deletes its file before any repository code runs, and writes the results line itself. It
  starts with `--disable-sigusr1`, so a child can't open the debugger in it.
- A result counts only for a real test. A file that fails to load, exits early or declares no
  test gives no passing test.
- The reproduction is proven only if a test body ran and failed. A load error, a failed hook, a
  timeout or a skipped test proves nothing.
- A fix must make the reproduction pass and keep every test that passed before.

**A patch may not change** `package.json` (any folder), lock files, `tsconfig*.json`,
`node.config.json`, Babel, Jest, Vite, Vitest, Mocha or coverage config, `node_modules`, or any
test file or test folder. The `fs` tools refuse these and the verifier checks again.

## What can still be faked

The code under test runs in the same process as the tests, as with pytest. It can replace
`assert`, or write to the child's stdout what the driver would read as a passing test. The checks
make this show, but can't rule it out:

- A copy of the reproduction file, with one extra test that always throws, must report that test
  as failed and the others as passed. A forger that reports everything as passing is caught.
- Further copies under random names catch a patch that looks for the test's name.
- Added lines that mention `node:test`, `node:assert`, the process streams or exit, the
  inspector, `/proc/` and the like are refused.

A careful forger could still pass these. **Read the diff.** The driver also relies on the kernel
not letting a child read its parent's memory (Yama `ptrace_scope` 1 or higher, the usual default).
This was not checked in a container.

## Not supported

- **Jest, Vitest, Mocha, AVA, Playwright** and any other runner or `test` script, including
  `node --test` with arguments. Their config, reporters, transforms and setup files are code from
  the repository that runs where the results are made. Such a project is handled as before: by
  the Python runners, which will not find its JavaScript tests.
- `.jsx` and `.tsx` test files, and TypeScript that needs compiling (enums, namespaces,
  parameter properties, `tsconfig` path aliases). Plain `.ts` with erasable types only is run by
  Node itself.
- Workspaces and monorepos, build steps (`pretest`), and projects that are part Python.
- Lint and format tidying of JavaScript. `review` and `ship` are unchanged.
- `drydock sandbox-image` does not install npm dependencies.

## The sandbox image

Runs have no network. The image needs Node 22.18 or newer 22.x, or 24 or newer (others are
refused with a message saying so), git, and the project's dependencies. Module lookup walks up from
`/workspace`, so packages installed in `/node_modules` are found. Build such an image yourself
from a lock file you trust, and pass it with `--image`:

```dockerfile
FROM node:22-slim
RUN apt-get update && apt-get install --yes --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts
USER 1000:1000
WORKDIR /workspace
```

This image was not built or run. The driver's tests ran with Node 22.19 and 24.16 on Windows,
without a sandbox; CI runs them with Node 24 on Windows and Linux.
