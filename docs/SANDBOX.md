# Sandbox layer

Agents run untrusted, model-generated commands (`pip install`, `pytest`, arbitrary scripts) against an untrusted repo.
Everything goes through one interface. **The Docker and OpenShell backends are built.** Docker is the
default; OpenShell is opt-in (see 3.2). MXC is dropped: OpenShell is used instead.

## 1. Interface

`sandbox/base.py`:

```python
class Sandbox(Protocol):          # read access to one repository
    async def read_text(self, path: str) -> str: ...
    async def list_files(self) -> Sequence[str]: ...

class ExecSandbox(Sandbox, Protocol):   # isolated enough to change files and run code
    async def read_bytes(self, path: str) -> bytes: ...
    async def write_text(self, path: str, text: str) -> None: ...
    async def exec(self, argv: Sequence[str]) -> ExecResult: ...   # exit_code, stdout, stderr
    async def snapshot(self) -> "ExecSandbox": ...   # one independent copy per fixer
    async def close(self) -> None: ...
```

## 2. Unified policy (deny by default)

The built policy is the `SandboxPolicy` model in `sandbox/policy.py`: `network` (`none` or `allowlist`,
which Docker refuses), `allow_hosts`, memory, CPU, process, time, output and workspace limits, and the
image. The YAML file below, its `filesystem` rules and its `mode` are a **planned** design: no file is read.

```yaml
# .drydock/sandbox.yaml (planned)
filesystem:
  read_write: ["/workspace"]
  read_only:  ["/usr", "/opt/toolchains"]
  deny:       ["~/.ssh", "~/.aws", "%USERPROFILE%\\.ssh"]
network:
  mode: allowlist            # none | allowlist | open
  allow: ["pypi.org", "files.pythonhosted.org", "registry.npmjs.org"]
  allow_inference: false     # agent LLM calls happen on the host, never from inside the sandbox
                             # same for Tavily web search: host-side only, never allowlist api.tavily.com here
process:
  run_as_root: false
  max_cpu: 2
  max_memory_mb: 4096
  max_procs: 256
mode: enforce                # enforce | learn | permissive
```

Each provider translates the policy to its native form.
**If a backend can't enforce a rule, it must refuse to start**, not silently ignore it.

## 3. Backends

| Backend | Where it runs | How policy maps | Phase |
|---|---|---|---|
| **Docker** | Windows via Docker Desktop (WSL2 engine) | repo copied into a tmpfs workspace, `--network none` (an allowlist is refused; an egress proxy is planned), `--user`, `--cpus`, `--memory`, `--pids-limit`, `--cap-drop ALL`, `--read-only` rootfs | 2.1 (baseline) |
| **NVIDIA OpenShell** | Linux, so run inside **WSL2** on Windows | `openshell` CLI (`wsl -d Ubuntu --exec` on Windows); Landlock `hard_requirement`, uid 1000, no network rules (an allowlist is refused), see 3.1 | 2.2 |
| LocalUnsafe | host | none; lists the files the Docker provider copies, and tests | 1 |

### 3.1 OpenShell provider (`sandbox/openshell_provider.py`)

Written and run against `openshell` 0.1.7, Docker compute driver, Windows 11 with WSL2.

| Policy field | How it is enforced | Gap |
|---|---|---|
| `network="none"` | A policy without `network_policies` | `allowlist` is refused: not built |
| filesystem | Landlock: only `/workspace`, `/tmp`, `/dev/null` writable; the policy is read back | `/dev/shm` is not writable (it is under Docker), so `multiprocessing` locks fail |
| `cpus` | `--cpu`, confirmed in the cgroup | None |
| `memory_mb` | `--memory` is half: OpenShell adds as much swap. The sum is confirmed in the cgroup | Only half is RAM |
| `max_processes` | `RLIMIT_NPROC` on each command, set to `max_processes` above what uid 1000 already runs (OpenShell's own cap is 2048) | Looser than Docker: the number is shared, so a command can take what others free while it runs |
| `lifetime_s` | Main process `sleep`, `--no-keep` | None seen |
| `exec_timeout_s` | `timeout -s KILL` inside (the CLI's `--timeout` leaves the process running) | None seen |
| leftover processes | Killed one by one after each command (OpenShell refuses `kill -1`) until several passes find nothing and no pid was handed out; else the sandbox is deleted | A fork chain costs the sandbox |
| `workspace_mb`, `/tmp` size | **Not capped.** Checked after each command; over the limit, the sandbox is deleted | One command can fill the host's Docker disk. `create` refuses without `accept_disk_gap=True` |

A hard disk cap would need a gateway change (`allow_driver_config`), which the provider does not
make. A snapshot is a `tar` of `/workspace` into a second sandbox; `/tmp` is not carried over.

Background commands (`shell.start`, `shell.poll`, `shell.stop`) are Docker-only: here every
command ends by killing all other processes. Under Docker, while one runs, the cleanup after other
commands spares only the sessions the background commands lead.

### 3.2 Choosing a backend

Set `DRYDOCK_SANDBOX=openshell` (environment or Drydock's `.env`; the default is `docker`). Every
command that runs a repository then uses it, through `sandbox/select.py`, and prints a warning
that disk use is not capped. Setting it is what accepts that gap. Nothing falls back to Docker.

```powershell
$env:DRYDOCK_SANDBOX="openshell"
```

- The image must be in the Docker engine that WSL sees. A project's dependency image
  (`sandbox-image`) may not work: two started and imported their packages (2026-12-26), no
  project suite has been run in one. If one fails to start, the error says so.
  It is never swapped for the base image.
- `sandbox-image` still builds with Docker on the host.
- `python -m drydock.eval.swebench_lite` is Docker only: a model run refuses `openshell`.

> OpenShell is new (2026) and its API changes. Check docs.nvidia.com/openshell before changing
> the provider.

## 4. Why two backends is a resume story (planned)

- **Docker** shows you can do isolation with plain primitives.
- **OpenShell** shows *out-of-process* policy enforcement (the agent can't talk its way out).

## 5. Tests every backend must pass

`tests/sandbox/test_conformance.py` covers today: running code in the repo, secrets not copied, no
network, read-only root filesystem, non-root user, write and read, independent snapshots, a host
file outside the repo, a timeout that leaves no child process, and a fork bomb (Docker only). The
other cases run on Docker and on OpenShell, and more cases cover what the OpenShell provider
enforces itself. The list below is the target; the allowlist item is not in that file.

1. Can read/write inside `/workspace`.
2. Cannot read a denied path (e.g. a fake `~/.ssh/id_rsa` planted on the host).
3. `curl https://example.com` fails when network is `none`; `pip download` works when PyPI is allowlisted.
4. Fork bomb is contained by `max_procs`.
5. Timeout kills the process tree.
6. `snapshot()` → two sandboxes diverge independently.
