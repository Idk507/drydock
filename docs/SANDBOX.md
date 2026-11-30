# Sandbox layer

Agents run untrusted, model-generated commands (`pip install`, `pytest`, arbitrary scripts) against an untrusted repo.
Everything goes through one interface with three real backends.

## 1. Interface

```python
class SandboxProvider(Protocol):
    name: str
    async def create(self, policy: SandboxPolicy, workspace: Path) -> "Sandbox": ...

class Sandbox(Protocol):
    id: str
    async def exec(self, cmd: list[str], *, cwd: str = "/workspace", timeout_s: int = 300,
                   env: dict[str, str] | None = None) -> ExecResult: ...   # stdout, stderr, exit_code, duration
    async def read_file(self, path: str) -> str: ...
    async def write_file(self, path: str, content: str) -> None: ...
    async def snapshot(self) -> str: ...          # used to fork one repro state into K fixer sandboxes
    async def destroy(self) -> None: ...
```

## 2. Unified policy (deny by default)

```yaml
# .drydock/sandbox.yaml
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
mode: enforce                # enforce | learn | permissive   (mirrors MXC's operating modes)
```

`policy.py` validates this, then each provider translates it to its native form.
Map-ability is checked by a test: **if a backend can't enforce a rule, it must refuse to start**, not silently ignore it.

## 3. Backends

| Backend | Where it runs | How policy maps | Phase |
|---|---|---|---|
| **Docker** | Windows via Docker Desktop (WSL2 engine) | bind-mount workspace, `--network none` or custom network + egress proxy, `--user`, `--cpus`, `--memory`, `--pids-limit`, `--cap-drop ALL`, `--read-only` rootfs | 2.1 (baseline) |
| **NVIDIA OpenShell** | Linux, so run inside **WSL2** on Windows | Declarative YAML policy; filesystem (Landlock), process (seccomp, unprivileged), network (hot-reloadable allowlist), inference routing. Drive the `openshell` CLI (`uv tool install -U openshell`, `openshell sandbox create ...`) from the provider | 2.2 |
| **Microsoft Execution Containers (MXC)** | Native Windows 11 (also macOS/Linux process containers) | JSON policy across containment / process / filesystem / network / UI; backends: process container (AppContainer), session container, WSL container, MicroVM (experimental); modes: enforcement / learning / permissive | 2.3 |
| LocalUnsafe | host | none, tests only, needs `--i-know-this-is-unsafe` | 1 |

> ⚠️ OpenShell and MXC are new (2026) and their APIs change. When implementing 2.2 / 2.3, have Claude Code read the
> current docs and samples first (github.com/microsoft/mxc, docs.nvidia.com/openshell) and write the provider against
> what's actually there. Treat the mappings above as the design intent, not exact field names.

## 4. Why three backends is a resume story

- **Docker** shows you can do isolation with plain primitives.
- **OpenShell** shows *out-of-process* policy enforcement (the agent can't talk its way out).
- **MXC** shows OS-native containment on Windows, plus **learn mode**: run once in `learn`, collect the activity
  report, auto-generate a tight policy for that repo. That's a feature you can demo (`drydock sandbox learn`).

## 5. Tests every backend must pass (`tests/sandbox/test_conformance.py`)

1. Can read/write inside `/workspace`.
2. Cannot read a denied path (e.g. a fake `~/.ssh/id_rsa` planted on the host).
3. `curl https://example.com` fails when network is `none`; `pip download` works when PyPI is allowlisted.
4. Fork bomb is contained by `max_procs`.
5. Timeout kills the process tree.
6. `snapshot()` → two sandboxes diverge independently.
