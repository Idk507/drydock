"""`drydock mcp-serve`: lets an MCP host (such as Claude Code) ask Drydock to fix an issue.

One tool, `fix_issue`, for a local repository. It runs the same pipeline as `drydock fix` and
returns the reproduction test and the patch; it changes no file in the repository.

What the caller (a model, which may have been talked into something) can't do:

- run anything unsandboxed: only the Docker sandbox is used, and there is no argument for it,
  for the image or for the policy;
- reach GitHub: this module has no GitHub client, so no PR, comment or push;
- point Drydock at any folder: the repository must be inside a root chosen when the server was
  started, because its files are copied into the sandbox and sent to the LLM provider;
- spend without limit: each run has `DRYDOCK_RUN_MAX_USD` / `_TOKENS` / `_MINUTES`, and only
  one runs at a time.

stdout is the protocol channel. The SDK points fd 1 at stderr while serving and logs to stderr;
nothing here prints. Settings are read at the first call, from Drydock's own `.env`.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import SecretStr, ValidationError

from drydock.cli_memory import open_memory
from drydock.config import ConfigError, Settings
from drydock.core.blackboard import Blackboard
from drydock.core.hooks import default_hooks
from drydock.core.messages import FrozenModel
from drydock.core.subagent import MeteredSpawner
from drydock.core.trace import Tracer, new_run_id, redact
from drydock.llm.client import LLMClient, LLMError
from drydock.llm.factory import create_client
from drydock.llm.pricing import cost_text
from drydock.memory.memory import Memory
from drydock.pipelines.fix_issue import FixReport, fix_issue
from drydock.sandbox.base import ExecSandbox, SandboxError
from drydock.sandbox.policy import SandboxPolicy
from drydock.sandbox.select import create_sandbox

GRACE_S = 120.0  # past the run limit, for test runs between agents to end
PROGRESS_EVERY_S = 10.0
MAX_ISSUE_CHARS = 100_000
MAX_FIELD_CHARS = 60_000

SandboxFactory = Callable[[Path, SandboxPolicy, Sequence[Path]], Awaitable[ExecSandbox]]


class McpFixResult(FrozenModel):
    stage: str  # VERIFIED means `patch` passed the checks
    reason: str
    test_path: str
    test_content: str
    patch: str
    cost: str
    run_dir: str  # holds the trace, and the whole patch as fix.patch


def build_server(
    roots: Sequence[Path],
    *,
    image: str = "drydock-sandbox",
    settings_factory: Callable[[], Settings] = Settings,
    client_factory: Callable[[Settings], LLMClient] = create_client,
    sandbox_factory: SandboxFactory | None = None,  # for tests; no caller can choose it
    progress_every_s: float = PROGRESS_EVERY_S,
) -> MCPServer:
    allowed = tuple(root.resolve() for root in roots)
    if not allowed:
        raise ValueError("at least one root folder is needed")
    server = MCPServer(
        "drydock",
        instructions=(
            "fix_issue writes a failing test for a bug or feature request and proposes a verified "
            "patch. "
            "It takes minutes, costs money, and never edits the repository: review the patch "
            "before applying it."
        ),
        log_level="WARNING",
    )
    busy = asyncio.Lock()

    @server.tool(name="fix_issue")
    async def fix_issue_tool(repo: str, issue: str, ctx: Context) -> McpFixResult:
        """Write a failing test for a bug or feature request and propose a verified
        patch, working inside a sandbox. `repo` is the repository's absolute path and
        `issue` the bug report or request. Can take many minutes. The repository is not changed."""
        path = _checked_repo(repo, allowed)
        if not issue.strip() or len(issue) > MAX_ISSUE_CHARS:
            raise ToolError(f"the issue must be 1 to {MAX_ISSUE_CHARS} characters")
        if busy.locked():
            raise ToolError("a fix is already running; wait for it to finish")
        async with busy:
            try:
                settings = settings_factory()
                client = client_factory(settings)
            except ConfigError as error:
                raise ToolError(f"Drydock is not configured: {redact(str(error))}") from None
            except ValidationError as error:
                problems = "; ".join(e["msg"] for e in error.errors(include_input=False))
                raise ToolError(f"Drydock is not configured: {problems}") from None
            if settings.runs_dir.resolve().is_relative_to(path):
                # The run's trace and patch would be written into the checkout.
                raise ToolError("DRYDOCK_RUNS_DIR is inside this repo; point it elsewhere")
            return await _run(
                path,
                issue.strip(),
                ctx,
                settings,
                client,
                image,
                sandbox_factory,
                progress_every_s,
            )

    return server


def _checked_repo(repo: str, allowed: Sequence[Path]) -> Path:
    # Refused unresolved: resolving \\host\share would already contact the host.
    if repo.startswith(("\\\\", "//")) or not Path(repo).is_absolute():
        raise ToolError("repo must be an absolute path on this machine")
    try:
        path = Path(repo).resolve(strict=True)
    except (OSError, ValueError):
        raise ToolError("repo does not exist") from None
    if not path.is_dir() or not any(path.is_relative_to(root) for root in allowed):
        where = ", ".join(str(root) for root in allowed)
        raise ToolError(f"repo must be a folder inside: {where} (see `mcp-serve --root`)")
    return path


async def _run(
    repo: Path,
    issue: str,
    ctx: Context,
    settings: Settings,
    client: LLMClient,
    image: str,
    sandbox_factory: SandboxFactory | None,
    progress_every_s: float,
) -> McpFixResult:
    values = (getattr(settings, name) for name in type(settings).model_fields)
    secrets = [v.get_secret_value() for v in values if isinstance(v, SecretStr)]
    run_id = new_run_id()
    run_dir = settings.runs_dir / run_id
    seconds = settings.run_max_minutes * 60
    try:
        tracer = Tracer.for_run(settings.runs_dir, run_id, secrets=secrets)
        board = Blackboard.open(settings.runs_dir, run_id)
        spawner = MeteredSpawner(
            client,
            tracer,
            max_usd=settings.run_max_usd,
            max_seconds=seconds,
            max_tokens=settings.run_max_tokens,
            hooks=default_hooks(tracer),
            caps=settings.caps(),
        )
        # The container ends itself shortly after the run must, should closing ever fail.
        policy = SandboxPolicy(
            image=image,
            exec_timeout_s=settings.exec_timeout_s,
            max_exec_timeout_s=settings.exec_max_timeout_s,
            lifetime_s=int(min(seconds + GRACE_S + 300, 86_400)),
        )

        async def work() -> FixReport:
            async with asyncio.timeout(seconds + GRACE_S):
                exclude = [settings.runs_dir]
                sandbox = (
                    await sandbox_factory(repo, policy, exclude)
                    if sandbox_factory
                    else await create_sandbox(
                        repo, policy, backend=settings.sandbox, exclude=exclude
                    )
                )
                try:
                    return await fix_issue(
                        issue, sandbox, spawner, board, memory=_memory(settings, repo, secrets)
                    )
                finally:
                    await sandbox.close()

        report = await _watched(work(), ctx, board, progress_every_s)
        return _result(report, run_dir, spawner, secrets)
    except TimeoutError:
        raise ToolError(
            f"stopped: the run went past DRYDOCK_RUN_MAX_MINUTES; see {run_dir}"
        ) from None
    except (LLMError, SandboxError, OSError, ValueError) as error:
        raise ToolError(redact(f"{type(error).__name__}: {error}", secrets)) from None
    except Exception as error:  # the SDK would log the traceback, secrets and all
        raise ToolError(f"Drydock failed ({type(error).__name__}); see {run_dir}") from None


def _memory(settings: Settings, repo: Path, secrets: list[str]) -> Memory | None:
    return open_memory(settings, repo, secrets)


async def _watched(
    work: Awaitable[FixReport], ctx: Context, board: Blackboard, every_s: float
) -> FixReport:
    """Run `work` in its own task, reporting progress. If the host cancels the call, cancel it
    once and wait: the SDK's cancellation would otherwise interrupt closing the sandbox too."""
    task = asyncio.ensure_future(work)
    try:
        elapsed = 0.0
        while not (await asyncio.wait([task], timeout=every_s))[0]:
            elapsed += every_s
            await ctx.report_progress(elapsed, message=f"stage: {board.stage}")
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.wait([task])  # no limit: the run slot stays taken until it ends


def _result(
    report: FixReport, run_dir: Path, spawner: MeteredSpawner, secrets: list[str]
) -> McpFixResult:
    def clean(text: str) -> str:
        text = redact(text, secrets)
        if len(text) <= MAX_FIELD_CHARS:
            return text
        return f"{text[:MAX_FIELD_CHARS]}\n[cut; see {run_dir}]"

    test_path = report.repro.test_path if report.repro else ""
    run_dir.mkdir(parents=True, exist_ok=True)
    if report.repro is not None:
        saved = run_dir / Path(test_path).name
        saved.write_text(report.test_content, encoding="utf-8", errors="replace")
    if report.fix is not None:
        (run_dir / "fix.patch").write_text(
            report.fix.diff, encoding="utf-8", errors="replace", newline="\n"
        )
    return McpFixResult(
        stage=report.stage,
        reason=clean(report.reason),
        test_path=test_path,
        test_content=clean(report.test_content),
        patch=clean(report.fix.diff) if report.fix else "",
        cost=cost_text(report.cost_usd, spawner.unpriced),
        run_dir=str(run_dir.resolve()),
    )


def serve(roots: Sequence[Path], *, image: str = "drydock-sandbox") -> None:
    """Serve over stdio until the host closes it."""
    asyncio.run(build_server(roots, image=image).run_stdio_async())


__all__ = ["McpFixResult", "build_server", "serve"]
