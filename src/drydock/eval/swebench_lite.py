"""Run `fix_issue` on a subset of SWE-bench-Lite and grade the patches by the dataset's tests.

    uv run python -m drydock.eval.swebench_lite lite.jsonl --repos C:\\swe\\repos `
        --image "my-swe:{instance_id}" --report out\\swe.html

Nothing is downloaded: the dataset (JSONL, one instance per line), a clone of each repository
(`<repos>\\<owner>__<name>`) and the sandbox images with the dependencies are the user's.

Grading follows the SWE-bench harness: the patch goes onto the base commit, the test files that
`test_patch` touches are replaced by its versions, and an instance is resolved only if every
FAIL_TO_PASS and PASS_TO_PASS test succeeds. It is not the official harness: scores are not
comparable with published ones. The images are not the official ones, and only repositories
tested with plain pytest can be run.

The agents only ever see `problem_statement`. `patch` is used by `--gold` alone, which grades the
reference fix without any model call, to show whether an image can pass an instance at all.
"""

import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
)

from drydock.agents.fixer import HINTS
from drydock.config import ConfigError, Settings
from drydock.core.hooks import default_hooks
from drydock.core.programs import find_program
from drydock.core.subagent import MeteredSpawner, Spawner
from drydock.core.trace import Tracer, new_run_id, redact, traced_run
from drydock.eval.report import check_report_path, new_eval_run, save_report
from drydock.eval.run import (
    GRACE_S,
    CaseResult,
    History,
    SandboxFactory,
    git_apply,
    summary,
    why_stopped,
)
from drydock.llm.client import LLMError
from drydock.llm.factory import create_client
from drydock.pipelines.fix_issue import fix_issue
from drydock.pipelines.solo import solve_issue
from drydock.sandbox.base import ExecSandbox, SandboxError
from drydock.sandbox.docker_provider import DockerSandbox
from drydock.sandbox.policy import SandboxPolicy
from drydock.tools.codegraph import code_graph

SUBSET_SIZE = 50
# django and sympy have their own test runners and test names. pytest's own repository can't be
# graded either: the grading script imports the image's pytest before the repository's.
UNSUPPORTED_REPOS = frozenset({"django/django", "sympy/sympy", "pytest-dev/pytest"})
DEFAULT_IMAGE = "drydock-sandbox"

# Creates the sandbox factory for one instance (each may need its own image).
ImageFactory = Callable[["Instance"], SandboxFactory]


class Instance(BaseModel):
    """One dataset line. Fields this runner has no use for (hints_text, ...) are dropped."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    # These three end up in paths, image names and git command lines.
    instance_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    repo: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
    base_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    problem_statement: str
    test_patch: str
    fail_to_pass: tuple[str, ...] = Field(alias="FAIL_TO_PASS", min_length=1)
    pass_to_pass: tuple[str, ...] = Field(alias="PASS_TO_PASS")
    patch: str = ""  # the reference fix: for --gold only
    version: str = ""

    @field_validator("fail_to_pass", "pass_to_pass", mode="before")
    @classmethod
    def _decode(cls, value: object) -> object:
        # The published dataset holds each list as a string of JSON.
        return json.loads(value) if isinstance(value, str) else value

    @property
    def folder(self) -> str:
        return self.repo.replace("/", "__")


def load_instances(path: Path) -> list[Instance]:
    instances: list[Instance] = []
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                instances.append(Instance.model_validate_json(line))
            except (ValidationError, json.JSONDecodeError) as error:
                raise ValueError(f"{path} line {number}: {str(error)[:300]}") from None
    if len({i.instance_id for i in instances}) != len(instances):
        raise ValueError(f"{path} has the same instance_id twice")
    return instances


def select_subset(instances: Sequence[Instance], size: int = SUBSET_SIZE) -> list[Instance]:
    """The same `size` runnable instances every time, whatever the file's order: sorted by a hash
    of the id, so no repository is favoured by its name."""
    runnable = [i for i in instances if i.repo not in UNSUPPORTED_REPOS]
    order = sorted(runnable, key=lambda i: hashlib.sha256(i.instance_id.encode()).hexdigest())
    return order[:size]


async def _git(*args: str) -> tuple[int, str]:
    """git on the host, on the user's clone and our own copies of it. No repository code runs:
    a clone brings no hooks or configuration with it."""
    program = find_program("git")
    if program is None:
        raise SandboxError("git was not found")
    try:
        process = await asyncio.create_subprocess_exec(
            program,
            "-c",
            "core.autocrlf=false",
            "-c",
            "core.longpaths=true",
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        raise SandboxError("git was not found") from None
    _, err = await process.communicate()
    return process.returncode or 0, err.decode("utf-8", errors="replace").strip()[-500:]


async def has_commit(clone: Path, commit: str) -> bool:
    return (await _git("-C", str(clone), "cat-file", "-e", f"{commit}^{{commit}}"))[0] == 0


async def checkout(clone: Path, commit: str, target: Path) -> None:
    """A copy of `clone` at `commit` in `target`. The user's clone is only read."""
    for args in (
        ("clone", "--quiet", "--shared", "--no-checkout", str(clone), str(target)),
        ("-C", str(target), "checkout", "--quiet", "--detach", commit),
    ):
        code, err = await _git(*args)
        if code != 0:
            raise SandboxError(f"git {args[0]} failed: {err}")


_PATCHED = re.compile(r"^diff --git a/(.+?) b/(.+)$", re.MULTILINE)


async def apply_tests(root: Path, instance: Instance) -> bool:
    """Put `test_patch` on `root`. The files it touches are first reset to the base commit, so a
    model's edits to them don't count."""
    paths = {path for pair in _PATCHED.findall(instance.test_patch) for path in pair}
    for path in sorted(paths):
        if ".." in Path(path).parts or Path(path).is_absolute():
            return False
        source = f"{instance.base_commit}:{path}"
        if (await _git("-C", str(root), "cat-file", "-e", source))[0] == 0:
            code, _ = await _git("-C", str(root), "checkout", instance.base_commit, "--", path)
            if code != 0:
                return False
        else:
            (root / path).unlink(missing_ok=True)
    return await git_apply(root, instance.test_patch)


_MARK = "DRYDOCK-GRADE"
_SCRIPT = f"""
import json, os, sys
import pytest  # before the repo is on sys.path, so no repo file can stand in for it

def run():
    # Read and deleted before any repo code is imported, so that code can't repeat it.
    with open(sys.argv[1], encoding="ascii") as handle:
        nonce = handle.read().strip()
    os.remove(sys.argv[1])
    paths = sys.argv[2:]
    del sys.argv[1:]
    status = {{}}

    class Grade:
        def pytest_runtest_logreport(self, report):
            xfail = hasattr(report, "wasxfail")
            if report.failed:
                status[report.nodeid] = "failed"
            elif report.skipped:
                status.setdefault(report.nodeid, "xfailed" if xfail else "skipped")
            elif report.when == "call":
                status.setdefault(report.nodeid, "xpassed" if xfail else "passed")

    sys.path.insert(0, ".")
    if os.path.isdir("src"):
        sys.path.insert(1, "src")
    options = ["-q", "-p", "no:cacheprovider", "--continue-on-collection-errors"]
    pytest.main(options + paths, plugins=[Grade()])
    out = sys.__stdout__
    out.write(chr(10) + "{_MARK} " + nonce + " " + json.dumps(status) + chr(10))
    out.flush()
    os._exit(0)

run()
"""


async def test_statuses(sandbox: ExecSandbox, paths: Sequence[str]) -> dict[str, str] | None:
    """Each test's outcome, or None if the run did not report."""
    nonce = uuid4().hex
    tag_file = f".drydock-tag-{uuid4().hex}"
    await sandbox.write_text(tag_file, nonce)
    result = await sandbox.exec(["python", "-P", "-c", _SCRIPT, tag_file, *paths])
    prefix = f"{_MARK} {nonce} "
    found = [line for line in result.stdout.splitlines() if line.startswith(prefix)]
    if result.timed_out or len(found) != 1:
        return None
    try:
        status = json.loads(found[0].removeprefix(prefix))
    except json.JSONDecodeError:
        return None
    return status if isinstance(status, dict) else None


def unmet(instance: Instance, status: dict[str, str]) -> list[str]:
    """The required tests that did not succeed, as the SWE-bench harness judges them: a missing
    test fails; an expected failure succeeds; a skip is fine only for a PASS_TO_PASS test; an
    unexpected pass counts neither way."""

    def outcomes(name: str) -> set[str]:
        if name in status:
            return {status[name]}
        # The dataset cuts some parametrized names short, at a space in the parameter.
        if name.count("[") > name.count("]"):
            return {value for key, value in status.items() if key.startswith(name)}
        return set()

    failed: list[str] = []
    for names, fine in (
        (instance.fail_to_pass, {"passed", "xfailed", "xpassed"}),
        (instance.pass_to_pass, {"passed", "xfailed", "xpassed", "skipped"}),
    ):
        for name in names:
            found = outcomes(name)
            if not found or not found <= fine:
                failed.append(name)
    return failed


async def grade(
    instance: Instance, clone: Path, diff: str, create: SandboxFactory, workdir: Path
) -> tuple[bool, str]:
    """(resolved, why not) for `diff` on a fresh checkout."""
    root = workdir / "graded"
    await checkout(clone, instance.base_commit, root)
    if not await git_apply(root, diff):
        return False, "the patch does not apply"
    if not await apply_tests(root, instance):
        return False, "test_patch does not apply"
    names = (*instance.fail_to_pass, *instance.pass_to_pass)
    files = sorted({name.split("::")[0] for name in names})
    if any(f.startswith("-") or not f.endswith(".py") for f in files):
        return False, "the test names are not pytest node ids"
    sandbox = await create(root)
    try:
        present = set(await sandbox.list_files())
        status = await test_statuses(sandbox, [f for f in files if f in present])
    finally:
        await sandbox.close()
    if status is None:
        return False, "the tests did not report results"
    if failed := unmet(instance, status):
        return False, f"{len(failed)} required test(s) did not pass, e.g. {failed[0]}"
    return True, ""


async def evaluate_instance(
    instance: Instance,
    repos: Path,
    create: SandboxFactory,
    spawner: Spawner | None,
    runs_dir: Path,
    *,
    hints: tuple[str, ...] = tuple(HINTS),
    mode: str = "pipeline",
    graph: bool = False,
) -> CaseResult:
    """Without a `spawner`, grade the reference patch instead of running the agents."""
    started = time.monotonic()
    metered: MeteredSpawner | None = None
    board: History | None = None
    stage, reason, resolved = "ERROR", "", False
    try:
        clone = repos / instance.folder
        if not clone.is_dir() or not await has_commit(clone, instance.base_commit):
            raise SandboxError(f"no clone with {instance.base_commit[:10]} at {clone}")
        with TemporaryDirectory(prefix="drydock-swe-") as folder:
            work = Path(folder)
            diff: str | None = instance.patch
            if spawner is None:
                stage = "GOLD"
            else:
                if isinstance(spawner, MeteredSpawner):
                    metered = spawner.fresh()  # each instance is one run, with the run's limits
                else:
                    metered = MeteredSpawner(
                        spawner.client,
                        spawner.tracer,
                        hooks=spawner.hooks,
                        skills=spawner.skills,
                        caps=spawner.caps,
                    )
                opened = History.open(runs_dir, new_run_id())
                assert isinstance(opened, History)
                board = opened
                repo = work / "base"
                await checkout(clone, instance.base_commit, repo)
                with traced_run(
                    metered.tracer,
                    runs_dir / board.run_id,
                    repo=instance.repo,
                    issue=instance.instance_id,
                ):
                    sandbox = await create(repo)
                    try:
                        async with code_graph(
                            repo, sandbox, enabled=graph, tracer=metered.tracer
                        ) as code_tools:
                            if mode == "solo":
                                report = await solve_issue(
                                    instance.problem_statement,
                                    sandbox,
                                    metered,
                                    board,
                                    code_tools=code_tools,
                                )
                            else:
                                report = await fix_issue(
                                    instance.problem_statement,
                                    sandbox,
                                    metered,
                                    board,
                                    hints=hints,
                                    code_tools=code_tools,
                                )
                    finally:
                        await sandbox.close()
                stage, reason = report.stage, why_stopped(report)
                diff = report.fix.diff if report.fix else None
            if diff is not None:
                resolved, why = await grade(instance, clone, diff, create, work)
                reason = why or reason
    except (LLMError, SandboxError, OSError) as error:
        stage, reason = "ERROR", str(error)
    return CaseResult(
        name=instance.instance_id,
        stage=stage,
        resolved=resolved,
        reason=reason,
        cost_usd=metered.cost_usd if metered else 0.0,
        unpriced=metered.unpriced if metered else False,
        seconds=time.monotonic() - started,
        tokens=sum(metered.used_tokens) if metered else 0,
        reached=tuple(board.passed) if board else None,
    )


async def evaluate(
    instances: Sequence[Instance],
    repos: Path,
    images: ImageFactory,
    spawner: Spawner | None,
    runs_dir: Path,
    *,
    hints: tuple[str, ...] = tuple(HINTS),
    mode: str = "pipeline",
    done: Callable[[Sequence[CaseResult]], None] | None = None,
    graph: bool = False,
) -> list[CaseResult]:
    """One instance at a time. `done` gets the results so far after each, to save them."""
    results: list[CaseResult] = []
    for instance in instances:
        seconds = spawner.max_seconds if isinstance(spawner, MeteredSpawner) else None
        started = time.monotonic()
        try:
            async with asyncio.timeout(None if seconds is None else seconds + GRACE_S):
                result = await evaluate_instance(
                    instance,
                    repos,
                    images(instance),
                    spawner,
                    runs_dir,
                    hints=hints,
                    mode=mode,
                    graph=graph,
                )
        except TimeoutError:
            result = CaseResult(
                name=instance.instance_id,
                stage="ERROR",
                resolved=False,
                reason="timed out",
                unpriced=spawner is not None,  # what it spent is lost: never show it as free
                seconds=time.monotonic() - started,
            )
        results.append(result)
        if done is not None:
            done(results)
    return results


def docker_images(template: str, timeout_s: float) -> ImageFactory:
    """`template` may use {instance_id}, {repo} (as owner__name) and {version}."""

    def images(instance: Instance) -> SandboxFactory:
        async def create(source: Path) -> ExecSandbox:
            try:
                policy = SandboxPolicy(
                    image=template.format(
                        instance_id=instance.instance_id,
                        repo=instance.folder,
                        version=instance.version,
                    ),
                    exec_timeout_s=timeout_s,
                    lifetime_s=4 * 3600,
                    memory_mb=4096,
                    cpus=2,
                    workspace_mb=2048,
                )
            except ValidationError as error:
                raise SandboxError(f"bad image or limit: {error}") from None
            return await DockerSandbox.create(source, policy)

        return create

    return images


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m drydock.eval.swebench_lite",
        description="Run `fix` on a SWE-bench-Lite subset. Calls your model many times. "
        "Always uses the Docker sandbox.",
    )
    parser.add_argument("dataset", type=Path, help="SWE-bench-Lite as JSONL")
    parser.add_argument("--repos", type=Path, required=True, help="folder of owner__name clones")
    parser.add_argument("--report", type=Path, required=True, help=".html; .csv and .json too")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="sandbox image, or a template")
    parser.add_argument("--limit", type=int, default=SUBSET_SIZE, help="size of the subset")
    parser.add_argument("--instance", action="append", help="run only these ids (repeatable)")
    parser.add_argument("--fixers", type=int, choices=range(1, len(HINTS) + 1), default=len(HINTS))
    parser.add_argument(
        "--mode", choices=("pipeline", "solo"), default="pipeline", help="solo: one agent"
    )
    parser.add_argument("--exec-timeout", type=float, default=900, help="seconds per command")
    parser.add_argument("--gold", action="store_true", help="grade the reference patches; no model")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    try:
        check_report_path(args.report)
        instances = load_instances(args.dataset)
        if args.instance:
            by_id = {i.instance_id: i for i in instances if i.repo not in UNSUPPORTED_REPOS}
            if unknown := sorted(set(args.instance) - set(by_id)):
                raise ValueError(f"not in the file, or not runnable: {', '.join(unknown)}")
            chosen = [by_id[name] for name in dict.fromkeys(args.instance)]
        else:
            chosen = select_subset(instances, args.limit)
        if not chosen:
            raise ValueError("no runnable instance in the file")
        if not args.repos.is_dir():
            raise ValueError(f"not a folder: {args.repos}")
        skipped = sum(i.repo in UNSUPPORTED_REPOS for i in instances)
        print(f"{len(chosen)} of {len(instances)} instances ({skipped} can't be run here)")

        run_id = new_run_id()
        secrets: list[str] = []
        spawner: MeteredSpawner | None = None
        runs_dir, provider = Path("runs"), "none (gold patches)"
        graph = False
        if not args.gold:
            # Only a model run reads the settings, and so `.env`.
            settings = Settings()
            if settings.sandbox != "docker":
                raise ValueError(
                    "SWE-bench runs need per-instance dependency images and a disk limit: "
                    "they only run with DRYDOCK_SANDBOX=docker"
                )
            values = (getattr(settings, name) for name in type(settings).model_fields)
            secrets = [v.get_secret_value() for v in values if isinstance(v, SecretStr)]
            tracer = Tracer.for_run(settings.runs_dir, run_id, secrets=secrets)
            spawner = MeteredSpawner(
                create_client(settings),
                tracer,
                max_usd=settings.run_max_usd,
                max_seconds=settings.run_max_minutes * 60,
                max_tokens=settings.run_max_tokens,
                hooks=default_hooks(tracer),
                caps=settings.caps(),
            )
            runs_dir, provider = settings.runs_dir, settings.llm_provider
            graph = settings.code_graph
        how = "mode=solo" if args.mode == "solo" else f"fixers={args.fixers}"
        if args.gold:  # neither mode ran
            how = "gold patches"
        if graph:
            how += ", code graph on"
        variant = f"SWE-bench-Lite subset of {len(chosen)}, {how}, {args.image}"

        def save(results: Sequence[CaseResult]) -> None:
            run = new_eval_run("fix", results, run_id=run_id, provider=provider, variant=variant)
            save_report(run, args.report, secrets)

        results = asyncio.run(
            evaluate(
                chosen,
                args.repos,
                docker_images(args.image, args.exec_timeout),
                spawner,
                runs_dir,
                hints=tuple(HINTS)[: args.fixers],
                mode=args.mode,
                done=save,
                graph=graph,
            )
        )
    except (ConfigError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    text = redact(summary(results), secrets)
    print("".join(c for c in text if c in "\n\t" or c.isprintable()))
    print(f"report: {args.report} (and .csv, .json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
