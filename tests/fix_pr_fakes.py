"""What the `fix --open-pr` tests share: a verified fix, a repository and reviewer scripts."""

from collections.abc import Sequence

from drydock.agents.reproducer import Repro
from drydock.core.agent import SUBMIT_TOOL
from drydock.llm.client import LLMResponse
from drydock.llm.fake import FakeLLMClient
from drydock.pipelines.fix_issue import FixReport
from drydock.pipelines.verify import Attempt, FileChange
from drydock.sandbox.base import ExecResult, SandboxError


class Repo:
    def __init__(
        self, files: dict[str, str] | None = None, made: "list[Repo] | None" = None
    ) -> None:
        self.files = dict(files if files is not None else {"a.py": "return 0\n"})
        self.closed = False
        self.made = made if made is not None else []  # every copy, to check they are closed
        self.made.append(self)

    async def read_text(self, path: str) -> str:
        if path not in self.files:
            raise SandboxError(f"no such file: {path}")
        return self.files[path]

    async def list_files(self) -> Sequence[str]:
        return sorted(self.files)

    async def read_bytes(self, path: str) -> bytes:
        return (await self.read_text(path)).encode()

    async def write_text(self, path: str, text: str) -> None:
        self.files[path] = text

    async def exec(self, argv: Sequence[str]) -> ExecResult:
        return ExecResult(exit_code=127, stdout="", stderr="ruff: not found")

    async def snapshot(self) -> "Repo":
        return Repo(self.files, self.made)

    async def close(self) -> None:
        self.closed = True


def verified(cost_usd: float = 0.0) -> FixReport:
    change = FileChange(path="a.py", before="return 0\n", after="return 1\n")
    return FixReport(
        stage="VERIFIED",
        repro=Repro(test_path="tests/test_a.py", explanation="e"),
        test_content="def test_a(): ...\n",
        fix=Attempt(hint="minimal", ok=True, changes=(change,), diff="+return 1\n"),
        cost_usd=cost_usd,
    )


def submit(**fields: object) -> LLMResponse:
    return FakeLLMClient.tool_call(SUBMIT_TOOL, **fields)  # type: ignore[arg-type]


NOTHING = submit(findings=[])
FOUND = submit(
    findings=[
        {
            "path": "a.py",
            "line": 1,
            "severity": "important",
            "claim": "returns the wrong value",
            "evidence": "any call",
        }
    ]
)
CONFIRMED = submit(verdict="confirmed", severity="important", basis="defect", reason="read it")
CLEAN = [NOTHING] * 4  # one reply per reviewer
BLOCKING = [FOUND, NOTHING, NOTHING, NOTHING, CONFIRMED]
