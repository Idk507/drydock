"""Hooks: code that runs around every tool call, and when a subagent stops.

`ToolRegistry.run` calls `pre_tool_use` before a tool runs (any hook may deny the call) and
`post_tool_use` on every result, errors included (a hook may replace it). `Spawner` calls
`agent_stop` when a child ends, however it ends.

A `blocking` hook is a guard: if it raises, times out or returns the wrong type, the call is
denied (before) or its output withheld (after). A non-blocking hook only observes: its failure
is traced and otherwise ignored.

**`DangerousCommandBlocker` is defence in depth, not a security boundary. The sandbox is.**
It reads command lines and catches plain, destructive mistakes such as `rm -rf /`. A command
line can be disguised in endless ways (a script written to a file first, variables, string
building in an interpreter), so nothing may be relaxed in the sandbox policy because this hook
exists.
"""

import asyncio
import base64
import binascii
import itertools
import posixpath
import re
import shlex
from collections.abc import Awaitable, Callable, Iterable, Sequence

from drydock.core.messages import FrozenModel, ToolCall, ToolResult, Usage, thaw_json
from drydock.core.trace import Tracer, redact

HOOK_TIMEOUT_S = 10.0


class PreToolUse(FrozenModel):
    call: ToolCall  # arguments already validated against the tool's input model


class PostToolUse(FrozenModel):
    call: ToolCall
    result: ToolResult


class AgentStop(FrozenModel):
    agent: str
    usage: Usage
    cost_usd: float
    unpriced: bool  # some calls had no known price, so `cost_usd` leaves them out


class Deny(FrozenModel):
    reason: str  # shown to the model


class Hook:
    """Base class: override what you need."""

    name: str = "hook"
    blocking: bool = True

    async def pre_tool_use(self, event: PreToolUse) -> Deny | None:
        return None

    async def post_tool_use(self, event: PostToolUse) -> ToolResult | None:
        """A replacement result, or None to leave it as it is."""
        return None

    async def agent_stop(self, event: AgentStop) -> None:
        return None


class Hooks:
    """An ordered set of hooks, and the rules for when one of them fails."""

    def __init__(
        self,
        hooks: Iterable[Hook] = (),
        *,
        tracer: Tracer | None = None,
        timeout_s: float = HOOK_TIMEOUT_S,
    ) -> None:
        self._hooks = tuple(hooks)
        self._tracer = tracer or Tracer()
        self._timeout_s = timeout_s

    def plus(self, other: "Hooks") -> "Hooks":
        """These hooks, then `other`'s. Traces and time limit come from `other`."""
        return Hooks(
            (*self._hooks, *other._hooks), tracer=other._tracer, timeout_s=other._timeout_s
        )

    async def pre_tool_use(self, event: PreToolUse) -> Deny | None:
        """The first denial, or None if every hook lets the call through."""
        for hook in self._hooks:
            try:
                answer = _expect(await self._limit(hook.pre_tool_use(event)), Deny)
            except Exception as error:
                self._failed(hook, "pre_tool_use", error)
                if not hook.blocking:
                    continue
                answer = Deny(reason=f"the {hook.name} hook failed ({type(error).__name__})")
            if answer is not None:
                self._tracer.event(
                    "hook_blocked", hook=hook.name, tool=event.call.name, reason=answer.reason
                )
                return answer
        return None

    async def post_tool_use(self, event: PostToolUse) -> ToolResult:
        """The result after every hook has had its turn."""
        for hook in self._hooks:
            try:
                answer = _expect(await self._limit(hook.post_tool_use(event)), ToolResult)
                if answer is not None and answer.call_id != event.call.id:
                    raise ValueError("the replacement result answers another call")
            except Exception as error:
                self._failed(hook, "post_tool_use", error)
                if not hook.blocking:
                    continue
                return ToolResult(
                    call_id=event.call.id,
                    content=f"output withheld: the {hook.name} hook failed "
                    f"({type(error).__name__})",
                    is_error=True,
                )
            if answer is not None:
                event = PostToolUse(call=event.call, result=answer)
        return event.result

    async def agent_stop(self, event: AgentStop) -> None:
        """Nothing is left to block here, so a failure is only traced."""
        for hook in self._hooks:
            try:
                await self._limit(hook.agent_stop(event))
            except Exception as error:
                self._failed(hook, "agent_stop", error)

    async def _limit[T](self, work: Awaitable[T]) -> T:
        async with asyncio.timeout(self._timeout_s):
            return await work

    def _failed(self, hook: Hook, when: str, error: Exception) -> None:
        self._tracer.event(
            "hook_error", hook=hook.name, when=when, error=f"{type(error).__name__}: {error}"
        )


def _expect[T](value: object, kind: type[T]) -> T | None:
    if value is None or isinstance(value, kind):
        return value
    raise TypeError(f"a hook returned {type(value).__name__}, not {kind.__name__}")


class SecretRedactor(Hook):
    """Removes configured secrets and key-shaped strings from every tool result."""

    name = "secret-redactor"

    def __init__(self, redactor: Callable[[str], str] = redact) -> None:
        self._redact = redactor

    async def post_tool_use(self, event: PostToolUse) -> ToolResult | None:
        clean = self._redact(event.result.content)
        if clean == event.result.content:
            return None
        return event.result.model_copy(update={"content": clean})


class CostRecorder(Hook):
    """Adds up what each agent used and writes a `cost` line to the trace."""

    name = "cost-recorder"
    blocking = False

    def __init__(self, tracer: Tracer | None = None) -> None:
        self._tracer = tracer or Tracer()
        self.total_usd = 0.0
        self.tokens = 0
        self.unpriced = False
        self.calls: dict[str, int] = {}  # agent name -> times it ran

    async def agent_stop(self, event: AgentStop) -> None:
        usage = event.usage
        tokens = (
            usage.input_tokens
            + usage.output_tokens
            + usage.cache_read_tokens
            + usage.cache_write_tokens
        )
        self.total_usd += event.cost_usd
        self.tokens += tokens
        self.unpriced = self.unpriced or event.unpriced
        self.calls[event.agent] = self.calls.get(event.agent, 0) + 1
        self._tracer.event(
            "cost",
            agent=event.agent,
            usage=usage,
            cost_usd=event.cost_usd,
            total_usd=self.total_usd,
            total_tokens=self.tokens,
            unpriced=self.unpriced,
            call_unpriced=event.unpriced,
        )


class DangerousCommandBlocker(Hook):
    """Denies plainly destructive commands. Not a security boundary: see the module docstring."""

    name = "dangerous-command-blocker"

    async def pre_tool_use(self, event: PreToolUse) -> Deny | None:
        arguments = thaw_json(event.call.arguments)
        found = None
        argv = arguments.get("argv")
        if isinstance(argv, list):
            found = dangerous_command([str(part) for part in argv])
        for key in ("command", "cmd", "script"):
            text = arguments.get(key)
            if found is None and isinstance(text, str):
                found = _script(text, 0)
        if found is None:
            return None
        return Deny(reason=f"{found}. Delete or change only specific paths inside the repository")


def default_hooks(tracer: Tracer | None = None) -> Hooks:
    """The hooks every run gets: the command blocker, the redactor and the cost recorder."""
    tracer = tracer or Tracer()
    return Hooks(
        [DangerousCommandBlocker(), SecretRedactor(tracer.redact), CostRecorder(tracer)],
        tracer=tracer,
    )


# --- reading command lines ---------------------------------------------------------------

_MAX_DEPTH = 6
_POSIX_SHELLS = {"sh", "bash", "zsh", "dash", "ash", "ksh", "fish"}
_WRAPPERS = {
    "sudo",
    "doas",
    "env",
    "nohup",
    "nice",
    "ionice",
    "timeout",
    "time",
    "xargs",
    "setsid",
    "stdbuf",
    "busybox",
    "command",
    "exec",
    "then",
    "do",
    "else",
}
_SYSTEM_DIRS = {
    "/",
    "/bin",
    "/boot",
    "/dev",
    "/etc",
    "/home",
    "/lib",
    "/lib64",
    "/opt",
    "/proc",
    "/root",
    "/sbin",
    "/sys",
    "/usr",
    "/var",
    "/workspace",  # the checkout inside the Docker sandbox
}
_HOMES = {"~", "$HOME", "${HOME}", "%USERPROFILE%", "$env:USERPROFILE", "%HOMEDRIVE%%HOMEPATH%"}
_WINDOWS_ROOTS = re.compile(r"^[a-z]:(/(windows|users|program files( \(x86\))?)?)?/?$", re.I)
_DEVICE = re.compile(r"^/dev/(sd|hd|vd|xvd|nvme|mmcblk|disk|mapper)")
_FORK_BOMB = re.compile(r"([\w:]+)\s*\(\)\s*\{\s*\1\s*\|\s*\1\s*&")
_QUOTED = re.compile(r"'([^'\n]*)'|\"([^\"\n]*)\"")
_RMTREE = re.compile(r"rmtree\(\s*r?['\"](/|~|[A-Za-z]:[\\/]*)\*?['\"]")


def dangerous_command(argv: Sequence[str], depth: int = 0) -> str | None:
    """Why this command line is refused, or None."""
    if not argv:
        return None
    if depth > _MAX_DEPTH:
        return "the command is nested too deeply to check"
    program = argv[0].replace("\\", "/").rsplit("/", 1)[-1].lower().removesuffix(".exe")
    args = list(argv[1:])
    # `VAR=value program ...`, and programs that run the rest of their arguments. Their own
    # options vary, so every later word is tried as the start of the real command.
    if program in _WRAPPERS or re.match(r"^\w+=", argv[0]):
        for start in range(len(args)):
            if found := dangerous_command(args[start:], depth + 1):
                return found
        return None
    if program == "eval":
        return _script(" ".join(args), depth + 1)
    if program in _POSIX_SHELLS:
        for index, arg in enumerate(args):
            if arg.startswith("-") and not arg.startswith("--") and "c" in arg:
                rest = [a for a in args[index + 1 :] if not a.startswith("-")]
                return _script(rest[0], depth + 1) if rest else None
        return None
    if program == "cmd":
        for index, arg in enumerate(args):
            if arg.lower() in ("/c", "/k"):
                return _script(" ".join(args[index + 1 :]).replace("\\", "/"), depth + 1)
        return None
    if program in ("powershell", "pwsh"):
        return _powershell(args, depth)
    if re.match(r"^(python[\d.]*|node|perl|ruby)$", program):
        for flag, code in itertools.pairwise(args):
            if flag in ("-c", "-e"):
                return _code(code, depth + 1)
        return None
    return _destructive(program, args, depth)


def _destructive(program: str, args: list[str], depth: int) -> str | None:
    lower = [a.lower() for a in args]
    flags = [a for a in lower if a.startswith("-")]
    short = [f for f in flags if not f.startswith("--")]
    if program in ("rm", "remove-item", "ri"):
        if "--no-preserve-root" in flags:
            return "rm --no-preserve-root"
        recursive = "--recursive" in flags or any("r" in f for f in short)
        if recursive and any(_is_root(a) for a in args):
            return "recursive delete of a root, home or system directory"
    elif program in ("del", "erase", "rd", "rmdir"):
        recursive = "/s" in lower or any(f.startswith("-r") for f in flags)
        if recursive and any(_is_root(a) for a in args if not re.match(r"^/[a-z]$", a.lower())):
            return "recursive delete of a root, home or system directory"
    elif program == "find":
        deletes = "-delete" in lower or any(a.rsplit("/", 1)[-1] == "rm" for a in lower)
        if deletes and any(_is_root(a) for a in args):
            return "find that deletes from a root, home or system directory"
    elif program in ("chmod", "chown", "chgrp"):
        recursive = "--recursive" in flags or any("r" in f for f in short)
        if recursive and any(_is_root(a) for a in args):
            return f"recursive {program} of a root, home or system directory"
    elif program == "dd":
        if any(a.startswith("of=") and _DEVICE.match(a[3:]) for a in args):
            return "dd onto a disk device"
    elif program.startswith("mkfs") or program in ("wipefs", "fdisk", "diskpart"):
        return f"{program} can destroy a filesystem"
    elif program == "shred" and any(_DEVICE.match(a) for a in args):
        return "shred of a disk device"
    elif program == "format" and any(re.match(r"^[a-z]:", a) for a in lower):
        return "formatting a drive"
    elif program in ("shutdown", "reboot", "halt", "poweroff"):
        return f"{program} stops the machine"
    return None


def _is_root(arg: str) -> bool:
    """Whether deleting `arg` recursively would take a root, home or system directory."""
    path = arg.strip("'\"").replace("\\", "/")
    if "*" in path or "?" in path:  # "/*", "/etc/{*,.*}" and "~/.*" mean the directory itself
        path = re.sub(r"(?<=/)[*?.{},]*[*?][*?.{},]*$", "", path)
    if not path:
        return False
    trimmed = path.rstrip("/") or "/"
    if trimmed in _HOMES or _WINDOWS_ROOTS.match(path):
        return True
    if path.startswith("/"):
        return posixpath.normpath("/" + path.lstrip("/")) in _SYSTEM_DIRS
    parts = posixpath.normpath(path).split("/")
    return all(part == ".." for part in parts)  # ".." and "../..": above the working folder


def _script(script: str, depth: int) -> str | None:
    """Check every command in a line of shell."""
    if depth > _MAX_DEPTH:
        return "the command is nested too deeply to check"
    if _FORK_BOMB.search(script):
        return "a fork bomb"
    lexer = shlex.shlex(script, posix=True, punctuation_chars="();<>|&\n`")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        words = list(lexer)
    except ValueError:  # unbalanced quotes: check the words as best we can
        words = re.findall(r"[();<>|&\n`]+|[^\s();<>|&`]+", script)
    command: list[str] = []
    redirecting = False
    for word in [*words, ";"]:
        if word and all(c in "();<>|&\n`" for c in word):
            redirecting = ">" in word
            if not redirecting and command:
                if found := dangerous_command(command, depth + 1):
                    return found
                command = []
        elif redirecting:
            redirecting = False
            if _DEVICE.match(word):
                return "writing straight to a disk device"
        else:
            command.append(word)
            # A quoted `$(...)` or backticks still run.
            for inner in re.findall(r"\$\(([^()]*)\)|`([^`]*)`", word):
                if found := _script("".join(inner), depth + 1):
                    return found
    return None


def _powershell(args: list[str], depth: int) -> str | None:
    for index, arg in enumerate(args):
        if not arg.startswith(("-", "/")):
            continue
        flag = arg[1:].lower()
        if not flag:
            continue
        if flag in ("e", "ec") or (flag.startswith("en") and "encodedcommand".startswith(flag)):
            try:
                decoded = base64.b64decode("".join(args[index + 1 : index + 2]), validate=True)
                script = decoded.decode("utf-16-le")
            except (binascii.Error, UnicodeDecodeError):
                return "an encoded PowerShell command that can't be read"
            return _script(script.replace("\\", "/"), depth + 1)
        if "command".startswith(flag):
            return _script(" ".join(args[index + 1 :]).replace("\\", "/"), depth + 1)
    plain = [a for a in args if not a.startswith("-")]
    return _script(" ".join(plain).replace("\\", "/"), depth + 1)


def _code(code: str, depth: int) -> str | None:
    """Inline interpreter code: only the obvious cases, a delete of "/" or a quoted command."""
    if _RMTREE.search(code):
        return "deleting a whole root or home directory from code"
    for match in _QUOTED.finditer(code):
        if found := _script(match[1] or match[2] or "", depth):
            return found
    return None


__all__ = [
    "AgentStop",
    "CostRecorder",
    "DangerousCommandBlocker",
    "Deny",
    "Hook",
    "Hooks",
    "PostToolUse",
    "PreToolUse",
    "SecretRedactor",
    "dangerous_command",
    "default_hooks",
]
