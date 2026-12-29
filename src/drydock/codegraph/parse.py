"""What one Python file defines, imports and calls. Parsing only; nothing is run.

The tree is walked with an explicit stack, so deeply nested code can't exhaust Python's.
"""

import ast
import warnings
from typing import Literal

from drydock.core.messages import FrozenModel

# A file may not grow the graph without bound.
MAX_ITEMS = 20_000
MAX_NAME = 300


class Definition(FrozenModel):
    kind: Literal["class", "function", "test"]
    qualname: str
    line: int
    bases: tuple[str, ...] = ()
    local_names: tuple[str, ...] = ()  # parameters and assigned names of a function


class Import(FrozenModel):
    module: str
    level: int  # leading dots of a relative import
    name: str | None  # `from module import name`; None for `import module`
    alias: str  # what the file calls it (`*` for a star import)


class Call(FrozenModel):
    caller: str  # qualname of the enclosing definition, empty at module level
    callee: str  # dotted name; `?` stands for an expression
    line: int


class FileFacts(FrozenModel):
    defs: tuple[Definition, ...] = ()
    imports: tuple[Import, ...] = ()
    calls: tuple[Call, ...] = ()


def dotted(node: ast.expr) -> str | None:
    """`a.b.c` for a name or attribute chain; `super.m` for `super().m`."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "super":
        parts.append("super")
    elif parts:
        parts.append("?")
    else:
        return None
    name = ".".join(reversed(parts))
    return name if len(name) <= MAX_NAME else None


def parse_source(source: bytes, *, is_test_file: bool) -> FileFacts | None:
    """None when the file can't be parsed."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    defs: list[tuple[str, str, int, tuple[str, ...], str]] = []  # kind, qualname, line, bases, key
    imports: list[Import] = []
    calls: list[Call] = []
    local_names: dict[str, dict[str, None]] = {}
    # (node, qualname of the enclosing definition, whether that is a function)
    stack: list[tuple[ast.AST, str, bool]] = [(tree, "", False)]
    while stack:
        node, scope, in_function = stack.pop()
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            qualname = f"{scope}.{node.name}" if scope else node.name
            if in_function:
                local_names.setdefault(scope, {})[node.name] = None
            if isinstance(node, ast.ClassDef):
                kind = "class"
                bases = tuple(name for base in node.bases if (name := dotted(base)))
                in_function = False
            else:
                is_test = is_test_file and node.name.startswith("test")
                kind, bases, in_function = "test" if is_test else "function", (), True
                arguments = node.args
                every = (
                    *arguments.posonlyargs,
                    *arguments.args,
                    *arguments.kwonlyargs,
                    arguments.vararg,
                    arguments.kwarg,
                )
                if len(qualname) <= MAX_NAME:
                    names = {a.arg: None for a in every if a}
                    local_names.setdefault(qualname, {}).update(names)
            if len(qualname) <= MAX_NAME and len(defs) < MAX_ITEMS:
                defs.append((kind, qualname, node.lineno, bases, qualname))
            # Cut, or one huge name would be copied into everything inside it. Still too long,
            # so what it holds stays unlisted.
            scope = qualname[: MAX_NAME + 1]
        elif isinstance(node, ast.Import):
            imports += [
                Import(module=a.name, level=0, name=None, alias=a.asname or a.name)
                for a in node.names
            ]
        elif isinstance(node, ast.ImportFrom):
            imports += [
                Import(
                    module=node.module or "",
                    level=node.level,
                    name=a.name,
                    alias=a.asname or a.name,
                )
                for a in node.names
            ]
        elif isinstance(node, ast.Call):
            callee = dotted(node.func)
            if callee and len(calls) < MAX_ITEMS:
                calls.append(Call(caller=scope, callee=callee, line=node.lineno))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and in_function:
            local_names.setdefault(scope, {})[node.id] = None
        children = list(ast.iter_child_nodes(node))
        stack += [(child, scope, in_function) for child in reversed(children)]
    seen: set[str] = set()
    unique: list[Definition] = []
    for kind, qualname, line, bases, key in defs:
        if qualname not in seen:  # overloads and property setters: the first one stands
            seen.add(qualname)
            unique.append(
                Definition.model_validate(
                    {
                        "kind": kind,
                        "qualname": qualname,
                        "line": line,
                        "bases": bases,
                        "local_names": tuple(local_names.get(key, ())),
                    }
                )
            )
    return FileFacts(defs=tuple(unique), imports=tuple(imports[:MAX_ITEMS]), calls=tuple(calls))
