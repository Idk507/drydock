"""Text from outside (issues, diffs, tests, command output) on its way into a prompt.

Three problems: the text can fake the end of its own block, it can hide instructions where a
person reading the issue won't see them, and it can be huge. None of this makes hostile text
safe; what limits the damage is that agents only get sandboxed, narrow tools. It does stop the
cheap tricks.
"""

import re
import unicodedata
from uuid import uuid4

from drydock.core.markdown import CODE

MAX_CHARS = 40_000

# A code span or block (kept: the reader sees it), or an HTML comment (hidden from the reader).
# A comment that opens a line and is never closed hides everything after it.
_CODE_OR_COMMENT = re.compile(
    rf"(?P<code>{CODE})"
    r"|<!--.*?-->"
    r"|(?m:^)[ ]{0,3}<!--(?!.*?-->).*\Z",
    re.DOTALL,
)


def without_hidden_comments(markdown: str) -> str:
    """Drop HTML comments, which GitHub doesn't show but a model reads."""
    return _CODE_OR_COMMENT.sub(lambda m: m["code"] or "[hidden comment removed]", markdown)


def visible(text: str) -> str:
    """Show invisible characters (zero-width, bidi, tag characters, controls) as `\\uXXXX`.

    Escaped, not removed: a bug report may well be about one of them.
    """
    return "".join(
        c
        if c in "\n\r\t" or unicodedata.category(c) not in ("Cc", "Cf")
        else c.encode("unicode_escape").decode("ascii")
        for c in text
    )


# The delimiters `fenced` writes.
_FENCE = re.compile(r"<(/?)([a-z][a-z-]*-[0-9a-f]{8})>")


def _open_fence(text: str) -> str | None:
    """The fence still open at the end of `text`. Only its own closing tag ends one."""
    inside = None
    for match in _FENCE.finditer(text):
        closing, name = match.groups()
        if inside is None and not closing:
            inside = name
        elif closing and name == inside:
            inside = None
    return inside


def clipped(text: str, limit: int) -> str:
    """`text` with its middle cut out if it is over `limit`: the start and the end are kept.
    A fence the cut runs through is closed before the gap, or opened again after it, so no
    fenced text ends up outside its fence."""
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    start = len(text) - (limit - len(head))
    for match in _FENCE.finditer(text):
        if match.end() > start:
            start = min(start, match.start())  # a tag is never split: the tail takes all of it
            break
    tail = text[start:]
    before = _open_fence(head)
    after = _open_fence(text[:start])
    close = f"\n</{before}>" if before and before != after else ""
    reopen = f"<{after}>\n" if after and after != before else ""
    return f"{head}{close}\n[output cut: {start - len(head)} characters cut]\n{reopen}{tail}"


def page_of(text: str, start: int, limit: int) -> tuple[str, int]:
    """About `limit` characters of `text` from `start`, and where the next page starts. No fence
    tag is split, and a page that begins or ends inside a fence opens or closes it."""
    end = min(start + limit, len(text))
    for match in _FENCE.finditer(text):
        if match.start() < start < match.end():
            start = match.start()
        if match.start() < end < match.end():
            end = match.start() if match.start() > start else match.end()
    body = text[start:end]
    if before := _open_fence(text[:start]):
        body = f"<{before}>\n{body}"
    if after := _open_fence(text[:end]):
        body = f"{body}\n</{after}>"
    return body, end


def fenced(tag: str, text: str, *, limit: int = MAX_CHARS) -> str:
    """`text` between delimiters it can't guess, so it can't close its own block."""
    body = visible(text)
    if len(body) > limit:
        half = limit // 2
        body = f"{body[:half]}\n[{len(body) - 2 * half} characters cut]\n{body[-half:]}"
    name = f"{tag}-{uuid4().hex[:8]}"
    return f"<{name}>\n{body}\n</{name}>"
