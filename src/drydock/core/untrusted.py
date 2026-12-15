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


def fenced(tag: str, text: str, *, limit: int = MAX_CHARS) -> str:
    """`text` between delimiters it can't guess, so it can't close its own block."""
    body = visible(text)
    if len(body) > limit:
        half = limit // 2
        body = f"{body[:half]}\n[{len(body) - 2 * half} characters cut]\n{body[-half:]}"
    name = f"{tag}-{uuid4().hex[:8]}"
    return f"<{name}>\n{body}\n</{name}>"
