"""Model-written prose on its way to GitHub.

A model that was fed a hostile issue can write anything. Posted text must not be able to ping
people, close or cross-link other issues, load a remote image or carry hidden HTML.

Mentions and references are broken with a zero-width space everywhere, code or not: whether
GitHub reads something as code is too subtle to trust with them. Images and HTML are removed
outside code only, so quoted code stays as written.
"""

import re

from drydock.core.markdown import CODE
from drydock.core.trace import redact

MAX_BODY = 60_000  # GitHub's limit is 65,536
_BREAK = "\u200b"

_MARKUP = re.compile(
    rf"(?P<code>{CODE})"
    r"|(?P<stray>(?<!\\)`)"  # a backtick that opens no span must not open one with our help
    r"|(?P<image>!+(?=\[))"
    r"|(?P<tag><)"
    r"|(?P<entity>&(?=#?\w+;))",  # `&#64;` would come out as an @
    re.DOTALL,
)
# The place inside each thing GitHub turns into a mention or a link to an issue.
_REFERENCE = re.compile(
    r"(?<![A-Za-z0-9])@(?=[A-Za-z0-9])|#(?=\d)|(?i:\bGH-)(?=\d)|(?i:github)(?=\.com/)"
)


def _plain(match: re.Match[str]) -> str:
    if code := match["code"]:
        return code
    if match["stray"]:
        return "\\`"
    if match["image"]:
        return ""  # an image becomes an ordinary link, which loads nothing by itself
    return "&lt;" if match["tag"] else "&amp;"


def safe_markdown(text: str, secrets: tuple[str, ...] = ()) -> str:
    cleaned = _MARKUP.sub(_plain, redact(text, secrets))
    cleaned = _REFERENCE.sub(lambda m: m[0] + _BREAK, cleaned)
    if len(cleaned) > MAX_BODY:
        cleaned = cleaned[:MAX_BODY] + "\n\n_[cut]_"
    return cleaned
