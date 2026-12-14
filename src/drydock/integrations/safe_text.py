"""Model-written prose on its way to GitHub.

A model that was fed a hostile issue can write anything. Posted text must not be able to ping
people, close or cross-link other issues, load a remote image or carry hidden HTML. Code spans
and blocks are left as they are: GitHub renders nothing inside them.
"""

import re

from drydock.core.trace import redact

MAX_BODY = 60_000  # GitHub's limit is 65,536

_CODE_OR_RISKY = re.compile(
    r"(?P<code>```.*?(?:```|\Z)|~~~.*?(?:~~~|\Z)|`[^`\n]*`)"
    r"|(?P<image>!(?=\[))"
    r"|(?P<tag><)"
    r"|(?P<ref>(?<![\w&])@[A-Za-z0-9][\w/-]*|(?:[\w.-]+/[\w.-]+)?#\d+"
    r"|https://github\.com/[\w.-]+/[\w.-]+/(?:issues|pull)/\d+)",
    re.DOTALL,
)


def _defuse(match: re.Match[str]) -> str:
    if code := match["code"]:
        return code
    if match["image"]:
        return ""  # an image becomes an ordinary link, which loads nothing by itself
    if match["tag"]:
        return "&lt;"
    return f"`{match['ref']}`"


def safe_markdown(text: str, secrets: tuple[str, ...] = ()) -> str:
    cleaned = _CODE_OR_RISKY.sub(_defuse, redact(text, secrets))
    if len(cleaned) > MAX_BODY:
        cleaned = cleaned[:MAX_BODY] + "\n\n_[cut]_"
    return cleaned
