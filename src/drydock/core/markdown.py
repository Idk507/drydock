"""Where Markdown is code. Inside code, nothing is hidden, linked or mentioned."""

# A fenced block opens at the start of a line (up to three spaces in) and ends at a matching fence
# or at the end. An inline span is a run of backticks closed by a run of the same length. It may
# wrap onto a line that doesn't start another block (blank, heading, list, quote, table, fence).
# Anything doubtful counts as prose, which is the careful side for both callers.
# Compile with `re.DOTALL`.
CODE = (
    r"(?m:^)[ ]{0,3}(?:(?P<bt>`{3,})[^`\n]*|(?P<tl>~{3,})[^\n]*)"
    r"(?:\n.*?)??(?:(?m:^)[ ]{0,3}(?(bt)(?P=bt)`*|(?P=tl)~*)[ \t]*(?m:$)|\Z)"
    r"|(?<![`\\])(?P<tick>`+)(?!`)"
    r"(?:[^\n]|\n(?![ \t]*(?:\n|[#>*+\-|`~=]|<[A-Za-z!?/]|\d+[.)])))+?"
    r"(?<!`)(?P=tick)(?!`)"
)
