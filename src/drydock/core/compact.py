"""Keeping a long run's conversation small: old tool results are replaced by a short note.

Only the content of a result changes. Every call keeps its result, so the pairing providers
insist on holds. Nothing of the old text is kept: half of a fenced block would no longer be
fenced, and the model can simply call the tool again.

Rewriting history has one catch. Claude's thinking blocks are bound to the exact conversation
that produced them (and to the tool list), and the API may reject them once it differs. Leaving
all of them out is allowed, so any rewrite drops the `provider_blocks` of every turn. That also
costs the prompt cache, so compaction cuts well below the limit and then stays quiet.
"""

import json

from drydock.core.messages import Message, thaw_json

KEEP_RECENT = 2  # results never cut, besides everything the model hasn't answered yet
MIN_CUT_CHARS = 500  # a smaller result isn't worth replacing
TARGET = 0.6  # of the limit: how far down one compaction goes


def size_of(messages: list[Message]) -> int:
    """Roughly what the conversation costs to send, in characters."""
    total = 0
    for message in messages:
        total += len(message.text or "")
        if message.tool_result is not None:
            total += len(message.tool_result.content)
        for call in message.tool_calls:
            total += len(json.dumps(thaw_json(call.arguments)))
    return total


def drop_provider_blocks(messages: list[Message]) -> None:
    """Needed after anything earlier in the request changed. See the module docstring."""
    for index, message in enumerate(messages):
        if message.provider_blocks is None:
            continue
        text = message.text
        if not text and not message.tool_calls:
            text = "[no visible content]"  # an assistant turn can't be empty
        messages[index] = Message(role="assistant", text=text, tool_calls=message.tool_calls)


def compact(messages: list[Message], *, limit: int) -> int:
    """Over `limit` characters, cut old results, oldest first. Changes `messages` and returns
    how many were cut."""
    size = size_of(messages)
    if size <= limit:
        return 0
    names = {call.id: call.name for m in messages for call in m.tool_calls}
    # What follows the last turn that asked for tools has not been read by the model yet.
    unread = max((i for i, m in enumerate(messages) if m.tool_calls), default=0)
    results = [i for i, m in enumerate(messages) if m.tool_result is not None]
    cut = 0
    for index in results[:-KEEP_RECENT]:
        result = messages[index].tool_result
        if size <= limit * TARGET or index > unread:
            break
        assert result is not None  # that is how `results` was chosen
        if len(result.content) < MIN_CUT_CHARS:
            continue
        note = (
            f"[old result of {names.get(result.call_id, 'a tool')} removed to save context "
            f"({len(result.content)} characters). Call the tool again if you still need it.]"
        )
        size -= len(result.content) - len(note)
        shorter = result.model_copy(update={"content": note})
        messages[index] = Message(role="tool", tool_result=shorter)
        cut += 1
    if cut:
        drop_provider_blocks(messages)
    return cut
