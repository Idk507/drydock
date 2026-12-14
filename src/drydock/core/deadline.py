"""A tool's time limit that stops while the tool waits for its turn.

A sandbox runs one command at a time, so calls made side by side queue up. Without this, a quick
read queued behind a long test run would be cancelled before it even started. Waiting is still
bounded: whatever holds the lock has a time limit of its own.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar

_current: ContextVar[asyncio.Timeout | None] = ContextVar("drydock_deadline", default=None)


@asynccontextmanager
async def deadline(seconds: float) -> AsyncIterator[None]:
    """`asyncio.timeout` that `in_turn` can pause."""
    async with asyncio.timeout(seconds) as timeout:
        token = _current.set(timeout)
        try:
            yield
        finally:
            _current.reset(token)


@asynccontextmanager
async def in_turn(lock: asyncio.Lock) -> AsyncIterator[None]:
    """Hold `lock`; the time spent waiting for it isn't counted against the deadline."""
    timeout = _current.get()
    end = None if timeout is None else timeout.when()
    if timeout is None or end is None:
        async with lock:
            yield
        return
    loop = asyncio.get_running_loop()
    remaining = end - loop.time()
    timeout.reschedule(None)
    async with lock:
        timeout.reschedule(loop.time() + remaining)
        yield
