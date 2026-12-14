"""Run many tasks side by side, then reduce their results with code (or a reducer agent).

One child failing never takes its siblings down: its error is kept in the outcome. With
`stop_when`, the first result that satisfies it cancels the rest (e.g. the first verified
patch). Cancelling the caller cancels every child.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import cast


@dataclass(frozen=True)
class Outcome[R]:
    """What happened to one task. Exactly one of `value`, `error` or `cancelled` applies."""

    index: int
    value: R | None = None
    error: str | None = None
    cancelled: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None and not self.cancelled


async def fan_out[Task, R](
    run: Callable[[Task], Awaitable[R]],
    tasks: Sequence[Task],
    *,
    max_parallel: int,
    stop_when: Callable[[R], bool] | None = None,
) -> list[Outcome[R]]:
    """`run(task)` for every task, at most `max_parallel` at once. Outcomes are in task order."""
    if max_parallel < 1:
        raise ValueError("max_parallel must be at least 1")
    gate = asyncio.Semaphore(max_parallel)
    outcomes: list[Outcome[R]] = [Outcome(index=i, cancelled=True) for i in range(len(tasks))]
    children: list[asyncio.Task[None]] = []
    stopped = False

    async def one(index: int, task: Task) -> None:
        nonlocal stopped
        async with gate:
            if stopped:
                return
            try:
                value = await run(task)
                wins = stop_when is not None and stop_when(value)
            except Exception as error:  # siblings carry on
                outcomes[index] = Outcome(index=index, error=f"{type(error).__name__}: {error}")
                return
            outcomes[index] = Outcome(index=index, value=value)
            if wins:
                stopped = True
                for other in children:
                    if other is not asyncio.current_task():
                        other.cancel()

    async with asyncio.TaskGroup() as group:
        children.extend(group.create_task(one(i, task)) for i, task in enumerate(tasks))
    return outcomes


async def fan_out_reduce[Task, R, Out](
    run: Callable[[Task], Awaitable[R]],
    tasks: Sequence[Task],
    reducer: Callable[[list[R]], Out],
    *,
    max_parallel: int,
) -> Out:
    """Fan out, then give the reducer the successful values only, in task order."""
    outcomes = await fan_out(run, tasks, max_parallel=max_parallel)
    # o.ok alone: a task may legitimately return None.
    return reducer([cast("R", o.value) for o in outcomes if o.ok])
