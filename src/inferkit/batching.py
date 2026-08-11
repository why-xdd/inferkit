"""Dynamic request batching.

A model that costs 8 ms for one input often costs 11 ms for thirty-two of them:
the fixed overhead per call dominates. Serving requests one at a time throws
that away. The batcher collects individual requests for a few milliseconds,
runs them as one call, and scatters the results back to the original waiters.

The trade is explicit and bounded: a request waits at most ``max_latency`` for
company, and a batch never exceeds ``max_batch_size``.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Generic, TypeVar

Req = TypeVar("Req")
Res = TypeVar("Res")

BatchFn = Callable[[list[Req]], Awaitable[Sequence[Res]]]


class BatchSizeMismatch(RuntimeError):
    """The batch function returned a different number of results than inputs."""


@dataclass(slots=True)
class BatchStats:
    """Counters describing how well batching is actually working.

    ``mean_batch_size`` is the number to watch: if it sits near 1.0 the queue is
    never deep enough to batch and the added latency is buying nothing.
    """

    batches: int = 0
    items: int = 0
    max_batch_seen: int = 0
    wait_seconds_total: float = 0.0
    exec_seconds_total: float = 0.0

    @property
    def mean_batch_size(self) -> float:
        return self.items / self.batches if self.batches else 0.0

    @property
    def mean_wait_ms(self) -> float:
        return 1000 * self.wait_seconds_total / self.items if self.items else 0.0

    @property
    def mean_exec_ms(self) -> float:
        return 1000 * self.exec_seconds_total / self.batches if self.batches else 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "batches": self.batches,
            "items": self.items,
            "max_batch_seen": self.max_batch_seen,
            "mean_batch_size": round(self.mean_batch_size, 3),
            "mean_wait_ms": round(self.mean_wait_ms, 3),
            "mean_exec_ms": round(self.mean_exec_ms, 3),
        }


@dataclass(slots=True)
class _Pending(Generic[Req, Res]):
    request: Req
    future: asyncio.Future
    enqueued_at: float = field(default_factory=time.perf_counter)


class DynamicBatcher(Generic[Req, Res]):
    """Collect concurrent requests into batches bounded by size and latency.

    Args:
        fn: Coroutine taking a list of requests and returning results **in the
            same order**. A length mismatch fails the whole batch loudly rather
            than silently handing someone else's answer to a caller.
        max_batch_size: Hard ceiling on one batch.
        max_latency: How long the first request in a batch waits for company.
            This is the latency the batcher adds in the worst case.
        max_queue_size: Backpressure limit. ``submit`` raises ``asyncio.QueueFull``
            past this point instead of growing memory without bound.
    """

    def __init__(
        self,
        fn: BatchFn,
        *,
        max_batch_size: int = 32,
        max_latency: float = 0.005,
        max_queue_size: int = 1024,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        if max_latency < 0:
            raise ValueError("max_latency must be >= 0")

        self._fn = fn
        self._max_batch_size = max_batch_size
        self._max_latency = max_latency
        self._queue: asyncio.Queue[_Pending] = asyncio.Queue(maxsize=max_queue_size)
        self._worker: asyncio.Task | None = None
        self._get_task: asyncio.Task | None = None
        self._closing = False
        self.stats = BatchStats()

    # -- lifecycle ---------------------------------------------------------

    async def start(self) -> None:
        if self._worker is None:
            self._closing = False
            self._worker = asyncio.create_task(self._run(), name="inferkit-batcher")

    async def aclose(self) -> None:
        """Stop the worker, letting requests already queued finish first."""
        self._closing = True
        if self._worker is not None:
            await self._queue.join()
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None

        # Safe only because the queue is drained above: the parked getter cannot
        # be holding an item nobody else knows about.
        if self._get_task is not None:
            self._get_task.cancel()
            self._get_task = None

    async def __aenter__(self) -> DynamicBatcher[Req, Res]:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    # -- submission --------------------------------------------------------

    async def submit(self, request: Req) -> Res:
        """Queue one request and wait for its result."""
        if self._worker is None:
            raise RuntimeError("batcher is not running; call start() first")
        if self._closing:
            raise RuntimeError("batcher is shutting down")

        pending: _Pending = _Pending(
            request=request, future=asyncio.get_running_loop().create_future()
        )
        self._queue.put_nowait(pending)  # raises QueueFull -> caller maps to 503
        return await pending.future

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    # -- worker ------------------------------------------------------------

    async def _run(self) -> None:
        while True:
            batch = await self._collect()
            if batch:
                await self._execute(batch)

    async def _take(self, timeout: float | None = None) -> _Pending | None:
        """Pull one request, waiting at most ``timeout`` seconds.

        Deliberately *not* ``asyncio.wait_for(queue.get(), ...)``. That cancels
        the pending ``get()``, and a ``get()`` cancelled after the queue has
        already handed it an item drops that item on the floor: the caller waits
        on a future nobody will ever resolve, and ``join()`` never returns.

        Instead the getter is parked between calls and reused, so a request is
        only ever removed from the queue by a coroutine that keeps it.
        """
        if self._get_task is None:
            self._get_task = asyncio.ensure_future(self._queue.get())

        if timeout is None:
            item = await self._get_task
            self._get_task = None
            return item

        done, _ = await asyncio.wait({self._get_task}, timeout=timeout)
        if self._get_task in done:
            item = self._get_task.result()
            self._get_task = None
            return item
        return None  # still parked; the next call picks it up where it left off

    async def _collect(self) -> list[_Pending]:
        """Wait for the first request, then briefly for more to join it."""
        first = await self._take()
        assert first is not None  # an untimed _take always returns an item
        batch = [first]

        # Measured from now, not from when the first request was enqueued.
        # Anchoring on ``enqueued_at`` looks like a tighter latency promise but
        # inverts the behaviour under load: once a backlog forms, every request
        # is already older than the window, the loop exits immediately, and
        # batching switches itself off at exactly the load it exists to handle.
        deadline = time.perf_counter() + self._max_latency
        while len(batch) < self._max_batch_size:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            nxt = await self._take(timeout=remaining)
            if nxt is None:
                break
            batch.append(nxt)

        return batch

    async def _execute(self, batch: list[_Pending]) -> None:
        started = time.perf_counter()
        for item in batch:
            self.stats.wait_seconds_total += started - item.enqueued_at

        try:
            results = await self._fn([item.request for item in batch])
            if len(results) != len(batch):
                raise BatchSizeMismatch(
                    f"batch function returned {len(results)} results "
                    f"for {len(batch)} requests"
                )
        except Exception as exc:
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(exc)
        else:
            for item, result in zip(batch, results, strict=True):
                if not item.future.done():
                    item.future.set_result(result)
        finally:
            self.stats.exec_seconds_total += time.perf_counter() - started
            self.stats.batches += 1
            self.stats.items += len(batch)
            self.stats.max_batch_seen = max(self.stats.max_batch_seen, len(batch))
            for _ in batch:
                self._queue.task_done()
