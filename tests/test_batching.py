import asyncio

import pytest

from inferkit.batching import BatchSizeMismatch, DynamicBatcher


@pytest.mark.asyncio
async def test_concurrent_requests_share_one_batch():
    seen: list[int] = []

    async def fn(items: list[int]) -> list[int]:
        seen.append(len(items))
        return [i * 2 for i in items]

    async with DynamicBatcher(fn, max_batch_size=8, max_latency=0.05) as batcher:
        results = await asyncio.gather(*(batcher.submit(i) for i in range(8)))

    assert results == [i * 2 for i in range(8)]
    assert seen == [8], "eight concurrent requests should have formed one batch"
    assert batcher.stats.mean_batch_size == 8


@pytest.mark.asyncio
async def test_batch_never_exceeds_max_size():
    seen: list[int] = []

    async def fn(items: list[int]) -> list[int]:
        seen.append(len(items))
        return items

    async with DynamicBatcher(fn, max_batch_size=4, max_latency=0.05) as batcher:
        await asyncio.gather(*(batcher.submit(i) for i in range(10)))

    assert max(seen) <= 4
    assert sum(seen) == 10


@pytest.mark.asyncio
async def test_lone_request_is_not_held_past_max_latency():
    async def fn(items: list[int]) -> list[int]:
        return items

    async with DynamicBatcher(fn, max_batch_size=64, max_latency=0.02) as batcher:
        started = asyncio.get_running_loop().time()
        await batcher.submit(1)
        elapsed = asyncio.get_running_loop().time() - started

    # It must wait *some* time for company, but must not wait for a full batch.
    assert elapsed < 0.2


@pytest.mark.asyncio
async def test_results_map_back_to_the_right_caller():
    """The ordering contract: caller N must receive result N, never a neighbour's."""

    async def fn(items: list[str]) -> list[str]:
        return [item.upper() for item in items]

    async with DynamicBatcher(fn, max_batch_size=16, max_latency=0.03) as batcher:
        words = [f"word{i}" for i in range(16)]
        results = await asyncio.gather(*(batcher.submit(w) for w in words))

    assert results == [w.upper() for w in words]


@pytest.mark.asyncio
async def test_model_error_propagates_to_every_waiter():
    async def fn(items: list[int]) -> list[int]:
        raise RuntimeError("model exploded")

    async with DynamicBatcher(fn, max_batch_size=4, max_latency=0.03) as batcher:
        results = await asyncio.gather(
            *(batcher.submit(i) for i in range(4)), return_exceptions=True
        )

    assert len(results) == 4
    assert all(isinstance(r, RuntimeError) for r in results)


@pytest.mark.asyncio
async def test_short_result_list_is_rejected_rather_than_misaligned():
    """A model that drops an item must fail, not silently shift every answer."""

    async def fn(items: list[int]) -> list[int]:
        return items[:-1]

    async with DynamicBatcher(fn, max_batch_size=4, max_latency=0.03) as batcher:
        results = await asyncio.gather(
            *(batcher.submit(i) for i in range(4)), return_exceptions=True
        )

    assert all(isinstance(r, BatchSizeMismatch) for r in results)


@pytest.mark.asyncio
async def test_queue_full_raises_instead_of_growing_unbounded():
    """Under overload the batcher sheds load rather than buffering it forever."""
    release = asyncio.Event()

    async def fn(items: list[int]) -> list[int]:
        await release.wait()
        return items

    batcher = DynamicBatcher(fn, max_batch_size=1, max_latency=0, max_queue_size=2)
    await batcher.start()
    tasks: list[asyncio.Task] = []
    try:
        # The worker picks this one up and parks inside the model.
        tasks.append(asyncio.create_task(batcher.submit(0)))
        await asyncio.sleep(0.02)

        # With the worker busy, these two fill the queue to its limit.
        tasks += [asyncio.create_task(batcher.submit(i)) for i in (1, 2)]
        await asyncio.sleep(0.02)
        assert batcher.queue_depth == 2

        with pytest.raises(asyncio.QueueFull):
            await batcher.submit(3)
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=10)
        await asyncio.wait_for(batcher.aclose(), timeout=10)


@pytest.mark.asyncio
async def test_backlog_produces_large_batches():
    """Regression: batching must get *stronger* under load, not switch itself off.

    The collect window was once anchored to the first request's enqueue time.
    Once a backlog formed, every waiting request was already older than the
    window, so each batch closed at size 1 — the batcher quietly stopped
    batching at precisely the load it exists for. Here the model is slow enough
    that a backlog is guaranteed.
    """
    sizes: list[int] = []

    async def fn(items: list[int]) -> list[int]:
        sizes.append(len(items))
        await asyncio.sleep(0.02)
        return items

    async with DynamicBatcher(fn, max_batch_size=32, max_latency=0.005) as batcher:
        await asyncio.wait_for(
            asyncio.gather(*(batcher.submit(i) for i in range(128))), timeout=30
        )

    assert batcher.stats.mean_batch_size > 8, (
        f"expected the backlog to be drained in large batches, "
        f"got sizes {sizes} (mean {batcher.stats.mean_batch_size:.1f})"
    )


@pytest.mark.asyncio
async def test_no_request_is_lost_when_collection_times_out_constantly():
    """Regression: the collect loop used to cancel a pending ``queue.get()``.

    A ``get()`` cancelled *after* the queue handed it an item drops that item —
    its caller then waits on a future nobody resolves. With a sub-millisecond
    window the timeout fires on nearly every iteration, so the race is hit
    reliably rather than once in a thousand runs. The outer ``wait_for`` turns
    a regression into a failure instead of a hung suite.
    """

    async def fn(items: list[int]) -> list[int]:
        return [i + 1 for i in items]

    async with DynamicBatcher(fn, max_batch_size=8, max_latency=0.0002) as batcher:
        results = await asyncio.wait_for(
            asyncio.gather(*(batcher.submit(i) for i in range(400))), timeout=20
        )

    assert results == [i + 1 for i in range(400)]
    assert batcher.stats.items == 400


@pytest.mark.asyncio
async def test_close_drains_work_already_queued():
    done: list[int] = []

    async def fn(items: list[int]) -> list[int]:
        await asyncio.sleep(0.01)
        done.extend(items)
        return items

    batcher = DynamicBatcher(fn, max_batch_size=4, max_latency=0.005)
    await batcher.start()
    tasks = [asyncio.create_task(batcher.submit(i)) for i in range(12)]
    await asyncio.sleep(0.001)
    await asyncio.wait_for(batcher.aclose(), timeout=10)

    assert await asyncio.gather(*tasks) == list(range(12))
    assert sorted(done) == list(range(12))


@pytest.mark.asyncio
async def test_submit_before_start_is_an_error():
    async def fn(items: list[int]) -> list[int]:
        return items

    batcher = DynamicBatcher(fn)
    with pytest.raises(RuntimeError, match="not running"):
        await batcher.submit(1)


def test_invalid_configuration_is_rejected():
    async def fn(items: list[int]) -> list[int]:
        return items

    with pytest.raises(ValueError):
        DynamicBatcher(fn, max_batch_size=0)
    with pytest.raises(ValueError):
        DynamicBatcher(fn, max_latency=-1)
