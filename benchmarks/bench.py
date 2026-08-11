"""Measure what batching and caching are actually worth on this machine.

Run it yourself — the numbers in the README came from this script, and a claim
about throughput that the reader cannot reproduce is not worth printing.

    python benchmarks/bench.py --requests 2000 --concurrency 64

The model is deliberately a fixed-cost stand-in (``--model-ms``) rather than a
real network. That isolates the serving layer: any speed-up shown here comes
from batching and caching, not from a model that happens to be fast.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from collections.abc import Sequence

from inferkit.cache import LRUCache, NullCache
from inferkit.routing import Variant
from inferkit.service import build_service


class FixedCostModel:
    """A model whose per-batch cost is mostly fixed — the case batching exists for.

    ``base_ms`` is paid once per call regardless of batch size (kernel launch,
    tokenizer setup, a round trip), and ``per_item_ms`` scales with the batch.
    Real GPU models have exactly this shape, which is why a batch of 32 rarely
    costs 32 times a batch of 1.
    """

    def __init__(self, base_ms: float = 4.0, per_item_ms: float = 0.05) -> None:
        self.name = "fixed-cost"
        self.version = "bench"
        self.base = base_ms / 1000
        self.per_item = per_item_ms / 1000

    def predict(self, inputs: Sequence[str]) -> list[int]:
        time.sleep(self.base + self.per_item * len(inputs))
        return [len(text) for text in inputs]


async def run_case(
    label: str,
    *,
    requests: int,
    concurrency: int,
    max_batch_size: int,
    max_latency: float,
    cache: bool,
    distinct_inputs: int,
    model_ms: float,
) -> dict[str, float]:
    service = build_service(
        [Variant("v1", FixedCostModel(base_ms=model_ms), weight=100, primary=True)],
        cache=LRUCache(capacity=100_000, ttl=None) if cache else NullCache(),
        max_batch_size=max_batch_size,
        max_latency=max_latency,
        max_queue_size=requests + concurrency,
    )

    latencies: list[float] = []
    semaphore = asyncio.Semaphore(concurrency)

    async def one(i: int) -> None:
        async with semaphore:
            started = time.perf_counter()
            await service.predict([f"input-{i % distinct_inputs}"])
            latencies.append((time.perf_counter() - started) * 1000)

    async with service:
        wall_start = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(requests)))
        wall = time.perf_counter() - wall_start

    latencies.sort()
    stats = service.stats()
    return {
        "label": label,
        "rps": requests / wall,
        "p50": statistics.median(latencies),
        "p95": latencies[int(len(latencies) * 0.95) - 1],
        "p99": latencies[int(len(latencies) * 0.99) - 1],
        "mean_batch": stats["batching"]["v1"]["mean_batch_size"],
        "hit_rate": stats["cache"]["hit_rate"],
    }


def print_table(rows: list[dict[str, float]]) -> None:
    header = (
        f"{'case':<28}{'req/s':>10}{'p50 ms':>10}"
        f"{'p95 ms':>10}{'p99 ms':>10}{'batch':>8}{'cache':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['label']:<28}"
            f"{row['rps']:>10.0f}"
            f"{row['p50']:>10.1f}"
            f"{row['p95']:>10.1f}"
            f"{row['p99']:>10.1f}"
            f"{row['mean_batch']:>8.1f}"
            f"{row['hit_rate'] * 100:>7.0f}%"
        )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--model-ms", type=float, default=4.0)
    parser.add_argument("--distinct-inputs", type=int, default=2000)
    args = parser.parse_args()

    common = dict(
        requests=args.requests,
        concurrency=args.concurrency,
        model_ms=args.model_ms,
    )

    rows = [
        await run_case(
            "no batching, no cache",
            max_batch_size=1,
            max_latency=0,
            cache=False,
            distinct_inputs=args.distinct_inputs,
            **common,
        ),
        await run_case(
            "batch 32 / 5 ms",
            max_batch_size=32,
            max_latency=0.005,
            cache=False,
            distinct_inputs=args.distinct_inputs,
            **common,
        ),
        await run_case(
            "batch 32 / 5 ms + cache",
            max_batch_size=32,
            max_latency=0.005,
            cache=True,
            distinct_inputs=max(1, args.distinct_inputs // 10),
            **common,
        ),
    ]

    print(
        f"\ninferkit benchmark - {args.requests} requests, "
        f"concurrency {args.concurrency}, model {args.model_ms} ms/call\n"
    )
    print_table(rows)
    print(
        "\nThe cache row uses a 10x smaller input vocabulary, which is the point:"
        "\nreal traffic repeats itself, and repeated work is the cheapest work to skip.\n"
    )


if __name__ == "__main__":
    asyncio.run(main())
