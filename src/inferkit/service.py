"""The layer that ties batching, caching, routing and metrics together.

Kept deliberately free of FastAPI: everything here is testable without an HTTP
client, and the same service could sit behind gRPC or a queue consumer.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .batching import DynamicBatcher
from .cache import Cache, NullCache, make_key
from .metrics import Metrics
from .models import Model
from .routing import CanaryRouter, Variant


@dataclass(slots=True)
class PredictionResult:
    """One batch of predictions plus the provenance a caller needs to debug."""

    variant: str
    model: str
    version: str
    predictions: list[Any]
    cache_hits: int
    latency_ms: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "model": self.model,
            "version": self.version,
            "predictions": self.predictions,
            "cache_hits": self.cache_hits,
            "latency_ms": round(self.latency_ms, 3),
        }


class InferenceService:
    """Serve predictions through one batcher per variant.

    Batching only pays off within a single model — mixing two models into one
    batch would mean two model calls anyway, plus the bookkeeping to split the
    results apart. So each variant gets its own batcher and its own queue.
    """

    def __init__(
        self,
        router: CanaryRouter,
        *,
        cache: Cache | None = None,
        metrics: Metrics | None = None,
        max_batch_size: int = 32,
        max_latency: float = 0.005,
        max_queue_size: int = 1024,
    ) -> None:
        self.router = router
        self.cache: Cache = cache if cache is not None else NullCache()
        self.metrics = metrics if metrics is not None else Metrics()
        self._batchers: dict[str, DynamicBatcher] = {
            variant.key: DynamicBatcher(
                self._make_batch_fn(variant.model),
                max_batch_size=max_batch_size,
                max_latency=max_latency,
                max_queue_size=max_queue_size,
            )
            for variant in router.variants()
        }
        self._started = False

    # -- lifecycle ---------------------------------------------------------

    async def start(self) -> None:
        for batcher in self._batchers.values():
            await batcher.start()
        self._started = True
        self._publish_weights()

    async def aclose(self) -> None:
        await asyncio.gather(*(b.aclose() for b in self._batchers.values()))
        self._started = False

    async def __aenter__(self) -> InferenceService:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    # -- model execution ---------------------------------------------------

    def _make_batch_fn(self, model: Model):
        """Run a synchronous model without blocking the event loop.

        Real models hold the GIL or drop into native code for milliseconds at a
        time. Off-loading to a worker thread keeps the loop free to accept the
        requests that will form the *next* batch — without that, throughput
        collapses to the serial case no matter how large the batch is.
        """

        async def run(inputs: list[str]) -> Sequence[Any]:
            started = time.perf_counter()
            results = await asyncio.to_thread(model.predict, inputs)
            self.metrics.batch_size.observe(len(inputs))
            self.metrics.batch_exec.observe(time.perf_counter() - started)
            return results

        return run

    # -- prediction --------------------------------------------------------

    async def predict(
        self,
        inputs: Sequence[str],
        *,
        sticky_key: str | None = None,
        variant_key: str | None = None,
        use_cache: bool = True,
    ) -> PredictionResult:
        """Predict for a list of inputs.

        ``variant_key`` pins a specific variant, which is what makes a canary
        debuggable: an operator can hit the candidate directly instead of
        retrying until the router happens to route them there.
        """
        if not self._started:
            raise RuntimeError("service is not started; call start() first")
        if not inputs:
            raise ValueError("inputs must not be empty")

        variant = (
            self.router.get(variant_key)
            if variant_key is not None
            else self.router.pick(sticky_key)
        )
        model = variant.model
        started = time.perf_counter()

        results: list[Any] = [None] * len(inputs)
        misses: list[int] = []

        if use_cache:
            keys = [make_key(model.name, model.version, text) for text in inputs]
            cached = await asyncio.gather(*(self.cache.get(k) for k in keys))
            for i, value in enumerate(cached):
                if value is None:
                    misses.append(i)
                else:
                    results[i] = value
        else:
            keys = []
            misses = list(range(len(inputs)))

        hits = len(inputs) - len(misses)
        if hits:
            self.metrics.cache_events.labels(result="hit").inc(hits)
        if misses:
            self.metrics.cache_events.labels(result="miss").inc(len(misses))

        ok = True
        try:
            if misses:
                batcher = self._batchers[variant.key]
                computed = await asyncio.gather(
                    *(batcher.submit(inputs[i]) for i in misses)
                )
                for i, value in zip(misses, computed, strict=True):
                    results[i] = value
                if use_cache:
                    await asyncio.gather(
                        *(self.cache.set(keys[i], results[i]) for i in misses)
                    )
        except Exception:
            ok = False
            raise
        finally:
            elapsed = time.perf_counter() - started
            outcome = "success" if ok else "error"
            self.metrics.requests.labels(
                variant=variant.key, outcome=outcome
            ).inc()
            self.metrics.latency.labels(variant=variant.key).observe(elapsed)
            self.metrics.queue_depth.set(
                sum(b.queue_depth for b in self._batchers.values())
            )
            self.router.record(variant.key, ok=ok)
            self._publish_weights()

        return PredictionResult(
            variant=variant.key,
            model=model.name,
            version=model.version,
            predictions=results,
            cache_hits=hits,
            latency_ms=elapsed * 1000,
        )

    # -- introspection -----------------------------------------------------

    def _publish_weights(self) -> None:
        for variant in self.router.variants():
            self.metrics.variant_weight.labels(variant=variant.key).set(variant.weight)

    def stats(self) -> dict[str, Any]:
        return {
            "variants": self.router.snapshot(),
            "batching": {
                key: b.stats.as_dict() for key, b in self._batchers.items()
            },
            "cache": self.cache.stats.as_dict(),
            "queue_depth": sum(b.queue_depth for b in self._batchers.values()),
        }

    def ready(self) -> bool:
        """Ready means at least one variant can actually take traffic."""
        if not self._started:
            return False
        return any(not v.health.tripped for v in self.router.variants())


def build_service(
    variants: Sequence[Variant],
    *,
    cache: Cache | None = None,
    metrics: Metrics | None = None,
    error_budget: float = 0.05,
    min_samples: int = 50,
    **service_kwargs: Any,
) -> InferenceService:
    """Convenience constructor wiring the trip counter into metrics."""
    metrics = metrics if metrics is not None else Metrics()
    router = CanaryRouter(
        variants,
        error_budget=error_budget,
        min_samples=min_samples,
        on_trip=lambda key: metrics.trips.labels(variant=key).inc(),
    )
    return InferenceService(router, cache=cache, metrics=metrics, **service_kwargs)
