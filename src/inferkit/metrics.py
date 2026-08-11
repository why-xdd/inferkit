"""Prometheus metrics.

The buckets below are chosen for online inference, where the interesting region
is 1-100 ms. Prometheus' default buckets start at 5 ms and jump to 10, 25, 50 —
which puts almost all of this traffic in the first bucket and makes p50 and p99
indistinguishable. Histograms are only as useful as their bucket edges.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (
    0.001, 0.002, 0.005, 0.010, 0.020, 0.035, 0.050,
    0.075, 0.100, 0.250, 0.500, 1.000, 2.500,
)

BATCH_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


class Metrics:
    """All instruments, on an explicit registry.

    Owning the registry rather than using the global default keeps tests
    isolated: two app instances in one test session would otherwise collide on
    duplicate metric names.
    """

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()

        self.requests = Counter(
            "inferkit_requests_total",
            "Prediction requests, by variant and outcome.",
            ["variant", "outcome"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "inferkit_request_latency_seconds",
            "End-to-end latency of a prediction request, as the caller sees it.",
            ["variant"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.batch_size = Histogram(
            "inferkit_batch_size",
            "Inputs per executed batch.",
            buckets=BATCH_BUCKETS,
            registry=self.registry,
        )
        self.batch_exec = Histogram(
            "inferkit_batch_exec_seconds",
            "Time spent inside the model for one batch.",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.cache_events = Counter(
            "inferkit_cache_events_total",
            "Cache lookups, by result.",
            ["result"],
            registry=self.registry,
        )
        self.queue_depth = Gauge(
            "inferkit_queue_depth",
            "Requests waiting for a batch slot.",
            registry=self.registry,
        )
        self.variant_weight = Gauge(
            "inferkit_variant_weight",
            "Current traffic weight of each variant.",
            ["variant"],
            registry=self.registry,
        )
        self.trips = Counter(
            "inferkit_variant_trips_total",
            "Automatic rollbacks triggered by the error budget.",
            ["variant"],
            registry=self.registry,
        )
