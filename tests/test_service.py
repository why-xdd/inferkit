import asyncio

import pytest

from inferkit.cache import LRUCache
from inferkit.models import EchoLengthModel, HashingEmbedder, cosine
from inferkit.routing import Variant
from inferkit.service import build_service


class CountingModel:
    """A model that reports how many inputs it was actually asked to compute."""

    def __init__(self, version: str = "v1") -> None:
        self.name = "counting"
        self.version = version
        self.calls = 0
        self.items = 0

    def predict(self, inputs):
        self.calls += 1
        self.items += len(inputs)
        return [len(text) for text in inputs]


class BrokenModel:
    def __init__(self, version: str = "v-broken") -> None:
        self.name = "broken"
        self.version = version

    def predict(self, inputs):
        raise RuntimeError("inference failed")


@pytest.mark.asyncio
async def test_predict_returns_one_result_per_input():
    service = build_service(
        [Variant("v1", HashingEmbedder(), weight=100, primary=True)]
    )
    async with service:
        result = await service.predict(["hello world", "goodbye"])

    assert len(result.predictions) == 2
    assert result.variant == "v1"
    assert all(len(vec) == 256 for vec in result.predictions)


@pytest.mark.asyncio
async def test_repeated_inputs_are_served_from_cache():
    model = CountingModel()
    service = build_service(
        [Variant("v1", model, weight=100, primary=True)], cache=LRUCache(capacity=64)
    )
    async with service:
        await service.predict(["a", "b", "c"])
        result = await service.predict(["a", "b", "c"])

    assert result.cache_hits == 3
    assert model.items == 3, "the second call must not reach the model at all"


@pytest.mark.asyncio
async def test_cache_can_be_bypassed_per_request():
    model = CountingModel()
    service = build_service(
        [Variant("v1", model, weight=100, primary=True)], cache=LRUCache()
    )
    async with service:
        await service.predict(["a"])
        result = await service.predict(["a"], use_cache=False)

    assert result.cache_hits == 0
    assert model.items == 2


@pytest.mark.asyncio
async def test_concurrent_callers_are_batched_together():
    model = CountingModel()
    service = build_service(
        [Variant("v1", model, weight=100, primary=True)],
        max_batch_size=32,
        max_latency=0.05,
    )
    async with service:
        await asyncio.gather(*(service.predict([f"text-{i}"]) for i in range(32)))

    assert model.items == 32
    assert model.calls < 32, f"expected batching, got {model.calls} model calls"


@pytest.mark.asyncio
async def test_pinned_variant_bypasses_the_router():
    service = build_service(
        [
            Variant("v1", HashingEmbedder(), weight=100, primary=True),
            Variant("v2", EchoLengthModel(), weight=0),
        ]
    )
    async with service:
        result = await service.predict(["hello"], variant_key="v2")

    assert result.variant == "v2"
    assert result.predictions == [{"length": 5, "tokens": 1}]


@pytest.mark.asyncio
async def test_failing_variant_trips_and_traffic_returns_to_primary():
    service = build_service(
        [
            Variant("v1", HashingEmbedder(), weight=0, primary=True),
            Variant("v2", BrokenModel(), weight=100),
        ],
        error_budget=0.1,
        min_samples=3,
    )
    async with service:
        for _ in range(3):
            with pytest.raises(RuntimeError):
                await service.predict(["x"], variant_key="v2")

        assert service.router.get("v2").health.tripped
        result = await service.predict(["x"])

    assert result.variant == "v1", "traffic should have fallen back to the primary"


@pytest.mark.asyncio
async def test_stats_expose_batching_and_cache_behaviour():
    service = build_service(
        [Variant("v1", HashingEmbedder(), weight=100, primary=True)],
        cache=LRUCache(),
    )
    async with service:
        await service.predict(["a", "b"])
        await service.predict(["a"])
        stats = service.stats()

    assert stats["cache"]["hits"] == 1
    assert stats["batching"]["v1"]["items"] == 2
    assert stats["variants"]["v1"]["requests"] == 2


@pytest.mark.asyncio
async def test_empty_input_is_rejected():
    service = build_service(
        [Variant("v1", HashingEmbedder(), weight=100, primary=True)]
    )
    async with service:
        with pytest.raises(ValueError):
            await service.predict([])


@pytest.mark.asyncio
async def test_ready_is_false_before_start():
    service = build_service(
        [Variant("v1", HashingEmbedder(), weight=100, primary=True)]
    )
    assert service.ready() is False
    async with service:
        assert service.ready() is True


def test_embedder_is_deterministic_and_normalised():
    model = HashingEmbedder(dim=64)
    a, b = model.predict(["the quick brown fox", "the quick brown fox"])
    assert a == b
    assert cosine(a, b) == pytest.approx(1.0)

    unrelated = model.predict(["completely different subject matter"])[0]
    assert cosine(a, unrelated) < 0.5
