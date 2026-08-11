import pytest

from inferkit.cache import LRUCache, NullCache, make_key


def test_key_changes_with_the_model_version():
    """A rollout must not serve the old model's answers under the new version."""
    old = make_key("embedder", "v1", "hello")
    new = make_key("embedder", "v2", "hello")
    assert old != new


def test_key_is_stable_and_order_independent():
    a = make_key("m", "v1", {"text": "hi", "lang": "en"})
    b = make_key("m", "v1", {"lang": "en", "text": "hi"})
    assert a == b


@pytest.mark.asyncio
async def test_hit_and_miss_accounting():
    cache = LRUCache(capacity=4)
    assert await cache.get("missing") is None
    await cache.set("k", [1, 2, 3])
    assert await cache.get("k") == [1, 2, 3]

    assert cache.stats.hits == 1
    assert cache.stats.misses == 1
    assert cache.stats.hit_rate == 0.5


@pytest.mark.asyncio
async def test_least_recently_used_entry_is_evicted_first():
    cache = LRUCache(capacity=2, ttl=None)
    await cache.set("a", 1)
    await cache.set("b", 2)
    await cache.get("a")  # 'a' is now the most recent, so 'b' is next out
    await cache.set("c", 3)

    assert await cache.get("a") == 1
    assert await cache.get("b") is None
    assert cache.stats.evictions == 1


@pytest.mark.asyncio
async def test_expired_entry_is_dropped_on_read():
    cache = LRUCache(capacity=8, ttl=0.0)
    await cache.set("k", "v")
    assert await cache.get("k") is None
    assert cache.stats.expirations == 1
    assert len(cache) == 0


@pytest.mark.asyncio
async def test_fresh_entry_survives_a_long_ttl():
    cache = LRUCache(capacity=8, ttl=3600)
    await cache.set("k", "v")
    assert await cache.get("k") == "v"
    assert cache.stats.expirations == 0


def test_negative_ttl_is_rejected():
    with pytest.raises(ValueError):
        LRUCache(ttl=-1)


@pytest.mark.asyncio
async def test_null_cache_never_stores_anything():
    cache = NullCache()
    await cache.set("k", "v")
    assert await cache.get("k") is None
    assert cache.stats.hits == 0


def test_capacity_must_be_positive():
    with pytest.raises(ValueError):
        LRUCache(capacity=0)
