"""Result caching keyed by model identity plus input content.

Inference traffic is rarely uniform — the same few hundred inputs tend to
account for most requests. Caching on a content hash turns those into memory
lookups and keeps the accelerator free for work it has not already done.

The key deliberately includes the model version. A new version must never serve
answers computed by the old one; without the version in the key, a rollout would
quietly keep returning stale predictions.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Protocol


def make_key(model: str, version: str, payload: Any) -> str:
    """Stable cache key for one input under one model version."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.blake2b(blob.encode(), digest_size=16).hexdigest()
    return f"ik:{model}:{version}:{digest}"


@dataclass(slots=True)
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "hit_rate": round(self.hit_rate, 4),
        }


class Cache(Protocol):
    stats: CacheStats

    async def get(self, key: str) -> Any | None:
        ...

    async def set(self, key: str, value: Any) -> None:
        ...

    async def clear(self) -> None:
        ...


class LRUCache:
    """In-process LRU with TTL. The default, and enough for a single replica.

    Expiry is checked on read rather than swept on a timer: a key nobody asks
    for costs nothing to keep, and the LRU bound already caps memory.
    """

    def __init__(self, capacity: int = 10_000, ttl: float | None = 300.0) -> None:
        """``ttl=None`` never expires; ``ttl=0`` expires immediately."""
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if ttl is not None and ttl < 0:
            raise ValueError("ttl must be >= 0 or None")
        self._capacity = capacity
        self._ttl = ttl
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.stats = CacheStats()

    def __len__(self) -> int:
        return len(self._data)

    async def get(self, key: str) -> Any | None:
        entry = self._data.get(key)
        if entry is None:
            self.stats.misses += 1
            return None

        stored_at, value = entry
        # ``>=`` rather than ``>`` so ttl=0 means "expire immediately" even when
        # the monotonic clock is too coarse to tick between set and get, which
        # it is on Windows.
        if self._ttl is not None and time.monotonic() - stored_at >= self._ttl:
            del self._data[key]
            self.stats.expirations += 1
            self.stats.misses += 1
            return None

        self._data.move_to_end(key)
        self.stats.hits += 1
        return value

    async def set(self, key: str, value: Any) -> None:
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (time.monotonic(), value)
        while len(self._data) > self._capacity:
            self._data.popitem(last=False)
            self.stats.evictions += 1

    async def clear(self) -> None:
        self._data.clear()


class NullCache:
    """Caching turned off, without scattering ``if cache is not None`` around."""

    def __init__(self) -> None:
        self.stats = CacheStats()

    async def get(self, key: str) -> Any | None:
        self.stats.misses += 1
        return None

    async def set(self, key: str, value: Any) -> None:
        return None

    async def clear(self) -> None:
        return None


class RedisCache:
    """Shared cache across replicas. Optional — ``redis`` is an extra.

    A Redis outage degrades to a cache miss rather than a failed request: the
    cache is an optimisation, and taking the service down with it would be a
    worse trade than recomputing.
    """

    def __init__(self, client: Any, ttl: int = 300) -> None:
        self._client = client
        self._ttl = ttl
        self.stats = CacheStats()

    @classmethod
    def from_url(cls, url: str, ttl: int = 300) -> RedisCache:
        try:
            from redis.asyncio import Redis
        except ImportError as exc:  # pragma: no cover - depends on install extras
            raise RuntimeError(
                "RedisCache needs the 'redis' extra: pip install inferkit[redis]"
            ) from exc
        return cls(Redis.from_url(url, decode_responses=True), ttl=ttl)

    async def get(self, key: str) -> Any | None:
        try:
            raw = await self._client.get(key)
        except Exception:
            self.stats.misses += 1
            return None
        if raw is None:
            self.stats.misses += 1
            return None
        self.stats.hits += 1
        return json.loads(raw)

    async def set(self, key: str, value: Any) -> None:
        try:
            await self._client.set(key, json.dumps(value), ex=self._ttl)
        except Exception:
            return None

    async def clear(self) -> None:
        try:
            await self._client.flushdb()
        except Exception:
            return None
