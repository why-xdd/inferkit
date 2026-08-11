"""The model contract, plus two runnable models so the repo starts empty-handed.

Everything above this layer — batching, caching, routing, metrics — only knows
about :class:`Model`. Swapping in a real ONNX or PyTorch model means writing one
class, not touching the server.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import re
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Model(Protocol):
    """A batched predictor.

    ``predict`` receives the whole batch at once and must return results in the
    same order. That ordering is the contract the batcher depends on.
    """

    name: str
    version: str

    def predict(self, inputs: Sequence[str]) -> list[Any]:
        ...


def load_model(target: str) -> Model:
    """Load a model from a ``"package.module:attribute"`` string.

    The attribute may be the instance itself or a zero-argument factory, which
    keeps configuration in the user's code rather than in ours.
    """
    if ":" not in target:
        raise ValueError(f"model target must look like 'module:attr', got {target!r}")

    module_name, _, attr = target.partition(":")
    module = importlib.import_module(module_name)
    try:
        obj = getattr(module, attr)
    except AttributeError as exc:
        raise ValueError(f"{module_name!r} has no attribute {attr!r}") from exc

    if callable(obj) and not isinstance(obj, Model):
        obj = obj()
    if not isinstance(obj, Model):
        raise TypeError(f"{target!r} does not satisfy the Model protocol")
    return obj


_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class HashingEmbedder:
    """Feature-hashing sentence embedder — no weights, no download, no network.

    Real embedding quality is not the point; deterministic, dependency-free
    behaviour is. It exercises every path a heavyweight model would (batching,
    caching, versioning) so the serving layer can be benchmarked honestly.

    The signed hashing trick keeps collisions from systematically inflating
    similarity: colliding tokens land on the same slot with opposing signs about
    half the time, so their contributions cancel instead of accumulating.
    """

    def __init__(self, dim: int = 256, version: str = "v1") -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self.dim = dim
        self.name = "hashing-embedder"
        self.version = version

    def _digest(self, token: str) -> tuple[int, int]:
        h = hashlib.blake2b(token.encode(), digest_size=8).digest()
        value = int.from_bytes(h, "big")
        return value % self.dim, 1 if (value >> 63) & 1 else -1

    def predict(self, inputs: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in inputs:
            vec = [0.0] * self.dim
            for token in _tokenize(text):
                idx, sign = self._digest(token)
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec))
            out.append([v / norm for v in vec] if norm else vec)
        return out


class EchoLengthModel:
    """A trivial second model, used in tests and canary demos.

    Having a genuinely different model on hand is what makes the routing tests
    meaningful — two copies of the same thing would agree by accident.
    """

    def __init__(self, version: str = "v1") -> None:
        self.name = "echo-length"
        self.version = version

    def predict(self, inputs: Sequence[str]) -> list[dict[str, Any]]:
        return [
            {"length": len(text), "tokens": len(_tokenize(text))} for text in inputs
        ]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity, safe on zero vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
