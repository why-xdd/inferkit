"""inferkit — a serving layer for models that already work.

Batching, caching, canary routing and metrics, with the model itself left as an
implementation detail behind a one-method protocol.
"""

from .batching import BatchStats, DynamicBatcher
from .cache import Cache, LRUCache, NullCache, RedisCache, make_key
from .metrics import Metrics
from .models import EchoLengthModel, HashingEmbedder, Model, cosine, load_model
from .routing import CanaryRouter, NoHealthyVariant, Variant, VariantHealth
from .service import InferenceService, PredictionResult, build_service

__version__ = "0.1.0"

__all__ = [
    "BatchStats",
    "Cache",
    "CanaryRouter",
    "DynamicBatcher",
    "EchoLengthModel",
    "HashingEmbedder",
    "InferenceService",
    "LRUCache",
    "Metrics",
    "Model",
    "NoHealthyVariant",
    "NullCache",
    "PredictionResult",
    "RedisCache",
    "Variant",
    "VariantHealth",
    "build_service",
    "cosine",
    "load_model",
    "make_key",
]
