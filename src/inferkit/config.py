"""Configuration, read from the environment.

Variants are declared as JSON so a rollout is a config change rather than a code
change:

    INFERKIT_VARIANTS='[
      {"key":"v1","target":"inferkit.models:HashingEmbedder","weight":95,"primary":true},
      {"key":"v2","target":"myproject.models:candidate","weight":5}
    ]'
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_VARIANTS: list[dict[str, Any]] = [
    {
        "key": "v1",
        "target": "inferkit.models:HashingEmbedder",
        "weight": 100.0,
        "primary": True,
    }
]


class VariantConfig(BaseModel):
    key: str
    target: str
    weight: float = Field(default=0.0, ge=0)
    primary: bool = False


class Settings(BaseSettings):
    """Runtime settings. Every field is overridable by an ``INFERKIT_`` env var."""

    model_config = SettingsConfigDict(
        env_prefix="INFERKIT_", env_file=".env", extra="ignore"
    )

    variants: list[VariantConfig] = Field(
        default_factory=lambda: [VariantConfig(**v) for v in DEFAULT_VARIANTS]
    )

    max_batch_size: int = Field(default=32, ge=1)
    max_latency_ms: float = Field(default=5.0, ge=0)
    max_queue_size: int = Field(default=1024, ge=1)

    cache_backend: str = Field(default="memory", pattern="^(memory|redis|none)$")
    cache_capacity: int = Field(default=10_000, ge=1)
    cache_ttl_seconds: float = Field(default=300.0, ge=0)
    redis_url: str = "redis://localhost:6379/0"

    error_budget: float = Field(default=0.05, ge=0, le=1)
    min_samples: int = Field(default=50, ge=1)

    max_inputs_per_request: int = Field(default=256, ge=1)

    @field_validator("variants", mode="before")
    @classmethod
    def _parse_variants(cls, value: Any) -> Any:
        """Accept a JSON string so the whole rollout fits in one env var."""
        if isinstance(value, str):
            return json.loads(value)
        return value

    @field_validator("variants")
    @classmethod
    def _exactly_one_primary(cls, value: list[VariantConfig]) -> list[VariantConfig]:
        primaries = [v for v in value if v.primary]
        if len(primaries) != 1:
            raise ValueError(
                f"exactly one variant must be primary, found {len(primaries)}"
            )
        return value

    @property
    def max_latency(self) -> float:
        return self.max_latency_ms / 1000
