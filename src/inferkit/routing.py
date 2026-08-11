"""Weighted routing between model versions, with an automatic rollback.

Shipping a new model is the risky moment in an inference service. This router
makes it a dial rather than a switch: send 5% of traffic to the candidate, watch
its error rate, and turn the dial back — automatically — if it misbehaves.

Two properties matter more than they look:

*Stickiness.* Routing is keyed by a hash of the caller's identity, not by a coin
flip. The same user sees the same variant for the whole rollout, so an
inconsistent experience never gets blamed on the model.

*A rollback that does not need a human.* A candidate that exceeds its error
budget is demoted immediately. Waiting for someone to notice a dashboard is how
a 5% canary becomes a 5% outage.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from .models import Model


class NoHealthyVariant(RuntimeError):
    """Every variant has been demoted; there is nothing left to serve with."""


@dataclass(slots=True)
class VariantHealth:
    """Rolling error accounting for one variant."""

    requests: int = 0
    errors: int = 0
    tripped: bool = False

    @property
    def error_rate(self) -> float:
        return self.errors / self.requests if self.requests else 0.0

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "requests": self.requests,
            "errors": self.errors,
            "error_rate": round(self.error_rate, 4),
            "tripped": self.tripped,
        }


@dataclass(slots=True)
class Variant:
    """One deployed model version and the share of traffic it should receive."""

    key: str
    model: Model
    weight: float = 0.0
    primary: bool = False
    health: VariantHealth = field(default_factory=VariantHealth)

    def __post_init__(self) -> None:
        if self.weight < 0:
            raise ValueError(f"variant {self.key!r}: weight must be >= 0")


class CanaryRouter:
    """Route requests across variants by weight, demoting unhealthy candidates.

    Args:
        variants: The deployed variants. Exactly one must be marked ``primary``;
            it is the fallback when everything else is demoted, and it is itself
            never auto-demoted — there would be nowhere left to go.
        error_budget: Error rate above which a candidate is demoted.
        min_samples: Requests a candidate must serve before the budget applies,
            so three unlucky errors at startup do not trip a healthy rollout.
        on_trip: Called with the variant key when a demotion happens — wire it to
            an alert, because a silent rollback is a rollback nobody learns from.
    """

    def __init__(
        self,
        variants: Iterable[Variant],
        *,
        error_budget: float = 0.05,
        min_samples: int = 50,
        on_trip: Callable[[str], None] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._variants: dict[str, Variant] = {v.key: v for v in variants}
        if not self._variants:
            raise ValueError("at least one variant is required")

        primaries = [v for v in self._variants.values() if v.primary]
        if len(primaries) != 1:
            raise ValueError(
                f"exactly one variant must be primary, found {len(primaries)}"
            )

        self._primary = primaries[0]
        self._error_budget = error_budget
        self._min_samples = min_samples
        self._on_trip = on_trip
        self._rng = rng or random.Random()

    # -- introspection -----------------------------------------------------

    @property
    def primary(self) -> Variant:
        return self._primary

    def variants(self) -> list[Variant]:
        return list(self._variants.values())

    def get(self, key: str) -> Variant:
        try:
            return self._variants[key]
        except KeyError as exc:
            raise KeyError(f"unknown variant {key!r}") from exc

    def snapshot(self) -> dict[str, dict]:
        return {
            key: {
                "model": v.model.name,
                "version": v.model.version,
                "weight": v.weight,
                "primary": v.primary,
                **v.health.as_dict(),
            }
            for key, v in self._variants.items()
        }

    # -- control -----------------------------------------------------------

    def set_weights(self, weights: dict[str, float]) -> None:
        """Replace traffic weights. Unknown keys are rejected, not ignored.

        A typo in a rollout script should fail loudly; silently leaving the old
        weights in place while the operator believes traffic moved is worse than
        an error.
        """
        unknown = set(weights) - set(self._variants)
        if unknown:
            raise KeyError(f"unknown variants: {sorted(unknown)}")
        for key, weight in weights.items():
            if weight < 0:
                raise ValueError(f"variant {key!r}: weight must be >= 0")
            self._variants[key].weight = weight

    def reset(self, key: str) -> None:
        """Clear a variant's health after a fix, letting it take traffic again."""
        variant = self.get(key)
        variant.health = VariantHealth()

    # -- routing -----------------------------------------------------------

    def _eligible(self) -> list[Variant]:
        return [
            v
            for v in self._variants.values()
            if v.weight > 0 and not v.health.tripped
        ]

    def pick(self, sticky_key: str | None = None) -> Variant:
        """Choose a variant, deterministically when ``sticky_key`` is given."""
        eligible = self._eligible()
        if not eligible:
            if self._primary.health.tripped:
                raise NoHealthyVariant("all variants are tripped")
            return self._primary

        total = sum(v.weight for v in eligible)
        if total <= 0:  # pragma: no cover - _eligible filters weight > 0
            return self._primary

        point = (
            self._bucket(sticky_key) if sticky_key is not None else self._rng.random()
        ) * total

        cumulative = 0.0
        for variant in eligible:
            cumulative += variant.weight
            if point < cumulative:
                return variant
        return eligible[-1]

    @staticmethod
    def _bucket(sticky_key: str) -> float:
        """Map a key uniformly into [0, 1).

        A hash rather than ``random`` is the whole point: it is stable across
        processes and restarts, so every replica routes the same user the same
        way without sharing state.
        """
        digest = hashlib.blake2b(sticky_key.encode(), digest_size=8).digest()
        return int.from_bytes(digest, "big") / 2**64

    # -- feedback ----------------------------------------------------------

    def record(self, key: str, *, ok: bool) -> None:
        """Report one request outcome, tripping the variant if it is over budget."""
        variant = self.get(key)
        variant.health.requests += 1
        if not ok:
            variant.health.errors += 1

        if variant.primary or variant.health.tripped:
            return
        if variant.health.requests < self._min_samples:
            return
        if variant.health.error_rate > self._error_budget:
            variant.health.tripped = True
            variant.weight = 0.0
            if self._on_trip is not None:
                self._on_trip(key)
