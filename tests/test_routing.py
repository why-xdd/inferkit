import random

import pytest

from inferkit.models import EchoLengthModel, HashingEmbedder
from inferkit.routing import CanaryRouter, NoHealthyVariant, Variant


def make_router(**kwargs) -> CanaryRouter:
    return CanaryRouter(
        [
            Variant("v1", HashingEmbedder(version="v1"), weight=90, primary=True),
            Variant("v2", EchoLengthModel(version="v2"), weight=10),
        ],
        rng=random.Random(1234),
        **kwargs,
    )


def test_traffic_split_approximates_the_configured_weights():
    router = make_router()
    counts = {"v1": 0, "v2": 0}
    for i in range(20_000):
        counts[router.pick(f"user-{i}").key] += 1

    share = counts["v2"] / sum(counts.values())
    assert 0.09 < share < 0.11, f"expected ~10% canary traffic, got {share:.3%}"


def test_same_sticky_key_always_lands_on_the_same_variant():
    router = make_router()
    first = router.pick("user-42").key
    assert all(router.pick("user-42").key == first for _ in range(500))


def test_sticky_routing_is_independent_of_process_state():
    """Two routers with no shared state must agree — that is what makes it work
    across replicas without coordination."""
    a, b = make_router(), make_router()
    keys = [f"user-{i}" for i in range(200)]
    assert [a.pick(k).key for k in keys] == [b.pick(k).key for k in keys]


def test_canary_trips_once_it_exceeds_the_error_budget():
    router = make_router(error_budget=0.1, min_samples=20)

    for _ in range(19):
        router.record("v2", ok=False)
    assert not router.get("v2").health.tripped, "must not trip below min_samples"

    router.record("v2", ok=False)
    assert router.get("v2").health.tripped
    assert router.get("v2").weight == 0

    # All traffic falls back to the primary.
    assert {router.pick(f"user-{i}").key for i in range(300)} == {"v1"}


def test_healthy_canary_is_left_alone():
    router = make_router(error_budget=0.1, min_samples=20)
    for i in range(200):
        router.record("v2", ok=i % 50 != 0)  # 2% errors
    assert not router.get("v2").health.tripped


def test_primary_is_never_auto_demoted():
    """There is nowhere to fall back to, so demoting the primary would only
    turn a degraded service into a dead one."""
    router = make_router(error_budget=0.01, min_samples=5)
    for _ in range(100):
        router.record("v1", ok=False)
    assert not router.get("v1").health.tripped
    assert router.pick("anyone").key in {"v1", "v2"}


def test_on_trip_callback_fires_exactly_once():
    tripped: list[str] = []
    router = make_router(error_budget=0.1, min_samples=5, on_trip=tripped.append)
    for _ in range(50):
        router.record("v2", ok=False)
    assert tripped == ["v2"]


def test_reset_puts_a_fixed_variant_back_in_rotation():
    router = make_router(error_budget=0.1, min_samples=5)
    for _ in range(10):
        router.record("v2", ok=False)
    assert router.get("v2").health.tripped

    router.reset("v2")
    router.set_weights({"v1": 90, "v2": 10})
    assert not router.get("v2").health.tripped
    assert {router.pick(f"user-{i}").key for i in range(500)} == {"v1", "v2"}


def test_everything_tripped_raises_rather_than_guessing():
    router = CanaryRouter(
        [Variant("only", HashingEmbedder(), weight=100, primary=True)]
    )
    router.get("only").health.tripped = True
    with pytest.raises(NoHealthyVariant):
        router.pick()


def test_unknown_variant_in_set_weights_is_rejected():
    router = make_router()
    with pytest.raises(KeyError):
        router.set_weights({"v1": 50, "typo": 50})
    assert router.get("v1").weight == 90, "a rejected update must change nothing"


def test_router_requires_exactly_one_primary():
    with pytest.raises(ValueError, match="primary"):
        CanaryRouter([Variant("a", HashingEmbedder(), weight=1)])
    with pytest.raises(ValueError, match="primary"):
        CanaryRouter(
            [
                Variant("a", HashingEmbedder(), weight=1, primary=True),
                Variant("b", HashingEmbedder(), weight=1, primary=True),
            ]
        )
