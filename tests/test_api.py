import pytest
from fastapi.testclient import TestClient

from inferkit.app import create_app
from inferkit.config import Settings, VariantConfig


@pytest.fixture
def client():
    settings = Settings(
        variants=[
            VariantConfig(
                key="v1",
                target="inferkit.models:HashingEmbedder",
                weight=90,
                primary=True,
            ),
            VariantConfig(
                key="v2", target="inferkit.models:EchoLengthModel", weight=10
            ),
        ],
        min_samples=3,
        error_budget=0.1,
        max_inputs_per_request=8,
    )
    with TestClient(create_app(settings)) as c:
        yield c


def test_predict_happy_path(client):
    response = client.post("/v1/predict", json={"inputs": ["hello", "world"]})
    assert response.status_code == 200

    body = response.json()
    assert len(body["predictions"]) == 2
    assert body["variant"] in {"v1", "v2"}
    assert body["latency_ms"] >= 0


def test_sticky_key_pins_the_variant_across_requests(client):
    variants = {
        client.post(
            "/v1/predict", json={"inputs": ["hi"], "sticky_key": "user-7"}
        ).json()["variant"]
        for _ in range(15)
    }
    assert len(variants) == 1


def test_empty_inputs_are_rejected_by_validation(client):
    assert client.post("/v1/predict", json={"inputs": []}).status_code == 422


def test_oversized_request_is_rejected(client):
    response = client.post("/v1/predict", json={"inputs": ["x"] * 9})
    assert response.status_code == 413


def test_unknown_variant_returns_404(client):
    response = client.post("/v1/predict", json={"inputs": ["x"], "variant": "nope"})
    assert response.status_code == 404


def test_weights_can_be_changed_at_runtime(client):
    response = client.put("/v1/variants/weights", json={"weights": {"v1": 50, "v2": 50}})
    assert response.status_code == 200
    assert response.json()["v2"]["weight"] == 50


def test_bad_weight_update_is_rejected_and_changes_nothing(client):
    before = client.get("/v1/variants").json()
    assert client.put(
        "/v1/variants/weights", json={"weights": {"ghost": 10}}
    ).status_code == 400
    assert client.get("/v1/variants").json()["v1"]["weight"] == before["v1"]["weight"]


def test_metrics_endpoint_exposes_prometheus_text(client):
    client.post("/v1/predict", json={"inputs": ["hello"]})
    body = client.get("/metrics").text

    assert "inferkit_requests_total" in body
    assert "inferkit_request_latency_seconds_bucket" in body
    assert "inferkit_variant_weight" in body


def test_health_and_readiness_are_separate_signals(client):
    assert client.get("/healthz").json() == {"status": "ok", "ready": True}
    assert client.get("/readyz").status_code == 200


def test_stats_endpoint_reports_batching(client):
    client.post("/v1/predict", json={"inputs": ["a", "b"], "variant": "v1"})
    stats = client.get("/v1/stats").json()
    assert stats["batching"]["v1"]["items"] == 2


def test_reset_clears_a_tripped_variant(client):
    client.post("/v1/variants/v2/reset")
    assert client.get("/v1/variants").json()["v2"]["tripped"] is False
