"""Watch a bad candidate take itself out of rotation.

Not a mock. This boots the real app with two variants — a healthy primary and a
candidate whose model raises on every call — drives traffic through the HTTP
layer, and prints what `/v1/variants` reports before and after the candidate has
spent its error budget.

    python examples/canary_rollback.py
"""

from fastapi.testclient import TestClient

from inferkit.app import create_app
from inferkit.config import Settings, VariantConfig


class BrokenModel:
    """The candidate: healthy on paper, raises on every call."""

    name, version = "ranker", "v2-candidate"

    def predict(self, inputs):
        raise RuntimeError("candidate model failed")


def broken() -> BrokenModel:
    return BrokenModel()


settings = Settings(
    variants=[
        VariantConfig(key="v1", target="inferkit.models:HashingEmbedder",
                      weight=90, primary=True),
        VariantConfig(key="v2", target="__main__:broken", weight=10),
    ],
    error_budget=0.10,
    min_samples=8,
)


HEAD = "  {:<9}{:>8}{:>11}{:>9}{:>13}{:>10}"
ROW = "  {:<9}{:>8.1f}{:>11}{:>9}{:>12.1f}%{:>10}"


def show(label: str, payload: dict) -> None:
    """The same fields `/v1/variants` returns, laid out to be read."""
    print(f"  {label}")
    print(HEAD.format("variant", "weight", "requests", "errors", "error rate", "tripped"))
    for key, v in payload.items():
        print(ROW.format(key, v["weight"], v["requests"], v["errors"],
                         v["error_rate"] * 100, str(v["tripped"]).lower()))
    print()


def main() -> None:
    # raise_server_exceptions=False so a failing model becomes a 500 response,
    # the way it would over real HTTP, instead of propagating into this script.
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        print(f"\n  v1 primary, v2 candidate at {settings.variants[1].weight:.0f}% "
              f"— error budget {settings.error_budget:.0%}, "
              f"minimum {settings.min_samples} samples\n")

        show("before", client.get("/v1/variants").json())

        codes = [
            client.post("/v1/predict",
                        json={"inputs": ["hello"], "variant": "v2"}).status_code
            for _ in range(9)
        ]
        print(f"  9 requests to the candidate returned: {sorted(set(codes))}\n")

        show("after", client.get("/v1/variants").json())

        routed = {
            client.post("/v1/predict", json={"inputs": ["x"], "sticky_key": f"u{i}"})
            .json()["variant"]
            for i in range(200)
        }
        print(f"  200 requests after the trip land on: {', '.join(sorted(routed))}")
        print("  no operator involved, no restart, nothing to page anyone about")


if __name__ == "__main__":
    main()
