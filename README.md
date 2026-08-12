<div align="center">

# inferkit

**Batched, cached, canary-routed model serving.**
The part of an ML service that has nothing to do with the model — done once, properly.

[![CI](https://github.com/why-xdd/inferkit/actions/workflows/ci.yml/badge.svg)](https://github.com/why-xdd/inferkit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

<img width="580" src="https://raw.githubusercontent.com/why-xdd/inferkit/main/docs/banner.svg" alt="inferkit — batched, cached, canary-routed model serving, 16x throughput"/>

</div>

---

A trained model is maybe half of an inference service. The other half is the part
that gets rewritten badly at every company: batching concurrent requests so the
accelerator is not idle between them, not recomputing what was computed a second
ago, moving traffic onto a new version without betting the service on it, and
being able to see all of it in Prometheus.

inferkit is that half. Your model is a class with one method.

```python
class MyModel:
    name, version = "ranker", "v3"

    def predict(self, inputs: list[str]) -> list[float]:
        return self.session.run(inputs)          # ONNX, torch, sklearn, HTTP...
```

Everything else — the queue, the batch window, the cache keys, the traffic split,
the rollback, the histograms — is already written and tested.

---

## What it actually buys you

Numbers from [`benchmarks/bench.py`](benchmarks/bench.py) on one laptop core,
2000 requests at concurrency 64, against a model costing 4 ms per call plus
0.05 ms per item — the fixed-cost-dominated shape that real GPU models have:

| case | req/s | p50 | p95 | p99 | mean batch | cache hits |
|---|---:|---:|---:|---:|---:|---:|
| no batching, no cache | 214 | 298.6 ms | 302.0 ms | 303.5 ms | 1.0 | 0% |
| **batch 32 / 5 ms** | **3 527** | **17.0 ms** | 18.6 ms | **22.4 ms** | 31.7 | 0% |
| batch 32 / 5 ms + cache | 13 321 | 0.6 ms | 20.4 ms | 79.6 ms | 26.3 | 88% |

Batching alone is **16× the throughput and 13× lower p99**. That is not a trick
of the benchmark: serving one request at a time pays the model's fixed cost 2000
times instead of 63.

Reproduce it yourself — a throughput claim you cannot re-run is decoration:

```bash
python benchmarks/bench.py --requests 2000 --concurrency 64
```

<img src="https://raw.githubusercontent.com/why-xdd/inferkit/main/docs/terminal.png" alt="benchmark output: 214 req/s without batching, 3579 with, 10598 with batching and cache" width="100%"/>

*A shorter run of the same script — the ratio is what matters, and it holds.*

---

## Quickstart

```bash
pip install -e ".[server,dev]"
uvicorn inferkit.app:app --port 8000
```

```bash
curl -s localhost:8000/v1/predict \
  -H 'content-type: application/json' \
  -d '{"inputs": ["hello world", "goodbye"], "sticky_key": "user-42"}'
```

```json
{
  "variant": "v1",
  "model": "hashing-embedder",
  "version": "v1",
  "predictions": [[0.31, -0.12, ...], [...]],
  "cache_hits": 0,
  "latency_ms": 6.41
}
```

It starts with a built-in feature-hashing embedder, so there is nothing to
download before the service does something real.

### Serving your own model

```bash
export INFERKIT_VARIANTS='[
  {"key":"v1","target":"myproject.models:ranker_v1","weight":95,"primary":true},
  {"key":"v2","target":"myproject.models:ranker_v2","weight":5}
]'
```

`target` is `module:attribute`, pointing at an instance or a zero-argument
factory. Nothing about your model needs to import inferkit.

---

## The four pieces

### Dynamic batching

Requests are collected for up to `max_latency`, or until `max_batch_size`, then
run as one call and scattered back to their callers.

```
                        ┌─ 5 ms window, max 32 ────┐
  req ──┐               │                          │
  req ──┼──▶ queue ──▶  │  [ 31 inputs ] ──▶ model │ ──▶ scatter ──▶ replies
  req ──┘               └──────────────────────────┘
```

Two details carry most of the value, and both were bugs first — see
[`tests/test_batching.py`](tests/test_batching.py):

- **The batch window starts when collection starts**, not when the first request
  was enqueued. Anchoring it to enqueue time reads like a tighter latency
  promise, but it means that once a backlog forms every request is already older
  than the window — so batches close at size 1 and batching switches itself off
  at exactly the load it exists for. That is the difference between the first
  two benchmark rows.
- **A pending `queue.get()` is never cancelled.** `asyncio.wait_for(queue.get())`
  loses the item when the timeout lands after the queue has already handed it
  over: the caller waits forever on a future nobody will resolve. The getter is
  parked and reused instead.

Beyond `max_queue_size` the batcher raises rather than buffering — the API turns
that into a `503`, which is what keeps latency honest under overload.

### Result caching

Keyed on `blake2b(model, version, input)`. **The model version is part of the
key**: without it a rollout keeps serving the previous model's answers under the
new version's name, and the canary you are watching is measuring nothing.

In-process LRU with TTL by default, Redis for a shared cache across replicas. A
Redis outage degrades to a cache miss — taking the service down to protect an
optimisation is the wrong trade.

### Canary routing with automatic rollback

```python
router.set_weights({"v1": 95, "v2": 5})   # 5% onto the candidate
```

- **Sticky by hash of the caller**, not a coin flip, so one user sees one model
  for the whole rollout. Because it is a hash and not shared state, every replica
  independently routes the same user the same way.
- **Over its error budget, a candidate is demoted on the spot** and traffic
  returns to the primary. Waiting for a human to notice a dashboard is how a 5%
  canary becomes a 5% outage.
- The primary is never auto-demoted. There is nowhere to fall back to, and
  turning a degraded service into a dead one is not a rollback.

```bash
curl -X PUT localhost:8000/v1/variants/weights -d '{"weights":{"v1":50,"v2":50}}'
curl -X POST localhost:8000/v1/variants/v2/reset      # after the fix
```

Watch it happen. [`examples/canary_rollback.py`](examples/canary_rollback.py)
boots the real app with a candidate that raises on every call and drives traffic
through the HTTP layer until the budget is gone:

```bash
python examples/canary_rollback.py
```

<img src="https://raw.githubusercontent.com/why-xdd/inferkit/main/docs/canary.png" alt="The candidate goes from 10% weight to zero and tripped after nine failed requests, and 200 later requests all land on the primary" width="100%"/>

*Nine requests, and the candidate is at zero weight with `tripped: true`. Nobody
was paged, nothing was restarted, and the primary never moved.*

### Metrics

`/metrics` in Prometheus format, with latency buckets chosen for online
inference (1 ms – 2.5 s). Prometheus' defaults start at 5 ms and jump to 10, 25,
50 — which drops nearly all of this traffic into the first bucket and makes p50
and p99 indistinguishable.

```
inferkit_requests_total{variant,outcome}
inferkit_request_latency_seconds_bucket{variant}
inferkit_batch_size_bucket                  # is batching actually happening?
inferkit_cache_events_total{result}
inferkit_queue_depth
inferkit_variant_weight{variant}
inferkit_variant_trips_total{variant}       # automatic rollbacks
```

`inferkit_batch_size` is the one to alert on. If its mean sits near 1, the added
latency is buying nothing and the window needs widening.

---

## API

| method | path | purpose |
|---|---|---|
| `POST` | `/v1/predict` | Predict. Optional `sticky_key`, `variant`, `use_cache`. |
| `GET` | `/v1/variants` | Weights, request counts, error rates, trip state. |
| `PUT` | `/v1/variants/weights` | Shift traffic at runtime. |
| `POST` | `/v1/variants/{key}/reset` | Clear health after a fix. |
| `GET` | `/v1/stats` | Batching, cache and queue counters. |
| `GET` | `/healthz` · `/readyz` | Liveness and readiness — deliberately separate. |
| `GET` | `/metrics` | Prometheus. |

`/healthz` asks "is the process alive", `/readyz` asks "should traffic come
here". Collapsing them means a replica whose every variant has tripped keeps
receiving requests it cannot serve.

---

## Configuration

Every setting is an `INFERKIT_`-prefixed environment variable.

| variable | default | meaning |
|---|---|---|
| `INFERKIT_VARIANTS` | built-in demo | JSON list of `{key, target, weight, primary}` |
| `INFERKIT_MAX_BATCH_SIZE` | `32` | Hard ceiling on one batch |
| `INFERKIT_MAX_LATENCY_MS` | `5` | How long a batch waits to fill |
| `INFERKIT_MAX_QUEUE_SIZE` | `1024` | Backpressure limit before `503` |
| `INFERKIT_CACHE_BACKEND` | `memory` | `memory` · `redis` · `none` |
| `INFERKIT_CACHE_TTL_SECONDS` | `300` | `0` expires immediately |
| `INFERKIT_ERROR_BUDGET` | `0.05` | Error rate that demotes a candidate |
| `INFERKIT_MIN_SAMPLES` | `50` | Requests before the budget applies |

---

## Tests

```bash
pytest          # 53 tests
ruff check .
```

The suite is written around the failure modes rather than the happy path:
results reattaching to the wrong caller, a model returning a short list, a
canary tripping one request too early, a rejected weight update leaving state
half-changed, requests lost to a cancelled `get()`, and batching collapsing
under a backlog. The last two were real bugs this repo shipped with — both now
have a regression test named after what went wrong.

---

## Running it

```bash
docker compose up --build       # service on :8000, Redis cache, Prometheus scrape config
```

---

## What this is not

Not a model server for models you have not written — use Triton or vLLM for
that. inferkit is the async serving layer for a Python model you already have,
where the work left is batching, caching, rollout and observability.

MIT © [why-xdd](https://github.com/why-xdd)
