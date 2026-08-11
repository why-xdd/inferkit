"""FastAPI surface.

A thin translation layer: HTTP in, :class:`InferenceService` out. The interesting
behaviour lives in the modules this imports, which is what makes it testable
without a client.

Two endpoints deserve a note. ``/healthz`` answers "is the process alive" and
``/readyz`` answers "should traffic come here" — collapsing them into one probe
means a service whose every variant has tripped keeps receiving requests it
cannot serve.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from .cache import Cache, LRUCache, NullCache, RedisCache
from .config import Settings
from .metrics import Metrics
from .models import load_model
from .routing import NoHealthyVariant, Variant
from .service import InferenceService, build_service


class PredictRequest(BaseModel):
    inputs: list[str] = Field(..., min_length=1)
    sticky_key: str | None = Field(
        default=None,
        description="Stable caller identity. Same key always routes to the same "
        "variant, so a rollout never shows one user two different models.",
    )
    variant: str | None = Field(
        default=None, description="Pin a variant, bypassing the router."
    )
    use_cache: bool = True


class PredictResponse(BaseModel):
    variant: str
    model: str
    version: str
    predictions: list[Any]
    cache_hits: int
    latency_ms: float


class WeightsRequest(BaseModel):
    weights: dict[str, float]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    ready: bool


def build_cache(settings: Settings) -> Cache:
    if settings.cache_backend == "memory":
        return LRUCache(
            capacity=settings.cache_capacity, ttl=settings.cache_ttl_seconds
        )
    if settings.cache_backend == "redis":
        return RedisCache.from_url(
            settings.redis_url, ttl=int(settings.cache_ttl_seconds)
        )
    return NullCache()


def build_variants(settings: Settings) -> list[Variant]:
    return [
        Variant(
            key=cfg.key,
            model=load_model(cfg.target),
            weight=cfg.weight,
            primary=cfg.primary,
        )
        for cfg in settings.variants
    ]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service = build_service(
            build_variants(settings),
            cache=build_cache(settings),
            metrics=metrics,
            error_budget=settings.error_budget,
            min_samples=settings.min_samples,
            max_batch_size=settings.max_batch_size,
            max_latency=settings.max_latency,
            max_queue_size=settings.max_queue_size,
        )
        await service.start()
        app.state.service = service
        try:
            yield
        finally:
            await service.aclose()

    app = FastAPI(
        title="inferkit",
        version="0.1.0",
        summary="Batched, cached, canary-routed model serving.",
        lifespan=lifespan,
    )

    def get_service(request: Request) -> InferenceService:
        service: InferenceService | None = getattr(request.app.state, "service", None)
        if service is None:  # pragma: no cover - only if lifespan was skipped
            raise HTTPException(503, "service not initialised")
        return service

    @app.post("/v1/predict", response_model=PredictResponse)
    async def predict(
        body: PredictRequest, service: InferenceService = Depends(get_service)
    ) -> PredictResponse:
        if len(body.inputs) > settings.max_inputs_per_request:
            raise HTTPException(
                413,
                f"at most {settings.max_inputs_per_request} inputs per request",
            )
        try:
            result = await service.predict(
                body.inputs,
                sticky_key=body.sticky_key,
                variant_key=body.variant,
                use_cache=body.use_cache,
            )
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except NoHealthyVariant as exc:
            raise HTTPException(503, str(exc)) from exc
        except asyncio.QueueFull as exc:
            # Backpressure, not failure: shedding load here is what keeps the
            # queue bounded and latency honest under overload.
            raise HTTPException(503, "overloaded, retry shortly") from exc
        return PredictResponse(**result.as_dict())

    @app.get("/v1/variants")
    async def variants(service: InferenceService = Depends(get_service)) -> dict:
        return service.router.snapshot()

    @app.put("/v1/variants/weights")
    async def set_weights(
        body: WeightsRequest, service: InferenceService = Depends(get_service)
    ) -> dict:
        try:
            service.router.set_weights(body.weights)
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return service.router.snapshot()

    @app.post("/v1/variants/{key}/reset")
    async def reset_variant(
        key: str, service: InferenceService = Depends(get_service)
    ) -> dict:
        try:
            service.router.reset(key)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return service.router.snapshot()

    @app.get("/v1/stats")
    async def stats(service: InferenceService = Depends(get_service)) -> dict:
        return service.stats()

    @app.get("/healthz", response_model=HealthResponse)
    async def healthz(service: InferenceService = Depends(get_service)) -> HealthResponse:
        ready = service.ready()
        return HealthResponse(status="ok" if ready else "degraded", ready=ready)

    @app.get("/readyz", response_model=HealthResponse)
    async def readyz(
        response: Response, service: InferenceService = Depends(get_service)
    ) -> HealthResponse:
        ready = service.ready()
        if not ready:
            response.status_code = 503
        return HealthResponse(status="ok" if ready else "degraded", ready=ready)

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(
            generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST
        )

    return app


app = create_app()
