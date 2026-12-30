import time
import httpx

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field
from prometheus_client import (
    generate_latest,
    CONTENT_TYPE_LATEST
)

from app.inference import generate_response, MODEL_NAME

from app.cache import (
    create_cache_client,
    build_cache_key,
    get_cached_response,
    cache_response
)

from app.metrics import (
    REQUEST_COUNT,
    REQUEST_DURATION,
    CACHE_REQUESTS,
    IN_FLIGHT_REQUESTS
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.redis = create_cache_client()

    try:
        yield
    finally:
        await app.state.redis.aclose()


app = FastAPI(
    title="AWS LLM Inference Platform",
    version="0.2.0",
    lifespan=lifespan
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    if request.url.path != "/generate":
        return await call_next(request)

    start_time = time.perf_counter()
    status = "500"

    IN_FLIGHT_REQUESTS.inc()

    try:
        response = await call_next(request)

        status = str(response.status_code)

        return response

    finally:
        duration = time.perf_counter() - start_time

        REQUEST_COUNT.labels(status=status).inc()

        REQUEST_DURATION.observe(duration)

        IN_FLIGHT_REQUESTS.dec()


class InferenceRequest(BaseModel):
    prompt: str = Field(
        min_length=1,
        max_length=10000
    )


class InferenceResponse(BaseModel):
    model: str
    response: str
    latency_ms: float
    provider: str
    cache_hit: bool


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/metrics")
async def metrics():

    return Response(
        content=generate_latest(),
        headers={
            "Content-Type": CONTENT_TYPE_LATEST
        }
    )


@app.post("/generate", response_model=InferenceResponse)
async def generate(request: InferenceRequest):

    start_time = time.perf_counter()

    cache_key = build_cache_key(
        request.prompt,
        MODEL_NAME
    )

    # Check Redis first
    result = await get_cached_response(
        app.state.redis,
        cache_key
    )

    cache_hit = result is not None

    CACHE_REQUESTS.labels(
        result="hit" if cache_hit else "miss"
    ).inc()

    # If unavailable in Redis, call the LLM
    if not cache_hit:

        try:
            result = await generate_response(
                request.prompt
            )

        except httpx.TimeoutException:
            raise HTTPException(
                status_code=504,
                detail="Inference request timed out"
            )

        except httpx.HTTPError:
            raise HTTPException(
                status_code=502,
                detail="Inference provider unavailable"
            )

        # Store successful inference response
        await cache_response(
            app.state.redis,
            cache_key,
            {
                "model": result["model"],
                "response": result["response"],
                "provider": result["provider"]
            }
        )

    latency = (
        time.perf_counter() - start_time
    ) * 1000

    return InferenceResponse(
        model=result["model"],
        response=result["response"],
        latency_ms=round(latency, 2),
        provider=result["provider"],
        cache_hit=cache_hit
    )