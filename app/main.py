import time
import httpx

from pathlib import Path
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from prometheus_client import (
    generate_latest,
    CONTENT_TYPE_LATEST
)

from app.inference import (
    generate_response,
    MODEL_NAME,
    CACHE_MODEL_KEY
)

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
    IN_FLIGHT_REQUESTS,
    AI_ENDPOINT_REQUESTS,
    AI_ENDPOINT_DURATION,
    AI_ENDPOINT_IN_FLIGHT
)

from app.rag.routes import router as rag_router
from app.tools.routes import router as tools_router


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

app.include_router(rag_router)
app.include_router(tools_router)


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


@app.middleware("http")
async def monitor_ai_endpoints(request: Request, call_next):

    endpoint = request.url.path

    monitored_endpoints = {
        "/generate",
        "/documents/upload",
        "/rag/search",
        "/rag/query",
        "/tools/query"
    }

    if (
        request.method != "POST"
        or endpoint not in monitored_endpoints
    ):
        return await call_next(request)

    start = time.perf_counter()
    status = "500"

    AI_ENDPOINT_IN_FLIGHT.labels(
        endpoint=endpoint
    ).inc()

    try:

        response = await call_next(request)

        status = str(response.status_code)

        return response

    finally:

        duration = time.perf_counter() - start

        AI_ENDPOINT_REQUESTS.labels(
            endpoint=endpoint,
            status=status
        ).inc()

        AI_ENDPOINT_DURATION.labels(
            endpoint=endpoint
        ).observe(duration)

        AI_ENDPOINT_IN_FLIGHT.labels(
            endpoint=endpoint
        ).dec()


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


@app.get("/", include_in_schema=False)
async def frontend():

    return FileResponse(
        Path(__file__).parent / "ui" / "index.html"
    )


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


async def generate_with_cache(
    prompt: str,
    redis_client,
    cache_namespace: str | None = None,
    response_schema: dict | None = None,
    response_validator: Callable[[str], object] | None = None
) -> InferenceResponse:

    start_time = time.perf_counter()

    cache_key = build_cache_key(
        prompt,
        CACHE_MODEL_KEY,
        response_schema=response_schema
    )

    if cache_namespace:

        cache_key = f"{cache_namespace}:{cache_key}"

    result = await get_cached_response(
        redis_client,
        cache_key
    )

    if result is not None and response_validator is not None:

        try:
            response_validator(result["response"])

        except (ValueError, TypeError, KeyError):

            result = None

    cache_hit = result is not None

    CACHE_REQUESTS.labels(
        result="hit" if cache_hit else "miss"
    ).inc()

    if not cache_hit:

        try:

            if (
                response_schema is None
                and response_validator is None
            ):
                result = await generate_response(prompt)

            else:
                result = await generate_response(
                    prompt,
                    response_schema=response_schema,
                    response_validator=response_validator
                )

            if response_validator is not None:

                response_validator(result["response"])

        except httpx.TimeoutException:

            raise HTTPException(
                status_code=504,
                detail="Inference request timed out"
            )

        except httpx.HTTPError:

            raise HTTPException(
                status_code=502,
                detail="Inference provider unavailable or invalid response"
            )

        except (ValueError, TypeError, KeyError):

            raise HTTPException(
                status_code=502,
                detail="Invalid inference response"
            )

        await cache_response(
            redis_client,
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


app.state.generate_with_cache = generate_with_cache


@app.post("/generate", response_model=InferenceResponse)
async def generate(request: InferenceRequest):

    return await generate_with_cache(
        request.prompt,
        app.state.redis
    )