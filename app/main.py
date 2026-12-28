import time
import httpx

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.inference import generate_response


app = FastAPI(
    title="AWS LLM Inference Platform",
    version="0.1.0"
)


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


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/generate", response_model=InferenceResponse)
async def generate(request: InferenceRequest):

    start_time = time.perf_counter()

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

    latency = (
        time.perf_counter() - start_time
    ) * 1000

    return InferenceResponse(
        model=result["model"],
        response=result["response"],
        latency_ms=round(latency, 2),
        provider="ollama"
    )