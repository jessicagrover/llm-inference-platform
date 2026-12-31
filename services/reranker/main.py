import os

from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI
from pydantic import BaseModel, Field

from fastembed.rerank.cross_encoder import TextCrossEncoder


MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"

model_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.model = TextCrossEncoder(
        model_name=MODEL_NAME,
        cache_dir=os.getenv("MODEL_CACHE_DIR", "/models"),
        threads=2
    )

    yield


app = FastAPI(
    title="Reranking Service",
    lifespan=lifespan
)


class RerankRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=1000
    )

    documents: list[str] = Field(
        min_length=1,
        max_length=20
    )


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": MODEL_NAME
    }


@app.post("/rerank")
def rerank(request: RerankRequest):

    with model_lock:
        scores = list(
            app.state.model.rerank(
                request.question,
                request.documents
            )
        )

    results = [
        {
            "index": index,
            "score": float(score)
        }
        for index, score in enumerate(scores)
    ]

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return {
        "model": MODEL_NAME,
        "results": results
    }