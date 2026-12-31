import os
import math
import logging
import httpx

from app.metrics import RERANK_OUTCOMES


logger = logging.getLogger(__name__)

RERANKER_URL = os.getenv(
    "RERANKER_URL",
    "http://reranker:8080"
)


async def rerank_chunks(
    question: str,
    chunks: list[dict]
) -> list[dict]:

    if not chunks:
        return []

    payload = {
        "question": question,
        "documents": [
            chunk["text"]
            for chunk in chunks
        ]
    }

    try:

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(
                10.0,
                connect=2.0
            )
        ) as client:

            response = await client.post(
                f"{RERANKER_URL}/rerank",
                json=payload
            )

            response.raise_for_status()

            results = response.json()["results"]

        indices = [item["index"] for item in results]

        if (
            len(indices) != len(chunks)
            or set(indices) != set(range(len(chunks)))
        ):
            raise ValueError("Invalid reranking indices")

        ranked_chunks = []

        for item in results:

            score = float(item["score"])

            if not math.isfinite(score):
                raise ValueError("Invalid reranking score")

            ranked_chunks.append({
                **chunks[item["index"]],
                "rerank_score": score
            })

        ranked_chunks.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        RERANK_OUTCOMES.labels(
            outcome="success"
        ).inc()

        return ranked_chunks

    except (
        httpx.HTTPError,
        ValueError,
        KeyError,
        TypeError,
        IndexError
    ):

        logger.warning(
            "Reranker unavailable. Using semantic search results."
        )

        RERANK_OUTCOMES.labels(
            outcome="fallback"
        ).inc()

        return chunks