import os

import httpx


OLLAMA_URL = os.getenv(
    "OLLAMA_EMBEDDINGS_URL",
    "http://localhost:11434"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "nomic-embed-text:v1.5"
)


async def embed_texts(
    texts: list[str],
    is_query: bool = False
) -> list[list[float]]:

    if not texts:
        return []

    prefix = (
        "search_query: "
        if is_query
        else "search_document: "
    )

    embeddings = []

    async with httpx.AsyncClient(timeout=60.0) as client:

        for start in range(0, len(texts), 16):
            batch = texts[start:start + 16]

            response = await client.post(
                f"{OLLAMA_URL}/api/embed",
                json={
                    "model": EMBEDDING_MODEL,
                    "input": [prefix + text for text in batch],
                    "truncate": False
                }
            )

            response.raise_for_status()

            embeddings.extend(
                response.json()["embeddings"]
            )

    return embeddings