import os
from uuid import uuid4

from qdrant_client import AsyncQdrantClient, models


QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333"
)

COLLECTION_NAME = "documents"
VECTOR_SIZE = 768


async def ensure_collection(client):
    exists = await client.collection_exists(COLLECTION_NAME)

    if not exists:
        await client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )


async def store_chunks(
    document_id: str,
    filename: str,
    chunks: list,
    embeddings: list
):
    if len(chunks) != len(embeddings):
        raise ValueError("Chunk and embedding counts differ")

    client = AsyncQdrantClient(url=QDRANT_URL)

    try:
        await ensure_collection(client)

        points = [
            models.PointStruct(
                id=str(uuid4()),
                vector=embedding,
                payload={
                    "document_id": document_id,
                    "filename": filename,
                    "page": page,
                    "chunk_index": index,
                    "text": text
                }
            )
            for index, ((page, text), embedding)
            in enumerate(zip(chunks, embeddings))
        ]

        await client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        return len(points)

    finally:
        await client.close()


async def search_chunks(
    query_vector: list[float],
    top_k: int = 3,
    document_id: str | None = None
):
    client = AsyncQdrantClient(url=QDRANT_URL)

    try:
        await ensure_collection(client)

        query_filter = None

        if document_id:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(
                            value=document_id
                        )
                    )
                ]
            )

        result = await client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True
        )

        return [
            {
                "score": point.score,
                **(point.payload or {})
            }
            for point in result.points
        ]

    finally:
        await client.close()