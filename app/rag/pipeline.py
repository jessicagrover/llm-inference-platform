import asyncio
from uuid import uuid4

from app.rag.documents import extract_pages, chunk_text
from app.rag.embeddings import embed_texts
from app.rag.vector_store import store_chunks, search_chunks
from app.rag.reranker import rerank_chunks


async def ingest_document(filename: str, content: bytes):

    document_id = str(uuid4())

    pages = await asyncio.to_thread(
        extract_pages,
        filename,
        content
    )

    chunks = []

    for page_number, text in pages:
        for chunk in chunk_text(text):
            chunks.append((page_number, chunk))

    if not chunks:
        raise ValueError("No readable text found")

    embeddings = await embed_texts([
        text for _, text in chunks
    ])

    stored_count = await store_chunks(
        document_id,
        filename,
        chunks,
        embeddings
    )

    return {
        "document_id": document_id,
        "filename": filename,
        "chunks_stored": stored_count
    }


async def retrieve_context(
    question: str,
    top_k: int = 3,
    document_id: str | None = None,
    use_reranker: bool = True,
    min_score: float | None = None
):

    embeddings = await embed_texts(
        [question],
        is_query=True
    )

    candidate_count = (
        max(10, top_k)
        if use_reranker
        else top_k
    )

    chunks = await search_chunks(
        query_vector=embeddings[0],
        top_k=candidate_count,
        document_id=document_id
    )

    if min_score is not None:

        chunks = [
            chunk for chunk in chunks
            if chunk["score"] >= min_score
        ]

    if use_reranker:

        chunks = await rerank_chunks(
            question,
            chunks
        )

    return chunks[:top_k]