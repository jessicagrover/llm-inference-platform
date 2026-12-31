import json
import time

from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, UploadFile, File, HTTPException, Request
from pydantic import BaseModel, Field
from pypdf.errors import PdfReadError

from app.rag.pipeline import (
    ingest_document,
    retrieve_context
)

from app.rag.prompts import (
    build_rag_prompt,
    RAG_PROMPT_VERSION
)

from app.rag.schemas import (
    StructuredAnswer,
    parse_structured_answer
)

from app.metrics import RAG_ANSWERS


router = APIRouter(tags=["RAG"])

MAX_FILE_SIZE = 5 * 1024 * 1024


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    document_id: UUID
    top_k: int = Field(default=3, ge=1, le=5)
    use_reranker: bool = True


@router.post("/documents/upload", status_code=201)
async def upload_document(file: UploadFile = File(...)):

    filename = Path(file.filename or "").name

    try:
        if Path(filename).suffix.lower() not in {
            ".pdf", ".txt", ".md"
        }:
            raise HTTPException(
                status_code=415,
                detail="Unsupported file format"
            )

        content = await file.read(MAX_FILE_SIZE + 1)

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Maximum file size is 5 MB"
            )

        return await ingest_document(
            filename,
            content
        )

    except (ValueError, PdfReadError):
        raise HTTPException(
            status_code=400,
            detail="Unable to process document"
        )

    finally:
        await file.close()


@router.post("/rag/search")
async def semantic_search(request: SearchRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    results = await retrieve_context(
        question=question,
        top_k=request.top_k,
        document_id=str(request.document_id),
        use_reranker=request.use_reranker
    )

    return {
        "question": question,
        "results": results
    }


MIN_RETRIEVAL_SCORE = 0.40


@router.post("/rag/query")
async def rag_query(
    payload: SearchRequest,
    request: Request
):

    start_time = time.perf_counter()

    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    results = await retrieve_context(
        question=question,
        top_k=payload.top_k,
        document_id=str(payload.document_id),
        use_reranker=payload.use_reranker,
        min_score=MIN_RETRIEVAL_SCORE
    )

    relevant_chunks = [
        item for item in results
        if item["score"] >= MIN_RETRIEVAL_SCORE
    ]

    if not relevant_chunks:
        RAG_ANSWERS.labels(
            outcome="unsupported"
        ).inc()

        return {
            "question": question,
            "answer": "Insufficient information in the document.",
            "supported": False,
            "citation_ids": [],
            "retrieved_count": 0,
            "sources": [],
            "model": None,
            "provider": None,
            "cache_hit": False
        }

    sources = [
        {
            "source_id": index + 1,
            "filename": item["filename"],
            "page": item["page"],
            "chunk_index": item["chunk_index"],
            "score": round(item["score"], 4),
            "rerank_score": item.get("rerank_score"),
            "text": item["text"]
        }
        for index, item in enumerate(relevant_chunks)
    ]

    prompt = build_rag_prompt(
        question=question,
        sources=sources
    )

    valid_source_ids = {
        source["source_id"]
        for source in sources
    }

    def validate_response(raw_response: str):

        return parse_structured_answer(
            raw_response,
            valid_source_ids
        )

    result = await request.app.state.generate_with_cache(
        prompt=prompt,
        redis_client=request.app.state.redis,
        cache_namespace=(
            f"rag:{RAG_PROMPT_VERSION}:{payload.document_id}"
        ),
        response_schema=StructuredAnswer.model_json_schema(),
        response_validator=validate_response
    )

    structured = validate_response(
        result.response
    )

    RAG_ANSWERS.labels(
        outcome=(
            "supported"
            if structured.supported
            else "unsupported"
        )
    ).inc()

    cited_sources = [
        source for source in sources
        if source["source_id"] in structured.citation_ids
    ]

    answer = structured.answer

    if structured.supported:

        answer += " " + " ".join(
            f"[{source_id}]"
            for source_id in structured.citation_ids
        )

    latency = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "question": question,
        "answer": answer,
        "supported": structured.supported,
        "citation_ids": structured.citation_ids,
        "model": result.model,
        "provider": result.provider,
        "cache_hit": result.cache_hit,
        "latency_ms": round(latency, 2),
        "inference_latency_ms": result.latency_ms,
        "retrieved_count": len(sources),
        "sources": cited_sources
    }