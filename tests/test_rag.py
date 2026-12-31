import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from app.rag.documents import chunk_text, extract_pages
from app.rag.routes import SearchRequest, rag_query


def test_text_extraction():
    pages = extract_pages(
        "sample.txt",
        b"Kubernetes manages containers."
    )

    assert pages == [
        (1, "Kubernetes manages containers.")
    ]


def test_chunk_overlap():
    chunks = chunk_text(
        "one two three four five",
        chunk_size=3,
        overlap=1
    )

    assert chunks == [
        "one two three",
        "three four five"
    ]


def test_empty_document():
    assert chunk_text("") == []


def test_rag_without_relevant_context(monkeypatch):
    retrieval = AsyncMock(return_value=[])
    generator = AsyncMock()

    monkeypatch.setattr(
        "app.rag.routes.retrieve_context",
        retrieval
    )

    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                generate_with_cache=generator
            )
        )
    )

    payload = SearchRequest(
        question="What is the capital of Japan?",
        document_id=uuid4()
    )

    result = asyncio.run(
        rag_query(payload, request)
    )

    assert result["answer"] == (
        "Insufficient information in the document."
    )

    generator.assert_not_awaited()
