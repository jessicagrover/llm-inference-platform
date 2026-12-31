import unittest

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from app.rag.documents import chunk_text, extract_pages
from app.rag.routes import SearchRequest, rag_query


class TestDocumentProcessing(unittest.TestCase):

    def test_text_extraction(self):

        pages = extract_pages(
            "sample.txt",
            b"Kubernetes manages containers."
        )

        self.assertEqual(
            pages,
            [(1, "Kubernetes manages containers.")]
        )

    def test_chunk_overlap(self):

        chunks = chunk_text(
            "one two three four five",
            chunk_size=3,
            overlap=1
        )

        self.assertEqual(
            chunks,
            [
                "one two three",
                "three four five"
            ]
        )

    def test_empty_document(self):

        self.assertEqual(chunk_text(""), [])


class TestRAG(unittest.IsolatedAsyncioTestCase):

    async def test_rag_without_relevant_context(self):

        retrieval = AsyncMock(return_value=[])

        generator = AsyncMock()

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

        with patch(
            "app.rag.routes.retrieve_context",
            new=retrieval
        ):

            result = await rag_query(
                payload,
                request
            )

        self.assertEqual(
            result["answer"],
            "Insufficient information in the document."
        )

        self.assertFalse(result["supported"])

        self.assertEqual(
            result["citation_ids"],
            []
        )

        generator.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
