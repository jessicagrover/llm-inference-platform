import json
import unittest
import httpx

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic import ValidationError

from app.rag.schemas import (
    StructuredAnswer,
    parse_structured_answer
)

from app.rag.reranker import rerank_chunks
from app.providers.router import ProviderRouter
from app.main import app, generate_with_cache


class TestStructuredAnswers(unittest.TestCase):

    def test_valid_answer(self):

        answer = StructuredAnswer.model_validate({
            "supported": True,
            "answer": "Kubernetes",
            "citation_ids": [1]
        })

        self.assertTrue(answer.supported)

    def test_missing_citations(self):

        with self.assertRaises(ValidationError):

            StructuredAnswer.model_validate({
                "supported": True,
                "answer": "Kubernetes",
                "citation_ids": []
            })

    def test_invalid_citation_reference(self):

        raw = json.dumps({
            "supported": True,
            "answer": "Kubernetes",
            "citation_ids": [99]
        })

        with self.assertRaises(ValueError):

            parse_structured_answer(raw, {1, 2, 3})

    def test_valid_abstention(self):

        answer = StructuredAnswer.model_validate({
            "supported": False,
            "answer": "Insufficient information in the document.",
            "citation_ids": []
        })

        self.assertFalse(answer.supported)


class TestReranker(unittest.IsolatedAsyncioTestCase):

    async def test_reranking_order(self):

        chunks = [
            {"text": "Redis", "score": 0.8},
            {"text": "Kubernetes", "score": 0.7}
        ]

        response = httpx.Response(
            200,
            request=httpx.Request(
                "POST",
                "http://reranker:8080/rerank"
            ),
            json={
                "results": [
                    {"index": 1, "score": 9.0},
                    {"index": 0, "score": -5.0}
                ]
            }
        )

        with patch(
            "app.rag.reranker.httpx.AsyncClient"
        ) as mock_client:

            client = (
                mock_client.return_value
                .__aenter__.return_value
            )

            client.post = AsyncMock(
                return_value=response
            )

            results = await rerank_chunks(
                "Container orchestration",
                chunks
            )

        self.assertEqual(
            results[0]["text"],
            "Kubernetes"
        )

        self.assertEqual(results[0]["score"], 0.7)

        self.assertEqual(
            results[0]["rerank_score"],
            9.0
        )

    async def test_reranker_failure(self):

        chunks = [
            {"text": "Kubernetes", "score": 0.8}
        ]

        with patch(
            "app.rag.reranker.httpx.AsyncClient"
        ) as mock_client:

            client = (
                mock_client.return_value
                .__aenter__.return_value
            )

            client.post = AsyncMock(
                side_effect=httpx.ConnectError(
                    "Reranker unavailable"
                )
            )

            results = await rerank_chunks(
                "Test question",
                chunks
            )

        self.assertEqual(results, chunks)


class TestProviderFallback(unittest.IsolatedAsyncioTestCase):

    async def test_invalid_structured_response_fallback(self):

        primary = SimpleNamespace(
            name="mock-primary",
            generate=AsyncMock(return_value={
                "model": "mock",
                "provider": "mock-primary",
                "response": "Invalid JSON"
            })
        )

        valid_response = json.dumps({
            "supported": True,
            "answer": "Kubernetes",
            "citation_ids": [1]
        })

        fallback = SimpleNamespace(
            name="mock-fallback",
            generate=AsyncMock(return_value={
                "model": "mock",
                "provider": "mock-fallback",
                "response": valid_response
            })
        )

        router = ProviderRouter([
            primary,
            fallback
        ])

        result = await router.generate(
            "Test structured generation",
            response_schema=(
                StructuredAnswer.model_json_schema()
            ),
            response_validator=lambda raw: (
                parse_structured_answer(raw, {1})
            )
        )

        self.assertEqual(
            result["provider"],
            "mock-fallback"
        )

        fallback.generate.assert_awaited_once()


class TestValidatedCache(unittest.IsolatedAsyncioTestCase):

    async def test_invalid_response_not_cached(self):

        with (
            patch(
                "app.main.get_cached_response",
                new=AsyncMock(return_value=None)
            ),
            patch(
                "app.main.generate_response",
                new=AsyncMock(return_value={
                    "model": "mock",
                    "provider": "mock",
                    "response": "Invalid JSON"
                })
            ),
            patch(
                "app.main.cache_response",
                new=AsyncMock()
            ) as mock_cache
        ):

            from fastapi import HTTPException

            with self.assertRaises(HTTPException) as exc:

                await generate_with_cache(
                    prompt="Test invalid response",
                    redis_client=object(),
                    response_schema=(
                        StructuredAnswer.model_json_schema()
                    ),
                    response_validator=lambda raw: (
                        parse_structured_answer(raw, {1})
                    )
                )

            self.assertEqual(
                exc.exception.status_code,
                502
            )

            mock_cache.assert_not_awaited()


class TestTools(unittest.IsolatedAsyncioTestCase):

    async def test_calculator_execution(self):

        model_response = SimpleNamespace(
            model="mock-model",
            provider="mock-provider",
            cache_hit=False,
            response=json.dumps({
                "tool": "calculator",
                "operation": "multiply",
                "left": 17.0,
                "right": 23.0,
                "search_query": None
            })
        )

        with (
            patch.object(
                app.state,
                "redis",
                object(),
                create=True
            ),
            patch.object(
                app.state,
                "generate_with_cache",
                new=AsyncMock(
                    return_value=model_response
                )
            )
        ):

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test"
            ) as client:

                response = await client.post(
                    "/tools/query",
                    json={
                        "question": "What is 17 times 23?"
                    }
                )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["tool_result"]["value"],
            391.0
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)