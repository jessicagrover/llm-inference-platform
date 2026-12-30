import unittest
import httpx

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from redis.exceptions import RedisError

from app.main import app
from app.cache import get_cached_response, build_cache_key
from app.providers.router import ProviderRouter


MOCK_RESPONSE = {
    "model": "qwen3:1.7b",
    "response": "This is a test response.",
    "provider": "ollama-primary"
}


class TestAPI(unittest.TestCase):

    def test_health(self):

        with TestClient(app) as client:
            response = client.get("/health")

        self.assertEqual(response.status_code, 200)

    def test_invalid_prompt(self):

        with TestClient(app) as client:
            response = client.post(
                "/generate",
                json={"prompt": ""}
            )

        self.assertEqual(response.status_code, 422)

    def test_cache_miss(self):

        with patch(
            "app.main.get_cached_response",
            new_callable=AsyncMock,
            return_value=None
        ), patch(
            "app.main.generate_response",
            new_callable=AsyncMock,
            return_value=MOCK_RESPONSE
        ) as inference, patch(
            "app.main.cache_response",
            new_callable=AsyncMock
        ) as cache_write:

            with TestClient(app) as client:
                response = client.post(
                    "/generate",
                    json={"prompt": "Test prompt"}
                )

            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()["cache_hit"])

            inference.assert_awaited_once()
            cache_write.assert_awaited_once()

    def test_cache_hit(self):

        with patch(
            "app.main.get_cached_response",
            new_callable=AsyncMock,
            return_value=MOCK_RESPONSE
        ), patch(
            "app.main.generate_response",
            new_callable=AsyncMock
        ) as inference:

            with TestClient(app) as client:
                response = client.post(
                    "/generate",
                    json={"prompt": "Test prompt"}
                )

            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["cache_hit"])

            inference.assert_not_called()

    def test_cache_key(self):

        key1 = build_cache_key("Hello", "qwen3:1.7b")
        key2 = build_cache_key("Hello", "qwen3:1.7b")
        key3 = build_cache_key("Different", "qwen3:1.7b")

        self.assertEqual(key1, key2)
        self.assertNotEqual(key1, key3)


class TestReliability(unittest.IsolatedAsyncioTestCase):

    async def test_provider_fallback(self):

        primary = SimpleNamespace(
            name="primary",
            generate=AsyncMock(
                side_effect=httpx.ConnectError(
                    "Primary unavailable"
                )
            )
        )

        fallback = SimpleNamespace(
            name="fallback",
            generate=AsyncMock(
                return_value={
                    **MOCK_RESPONSE,
                    "provider": "fallback"
                }
            )
        )

        router = ProviderRouter([primary, fallback])

        result = await router.generate("Test prompt")

        self.assertEqual(result["provider"], "fallback")

        primary.generate.assert_awaited_once()
        fallback.generate.assert_awaited_once()

    async def test_all_providers_fail(self):

        primary = SimpleNamespace(
            name="primary",
            generate=AsyncMock(
                side_effect=httpx.ConnectError("Unavailable")
            )
        )

        fallback = SimpleNamespace(
            name="fallback",
            generate=AsyncMock(
                side_effect=httpx.ConnectError("Unavailable")
            )
        )

        router = ProviderRouter([primary, fallback])

        with self.assertRaises(httpx.ConnectError):
            await router.generate("Test prompt")

    async def test_redis_unavailable(self):

        redis_client = SimpleNamespace(
            get=AsyncMock(
                side_effect=RedisError("Redis unavailable")
            )
        )

        result = await get_cached_response(
            redis_client,
            "test-key"
        )

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
