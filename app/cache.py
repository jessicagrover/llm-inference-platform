import os
import json
import hashlib
import logging

from redis.asyncio import Redis
from redis.exceptions import RedisError


logger = logging.getLogger(__name__)

REDIS_URL = os.getenv(
    "REDIS_URL",
    "redis://localhost:6379/0"
)

CACHE_TTL_SECONDS = int(
    os.getenv("CACHE_TTL_SECONDS", "300")
)


def create_cache_client():
    return Redis.from_url(
        REDIS_URL,
        decode_responses=True,
        socket_connect_timeout=1,
        socket_timeout=1
    )


def build_cache_key(
    prompt: str,
    model: str,
    response_schema: dict | None = None
) -> str:

    payload = {
        "prompt": prompt,
        "model": model,
        "provider": "ollama",
        "think": False
    }

    if response_schema is not None:

        payload["response_schema"] = response_schema

    data = json.dumps(
        payload,
        sort_keys=True
    )

    hashed_key = hashlib.sha256(
        data.encode()
    ).hexdigest()

    return f"inference:v2:{hashed_key}"


async def get_cached_response(client, key):

    try:
        value = await client.get(key)

        if value is not None:
            return json.loads(value)

    except (RedisError, ValueError):
        logger.warning("Cache read failed")

    return None


async def cache_response(client, key, result):

    try:
        await client.set(
            key,
            json.dumps(result),
            ex=CACHE_TTL_SECONDS
        )

    except RedisError:
        logger.warning("Cache write failed")