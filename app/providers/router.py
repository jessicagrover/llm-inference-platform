import logging
import httpx

from collections.abc import Callable

from app.providers.base import Provider
from app.metrics import (
    PROVIDER_ATTEMPTS,
    PROVIDER_FAILURES,
    FALLBACK_ATTEMPTS
)


logger = logging.getLogger(__name__)


class ProviderRouter:

    def __init__(self, providers: list[Provider]):

        if not providers:
            raise ValueError("At least one provider is required")

        self.providers = providers

    async def generate(
        self,
        prompt: str,
        *,
        response_schema: dict | None = None,
        response_validator: Callable[[str], object] | None = None
    ) -> dict:

        for index, provider in enumerate(self.providers):

            PROVIDER_ATTEMPTS.labels(
                provider=provider.name
            ).inc()

            if index > 0:
                FALLBACK_ATTEMPTS.inc()

            try:
                if response_schema is None:

                    result = await provider.generate(prompt)

                else:

                    result = await provider.generate(
                        prompt,
                        response_schema=response_schema
                    )

                if response_validator is not None:

                    try:
                        response_validator(
                            result["response"]
                        )

                    except (ValueError, TypeError, KeyError) as exc:

                        raise httpx.RemoteProtocolError(
                            "Invalid structured provider response"
                        ) from exc

                return result

            except httpx.TransportError:

                PROVIDER_FAILURES.labels(
                    provider=provider.name
                ).inc()

                logger.warning(
                    "Provider %s unavailable",
                    provider.name
                )

                if index == len(self.providers) - 1:
                    raise

            except httpx.HTTPStatusError as exc:

                PROVIDER_FAILURES.labels(
                    provider=provider.name
                ).inc()

                status = exc.response.status_code

                retryable = (
                    status in (408, 429)
                    or status >= 500
                )

                if not retryable:
                    raise

                logger.warning(
                    "Provider %s returned %s",
                    provider.name,
                    status
                )

                if index == len(self.providers) - 1:
                    raise