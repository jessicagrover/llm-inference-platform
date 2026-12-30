import logging
import httpx

from app.providers.base import Provider


logger = logging.getLogger(__name__)


class ProviderRouter:

    def __init__(self, providers: list[Provider]):

        if not providers:
            raise ValueError("At least one provider is required")

        self.providers = providers

    async def generate(self, prompt: str) -> dict:

        for index, provider in enumerate(self.providers):

            try:
                return await provider.generate(prompt)

            except httpx.TransportError:

                logger.warning(
                    "Provider %s unavailable",
                    provider.name
                )

                if index == len(self.providers) - 1:
                    raise

            except httpx.HTTPStatusError as exc:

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