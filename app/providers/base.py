from typing import Protocol


class Provider(Protocol):

    name: str

    async def generate(
        self,
        prompt: str,
        *,
        response_schema: dict | None = None
    ) -> dict:
        ...