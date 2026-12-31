import httpx


class OllamaProvider:

    def __init__(self, name, url, model):
        self.name = name
        self.url = url
        self.model = model

    async def generate(
        self,
        prompt: str,
        *,
        response_schema: dict | None = None
    ) -> dict:

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False
        }

        if response_schema is not None:

            payload["format"] = response_schema

            payload["options"] = {
                "temperature": 0
            }

        timeout = httpx.Timeout(
            60.0,
            connect=2.0
        )

        async with httpx.AsyncClient(
            timeout=timeout
        ) as client:

            response = await client.post(
                f"{self.url}/api/generate",
                json=payload
            )

            response.raise_for_status()

            result = response.json()

            return {
                "model": result["model"],
                "response": result["response"],
                "provider": self.name
            }