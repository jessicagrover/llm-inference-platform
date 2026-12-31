import httpx


class SGLangProvider:

    def __init__(self, name, url, model, transport=None):
        self.name = name
        self.url = url.rstrip("/")
        self.model = model
        self.transport = transport

    async def generate(
        self,
        prompt: str,
        *,
        response_schema: dict | None = None
    ) -> dict:

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "max_tokens": 512,
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }

        if response_schema is not None:

            payload["temperature"] = 0

            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_response",
                    "schema": response_schema
                }
            }

        timeout = httpx.Timeout(
            60.0,
            connect=2.0
        )

        async with httpx.AsyncClient(
            timeout=timeout,
            transport=self.transport
        ) as client:

            response = await client.post(
                f"{self.url}/v1/chat/completions",
                json=payload
            )

            response.raise_for_status()

            try:
                result = response.json()
                content = result["choices"][0]["message"]["content"]

                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Empty model response")

                return {
                    "model": result.get("model", self.model),
                    "response": content,
                    "provider": self.name
                }

            except (ValueError, KeyError, IndexError, TypeError):
                raise httpx.RemoteProtocolError(
                    "Invalid SGLang response",
                    request=response.request
                )