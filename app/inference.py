import os

from app.providers.ollama import OllamaProvider
from app.providers.router import ProviderRouter


MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "qwen3:1.7b"
)

primary = OllamaProvider(
    name="ollama-primary",
    url=os.getenv(
        "OLLAMA_URL",
        "http://localhost:11434"
    ),
    model=MODEL_NAME
)

fallback = OllamaProvider(
    name="ollama-fallback",
    url=os.getenv(
        "FALLBACK_OLLAMA_URL",
        "http://ollama-fallback:11434"
    ),
    model=MODEL_NAME
)

router = ProviderRouter(
    providers=[primary, fallback]
)


async def generate_response(prompt: str) -> dict:

    return await router.generate(prompt)