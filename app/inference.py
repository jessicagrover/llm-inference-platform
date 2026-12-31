import os

from app.providers.ollama import OllamaProvider
from app.providers.sglang import SGLangProvider
from app.providers.router import ProviderRouter


MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "qwen3:1.7b"
)

SGLANG_ENABLED = os.getenv(
    "SGLANG_ENABLED",
    "false"
).lower() in {"true", "1", "yes"}

SGLANG_MODEL = os.getenv(
    "SGLANG_MODEL",
    "Qwen/Qwen3-1.7B"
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

providers = [primary, fallback]

if SGLANG_ENABLED:

    gpu_provider = SGLangProvider(
        name="sglang-gpu",
        url=os.getenv(
            "SGLANG_URL",
            "http://localhost:30000"
        ),
        model=SGLANG_MODEL
    )

    providers.insert(0, gpu_provider)


CACHE_MODEL_KEY = (
    f"{MODEL_NAME}|sglang:{SGLANG_MODEL}"
    if SGLANG_ENABLED
    else MODEL_NAME
)


router = ProviderRouter(providers=providers)


async def generate_response(
    prompt: str,
    *,
    response_schema=None,
    response_validator=None
) -> dict:

    if (
        response_schema is None
        and response_validator is None
    ):
        return await router.generate(prompt)

    return await router.generate(
        prompt,
        response_schema=response_schema,
        response_validator=response_validator
    )
