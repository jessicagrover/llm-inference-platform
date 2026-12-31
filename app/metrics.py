from prometheus_client import Counter, Histogram, Gauge


REQUEST_COUNT = Counter(
    "llm_requests_total",
    "Total inference requests",
    ["status"]
)

REQUEST_DURATION = Histogram(
    "llm_request_duration_seconds",
    "Inference request duration",
    buckets=(
        0.001, 0.005, 0.01, 0.05,
        0.1, 0.5, 1, 2.5, 5, 10,
        20, 30, 60, 120, 180
    )
)

CACHE_REQUESTS = Counter(
    "llm_cache_requests_total",
    "Redis cache requests",
    ["result"]
)

PROVIDER_ATTEMPTS = Counter(
    "llm_provider_attempts_total",
    "Inference provider attempts",
    ["provider"]
)

PROVIDER_FAILURES = Counter(
    "llm_provider_failures_total",
    "Inference provider failures",
    ["provider"]
)

FALLBACK_ATTEMPTS = Counter(
    "llm_fallback_attempts_total",
    "Fallback provider attempts"
)

IN_FLIGHT_REQUESTS = Gauge(
    "llm_in_flight_requests",
    "Currently active inference requests"
)


AI_ENDPOINT_REQUESTS = Counter(
    "platform_ai_endpoint_requests_total",
    "Total requests to AI endpoints",
    ["endpoint", "status"]
)

AI_ENDPOINT_DURATION = Histogram(
    "platform_ai_endpoint_duration_seconds",
    "AI endpoint request duration",
    ["endpoint"],
    buckets=(
        0.05, 0.1, 0.25, 0.5, 1,
        2, 3, 5, 10, 20, 30, 60, 120
    )
)

AI_ENDPOINT_IN_FLIGHT = Gauge(
    "platform_ai_endpoint_in_flight",
    "Active AI requests",
    ["endpoint"]
)

RERANK_OUTCOMES = Counter(
    "platform_rerank_outcomes_total",
    "Reranking outcomes",
    ["outcome"]
)

RAG_ANSWERS = Counter(
    "platform_rag_answers_total",
    "RAG answer outcomes",
    ["outcome"]
)

TOOL_SELECTIONS = Counter(
    "platform_tool_selections_total",
    "Tool selections made by the LLM",
    ["tool"]
)