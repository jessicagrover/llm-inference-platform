## Initial Concurrency Test

The inference API was tested with five concurrent
requests using Python AsyncIO and HTTPX.

| Metric | Result |
|---|---|
| Concurrent requests | 5 |
| Successful responses | 5 |
| Total execution time | 1.68 seconds |
| Average request latency | 998 ms |
| Minimum latency | 370 ms |
| Maximum latency | 1650 ms |
| Observed throughput | 2.98 requests/sec |

All requests completed successfully.

These results represent an initial local concurrency
test, not a sustained load benchmark.

## Retrieval-Augmented Generation (RAG)

- PDF, TXT and Markdown document ingestion
- Overlapping text chunking
- Nomic 768-dimensional embeddings via Ollama
- Qdrant vector storage and cosine similarity search
- Document-scoped semantic retrieval
- Context-grounded answer generation
- Source references with page and chunk metadata
- Redis response caching
- Integration with existing LLM provider fallback

### API Endpoints

POST /documents/upload
POST /rag/search
POST /rag/query

### Initial Performance Results

| Metric | Result |
|---|---:|
| Uncached RAG latency | 5319.56 ms |
| Cached RAG latency | 217.94 ms |
| Observed latency reduction | 95.9% |
| Observed speedup | 24.4x |

These results represent an initial local experiment,
not a comprehensive production benchmark.
