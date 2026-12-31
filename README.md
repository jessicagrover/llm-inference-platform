# LLM Inference & Applied AI Platform

An end-to-end AI application and inference platform built with
Python, FastAPI, Docker, AWS, Terraform, Ollama, Qdrant,
Redis, Prometheus and Grafana.

The project demonstrates model serving, provider reliability,
retrieval-augmented generation, structured AI outputs, tool
calling, evaluation, observability and infrastructure automation.

## Architecture

```mermaid
flowchart TD
    U[Browser or API Client] --> API[FastAPI]

    API --> RAG[RAG Pipeline]
    API --> T[Tool Calling]
    API --> G[Shared Inference Service]

    RAG --> E[Ollama Embeddings]
    RAG --> Q[(Qdrant Vector Database)]
    RAG --> X[MiniLM Reranker]
    RAG --> G

    T --> G
    T --> C[Calculator]
    T --> RAG

    G <--> R[(Redis Cache)]
    G --> P[Provider Router]

    P --> O[Ollama Primary]
    P --> F[Ollama Fallback]
    P -. Optional GPU backend .-> S[AWS EC2 / SGLang]

    M[Prometheus] -. Scrapes metrics .-> API
    D[Grafana] --> M
```

## Features

### Inference Platform

- Asynchronous FastAPI inference endpoints
- Local Qwen3 model serving through Ollama
- Provider abstraction and automatic fallback
- Redis response caching with TTL
- Request validation, timeouts and error handling
- Optional SGLang inference provider for AWS GPU infrastructure

### Applied AI

- PDF, TXT and Markdown document ingestion
- Text extraction and overlapping text chunking
- Nomic embeddings with 768-dimensional vectors
- Qdrant cosine-similarity semantic search
- Optional MiniLM cross-encoder reranking using ONNX Runtime
- Retrieval-augmented generation with source citations
- Versioned prompt templates
- Schema-constrained output generation and Pydantic validation
- Citation integrity checks and model abstention
- Application-managed calculator and document search tool calling
- Browser-based AI application interface

### Infrastructure and Operations

- Terraform-managed AWS EC2 infrastructure
- Docker Compose deployment
- NVIDIA GPU infrastructure configuration
- Prometheus application metrics
- Grafana dashboards provisioned as code
- Automated tests and GitHub Actions CI
- Reproducible evaluation and benchmarking scripts

## Technology Stack

| Layer | Technologies |
|---|---|
| Backend | Python, FastAPI, AsyncIO, HTTPX |
| Inference | Ollama, Qwen3, optional SGLang |
| Embeddings | Nomic Embed Text |
| Reranking | MiniLM, FastEmbed, ONNX Runtime |
| Vector database | Qdrant |
| Caching | Redis |
| Infrastructure | AWS EC2, Terraform |
| Containers | Docker, Docker Compose |
| Observability | Prometheus, Grafana |
| CI/CD | GitHub Actions |
| Evaluation | Custom Python evaluation framework |

## Run Locally

Prerequisites:

- Docker
- Docker Compose
- Sufficient memory for local model execution

Start the services:

```bash
docker compose up -d --build
```

Download the models:

```bash
docker compose exec ollama ollama pull qwen3:1.7b
docker compose exec ollama ollama pull nomic-embed-text:v1.5
docker compose exec ollama-fallback ollama pull qwen3:1.7b
```

The reranker downloads its model during its first startup.
Check service readiness using:

```bash
docker compose ps
docker compose logs --tail=30 reranker
```

## Application Endpoints

| Endpoint | Purpose |
|---|---|
| `/` | AI application interface |
| `/docs` | Interactive FastAPI documentation |
| `/health` | Application health |
| `/generate` | LLM text generation |
| `/documents/upload` | Document ingestion |
| `/rag/search` | Semantic retrieval |
| `/rag/query` | Grounded document Q&A |
| `/tools/query` | Model-selected tool execution |
| `/metrics` | Prometheus metrics |

Local URLs:

- Application: http://localhost:8000
- Swagger: http://localhost:8000/docs
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000
- Qdrant: http://localhost:6333

## RAG Evaluation

Evaluation dataset: 12 labeled passages and 11 questions,
including eight answerable and three unsupported questions.

| Metric | Semantic Search | With Reranking |
|---|---:|---:|
| Recall@3 | 100% | 100% |
| MRR@3 | 1.00 | 1.00 |
| Answer keyword match | 87.5% | 87.5% |
| Citation evidence recall | 87.5% | 87.5% |
| Abstention accuracy | 100% | 100% |
| Average latency | 1,983 ms | 1,767 ms |

The evaluation found no measurable retrieval-quality
improvement from reranking on this small synthetic dataset.

Both configurations incorrectly abstained on one answerable
question. Keyword matching is a basic correctness proxy, not
a comprehensive semantic or factual-grounding evaluation.

Run the evaluation:

```bash
docker compose exec -T \
  -e EVAL_DATA="$(cat evaluation/dataset.json)" \
  api python - < scripts/evaluate_rag.py
```

## Performance Benchmarks

Local CPU-backed inference and RAG load testing:

| Workload | Concurrency | Avg. Latency | P95 Latency |
|---|---:|---:|---:|
| Inference | 1 | 1,344 ms | 2,259 ms |
| Inference | 3 | 2,327 ms | 2,957 ms |
| Inference | 6 | 4,857 ms | 6,502 ms |
| Cached inference | 6 | 9.43 ms | 16.69 ms |
| RAG | 3 | 6,995 ms | 9,234 ms |
| Cached RAG | 3 | 323 ms | 398 ms |

Results:

- 72 measured requests completed with zero observed errors.
- 99.8% observed average inference latency reduction
  with warm caching at concurrency six.
- 95.4% observed average RAG latency reduction with
  warm generation caching at concurrency three.
- Highest observed uncached inference throughput occurred
  at concurrency three.

These are small local experiments, not sustained production
capacity measurements.

Raw results are available under `evaluation/`.

## Automated Testing

```bash
docker compose run --rm --no-deps \
  -v "$PWD/tests:/tests:ro" \
  --entrypoint python \
  api -m unittest discover -s /tests -v
```

Test coverage includes API validation, caching, provider fallback,
RAG, structured responses, reranking and tool execution.

All 21 automated tests passed locally.

## AWS GPU Engineering

The repository contains:

- Terraform configuration for an NVIDIA A10G-backed
  AWS g5.xlarge instance
- SSM-based instance access
- SGLang container deployment script
- SGLang provider integration
- CUDA and inference benchmark scripts

Status: Terraform validation and planning have been completed,
and the SGLang provider has been tested using mocked responses.

Actual AWS GPU deployment, CUDA verification and CPU-versus-GPU
benchmarking are pending AWS GPU quota approval.

## Security and Limitations

- Local services are intended for development and demonstration.
- Document content is treated as untrusted input.
- Structured outputs and tool arguments are validated.
- Arbitrary code execution is not permitted through tool calling.
- Tensor and GPU performance measurements remain pending.
- Production authentication, multi-tenant isolation and
  conversational memory are not implemented.
- Terraform state and credentials are excluded from version control.

## Project Goal

Demonstrate an integrated AI platform combining reliable LLM
serving, applied AI engineering, infrastructure automation,
evaluation, performance optimization and production-oriented
observability.

## Application Screenshots

### AI Chat
![AI Chat](docs/screenshots/chat.png)

### RAG with Source Citations
![RAG](docs/screenshots/rag.png)

### Tool Calling
![Tool Calling](docs/screenshots/tool-calling.png)

### Grafana Dashboard
![Grafana](docs/screenshots/grafana.png)

### Prometheus Monitoring
![Prometheus](docs/screenshots/prometheus.png)

### Automated Testing
![Tests](docs/screenshots/tests.png)