import argparse
import asyncio
import json
import math
import statistics
import time

import httpx


async def benchmark(args):

    semaphore = asyncio.Semaphore(args.concurrency)

    async with httpx.AsyncClient(timeout=120.0) as client:

        async def send_request(index):

            prompt = (
                f"Task {index}: Explain how Kubernetes "
                "maintains desired state in two sentences."
            )

            async with semaphore:

                start = time.perf_counter()

                if args.backend == "ollama":

                    response = await client.post(
                        f"{args.url}/api/generate",
                        json={
                            "model": args.model,
                            "prompt": prompt,
                            "stream": False,
                            "think": False,
                            "options": {
                                "temperature": 0,
                                "num_ctx": 4096,
                                "num_predict": 128
                            }
                        }
                    )

                else:

                    response = await client.post(
                        f"{args.url}/v1/chat/completions",
                        json={
                            "model": args.model,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": prompt
                                }
                            ],
                            "stream": False,
                            "temperature": 0,
                            "max_tokens": 128,
                            "chat_template_kwargs": {
                                "enable_thinking": False
                            }
                        }
                    )

                response.raise_for_status()

                data = response.json()

                if args.backend == "ollama":
                    tokens = data["eval_count"]
                else:
                    tokens = data["usage"]["completion_tokens"]

                latency = time.perf_counter() - start

                return latency, tokens

        # Warm-up: excluded from benchmark results
        await send_request("warmup")

        start = time.perf_counter()

        results = await asyncio.gather(
            *[
                send_request(i)
                for i in range(args.requests)
            ]
        )

        total_time = time.perf_counter() - start

    latencies = sorted(
        latency for latency, _ in results
    )

    total_tokens = sum(
        tokens for _, tokens in results
    )

    p95_index = math.ceil(
        0.95 * len(latencies)
    ) - 1

    result = {
        "backend": args.backend,
        "model": args.model,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "total_time_seconds": round(total_time, 2),
        "average_latency_ms": round(
            statistics.mean(latencies) * 1000, 2
        ),
        "p50_latency_ms": round(
            statistics.median(latencies) * 1000, 2
        ),
        "p95_latency_ms": round(
            latencies[p95_index] * 1000, 2
        ),
        "requests_per_second": round(
            args.requests / total_time, 2
        ),
        "total_generated_tokens": total_tokens,
        "aggregate_tokens_per_second": round(
            total_tokens / total_time, 2
        )
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        choices=["ollama", "sglang"],
        required=True
    )

    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--concurrency", type=int, default=1)

    args = parser.parse_args()

    if args.requests < 1 or args.concurrency < 1:
        parser.error("Requests and concurrency must be positive")

    args.url = args.url.rstrip("/")

    asyncio.run(benchmark(args))