import argparse
import asyncio
import json
import math
import time

from uuid import uuid4
from statistics import mean
from collections import Counter

import httpx


parser = argparse.ArgumentParser()

parser.add_argument(
    "--endpoint",
    choices=["generate", "rag"],
    default="generate"
)

parser.add_argument("--requests", type=int, default=12)
parser.add_argument("--concurrency", type=int, default=1)

parser.add_argument(
    "--cache-mode",
    choices=["uncached", "warm"],
    default="uncached"
)

parser.add_argument("--document-id")

args = parser.parse_args()

if args.requests < 1 or args.concurrency < 1:
    parser.error("Requests and concurrency must be positive")

if args.endpoint == "rag" and not args.document_id:
    parser.error("--document-id is required for RAG")

RUN_ID = uuid4().hex[:8]


def percentile(values, p):

    if not values:
        return None

    values = sorted(values)

    index = max(
        0,
        math.ceil(len(values) * p / 100) - 1
    )

    return round(values[index], 2)


def get_payload(index):

    identifier = (
        f"{RUN_ID}-warm"
        if args.cache_mode == "warm"
        else f"{RUN_ID}-{index}"
    )

    if args.endpoint == "generate":

        return {
            "prompt": (
                "Explain Redis caching in one short sentence. "
                f"Ignore benchmark identifier {identifier}."
            )
        }

    return {
        "question": (
            "Which platform supports automatic scaling? "
            f"Ignore benchmark identifier {identifier}."
        ),
        "document_id": args.document_id,
        "top_k": 3,
        "use_reranker": True
    }


async def main():

    semaphore = asyncio.Semaphore(args.concurrency)

    path = (
        "/generate"
        if args.endpoint == "generate"
        else "/rag/query"
    )

    async with httpx.AsyncClient(
        base_url="http://localhost:8000",
        timeout=90.0
    ) as client:

        if args.cache_mode == "warm":

            response = await client.post(
                path,
                json=get_payload(0)
            )

            response.raise_for_status()

        async def send_request(index):

            async with semaphore:

                start = time.perf_counter()

                try:

                    response = await client.post(
                        path,
                        json=get_payload(index)
                    )

                    latency = (
                        time.perf_counter() - start
                    ) * 1000

                    if not response.is_success:

                        return {
                            "success": False,
                            "error": str(response.status_code)
                        }

                    result = response.json()

                    return {
                        "success": True,
                        "latency_ms": latency,
                        "cache_hit": result.get(
                            "cache_hit",
                            False
                        ),
                        "supported": result.get("supported")
                    }

                except (httpx.HTTPError, ValueError) as exc:

                    return {
                        "success": False,
                        "error": type(exc).__name__
                    }

        start_time = time.perf_counter()

        results = await asyncio.gather(
            *[
                send_request(index)
                for index in range(args.requests)
            ]
        )

        total_time = time.perf_counter() - start_time

    successful = [
        item for item in results
        if item["success"]
    ]

    latencies = [
        item["latency_ms"]
        for item in successful
    ]

    cache_hits = sum(
        item["cache_hit"]
        for item in successful
    )

    errors = Counter(
        item["error"]
        for item in results
        if not item["success"]
    )

    summary = {
        "endpoint": path,
        "cache_mode": args.cache_mode,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "successful": len(successful),
        "failed": args.requests - len(successful),
        "error_rate_percent": round(
            (args.requests - len(successful))
            / args.requests * 100,
            2
        ),
        "total_time_seconds": round(total_time, 2),
        "successful_requests_per_second": round(
            len(successful) / total_time,
            2
        ),
        "average_latency_ms": (
            round(mean(latencies), 2)
            if latencies else None
        ),
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "cache_hits": cache_hits,
        "cache_hit_rate_percent": (
            round(cache_hits / len(successful) * 100, 2)
            if successful else None
        ),
        "errors": dict(errors)
    }

    if args.endpoint == "rag":

        summary["supported_answers"] = sum(
            item["supported"] is True
            for item in successful
        )

    print(json.dumps(summary, indent=2))


asyncio.run(main())