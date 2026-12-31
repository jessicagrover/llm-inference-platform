import os
import re
import json
import time
import asyncio

from uuid import uuid4
from statistics import mean

import httpx

from app.rag.embeddings import embed_texts
from app.rag.vector_store import store_chunks


DATASET = json.loads(os.environ["EVAL_DATA"])

TOP_K = 3


def contains_term(answer, term):

    answer = " ".join(
        re.findall(r"[a-z0-9]+", answer.lower())
    )

    term = " ".join(
        re.findall(r"[a-z0-9]+", term.lower())
    )

    return f" {term} " in f" {answer} "


async def evaluate(client, document_id, use_reranker):

    records = []

    for case in DATASET["questions"]:

        payload = {
            "question": case["question"],
            "document_id": document_id,
            "top_k": TOP_K,
            "use_reranker": use_reranker
        }

        search_response = await client.post(
            "/rag/search",
            json=payload
        )

        search_response.raise_for_status()

        retrieved = search_response.json()["results"]

        retrieved_ids = [
            item["chunk_index"]
            for item in retrieved
        ]

        expected = set(case["relevant_chunks"])

        answerable = bool(expected)

        recall = None
        reciprocal_rank = None

        if answerable:

            recall = (
                len(expected.intersection(retrieved_ids))
                / len(expected)
            )

            reciprocal_rank = next(
                (
                    1 / rank
                    for rank, chunk_id in enumerate(
                        retrieved_ids,
                        start=1
                    )
                    if chunk_id in expected
                ),
                0.0
            )

        start = time.perf_counter()

        query_response = await client.post(
            "/rag/query",
            json=payload
        )

        query_response.raise_for_status()

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        result = query_response.json()

        cited_chunks = {
            item["chunk_index"]
            for item in result.get("sources", [])
        }

        keyword_match = None
        citation_recall = None
        abstained_correctly = None

        if answerable:

            keyword_match = (
                result["supported"]
                and all(
                    contains_term(result["answer"], term)
                    for term in case["expected_terms"]
                )
            )

            citation_recall = (
                len(expected.intersection(cited_chunks))
                / len(expected)
            )

        else:

            abstained_correctly = (
                not result["supported"]
                and not result["citation_ids"]
            )

        records.append({
            "id": case["id"],
            "question": case["question"],
            "answer": result["answer"],
            "retrieved_chunks": retrieved_ids,
            "expected_chunks": sorted(expected),
            "cited_chunks": sorted(cited_chunks),
            "recall_at_3": recall,
            "reciprocal_rank": reciprocal_rank,
            "keyword_match": keyword_match,
            "citation_recall": citation_recall,
            "correct_abstention": abstained_correctly,
            "cache_hit": result.get("cache_hit", False),
            "latency_ms": round(latency_ms, 2)
        })

    def average(metric):

        values = [
            record[metric]
            for record in records
            if record[metric] is not None
        ]

        return round(mean(values), 4) if values else None

    return {
        "reranking": use_reranker,
        "document_id": document_id,
        "questions": len(records),
        "recall_at_3": average("recall_at_3"),
        "mrr_at_3": average("reciprocal_rank"),
        "answer_keyword_match_rate": average("keyword_match"),
        "citation_evidence_recall": average("citation_recall"),
        "abstention_accuracy": average("correct_abstention"),
        "average_latency_ms": average("latency_ms"),
        "cache_hits": sum(
            record["cache_hit"]
            for record in records
        ),
        "details": records
    }


async def main():

    passages = DATASET["passages"]

    embeddings = await embed_texts(passages)

    chunks = [
        (index + 1, text)
        for index, text in enumerate(passages)
    ]

    results = []

    async with httpx.AsyncClient(
        base_url="http://localhost:8000",
        timeout=90.0
    ) as client:

        for use_reranker in [False, True]:

            document_id = str(uuid4())

            await store_chunks(
                document_id,
                "evaluation-corpus.txt",
                chunks,
                embeddings
            )

            result = await evaluate(
                client,
                document_id,
                use_reranker
            )

            results.append(result)

    print(json.dumps(results, indent=2))


asyncio.run(main())
