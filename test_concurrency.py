import asyncio
import time
import httpx


async def send_request(client, request_id):
    start = time.perf_counter()

    response = await client.post(
        "http://localhost:8000/generate",
        json={
            "prompt": "Explain Redis in one sentence."
        }
    )

    response.raise_for_status()

    elapsed = time.perf_counter() - start

    print(
        f"Request {request_id}: "
        f"{elapsed:.2f} seconds"
    )


async def main():
    start = time.perf_counter()

    async with httpx.AsyncClient(timeout=120) as client:
        await asyncio.gather(
            *[
                send_request(client, i)
                for i in range(1, 6)
            ]
        )

    print(
        f"Total execution time: "
        f"{time.perf_counter() - start:.2f} seconds"
    )


asyncio.run(main())