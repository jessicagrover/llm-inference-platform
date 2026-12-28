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