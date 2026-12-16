Data: 40 KITTI raw 'test' frames spread over the split, camera-FOV cropped; median 18527 points (296 kB) per request.
Keep-alive: False.

| Concurrency | Requests OK | Errors | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Server net p50 (ms) | Server queue p50 (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 39 | 0 | 1.29 | 784.4 | 902.7 | 954.9 | 768.7 | 0.0 |
| 2 | 49 | 0 | 1.58 | 1239.4 | 1456.8 | 1543.5 | 616.0 | 599.5 |
| 4 | 48 | 0 | 1.48 | 2662.9 | 2925.6 | 2950.5 | 660.6 | 1974.2 |
| 8 | 52 | 0 | 1.48 | 5351.1 | 5661.3 | 5727.2 | 666.4 | 4656.5 |
| 16 | 57 | 0 | 1.37 | 11624.8 | 12660.5 | 12701.7 | 693.2 | 10801.6 |
