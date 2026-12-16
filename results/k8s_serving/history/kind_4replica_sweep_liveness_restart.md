Data: 40 KITTI raw 'test' frames spread over the split, camera-FOV cropped; median 18527 points (296 kB) per request.
Keep-alive: False.

| Concurrency | Requests OK | Errors | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Server net p50 (ms) | Server queue p50 (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 67 | 0 | 2.2 | 452.5 | 486.1 | 497.1 | 445.8 | 0.0 |
| 2 | 83 | 0 | 2.71 | 651.2 | 1170.2 | 1490.7 | 611.1 | 0.0 |
| 4 | 89 | 0 | 2.89 | 1067.2 | 3442.8 | 5176.5 | 628.8 | 0.0 |
| 8 | 131 | 0 | 3.87 | 1552.6 | 4548.4 | 5250.3 | 601.3 | 568.7 |
| 16 | 119 | 35 | 3.18 | 3088.2 | 8779.8 | 9878.2 | 579.8 | 1779.6 |
