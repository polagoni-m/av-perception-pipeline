Note (added in review): mean 1-minute host load average during this sweep was 28.3 on 12 CPUs (host_load.log); the 4-replica sweep ran at 11.5, so compare the two with care.

Data: 40 KITTI raw 'test' frames spread over the split, camera-FOV cropped; median 18527 points (296 kB) per request.
Keep-alive: False.

| Concurrency | Requests OK | Errors | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Server net p50 (ms) | Server queue p50 (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 49 | 0 | 1.63 | 618.0 | 680.3 | 749.7 | 597.5 | 0.0 |
| 2 | 51 | 0 | 1.65 | 1207.8 | 1302.6 | 1362.9 | 596.0 | 582.1 |
| 4 | 62 | 0 | 1.95 | 2053.8 | 2198.9 | 2257.1 | 507.7 | 1533.7 |
| 8 | 68 | 0 | 2.01 | 3933.2 | 4153.3 | 4194.8 | 492.8 | 3426.1 |
| 16 | 73 | 0 | 1.96 | 8096.9 | 8977.5 | 9001.7 | 496.5 | 7617.1 |
