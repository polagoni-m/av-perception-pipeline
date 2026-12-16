Data: 40 KITTI raw 'test' frames spread over the split, camera-FOV cropped; median 18527 points (296 kB) per request.
Keep-alive: False.

| Concurrency | Requests OK | Errors | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Server net p50 (ms) | Server queue p50 (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 67 | 0 | 2.23 | 451.3 | 487.1 | 493.3 | 441.5 | 0.0 |
| 2 | 97 | 0 | 3.23 | 560.7 | 1003.2 | 1039.9 | 541.1 | 0.0 |
| 4 | 134 | 0 | 4.34 | 717.7 | 1732.7 | 1888.4 | 615.9 | 29.6 |
| 8 | 143 | 0 | 4.46 | 1684.8 | 2960.9 | 3486.1 | 713.1 | 917.6 |
| 16 | 159 | 0 | 4.67 | 2470.4 | 7006.6 | 7831.5 | 708.9 | 1762.4 |
