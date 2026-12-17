> Earlier run, at commit 51ce025 (2026-12-12 23:00), kept for comparison. The current tables in results/ come from the re-run at commit d65e64d.

# PointPillars latency on an RTX 4050 Laptop GPU (6 GB) under WSL2

Batch 1, 5194 pillars per frame (median) from 50 test frames; 20 warm-up + 300 timed calls per GPU variant (CPU variant: 5 + 30). *Network* = PFN + scatter + backbone + neck + head + top-K + decode, measured from host arrays to host arrays. *End-to-end* adds FOV crop + voxelization (C++) and rotated NMS on the CPU. GPU memory is the increase in device memory after warm-up, CUDA context excluded.

| Variant | Network p50 (ms) | Network p95 (ms) | Throughput (frames/s) | End-to-end p50 (ms) | End-to-end p95 (ms) | GPU memory (MB) |
|---|---|---|---|---|---|---|
| torch-fp32 | 28.07 | 31.57 | 35.3 | 38.15 | 45.27 | 582 |
| ort-cuda-fp32 | 27.1 | 30.1 | 36.5 | 35.82 | 49.02 | 1046 |
| trt-fp32 | 14.62 | 16.88 | 67.7 | 21.61 | 34.01 | 600 |
| trt-fp16 | 8.57 | 10.54 | 115.6 | 16.9 | 25.29 | 580 |
| trt-int8 | 7.13 | 8.82 | 139.2 | 17.19 | 26.49 | 574 |
| trt-int8mixed | 6.52 | 8.04 | 153.2 | 15.2 | 21.68 | 376 |
| ort-cpu-fp32 | 343.53 | 389.76 | 2.8 | 345.38 | 393.28 | n/a (CPU) |
