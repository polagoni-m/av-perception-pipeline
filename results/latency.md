# PointPillars latency on an RTX 4050 Laptop GPU (6 GB) under WSL2

Batch 1, 5194 pillars per frame (median) from 50 test frames; 20 warm-up + 300 timed calls per GPU variant (CPU variant: 5 + 30). *Network* = PFN + scatter + backbone + neck + head + top-K + decode, measured from host arrays to host arrays. *End-to-end* adds FOV crop + voxelization (C++) and rotated NMS on the CPU. GPU memory is the increase in device memory after warm-up, CUDA context excluded.

| Variant | Network p50 (ms) | Network p95 (ms) | Throughput (frames/s) | End-to-end p50 (ms) | End-to-end p95 (ms) | GPU memory (MB) |
|---|---|---|---|---|---|---|
| torch-fp32 | 35.91 | 77.83 | 19.8 | 43.39 | 65.03 | 582 |
| ort-cuda-fp32 | 37.31 | 58.02 | 21.3 | 45.03 | 81.91 | 1054 |
| trt-fp32 | 20.04 | 25.36 | 40.6 | 34.55 | 70.21 | 614 |
| trt-fp16 | 11.01 | 20.62 | 64.3 | 18.9 | 29.25 | 580 |
| trt-int8 | 8.73 | 26.36 | 71.6 | 16.05 | 22.41 | 574 |
| trt-int8mixed | 8.48 | 26.35 | 96.3 | 17.2 | 22.81 | 374 |
| ort-cpu-fp32 | 400.46 | 435.36 | 2.6 | 448.7 | 469.48 | n/a (CPU) |
