# Accuracy drift after conversion (full test split)

AP is KITTI-style AP|R40 (Car IoU 0.7, Pedestrian/Cyclist IoU 0.5). Box-level columns compare each variant's final boxes with
PyTorch FP32 on the same frames (same-class greedy matching at BEV IoU >= 0.5).

| Variant | Car 3D E/M/H | Car BEV M | Ped 3D M | Cyc 3D M | Matched ref boxes | Extra boxes | Mean abs score diff | Mean centre diff (cm) | Median yaw diff (deg) | Heading flips |
|---|---|---|---|---|---|---|---|---|---|---|
| torch-fp32 | 94.22 / 87.50 / 79.80 | 94.02 | 17.81 | 67.27 | 100.00% of 10919 | 0 | 0.0 | 0.0 | 0.0 | 0 |
| ort-cuda-fp32 | 94.22 / 87.50 / 79.80 | 94.02 | 17.81 | 67.27 | 100.00% of 10919 | 0 | 6.68e-07 | 0.000102 | 8.54e-06 | 0 |
| trt-fp32 | 94.22 / 87.50 / 79.80 | 94.02 | 17.81 | 67.27 | 100.00% of 10919 | 0 | 1.32e-06 | 0.000489 | 2.65e-05 | 0 |
| trt-fp16 | 94.14 / 87.43 / 78.03 | 93.98 | 17.81 | 67.25 | 98.51% of 10919 | 211 | 0.00385 | 0.826 | 0.027 | 40 |
| trt-int8 | 93.39 / 84.97 / 77.19 | 94.13 | 17.54 | 65.36 | 83.78% of 10919 | 1485 | 0.0327 | 6.23 | 0.697 | 508 |
| trt-int8mixed | 93.78 / 85.25 / 77.35 | 94.20 | 18.49 | 64.84 | 83.23% of 10919 | 1568 | 0.0338 | 6.12 | 0.609 | 524 |
| ort-cpu-fp32 | 94.22 / 87.50 / 79.80 | 94.02 | 17.81 | 67.27 | 100.00% of 10919 | 0 | 3.41e-07 | 5.12e-05 | 6.83e-06 | 0 |
