# INT8 recipe check on the tune split (not the test split)

| Variant | Car 3D moderate | Car BEV moderate | Pedestrian 3D moderate | Cyclist 3D moderate |
|---|---|---|---|---|
| torch-fp32 | 61.83 | 79.09 | 0.00 | 18.25 |
| trt-int8 | 57.47 | 76.13 | 0.00 | 1.01 |
| trt-int8mixed | 56.32 | 76.21 | 0.00 | 1.04 |
