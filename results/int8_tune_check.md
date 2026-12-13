# INT8 recipe check on the tune split (not the test split)

| Variant | Car 3D moderate | Car BEV moderate | Pedestrian 3D moderate | Cyclist 3D moderate |
|---|---|---|---|---|
| torch-fp32 | 61.83 | 79.09 | 0.00 | 18.25 |
| trt-int8 | 59.72 | 76.60 | 0.00 | 18.85 |
| trt-int8mixed | 61.98 | 79.58 | 0.00 | 19.89 |
