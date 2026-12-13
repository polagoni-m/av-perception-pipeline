# KITTI-style AP|R40 on the held-out test split (1069 frames, drives 0009, 0023, 0032, 0039, 0093, every 2nd frame)

LiDAR-only = pretrained PointPillars (PyTorch FP32). Fused = LiDAR boxes re-scored by the COCO Faster R-CNN camera detector,
fusion parameters chosen on the tune split: `{"camera_weight": 0.6, "miss_penalty": 0.3, "iou_min": 0.5}`.

| Class | IoU | Metric | Easy (LiDAR / fused) | Moderate (LiDAR / fused) | Hard (LiDAR / fused) | GT (E/M/H) |
|---|---|---|---|---|---|---|
| Car | 0.7 | BEV | 97.24 / 97.96 | 94.02 / 94.37 | 86.79 / 85.69 | 1008/2182/4747 |
| Car | 0.7 | 3D | 94.22 / 94.83 | 87.50 / 87.81 | 79.80 / 78.66 | 1008/2182/4747 |
| Car | 0.5 | BEV | 97.81 / 98.51 | 97.21 / 97.69 | 91.98 / 91.10 | 1008/2182/4747 |
| Car | 0.5 | 3D | 97.78 / 98.49 | 97.11 / 97.57 | 89.97 / 89.09 | 1008/2182/4747 |
| Pedestrian | 0.5 | BEV | 20.32 / 36.59 | 18.64 / 32.62 | 8.41 / 12.41 | 21/59/166 |
| Pedestrian | 0.5 | 3D | 20.16 / 36.08 | 17.81 / 30.30 | 7.61 / 11.25 | 21/59/166 |
| Cyclist | 0.5 | BEV | 87.52 / 52.59 | 73.60 / 47.46 | 69.26 / 45.81 | 40/60/68 |
| Cyclist | 0.5 | 3D | 78.90 / 46.99 | 67.27 / 42.48 | 64.33 / 41.86 | 40/60/68 |

Fusion outcome counts over all LiDAR detections: {"missed": 4462, "matched": 5644, "unjudged": 813}

Per-frame CPU stages during this run (PyTorch backend): FOV crop + voxelization p50 6.2 ms, NMS/post p50 0.4 ms; pillars per frame p50 5088.
