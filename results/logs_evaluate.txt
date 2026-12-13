# KITTI-style AP|R40 on the held-out test split (1069 frames, drives 0009, 0023, 0032, 0039, 0093, every 2nd frame)

LiDAR-only = pretrained PointPillars (PyTorch FP32). Fused = LiDAR boxes re-scored by the COCO Faster R-CNN camera detector,
fusion parameters chosen on the tune split: `{"camera_weight": 0.8, "miss_penalty": 0.5, "iou_min": 0.5}`, rider merging on.

| Class | IoU | Metric | Easy (LiDAR / fused) | Moderate (LiDAR / fused) | Hard (LiDAR / fused) | GT (E/M/H) |
|---|---|---|---|---|---|---|
| Car | 0.7 | BEV | 97.24 / 97.84 | 94.02 / 94.28 | 86.79 / 85.60 | 1008/2182/4747 |
| Car | 0.7 | 3D | 94.22 / 94.55 | 87.50 / 87.63 | 79.80 / 78.52 | 1008/2182/4747 |
| Car | 0.5 | BEV | 97.81 / 98.50 | 97.21 / 97.64 | 91.98 / 91.10 | 1008/2182/4747 |
| Car | 0.5 | 3D | 97.78 / 98.48 | 97.11 / 97.56 | 89.97 / 89.07 | 1008/2182/4747 |
| Pedestrian | 0.5 | BEV | 20.32 / 36.46 | 18.64 / 33.15 | 8.41 / 12.93 | 21/59/166 |
| Pedestrian | 0.5 | 3D | 20.16 / 35.94 | 17.81 / 30.85 | 7.61 / 11.69 | 21/59/166 |
| Cyclist | 0.5 | BEV | 87.52 / 83.71 | 73.60 / 72.22 | 69.26 / 68.16 | 40/60/68 |
| Cyclist | 0.5 | 3D | 78.90 / 77.64 | 67.27 / 67.88 | 64.33 / 64.22 | 40/60/68 |

Fusion outcome counts over all LiDAR detections: {"missed": 4425, "matched": 5683, "unjudged": 811}

Per-frame CPU stages during this run (PyTorch backend): FOV crop + voxelization p50 11.2 ms, NMS/post p50 0.3 ms; pillars per frame p50 5088.
