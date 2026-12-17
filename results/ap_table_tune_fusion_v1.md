# KITTI-style AP|R40 on the tune split (214 frames, drives 0014, 0017, every 2nd frame)

LiDAR-only = pretrained PointPillars (PyTorch FP32). Fused = LiDAR boxes re-scored by the COCO Faster R-CNN camera detector,
fusion parameters chosen on the tune split: `{"camera_weight": 0.6, "miss_penalty": 0.3, "iou_min": 0.5}`, rider merging off.

| Class | IoU | Metric | Easy (LiDAR / fused) | Moderate (LiDAR / fused) | Hard (LiDAR / fused) | GT (E/M/H) |
|---|---|---|---|---|---|---|
| Car | 0.7 | BEV | 81.62 / 85.09 | 79.09 / 80.22 | 77.24 / 78.10 | 44/329/373 |
| Car | 0.7 | 3D | 71.41 / 75.09 | 61.83 / 62.42 | 62.13 / 63.38 | 44/329/373 |
| Car | 0.5 | BEV | 99.34 / 100.00 | 89.25 / 89.89 | 88.23 / 88.79 | 44/329/373 |
| Car | 0.5 | 3D | 99.34 / 100.00 | 89.24 / 89.89 | 88.24 / 88.80 | 44/329/373 |
| Pedestrian | 0.5 | BEV | 0.00 / 0.00 | 0.00 / 0.00 | 1.58 / 0.38 | 5/18/32 |
| Pedestrian | 0.5 | 3D | 0.00 / 0.00 | 0.00 / 0.00 | 0.71 / 0.19 | 5/18/32 |
| Cyclist | 0.5 | BEV | 30.14 / 24.26 | 28.27 / 23.38 | 29.33 / 24.33 | 17/22/29 |
| Cyclist | 0.5 | 3D | 20.95 / 16.84 | 18.25 / 16.34 | 19.15 / 17.14 | 17/22/29 |

Fusion outcome counts over all LiDAR detections: {"missed": 1287, "matched": 539, "unjudged": 361}

Per-frame CPU stages during this run (PyTorch backend): FOV crop + voxelization p50 19.9 ms, NMS/post p50 0.4 ms; pillars per frame p50 6464.
