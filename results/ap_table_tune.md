# KITTI-style AP|R40 on the tune split (214 frames, drives 0014, 0017, every 2nd frame)

LiDAR-only = pretrained PointPillars (PyTorch FP32). Fused = LiDAR boxes re-scored by the COCO Faster R-CNN camera detector,
fusion parameters chosen on the tune split: `{"camera_weight": 0.8, "miss_penalty": 0.5, "iou_min": 0.5}`, rider merging on.

| Class | IoU | Metric | Easy (LiDAR / fused) | Moderate (LiDAR / fused) | Hard (LiDAR / fused) | GT (E/M/H) |
|---|---|---|---|---|---|---|
| Car | 0.7 | BEV | 81.62 / 86.25 | 79.09 / 80.37 | 77.24 / 78.43 | 44/329/373 |
| Car | 0.7 | 3D | 71.41 / 76.93 | 61.83 / 62.55 | 62.13 / 63.72 | 44/329/373 |
| Car | 0.5 | BEV | 99.34 / 100.00 | 89.25 / 89.83 | 88.23 / 88.79 | 44/329/373 |
| Car | 0.5 | 3D | 99.34 / 100.00 | 89.24 / 89.83 | 88.24 / 88.79 | 44/329/373 |
| Pedestrian | 0.5 | BEV | 0.00 / 0.00 | 0.00 / 0.00 | 1.58 / 0.44 | 5/18/32 |
| Pedestrian | 0.5 | 3D | 0.00 / 0.00 | 0.00 / 0.00 | 0.71 / 0.22 | 5/18/32 |
| Cyclist | 0.5 | BEV | 30.14 / 34.34 | 28.27 / 40.28 | 29.33 / 42.33 | 17/22/29 |
| Cyclist | 0.5 | 3D | 20.95 / 25.47 | 18.25 / 28.61 | 19.15 / 30.42 | 17/22/29 |

Fusion outcome counts over all LiDAR detections: {"missed": 1272, "matched": 556, "unjudged": 359}

Per-frame CPU stages during this run (PyTorch backend): FOV crop + voxelization p50 19.9 ms, NMS/post p50 0.4 ms; pillars per frame p50 6464.
