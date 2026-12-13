"""Late fusion of LiDAR 3D boxes with 2D camera detections.

Each LiDAR box is projected into the image (8 corners -> 2D hull). Projected
boxes and camera boxes are associated one-to-one with the Hungarian algorithm
on 2D IoU, restricted to compatible classes. Then:

* matched (agreement): the score becomes ``(1 - w) * s_lidar + w * s_camera``
* unmatched LiDAR box that the camera *should* have seen (fully in front of the
  camera, projected height >= ``min_visible_px``, at most ``max_trunc``
  truncated by the image border): score is multiplied by ``miss_penalty``
* unmatched LiDAR box the camera could not judge (small, far, truncated, or
  outside the image): score unchanged
* unmatched camera box: reported as a camera-only object with the LiDAR points
  in its frustum (count and median range), but no 3D box is invented

COCO has no "cyclist" class: a rider is a ``person`` box on top of a
``bicycle``/``motorcycle`` box, and each part alone covers only part of the
projected 3D cyclist box. ``merge_riders`` adds the union of each rider/bike
pair as an extra ``cyclist`` camera box before association.

Fusion never moves or resizes a 3D box; it only re-scores (and keeps the
LiDAR label). All parameters are chosen on the ``tune`` split.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .calib import KittiCalib
from .geometry import iou_2d, points_in_frustum, project_boxes_to_image, unclipped_box2d
from .postprocess import Detections3D

# camera class name -> LiDAR class name it can confirm
CAMERA_TO_LIDAR = {
    "car": "Car",
    "truck": "Car",
    "bus": "Car",
    "person": "Pedestrian",
    "bicycle": "Cyclist",
    "motorcycle": "Cyclist",
    "cyclist": "Cyclist",  # synthesised by merge_riders
}


@dataclass
class Detections2D:
    boxes: np.ndarray  # [M, 4] x1 y1 x2 y2
    scores: np.ndarray  # [M]
    names: np.ndarray  # [M] camera class names (COCO)

    def __len__(self) -> int:
        return len(self.boxes)

    @classmethod
    def empty(cls) -> Detections2D:
        return cls(np.zeros((0, 4)), np.zeros(0), np.array([], dtype=object))


@dataclass
class FusionConfig:
    iou_min: float = 0.5
    camera_weight: float = 0.3
    miss_penalty: float = 0.5
    min_visible_px: float = 25.0
    max_trunc: float = 0.3
    camera_score_min: float = 0.3
    merge_riders: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> FusionConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class FusionResult:
    detections: Detections3D  # re-scored LiDAR detections
    box2d: np.ndarray  # [N, 4] projected 2D boxes (zeros if not visible)
    matched_cam: np.ndarray  # [N] index of the matched camera box, -1 if none
    status: np.ndarray  # [N] "matched" | "missed" | "unjudged"
    camera_only: list = field(default_factory=list)  # dicts for unmatched camera boxes


def merge_riders(cam: Detections2D, min_x_overlap: float = 0.5) -> Detections2D:
    """Append a ``cyclist`` box for every person standing on a bicycle/motorcycle box.

    A person and a bike form a rider when their horizontal overlap covers at least
    ``min_x_overlap`` of the narrower box and the person's lower half reaches into
    the bike box. The new box is the union of both; its score is the mean.
    """
    bikes = [i for i, n in enumerate(cam.names) if n in ("bicycle", "motorcycle")]
    people = [i for i, n in enumerate(cam.names) if n == "person"]
    extra_b, extra_s = [], []
    for b in bikes:
        bx1, by1, bx2, by2 = cam.boxes[b]
        best, best_ov = -1, 0.0
        for p in people:
            px1, py1, px2, py2 = cam.boxes[p]
            ov = max(0.0, min(bx2, px2) - max(bx1, px1)) / max(min(bx2 - bx1, px2 - px1), 1e-6)
            reaches = py2 > by1 + 0.25 * (by2 - by1) and (py1 + py2) / 2 < by2
            if ov >= min_x_overlap and reaches and ov > best_ov:
                best, best_ov = p, ov
        if best >= 0:
            pb = cam.boxes[best]
            extra_b.append([min(bx1, pb[0]), min(by1, pb[1]), max(bx2, pb[2]), max(by2, pb[3])])
            extra_s.append(0.5 * (cam.scores[b] + cam.scores[best]))
    if not extra_b:
        return cam
    return Detections2D(
        np.vstack([cam.boxes, np.array(extra_b)]),
        np.concatenate([cam.scores, np.array(extra_s)]),
        np.concatenate([cam.names, np.array(["cyclist"] * len(extra_b), dtype=object)]),
    )


def _visibility(boxes: np.ndarray, calib: KittiCalib):
    _, box2d, valid = project_boxes_to_image(boxes, calib)
    raw = unclipped_box2d(boxes, calib)
    with np.errstate(invalid="ignore", divide="ignore"):
        full = (raw[:, 2] - raw[:, 0]) * (raw[:, 3] - raw[:, 1])
        clipped = (box2d[:, 2] - box2d[:, 0]) * (box2d[:, 3] - box2d[:, 1])
        trunc = np.where(valid & (full > 0), 1.0 - clipped / np.maximum(full, 1e-9), 1.0)
    height = np.where(valid, box2d[:, 3] - box2d[:, 1], 0.0)
    return box2d, valid, height, np.clip(trunc, 0.0, 1.0)


def associate(lidar_box2d: np.ndarray, lidar_valid: np.ndarray, lidar_names, cam: Detections2D, iou_min: float):
    """One-to-one association. Returns ``match [N]`` (camera index or -1) and the IoU matrix."""
    n, m = len(lidar_box2d), len(cam)
    match = -np.ones(n, dtype=np.int64)
    if n == 0 or m == 0:
        return match, np.zeros((n, m))
    iou = iou_2d(lidar_box2d, cam.boxes)
    compat = np.array([[CAMERA_TO_LIDAR.get(str(c), None) == ln for c in cam.names] for ln in lidar_names], dtype=bool)
    iou = np.where(compat & lidar_valid[:, None], iou, 0.0)
    cost = 1.0 - iou
    rows, cols = linear_sum_assignment(cost)
    for r, c in zip(rows, cols):
        if iou[r, c] >= iou_min:
            match[r] = c
    return match, iou


def late_fusion(det: Detections3D, cam: Detections2D, calib: KittiCalib, cfg: FusionConfig, points: np.ndarray | None = None) -> FusionResult:
    keep_cam = cam.scores >= cfg.camera_score_min
    cam = Detections2D(cam.boxes[keep_cam], cam.scores[keep_cam], cam.names[keep_cam])
    if cfg.merge_riders:
        cam = merge_riders(cam)
    n = len(det)
    names = [det.class_names[i] for i in det.labels]
    box2d, valid, height, trunc = _visibility(det.boxes, calib) if n else (np.zeros((0, 4)), np.zeros(0, bool), np.zeros(0), np.zeros(0))
    match, _ = associate(box2d, valid, names, cam, cfg.iou_min)
    scores = det.scores.astype(np.float64).copy()
    status = np.empty(n, dtype=object)
    for i in range(n):
        if match[i] >= 0:
            scores[i] = (1.0 - cfg.camera_weight) * scores[i] + cfg.camera_weight * cam.scores[match[i]]
            status[i] = "matched"
        elif valid[i] and height[i] >= cfg.min_visible_px and trunc[i] <= cfg.max_trunc:
            scores[i] = scores[i] * cfg.miss_penalty
            status[i] = "missed"
        else:
            status[i] = "unjudged"
    camera_only = []
    used = set(int(c) for c in match if c >= 0)
    for j in range(len(cam)):
        if j in used or str(cam.names[j]) not in CAMERA_TO_LIDAR or cam.names[j] == "cyclist":
            continue
        entry = {"box2d": cam.boxes[j].tolist(), "score": float(cam.scores[j]), "name": str(cam.names[j])}
        if points is not None:
            m = points_in_frustum(points, cam.boxes[j], calib)
            entry["frustum_points"] = int(m.sum())
            entry["median_range_m"] = float(np.median(np.linalg.norm(points[m, :3], axis=1))) if m.any() else None
        camera_only.append(entry)
    fused = Detections3D(det.boxes, scores, det.labels, det.class_names)
    return FusionResult(fused, box2d, match, status, camera_only)
