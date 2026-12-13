"""CPU post-processing for the PointPillars head (numpy only).

Per class: score threshold -> rotated BEV NMS -> keep ``max_num`` overall ->
resolve the heading with the direction classifier. Mirrors mmdet3d's
``box3d_multiclass_nms`` + ``Anchor3DHead`` test path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .box_ops import boxes_to_bev, nms_bev
from .geometry import limit_period


@dataclass
class Detections3D:
    boxes: np.ndarray  # [N, 7] LiDAR frame
    scores: np.ndarray  # [N]
    labels: np.ndarray  # [N] index into class_names
    class_names: list

    def __len__(self) -> int:
        return len(self.boxes)

    def select(self, mask) -> "Detections3D":
        return Detections3D(self.boxes[mask], self.scores[mask], self.labels[mask], self.class_names)

    @classmethod
    def empty(cls, class_names) -> "Detections3D":
        return cls(np.zeros((0, 7)), np.zeros(0), np.zeros(0, dtype=np.int64), list(class_names))


def postprocess(boxes: np.ndarray, scores: np.ndarray, dir_labels: np.ndarray, cfg) -> Detections3D:
    boxes = np.asarray(boxes, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    dir_labels = np.asarray(dir_labels).reshape(-1)
    out_b, out_s, out_l, out_d = [], [], [], []
    for c in range(scores.shape[1]):
        m = scores[:, c] > cfg.score_thr
        if not m.any():
            continue
        b, s, d = boxes[m], scores[m, c], dir_labels[m]
        keep = nms_bev(boxes_to_bev(b), s, cfg.nms_thr)
        out_b.append(b[keep])
        out_s.append(s[keep])
        out_l.append(np.full(len(keep), c, dtype=np.int64))
        out_d.append(d[keep])
    if not out_b:
        return Detections3D.empty(cfg.class_names)
    b = np.concatenate(out_b)
    s = np.concatenate(out_s)
    lab = np.concatenate(out_l)
    d = np.concatenate(out_d)
    if len(b) > cfg.max_num:
        o = np.argsort(-s, kind="stable")[: cfg.max_num]
        b, s, lab, d = b[o], s[o], lab[o], d[o]
    b = b.copy()
    dir_rot = limit_period(b[:, 6] - cfg.dir_offset, cfg.dir_limit_offset, np.pi)
    b[:, 6] = dir_rot + cfg.dir_offset + np.pi * d.astype(np.float64)
    return Detections3D(b, s, lab, list(cfg.class_names))
