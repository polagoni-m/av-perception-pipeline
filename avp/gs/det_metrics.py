"""2D detection AP with ignore regions, and the sim-to-real gap built on it.

The same detector is run on real images and on 3DGS renders of the same poses.
Both detection sets are scored against the same ground truth, so

    gap = AP(real) - AP(rendered)

is the AP the detector loses because the input is simulated. A positive gap
means rendered images are harder for the detector than real ones.

Matching (per image, detections in descending score order, greedy):

* a detection whose best still-unmatched *valid* GT has IoU >= ``iou_thr`` is a TP;
* otherwise, if it overlaps an *ignored* GT (IoU >= ``iou_thr``) or is smaller
  than ``min_height`` pixels, it is dropped (neither TP nor FP), like KITTI's
  DontCare regions;
* otherwise it is a FP.

AP is the 101-point interpolated area under the precision-recall curve (COCO
style). Ground truth is "ignored" when it is too small, too truncated or too
occluded to be fairly required, or (in the static-only variant) when it moves.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ImageDets:
    boxes: np.ndarray  # [M, 4] x1 y1 x2 y2
    scores: np.ndarray  # [M]


@dataclass
class ImageGT:
    boxes: np.ndarray  # [N, 4]
    ignore: np.ndarray = field(default=None)  # [N] bool

    def __post_init__(self):
        self.boxes = np.asarray(self.boxes, dtype=np.float64).reshape(-1, 4)
        if self.ignore is None:
            self.ignore = np.zeros(len(self.boxes), dtype=bool)
        self.ignore = np.asarray(self.ignore, dtype=bool)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def match_image(det: ImageDets, gt: ImageGT, iou_thr: float = 0.5, min_height: float = 0.0):
    """Returns ``(scores, is_tp)`` for the detections that count (TP or FP)."""
    boxes = np.asarray(det.boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(det.scores, dtype=np.float64).reshape(-1)
    order = np.argsort(-scores, kind="stable")
    boxes, scores = boxes[order], scores[order]
    iou = iou_matrix(boxes, gt.boxes)
    valid_gt = ~gt.ignore
    used = np.zeros(len(gt.boxes), dtype=bool)
    out_s, out_tp = [], []
    for i in range(len(boxes)):
        cand = np.where(valid_gt & ~used)[0]
        if len(cand):
            j = cand[np.argmax(iou[i, cand])]
            if iou[i, j] >= iou_thr:
                used[j] = True
                out_s.append(scores[i])
                out_tp.append(True)
                continue
        if gt.ignore.any() and (iou[i, gt.ignore] >= iou_thr).any():
            continue
        if (boxes[i, 3] - boxes[i, 1]) < min_height:
            continue
        out_s.append(scores[i])
        out_tp.append(False)
    return np.array(out_s), np.array(out_tp, dtype=bool)


def average_precision(dets: list[ImageDets], gts: list[ImageGT], iou_thr: float = 0.5, min_height: float = 0.0, n_points: int = 101) -> dict:
    if len(dets) != len(gts):
        raise ValueError("one detection set per GT image is required")
    all_s, all_tp = [], []
    n_gt = 0
    for d, g in zip(dets, gts):
        s, tp = match_image(d, g, iou_thr, min_height)
        all_s.append(s)
        all_tp.append(tp)
        n_gt += int((~g.ignore).sum())
    s = np.concatenate(all_s) if all_s else np.zeros(0)
    tp = np.concatenate(all_tp) if all_tp else np.zeros(0, dtype=bool)
    order = np.argsort(-s, kind="stable")
    tp = tp[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    if n_gt == 0:
        return {"ap": float("nan"), "n_gt": 0, "n_det": int(len(tp)), "tp": int(ctp[-1]) if len(tp) else 0, "max_recall": float("nan")}
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1)
    # monotone precision envelope, then sample at evenly spaced recall levels
    env = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    levels = np.linspace(0.0, 1.0, n_points)
    ap = 0.0
    for r in levels:
        idx = np.searchsorted(recall, r, side="left")
        ap += env[idx] if idx < len(env) else 0.0
    return {
        "ap": float(ap / n_points),
        "n_gt": int(n_gt),
        "n_det": int(len(tp)),
        "tp": int(ctp[-1]) if len(tp) else 0,
        "max_recall": float(recall[-1]) if len(recall) else 0.0,
    }


def gap(ap_real: float, ap_sim: float) -> dict:
    """Absolute and relative sim-to-real AP gap (positive = rendered is worse)."""
    d = ap_real - ap_sim
    rel = d / ap_real if ap_real > 0 else float("nan")
    return {"gap": float(d), "rel_gap": float(rel), "ratio": float(ap_sim / ap_real) if ap_real > 0 else float("nan")}


def gt_from_boxes(
    boxes2d: np.ndarray,
    valid: np.ndarray,
    trunc: np.ndarray,
    occlusion: np.ndarray,
    moving: np.ndarray | None = None,
    min_height: float = 25.0,
    max_trunc: float = 0.5,
    max_occlusion: int = 1,
    static_only: bool = False,
) -> ImageGT:
    """Build one image's GT from projected tracklet boxes.

    Boxes that do not project (``valid`` False) are dropped. Projected boxes
    that are smaller than ``min_height`` px, more than ``max_trunc`` outside the
    image or more occluded than ``max_occlusion`` (tracklet state; -1 unknown is
    kept) become ignore regions. With ``static_only`` moving objects are
    ignored too.
    """
    boxes2d = np.asarray(boxes2d, dtype=np.float64).reshape(-1, 4)
    valid = np.asarray(valid, dtype=bool)
    h = boxes2d[:, 3] - boxes2d[:, 1]
    ign = (h < min_height) | (np.asarray(trunc) > max_trunc) | (np.asarray(occlusion) > max_occlusion)
    if static_only and moving is not None:
        ign |= np.asarray(moving, dtype=bool)
    return ImageGT(boxes=boxes2d[valid], ignore=ign[valid])
