"""KITTI-style 3D / BEV / 2D average precision (40 recall positions).

This is a numpy port of the matching logic in the KITTI object devkit
(``eval.cpp``, as packaged in the widely used ``kitti_object_eval_python``):

* difficulty filtering (Easy / Moderate / Hard) by 2D box height, occlusion and
  truncation; ground truth that fails the filter is *ignored*, not counted as
  a miss, and detections matched to it are not false positives
* neighbouring classes (Van for Car, Person_sitting for Pedestrian) are ignored
* detections whose 2D box is shorter than the difficulty's minimum height are ignored
* greedy matching in ground-truth order, highest-scoring overlapping detection wins
* precision sampled at 41 score thresholds; AP|R40 averages recall points 1..40

Differences from the official benchmark are documented in the README: the
ground truth here comes from KITTI raw *tracklets* projected into the image
(the 2D box is the projected 3D box, truncation is computed from the
projection), and there are no DontCare regions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..box_ops import bev_iou, boxes_to_bev, iou3d
from ..geometry import iou_2d

MIN_HEIGHT = (40, 25, 25)
MAX_OCCLUSION = (0, 1, 2)
MAX_TRUNCATION = (0.15, 0.3, 0.5)
DIFFICULTIES = ("easy", "moderate", "hard")
NEIGHBOURS = {"car": "van", "pedestrian": "person_sitting"}


@dataclass
class EvalGT:
    """Ground truth of one frame, already restricted to the camera view."""

    boxes: np.ndarray  # [N, 7]
    names: np.ndarray  # [N] str
    height2d: np.ndarray  # [N] px
    occlusion: np.ndarray  # [N] 0/1/2 (-1 unknown)
    truncation: np.ndarray  # [N] fraction in [0, 1]


@dataclass
class EvalDet:
    boxes: np.ndarray  # [M, 7]
    names: np.ndarray  # [M] str
    scores: np.ndarray  # [M]
    height2d: np.ndarray  # [M] px


def _clean(gt: EvalGT, dt: EvalDet, cls: str, diff: int):
    cls = cls.lower()
    neighbour = NEIGHBOURS.get(cls)
    n_valid = 0
    ignored_gt = np.empty(len(gt.boxes), dtype=np.int64)
    for i in range(len(gt.boxes)):
        name = str(gt.names[i]).lower()
        if name == cls:
            valid = 1
        elif neighbour is not None and name == neighbour:
            valid = 0
        else:
            valid = -1
        ignore = gt.occlusion[i] > MAX_OCCLUSION[diff] or gt.occlusion[i] < 0 or gt.truncation[i] > MAX_TRUNCATION[diff] or gt.height2d[i] <= MIN_HEIGHT[diff]
        if valid == 1 and not ignore:
            ignored_gt[i] = 0
            n_valid += 1
        elif valid == 0 or (ignore and valid == 1):
            ignored_gt[i] = 1
        else:
            ignored_gt[i] = -1
    ignored_dt = np.empty(len(dt.boxes), dtype=np.int64)
    for j in range(len(dt.boxes)):
        valid = 1 if str(dt.names[j]).lower() == cls else -1
        if dt.height2d[j] < MIN_HEIGHT[diff]:
            ignored_dt[j] = 1
        elif valid == 1:
            ignored_dt[j] = 0
        else:
            ignored_dt[j] = -1
    return n_valid, ignored_gt, ignored_dt


def _statistics_reference(overlaps, scores, ignored_gt, ignored_dt, min_overlap, thresh=0.0, compute_fp=False):
    """Line-by-line port of the devkit loop (kept as the reference for tests)."""
    n_gt, n_dt = overlaps.shape
    assigned = np.zeros(n_dt, dtype=bool)
    below = scores < thresh if compute_fp else np.zeros(n_dt, dtype=bool)
    tp = fp = fn = 0
    thresholds = []
    NO_DET = -10000000
    for i in range(n_gt):
        if ignored_gt[i] == -1:
            continue
        det_idx = -1
        valid_det = NO_DET
        max_overlap = 0.0
        assigned_ignored = False
        for j in range(n_dt):
            if ignored_dt[j] == -1 or assigned[j] or below[j]:
                continue
            ov = overlaps[i, j]
            if not compute_fp and ov > min_overlap and scores[j] > valid_det:
                det_idx, valid_det = j, scores[j]
            elif compute_fp and ov > min_overlap and (ov > max_overlap or assigned_ignored) and ignored_dt[j] == 0:
                max_overlap, det_idx, valid_det, assigned_ignored = ov, j, 1, False
            elif compute_fp and ov > min_overlap and valid_det == NO_DET and ignored_dt[j] == 1:
                det_idx, valid_det, assigned_ignored = j, 1, True
        if valid_det == NO_DET and ignored_gt[i] == 0:
            fn += 1
        elif valid_det != NO_DET and (ignored_gt[i] == 1 or ignored_dt[det_idx] == 1):
            assigned[det_idx] = True
        elif valid_det != NO_DET:
            tp += 1
            thresholds.append(scores[det_idx])
            assigned[det_idx] = True
    if compute_fp:
        for j in range(n_dt):
            if not (assigned[j] or ignored_dt[j] == -1 or ignored_dt[j] == 1 or below[j]):
                fp += 1
    return tp, fp, fn, thresholds


def _statistics(overlaps, scores, ignored_gt, ignored_dt, min_overlap, thresh=0.0, compute_fp=False):
    """Vectorised over detections; same decisions as ``_statistics_reference``."""
    n_gt, n_dt = overlaps.shape
    assigned = np.zeros(n_dt, dtype=bool)
    usable = ignored_dt != -1
    if compute_fp:
        usable &= scores >= thresh
    tp = fp = fn = 0
    thresholds = []
    for i in range(n_gt):
        if ignored_gt[i] == -1:
            continue
        cand = usable & ~assigned & (overlaps[i] > min_overlap)
        det_idx = -1
        if cand.any():
            if not compute_fp:
                s = np.where(cand, scores, -np.inf)
                det_idx = int(np.argmax(s))
            else:
                good = cand & (ignored_dt == 0)
                if good.any():
                    det_idx = int(np.argmax(np.where(good, overlaps[i], -np.inf)))
                else:
                    det_idx = int(np.argmax(cand))
        if det_idx < 0:
            if ignored_gt[i] == 0:
                fn += 1
        elif ignored_gt[i] == 1 or ignored_dt[det_idx] == 1:
            assigned[det_idx] = True
        else:
            tp += 1
            thresholds.append(scores[det_idx])
            assigned[det_idx] = True
    if compute_fp:
        fp = int(np.sum(usable & ~assigned & (ignored_dt == 0)))
    return tp, fp, fn, thresholds


def _thresholds(scores: np.ndarray, num_gt: int, num_points: int = 41) -> list[float]:
    scores = np.sort(np.asarray(scores))[::-1]
    out = []
    current = 0.0
    for i, s in enumerate(scores):
        l_recall = (i + 1) / num_gt
        r_recall = (i + 2) / num_gt if i < len(scores) - 1 else l_recall
        if (r_recall - current) < (current - l_recall) and i < len(scores) - 1:
            continue
        out.append(float(s))
        current += 1.0 / (num_points - 1.0)
    return out


def overlaps_for(metric: str, gt_boxes: np.ndarray, dt_boxes: np.ndarray) -> np.ndarray:
    if len(gt_boxes) == 0 or len(dt_boxes) == 0:
        return np.zeros((len(gt_boxes), len(dt_boxes)))
    if metric == "bev":
        return bev_iou(boxes_to_bev(gt_boxes), boxes_to_bev(dt_boxes))
    if metric == "3d":
        return iou3d(gt_boxes, dt_boxes)
    if metric == "2d":  # axis-aligned image boxes [N, 4] (x1, y1, x2, y2)
        return iou_2d(gt_boxes, dt_boxes)
    raise ValueError(metric)


def average_precision(gts: list[EvalGT], dts: list[EvalDet], cls: str, metric: str, min_overlap: float, diff: int, overlaps=None) -> dict:
    """AP|R40 (in percent) for one class / metric / difficulty over a list of frames."""
    if overlaps is None:
        overlaps = [overlaps_for(metric, g.boxes, d.boxes) for g, d in zip(gts, dts)]
    cleaned = [_clean(g, d, cls, diff) for g, d in zip(gts, dts)]
    num_gt = sum(c[0] for c in cleaned)
    all_thr = []
    for ov, d, (_, igt, idt) in zip(overlaps, dts, cleaned):
        _, _, _, thr = _statistics(ov, d.scores, igt, idt, min_overlap, compute_fp=False)
        all_thr += thr
    if num_gt == 0:
        return {"ap": float("nan"), "num_gt": 0, "precision": [], "recall": []}
    thresholds = _thresholds(np.array(all_thr), num_gt)
    tps = np.zeros(len(thresholds))
    fps = np.zeros(len(thresholds))
    fns = np.zeros(len(thresholds))
    for k, t in enumerate(thresholds):
        for ov, d, (_, igt, idt) in zip(overlaps, dts, cleaned):
            tp, fp, fn, _ = _statistics(ov, d.scores, igt, idt, min_overlap, thresh=t, compute_fp=True)
            tps[k] += tp
            fps[k] += fp
            fns[k] += fn
    prec = np.zeros(41)
    rec = np.zeros(41)
    n = len(thresholds)
    if n:
        prec[:n] = tps / np.maximum(tps + fps, 1e-12)
        rec[:n] = tps / np.maximum(tps + fns, 1e-12)
        for i in range(n):
            prec[i] = prec[i:n].max()
    ap = prec[1:].sum() / 40.0 * 100.0
    return {"ap": float(ap), "num_gt": int(num_gt), "precision": prec.tolist(), "recall": rec.tolist()}


DEFAULT_SPECS = (("Car", 0.7), ("Pedestrian", 0.5), ("Cyclist", 0.5))


def evaluate(gts: list[EvalGT], dts: list[EvalDet], specs=DEFAULT_SPECS, metrics=("bev", "3d")) -> list[dict]:
    """Rows of {class, metric, iou, difficulty, ap, num_gt}; ``specs`` is a list of (class, min IoU)."""
    rows = []
    for metric in metrics:
        ovs = [overlaps_for(metric, g.boxes, d.boxes) for g, d in zip(gts, dts)]
        for cls, thr in specs:
            for di, dname in enumerate(DIFFICULTIES):
                r = average_precision(gts, dts, cls, metric, thr, di, overlaps=ovs)
                rows.append({"class": cls, "metric": metric, "iou": thr, "difficulty": dname, "ap": r["ap"], "num_gt": r["num_gt"]})
    return rows
