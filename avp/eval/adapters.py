"""Convert dataset ground truth and detections into the evaluator's inputs."""

from __future__ import annotations

import numpy as np

from ..calib import KittiCalib
from ..geometry import project_boxes_to_image, unclipped_box2d
from ..kitti_raw import FrameGT
from ..postprocess import Detections3D
from .kitti_ap import EvalDet, EvalGT

# KITTI raw tracklet types -> evaluation names (the KITTI object label set)
GT_NAME = {"Person (sitting)": "Person_sitting"}


def _proj(boxes: np.ndarray, calib: KittiCalib):
    _, box2d, valid = project_boxes_to_image(boxes, calib)
    raw = unclipped_box2d(boxes, calib)
    full = (raw[:, 2] - raw[:, 0]) * (raw[:, 3] - raw[:, 1])
    clipped = (box2d[:, 2] - box2d[:, 0]) * (box2d[:, 3] - box2d[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        trunc = np.where(valid & (full > 0), 1.0 - clipped / np.maximum(full, 1e-9), 1.0)
    return box2d, valid, np.clip(trunc, 0, 1)


def gt_to_eval(gt: FrameGT, calib: KittiCalib) -> EvalGT:
    """Keep tracklet boxes that are (at least partly) in the camera image.

    Tracklet truncation state 2 (outside image) and 99 (behind camera) are dropped,
    like the KITTI object benchmark which only labels objects in the camera view.
    """
    if len(gt.boxes) == 0:
        return EvalGT(np.zeros((0, 7)), np.array([], dtype=object), np.zeros(0), np.zeros(0, np.int64), np.zeros(0))
    box2d, valid, trunc = _proj(gt.boxes, calib)
    keep = valid & np.isin(gt.trunc_state, [0, 1])
    names = np.array([GT_NAME.get(str(n), str(n)) for n in gt.names], dtype=object)
    return EvalGT(
        boxes=gt.boxes[keep],
        names=names[keep],
        height2d=(box2d[:, 3] - box2d[:, 1])[keep],
        occlusion=gt.occlusion[keep],
        truncation=trunc[keep],
    )


def det_to_eval(det: Detections3D, calib: KittiCalib) -> EvalDet:
    """Keep detections whose projection lands in the image (as mmdet3d does for KITTI)."""
    if len(det) == 0:
        return EvalDet(np.zeros((0, 7)), np.array([], dtype=object), np.zeros(0), np.zeros(0))
    box2d, valid, _ = _proj(det.boxes, calib)
    names = np.array([det.class_names[i] for i in det.labels], dtype=object)
    return EvalDet(boxes=det.boxes[valid], names=names[valid], scores=det.scores[valid], height2d=(box2d[:, 3] - box2d[:, 1])[valid])
