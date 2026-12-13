"""Evaluate cached detections (LiDAR-only or fused) over a dataset split."""

from __future__ import annotations

import numpy as np

from ..fusion import FusionConfig, late_fusion
from .adapters import det_to_eval, gt_to_eval
from .kitti_ap import evaluate

SPECS = (("Car", 0.7), ("Car", 0.5), ("Pedestrian", 0.5), ("Cyclist", 0.5))


def frames_gt(ds):
    frames = list(ds)
    return frames, [gt_to_eval(fr.gt, fr.calib) for fr in frames]


def lidar_eval_dets(frames, lidar: dict):
    return [det_to_eval(lidar[fr.frame_id], fr.calib) for fr in frames]


def fused_eval_dets(frames, lidar: dict, cam: dict, fcfg: FusionConfig, stats: dict | None = None):
    out = []
    for fr in frames:
        res = late_fusion(lidar[fr.frame_id], cam[fr.frame_id], fr.calib, fcfg)
        if stats is not None:
            for s in res.status:
                stats[s] = stats.get(s, 0) + 1
        out.append(det_to_eval(res.detections, fr.calib))
    return out


def run_eval(gts, dts, specs=SPECS, metrics=("bev", "3d")):
    return evaluate(gts, dts, specs=specs, metrics=metrics)


def pick(rows, cls="Car", metric="3d", iou=0.7, difficulty="moderate") -> float:
    for r in rows:
        if r["class"] == cls and r["metric"] == metric and abs(r["iou"] - iou) < 1e-9 and r["difficulty"] == difficulty:
            return r["ap"]
    return float("nan")


def fmt(x: float) -> str:
    return "n/a" if x is None or np.isnan(x) else f"{x:.2f}"
