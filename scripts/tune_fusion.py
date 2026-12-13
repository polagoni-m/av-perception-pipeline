#!/usr/bin/env python3
"""Grid-search the late-fusion parameters on the *tune* split.

Objective: KITTI-style 3D mAP at moderate difficulty, i.e. the mean of the
moderate 3D AP|R40 of Car (IoU 0.7), Pedestrian and Cyclist (IoU 0.5); the
fusion parameters are shared by all classes, so all classes are in the objective.
Writes results/fusion_params.yaml and results/fusion_tuning.csv. The test
split is not touched.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.config import load_config  # noqa: E402
from avp.eval.pipeline_eval import frames_gt, fused_eval_dets, lidar_eval_dets, pick, run_eval  # noqa: E402
from avp.fusion import FusionConfig  # noqa: E402
from avp.runner import dataset, run_camera, run_lidar  # noqa: E402

SPEC = (("Car", 0.7), ("Pedestrian", 0.5), ("Cyclist", 0.5))


def objective(rows) -> float:
    return float(np.nanmean([pick(rows, c, "3d", t, "moderate") for c, t in SPEC]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "pipeline.yaml"))
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    res_dir = REPO / cfg["results_dir"]
    res_dir.mkdir(exist_ok=True)

    frames, gts = frames_gt(dataset(cfg, "tune"))
    lidar = run_lidar(cfg, "tune", "torch")["dets"]
    cam = run_camera(cfg, "tune")["dets"]
    spec = SPEC
    base = objective(run_eval(gts, lidar_eval_dets(frames, lidar), spec, metrics=("3d",)))
    print(f"tune split: {len(frames)} frames, LiDAR-only objective {base:.2f}")

    grid = cfg["fusion"]["grid"]
    keys = list(grid.keys())
    rows = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        fc = FusionConfig(**dict(zip(keys, vals)))
        r = run_eval(gts, fused_eval_dets(frames, lidar, cam, fc), spec, metrics=("3d",))
        obj = objective(r)
        rows.append(
            {**dict(zip(keys, vals)), "map3d_moderate": round(obj, 3), **{f"{c.lower()}_3d_mod": round(pick(r, c, "3d", t, "moderate"), 2) for c, t in SPEC}}
        )
        print("  ", dict(zip(keys, vals)), f"{obj:.2f}")
    best = max(rows, key=lambda r: r["map3d_moderate"])
    with open(res_dir / "fusion_tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    params = {k: best[k] for k in keys}
    out = {
        "chosen_on": "tune split (drives " + ", ".join(load_config(REPO / cfg["data"])["splits"]["tune"]) + ")",
        "objective": "mean moderate 3D AP|R40 of Car@0.7, Pedestrian@0.5, Cyclist@0.5",
        "lidar_only_objective": round(base, 3),
        "best_objective": best["map3d_moderate"],
        "params": params,
    }
    (res_dir / "fusion_params.yaml").write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"best on tune: {params} -> {best['map3d_moderate']:.2f} (LiDAR-only {base:.2f})")


if __name__ == "__main__":
    main()
