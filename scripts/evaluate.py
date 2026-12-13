#!/usr/bin/env python3
"""KITTI-style AP on the held-out *test* split: LiDAR-only vs late fusion.

Writes results/ap_table.csv, results/ap_table.md and appends to
results/experiments.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.config import config_hash, load_config, log_experiment  # noqa: E402
from avp.eval.pipeline_eval import SPECS, fmt, frames_gt, fused_eval_dets, lidar_eval_dets, pick, run_eval  # noqa: E402
from avp.fusion import FusionConfig  # noqa: E402
from avp.runner import data_cfg, dataset, run_camera, run_lidar, summarize_ms  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "pipeline.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    res_dir = REPO / cfg["results_dir"]

    params = yaml.safe_load((REPO / cfg["fusion"]["params_file"]).read_text())["params"]
    fcfg = FusionConfig.from_dict(params)

    frames, gts = frames_gt(dataset(cfg, a.split))
    lid = run_lidar(cfg, a.split, "torch")
    cam = run_camera(cfg, a.split)
    stats: dict = {}
    rows_l = run_eval(gts, lidar_eval_dets(frames, lid["dets"]))
    rows_f = run_eval(gts, fused_eval_dets(frames, lid["dets"], cam["dets"], fcfg, stats))

    table = []
    for rl, rf in zip(rows_l, rows_f):
        assert (rl["class"], rl["metric"], rl["iou"], rl["difficulty"]) == (rf["class"], rf["metric"], rf["iou"], rf["difficulty"])
        table.append(
            {
                **{k: rl[k] for k in ("class", "metric", "iou", "difficulty", "num_gt")},
                "lidar_ap": round(rl["ap"], 2),
                "fused_ap": round(rf["ap"], 2),
                "delta": round(rf["ap"] - rl["ap"], 2),
            }
        )
    with open(res_dir / "ap_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)

    d = data_cfg(cfg)
    lines = [
        f"# KITTI-style AP|R40 on the held-out test split ({len(frames)} frames, drives {', '.join(d['splits'][a.split])}, every {d['frame_step']}nd frame)",
        "",
        "LiDAR-only = pretrained PointPillars (PyTorch FP32). Fused = LiDAR boxes re-scored by the COCO Faster R-CNN camera detector,",
        f"fusion parameters chosen on the tune split: `{json.dumps(params)}`.",
        "",
        "| Class | IoU | Metric | Easy (LiDAR / fused) | Moderate (LiDAR / fused) | Hard (LiDAR / fused) | GT (E/M/H) |",
        "|---|---|---|---|---|---|---|",
    ]
    for cls, thr in SPECS:
        for metric in ("bev", "3d"):
            cells, ngt = [], []
            for diff in ("easy", "moderate", "hard"):
                cells.append(f"{fmt(pick(rows_l, cls, metric, thr, diff))} / {fmt(pick(rows_f, cls, metric, thr, diff))}")
                ngt.append(
                    str(next(r["num_gt"] for r in rows_l if r["class"] == cls and r["metric"] == metric and r["iou"] == thr and r["difficulty"] == diff))
                )
            lines.append(f"| {cls} | {thr} | {metric.upper()} | {' | '.join(cells)} | {'/'.join(ngt)} |")
    lines += ["", f"Fusion outcome counts over all LiDAR detections: {json.dumps(stats)}"]
    t = lid["timing"]
    lines += [
        "",
        f"Per-frame CPU stages during this run (PyTorch backend): FOV crop + voxelization p50 {summarize_ms([x['pre_ms'] for x in t])['p50']:.1f} ms, "
        f"NMS/post p50 {summarize_ms([x['post_ms'] for x in t])['p50']:.1f} ms; pillars per frame p50 {int(np.median([x['pillars'] for x in t]))}.",
    ]
    (res_dir / "ap_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    log_experiment(
        {
            "run": "evaluate",
            "split": a.split,
            "frames": len(frames),
            "backend": "torch-fp32",
            "config_hash": config_hash(cfg),
            "fusion_params": json.dumps(params),
            "car_3d_mod_lidar": round(pick(rows_l, "Car", "3d", 0.7, "moderate"), 2),
            "car_3d_mod_fused": round(pick(rows_f, "Car", "3d", 0.7, "moderate"), 2),
            "car_bev_mod_lidar": round(pick(rows_l, "Car", "bev", 0.7, "moderate"), 2),
            "car_bev_mod_fused": round(pick(rows_f, "Car", "bev", 0.7, "moderate"), 2),
        },
        res_dir / "experiments.csv",
    )


if __name__ == "__main__":
    main()
