#!/usr/bin/env python3
"""Qualitative figures and the demo GIF (test split, cached detections)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.config import load_config  # noqa: E402
from avp.eval.adapters import gt_to_eval  # noqa: E402
from avp.fusion import FusionConfig, late_fusion  # noqa: E402
from avp.runner import dataset, run_camera, run_lidar  # noqa: E402
from avp.viz import CLASS_COLOURS, STATUS_COLOURS, bev_image, draw_boxes_2d, draw_boxes_3d, draw_lidar_depth  # noqa: E402

SHOW_SCORE = 0.3


def caption(img: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, 8 + 6 * len(text), 14], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return np.asarray(pil)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "pipeline.yaml"))
    ap.add_argument("--gif-drive", default="2011_09_26_drive_0009_sync")
    ap.add_argument("--gif-frames", type=int, default=60)
    a = ap.parse_args()
    cfg = load_config(a.config)
    res = REPO / cfg["results_dir"]
    figs = res / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fcfg = FusionConfig.from_dict(yaml.safe_load((REPO / cfg["fusion"]["params_file"]).read_text())["params"])

    ds = dataset(cfg, "test")
    lidar = run_lidar(cfg, "test", "torch")["dets"]
    cam = run_camera(cfg, "test")["dets"]

    # Example frame: the test frame with the most in-view Car ground truth.
    counts = []
    for i in range(len(ds)):
        fr = ds[i]
        g = gt_to_eval(fr.gt, fr.calib)
        counts.append(int(np.sum(g.names == "Car")))
    k = int(np.argmax(counts))
    fr = ds[k]
    img = fr.image()
    pts = fr.points()

    depth = draw_lidar_depth(img, pts, fr.calib)
    Image.fromarray(caption(depth, f"LiDAR projected into camera 2, coloured by depth (red near, blue far)  {fr.frame_id}")).save(figs / "lidar_projection.png")

    det = lidar[fr.frame_id]
    fused = late_fusion(det, cam[fr.frame_id], fr.calib, fcfg, points=pts)
    show = det.scores >= SHOW_SCORE
    out = draw_boxes_2d(img, cam[fr.frame_id].boxes[cam[fr.frame_id].scores >= fcfg.camera_score_min], colour=(255, 255, 255))
    labels = [f"{det.class_names[det.labels[i]][:3]} {det.scores[i]:.2f}->{fused.detections.scores[i]:.2f}" for i in range(len(det))]
    sel = np.nonzero(show)[0]
    out = draw_boxes_3d(out, det.boxes[sel], fr.calib, [STATUS_COLOURS[fused.status[i]] for i in sel], [labels[i] for i in sel])
    Image.fromarray(
        caption(out, "Late fusion: green = confirmed by camera, red = camera missed it (penalised), yellow = not judgeable; white = camera 2D boxes")
    ).save(figs / "fusion_example.png")

    g = fr.gt
    bev = bev_image(pts, gt_boxes=g.boxes, det_boxes=det.boxes[show], det_colours=[CLASS_COLOURS[det.class_names[det.labels[i]]] for i in sel])
    Image.fromarray(caption(bev, "BEV: white = tracklet ground truth, colour = PointPillars (score >= 0.3)")).save(figs / "bev_example.png")
    print(f"figures from {fr.frame_id}")

    # GIF: consecutive sampled frames of one test drive.
    idx = [i for i in range(len(ds)) if ds.rows[i]["drive"] == a.gif_drive][: a.gif_frames]
    gif = []
    for i in idx:
        fr = ds[i]
        img = fr.image()
        pts = fr.points()
        det = lidar[fr.frame_id]
        fused = late_fusion(det, cam[fr.frame_id], fr.calib, fcfg)
        m = fused.detections.scores >= SHOW_SCORE
        sel = np.nonzero(m)[0]
        cols = [CLASS_COLOURS[det.class_names[det.labels[j]]] for j in sel]
        top = draw_boxes_3d(img, det.boxes[sel], fr.calib, cols)
        top = np.asarray(Image.fromarray(top).resize((621, 188), Image.BILINEAR))
        bev = bev_image(pts, gt_boxes=fr.gt.boxes, det_boxes=det.boxes[sel], det_colours=cols, x_range=(0, 70), y_range=(-20, 20), res=70 / 621)
        bev = np.rot90(bev, k=-1)
        bev = np.asarray(Image.fromarray(np.ascontiguousarray(bev)).resize((621, int(bev.shape[0] * 621 / bev.shape[1]))))
        frame = np.concatenate(
            [caption(top, f"{fr.frame_id}  fused detections (score >= {SHOW_SCORE})"), caption(bev, "BEV, forward = right; white = ground truth")], axis=0
        )
        gif.append(Image.fromarray(frame).quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    gif[0].save(res / "demo.gif", save_all=True, append_images=gif[1:], duration=200, loop=0, optimize=True)
    print(f"demo.gif: {len(gif)} frames, {(res / 'demo.gif').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
