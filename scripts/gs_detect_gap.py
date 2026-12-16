#!/usr/bin/env python
"""Sim-to-real gap of the P5 camera detector: real images vs 3DGS renders.

The unchanged P5 detector (``avp.detector2d.CameraDetector``: torchvision
Faster R-CNN R50-FPN v2, COCO weights) runs on

* ``real_full``: the real KITTI images at full resolution (reference only),
* ``real_down``: the real images at the 3DGS training resolution,
* ``render/<offset>``: 3DGS renders at the recorded pose and at every scenario offset.

Ground truth is the KITTI raw **tracklet** labels (Car, Van, Truck -> one
"vehicle" class; COCO car/truck/bus detections -> "vehicle"), projected into
each rendered camera, including the offset cameras. Too small / truncated /
occluded boxes are ignore regions (``avp.gs.det_metrics``). Each AP is also
computed with moving objects as ignore regions ("static only"), which removes
the objects that the static 3DGS model cannot represent.

A second, label-free measure ("agreement") scores the detections on renders at
the recorded pose against the detector's own detections on the matching real
image (score >= ``detector.pseudo_gt_score``) as pseudo ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np
from gs_common import add_common_args, env_summary, load, results_dir, segments, work_dir, write_json
from PIL import Image

from avp.geometry import project_boxes_to_image, unclipped_box2d
from avp.gs.det_metrics import ImageDets, ImageGT, average_precision, gap, gt_from_boxes
from avp.gs.novel_view import offset_transform, scenario_grid
from avp.gs.poses import calib_for_view

VEHICLE_DET = ("car", "truck", "bus")


def run_detector(det, paths, cache):
    if cache.exists():
        return {int(k): v for k, v in json.loads(cache.read_text()).items()}
    out = {}
    for raw, p in paths.items():
        d = det(np.asarray(Image.open(p).convert("RGB")))
        out[int(raw)] = {"boxes": d.boxes.tolist(), "scores": d.scores.tolist(), "names": [str(n) for n in d.names]}
    cache.write_text(json.dumps(out))
    return out


def vehicle_dets(d, min_score=0.0) -> ImageDets:
    names = np.array(d["names"], dtype=object)
    s = np.array(d["scores"], dtype=np.float64)
    keep = np.isin(names, VEHICLE_DET) & (s >= min_score)
    return ImageDets(np.array(d["boxes"], dtype=np.float64).reshape(-1, 4)[keep], s[keep])


def frame_gt(seg, raw, K, W, H, off, ecfg, static_only):
    boxes, occ, _, moving = seg.frame_objects(raw)
    T = np.linalg.inv(offset_transform(off.lateral, off.yaw_deg)) @ seg.T_cam_velo()
    view = calib_for_view(K, T, W, H)
    if len(boxes) == 0:
        return ImageGT(np.zeros((0, 4)))
    _, b2d, valid = project_boxes_to_image(boxes, view)
    raw2d = unclipped_box2d(boxes, view)
    full = (raw2d[:, 2] - raw2d[:, 0]) * (raw2d[:, 3] - raw2d[:, 1])
    clipped = (b2d[:, 2] - b2d[:, 0]) * (b2d[:, 3] - b2d[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        trunc = np.where(valid & (full > 0), 1.0 - clipped / np.maximum(full, 1e-9), 1.0)
    return gt_from_boxes(
        b2d,
        valid,
        np.clip(trunc, 0, 1),
        occ,
        moving,
        min_height=float(ecfg["min_height_px"]) * H / seg.calib.image_size[1],
        max_trunc=float(ecfg["max_trunc"]),
        max_occlusion=int(ecfg["max_occlusion"]),
        static_only=static_only,
    )


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load(args)
    if args.tag:
        cfg["work_dir"] = str(cfg["work_dir"]).rstrip("/") + f"_{args.tag}"
    sfx = f"_{args.tag}" if args.tag else ""
    from avp.detector2d import CameraDetector

    det = CameraDetector(device="cuda", score_min=float(cfg["detector"]["score_min"]))
    ecfg = cfg["eval"]
    sc = cfg["scenarios"]
    offsets = scenario_grid(sc["laterals"], sc["yaws"])
    out_dir = results_dir(cfg)

    # (segment, image_set, offset, frame) -> (ImageDets, gt_all, gt_static); plus pseudo-GT pairs
    samples = []
    agree = []
    for seg in segments(cfg, args.segment):
        wd = work_dir(cfg, seg)
        test_set = {int(seg.frames[i]) for i in seg.split.test}
        frames = [int(f) for f in seg.frames]
        sets = {
            ("real_full", "real_pose"): {f: seg.image_path(f) for f in frames},
            ("real_down", "real_pose"): {f: wd / "real_down" / f"{f:010d}.png" for f in frames},
        }
        for off in offsets:
            d = wd / "renders" / off.name
            if d.exists():
                sets[("render", off.name)] = {f: d / f"{f:010d}.png" for f in frames}
        dets = {}
        for (kind, oname), paths in sets.items():
            dets[(kind, oname)] = run_detector(det, paths, wd / f"dets_{kind}_{oname}.json")
            print(f"[{seg.spec.name}] detections {kind}/{oname}: {sum(len(v['boxes']) for v in dets[(kind, oname)].values())}", flush=True)
        off_by_name = {o.name: o for o in offsets}
        for (kind, oname), dd in dets.items():
            full = kind == "real_full"
            K = seg.K_full if full else seg.K
            W, H = seg.calib.image_size if full else (seg.width, seg.height)
            for f in frames:
                o = off_by_name[oname]
                samples.append(
                    {
                        "segment": seg.spec.name,
                        "set": kind,
                        "offset": oname,
                        "lateral_m": o.lateral,
                        "yaw_deg": o.yaw_deg,
                        "frame": f,
                        "split": "test" if f in test_set else "train",
                        "det": vehicle_dets(dd[f]),
                        "gt_all": frame_gt(seg, f, K, W, H, o, ecfg, False),
                        "gt_static": frame_gt(seg, f, K, W, H, o, ecfg, True),
                        "min_h": float(ecfg["min_height_px"]) * H / seg.calib.image_size[1],
                    }
                )
        if ("render", "real_pose") in dets:
            pg = float(cfg["detector"]["pseudo_gt_score"])
            for f in frames:
                ref = vehicle_dets(dets[("real_down", "real_pose")][f], min_score=pg)
                agree.append(
                    {
                        "segment": seg.spec.name,
                        "frame": f,
                        "split": "test" if f in test_set else "train",
                        "det": vehicle_dets(dets[("render", "real_pose")][f]),
                        "gt": ImageGT(ref.boxes),
                        "min_h": float(ecfg["min_height_px"]) * seg.height / seg.calib.image_size[1],
                    }
                )

    rows = []
    seg_names = sorted({s["segment"] for s in samples}) + ["all"]
    keys = sorted(
        {(s["set"], s["offset"], s["lateral_m"], s["yaw_deg"]) for s in samples},
        key=lambda k: (k[0] != "real_full", k[0] != "real_down", abs(k[2]) + abs(k[3]) / 10, k[2], k[3]),
    )
    for seg_name in seg_names:
        for poses in ("test", "all"):
            for kind, oname, lat, yaw in keys:
                sel = [
                    s
                    for s in samples
                    if (seg_name == "all" or s["segment"] == seg_name)
                    and s["set"] == kind
                    and s["offset"] == oname
                    and (poses == "all" or s["split"] == "test")
                ]
                if not sel:
                    continue
                for gt_mode in ("all", "static"):
                    for iou in ecfg["iou_thr"]:
                        r = average_precision([s["det"] for s in sel], [s[f"gt_{gt_mode}"] for s in sel], iou_thr=float(iou), min_height=sel[0]["min_h"])
                        rows.append(
                            {
                                "segment": seg_name,
                                "poses": poses,
                                "set": kind,
                                "offset": oname,
                                "lateral_m": lat,
                                "yaw_deg": yaw,
                                "gt": gt_mode,
                                "iou": iou,
                                "frames": len(sel),
                                **r,
                            }
                        )
            for iou in ecfg["iou_thr"]:
                sel = [a for a in agree if (seg_name == "all" or a["segment"] == seg_name) and (poses == "all" or a["split"] == "test")]
                if sel:
                    r = average_precision([a["det"] for a in sel], [a["gt"] for a in sel], iou_thr=float(iou), min_height=sel[0]["min_h"])
                    rows.append(
                        {
                            "segment": seg_name,
                            "poses": poses,
                            "set": "agreement",
                            "offset": "real_pose",
                            "lateral_m": 0.0,
                            "yaw_deg": 0.0,
                            "gt": "pseudo",
                            "iou": iou,
                            "frames": len(sel),
                            **r,
                        }
                    )

    # gap of each render set against real_down with the same segment / poses / gt / iou
    idx = {(r["segment"], r["poses"], r["set"], r["offset"], r["gt"], r["iou"]): r for r in rows}
    for r in rows:
        if r["set"] == "render":
            ref = idx.get((r["segment"], r["poses"], "real_down", "real_pose", r["gt"], r["iou"]))
            if ref:
                g = gap(ref["ap"], r["ap"])
                r["ap_real_down"] = ref["ap"]
                r["gap"] = g["gap"]
                r["rel_gap"] = g["rel_gap"]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_dir / f"detection_gap{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    write_json(
        out_dir / f"detection_env{sfx}.json",
        {"env": env_summary(), "detector": "torchvision fasterrcnn_resnet50_fpn_v2 COCO_V1 (avp.detector2d.CameraDetector)"},
    )
    for r in rows:
        if r["segment"] == "all" and r["poses"] == "test" and r["iou"] == 0.5 and r["offset"] in ("real_pose",):
            print(f"{r['set']:10s} {r['gt']:7s} AP50 {r['ap']:.4f} (gt {r['n_gt']}, det {r['n_det']})")


if __name__ == "__main__":
    main()
