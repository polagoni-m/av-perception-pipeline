#!/usr/bin/env python
"""List candidate reconstruction segments: ego path length and how many labelled objects move.

3DGS assumes a static scene, so segments with many parked and few moving
objects are preferred. Windows of ``--length`` raw frames (10 Hz) are scanned
with stride ``--stride``; the chosen segments are written in
``configs/gs_sensor_sim.yaml``.
"""

from __future__ import annotations

import argparse

import numpy as np
from gs_common import add_common_args, load

from avp.config import expand
from avp.gs.dynamics import moving_flags
from avp.gs.poses import load_oxts_dir, oxts_to_poses, read_imu_to_velo, velo_to_world
from avp.kitti_raw import parse_tracklets


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    ap.add_argument("--drives", nargs="*", default=["0009", "0014", "0017", "0023", "0032", "0039", "0093"])
    ap.add_argument("--date", default="2011_09_26")
    ap.add_argument("--length", type=int, default=160)
    ap.add_argument("--stride", type=int, default=50)
    args = ap.parse_args()
    cfg = load(args)
    root = expand(cfg["data_root"]) / args.date
    oroot = expand(cfg["oxts_root"]) / args.date
    T_velo_imu = read_imu_to_velo(root)
    for drv in args.drives:
        d = f"{args.date}_drive_{drv}_sync"
        n = len(list((oroot / d / "oxts" / "data").glob("*.txt")))
        T_w_imu = oxts_to_poses(load_oxts_dir(oroot / d / "oxts" / "data", range(n)))
        T_w_velo = dict(enumerate(velo_to_world(T_w_imu, T_velo_imu)))
        trs = parse_tracklets(root / d / "tracklet_labels.xml")
        step = np.linalg.norm(np.diff(T_w_imu[:, :3, 3], axis=0), axis=1)
        print(f"drive {drv}: {n} frames, path {step.sum():.0f} m, mean speed {step.mean() * 10:.1f} m/s, {len(trs)} tracklets")
        for s in range(0, max(n - args.length // 2, 1), args.stride):
            e = min(s + args.length, n - 1)
            fr = range(s, e + 1)
            mv = moving_flags(trs, T_w_velo, fr, float(cfg["moving_thresh_m"]))
            vis = np.array([any(0 <= f - t.first_frame < len(t.poses) for f in fr) for t in trs], dtype=bool)
            veh = sum(t.object_type in ("Car", "Van", "Truck") for t, v in zip(trs, vis) if v)
            print(f"  frames [{s:3d}, {e:3d}]  path {step[s:e].sum():5.0f} m  objects {vis.sum():3d}  vehicles {veh:3d}  moving {(mv & vis).sum():3d}")


if __name__ == "__main__":
    main()
