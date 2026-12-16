#!/usr/bin/env python
"""Render a trained 3DGS segment at the recorded poses and at offset poses, and score the renders.

For every frame of the segment (train and held-out) and every scenario offset:

* real pose: PSNR / SSIM / LPIPS(AlexNet) against the real image at the same
  resolution, over the full image and with moving-object boxes masked out;
* every pose: LiDAR depth consistency (the frame's own scan, moving objects
  removed, transformed into the rendered camera), the fraction of LiDAR points
  with rendered opacity (coverage), the fraction of near-empty pixels, and the
  Laplacian sharpness of the render.

Renders (PNG) go to ``work_dir/<segment>/renders/<offset>/``; per-frame metric
tables go to ``results/gs_sensor_sim/``.
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np
from gs_common import add_common_args, env_summary, load, results_dir, segments, work_dir, write_json
from gs_train import rasterize
from PIL import Image

from avp.calib import invert_rigid
from avp.geometry import project_boxes_to_image
from avp.gs.dynamics import points_in_boxes_mask
from avp.gs.image_metrics import depth_consistency, psnr, sharpness, ssim
from avp.gs.novel_view import apply_offset, scenario_grid
from avp.gs.poses import calib_for_view, project


def moving_mask(seg, raw, T_cam_velo, W, H):
    """Pixel mask of the projected boxes of moving objects (any class) in this view."""
    m = np.zeros((H, W), dtype=bool)
    boxes = seg.moving_boxes(raw)
    if len(boxes) == 0:
        return m
    view = calib_for_view(seg.K, T_cam_velo, W, H)
    _, b2d, valid = project_boxes_to_image(boxes, view)
    for b in b2d[valid]:
        x1, y1, x2, y2 = np.floor(b[:2]).astype(int).tolist() + np.ceil(b[2:]).astype(int).tolist()
        m[max(y1, 0) : y2 + 1, max(x1, 0) : x2 + 1] = True
    return m


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-offsets", action="store_true")
    args = ap.parse_args()
    cfg = load(args)
    if args.tag:
        cfg["work_dir"] = str(cfg["work_dir"]).rstrip("/") + f"_{args.tag}"
    import lpips
    import torch

    dev = "cuda"
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    out_dir = results_dir(cfg)
    sc = cfg["scenarios"]
    offsets = scenario_grid(sc["laterals"], sc["yaws"])
    if args.no_offsets:
        offsets = offsets[:1]
    near, far = float(cfg["render"]["near"]), float(cfg["render"]["far"])
    sfx = f"_{args.tag}" if args.tag else ""

    for seg in segments(cfg, args.segment):
        wd = work_dir(cfg, seg)
        ck = torch.load(wd / "ckpt.pt", map_location=dev)
        params = {k: v.to(dev) for k, v in ck["params"].items()}
        W, H = seg.width, seg.height
        K = torch.tensor(seg.K, dtype=torch.float32, device=dev)
        T_cv = seg.T_cam_velo()
        test_set = set(int(i) for i in seg.split.test)
        recon_rows, off_rows = [], []
        (wd / "real_down").mkdir(exist_ok=True)
        t0 = time.time()
        n_render = 0
        for pos, raw in enumerate(seg.frames):
            raw = int(raw)
            split = "test" if pos in test_set else "train"
            real = seg.image(raw)
            if not (wd / "real_down" / f"{raw:010d}.png").exists():
                Image.fromarray(real).save(wd / "real_down" / f"{raw:010d}.png")
            scan = seg.velo(raw)
            if scan is not None:
                xyz = scan[:, :3].astype(np.float64)
                xyz = xyz[~points_in_boxes_mask(xyz, seg.moving_boxes(raw))]
                pts_w = (seg.T_w_velo_by_raw[raw] @ np.c_[xyz, np.ones(len(xyz))].T).T[:, :3]
            for off in offsets:
                c2w = apply_offset(seg.c2w[pos], off)
                w2c = invert_rigid(c2w)
                with torch.no_grad():
                    out, alpha, _ = rasterize(params, torch.tensor(w2c, dtype=torch.float32, device=dev), K, W, H, ck["sh_degree"], near, far)
                n_render += 1
                rgb = out[..., :3].clamp(0, 1)
                rgb_np = rgb.cpu().numpy()
                depth = out[..., 3].cpu().numpy()
                alpha_np = alpha.cpu().numpy()
                d = wd / "renders" / off.name
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray((rgb_np * 255 + 0.5).astype(np.uint8)).save(d / f"{raw:010d}.png")
                row = {
                    "frame": raw,
                    "split": split,
                    "offset": off.name,
                    "lateral_m": off.lateral,
                    "yaw_deg": off.yaw_deg,
                    "empty_px_frac": float((alpha_np < 0.5).mean()),
                    "sharpness": sharpness(rgb_np),
                }
                if scan is not None:
                    uv, z = project(pts_w, w2c, seg.K)
                    dc = depth_consistency(depth, uv, z, alpha=alpha_np)
                    row.update({f"depth_{k}": v for k, v in dc.items()})
                off_rows.append(row)
                if off.name == "real_pose":
                    gt = real.astype(np.float64) / 255.0
                    with torch.no_grad():
                        a = rgb.permute(2, 0, 1)[None] * 2 - 1
                        b = torch.from_numpy(gt).float().to(dev).permute(2, 0, 1)[None] * 2 - 1
                        lpv = float(lp(a, b))
                    mm = moving_mask(seg, raw, T_cv, W, H)
                    r = {
                        "frame": raw,
                        "split": split,
                        "psnr": psnr(rgb_np, gt),
                        "ssim": ssim(rgb_np, gt),
                        "lpips": lpv,
                        "moving_px_frac": float(mm.mean()),
                        "psnr_static_px": psnr(rgb_np[~mm], gt[~mm]),
                        "psnr_moving_px": psnr(rgb_np[mm], gt[mm]) if mm.any() else float("nan"),
                        "real_sharpness": sharpness(gt),
                    }
                    if scan is not None:
                        r.update({f"depth_{k}": row[f"depth_{k}"] for k in ("abs_rel", "delta_1.25", "coverage")})
                    recon_rows.append(r)
        elapsed = time.time() - t0
        # pure rasterisation speed (RGB + depth) at the training resolution
        vm = [torch.tensor(seg.w2c(i), dtype=torch.float32, device=dev) for i in range(len(seg.frames))]
        with torch.no_grad():
            for i in range(10):
                rasterize(params, vm[i % len(vm)], K, W, H, ck["sh_degree"], near, far)
            torch.cuda.synchronize()
            tt = time.perf_counter()
            for i in range(100):
                rasterize(params, vm[i % len(vm)], K, W, H, ck["sh_degree"], near, far)
            torch.cuda.synchronize()
            raster_ms = (time.perf_counter() - tt) * 10.0
        for name, rows in ((f"recon_{seg.spec.name}{sfx}.csv", recon_rows), (f"offsets_{seg.spec.name}{sfx}.csv", off_rows)):
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(out_dir / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                for r in rows:
                    w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
        write_json(
            out_dir / f"render_{seg.spec.name}{sfx}.json",
            {
                "renders": n_render,
                "elapsed_s": elapsed,
                "raster_ms_mean_100": raster_ms,
                "gaussians": int(len(params["means"])),
                "ms_per_render_incl_metrics": 1000 * elapsed / max(n_render, 1),
                "image_size": [W, H],
                "env": env_summary(),
            },
        )
        print(f"[{seg.spec.name}] {n_render} renders in {elapsed:.0f} s", flush=True)
        test = [r for r in recon_rows if r["split"] == "test"]
        print(
            f"[{seg.spec.name}] held-out PSNR {np.mean([r['psnr'] for r in test]):.2f} SSIM {np.mean([r['ssim'] for r in test]):.3f} LPIPS {np.mean([r['lpips'] for r in test]):.3f}",
            flush=True,
        )
        del params
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
