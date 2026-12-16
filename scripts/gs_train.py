#!/usr/bin/env python
"""Train a 3D Gaussian splatting model of a KITTI raw segment with gsplat.

* Cameras: KITTI camera 2 with OXTS (GPS/IMU) poses and the KITTI calibration,
  no pose optimisation (``avp.gs.poses``).
* Initialisation: LiDAR scans of the training frames accumulated in the world
  frame, coloured from the image, voxel-downsampled; points inside moving
  objects are removed; plus random points on a far shell for sky/background.
* Loss: (1 - l) L1 + l (1 - SSIM), plus an optional inverse-depth L1 at the
  projected LiDAR points of the training frame (same form as gsplat's example
  trainer).
* Densification: gsplat ``DefaultStrategy`` (clone / split / prune / opacity
  reset). Growth is switched off once the Gaussian count reaches
  ``train.cap_gaussians`` to stay inside the GPU memory budget.

The checkpoint goes to ``work_dir`` (outside the repository); a JSON log of the
run goes to ``results/gs_sensor_sim/``.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
from gs_common import add_common_args, env_summary, load, results_dir, segments, torch_ssim, work_dir, write_json

from avp.gs.dynamics import points_in_boxes_mask
from avp.gs.poses import project

C0 = 0.28209479177387814  # SH band-0 constant


def lidar_init(seg, cfg, rng):
    """World-frame LiDAR points (+ colours) of the training frames, and per-frame
    (uv, depth) LiDAR samples for the depth loss."""
    icfg = cfg["init"]
    W, H = seg.width, seg.height
    T_cv = seg.T_cam_velo()
    pts, cols, obs = [], [], {}
    n_removed = 0
    for p in seg.split.train:
        raw = int(seg.frames[p])
        scan = seg.velo(raw)
        if scan is None:
            continue
        xyz = scan[:, :3].astype(np.float64)
        r = np.linalg.norm(xyz, axis=1)
        keep = (r > 2.5) & (r < float(icfg["lidar_max_range"]))
        if icfg["remove_moving"]:
            mv = points_in_boxes_mask(xyz, seg.moving_boxes(raw))
            n_removed += int((keep & mv).sum())
            keep &= ~mv
        xyz = xyz[keep]
        uv, z = project(xyz, T_cv, seg.K)
        ok = (z > 1.0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        img = seg.image(raw).astype(np.float32) / 255.0
        u = np.floor(uv[ok, 0]).astype(int)
        v = np.floor(uv[ok, 1]).astype(int)
        pw = (seg.T_w_velo_by_raw[raw] @ np.c_[xyz[ok], np.ones(ok.sum())].T).T[:, :3]
        pts.append(pw)
        cols.append(img[v, u])
        obs[int(p)] = (uv[ok].astype(np.float32), z[ok].astype(np.float32))
    pts = np.concatenate(pts)
    cols = np.concatenate(cols)
    n_raw = len(pts)
    # voxel downsample: mean position and colour per voxel
    vox = float(icfg["lidar_voxel"])
    keys = np.floor(pts / vox).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    pm = np.zeros((len(counts), 3))
    cm = np.zeros((len(counts), 3))
    np.add.at(pm, inv, pts)
    np.add.at(cm, inv, cols)
    pts, cols = pm / counts[:, None], cm / counts[:, None]
    if len(pts) > int(icfg["max_init_points"]):
        sel = rng.choice(len(pts), int(icfg["max_init_points"]), replace=False)
        pts, cols = pts[sel], cols[sel]
    # far shell for sky / distant background, upper hemisphere and slightly below the horizon
    centres = seg.c2w[:, :3, 3]
    radius = max(float(icfg["sky_radius_factor"]) * np.linalg.norm(centres - centres.mean(0), axis=1).max(), 100.0)
    n_sky = int(icfg["sky_points"])
    d = rng.normal(size=(n_sky * 2, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d = d[d[:, 2] > -0.1][:n_sky]
    sky = centres.mean(0) + radius * d
    sky_cols = rng.uniform(0.3, 0.9, size=(len(sky), 3))
    stats = {
        "lidar_points_raw": n_raw,
        "lidar_points_voxel": len(pts),
        "moving_points_removed": n_removed,
        "sky_points": len(sky),
        "sky_radius_m": round(float(radius), 2),
    }
    return np.concatenate([pts, sky]), np.concatenate([cols, sky_cols]), obs, stats


def init_params(pts, cols, sh_degree, device):
    import torch
    from scipy.spatial import cKDTree

    d, _ = cKDTree(pts).query(pts, k=4)
    dist = np.clip(d[:, 1:].mean(axis=1), 1e-3, 5.0)
    n = len(pts)
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
    quats = torch.rand((n, 4), device=device)
    params = {
        "means": t(pts),
        "scales": t(np.log(np.repeat(dist[:, None], 3, axis=1))),
        "quats": quats / quats.norm(dim=1, keepdim=True),
        "opacities": torch.logit(torch.full((n,), 0.1, device=device)),
        "sh0": t((cols - 0.5) / C0)[:, None, :],
        "shN": torch.zeros((n, (sh_degree + 1) ** 2 - 1, 3), device=device),
    }
    return torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in params.items()})


def rasterize(params, viewmat, K, W, H, sh_degree, near, far, mode="RGB+ED"):
    import torch
    from gsplat import rasterization

    colors = torch.cat([params["sh0"], params["shN"]], dim=1)
    out, alpha, info = rasterization(
        means=params["means"],
        quats=params["quats"],
        scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]),
        colors=colors,
        viewmats=viewmat[None],
        Ks=K[None],
        width=W,
        height=H,
        sh_degree=sh_degree,
        near_plane=near,
        far_plane=far,
        render_mode=mode,
        packed=False,
    )
    return out[0], alpha[0, ..., 0], info


def train_segment(seg, cfg, log):
    import torch
    from gsplat.strategy import DefaultStrategy

    tcfg = cfg["train"]
    seed = int(tcfg["seed"])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = "cuda"
    W, H = seg.width, seg.height
    pts, cols, obs, init_stats = lidar_init(seg, cfg, rng)
    log(f"[{seg.spec.name}] frames {len(seg.frames)} (train {len(seg.split.train)}, test {len(seg.split.test)}), image {W}x{H}, init {init_stats}")
    sh_degree = int(tcfg["sh_degree"])
    params = init_params(pts, cols, sh_degree, dev)

    centres = seg.c2w[:, :3, 3]
    scene_scale = float(np.linalg.norm(centres - centres.mean(0), axis=1).max() * 1.1)
    lr = tcfg["lr"]
    optimizers = {
        k: torch.optim.Adam([{"params": params[k], "lr": float(lr[k]) * (scene_scale if k == "means" else 1.0), "name": k}], eps=1e-15) for k in params
    }
    iters = int(tcfg["iterations"])
    sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / iters))
    strategy = DefaultStrategy(
        refine_start_iter=int(tcfg["refine_start_iter"]),
        refine_stop_iter=int(tcfg["refine_stop_iter"]),
        refine_every=int(tcfg["refine_every"]),
        reset_every=int(tcfg["reset_every"]),
        grow_grad2d=float(tcfg["grow_grad2d"]),
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    train_pos = np.asarray(seg.split.train)
    imgs = {int(p): torch.from_numpy(seg.image(int(seg.frames[p])).copy()).to(dev) for p in train_pos}
    viewmats = {int(p): torch.tensor(seg.w2c(int(p)), dtype=torch.float32, device=dev) for p in train_pos}
    K = torch.tensor(seg.K, dtype=torch.float32, device=dev)
    lidar = {p: (torch.from_numpy(uv).to(dev).long(), torch.from_numpy(z).to(dev)) for p, (uv, z) in obs.items()}
    lam, dlam = float(tcfg["ssim_lambda"]), float(tcfg["depth_lambda"])
    cap = int(tcfg["cap_gaussians"])
    near, far = float(cfg["render"]["near"]), float(cfg["render"]["far"])
    capped_at = None
    history = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(iters):
        p = int(train_pos[rng.integers(len(train_pos))])
        shd = min(step // int(tcfg["sh_degree_interval"]), sh_degree)
        out, alpha, info = rasterize(params, viewmats[p], K, W, H, shd, near, far)
        rgb, depth = out[..., :3], out[..., 3]
        strategy.step_pre_backward(params, optimizers, state, step, info)
        gt = imgs[p].float() / 255.0
        l1 = (rgb - gt).abs().mean()
        ssim = torch_ssim(rgb.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = (1 - lam) * l1 + lam * (1 - ssim)
        dl = torch.zeros((), device=dev)
        if dlam > 0 and p in lidar:
            uv, z = lidar[p]
            dr = depth[uv[:, 1], uv[:, 0]]
            ok = dr > 0
            dl = (1.0 / dr[ok].clamp(min=near) - 1.0 / z[ok]).abs().mean() * scene_scale
            loss = loss + dlam * dl
        loss.backward()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        sched.step()
        n = len(params["means"])
        if capped_at is None and n >= cap:
            strategy.grow_grad2d = float("inf")  # no more clone/split; pruning and opacity resets continue
            capped_at = step
            log(f"[{seg.spec.name}] step {step}: {n} Gaussians >= cap {cap}, growth stopped")
        if step % 500 == 0 or step == iters - 1:
            with torch.no_grad():
                psnr = float(-10 * torch.log10(((rgb - gt) ** 2).mean()))
            rec = {
                "step": step,
                "loss": loss.item(),
                "l1": l1.item(),
                "depth_loss": dl.item(),
                "train_psnr_batch": psnr,
                "gaussians": n,
                "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
                "elapsed_s": time.time() - t0,
            }
            history.append(rec)
            log(f"[{seg.spec.name}] " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
    train_time = time.time() - t0
    ckpt = work_dir(cfg, seg) / "ckpt.pt"
    torch.save({"params": {k: v.detach().cpu() for k, v in params.items()}, "sh_degree": sh_degree, "scene_scale": scene_scale}, ckpt)
    summary = {
        "segment": seg.spec.__dict__,
        "image_size": [W, H],
        "n_frames": len(seg.frames),
        "n_train": len(seg.split.train),
        "n_test": len(seg.split.test),
        "test_raw_frames": [int(seg.frames[i]) for i in seg.split.test],
        "scene_scale_m": scene_scale,
        "path_length_m": float(np.linalg.norm(np.diff(centres, axis=0), axis=1).sum()),
        "init": init_stats,
        "iterations": iters,
        "train_time_s": train_time,
        "final_gaussians": len(params["means"]),
        "growth_capped_at_step": capped_at,
        "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
        "n_moving_tracklets": int(seg.moving.sum()),
        "history": history,
        "config": {k: cfg[k] for k in ("downscale", "holdout_every", "init", "train", "render")},
        "env": env_summary(),
    }
    return summary


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    ap.add_argument("--tag", default="", help="suffix for the log/checkpoint name (ablations)")
    args = ap.parse_args()
    cfg = load(args)
    if args.tag:
        cfg["work_dir"] = str(cfg["work_dir"]).rstrip("/") + f"_{args.tag}"
    out_dir = results_dir(cfg)

    def log(msg):
        print(msg, flush=True)

    for seg in segments(cfg, args.segment):
        s = train_segment(seg, cfg, log)
        name = f"train_{seg.spec.name}{'_' + args.tag if args.tag else ''}.json"
        write_json(out_dir / name, s)
        log(f"[{seg.spec.name}] done in {s['train_time_s']:.0f} s, {s['final_gaussians']} Gaussians, peak {s['peak_gpu_mem_mb']:.0f} MB -> {name}")
        if not math.isfinite(s["history"][-1]["loss"]):
            raise SystemExit("loss diverged")


if __name__ == "__main__":
    main()
