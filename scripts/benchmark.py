#!/usr/bin/env python3
"""Latency / throughput / GPU-memory benchmark and accuracy-drift check.

Variants:  torch-fp32 (CUDA eager), ort-cuda (ONNX Runtime CUDA EP, FP32),
           trt-fp32, trt-fp16, trt-int8 (TensorRT), ort-cpu (ONNX Runtime CPU, 4 threads).

Timing protocol (per variant, each in a fresh subprocess):
  * pillars for ``benchmark.frames`` test frames are prepared up front;
  * ``warmup`` untimed calls, then ``iters`` timed calls cycling through those frames;
  * "network" = host arrays in -> host arrays out (includes H2D/D2H copies and sync);
  * "end-to-end" = FOV crop + voxelization + network + NMS, from raw points to boxes;
  * throughput = 1000 / mean network latency (batch 1, sequential);
  * GPU memory = device memory in use after warm-up minus the value before the
    model was created (CUDA context excluded), via cudaMemGetInfo.

Accuracy drift: every variant is run on the full test split; KITTI-style AP and
a box-level comparison against torch-fp32 are reported.

Writes results/latency.{csv,md}, results/accuracy_drift.{csv,md}, results/env.txt.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.box_ops import bev_iou, boxes_to_bev  # noqa: E402
from avp.config import config_hash, load_config, log_experiment  # noqa: E402
from avp.eval.pipeline_eval import fmt, frames_gt, lidar_eval_dets, pick, run_eval  # noqa: E402
from avp.runner import build_lidar, dataset, run_lidar  # noqa: E402

VARIANTS = {
    "torch-fp32": ("torch", "fp32", "cuda"),
    "ort-cuda-fp32": ("ort", "fp32", "cuda"),
    "trt-fp32": ("trt", "fp32", "cuda"),
    "trt-fp16": ("trt", "fp16", "cuda"),
    "trt-int8": ("trt", "int8", "cuda"),
    "trt-int8mixed": ("trt", "int8mixed", "cuda"),
    "ort-cpu-fp32": ("ort", "fp32", "cpu"),
}


def gpu_used_mb() -> float:
    import torch

    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def bench_one(cfg: dict, name: str) -> dict:
    import torch

    backend, prec, device = VARIANTS[name]
    b = cfg["benchmark"]
    iters, warmup = b["iters"], b["warmup"]
    if device == "cpu":
        iters, warmup = max(30, iters // 10), 5
    ds = dataset(cfg, "test")
    idx = np.linspace(0, len(ds) - 1, b["frames"]).astype(int)
    frames = [ds[int(i)] for i in idx]
    raw = [(fr.points(), fr.calib) for fr in frames]

    torch.cuda.init()
    torch.cuda.synchronize()
    base = gpu_used_mb()
    det = build_lidar(cfg, backend, prec, device)
    pillars = [det.preprocess(p, c) for p, c in raw]
    for k in range(warmup):
        det.backend(*pillars[k % len(pillars)])
    torch.cuda.synchronize()
    mem = gpu_used_mb() - base

    net = []
    for k in range(iters):
        v, n, c = pillars[k % len(pillars)]
        t = time.perf_counter()
        det.backend(v, n, c)
        net.append((time.perf_counter() - t) * 1e3)
    e2e = []
    for k in range(min(iters, 100)):
        p, c = raw[k % len(raw)]
        t = time.perf_counter()
        det(p, c)
        e2e.append((time.perf_counter() - t) * 1e3)
    net = np.array(net)
    e2e = np.array(e2e)
    return {
        "variant": name,
        "iters": iters,
        "net_p50_ms": round(float(np.percentile(net, 50)), 2),
        "net_p95_ms": round(float(np.percentile(net, 95)), 2),
        "net_mean_ms": round(float(net.mean()), 2),
        "throughput_fps": round(1000.0 / float(net.mean()), 1),
        "e2e_p50_ms": round(float(np.percentile(e2e, 50)), 2),
        "e2e_p95_ms": round(float(np.percentile(e2e, 95)), 2),
        "gpu_mem_mb": int(round(mem)) if device == "cuda" else "n/a (CPU)",
        "pillars_p50": int(np.median([len(p[0]) for p in pillars])),
        "providers": getattr(det.backend, "providers", ""),
    }


def torch_cuda_ok() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def match_boxes(ref, other, thr=0.5):
    """Greedy same-class BEV matching of two detection sets; returns stats."""
    if len(ref) == 0 or len(other) == 0:
        return [], len(ref), len(other)
    iou = bev_iou(boxes_to_bev(ref.boxes), boxes_to_bev(other.boxes))
    iou = np.where(ref.labels[:, None] == other.labels[None, :], iou, 0)
    pairs, used = [], set()
    for i in np.argsort(-ref.scores, kind="stable"):
        j = int(np.argmax(iou[i]))  # best box among those not yet matched
        if iou[i, j] >= thr:
            used.add(j)
            pairs.append((i, j, iou[i, j]))
            iou[:, j] = -1.0
    return pairs, len(ref) - len(pairs), len(other) - len(used)


def drift(cfg: dict, names: list[str]) -> list[dict]:
    frames, gts = frames_gt(dataset(cfg, "test"))
    ref = run_lidar(cfg, "test", "torch", "fp32", "cuda")["dets"]
    out = []
    for name in names:
        backend, prec, device = VARIANTS[name]
        dets = run_lidar(cfg, "test", backend, prec, device)["dets"]
        gc.collect()
        if torch_cuda_ok():
            import torch

            torch.cuda.empty_cache()  # keep peak VRAM low between variants
        rows = run_eval(gts, lidar_eval_dets(frames, dets), specs=(("Car", 0.7), ("Pedestrian", 0.5), ("Cyclist", 0.5)))
        dscore, dcenter, dyaw, ious, unmatched_ref, unmatched_new, nref = [], [], [], [], 0, 0, 0
        for fr in frames:
            a, b = ref[fr.frame_id], dets[fr.frame_id]
            pairs, ur, un = match_boxes(a, b)
            unmatched_ref += ur
            unmatched_new += un
            nref += len(a)
            for i, j, iou in pairs:
                dscore.append(abs(a.scores[i] - b.scores[j]))
                dcenter.append(float(np.linalg.norm(a.boxes[i, :3] - b.boxes[j, :3])))
                dy = (a.boxes[i, 6] - b.boxes[j, 6] + np.pi) % (2 * np.pi) - np.pi
                dyaw.append(abs(dy))
                ious.append(iou)
        out.append(
            {
                "variant": name,
                "car_3d_easy": round(pick(rows, "Car", "3d", 0.7, "easy"), 2),
                "car_3d_mod": round(pick(rows, "Car", "3d", 0.7, "moderate"), 2),
                "car_3d_hard": round(pick(rows, "Car", "3d", 0.7, "hard"), 2),
                "car_bev_mod": round(pick(rows, "Car", "bev", 0.7, "moderate"), 2),
                "ped_3d_mod": round(pick(rows, "Pedestrian", "3d", 0.5, "moderate"), 2),
                "cyc_3d_mod": round(pick(rows, "Cyclist", "3d", 0.5, "moderate"), 2),
                "ref_boxes": nref,
                "matched_frac": round(1 - unmatched_ref / max(nref, 1), 4),
                "extra_boxes": unmatched_new,
                "mean_abs_dscore": float(f"{np.mean(dscore):.3g}") if dscore else 0.0,
                "max_abs_dscore": round(float(np.max(dscore)), 4) if dscore else 0.0,
                "mean_dcenter_cm": float(f"{100 * np.mean(dcenter):.3g}") if dcenter else 0.0,
                "median_dyaw_deg": float(f"{np.degrees(np.median(dyaw)):.3g}") if dyaw else 0.0,
                "heading_flips": int(np.sum(np.array(dyaw) > np.pi / 2)) if dyaw else 0,
                "mean_bev_iou_to_ref": round(float(np.mean(ious)), 4) if ious else 0.0,
            }
        )
        print(out[-1])
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def env_info() -> str:
    lines = [f"python {platform.python_version()} on {platform.platform()}"]
    try:
        import torch

        lines.append(f"torch {torch.__version__} (CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()})")
        lines.append(f"GPU {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
    except Exception as e:  # pragma: no cover
        lines.append(f"torch unavailable: {e}")
    for mod in ("onnx", "onnxruntime", "tensorrt", "numpy"):
        try:
            lines.append(f"{mod} {__import__(mod).__version__}")
        except Exception:
            lines.append(f"{mod} not installed")
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,name,power.limit", "--format=csv,noheader"], capture_output=True, text=True
        ).stdout.strip()
        lines.append(f"nvidia-smi: {smi}")
    except Exception:
        pass
    lines.append(
        f"CPU: {platform.processor() or 'unknown'}; {Path('/proc/cpuinfo').read_text().count('processor') if Path('/proc/cpuinfo').exists() else '?'} logical cores visible"
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "pipeline.yaml"))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--skip-drift", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.one:
        print("JSON:" + json.dumps(bench_one(cfg, a.one)))
        return

    res = REPO / cfg["results_dir"]
    lat = []
    for name in a.variants:
        cmd = [sys.executable, __file__, "--config", a.config, "--one", name, "--set", *a.set]
        p = subprocess.run(cmd, capture_output=True, text=True)
        line = [x for x in p.stdout.splitlines() if x.startswith("JSON:")]
        if p.returncode != 0 or not line:
            print(p.stdout[-2000:], p.stderr[-4000:])
            raise SystemExit(f"benchmark failed for {name}")
        r = json.loads(line[0][5:])
        print(r)
        lat.append(r)
    write_csv(res / "latency.csv", lat)
    b = cfg["benchmark"]
    md = [
        "# PointPillars latency on an RTX 4050 Laptop GPU (6 GB) under WSL2",
        "",
        f"Batch 1, {lat[0]['pillars_p50']} pillars per frame (median) from {b['frames']} test frames; {b['warmup']} warm-up + {b['iters']} timed calls per GPU variant "
        "(CPU variant: 5 + 30). *Network* = PFN + scatter + backbone + neck + head + top-K + decode, measured from host arrays to host arrays. "
        "*End-to-end* adds FOV crop + voxelization (C++) and rotated NMS on the CPU. GPU memory is the increase in device memory after warm-up, CUDA context excluded.",
        "",
        "| Variant | Network p50 (ms) | Network p95 (ms) | Throughput (frames/s) | End-to-end p50 (ms) | End-to-end p95 (ms) | GPU memory (MB) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in lat:
        md.append(
            f"| {r['variant']} | {r['net_p50_ms']} | {r['net_p95_ms']} | {r['throughput_fps']} | {r['e2e_p50_ms']} | {r['e2e_p95_ms']} | {r['gpu_mem_mb']} |"
        )
    (res / "latency.md").write_text("\n".join(md) + "\n")
    (res / "env.txt").write_text(env_info() + "\n")
    print("\n".join(md))

    if a.skip_drift:
        return
    dr = drift(cfg, a.variants)
    write_csv(res / "accuracy_drift.csv", dr)
    md = [
        "# Accuracy drift after conversion (full test split)",
        "",
        "AP is KITTI-style AP|R40 (Car IoU 0.7, Pedestrian/Cyclist IoU 0.5). Box-level columns compare each variant's final boxes with",
        "PyTorch FP32 on the same frames (same-class greedy matching at BEV IoU >= 0.5).",
        "",
        "| Variant | Car 3D E/M/H | Car BEV M | Ped 3D M | Cyc 3D M | Matched ref boxes | Extra boxes | Mean abs score diff | Mean centre diff (cm) | Median yaw diff (deg) | Heading flips |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in dr:
        md.append(
            f"| {r['variant']} | {fmt(r['car_3d_easy'])} / {fmt(r['car_3d_mod'])} / {fmt(r['car_3d_hard'])} | {fmt(r['car_bev_mod'])} | {fmt(r['ped_3d_mod'])} | {fmt(r['cyc_3d_mod'])} | "
            f"{100 * r['matched_frac']:.2f}% of {r['ref_boxes']} | {r['extra_boxes']} | {r['mean_abs_dscore']} | {r['mean_dcenter_cm']} | {r['median_dyaw_deg']} | {r['heading_flips']} |"
        )
    (res / "accuracy_drift.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    for r in lat:
        d = next(x for x in dr if x["variant"] == r["variant"])
        log_experiment(
            {
                "run": "benchmark",
                "split": "test",
                "backend": r["variant"],
                "config_hash": config_hash(cfg),
                "net_p50_ms": r["net_p50_ms"],
                "net_p95_ms": r["net_p95_ms"],
                "car_3d_mod_lidar": d["car_3d_mod"],
            },
            res / "experiments.csv",
        )


if __name__ == "__main__":
    main()
