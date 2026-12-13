"""Glue: build detectors from config, run them over a split, cache the outputs."""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path

import numpy as np

from .config import REPO, expand, load_config
from .detector3d import LidarDetector, OrtBackend, TorchBackend, TrtBackend
from .kitti_raw import KittiRawDataset
from .pointpillars_cfg import model_config


def work_dir(cfg: dict) -> Path:
    p = expand(cfg["work_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_cfg(cfg: dict) -> dict:
    return load_config(REPO / cfg["data"])


def dataset(cfg: dict, split: str) -> KittiRawDataset:
    d = data_cfg(cfg)
    return KittiRawDataset(expand(d["data_root"]), REPO / d["manifest"], split=split)


def engine_path(cfg: dict, precision: str) -> Path:
    return work_dir(cfg) / f"pointpillars_{precision}.engine"


def onnx_path(cfg: dict) -> Path:
    return work_dir(cfg) / cfg["deploy"]["onnx_name"]


def build_lidar(cfg: dict, backend: str, precision: str = "fp32", device: str = "cuda") -> LidarDetector:
    mcfg = model_config(cfg)
    if backend == "torch":
        be = TorchBackend(mcfg, str(expand(cfg["weights"]["pointpillars"]["path"])), device=device)
    elif backend == "ort":
        be = OrtBackend(str(onnx_path(cfg)), device=device)
    elif backend == "trt":
        be = TrtBackend(str(engine_path(cfg, precision)))
    else:
        raise ValueError(backend)
    return LidarDetector(mcfg, be)


def build_camera(cfg: dict, device: str = "cuda"):
    os.environ.setdefault("TORCH_HOME", str(expand(cfg["weights"]["torch_home"])))
    from .detector2d import CameraDetector

    return CameraDetector(device=device, score_min=cfg["camera"]["score_min"])


def run_lidar(cfg: dict, split: str, backend: str, precision: str = "fp32", device: str = "cuda", use_cache: bool = True) -> dict:
    """Run the LiDAR detector over a split. Returns ``{frame_id: Detections3D}`` plus timings."""
    tag = f"lidar_{backend}_{precision}_{device.split(':')[0]}_{split}"
    cache = work_dir(cfg) / "cache" / f"{tag}.pkl"
    if use_cache and cache.exists():
        return pickle.loads(cache.read_bytes())
    ds = dataset(cfg, split)
    det = build_lidar(cfg, backend, precision, device)
    out, timing = {}, []
    t0 = time.time()
    for fr in ds:
        out[fr.frame_id] = det(fr.points(), fr.calib)
        timing.append(det.last_timing)
    res = {"dets": out, "timing": timing, "wall_s": time.time() - t0, "tag": tag}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(res))
    return res


def run_camera(cfg: dict, split: str, device: str = "cuda", use_cache: bool = True) -> dict:
    tag = f"camera_frcnn_{split}"
    cache = work_dir(cfg) / "cache" / f"{tag}.pkl"
    if use_cache and cache.exists():
        return pickle.loads(cache.read_bytes())
    ds = dataset(cfg, split)
    cam = build_camera(cfg, device)
    out, times = {}, []
    for fr in ds:
        img = fr.image()
        t = time.perf_counter()
        out[fr.frame_id] = cam(img)
        times.append((time.perf_counter() - t) * 1e3)
    res = {"dets": out, "ms": times}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(res))
    return res


def summarize_ms(x) -> dict:
    a = np.asarray(x, dtype=np.float64)
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95))}
