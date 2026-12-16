"""Thin, thread-safe wrapper around the repository's PointPillars ONNX path.

Re-uses ``avp`` unchanged: C++ pillar voxelization -> ONNX Runtime session
(``avp.detector3d.OrtBackend``) -> per-class rotated NMS (``avp.postprocess``).
Unlike ``LidarDetector`` it keeps no per-call state on the instance, so several
requests may call :meth:`Detector.predict` from different threads.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
from pathlib import Path

import numpy as np

from avp.box_ops import HAVE_CPP
from avp.detector3d import INPUT_NAMES, OUTPUT_NAMES, LidarDetector, OrtBackend
from avp.pointpillars_cfg import PointPillarsConfig
from avp.postprocess import Detections3D, postprocess


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def synthetic_scan(n: int = 20000, seed: int = 0) -> np.ndarray:
    """Uniform points inside the detection range; used for warm-up only."""
    rng = np.random.default_rng(seed)
    pts = np.zeros((n, 4), np.float32)
    pts[:, 0] = rng.uniform(0, 69, n)
    pts[:, 1] = rng.uniform(-39, 39, n)
    pts[:, 2] = rng.uniform(-2.5, 0.5, n)
    pts[:, 3] = rng.uniform(0, 1, n)
    return pts


class Detector:
    def __init__(self, model_path: str | Path, device: str = "cpu", threads: int = 2, cfg: PointPillarsConfig | None = None):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"model not found: {model_path}")
        self.cfg = cfg or PointPillarsConfig()
        self.backend = OrtBackend(str(model_path), device=device, threads=threads)
        ins = [i.name for i in self.backend.sess.get_inputs()]
        outs = [o.name for o in self.backend.sess.get_outputs()]
        if ins != INPUT_NAMES or outs != OUTPUT_NAMES:
            raise ValueError(f"unexpected model signature: inputs {ins}, outputs {outs}")
        # preprocess() only reads cfg; no camera crop on the server (points arrive already cropped, if wanted)
        self._front = LidarDetector(self.cfg, self.backend, crop_to_camera=False)
        self.model_sha256 = file_sha256(model_path)
        self.providers = list(self.backend.providers)
        self.cpp_kernels = HAVE_CPP

    @property
    def version(self) -> str:
        return self.model_sha256[:12]

    def predict(self, points: np.ndarray, score_thr: float | None = None) -> tuple[Detections3D, dict]:
        cfg = self.cfg if score_thr is None else dataclasses.replace(self.cfg, score_thr=float(score_thr))
        t0 = time.perf_counter()
        v, n, c = self._front.preprocess(points, None)
        t1 = time.perf_counter()
        if len(v) == 0:
            return Detections3D.empty(cfg.class_names), {"pre_ms": (t1 - t0) * 1e3, "net_ms": 0.0, "post_ms": 0.0, "pillars": 0}
        boxes, scores, dirs = self.backend(v, n, c)
        t2 = time.perf_counter()
        det = postprocess(boxes, scores, dirs, cfg)
        t3 = time.perf_counter()
        return det, {"pre_ms": (t1 - t0) * 1e3, "net_ms": (t2 - t1) * 1e3, "post_ms": (t3 - t2) * 1e3, "pillars": int(len(v))}
