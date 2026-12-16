"""Service settings, read from environment variables (set by the Kubernetes ConfigMap)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default, cast=str):
    v = os.environ.get(name)
    return default if v is None or v == "" else cast(v)


@dataclass(frozen=True)
class Settings:
    model_path: str = "/models/pointpillars.onnx"
    device: str = "cpu"  # cpu | cuda (CUDA needs the onnxruntime-gpu wheel, not in the default image)
    ort_threads: int = 2  # ONNX Runtime intra-op threads; match the pod's CPU limit
    score_thr: float = 0.1  # default score threshold (mmdet3d test_cfg); a request may raise it
    max_points: int = 300_000  # per request; a KITTI HDL-64E sweep is ~120k points
    max_body_bytes: int = 64 << 20  # request body cap, checked while reading (JSON for 300k points is ~30 MB)
    max_concurrency: int = 1  # inferences running at once; more only oversubscribes the CPU
    max_queue: int = 16  # requests allowed to wait for a slot; beyond that -> 503 + Retry-After
    warmup_runs: int = 2  # inferences on a synthetic scan before /readyz turns ready
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        d = cls()
        return cls(
            model_path=_env("AVP_MODEL_PATH", d.model_path),
            device=_env("AVP_DEVICE", d.device),
            ort_threads=_env("AVP_ORT_THREADS", d.ort_threads, int),
            score_thr=_env("AVP_SCORE_THR", d.score_thr, float),
            max_points=_env("AVP_MAX_POINTS", d.max_points, int),
            max_body_bytes=_env("AVP_MAX_BODY_BYTES", d.max_body_bytes, int),
            max_concurrency=_env("AVP_MAX_CONCURRENCY", d.max_concurrency, int),
            max_queue=_env("AVP_MAX_QUEUE", d.max_queue, int),
            warmup_runs=_env("AVP_WARMUP_RUNS", d.warmup_runs, int),
            log_level=_env("AVP_LOG_LEVEL", d.log_level),
        )
