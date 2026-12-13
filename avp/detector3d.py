"""LiDAR detector front-end with interchangeable inference backends.

Pipeline per frame::

    points --(CPU) FOV crop + pillar voxelization--> pillars
           --(backend) PointPillarsNet: PFN, scatter, SECOND, FPN, head, top-K, decode--> candidates
           --(CPU) per-class rotated NMS + heading fix--> Detections3D

Backends:
    torch     PyTorch eager (FP32), CUDA or CPU
    ort       ONNX Runtime (CUDAExecutionProvider or CPUExecutionProvider)
    trt       TensorRT engine (FP32 / FP16 / INT8), CUDA only; buffers via torch

Only ``ort`` (CPU) is needed for the ROS 2 node in Docker; torch and TensorRT
are imported lazily.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .calib import KittiCalib
from .geometry import fov_mask
from .postprocess import Detections3D, postprocess
from .voxelize import voxelize

INPUT_NAMES = ["voxels", "num_points", "coords"]
OUTPUT_NAMES = ["boxes", "scores", "dir_labels"]


class TorchBackend:
    name = "torch"

    def __init__(self, cfg, checkpoint: str | None, device: str = "cuda", model=None):
        import torch

        from .pointpillars import PointPillarsNet, load_mmdet3d_checkpoint

        self.torch = torch
        self.device = device
        # Strict FP32 baseline: no TF32 tensor-core math in convolutions / matmuls.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        if model is None:
            model = PointPillarsNet(cfg)
            if checkpoint:
                load_mmdet3d_checkpoint(model, checkpoint)
        self.model = model.eval().to(device)

    def __call__(self, voxels, num_points, coords):
        t = self.torch
        with t.inference_mode():
            out = self.model(
                t.from_numpy(voxels).to(self.device),
                t.from_numpy(num_points).to(self.device),
                t.from_numpy(coords).to(self.device),
            )
        return [o.cpu().numpy() for o in out]

    def sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()


class OrtBackend:
    name = "ort"

    def __init__(self, onnx_path: str, device: str = "cuda", threads: int = 4):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]
        if device.startswith("cuda"):
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()  # CUDA/cuDNN from the nvidia-* pip wheels
            providers = [("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0}), "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
        self.providers = self.sess.get_providers()

    def __call__(self, voxels, num_points, coords):
        return self.sess.run(OUTPUT_NAMES, {"voxels": voxels, "num_points": num_points, "coords": coords})

    def sync(self):
        pass


class TrtBackend:
    name = "trt"

    def __init__(self, engine_path: str):
        import tensorrt as trt
        import torch

        self.trt = trt
        self.torch = torch
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self._dtype = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64}

    def __call__(self, voxels, num_points, coords):
        torch = self.torch
        ins = {
            "voxels": torch.from_numpy(voxels).cuda(non_blocking=False),
            "num_points": torch.from_numpy(num_points).cuda(),
            "coords": torch.from_numpy(coords).cuda(),
        }
        for k, v in ins.items():
            self.ctx.set_input_shape(k, tuple(v.shape))
            self.ctx.set_tensor_address(k, v.data_ptr())
        outs = {}
        for k in OUTPUT_NAMES:
            shape = tuple(self.ctx.get_tensor_shape(k))
            dt = self._dtype[self.engine.get_tensor_dtype(k)]
            outs[k] = torch.empty(shape, dtype=dt, device="cuda")
            self.ctx.set_tensor_address(k, outs[k].data_ptr())
        torch.cuda.current_stream().synchronize()
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return [outs[k].float().cpu().numpy() if k != "dir_labels" else outs[k].cpu().numpy() for k in OUTPUT_NAMES]

    def sync(self):
        self.torch.cuda.synchronize()


def make_backend(kind: str, cfg, *, checkpoint=None, onnx=None, engine=None, device="cuda"):
    if kind == "torch":
        return TorchBackend(cfg, checkpoint, device=device)
    if kind == "ort":
        return OrtBackend(onnx, device=device)
    if kind == "trt":
        return TrtBackend(engine)
    raise ValueError(kind)


class LidarDetector:
    def __init__(self, cfg, backend, crop_to_camera: bool = True):
        self.cfg = cfg
        self.backend = backend
        self.crop_to_camera = crop_to_camera
        self.last_timing: dict[str, float] = {}

    def preprocess(self, points: np.ndarray, calib: KittiCalib | None):
        if self.crop_to_camera and calib is not None:
            points = points[fov_mask(points, calib)]
        v, c, n = voxelize(points, self.cfg.voxel_size, self.cfg.pc_range, self.cfg.max_points, self.cfg.max_voxels)
        return v, n.astype(np.int32), c.astype(np.int32)

    def __call__(self, points: np.ndarray, calib: KittiCalib | None) -> Detections3D:
        t0 = time.perf_counter()
        v, n, c = self.preprocess(points, calib)
        t1 = time.perf_counter()
        if len(v) == 0:
            self.last_timing = {"pre_ms": (t1 - t0) * 1e3, "net_ms": 0.0, "post_ms": 0.0, "pillars": 0}
            return Detections3D.empty(self.cfg.class_names)
        boxes, scores, dirs = self.backend(v, n, c)
        t2 = time.perf_counter()
        det = postprocess(boxes, scores, dirs, self.cfg)
        t3 = time.perf_counter()
        self.last_timing = {"pre_ms": (t1 - t0) * 1e3, "net_ms": (t2 - t1) * 1e3, "post_ms": (t3 - t2) * 1e3, "pillars": int(len(v))}
        return det
