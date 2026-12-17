#!/usr/bin/env python3
"""Build TensorRT engines (FP32, FP16, INT8, INT8-mixed) from the exported ONNX model.

``int8``       every layer TensorRT can quantise runs in INT8 (FP16 fallback elsewhere).
``int8mixed``  the pillar feature net and the detection head are pinned to FP16;
               only the 2D backbone and neck run in INT8.

INT8 uses post-training calibration on frames from the *tune* split only; the
test split is never seen during calibration. The calibrator is set by
``deploy.int8_calibrator``: ``minmax`` (IInt8MinMaxCalibrator, the default) or
``entropy`` (IInt8EntropyCalibrator2). MinMax was chosen because entropy
calibration collapsed Cyclist AP on the tune split (results/history/).
Under dynamic shapes TensorRT calibrates at the optimisation profile's OPT
shape, so calibration batches are padded or truncated to ``trt_opt_pillars``
pillars. Padding pillars have zero points; they all land in BEV cell (0, 0),
which is outside the camera view.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.config import load_config  # noqa: E402
from avp.detector3d import LidarDetector  # noqa: E402
from avp.pointpillars_cfg import model_config  # noqa: E402
from avp.runner import dataset, engine_path, onnx_path  # noqa: E402


def pad_pillars(v, n, c, P):
    k = len(v)
    if k >= P:
        return v[:P], n[:P], c[:P]
    vp = np.zeros((P, *v.shape[1:]), v.dtype)
    vp[:k] = v
    npad = np.zeros(P, n.dtype)
    npad[:k] = n
    cp = np.zeros((P, 3), c.dtype)
    cp[:k] = c
    return vp, npad, cp


def calibration_batches(cfg, P: int, count: int):
    ds = dataset(cfg, "tune")
    det = LidarDetector(model_config(cfg), backend=None)
    idx = np.linspace(0, len(ds) - 1, min(count, len(ds))).astype(int)
    for i in idx:
        fr = ds[int(i)]
        v, n, c = det.preprocess(fr.points(), fr.calib)
        yield pad_pillars(v, n, c, P)


def pin_fp16(network, scopes) -> int:
    """Force FP16 compute/output for float layers whose name lies in one of ``scopes``."""
    import tensorrt as trt

    kinds = {
        trt.LayerType.CONVOLUTION,
        trt.LayerType.DECONVOLUTION,
        trt.LayerType.MATRIX_MULTIPLY,
        trt.LayerType.SCALE,
        trt.LayerType.ACTIVATION,
        trt.LayerType.REDUCE,
        trt.LayerType.ELEMENTWISE,
    }
    n = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.type not in kinds or not any(s in layer.name for s in scopes):
            continue
        outs = [layer.get_output(j) for j in range(layer.num_outputs)]
        if any(o.dtype != trt.float32 for o in outs):
            continue
        layer.precision = trt.float16
        for j in range(layer.num_outputs):
            layer.set_output_type(j, trt.float16)
        n += 1
    return n


def tune_check(cfg: dict, precisions: list[str]) -> None:
    """AP of the INT8 engines vs PyTorch FP32 on the *tune* split (used to pick the INT8 recipe)."""
    from avp.eval.pipeline_eval import fmt, frames_gt, lidar_eval_dets, pick, run_eval
    from avp.runner import run_lidar

    frames, gts = frames_gt(dataset(cfg, "tune"))
    spec = (("Car", 0.7), ("Pedestrian", 0.5), ("Cyclist", 0.5))
    lines = [
        "# INT8 recipe check on the tune split (not the test split)",
        "",
        "| Variant | Car 3D moderate | Car BEV moderate | Pedestrian 3D moderate | Cyclist 3D moderate |",
        "|---|---|---|---|---|",
    ]
    for name, (b, p) in [("torch-fp32", ("torch", "fp32"))] + [(f"trt-{q}", ("trt", q)) for q in precisions]:
        rows = run_eval(gts, lidar_eval_dets(frames, run_lidar(cfg, "tune", b, p, use_cache=False)["dets"]), spec)
        lines.append(
            f"| {name} | {fmt(pick(rows, 'Car', '3d', 0.7))} | {fmt(pick(rows, 'Car', 'bev', 0.7))} | "
            f"{fmt(pick(rows, 'Pedestrian', '3d', 0.5))} | {fmt(pick(rows, 'Cyclist', '3d', 0.5))} |"
        )
    out = REPO / cfg["results_dir"] / "int8_tune_check.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def build(cfg: dict, precision: str) -> Path:
    import tensorrt as trt
    import torch

    d = cfg["deploy"]
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path(cfg).read_bytes()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(d["workspace_gb"] * (1 << 30)))
    mp = cfg["model"]["max_points"]
    prof = builder.create_optimization_profile()
    shapes = {
        "voxels": lambda p: (p, mp, 4),
        "num_points": lambda p: (p,),
        "coords": lambda p: (p, 3),
    }
    for name, f in shapes.items():
        prof.set_shape(name, f(d["trt_min_pillars"]), f(d["trt_opt_pillars"]), f(d["trt_max_pillars"]))
    config.add_optimization_profile(prof)

    if precision == "int8mixed":
        pinned = pin_fp16(network, d["int8mixed_fp16_scopes"])
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        print(f"int8mixed: {pinned} layers pinned to FP16 (scopes {d['int8mixed_fp16_scopes']})")

    calib = None
    if precision == "fp32":
        config.clear_flag(trt.BuilderFlag.TF32)  # strict FP32, comparable to the PyTorch baseline
    if precision in ("fp16", "int8", "int8mixed"):
        config.set_flag(trt.BuilderFlag.FP16)
    if precision in ("int8", "int8mixed"):
        config.set_flag(trt.BuilderFlag.INT8)
        P = d["trt_opt_pillars"]
        cprof = builder.create_optimization_profile()
        for name, f in shapes.items():
            cprof.set_shape(name, f(P), f(P), f(P))
        config.set_calibration_profile(cprof)
        cache = engine_path(cfg, precision).with_suffix(".calib")

        base = {"entropy": trt.IInt8EntropyCalibrator2, "minmax": trt.IInt8MinMaxCalibrator}[d["int8_calibrator"]]

        class Calib(base):
            def __init__(self):
                super().__init__()
                self.it = iter(calibration_batches(cfg, P, d["int8_calib_frames"]))
                self.bufs = {}
                self.n = 0

            def get_batch_size(self):
                return 1

            def get_batch(self, names):
                try:
                    v, n, c = next(self.it)
                except StopIteration:
                    return None
                self.n += 1
                self.bufs = {
                    "voxels": torch.from_numpy(v).cuda(),
                    "num_points": torch.from_numpy(n).cuda(),
                    "coords": torch.from_numpy(c).cuda(),
                }
                return [int(self.bufs[nm].data_ptr()) for nm in names]

            def read_calibration_cache(self):
                return None

            def write_calibration_cache(self, data):
                cache.write_bytes(bytes(data))

        calib = Calib()
        config.int8_calibrator = calib
    t = time.time()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise SystemExit(f"engine build failed for {precision}")
    out = engine_path(cfg, precision)
    out.write_bytes(bytes(blob))
    extra = f", {d['int8_calibrator']} calibration on {calib.n} tune frames" if calib else ""
    print(f"built {out.name} in {time.time() - t:.0f} s ({out.stat().st_size / 1e6:.1f} MB){extra}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "pipeline.yaml"))
    ap.add_argument("--precision", nargs="+", default=["fp32", "fp16", "int8", "int8mixed"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    for p in a.precision:
        build(cfg, p)
    q = [p for p in a.precision if p.startswith("int8")]
    if q:
        tune_check(cfg, q)


if __name__ == "__main__":
    main()
