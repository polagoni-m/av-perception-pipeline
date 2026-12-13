#!/usr/bin/env python3
"""Export PointPillarsNet (pillars -> decoded top-K candidates) to ONNX.

Exported:   PFN (point decoration + linear/BN/ReLU/max), BEV scatter, SECOND
            backbone, SECOND-FPN neck, anchor head, sigmoid, top-K, box decoding.
Not exported (stays on the CPU in numpy/C++): camera-FOV crop, pillar
            voxelization, per-class rotated NMS, heading fix.

``--random-init`` exports an untrained network with the same graph; CI uses
it because the pretrained weights are not redistributed with the repo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.config import expand, load_config  # noqa: E402
from avp.detector3d import INPUT_NAMES, OUTPUT_NAMES  # noqa: E402
from avp.pointpillars import PointPillarsNet, load_mmdet3d_checkpoint  # noqa: E402
from avp.pointpillars_cfg import model_config  # noqa: E402
from avp.voxelize import voxelize  # noqa: E402


def synthetic_points(n: int = 20000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = np.zeros((n, 4), np.float32)
    pts[:, 0] = rng.uniform(0, 69, n)
    pts[:, 1] = rng.uniform(-39, 39, n)
    pts[:, 2] = rng.uniform(-2.5, 0.5, n)
    pts[:, 3] = rng.uniform(0, 1, n)
    return pts


def export(model: PointPillarsNet, out: Path, opset: int, sample_points: np.ndarray) -> None:
    c = model.cfg
    v, co, n = voxelize(sample_points, c.voxel_size, c.pc_range, c.max_points, c.max_voxels)
    args = (torch.from_numpy(v), torch.from_numpy(n.astype(np.int32)), torch.from_numpy(co.astype(np.int32)))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model.eval().cpu(),
        args,
        str(out),
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        dynamic_axes={k: {0: "num_pillars"} for k in INPUT_NAMES},
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    import onnx

    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    ops = sorted({nd.op_type for nd in m.graph.node})
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), ops: {', '.join(ops)}")

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    o = sess.run(OUTPUT_NAMES, {"voxels": args[0].numpy(), "num_points": args[1].numpy(), "coords": args[2].numpy()})
    with torch.inference_mode():
        t = [x.numpy() for x in model(*args)]
    print(f"ORT-CPU vs torch-CPU on the export sample: max|dboxes|={np.abs(o[0] - t[0]).max():.2e} max|dscores|={np.abs(o[1] - t[1]).max():.2e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "pipeline.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    torch.manual_seed(a.seed)
    model = PointPillarsNet(model_config(cfg))
    if not a.random_init:
        load_mmdet3d_checkpoint(model, str(expand(cfg["weights"]["pointpillars"]["path"])))
    else:
        # Random weights, but BN statistics set so activations stay in a sane range.
        for m in model.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                m.running_mean.zero_()
                m.running_var.fill_(1.0)
    out = Path(a.out) if a.out else expand(cfg["work_dir"]) / cfg["deploy"]["onnx_name"]
    export(model, out, cfg["deploy"]["opset"], synthetic_points())


if __name__ == "__main__":
    main()
