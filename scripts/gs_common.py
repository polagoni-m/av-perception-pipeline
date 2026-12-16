"""Shared helpers for the gs_* scripts (need torch; gsplat only where noted)."""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.config import expand, load_config  # noqa: E402
from avp.gs.segment import Segment, SegmentSpec  # noqa: E402

DEFAULT_CFG = REPO / "configs" / "gs_sensor_sim.yaml"


def add_common_args(ap):
    ap.add_argument("--config", default=str(DEFAULT_CFG))
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.iterations=7000")
    ap.add_argument("--segment", default=None, help="segment name (default: all segments in the config)")
    return ap


def load(args) -> dict:
    cfg = load_config(args.config, args.set)
    os.environ.setdefault("TORCH_HOME", str(expand(cfg["torch_home"])))
    return cfg


def segments(cfg: dict, name: str | None = None) -> list[Segment]:
    out = []
    for d in cfg["segments"]:
        if name and d["name"] != name:
            continue
        out.append(
            Segment(
                SegmentSpec.from_dict(d),
                expand(cfg["data_root"]),
                expand(cfg["oxts_root"]),
                downscale=int(cfg["downscale"]),
                holdout_every=int(cfg["holdout_every"]),
                moving_thresh_m=float(cfg["moving_thresh_m"]),
            )
        )
    if not out:
        raise SystemExit(f"no segment named {name!r}")
    return out


def work_dir(cfg: dict, seg: Segment) -> Path:
    p = expand(cfg["work_dir"]) / seg.spec.name
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir(cfg: dict) -> Path:
    p = REPO / cfg["results_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)) + "\n")


def env_summary() -> dict:
    import torch

    d = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__}
    try:
        import gsplat

        d["gsplat"] = gsplat.__version__
    except ImportError:
        pass
    try:
        import torchvision

        d["torchvision"] = torchvision.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        d["gpu"] = torch.cuda.get_device_name(0)
    return d


def torch_ssim(img1, img2, window: int = 11, sigma: float = 1.5):
    """SSIM of two ``[1, 3, H, W]`` tensors in [0, 1] (differentiable; training loss only)."""
    import torch
    import torch.nn.functional as F

    x = torch.arange(window, dtype=img1.dtype, device=img1.device) - window // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = (g / g.sum())[None, :]
    w = (g.T @ g)[None, None].expand(img1.shape[1], 1, window, window).contiguous()
    c = img1.shape[1]

    def f(t):
        return F.conv2d(t, w, padding=window // 2, groups=c)

    mu1, mu2 = f(img1), f(img2)
    s11 = f(img1 * img1) - mu1**2
    s22 = f(img2 * img2) - mu2**2
    s12 = f(img1 * img2) - mu1 * mu2
    c1, c2 = 0.01**2, 0.03**2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1**2 + mu2**2 + c1) * (s11 + s22 + c2))
    return m.mean()
