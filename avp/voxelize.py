"""Hard pillar voxelization (numpy reference + optional C++ kernel).

Semantics follow mmcv's ``Voxelization`` used to train the pretrained
PointPillars weights: pillars are created in order of first point appearance,
a pillar keeps at most ``max_points`` points (later ones are dropped), and at
most ``max_voxels`` pillars are created.

This step runs on the CPU in every deployment backend: it produces a variable
number of pillars, which is awkward to express in ONNX/TensorRT, and is cheap
compared to the network.
"""

from __future__ import annotations

import numpy as np

from .box_ops import HAVE_CPP, _ops


def voxelize_np(points: np.ndarray, voxel_size, pc_range, max_points: int, max_voxels: int):
    pts = np.ascontiguousarray(points, dtype=np.float32)
    vs = np.asarray(voxel_size, dtype=np.float32)
    lo = np.asarray(pc_range[:3], dtype=np.float32)
    grid = np.round(
        (np.asarray(pc_range[3:], dtype=np.float64) - np.asarray(pc_range[:3], dtype=np.float64)) / np.asarray(voxel_size, dtype=np.float64)
    ).astype(np.int64)
    c = np.floor((pts[:, :3] - lo) / vs).astype(np.int64)
    ok = np.all((c >= 0) & (c < grid), axis=1)
    idx = np.nonzero(ok)[0]
    c = c[ok]
    keys = (c[:, 2] * grid[1] + c[:, 1]) * grid[0] + c[:, 0]
    if len(keys) == 0:
        C = pts.shape[1]
        return np.zeros((0, max_points, C), np.float32), np.zeros((0, 3), np.int32), np.zeros(0, np.int32)
    uniq, first, inv = np.unique(keys, return_index=True, return_inverse=True)
    # voxel id = rank of first appearance
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    vid = rank[inv]
    keep_v = vid < max_voxels
    # position of each point inside its voxel (stable order)
    srt = np.argsort(vid, kind="stable")
    vid_s = vid[srt]
    starts = np.r_[0, np.nonzero(np.diff(vid_s))[0] + 1]
    pos_s = np.arange(len(vid_s)) - np.repeat(starts, np.diff(np.r_[starts, len(vid_s)]))
    pos = np.empty_like(pos_s)
    pos[srt] = pos_s
    sel = keep_v & (pos < max_points)
    nv = int(min(len(uniq), max_voxels))
    C = pts.shape[1]
    voxels = np.zeros((nv, max_points, C), dtype=np.float32)
    voxels[vid[sel], pos[sel]] = pts[idx[sel]]
    counts = np.bincount(vid[sel], minlength=nv).astype(np.int32)
    coords = np.zeros((nv, 3), dtype=np.int32)
    coords[vid[keep_v]] = c[keep_v][:, [2, 1, 0]]
    return voxels, coords, counts


def voxelize(points: np.ndarray, voxel_size, pc_range, max_points: int = 32, max_voxels: int = 40000, use_cpp: bool | None = None):
    """Returns ``(voxels [V, max_points, C], coords [V, 3] as (z, y, x), num_points [V])``."""
    if use_cpp is None:
        use_cpp = HAVE_CPP
    if use_cpp:
        if not HAVE_CPP:
            raise RuntimeError("C++ extension avp._ops is not built")
        v, co, n = _ops.voxelize(
            np.ascontiguousarray(points, dtype=np.float32), list(map(float, voxel_size)), list(map(float, pc_range)), int(max_points), int(max_voxels)
        )
        return v, co, n
    return voxelize_np(points, voxel_size, pc_range, max_points, max_voxels)
