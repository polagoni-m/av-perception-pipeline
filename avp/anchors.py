"""Anchor grid and box decoding for the PointPillars head (numpy, no torch).

Reproduces mmdet3d's ``AlignedAnchor3DRangeGenerator`` (``align_corner=False``)
and ``DeltaXYZWLHRBBoxCoder.decode`` so the pretrained head can be decoded
without mmdet3d installed.
"""

from __future__ import annotations

import numpy as np


def generate_anchors(feature_size, ranges, sizes, rotations) -> np.ndarray:
    """Anchors with shape ``[H * W * num_sizes * num_rots, 7]``.

    Ordering matches the head's ``(H, W, A)`` channel layout, where the anchor
    index ``a = size_idx * num_rots + rot_idx``.

    Args:
        feature_size: ``(H, W)`` of the head's feature map.
        ranges: one ``[x0, y0, z0, x1, y1, z1]`` per size (anchors are placed at z0).
        sizes: ``[dx, dy, dz]`` per anchor size.
        rotations: yaw angles.
    """
    H, W = feature_size
    per_range = []
    for rng, size in zip(ranges, sizes):
        rng = np.asarray(rng, dtype=np.float32)
        ys = np.linspace(rng[1], rng[4], H + 1, dtype=np.float32)
        xs = np.linspace(rng[0], rng[3], W + 1, dtype=np.float32)
        ys = (ys + (ys[1] - ys[0]) / 2)[:H]
        xs = (xs + (xs[1] - xs[0]) / 2)[:W]
        z = rng[2]
        yy, xx = np.meshgrid(ys, xs, indexing="ij")  # [H, W]
        rots = np.asarray(rotations, dtype=np.float32)
        a = np.zeros((H, W, len(rots), 7), dtype=np.float32)
        a[..., 0] = xx[..., None]
        a[..., 1] = yy[..., None]
        a[..., 2] = z
        a[..., 3:6] = np.asarray(size, dtype=np.float32)
        a[..., 6] = rots
        per_range.append(a)
    anchors = np.stack(per_range, axis=2)  # [H, W, S, R, 7]
    return anchors.reshape(-1, 7)


def decode_boxes(anchors: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    """Inverse of the SECOND/PointPillars residual box encoding."""
    xa, ya, za, wa, la, ha, ra = np.split(anchors.astype(np.float32), 7, axis=-1)
    xt, yt, zt, wt, lt, ht, rt = np.split(deltas.astype(np.float32), 7, axis=-1)
    za = za + ha / 2
    diag = np.sqrt(la**2 + wa**2)
    xg = xt * diag + xa
    yg = yt * diag + ya
    zg = zt * ha + za
    lg = np.exp(lt) * la
    wg = np.exp(wt) * wa
    hg = np.exp(ht) * ha
    rg = rt + ra
    zg = zg - hg / 2
    return np.concatenate([xg, yg, zg, wg, lg, hg, rg], axis=-1)
