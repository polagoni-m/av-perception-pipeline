"""Which labelled objects move during a segment.

3D Gaussian splatting as used here assumes a static scene. An object that
moves between training frames is reconstructed as a blurred or ghosted smear
(or partly removed), so rendered views of it are wrong in a way that has
nothing to do with novel-view quality. To measure that bias, tracklet objects
are classified as moving or static from their world-frame trajectory over the
segment, and the detection gap is reported with and without them.
"""

from __future__ import annotations

import numpy as np

from ..kitti_raw import Tracklet


def tracklet_world_centres(tr: Tracklet, T_w_velo: dict[int, np.ndarray], frames) -> np.ndarray:
    """World-frame box centres of one tracklet at the given raw frame indices (rows of NaN where absent)."""
    out = np.full((len(frames), 3), np.nan)
    for k, f in enumerate(frames):
        i = int(f) - tr.first_frame
        if 0 <= i < len(tr.poses) and int(f) in T_w_velo:
            p = np.append(tr.poses[i, :3], 1.0)
            out[k] = (T_w_velo[int(f)] @ p)[:3]
    return out


def moving_flags(tracklets: list[Tracklet], T_w_velo: dict[int, np.ndarray], frames, thresh_m: float = 1.0) -> np.ndarray:
    """``[n_tracklets]`` True when the object's world centre spans more than ``thresh_m``
    (max distance between any two of its observed centres) within ``frames``.

    Tracklet annotations jitter by a few tens of centimetres, so the threshold
    is 1 m by default. Objects not seen in the segment are reported as static.
    """
    flags = np.zeros(len(tracklets), dtype=bool)
    for t, tr in enumerate(tracklets):
        c = tracklet_world_centres(tr, T_w_velo, frames)
        c = c[np.isfinite(c).all(axis=1)]
        if len(c) < 2:
            continue
        span = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1).max()
        flags[t] = span > thresh_m
    return flags


def points_in_boxes_mask(points: np.ndarray, boxes: np.ndarray, margin: float = 0.3) -> np.ndarray:
    """``[N]`` True for points inside any (enlarged) box. Boxes are ``[x, y, z_bottom, l, w, h, yaw]``."""
    pts = np.asarray(points, dtype=np.float64)[:, :3]
    mask = np.zeros(len(pts), dtype=bool)
    for b in np.asarray(boxes, dtype=np.float64).reshape(-1, 7):
        x, y, z, l, w, h, yaw = b
        d = pts - np.array([x, y, z])
        c, s = np.cos(-yaw), np.sin(-yaw)
        lx = c * d[:, 0] - s * d[:, 1]
        ly = s * d[:, 0] + c * d[:, 1]
        mask |= (np.abs(lx) <= l / 2 + margin) & (np.abs(ly) <= w / 2 + margin) & (d[:, 2] >= -margin) & (d[:, 2] <= h + margin)
    return mask
