"""3D box geometry in the LiDAR frame.

Box convention (same as the KITTI raw tracklets and mmdet3d ``LiDARInstance3DBoxes``)::

    [x, y, z_bottom, dx, dy, dz, yaw]

``(x, y, z_bottom)`` is the centre of the bottom face, ``dx`` is the length along
the heading, ``dy`` the width and ``dz`` the height. ``yaw`` is a right-handed
rotation about +z measured from +x, so at ``yaw = 0`` the box is aligned with x.
"""

from __future__ import annotations

import numpy as np

from .calib import KittiCalib

# Corner order: bottom face counter-clockwise starting at (+dx/2, +dy/2), then the top face.
_UNIT_CORNERS = np.array(
    [
        [0.5, 0.5, 0.0],
        [-0.5, 0.5, 0.0],
        [-0.5, -0.5, 0.0],
        [0.5, -0.5, 0.0],
        [0.5, 0.5, 1.0],
        [-0.5, 0.5, 1.0],
        [-0.5, -0.5, 1.0],
        [0.5, -0.5, 1.0],
    ]
)

# The 12 edges of the wireframe used for drawing.
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def limit_period(val, offset: float = 0.5, period: float = np.pi):
    """Wrap ``val`` into ``[-offset * period, (1 - offset) * period)``."""
    return val - np.floor(val / period + offset) * period


def box_corners(boxes: np.ndarray) -> np.ndarray:
    """Return the 8 corners of each box, shape ``[N, 8, 3]``."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    corners = _UNIT_CORNERS[None] * boxes[:, None, 3:6]
    c, s = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
    x = corners[..., 0] * c[:, None] - corners[..., 1] * s[:, None]
    y = corners[..., 0] * s[:, None] + corners[..., 1] * c[:, None]
    out = np.stack([x, y, corners[..., 2]], axis=-1)
    return out + boxes[:, None, :3]


def bev_corners(boxes: np.ndarray) -> np.ndarray:
    """Four BEV corners (counter-clockwise), shape ``[N, 4, 2]``."""
    return box_corners(boxes)[:, :4, :2]


def points_in_boxes(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Boolean mask ``[N_points, N_boxes]``: point inside the (closed) box."""
    pts = np.asarray(points, dtype=np.float64)[:, :3]
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    if len(boxes) == 0:
        return np.zeros((len(pts), 0), dtype=bool)
    rel = pts[:, None, :] - boxes[None, :, :3]
    c, s = np.cos(-boxes[:, 6]), np.sin(-boxes[:, 6])
    lx = rel[..., 0] * c - rel[..., 1] * s
    ly = rel[..., 0] * s + rel[..., 1] * c
    lz = rel[..., 2]
    return (np.abs(lx) <= boxes[:, 3] / 2) & (np.abs(ly) <= boxes[:, 4] / 2) & (lz >= 0) & (lz <= boxes[:, 5])


def project_boxes_to_image(boxes: np.ndarray, calib: KittiCalib) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project LiDAR boxes into the image.

    Returns:
        corners_uv: ``[N, 8, 2]`` pixel coordinates of the corners
        box2d: ``[N, 4]`` (x1, y1, x2, y2) hull of the corners, clipped to the image
        valid: ``[N]`` True when every corner is in front of the camera and the
            clipped 2D box has positive area
    """
    corners = box_corners(boxes)
    n = len(corners)
    if n == 0:
        return np.zeros((0, 8, 2)), np.zeros((0, 4)), np.zeros(0, dtype=bool)
    uv, depth = calib.velo_to_image(corners.reshape(-1, 3))
    uv = uv.reshape(n, 8, 2)
    depth = depth.reshape(n, 8)
    w, h = calib.image_size
    in_front = (depth > 0.1).all(axis=1)
    with np.errstate(invalid="ignore"):
        x1 = np.clip(uv[..., 0].min(axis=1), 0, w - 1)
        y1 = np.clip(uv[..., 1].min(axis=1), 0, h - 1)
        x2 = np.clip(uv[..., 0].max(axis=1), 0, w - 1)
        y2 = np.clip(uv[..., 1].max(axis=1), 0, h - 1)
    box2d = np.stack([x1, y1, x2, y2], axis=1)
    valid = in_front & (x2 > x1) & (y2 > y1)
    box2d[~valid] = 0.0
    return uv, box2d, valid


def unclipped_box2d(boxes: np.ndarray, calib: KittiCalib) -> np.ndarray:
    """2D hull of the projected corners without clipping (used for truncation ratios)."""
    corners = box_corners(boxes)
    if len(corners) == 0:
        return np.zeros((0, 4))
    uv, _ = calib.velo_to_image(corners.reshape(-1, 3))
    uv = uv.reshape(len(corners), 8, 2)
    return np.stack([uv[..., 0].min(1), uv[..., 1].min(1), uv[..., 0].max(1), uv[..., 1].max(1)], axis=1)


def iou_2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Axis-aligned IoU matrix between ``[N,4]`` and ``[M,4]`` boxes (x1, y1, x2, y2)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def points_in_frustum(points: np.ndarray, box2d, calib: KittiCalib) -> np.ndarray:
    """Mask of LiDAR points whose projection falls inside a 2D box and in front of the camera."""
    uv, depth = calib.velo_to_image(np.asarray(points)[:, :3])
    x1, y1, x2, y2 = box2d
    with np.errstate(invalid="ignore"):
        return (depth > 0.1) & (uv[:, 0] >= x1) & (uv[:, 0] <= x2) & (uv[:, 1] >= y1) & (uv[:, 1] <= y2)


def fov_mask(points: np.ndarray, calib: KittiCalib) -> np.ndarray:
    """Points that project inside the camera image (the KITTI 'reduced' point cloud)."""
    uv, depth = calib.velo_to_image(np.asarray(points)[:, :3])
    with np.errstate(invalid="ignore"):
        return calib.in_image_mask(uv, depth, min_depth=0.0)
