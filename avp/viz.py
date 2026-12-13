"""Drawing helpers (numpy + Pillow only, so the ROS node can use them too)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .calib import KittiCalib
from .geometry import BOX_EDGES, fov_mask, project_boxes_to_image

CLASS_COLOURS = {"Car": (0, 200, 255), "Pedestrian": (255, 80, 80), "Cyclist": (255, 220, 0)}
STATUS_COLOURS = {"matched": (0, 230, 0), "missed": (255, 60, 60), "unjudged": (255, 200, 0)}


def jet(x: np.ndarray) -> np.ndarray:
    """Classic 'jet' colormap; x in [0, 1] -> uint8 RGB (0 = dark blue, 1 = dark red)."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0, 1)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def draw_lidar_depth(image: np.ndarray, points: np.ndarray, calib: KittiCalib, max_depth: float = 60.0, radius: int = 1) -> np.ndarray:
    """Overlay LiDAR points on the image, coloured by depth (near = red, far = blue)."""
    img = image.copy()
    pts = points[fov_mask(points, calib)]
    uv, depth = calib.velo_to_image(pts[:, :3])
    order = np.argsort(-depth)  # draw far first
    uv, depth = uv[order], depth[order]
    col = jet(1.0 - np.clip(depth / max_depth, 0, 1))
    h, w = img.shape[:2]
    u = np.round(uv[:, 0]).astype(int)
    v = np.round(uv[:, 1]).astype(int)
    for du in range(-radius, radius + 1):
        for dv in range(-radius, radius + 1):
            uu, vv = u + du, v + dv
            ok = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            img[vv[ok], uu[ok]] = col[ok]
    return img


def draw_boxes_3d(image: np.ndarray, boxes: np.ndarray, calib: KittiCalib, colours, labels=None, width: int = 2) -> np.ndarray:
    pil = Image.fromarray(image)
    d = ImageDraw.Draw(pil)
    uv, _, valid = project_boxes_to_image(boxes, calib)
    for k in range(len(boxes)):
        if not valid[k]:
            continue
        colour = colours[k] if isinstance(colours, list | tuple) and len(colours) == len(boxes) and isinstance(colours[0], tuple) else colours
        for i, j in BOX_EDGES:
            d.line([tuple(uv[k, i]), tuple(uv[k, j])], fill=colour, width=width)
        # heading: front face cross
        d.line([tuple(uv[k, 0]), tuple(uv[k, 7])], fill=colour, width=1)
        d.line([tuple(uv[k, 3]), tuple(uv[k, 4])], fill=colour, width=1)
        if labels is not None:
            x, y = uv[k, :, 0].min(), uv[k, :, 1].min()
            d.text((max(x, 0), max(y - 11, 0)), labels[k], fill=colour)
    return np.asarray(pil)


def draw_boxes_2d(image: np.ndarray, boxes: np.ndarray, colour=(255, 255, 255), labels=None, width: int = 1) -> np.ndarray:
    pil = Image.fromarray(image)
    d = ImageDraw.Draw(pil)
    for k, b in enumerate(boxes):
        d.rectangle([float(b[0]), float(b[1]), float(b[2]), float(b[3])], outline=colour, width=width)
        if labels is not None:
            d.text((float(b[0]), float(b[3]) + 1), labels[k], fill=colour)
    return np.asarray(pil)


def bev_image(points: np.ndarray, gt_boxes=None, det_boxes=None, det_colours=None, x_range=(0, 70), y_range=(-35, 35), res: float = 0.1) -> np.ndarray:
    """Top-down raster: points in grey, ground truth in white, detections in colour. x forward is up."""
    from .geometry import bev_corners

    H = int((x_range[1] - x_range[0]) / res)
    W = int((y_range[1] - y_range[0]) / res)
    img = np.zeros((H, W, 3), np.uint8)

    def to_px(x, y):
        r = (x_range[1] - x) / res
        c = (y_range[1] - y) / res
        return c, r

    m = (points[:, 0] > x_range[0]) & (points[:, 0] < x_range[1]) & (points[:, 1] > y_range[0]) & (points[:, 1] < y_range[1])
    c, r = to_px(points[m, 0], points[m, 1])
    img[r.astype(int).clip(0, H - 1), c.astype(int).clip(0, W - 1)] = (150, 150, 150)
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    for boxes, colours, w in ((gt_boxes, (255, 255, 255), 1), (det_boxes, det_colours, 2)):
        if boxes is None or len(boxes) == 0:
            continue
        cs = bev_corners(boxes)
        for k, poly in enumerate(cs):
            col = colours[k] if isinstance(colours, list) else colours
            pts = [to_px(px, py) for px, py in poly]
            d.line(pts + [pts[0]], fill=col, width=w)
            fx, fy = (poly[0] + poly[3]) / 2
            cx, cy = poly.mean(axis=0)
            d.line([to_px(cx, cy), to_px(fx, fy)], fill=col, width=w)
    return np.asarray(pil)
