"""Rotated IoU and NMS.

Uses the compiled C++ kernels in ``avp._ops`` when available and falls back to
pure-Python reference implementations otherwise (slow, but dependency-free).
Set ``AVP_DISABLE_CPP=1`` to force the fallback.
"""

from __future__ import annotations

import os

import numpy as np

try:  # pragma: no cover - depends on build
    if os.environ.get("AVP_DISABLE_CPP") == "1":
        raise ImportError
    from . import _ops  # type: ignore[attr-defined]

    HAVE_CPP = True
except ImportError:  # pragma: no cover - depends on build
    _ops = None
    HAVE_CPP = False


def _corners_bev(b: np.ndarray) -> np.ndarray:
    x, y, dx, dy, yaw = b
    c, s = np.cos(yaw), np.sin(yaw)
    lx = np.array([dx, -dx, -dx, dx]) / 2
    ly = np.array([dy, dy, -dy, -dy]) / 2
    return np.stack([x + lx * c - ly * s, y + lx * s + ly * c], axis=1)


def _poly_area(p: list) -> float:
    if len(p) < 3:
        return 0.0
    a = 0.0
    for i in range(len(p)):
        x1, y1 = p[i]
        x2, y2 = p[(i + 1) % len(p)]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2


def _clip(subject: list, clip: np.ndarray) -> list:
    """Sutherland-Hodgman clipping of a convex polygon by a convex CCW polygon."""
    out = list(subject)
    for e in range(4):
        if not out:
            break
        c0, c1 = clip[e], clip[(e + 1) % 4]
        inp, out = out, []

        def side(p, c0=c0, c1=c1):
            return (c1[0] - c0[0]) * (p[1] - c0[1]) - (c1[1] - c0[1]) * (p[0] - c0[0])

        for i in range(len(inp)):
            cur, prev = inp[i], inp[i - 1]
            dc, dp = side(cur), side(prev)
            if dc >= 0:
                if dp < 0:
                    t = dp / (dp - dc)
                    out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
                out.append(cur)
            elif dp >= 0:
                t = dp / (dp - dc)
                out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
    return out


def bev_intersection_py(a: np.ndarray, b: np.ndarray) -> float:
    ca, cb = _corners_bev(a), _corners_bev(b)
    return _poly_area(_clip([tuple(p) for p in ca], cb))


def bev_iou_py(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 5)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 5)
    out = np.zeros((len(a), len(b)))
    for i in range(len(a)):
        for j in range(len(b)):
            ra = 0.5 * np.hypot(a[i, 2], a[i, 3])
            rb = 0.5 * np.hypot(b[j, 2], b[j, 3])
            if np.hypot(a[i, 0] - b[j, 0], a[i, 1] - b[j, 1]) > ra + rb:
                continue
            inter = bev_intersection_py(a[i], b[j])
            union = a[i, 2] * a[i, 3] + b[j, 2] * b[j, 3] - inter
            out[i, j] = inter / union if union > 0 else 0.0
    return out


def iou3d_py(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 7)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 7)
    out = np.zeros((len(a), len(b)))
    for i in range(len(a)):
        for j in range(len(b)):
            zo = min(a[i, 2] + a[i, 5], b[j, 2] + b[j, 5]) - max(a[i, 2], b[j, 2])
            if zo <= 0:
                continue
            inter = bev_intersection_py(a[i, [0, 1, 3, 4, 6]], b[j, [0, 1, 3, 4, 6]]) * zo
            union = np.prod(a[i, 3:6]) + np.prod(b[j, 3:6]) - inter
            out[i, j] = inter / union if union > 0 else 0.0
    return out


def nms_bev_py(boxes: np.ndarray, scores: np.ndarray, thr: float) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    order = np.argsort(-np.asarray(scores), kind="stable")
    removed = np.zeros(len(boxes), dtype=bool)
    keep = []
    for k, i in enumerate(order):
        if removed[i]:
            continue
        keep.append(i)
        rest = order[k + 1 :]
        rest = rest[~removed[rest]]
        if len(rest):
            ious = bev_iou_py(boxes[i : i + 1], boxes[rest])[0]
            removed[rest[ious > thr]] = True
    return np.array(keep, dtype=np.int64)


# --- public dispatchers ----------------------------------------------------------


def boxes_to_bev(boxes7: np.ndarray) -> np.ndarray:
    """[x, y, z, dx, dy, dz, yaw] -> [x, y, dx, dy, yaw]."""
    return np.asarray(boxes7, dtype=np.float64).reshape(-1, 7)[:, [0, 1, 3, 4, 6]]


def bev_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1, 5))
    b = np.ascontiguousarray(np.asarray(b, dtype=np.float64).reshape(-1, 5))
    if HAVE_CPP:
        return _ops.bev_iou(a, b)
    return bev_iou_py(a, b)


def iou3d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1, 7))
    b = np.ascontiguousarray(np.asarray(b, dtype=np.float64).reshape(-1, 7))
    if HAVE_CPP:
        return _ops.iou3d(a, b)
    return iou3d_py(a, b)


def nms_bev(boxes: np.ndarray, scores: np.ndarray, thr: float) -> np.ndarray:
    boxes = np.ascontiguousarray(np.asarray(boxes, dtype=np.float64).reshape(-1, 5))
    scores = np.ascontiguousarray(np.asarray(scores, dtype=np.float64).reshape(-1))
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)
    if HAVE_CPP:
        return _ops.nms_bev(boxes, scores, float(thr))
    return nms_bev_py(boxes, scores, thr)
