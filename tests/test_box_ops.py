import numpy as np
import pytest

from avp import box_ops
from avp.box_ops import bev_iou_py, iou3d_py, nms_bev_py
from avp.voxelize import voxelize, voxelize_np

needs_cpp = pytest.mark.skipif(not box_ops.HAVE_CPP, reason="C++ extension not built")


@pytest.mark.parametrize("fn", [bev_iou_py, box_ops.bev_iou])
def test_bev_iou_known_cases(fn):
    a = np.array([[0, 0, 2, 2, 0]], float)
    cases = np.array(
        [
            [0, 0, 2, 2, 0],  # identical -> 1
            [1, 0, 2, 2, 0],  # half overlap -> 2 / 6
            [5, 5, 2, 2, 0],  # disjoint -> 0
            [0, 0, 2, 2, np.pi / 4],  # 45 deg: octagon area 8(sqrt2-1), IoU = A / (8 - A)
            [0, 0, 2, 2, np.pi / 2],  # square rotated 90 deg -> 1
        ],
        float,
    )
    oct_area = 8 * (np.sqrt(2) - 1)
    expected = [1.0, 2 / 6, 0.0, oct_area / (8 - oct_area), 1.0]
    np.testing.assert_allclose(fn(a, cases)[0], expected, atol=1e-9)


@pytest.mark.parametrize("fn", [iou3d_py, box_ops.iou3d])
def test_iou3d_known_cases(fn):
    a = np.array([[0, 0, 0, 2, 2, 2, 0]], float)
    b = np.array([[0, 0, 1, 2, 2, 2, 0], [0, 0, 2, 2, 2, 2, 0], [1, 0, 0, 2, 2, 2, 0]], float)
    np.testing.assert_allclose(fn(a, b)[0], [4 / 12, 0.0, 4 / 12], atol=1e-9)


@needs_cpp
def test_cpp_matches_python_reference():
    rng = np.random.default_rng(0)
    a = np.column_stack([rng.uniform(-5, 5, (40, 2)), rng.uniform(0.5, 4, (40, 2)), rng.uniform(-np.pi, np.pi, 40)])
    b = np.column_stack([rng.uniform(-5, 5, (30, 2)), rng.uniform(0.5, 4, (30, 2)), rng.uniform(-np.pi, np.pi, 30)])
    np.testing.assert_allclose(box_ops._ops.bev_iou(a, b), bev_iou_py(a, b), atol=1e-9)
    a7 = np.column_stack([a[:, :2], rng.uniform(-1, 1, 40), a[:, 2:4], rng.uniform(0.5, 2, 40), a[:, 4]])
    b7 = np.column_stack([b[:, :2], rng.uniform(-1, 1, 30), b[:, 2:4], rng.uniform(0.5, 2, 30), b[:, 4]])
    np.testing.assert_allclose(box_ops._ops.iou3d(a7, b7), iou3d_py(a7, b7), atol=1e-9)
    s = rng.uniform(size=40)
    np.testing.assert_array_equal(box_ops._ops.nms_bev(a, s, 0.1), nms_bev_py(a, s, 0.1))


def test_nms_suppresses_overlaps():
    boxes = np.array([[0, 0, 4, 2, 0], [0.2, 0, 4, 2, 0.05], [10, 0, 4, 2, 0], [10.1, 0.1, 4, 2, 0]], float)
    scores = np.array([0.9, 0.95, 0.5, 0.4])
    keep = box_ops.nms_bev(boxes, scores, 0.5)
    assert keep.tolist() == [1, 2]


def _vox_points():
    rng = np.random.default_rng(3)
    pts = rng.uniform([-2, -42, -4, 0], [72, 42, 2, 1], size=(30000, 4)).astype(np.float32)
    # a dense cluster to exercise the per-pillar cap
    pts[:500, :3] = [10.05, 0.05, -1.0]
    return pts


def test_voxelize_semantics():
    pts = _vox_points()
    vs, rng_ = [0.16, 0.16, 4], [0, -39.68, -3, 69.12, 39.68, 1]
    v, c, n = voxelize_np(pts, vs, rng_, 32, 40000)
    assert v.shape[1:] == (32, 4) and c.shape[1] == 3
    assert n.max() == 32 and n.min() >= 1
    # first pillar is the one of the first in-range point (the dense cluster)
    assert c[0].tolist() == [0, int((0.05 + 39.68) / 0.16), int(10.05 / 0.16)]
    # every stored point lies inside its pillar
    for k in range(0, len(v), 997):
        p = v[k, : n[k]]
        np.testing.assert_array_equal(np.floor((p[:, 0] - 0) / np.float32(0.16)).astype(int), c[k, 2])
    # pillar cap respected
    v2, _, n2 = voxelize_np(pts, vs, rng_, 32, 100)
    assert len(v2) == 100 and np.array_equal(n2, n[:100])


@needs_cpp
def test_voxelize_cpp_matches_numpy():
    pts = _vox_points()
    args = ([0.16, 0.16, 4], [0, -39.68, -3, 69.12, 39.68, 1], 32, 12000)
    a = voxelize(pts, *args, use_cpp=True)
    b = voxelize(pts, *args, use_cpp=False)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
