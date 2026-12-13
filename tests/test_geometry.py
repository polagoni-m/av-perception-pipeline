import numpy as np
import pytest
from conftest import R_VELO_TO_CAM, synthetic_calib

from avp.calib import KittiCalib, invert_rigid, make_rigid
from avp.geometry import box_corners, fov_mask, iou_2d, limit_period, points_in_boxes, points_in_frustum, project_boxes_to_image


def test_projection_of_known_points(calib):
    # straight ahead -> principal point; 1 m left at 10 m -> 70 px left of cx; 1 m up -> 70 px up
    pts = np.array([[10.0, 0.0, 0.0], [10.0, 1.0, 0.0], [10.0, 0.0, 1.0], [20.0, -2.0, 0.5]])
    uv, depth = calib.velo_to_image(pts)
    np.testing.assert_allclose(uv[0], [600, 180])
    np.testing.assert_allclose(uv[1], [530, 180])
    np.testing.assert_allclose(uv[2], [600, 110])
    np.testing.assert_allclose(uv[3], [600 + 700 * 2 / 20, 180 - 700 * 0.5 / 20])
    np.testing.assert_allclose(depth, [10, 10, 10, 20])


def test_points_behind_camera_are_masked(calib):
    pts = np.array([[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 50.0, 0.0]])
    uv, depth = calib.velo_to_image(pts)
    assert list(calib.in_image_mask(uv, depth)) == [False, True, False]
    assert list(fov_mask(np.hstack([pts, np.zeros((3, 1))]), calib)) == [False, True, False]


def test_rigid_inverse_and_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        R = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        T = make_rigid(R, rng.normal(size=3))
        np.testing.assert_allclose(invert_rigid(T) @ T, np.eye(4), atol=1e-12)
        R_rect = make_rigid(R, np.zeros(3))
        c = KittiCalib(P=np.hstack([np.eye(3), np.zeros((3, 1))]), R_rect=R_rect, T_velo_to_cam=T, image_size=(100, 100))
        pts = rng.normal(size=(50, 3)) * 10
        np.testing.assert_allclose(c.rect_to_velo(c.velo_to_rect(pts)), pts, atol=1e-9)


def test_baseline_extrinsic_matches_projection():
    # Camera 2 style: P carries a baseline; [K|0] @ T_velo_to_camera must equal P @ T_velo_to_rect.
    c = synthetic_calib(baseline=0.06, t=(0.1, -0.2, 0.3))
    lhs = c.P @ c.T_velo_to_rect
    rhs = np.hstack([c.K, np.zeros((3, 1))]) @ c.T_velo_to_camera
    np.testing.assert_allclose(lhs, rhs, atol=1e-9)
    np.testing.assert_allclose(c.baseline_offset, [0.06, 0, 0], atol=1e-12)


def test_from_camera_info_reproduces_projection():
    c = synthetic_calib(baseline=0.06, t=(0.1, -0.2, 0.3))
    ros = KittiCalib.from_camera_info(c.P, c.T_velo_to_camera, *c.image_size)
    pts = np.random.default_rng(1).uniform([5, -5, -1], [40, 5, 2], size=(100, 3))
    np.testing.assert_allclose(ros.velo_to_image(pts)[0], c.velo_to_image(pts)[0], atol=1e-6)


def test_kitti_calib_file_parsing(tmp_path):
    (tmp_path / "calib_cam_to_cam.txt").write_text(
        "calib_time: 09-Jan-2012 13:57:47\n"
        "R_rect_00: 1 0 0 0 1 0 0 0 1\n"
        "S_rect_02: 1.242000e+03 3.750000e+02\n"
        "P_rect_02: 700 0 600 42 0 700 180 0 0 0 1 0\n"
    )
    R = R_VELO_TO_CAM.reshape(-1)
    (tmp_path / "calib_velo_to_cam.txt").write_text("calib_time: x\nR: " + " ".join(map(str, R)) + "\nT: 0 -0.08 -0.27\n")
    c = KittiCalib.from_dir(tmp_path)
    assert c.image_size == (1242, 375)
    np.testing.assert_allclose(c.P[0, 3], 42)
    np.testing.assert_allclose(c.T_velo_to_cam[:3, 3], [0, -0.08, -0.27])
    np.testing.assert_allclose(c.baseline_offset, [0.06, 0, 0])
    d = KittiCalib.from_dict(c.to_dict())
    np.testing.assert_allclose(d.P, c.P)


def test_box_corners_and_yaw():
    b = np.array([[0, 0, 0, 4, 2, 1.5, 0]])
    c = box_corners(b)[0]
    np.testing.assert_allclose(c[0], [2, 1, 0])
    np.testing.assert_allclose(c[6], [-2, -1, 1.5])
    c90 = box_corners(np.array([[0, 0, 0, 4, 2, 1.5, np.pi / 2]]))[0]
    np.testing.assert_allclose(c90[0], [-1, 2, 0], atol=1e-12)


def test_points_in_boxes():
    boxes = np.array([[10, 0, -1, 4, 2, 1.5, np.pi / 2]])
    pts = np.array([[10, 1.9, -0.5], [10, 2.1, -0.5], [10.9, 0, -0.5], [11.1, 0, -0.5], [10, 0, 0.6]])
    assert points_in_boxes(pts, boxes)[:, 0].tolist() == [True, False, True, False, False]


def test_box_projection_symmetric(calib):
    _, box2d, valid = project_boxes_to_image(np.array([[20, 0, -0.5, 4, 2, 1, 0]]), calib)
    assert valid[0]
    cx = (box2d[0, 0] + box2d[0, 2]) / 2
    assert cx == pytest.approx(600, abs=1e-6)
    # nearest face at x = 18: half-width 1 m -> 700 * 1 / 18 px
    assert box2d[0, 2] - 600 == pytest.approx(700 / 18, rel=1e-6)
    _, _, valid = project_boxes_to_image(np.array([[-20, 0, 0, 4, 2, 1, 0]]), calib)
    assert not valid[0]


def test_frustum_and_iou2d(calib):
    pts = np.array([[10, 0, 0, 0], [10, 3, 0, 0], [-10, 0, 0, 0]], dtype=float)
    m = points_in_frustum(pts, (580, 160, 620, 200), calib)
    assert m.tolist() == [True, False, False]
    iou = iou_2d(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]))
    np.testing.assert_allclose(iou[0], [1, 1 / 3, 0])


def test_limit_period():
    x = np.array([-np.pi, -0.1, 0.0, 3.0, 4.0])
    y = limit_period(x, 0, np.pi)
    assert np.all((y >= 0) & (y < np.pi))
    np.testing.assert_allclose(np.mod(x - y, np.pi), 0, atol=1e-12)
