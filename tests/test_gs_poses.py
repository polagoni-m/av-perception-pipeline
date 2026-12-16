"""KITTI -> 3DGS pose and camera conventions (CPU only, no dataset needed)."""

import numpy as np
import pytest
from conftest import synthetic_calib

from avp.calib import KittiCalib, invert_rigid, make_rigid
from avp.gs.novel_view import Offset, apply_offset, scenario_grid
from avp.gs.poses import (
    EARTH_RADIUS,
    calib_for_view,
    camera_to_world,
    opencv_to_opengl,
    oxts_to_poses,
    project,
    recenter,
    scale_intrinsics,
    velo_to_world,
    world_to_camera,
)


def _oxts(lat, lon, alt=100.0, roll=0.0, pitch=0.0, yaw=0.0):
    o = np.zeros(30)
    o[:6] = [lat, lon, alt, roll, pitch, yaw]
    return o


def _rot(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def kitti_like_calib() -> KittiCalib:
    """Non-trivial rig: rotated R_rect, a stereo baseline and a LiDAR->camera offset."""
    c = synthetic_calib(f=721.5, cx=609.6, cy=172.9, baseline=0.06, t=(0.0, -0.08, -0.27))
    c.R_rect = np.eye(4)
    c.R_rect[:3, :3] = _rot("y", 0.5) @ _rot("x", -0.3)
    return c


T_VELO_IMU = make_rigid(_rot("z", 0.2) @ _rot("y", -0.1), [-0.81, 0.32, -0.80])


def test_oxts_first_pose_is_identity():
    poses = oxts_to_poses(np.stack([_oxts(49.0, 8.4, yaw=0.7), _oxts(49.0001, 8.4002, yaw=0.9)]))
    np.testing.assert_allclose(poses[0], np.eye(4), atol=1e-12)


def test_oxts_mercator_north_step_is_metres():
    dlat = 1e-5  # degrees
    poses = oxts_to_poses(np.stack([_oxts(49.0, 8.4), _oxts(49.0 + dlat, 8.4)]))
    # heading 0 = east, so the world x axis points east and y points north
    expected = EARTH_RADIUS * np.deg2rad(dlat)
    np.testing.assert_allclose(poses[1][:3, 3], [0.0, expected, 0.0], atol=1e-4)


def test_oxts_heading_rotates_about_up():
    poses = oxts_to_poses(np.stack([_oxts(49.0, 8.4, yaw=0.0), _oxts(49.0, 8.4, yaw=np.pi / 2)]))
    # IMU x (forward) of the second pose points along world +y (north)
    np.testing.assert_allclose(poses[1][:3, 0], [0.0, 1.0, 0.0], atol=1e-12)


def test_camera_pose_reproduces_kitti_projection():
    """A world point seen through the composed camera-to-world pose lands on the
    same pixel as the KITTI chain P_rect_02 @ R_rect_00 @ T_velo_to_cam on the
    point expressed in the Velodyne frame."""
    calib = kitti_like_calib()
    rng = np.random.default_rng(0)
    T_w_imu = np.stack([make_rigid(_rot("z", d) @ _rot("x", 1.0), [3.0 * d, 0.5 * d, 0.1]) for d in (0.0, 4.0, 9.0)])
    c2w = camera_to_world(T_w_imu, calib, T_VELO_IMU)
    T_w_velo = velo_to_world(T_w_imu, T_VELO_IMU)
    pts_w = rng.uniform([5, -8, -2], [40, 8, 3], size=(50, 3))
    for k in range(len(T_w_imu)):
        pts_velo = (invert_rigid(T_w_velo[k]) @ np.c_[pts_w, np.ones(len(pts_w))].T).T[:, :3]
        uv_kitti, d_kitti = calib.velo_to_image(pts_velo)
        uv_gs, d_gs = project(pts_w, world_to_camera(c2w[k]), calib.K)
        ok = d_kitti > 0.5
        assert ok.sum() > 10
        np.testing.assert_allclose(uv_gs[ok], uv_kitti[ok], atol=1e-6)
        np.testing.assert_allclose(d_gs[ok], d_kitti[ok], atol=1e-9)


def test_camera_axes_are_opencv():
    calib = kitti_like_calib()
    c2w = camera_to_world(np.eye(4)[None], calib, np.eye(4))[0]
    # with R_rect ~ I the camera looks along the vehicle's forward axis (x) and its y points down
    assert c2w[:3, 2] @ np.array([1.0, 0.0, 0.0]) > 0.99
    assert c2w[:3, 1] @ np.array([0.0, 0.0, -1.0]) > 0.99
    assert c2w[:3, 0] @ np.array([0.0, -1.0, 0.0]) > 0.99


def test_opencv_opengl_roundtrip_and_axes():
    c2w = make_rigid(_rot("z", 30) @ _rot("x", -90), [1.0, 2.0, 3.0])
    gl = opencv_to_opengl(c2w)
    np.testing.assert_allclose(opencv_to_opengl(gl), c2w, atol=1e-12)
    np.testing.assert_allclose(gl[:3, 3], c2w[:3, 3])
    # OpenGL cameras look down -z and have +y up
    np.testing.assert_allclose(-gl[:3, 2], c2w[:3, 2], atol=1e-12)
    np.testing.assert_allclose(gl[:3, 1], -c2w[:3, 1], atol=1e-12)


def test_world_to_camera_batch_inverse():
    c2w = np.stack([make_rigid(_rot("z", a), [a, -a, 1.0]) for a in (0.0, 10.0, 45.0)])
    w2c = world_to_camera(c2w)
    for a, b in zip(c2w, w2c):
        np.testing.assert_allclose(a @ b, np.eye(4), atol=1e-12)


def test_recenter_keeps_relative_poses():
    c2w = np.stack([make_rigid(_rot("z", a), [100.0 + a, 50.0, 3.0]) for a in (0.0, 5.0, 10.0)])
    out, T = recenter(c2w)
    np.testing.assert_allclose(out[:, :3, 3].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(out[:, :3, :3], c2w[:, :3, :3])
    rel_before = invert_rigid(c2w[0]) @ c2w[2]
    rel_after = invert_rigid(out[0]) @ out[2]
    np.testing.assert_allclose(rel_after, rel_before, atol=1e-12)
    np.testing.assert_allclose(T @ c2w[1], out[1], atol=1e-12)


@pytest.mark.parametrize("s", [0.5, 0.25, 1.0])
def test_scale_intrinsics_pixel_centres(s):
    K = np.array([[721.5, 0.0, 609.6], [0.0, 721.5, 172.9], [0.0, 0.0, 1.0]])
    Ks = scale_intrinsics(K, s)
    pts = np.array([[1.0, -0.5, 10.0], [-3.0, 1.0, 25.0], [0.0, 0.0, 5.0]])
    uv, _ = project(pts, np.eye(4), K)
    uv_s, _ = project(pts, np.eye(4), Ks)
    np.testing.assert_allclose(uv_s, (uv + 0.5) * s - 0.5, atol=1e-9)
    if s == 1.0:
        np.testing.assert_allclose(Ks, K)


def test_scale_intrinsics_anisotropic():
    K = np.array([[700.0, 0.0, 620.0], [0.0, 700.0, 187.0], [0.0, 0.0, 1.0]])
    Ks = scale_intrinsics(K, 621 / 1242, 188 / 375)
    assert Ks[0, 0] == pytest.approx(350.0)
    assert Ks[1, 1] == pytest.approx(700.0 * 188 / 375)
    assert Ks[1, 2] == pytest.approx((187.0 + 0.5) * 188 / 375 - 0.5)


def test_calib_for_view_matches_projection():
    calib = kitti_like_calib()
    K = scale_intrinsics(calib.K, 0.5)
    T_cam_velo = calib.T_velo_to_camera
    view = calib_for_view(K, T_cam_velo, 621, 188)
    pts = np.array([[10.0, 1.0, -1.0], [20.0, -3.0, 0.5]])
    uv_a, d_a = view.velo_to_image(pts)
    uv_b, d_b = project(pts, T_cam_velo, K)
    np.testing.assert_allclose(uv_a, uv_b, atol=1e-9)
    np.testing.assert_allclose(d_a, d_b, atol=1e-9)


def test_offset_zero_is_identity():
    c2w = make_rigid(_rot("z", 20) @ _rot("x", -90), [5.0, 1.0, 2.0])
    np.testing.assert_allclose(apply_offset(c2w, Offset()), c2w, atol=1e-12)


def test_lateral_offset_moves_left_and_point_shifts_right():
    # OpenCV camera at the origin looking along world +x, world z up
    c2w = make_rigid(np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]), [0.0, 0.0, 0.0])
    moved = apply_offset(c2w, Offset(lateral=1.0))
    # left of a camera looking along +x (z up) is world +y
    np.testing.assert_allclose(moved[:3, 3], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(moved[:3, :3], c2w[:3, :3], atol=1e-12)
    K = np.array([[700.0, 0, 600.0], [0, 700.0, 180.0], [0, 0, 1.0]])
    uv0, _ = project(np.array([[10.0, 0.0, 0.0]]), world_to_camera(c2w), K)
    uv1, _ = project(np.array([[10.0, 0.0, 0.0]]), world_to_camera(moved), K)
    assert uv0[0, 0] == pytest.approx(600.0)
    assert uv1[0, 0] == pytest.approx(600.0 + 700.0 * 1.0 / 10.0)


def test_yaw_offset_turns_left_about_up():
    c2w = make_rigid(np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]), [3.0, 4.0, 1.5])
    turned = apply_offset(c2w, Offset(yaw_deg=90.0))
    np.testing.assert_allclose(turned[:3, 2], [0.0, 1.0, 0.0], atol=1e-12)  # now looks along +y (left)
    np.testing.assert_allclose(turned[:3, 1], c2w[:3, 1], atol=1e-12)  # up axis unchanged
    np.testing.assert_allclose(turned[:3, 3], c2w[:3, 3], atol=1e-12)
    small = apply_offset(c2w, Offset(yaw_deg=5.0))
    ang = np.degrees(np.arccos(np.clip(small[:3, 2] @ c2w[:3, 2], -1, 1)))
    assert ang == pytest.approx(5.0)


def test_scenario_grid():
    g = scenario_grid(laterals=(0.5, 2.0), yaws=(5.0,))
    names = [o.name for o in g]
    assert names[0] == "real_pose"
    assert len(g) == 1 + 4 + 2
    assert len(set(names)) == len(names)
    assert Offset(lateral=-2.0).magnitude == (2.0, 0.0)
