"""Moving-object classification from tracklets and ego poses."""

import numpy as np

from avp.calib import make_rigid
from avp.gs.dynamics import moving_flags, points_in_boxes_mask, tracklet_world_centres
from avp.kitti_raw import Tracklet


def _tracklet(first, centres):
    poses = np.zeros((len(centres), 6))
    poses[:, :3] = centres
    n = len(centres)
    return Tracklet("Car", 1.5, 1.8, 4.2, first, poses, np.zeros(n, np.int64), np.zeros(n, np.int64))


def test_parked_vs_moving_with_ego_motion():
    frames = range(10)
    # ego drives 1 m per frame along world x
    T_w_velo = {f: make_rigid(np.eye(3), [float(f), 0.0, 0.0]) for f in frames}
    parked = _tracklet(0, [[20.0 - f, 3.0, -1.7] for f in frames])  # approaches in the LiDAR frame
    lead = _tracklet(0, [[12.0, 0.0, -1.7] for _ in frames])  # constant in the LiDAR frame -> moves with ego
    flags = moving_flags([parked, lead], T_w_velo, frames, thresh_m=1.0)
    np.testing.assert_array_equal(flags, [False, True])
    c = tracklet_world_centres(parked, T_w_velo, frames)
    np.testing.assert_allclose(c, np.tile([20.0, 3.0, -1.7], (10, 1)))


def test_partial_and_absent_tracks():
    frames = range(5, 10)
    T_w_velo = {f: np.eye(4) for f in range(20)}
    early = _tracklet(0, [[5.0, 0.0, 0.0]] * 3)  # frames 0-2, outside the segment
    short = _tracklet(8, [[5.0, 0.0, 0.0], [9.0, 0.0, 0.0]])  # frames 8-9, moved 4 m
    jitter = _tracklet(5, [[5.0, 0.0, 0.0], [5.3, 0.1, 0.0], [5.1, -0.2, 0.0]])
    flags = moving_flags([early, short, jitter], T_w_velo, frames)
    np.testing.assert_array_equal(flags, [False, True, False])
    assert np.isnan(tracklet_world_centres(early, T_w_velo, frames)).all()


def test_points_in_boxes_mask_rotated():
    box = np.array([[10.0, 0.0, -1.0, 4.0, 2.0, 1.5, np.pi / 2]])  # rotated: long side along y
    pts = np.array([[10.0, 1.8, 0.0], [11.8, 0.0, 0.0], [10.0, 0.0, 2.0], [10.0, 0.0, -0.5]])
    m = points_in_boxes_mask(pts, box, margin=0.0)
    np.testing.assert_array_equal(m, [True, False, False, True])
    assert points_in_boxes_mask(pts, np.zeros((0, 7))).sum() == 0
