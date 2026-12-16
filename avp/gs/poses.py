"""KITTI raw poses and the KITTI -> 3D Gaussian splatting camera conventions.

Frames used here (all right-handed):

* **IMU / OXTS** (``imu``): x forward, y left, z up. ``T_w_imu`` comes from the
  GPS/IMU via the KITTI devkit's Mercator projection (``oxts_to_poses``).
* **Velodyne** (``velo``): x forward, y left, z up. ``calib_imu_to_velo.txt``
  gives ``T_velo_imu`` (IMU -> Velodyne).
* **Camera 2 optical** (``cam``): x right, y down, z forward (OpenCV). This is
  ``KittiCalib.T_velo_to_camera`` applied to Velodyne points; with the
  rectified ``K`` it reproduces ``P_rect_02``.

gsplat takes world-to-camera ``viewmats`` in the OpenCV convention, so a KITTI
camera pose needs no axis flip for gsplat: ``viewmat = inv(T_w_cam)``.
nerfstudio / original NeRF use OpenGL (x right, y up, z backward);
``opencv_to_opengl`` converts a camera-to-world matrix between the two.

Naming: ``T_a_b`` maps points from frame ``b`` into frame ``a``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..calib import KittiCalib, _read_kv, invert_rigid, make_rigid

EARTH_RADIUS = 6378137.0  # metres, as in the KITTI devkit

# OpenCV (x right, y down, z fwd) <-> OpenGL (x right, y up, z back): flip y and z.
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def read_oxts(path: str | Path) -> np.ndarray:
    """One OXTS packet (30 values: lat, lon, alt, roll, pitch, yaw, ...)."""
    return np.array([float(v) for v in Path(path).read_text().split()], dtype=np.float64)


def load_oxts_dir(oxts_dir: str | Path, indices) -> np.ndarray:
    d = Path(oxts_dir)
    return np.stack([read_oxts(d / f"{int(i):010d}.txt") for i in indices])


def _rot_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def oxts_to_poses(oxts: np.ndarray, lat0: float | None = None) -> np.ndarray:
    """``[N, 30]`` OXTS packets -> ``[N, 4, 4]`` ``T_w_imu`` (devkit ``convertOxtsToPose``).

    The world frame is the IMU frame of the first packet (east-north-up rotated
    by the first heading), so the first pose is the identity. ``lat0`` sets the
    Mercator scale; the devkit uses the first packet's latitude.
    """
    oxts = np.atleast_2d(np.asarray(oxts, dtype=np.float64))
    lat0 = oxts[0, 0] if lat0 is None else lat0
    scale = np.cos(np.deg2rad(lat0))
    t = np.stack(
        [
            scale * EARTH_RADIUS * np.deg2rad(oxts[:, 1]),
            scale * EARTH_RADIUS * np.log(np.tan(np.deg2rad(90.0 + oxts[:, 0]) / 2.0)),
            oxts[:, 2],
        ],
        axis=1,
    )
    R = [_rot_xyz(*o[3:6]) for o in oxts]
    # inv(T_0) @ T_i = [R_0^T R_i | R_0^T (t_i - t_0)]; subtracting first keeps
    # precision (Mercator coordinates are ~1e6 m)
    R0t = R[0].T
    return np.stack([make_rigid(R0t @ Ri, R0t @ (ti - t[0])) for Ri, ti in zip(R, t)])


def read_imu_to_velo(calib_dir: str | Path) -> np.ndarray:
    """``T_velo_imu`` (4x4) from ``calib_imu_to_velo.txt``."""
    kv = _read_kv(Path(calib_dir) / "calib_imu_to_velo.txt")
    return make_rigid(kv["R"], kv["T"])


def T_cam_imu(calib: KittiCalib, T_velo_imu: np.ndarray) -> np.ndarray:
    """IMU -> camera optical frame (camera chosen when ``calib`` was built)."""
    return calib.T_velo_to_camera @ T_velo_imu


def camera_to_world(T_w_imu: np.ndarray, calib: KittiCalib, T_velo_imu: np.ndarray) -> np.ndarray:
    """``[N, 4, 4]`` camera-to-world (OpenCV axes) for each IMU pose."""
    T_imu_cam = invert_rigid(T_cam_imu(calib, T_velo_imu))
    return np.einsum("nij,jk->nik", np.atleast_3d(T_w_imu).reshape(-1, 4, 4), T_imu_cam)


def velo_to_world(T_w_imu: np.ndarray, T_velo_imu: np.ndarray) -> np.ndarray:
    """``[N, 4, 4]`` Velodyne-to-world for each IMU pose."""
    T_imu_velo = invert_rigid(T_velo_imu)
    return np.einsum("nij,jk->nik", np.asarray(T_w_imu).reshape(-1, 4, 4), T_imu_velo)


def world_to_camera(c2w: np.ndarray) -> np.ndarray:
    """Batch inverse of rigid camera-to-world matrices (gsplat ``viewmats``)."""
    c2w = np.asarray(c2w, dtype=np.float64)
    if c2w.ndim == 2:
        return invert_rigid(c2w)
    return np.stack([invert_rigid(T) for T in c2w])


def opencv_to_opengl(c2w: np.ndarray) -> np.ndarray:
    """Camera-to-world, OpenCV camera axes -> OpenGL camera axes (and back: it is an involution)."""
    return np.asarray(c2w) @ CV_TO_GL


def recenter(c2w: np.ndarray, origin: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Shift the world origin to ``origin`` (default: mean camera centre). Rotation is kept.

    Returns ``(c2w_recentred, T_new_old)``. Keeping the original axes means the
    world z stays "up" for the lateral/yaw offsets and the LiDAR transforms.
    """
    c2w = np.asarray(c2w, dtype=np.float64)
    origin = c2w[:, :3, 3].mean(axis=0) if origin is None else np.asarray(origin, dtype=np.float64)
    T = np.eye(4)
    T[:3, 3] = -origin
    return np.einsum("ij,njk->nik", T, c2w), T


def scale_intrinsics(K: np.ndarray, sx: float, sy: float | None = None) -> np.ndarray:
    """Intrinsics for an image resized by ``(sx, sy)``, pixel-centre convention.

    A pixel centre ``u`` (integer + 0.5 in continuous coordinates) maps to
    ``(u + 0.5) * s - 0.5``; so ``f' = f s`` and ``c' = (c + 0.5) s - 0.5``.
    """
    sy = sx if sy is None else sy
    K = np.asarray(K, dtype=np.float64).copy()
    K[0, 0] *= sx
    K[0, 1] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K


def project(points_w: np.ndarray, w2c: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole projection of world points. Returns ``(uv [N,2], depth [N])`` (z in the camera)."""
    pts = np.asarray(points_w, dtype=np.float64)[:, :3]
    pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (pc @ np.asarray(K).T)[:, :2] / z[:, None]
    return uv, z


def calib_for_view(K: np.ndarray, T_cam_velo: np.ndarray, width: int, height: int) -> KittiCalib:
    """A ``KittiCalib`` for an arbitrary (e.g. offset, downscaled) camera, so the
    existing box-projection code can be reused for novel views."""
    P = np.hstack([np.asarray(K, dtype=np.float64), np.zeros((3, 1))])
    return KittiCalib.from_camera_info(P, T_cam_velo, width, height)
