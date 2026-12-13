"""KITTI raw calibration parsing and the camera/LiDAR transform chain.

The KITTI raw recordings ship two calibration files per day:

* ``calib_cam_to_cam.txt``: intrinsics of the four cameras, the rectifying
  rotation ``R_rect_00`` and the rectified projection matrices ``P_rect_0x``.
* ``calib_velo_to_cam.txt``: rigid transform from the Velodyne frame into the
  (unrectified) reference camera 0 frame.

A LiDAR point ``X_velo`` (homogeneous, 4x1) lands in image ``i`` as::

    x = P_rect_0i @ R_rect_00 @ T_velo_to_cam0 @ X_velo

``R_rect_00`` is padded to 4x4. All rectified cameras share the same rotation,
so the "rectified camera 0" frame is the natural 3D camera frame (``rect``).
Camera 2 (left colour) is offset from it only by the baseline encoded in the
fourth column of ``P_rect_02``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _read_kv(path: str | Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        try:
            out[key.strip()] = np.array([float(v) for v in val.split()], dtype=np.float64)
        except ValueError:
            # e.g. "calib_time: 09-Jan-2012 13:57:47"
            continue
    return out


def make_rigid(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def invert_rigid(T: np.ndarray) -> np.ndarray:
    """Closed-form inverse of a 4x4 rigid transform: (R^T, -R^T t)."""
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


@dataclass
class KittiCalib:
    """Calibration for one LiDAR and one rectified camera (default: camera 2)."""

    P: np.ndarray  # 3x4 rectified projection matrix of the chosen camera
    R_rect: np.ndarray  # 4x4 rectifying rotation (R_rect_00, padded)
    T_velo_to_cam: np.ndarray  # 4x4 velodyne -> unrectified cam0
    image_size: tuple[int, int]  # (width, height) of the rectified image

    @classmethod
    def from_dir(cls, calib_dir: str | Path, cam: int = 2) -> "KittiCalib":
        calib_dir = Path(calib_dir)
        c2c = _read_kv(calib_dir / "calib_cam_to_cam.txt")
        v2c = _read_kv(calib_dir / "calib_velo_to_cam.txt")
        P = c2c[f"P_rect_0{cam}"].reshape(3, 4)
        R_rect = np.eye(4)
        R_rect[:3, :3] = c2c["R_rect_00"].reshape(3, 3)
        T = make_rigid(v2c["R"], v2c["T"])
        w, h = c2c[f"S_rect_0{cam}"]
        return cls(P=P, R_rect=R_rect, T_velo_to_cam=T, image_size=(int(round(w)), int(round(h))))

    # --- derived transforms -------------------------------------------------
    @property
    def T_velo_to_rect(self) -> np.ndarray:
        """4x4 transform from Velodyne into the rectified reference camera frame."""
        return self.R_rect @ self.T_velo_to_cam

    @property
    def T_rect_to_velo(self) -> np.ndarray:
        # R_rect is a pure rotation and T_velo_to_cam is rigid, so the product is rigid.
        return invert_rigid(self.T_velo_to_rect)

    @property
    def K(self) -> np.ndarray:
        """3x3 intrinsic matrix of the rectified camera."""
        return self.P[:, :3].copy()

    @property
    def baseline_offset(self) -> np.ndarray:
        """Translation of the chosen camera w.r.t. rectified cam0, in metres.

        ``P = K [I | t]``, so ``t = K^-1 P[:, 3]``.
        """
        return np.linalg.solve(self.K, self.P[:, 3])

    @property
    def T_velo_to_camera(self) -> np.ndarray:
        """4x4 transform from Velodyne into the chosen camera's own optical frame.

        This is the extrinsic a ROS consumer wants; together with ``K`` it
        reproduces ``P``: ``P @ T_velo_to_rect == [K | 0] @ T_velo_to_camera``.
        """
        T = np.eye(4)
        T[:3, 3] = self.baseline_offset
        return T @ self.T_velo_to_rect

    # --- projections ----------------------------------------------------------
    def velo_to_rect(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        h = np.hstack([pts[:, :3], np.ones((len(pts), 1))])
        return (h @ self.T_velo_to_rect.T)[:, :3]

    def rect_to_velo(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        h = np.hstack([pts[:, :3], np.ones((len(pts), 1))])
        return (h @ self.T_rect_to_velo.T)[:, :3]

    def rect_to_image(self, pts_rect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project rectified-camera points. Returns ``(uv [N,2], depth [N])``."""
        pts_rect = np.asarray(pts_rect, dtype=np.float64)
        h = np.hstack([pts_rect[:, :3], np.ones((len(pts_rect), 1))])
        p = h @ self.P.T
        depth = p[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = p[:, :2] / depth[:, None]
        return uv, depth

    def velo_to_image(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.rect_to_image(self.velo_to_rect(pts))

    def in_image_mask(self, uv: np.ndarray, depth: np.ndarray, min_depth: float = 0.1) -> np.ndarray:
        w, h = self.image_size
        return (depth > min_depth) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)

    # --- (de)serialisation -----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "P": self.P.tolist(),
            "R_rect": self.R_rect.tolist(),
            "T_velo_to_cam": self.T_velo_to_cam.tolist(),
            "image_size": list(self.image_size),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KittiCalib":
        return cls(
            P=np.array(d["P"], dtype=np.float64),
            R_rect=np.array(d["R_rect"], dtype=np.float64),
            T_velo_to_cam=np.array(d["T_velo_to_cam"], dtype=np.float64),
            image_size=(int(d["image_size"][0]), int(d["image_size"][1])),
        )

    @classmethod
    def from_camera_info(cls, P: np.ndarray, T_lidar_to_optical: np.ndarray, width: int, height: int) -> "KittiCalib":
        """Build a calib from ROS-style data: ``CameraInfo.p`` plus a lidar->optical extrinsic.

        The extrinsic points into the camera's own (rectified) optical frame, so
        ``R_rect`` is identity and the baseline term in ``P`` is cancelled to keep
        ``P @ T_velo_to_rect == [K | 0] @ T_lidar_to_optical``.
        """
        P = np.asarray(P, dtype=np.float64).reshape(3, 4)
        t = np.linalg.solve(P[:, :3], P[:, 3])
        T_shift = np.eye(4)
        T_shift[:3, 3] = -t
        return cls(
            P=P,
            R_rect=np.eye(4),
            T_velo_to_cam=T_shift @ np.asarray(T_lidar_to_optical, dtype=np.float64),
            image_size=(int(width), int(height)),
        )
