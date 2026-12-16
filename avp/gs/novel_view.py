"""Novel-view camera poses for the scenario benchmark: lateral shifts and yaw changes.

Offsets are applied in the camera's own frame (OpenCV axes: x right, y down,
z forward), so they read like a manoeuvre of the ego vehicle:

* ``lateral`` (metres): positive moves the camera to the **left** (vehicle +y),
  like a lane change to the left; negative to the right.
* ``yaw_deg``: positive turns the camera to the **left** (counter-clockwise seen
  from above), i.e. a rotation about the camera's up axis (-y).

The translation is applied first, then the rotation about the new centre.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Offset:
    lateral: float = 0.0  # metres, + = left
    yaw_deg: float = 0.0  # degrees, + = left

    @property
    def name(self) -> str:
        if self.lateral == 0 and self.yaw_deg == 0:
            return "real_pose"
        parts = []
        if self.lateral:
            parts.append(f"lat{self.lateral:+.1f}m")
        if self.yaw_deg:
            parts.append(f"yaw{self.yaw_deg:+.1f}deg")
        return "_".join(parts)

    @property
    def magnitude(self) -> tuple[float, float]:
        return abs(self.lateral), abs(self.yaw_deg)


def offset_transform(lateral: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    """4x4 transform from the offset camera into the original camera frame."""
    th = np.deg2rad(yaw_deg)
    # rotation by +th about the up axis (-y) == rotation by -th about +y
    c, s = np.cos(-th), np.sin(-th)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [-lateral, 0.0, 0.0]
    return T


def apply_offset(c2w: np.ndarray, offset: Offset) -> np.ndarray:
    """Offset camera-to-world (works on ``[4,4]`` or ``[N,4,4]``)."""
    return np.asarray(c2w) @ offset_transform(offset.lateral, offset.yaw_deg)


def scenario_grid(laterals=(0.5, 1.0, 2.0), yaws=(2.5, 5.0, 10.0), both_sides: bool = True) -> list[Offset]:
    """Real pose, pure lateral shifts and pure yaw changes (each to both sides by default)."""
    out = [Offset()]
    signs = (1.0, -1.0) if both_sides else (1.0,)
    out += [Offset(lateral=sg * d) for d in laterals for sg in signs]
    out += [Offset(yaw_deg=sg * y) for y in yaws for sg in signs]
    return out
