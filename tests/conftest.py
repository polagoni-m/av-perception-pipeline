import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.calib import KittiCalib, make_rigid  # noqa: E402

# Velodyne (x fwd, y left, z up) -> camera optical (x right, y down, z fwd)
R_VELO_TO_CAM = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def synthetic_calib(f=700.0, cx=600.0, cy=180.0, baseline=0.0, t=(0.0, 0.0, 0.0), size=(1242, 375)) -> KittiCalib:
    """A clean pinhole rig: LiDAR at the camera centre (plus offset ``t`` in camera coords)."""
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    P = np.hstack([K, (K @ np.array([baseline, 0.0, 0.0]))[:, None]])
    return KittiCalib(P=P, R_rect=np.eye(4), T_velo_to_cam=make_rigid(R_VELO_TO_CAM, t), image_size=size)


@pytest.fixture
def calib() -> KittiCalib:
    return synthetic_calib()
