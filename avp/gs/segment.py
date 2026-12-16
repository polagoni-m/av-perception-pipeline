"""One KITTI raw reconstruction segment: frames, camera poses, LiDAR and tracklets.

All poses are expressed in a segment world frame whose axes are those of the
IMU at the segment's first frame (x forward, y left, z up) and whose origin is
the mean camera centre of the segment's frames, which keeps coordinates small
for float32 training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..calib import KittiCalib, invert_rigid
from ..kitti_raw import parse_tracklets, tracklets_to_frames
from .dynamics import moving_flags
from .poses import camera_to_world, load_oxts_dir, oxts_to_poses, read_imu_to_velo, recenter, scale_intrinsics, velo_to_world
from .split import holdout_split, segment_frames

VEHICLE_TYPES = ("Car", "Van", "Truck")


@dataclass
class SegmentSpec:
    name: str
    drive: str
    start: int
    end: int

    @classmethod
    def from_dict(cls, d: dict) -> SegmentSpec:
        return cls(name=d["name"], drive=d["drive"], start=int(d["start"]), end=int(d["end"]))


class Segment:
    def __init__(
        self, spec: SegmentSpec, data_root: str | Path, oxts_root: str | Path, downscale: int = 2, holdout_every: int = 4, moving_thresh_m: float = 1.0
    ):
        self.spec = spec
        self.root = Path(data_root).expanduser()
        date = spec.drive[:10]
        self.drive_dir = self.root / date / spec.drive
        self.calib = KittiCalib.from_dir(self.root / date)
        self.T_velo_imu = read_imu_to_velo(self.root / date)

        avail = [int(p.stem) for p in (self.drive_dir / "image_02" / "data").glob("*.png")]
        self.frames = segment_frames(avail, spec.start, spec.end)  # raw indices with an image
        if len(self.frames) < 4:
            raise ValueError(f"segment {spec.name} has only {len(self.frames)} frames")

        # poses for every raw frame in [start, end] (tracklets are labelled at 10 Hz)
        raw = np.arange(spec.start, spec.end + 1)
        oxts = load_oxts_dir(Path(oxts_root).expanduser() / date / spec.drive / "oxts" / "data", raw)
        T_w_imu = oxts_to_poses(oxts)
        c2w_all = camera_to_world(T_w_imu, self.calib, self.T_velo_imu)
        sel = self.frames - spec.start
        _, self.T_recenter = recenter(c2w_all[sel])
        self.c2w_by_raw = {int(f): self.T_recenter @ c2w_all[i] for i, f in enumerate(raw)}
        self.T_w_velo_by_raw = {int(f): self.T_recenter @ T for f, T in zip(raw, velo_to_world(T_w_imu, self.T_velo_imu))}
        self.c2w = np.stack([self.c2w_by_raw[int(f)] for f in self.frames])

        w, h = self.calib.image_size
        self.width, self.height = int(round(w / downscale)), int(round(h / downscale))
        self.K_full = self.calib.K
        self.K = scale_intrinsics(self.K_full, self.width / w, self.height / h)
        self.split = holdout_split(len(self.frames), every=holdout_every)

        self.tracklets = parse_tracklets(self.drive_dir / "tracklet_labels.xml")
        self.moving = moving_flags(self.tracklets, self.T_w_velo_by_raw, raw, thresh_m=moving_thresh_m)
        n_ts = len((self.drive_dir / "velodyne_points" / "timestamps.txt").read_text().rstrip("\n").split("\n"))
        self.gt = tracklets_to_frames(self.tracklets, n_ts)

    # --- per-frame data ----------------------------------------------------------
    def image_path(self, raw: int) -> Path:
        return self.drive_dir / "image_02" / "data" / f"{raw:010d}.png"

    def image(self, raw: int, full: bool = False) -> np.ndarray:
        """uint8 RGB, downscaled to the training resolution unless ``full``."""
        from PIL import Image

        im = Image.open(self.image_path(raw)).convert("RGB")
        if not full:
            im = im.resize((self.width, self.height), Image.BICUBIC)
        return np.asarray(im)

    def velo(self, raw: int) -> np.ndarray | None:
        p = self.drive_dir / "velodyne_points" / "data" / f"{raw:010d}.bin"
        if not p.exists():
            return None  # a few scans are missing in the raw release (drive 0009 frames 178, 180)
        return np.fromfile(str(p), dtype=np.float32).reshape(-1, 4)

    def T_cam_velo(self) -> np.ndarray:
        return self.calib.T_velo_to_camera

    def w2c(self, i: int) -> np.ndarray:
        return invert_rigid(self.c2w[i])

    def frame_objects(self, raw: int, types=VEHICLE_TYPES):
        """Tracklet boxes (LiDAR frame of ``raw``) of the given types, with occlusion and moving flags."""
        g = self.gt[raw]
        keep = np.isin(g.names.astype(str), types) if len(g.boxes) else np.zeros(0, dtype=bool)
        return g.boxes[keep], g.occlusion[keep], g.trunc_state[keep], self.moving[g.track_ids[keep]] if len(g.boxes) else np.zeros(0, dtype=bool)

    def moving_boxes(self, raw: int) -> np.ndarray:
        g = self.gt[raw]
        if len(g.boxes) == 0:
            return np.zeros((0, 7))
        return g.boxes[self.moving[g.track_ids]]
