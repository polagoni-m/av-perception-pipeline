"""KITTI raw recordings: frames, point clouds, images and tracklet ground truth."""

from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calib import KittiCalib


@dataclass
class Tracklet:
    object_type: str
    h: float
    w: float
    l: float  # noqa: E741 - KITTI naming
    first_frame: int
    poses: np.ndarray  # [M, 6] tx ty tz rx ry rz
    occlusion: np.ndarray  # [M] -1 unknown, 0 visible, 1 partly, 2 fully/largely
    truncation: np.ndarray  # [M] 0 in image, 1 truncated, 2 out of image, 99 behind


def parse_tracklets(path: str | Path) -> list[Tracklet]:
    root = ET.parse(str(path)).getroot()
    tr_root = root.find("tracklets")
    out = []
    for item in tr_root.findall("item"):
        poses, occ, trunc = [], [], []
        for p in item.find("poses").findall("item"):
            poses.append([float(p.find(k).text) for k in ("tx", "ty", "tz", "rx", "ry", "rz")])
            occ.append(int(p.find("occlusion").text))
            trunc.append(int(p.find("truncation").text))
        out.append(
            Tracklet(
                object_type=item.find("objectType").text,
                h=float(item.find("h").text),
                w=float(item.find("w").text),
                l=float(item.find("l").text),
                first_frame=int(item.find("first_frame").text),
                poses=np.array(poses, dtype=np.float64).reshape(-1, 6),
                occlusion=np.array(occ, dtype=np.int64),
                truncation=np.array(trunc, dtype=np.int64),
            )
        )
    return out


@dataclass
class FrameGT:
    boxes: np.ndarray  # [N, 7] x, y, z_bottom, dx(l), dy(w), dz(h), yaw  (LiDAR frame)
    names: np.ndarray  # [N] object type strings
    occlusion: np.ndarray  # [N]
    trunc_state: np.ndarray  # [N]
    track_ids: np.ndarray  # [N]

    @classmethod
    def empty(cls) -> FrameGT:
        return cls(np.zeros((0, 7)), np.array([], dtype=object), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))


def tracklets_to_frames(tracklets: list[Tracklet], num_frames: int) -> list[FrameGT]:
    per = [[] for _ in range(num_frames)]
    for tid, t in enumerate(tracklets):
        for k, pose in enumerate(t.poses):
            f = t.first_frame + k
            if 0 <= f < num_frames:
                box = [pose[0], pose[1], pose[2], t.l, t.w, t.h, pose[5]]
                per[f].append((box, t.object_type, t.occlusion[k], t.truncation[k], tid))
    frames = []
    for objs in per:
        if not objs:
            frames.append(FrameGT.empty())
            continue
        frames.append(
            FrameGT(
                boxes=np.array([o[0] for o in objs], dtype=np.float64),
                names=np.array([o[1] for o in objs], dtype=object),
                occlusion=np.array([o[2] for o in objs], dtype=np.int64),
                trunc_state=np.array([o[3] for o in objs], dtype=np.int64),
                track_ids=np.array([o[4] for o in objs], dtype=np.int64),
            )
        )
    return frames


def load_velodyne(path: str | Path) -> np.ndarray:
    return np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)


@dataclass
class Frame:
    drive: str
    index: int
    split: str
    velo_path: Path
    image_path: Path
    calib: KittiCalib
    gt: FrameGT
    timestamp: float

    @property
    def frame_id(self) -> str:
        return f"{self.drive}/{self.index:010d}"

    def points(self) -> np.ndarray:
        return load_velodyne(self.velo_path)

    def image(self) -> np.ndarray:
        from PIL import Image

        return np.asarray(Image.open(self.image_path).convert("RGB"))


def _parse_timestamps(path: Path) -> list[float]:
    from datetime import datetime

    out = []
    # One line per frame; a frame whose scan is missing has an empty line (e.g. drive 0009).
    for line in path.read_text().rstrip("\n").split("\n"):
        line = line.strip()
        if not line:
            out.append(float("nan"))
            continue
        day, t = line.split(" ")
        hms, frac = t.split(".")
        dt = datetime.strptime(f"{day} {hms}", "%Y-%m-%d %H:%M:%S")
        out.append(dt.timestamp() + float("0." + frac))
    return out


class KittiRawDataset:
    """Frames listed in ``data_manifest/manifest.csv`` for one split."""

    def __init__(self, data_root: str | Path, manifest: str | Path, split: str | None = None, drives: list[str] | None = None):
        self.root = Path(data_root).expanduser()
        rows = list(csv.DictReader(open(manifest)))
        if split is not None:
            rows = [r for r in rows if r["split"] == split]
        if drives is not None:
            rows = [r for r in rows if r["drive"] in drives]
        self.rows = rows
        self._calib: dict[str, KittiCalib] = {}
        self._gt: dict[str, list[FrameGT]] = {}
        self._ts: dict[str, list[float]] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def drive_dir(self, drive: str) -> Path:
        date = drive[:10]
        return self.root / date / drive

    def calib(self, drive: str) -> KittiCalib:
        date = drive[:10]
        if date not in self._calib:
            self._calib[date] = KittiCalib.from_dir(self.root / date)
        return self._calib[date]

    def gt(self, drive: str) -> list[FrameGT]:
        if drive not in self._gt:
            d = self.drive_dir(drive)
            n = len(self.timestamps(drive))
            self._gt[drive] = tracklets_to_frames(parse_tracklets(d / "tracklet_labels.xml"), n)
        return self._gt[drive]

    def timestamps(self, drive: str) -> list[float]:
        if drive not in self._ts:
            self._ts[drive] = _parse_timestamps(self.drive_dir(drive) / "velodyne_points" / "timestamps.txt")
        return self._ts[drive]

    def __getitem__(self, i: int) -> Frame:
        r = self.rows[i]
        drive, idx = r["drive"], int(r["frame"])
        d = self.drive_dir(drive)
        return Frame(
            drive=drive,
            index=idx,
            split=r["split"],
            velo_path=d / "velodyne_points" / "data" / f"{idx:010d}.bin",
            image_path=d / "image_02" / "data" / f"{idx:010d}.png",
            calib=self.calib(drive),
            gt=self.gt(drive)[idx],
            timestamp=self.timestamps(drive)[idx],
        )

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]
