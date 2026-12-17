"""Frame index, drive-level splits and the resized frame cache used by the SSL study.

Every split here is made by *drive*. Frames of one drive are 0.2 s apart and nearly
identical, so a frame-level split would put near-duplicates on both sides and inflate
test scores. ``check_drive_disjoint`` is called by every script before it trains.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CACHE_H, CACHE_W = 256, 848  # 375 x 1242 KITTI frame scaled by ~0.683


@dataclass(frozen=True)
class FrameRef:
    drive: str
    frame: int
    path: str
    labeled: bool


def drive_of(row) -> str:
    return row.drive if isinstance(row, FrameRef) else row["drive"]


def check_drive_disjoint(**groups) -> None:
    """Raise ``ValueError`` if any two named groups of frames (or drive names) share a drive."""
    drives = {}
    for name, items in groups.items():
        drives[name] = {i if isinstance(i, str) else drive_of(i) for i in items}
    names = list(drives)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = drives[names[i]] & drives[names[j]]
            if common:
                raise ValueError(f"drive leakage between '{names[i]}' and '{names[j]}': {sorted(common)}")


def subsample(n: int, fraction: float, seed: int) -> np.ndarray:
    """Sorted indices of ``round(fraction * n)`` (at least 1) items drawn without replacement."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    k = max(1, int(round(fraction * n)))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=k, replace=False))


def subsample_drives(drive_sizes: dict[str, int], fraction: float, seed: int) -> list[str]:
    """Whole drives, in a seeded random order, until at least ``fraction`` of all frames are covered.

    Used for the pretraining-data scaling runs: fewer drives means fewer distinct scenes, which is
    what "less data" means for video (a random 25% of the frames of every drive would keep almost all
    of the visual diversity, because neighbouring frames are near-duplicates).
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    names = sorted(drive_sizes)
    order = np.random.default_rng(seed).permutation(len(names))
    total = sum(drive_sizes.values())
    chosen, n = [], 0
    for i in order:
        if n >= fraction * total:
            break
        chosen.append(names[i])
        n += drive_sizes[names[i]]
    return sorted(chosen)


def read_index(path: str | Path) -> list[FrameRef]:
    with open(path) as f:
        return [FrameRef(r["drive"], int(r["frame"]), r["path"], r["labeled"] == "1") for r in csv.DictReader(f)]


def write_index(path: str | Path, frames: list[FrameRef]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "drive", "frame", "path", "labeled"])
        for i, fr in enumerate(frames):
            w.writerow([i, fr.drive, fr.frame, fr.path, int(fr.labeled)])


def open_cache(cache_dir: str | Path) -> tuple[np.ndarray, list[FrameRef]]:
    """Memory-mapped ``uint8 [N, 256, 848, 3]`` frames and their index rows (same order)."""
    cache_dir = Path(cache_dir).expanduser()
    frames = read_index(cache_dir / "index.csv")
    arr = np.load(cache_dir / "frames_u8.npy", mmap_mode="r")
    if len(arr) != len(frames):
        raise RuntimeError("cache and index disagree; rebuild with scripts/ssl_prepare.py")
    return arr, frames


def rows_for_drives(frames: list[FrameRef], drives: list[str]) -> np.ndarray:
    ds = set(drives)
    return np.array([i for i, f in enumerate(frames) if f.drive in ds], dtype=np.int64)
