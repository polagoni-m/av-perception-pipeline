"""Build the SSL frame cache and the 2D detection labels.

* ``<cache>/frames_u8.npy``: every frame (labelled drives from ``data_manifest/manifest.csv`` plus the
  unlabelled drives fetched by ``ssl_fetch_unlabeled.py``) resized to 848 x 256, uint8, memory-mappable
* ``<cache>/index.csv``: one row per cached frame (drive, frame, source path, labelled flag)
* ``<cache>/labels2d.json``: projected 2D tracklet boxes (original pixels) for the labelled frames
* ``results/ssl/data_summary.md``: frame and box counts per drive and split (committed)

The cache lives outside the repository; KITTI images and derived labels are not redistributed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.kitti_raw import KittiRawDataset  # noqa: E402
from avp.ssl.data import CACHE_H, CACHE_W, FrameRef, check_drive_disjoint, write_index  # noqa: E402
from avp.ssl.det2d import frame_boxes2d  # noqa: E402


def _load(path: str) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    return np.asarray(im.resize((CACHE_W, CACHE_H), Image.BILINEAR), dtype=np.uint8)


def _size(path: str) -> tuple[int, int]:
    return Image.open(path).size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "ssl.yaml"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cache = Path(cfg["cache_dir"]).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    lab_root = Path(cfg["labeled_root"]).expanduser()
    unl_root = Path(cfg["unlabeled_root"]).expanduser()
    train_d, test_d = cfg["downstream"]["train"], cfg["downstream"]["test"]
    check_drive_disjoint(train=train_d, test=test_d, unlabeled=cfg["unlabeled_drives"])

    ds = KittiRawDataset(lab_root, REPO / cfg["manifest"], drives=train_d + test_d)
    frames: list[FrameRef] = []
    labels = {}
    for fr in ds:
        frames.append(FrameRef(fr.drive, fr.index, str(fr.image_path), True))
        labels[f"{fr.drive}/{fr.index}"] = frame_boxes2d(fr.gt, fr.calib).to_dict()
    for drive in cfg["unlabeled_drives"]:
        d = unl_root / drive[:10] / drive / "image_02" / "data"
        for p in sorted(d.glob("*.png")):
            frames.append(FrameRef(drive, int(p.stem), str(p), False))

    with Pool(args.workers) as pool:
        sizes = pool.map(_size, [f.path for f in frames], chunksize=32)
        arr = np.lib.format.open_memmap(cache / "frames_u8.npy", mode="w+", dtype=np.uint8, shape=(len(frames), CACHE_H, CACHE_W, 3))
        for i, im in enumerate(pool.imap(_load, [f.path for f in frames], chunksize=16)):
            arr[i] = im
        arr.flush()
    write_index(cache / "index.csv", frames)
    sz = {f"{f.drive}/{f.frame}": s for f, s in zip(frames, sizes)}
    json.dump({"labels": labels, "orig_size": {k: sz[k] for k in labels}}, open(cache / "labels2d.json", "w"))

    # summary (counts only)
    per_drive = Counter(f.drive for f in frames)
    out = REPO / "results" / "ssl"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# SSL study: data summary", "", "Written by `scripts/ssl_prepare.py`. Frames are KITTI raw camera 2 (`image_02`).", ""]
    lines += ["| drive | role | frames |", "|---|---|---:|"]
    role = {**{d: "downstream train (+ pretraining)" for d in train_d}, **{d: "downstream test (never used for pretraining)" for d in test_d}}
    role.update({d: "pretraining only (unlabelled)" for d in cfg["unlabeled_drives"]})
    for d in sorted(per_drive):
        lines.append(f"| {d} | {role[d]} | {per_drive[d]} |")
    lines += ["", "Projected 2D tracklet boxes (all occlusion / truncation levels, before difficulty filtering):", ""]
    lines += ["| split | frames | Car | Van | Truck | Pedestrian | Cyclist | other |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split, drives in (("train", train_d), ("test", test_d)):
        keys = [k for k in labels if k.split("/")[0] in drives]
        c = Counter(n for k in keys for n in labels[k]["names"])
        known = ("Car", "Van", "Truck", "Pedestrian", "Cyclist")
        other = sum(v for n, v in c.items() if n not in known)
        lines.append(f"| {split} | {len(keys)} | " + " | ".join(str(c[n]) for n in known) + f" | {other} |")
    n_pre = sum(1 for f in frames if f.drive not in set(test_d))
    lines += ["", f"Pretraining pool (all frames outside the test drives): **{n_pre} frames**. Total cached: {len(frames)}.", ""]
    (out / "data_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
