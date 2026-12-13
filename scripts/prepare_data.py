#!/usr/bin/env python3
"""Download the KITTI raw subset, verify checksums, and write the frame manifest.

Usage:
    python scripts/prepare_data.py                    # download + verify + manifest
    python scripts/prepare_data.py --manifest-only    # rebuild manifest from extracted data
    python scripts/prepare_data.py --record-checksums # first run only: write missing sha256 entries

Only public files from the KITTI S3 bucket are fetched (no account needed).
KITTI is licensed CC BY-NC-SA 3.0; the data stays outside the repository.
Each zip is extracted selectively (left colour camera, Velodyne, timestamps)
and deleted afterwards to keep the footprint small.
"""

from __future__ import annotations

import argparse
import csv
import hashlib

import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.kitti_raw import parse_tracklets, tracklets_to_frames  # noqa: E402

MIN_FREE_GB = 25.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def free_gb() -> float:
    # Under WSL the virtual disk lives on the Windows C: drive; that is the real limit.
    probe = "/mnt/c" if os.path.isdir("/mnt/c") else str(Path.home())
    st = os.statvfs(probe)
    return st.f_bavail * st.f_frsize / 1e9


def head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("Content-Length", 0))


def download(url: str, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
            h.update(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dst.name}: {done / 1e6:8.1f} / {total / 1e6:8.1f} MB", end="", flush=True)
    print()
    tmp.rename(dst)
    return h.hexdigest()


def load_checksums(path: Path) -> dict[str, str]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                digest, name = line.split()
                out[name] = digest
    return out


def save_checksums(path: Path, sums: dict[str, str]) -> None:
    lines = ["# sha256 of the original KITTI raw archives (as served by the public S3 bucket)"]
    lines += [f"{v}  {k}" for k, v in sorted(sums.items())]
    path.write_text("\n".join(lines) + "\n")


def fetch_verified(url: str, tmpdir: Path, sums: dict, record: bool) -> Path:
    name = url.rsplit("/", 1)[1]
    dst = tmpdir / name
    digest = download(url, dst)
    if name in sums:
        if sums[name] != digest:
            dst.unlink()
            raise SystemExit(f"checksum mismatch for {name}: got {digest}, expected {sums[name]}")
        print(f"  sha256 ok  {name}")
    elif record:
        sums[name] = digest
        print(f"  recorded   {name} {digest}")
    else:
        dst.unlink()
        raise SystemExit(f"no checksum recorded for {name}; rerun with --record-checksums on first setup")
    return dst


def check_split_disjoint(cfg: dict, cache: Path) -> None:
    """Verify that no chosen drive contributes a frame to the KITTI object *train* list."""
    cache.mkdir(parents=True, exist_ok=True)
    dk = cache / "devkit_object.zip"
    tl = cache / "train.txt"
    if not dk.exists():
        urllib.request.urlretrieve(cfg["devkit_split"]["devkit_url"], dk)
    if not tl.exists():
        urllib.request.urlretrieve(cfg["devkit_split"]["train_list_url"], tl)
    with zipfile.ZipFile(dk) as z:
        rand = [int(x) for x in z.read("mapping/train_rand.txt").decode().strip().split(",")]
        mapping = z.read("mapping/train_mapping.txt").decode().strip().split("\n")
    train = {int(x) for x in tl.read_text().split()}
    train_drives = set()
    for i in train:
        train_drives.add(mapping[rand[i] - 1].split()[1])
    chosen = [f"{cfg['date']}_drive_{d}_sync" for s in cfg["splits"].values() for d in s]
    bad = [d for d in chosen if d in train_drives]
    if bad:
        raise SystemExit(f"drives overlap the KITTI object train split: {bad}")
    print(f"split check ok: none of {len(chosen)} drives appear in the KITTI object train split ({len(train)} frames)")


def extract_drive(zpath: Path, root: Path, step: int) -> None:
    keep_dirs = ("image_02/data/", "velodyne_points/data/")
    keep_files = ("image_02/timestamps.txt", "velodyne_points/timestamps.txt")
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            n = info.filename
            ok = False
            if n.endswith(keep_files):
                ok = True
            elif any(k in n for k in keep_dirs) and not info.is_dir():
                idx = int(Path(n).stem)
                ok = idx % step == 0
            if ok:
                z.extract(info, root)


def build_manifest(cfg: dict, root: Path, out: Path) -> None:
    rows = []
    for split, drives in cfg["splits"].items():
        for d in drives:
            drive = f"{cfg['date']}_drive_{d}_sync"
            dd = root / cfg["date"] / drive
            n_frames = len((dd / "velodyne_points" / "timestamps.txt").read_text().split("\n")) - 1
            gts = tracklets_to_frames(parse_tracklets(dd / "tracklet_labels.xml"), n_frames)
            for idx in range(0, n_frames, cfg["frame_step"]):
                vp = dd / "velodyne_points" / "data" / f"{idx:010d}.bin"
                ip = dd / "image_02" / "data" / f"{idx:010d}.png"
                if not vp.exists() or not ip.exists():
                    print(f"  skip {drive}/{idx}: missing {'velodyne' if not vp.exists() else 'image'}")
                    continue
                g = gts[idx]
                rows.append(
                    {
                        "split": split,
                        "drive": drive,
                        "frame": idx,
                        "n_points": vp.stat().st_size // 16,
                        "n_car": int(np.sum(g.names == "Car")),
                        "n_ped": int(np.sum(g.names == "Pedestrian")),
                        "n_cyc": int(np.sum(g.names == "Cyclist")),
                        "velo_sha256": sha256_file(vp)[:16],
                        "image_sha256": sha256_file(ip)[:16],
                    }
                )
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault(r["split"], [0, 0])
        by[r["split"]][0] += 1
        by[r["split"]][1] += r["n_car"]
    print(f"manifest: {out} ({len(rows)} frames)")
    for s, (nf, nc) in by.items():
        print(f"  {s}: {nf} frames, {nc} Car tracklet boxes (all, incl. outside camera view)")


def verify_manifest(cfg: dict, root: Path, manifest: Path) -> None:
    rows = list(csv.DictReader(open(manifest)))
    bad = 0
    for r in rows:
        dd = root / cfg["date"] / r["drive"]
        idx = int(r["frame"])
        if sha256_file(dd / "velodyne_points" / "data" / f"{idx:010d}.bin")[:16] != r["velo_sha256"]:
            bad += 1
        if sha256_file(dd / "image_02" / "data" / f"{idx:010d}.png")[:16] != r["image_sha256"]:
            bad += 1
    if bad:
        raise SystemExit(f"{bad} files differ from the committed manifest")
    print(f"verified {len(rows)} frames against {manifest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "data.yaml"))
    ap.add_argument("--record-checksums", action="store_true")
    ap.add_argument("--manifest-only", action="store_true", help="rebuild the manifest from extracted data")
    ap.add_argument("--verify", action="store_true", help="only verify extracted files against the manifest")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    root = Path(cfg["data_root"]).expanduser()
    sums_path = REPO / cfg["checksums"]
    manifest = REPO / cfg["manifest"]

    if args.verify:
        verify_manifest(cfg, root, manifest)
        return
    if args.manifest_only:
        build_manifest(cfg, root, manifest)
        return

    check_split_disjoint(cfg, root / "_meta")
    sums = load_checksums(sums_path)
    tmp = root / "_downloads"
    base = cfg["base_url"]
    date = cfg["date"]

    calib_dir = root / date
    if not (calib_dir / "calib_velo_to_cam.txt").exists():
        z = fetch_verified(f"{base}/raw_data/{date}_calib.zip", tmp, sums, args.record_checksums)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(root)
        z.unlink()

    for split, drives in cfg["splits"].items():
        for d in drives:
            drive = f"{date}_drive_{d}_sync"
            dd = root / date / drive
            if (dd / "tracklet_labels.xml").exists() and (dd / "velodyne_points" / "timestamps.txt").exists():
                print(f"[{split}] {drive}: already extracted")
                continue
            url = f"{base}/raw_data/{date}_drive_{d}/{drive}.zip"
            need = head_size(url) / 1e9
            if free_gb() - need < MIN_FREE_GB:
                raise SystemExit(f"refusing to download {drive}: free disk would drop below {MIN_FREE_GB} GB")
            print(f"[{split}] {drive} ({need:.2f} GB)")
            z = fetch_verified(url, tmp, sums, args.record_checksums)
            extract_drive(z, root, cfg["frame_step"])
            z.unlink()
            zt = fetch_verified(f"{base}/raw_data/{date}_drive_{d}/{date}_drive_{d}_tracklets.zip", tmp, sums, args.record_checksums)
            with zipfile.ZipFile(zt) as zf:
                for info in zf.infolist():
                    if info.filename.endswith("tracklet_labels.xml"):
                        data = zf.read(info)
                        (dd / "tracklet_labels.xml").write_bytes(data)
            zt.unlink()
            if args.record_checksums:
                save_checksums(sums_path, sums)
    if args.record_checksums:
        save_checksums(sums_path, sums)
    shutil.rmtree(tmp, ignore_errors=True)
    build_manifest(cfg, root, manifest)
    print(f"free disk after prepare: {free_gb():.1f} GB")


if __name__ == "__main__":
    main()
