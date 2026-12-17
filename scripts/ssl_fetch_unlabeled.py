"""Fetch camera-2 images (only) of extra KITTI raw drives for self-supervised pretraining.

The KITTI raw ``*_sync.zip`` archives hold four cameras plus LiDAR and OXTS. This script reads
the zip's central directory with HTTP range requests (``remotezip``) and downloads only
``image_02/data/*.png``, every ``step``-th frame, so a drive costs roughly a quarter of the
archive. No labels are used from these drives. KITTI is licensed CC BY-NC-SA 3.0
(Geiger et al., IJRR 2013); the images are not redistributed by this repository.

    python scripts/ssl_fetch_unlabeled.py --config configs/ssl.yaml
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def fetch_drive(base_url: str, drive: str, out_root: Path, step: int, threads: int = 12) -> tuple[int, int]:
    """Download every ``step``-th ``image_02`` frame of one drive; returns (frames kept, frames downloaded now)."""
    from remotezip import RemoteZip

    url = f"{base_url}/raw_data/{drive[:-5]}/{drive}.zip"
    out_dir = out_root / drive[:10] / drive / "image_02" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    with RemoteZip(url) as z:
        names = sorted(n for n in z.namelist() if "/image_02/data/" in n and n.endswith(".png"))
    keep = [n for n in names if int(Path(n).stem) % step == 0]
    todo = [n for n in keep if not (out_dir / Path(n).name).exists()]
    local = threading.local()

    def get(name: str) -> None:
        # one HTTP range request per image is latency bound, so each thread keeps its own zip handle
        if not hasattr(local, "zip"):
            local.zip = RemoteZip(url)
        dst = out_dir / Path(name).name
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(local.zip.read(name))
        tmp.rename(dst)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(get, todo))
    return len(keep), len(todo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "ssl.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out_root = Path(cfg["unlabeled_root"]).expanduser()
    step = int(cfg["unlabeled_frame_step"])
    held_out = set(cfg["downstream"]["test"])
    for drive in cfg["unlabeled_drives"]:
        if drive in held_out:
            raise SystemExit(f"{drive} is a downstream test drive; it must not be used for pretraining")
        t0 = time.time()
        try:
            n, n_new = fetch_drive(cfg["base_url"], drive, out_root, step)
        except Exception as e:  # a missing archive should not stop the others
            print(f"{drive}: FAILED ({type(e).__name__}: {e})", flush=True)
            continue
        print(f"{drive}: {n} frames ({n_new} downloaded) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
