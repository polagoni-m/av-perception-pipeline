#!/usr/bin/env python3
"""Download the pretrained weights (none of them are trained in this repo).

* PointPillars, KITTI 3-class, from the mmdet3d model zoo (OpenMMLab, Apache-2.0).
* Faster R-CNN ResNet-50 FPN v2, COCO, from torchvision (BSD-3), cached in TORCH_HOME.

The PointPillars checkpoint is verified against ``weights_sha256.txt``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.config import expand, load_config  # noqa: E402

SUMS = REPO / "data_manifest" / "weights_sha256.txt"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "pipeline.yaml"))
    ap.add_argument("--record", action="store_true", help="record the checksum on first download")
    ap.add_argument("--skip-camera", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    w = cfg["weights"]["pointpillars"]
    dst = expand(w["path"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        print(f"downloading {w['url']}")
        urllib.request.urlretrieve(w["url"], dst)
    digest = sha256(dst)
    known = {}
    if SUMS.exists():
        for line in SUMS.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                d, n = line.split()
                known[n] = d
    name = w["url"].rsplit("/", 1)[1]
    if name in known:
        if known[name] != digest:
            raise SystemExit(f"checksum mismatch for {name}")
        print(f"sha256 ok  {name}")
    elif a.record:
        known[name] = digest
        SUMS.write_text("# sha256 of downloaded pretrained weights\n" + "".join(f"{v}  {k}\n" for k, v in sorted(known.items())))
        print(f"recorded {name} {digest}")
    else:
        raise SystemExit(f"no checksum recorded for {name}; use --record on first setup")

    if not a.skip_camera:
        os.environ.setdefault("TORCH_HOME", str(expand(cfg["weights"]["torch_home"])))
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights

        FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1.get_state_dict(progress=False, check_hash=True)
        print(f"torchvision Faster R-CNN weights cached in {os.environ['TORCH_HOME']}")


if __name__ == "__main__":
    main()
